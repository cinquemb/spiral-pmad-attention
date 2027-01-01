#!/usr/bin/env python3
"""
ingest_100m_fineweb.py
Streams up to 1B+ Qwen/Qwen2.5-1.5B tokens from HuggingFaceFW/fineweb-edu
(streaming=True, 0 MB SSD usage) using LEARN_STREAM, while simultaneously
extracting high-density encyclopedic definition/mechanism episodes into
episode_bank via LEARN (preserving real numbers & entities).
"""

import argparse
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datasets import load_dataset
from transformers import AutoTokenizer

DEF_PAT = re.compile(
    r"^(?:(?:In|During|Within|Under|For)\s+[A-Za-z0-9\s\-]{2,35},\s+)?"
    r"([A-Za-z][A-Za-z0-9\s\-\(\)/',]{2,65}?)\s+"
    r"(is|are|was|were|refers to|is defined as|denotes|represents|consists of|occurs when|"
    r"causes|produces|converts|enables|prevents|requires|contains|measures|regulates|"
    r"forms|divides into|depends on|leads to)\s+"
    r"(.{25,240}[.!?])$"
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
BAD_PREFIX_RE = re.compile(
    r"^(It|This|That|These|Those|There|Here|He|She|They|We|You|I|As|On|At|With|By|From|"
    r"The following|Figure|Table|Chapter|Section|However|Therefore|Thus|Moreover|Furthermore)\b",
    re.IGNORECASE,
)

def extract_fact_episodes(doc_text: str) -> list[str]:
    episodes: list[str] = []
    for raw_sent in SENT_SPLIT_RE.split(doc_text):
        s = re.sub(r"\s+", " ", raw_sent).strip()
        if len(s) < 40 or len(s) > 320:
            continue
        if BAD_PREFIX_RE.match(s):
            continue
        if any(bad in s for bad in ("http", "www.", "@", "©", "ISBN", "et al.", "Fig.", "pp.", "vol.")):
            continue
        m = DEF_PAT.match(s)
        if not m:
            continue
        subj = m.group(1).strip(" ,;:-")
        verb = m.group(2).strip()
        pred = m.group(3).strip()
        if len(re.findall(r"[A-Za-z]{3,}", subj)) == 0:
            continue
        episodes.append(f"Question: What {verb} {pred}\nAnswer: {subj} ({s})\n\n")
    return episodes



def worker_ingest(worker_id: int, num_workers: int, target_tokens: int,
                  daemon_bin: str, base_cart: str, out_shard: str,
                  tokenizer_name: str, vocab_cap: int,
                  skip_tokens: int = 0, save_every: int = 100_000_000,
                  n_spin: int = 32, max_fact_episodes: int = 350_000):
    tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    if base_cart == "fresh":
        proc = subprocess.Popen([daemon_bin], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        proc.stdout.readline()
        proc.stdin.write(f"INIT w {vocab_cap} {n_spin * 4}\n")
        proc.stdin.flush()
        proc.stdout.readline()
    else:
        proc = subprocess.Popen([daemon_bin, f"w:{base_cart}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        proc.stdout.readline()

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds_shard = ds.shard(num_shards=num_workers, index=worker_id)

    skipped = 0
    ingested = 0
    ep_stored = 0
    next_save = save_every
    t0 = time.perf_counter()
    buf = []

    for row in ds_shard:
        txt = (row.get("text") or "").strip()
        if not txt:
            continue

        # Keep real numbers & entities intact for world-knowledge bigrams and episodes
        ids = [min(t, vocab_cap - 1) for t in tok.encode(txt, add_special_tokens=False)]
        if skipped < skip_tokens:
            skipped += len(ids)
            if skipped >= skip_tokens:
                print(f"  [Worker {worker_id}] Fast-forwarded {skipped:,} already-ingested tokens in {time.perf_counter()-t0:.1f}s.", flush=True)
                t0 = time.perf_counter()
            continue

        # Extract encyclopedic definition/mechanism episodes into episode_bank
        if ep_stored < max_fact_episodes:
            for ep in extract_fact_episodes(txt):
                ep_ids = [min(t, vocab_cap - 1) for t in tok.encode(ep, add_special_tokens=False)]
                if 10 <= len(ep_ids) <= 256:
                    proc.stdin.write("LEARN w " + " ".join(map(str, ep_ids)) + "\n")
                    proc.stdin.flush()
                    proc.stdout.readline()
                    ep_stored += 1
                    if ep_stored >= max_fact_episodes:
                        break

        buf.extend(ids)
        while len(buf) >= 4096 and ingested < target_tokens:
            chunk = buf[:4096]
            buf = buf[4096:]
            proc.stdin.write("LEARN_STREAM w " + " ".join(map(str, chunk)) + "\n")
            proc.stdin.flush()
            proc.stdout.readline()
            ingested += len(chunk)
            if ingested % 10_000_000 < 4096:
                dt = time.perf_counter() - t0
                tot_pos = skip_tokens + ingested
                print(f"  [Worker {worker_id}] +{ingested:,}/{target_tokens:,} new (total {tot_pos:,} tok, {ep_stored:,} fact eps @ {ingested/max(1e-3,dt):.0f} tok/s)", flush=True)
            if ingested >= next_save:
                proc.stdin.write(f"SAVE w {out_shard}\n")
                proc.stdin.flush()
                proc.stdout.readline()
                print(f"  [Auto-Save @ total {skip_tokens + ingested:,} tok, {ep_stored:,} fact eps] -> {out_shard}", flush=True)
                next_save += save_every
        if ingested >= target_tokens:
            break

    proc.stdin.write(f"SAVE w {out_shard}\n")
    proc.stdin.flush()
    proc.stdout.readline()
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()
    return worker_id, ingested


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--base", default="cartridges/pmad_fineweb_100m_v152064.pmad")
    p.add_argument("--out", default="cartridges/pmad_fineweb_1b_v152064.pmad")
    p.add_argument("--tokens", type=int, default=900_000_000, help="New tokens to ingest")
    p.add_argument("--skip-tokens", type=int, default=100_000_000, help="Tokens already in --base to skip")
    p.add_argument("--save-every", type=int, default=100_000_000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    p.add_argument("--n-spin", type=int, default=32, help="SU(2)^k spinor channels (32=128 osc, 64=256 osc)")
    p.add_argument("--max-fact-episodes", type=int, default=350_000, help="Max encyclopedic fact episodes to store in episode_bank")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t_start = time.perf_counter()

    if args.workers == 1:
        wid, cnt = worker_ingest(
            0, 1, args.tokens, args.daemon, args.base, args.out,
            args.tokenizer, args.vocab_cap, args.skip_tokens, args.save_every,
            args.n_spin, args.max_fact_episodes
        )
        print(f"All done ({cnt:,} new tokens, {args.skip_tokens + cnt:,} total) in {(time.perf_counter() - t_start)/60.0:.1f} min.")
        return

    per_worker = args.tokens // args.workers
    skip_per_worker = args.skip_tokens // args.workers
    per_worker_eps = args.max_fact_episodes // args.workers
    tmp_dir = args.out + ".shards"
    os.makedirs(tmp_dir, exist_ok=True)
    shard_paths = [os.path.join(tmp_dir, f"shard_{i}.pmad") for i in range(args.workers)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(worker_ingest, i, args.workers, per_worker, args.daemon,
                      args.base, shard_paths[i], args.tokenizer, args.vocab_cap,
                      skip_per_worker, args.save_every, args.n_spin, per_worker_eps)
            for i in range(args.workers)
        ]
        for f in futs:
            wid, cnt = f.result()
            print(f"Worker {wid} finished ({cnt:,} tokens).", flush=True)

    proc = subprocess.Popen([args.daemon], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    proc.stdout.readline()
    proc.stdin.write(f"LOAD dst {shard_paths[0]}\n"); proc.stdin.flush(); proc.stdout.readline()
    for i in range(1, args.workers):
        proc.stdin.write(f"LOAD src {shard_paths[i]}\n"); proc.stdin.flush(); proc.stdout.readline()
        proc.stdin.write("MERGE dst src\n"); proc.stdin.flush(); proc.stdout.readline()
    proc.stdin.write(f"SAVE dst {args.out}\n"); proc.stdin.flush()
    print("Saved merged cartridge:", proc.stdout.readline().strip(), flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.terminate()

    print(f"All done in {(time.perf_counter() - t_start)/60.0:.1f} min.")
    os._exit(0)


if __name__ == "__main__":
    main()

