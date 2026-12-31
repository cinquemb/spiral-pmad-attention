#!/usr/bin/env python3
"""
ingest_100m_fineweb.py
Streams up to 1B+ Qwen/Qwen2.5-1.5B tokens from HuggingFaceFW/fineweb-edu
(streaming=True, 0 MB SSD usage) using LEARN_STREAM, with --skip-tokens resume
support and periodic auto-checkpointing.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datasets import load_dataset
from transformers import AutoTokenizer
import re

INC_CUES = re.compile(
    r"\b(more than|in total|altogether|combined|plus|add|added|more|per|each|every|times|multipl\w*|increas\w*|earn\w*|sell\w*|sold|makes?|buy\w*|bought|puts?|gain\w*|both)\b",
    re.IGNORECASE,
)
DEC_CUES = re.compile(
    r"\b(less than|fewer than|minus|subtract\w*|eat\w*|ate|use\w*|used|spend\w*|spent|left|remain\w*|split\w*|divid\w*|los[et]\w*|lost|gave|give\w*|shar\w*|off|discount\w*|reduc\w*|decreas\w*)\b",
    re.IGNORECASE,
)
TOK_PAT = re.compile(
    r"(?P<cur>\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"|(?P<pct>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%)"
    r"|(?P<num>(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_]))"
)

class GlobalDelex:
    def __init__(self, start_c: int = 0, start_p: int = 0, start_v: int = 0):
        self.c_i = start_c
        self.p_i = start_p
        self.v_i = start_v

    def __call__(self, txt: str) -> str:
        txt_s = txt.strip()
        if not txt_s or not TOK_PAT.search(txt_s):
            return txt_s
        def repl_t(m):
            if m.group("cur"):
                nm = f"CUR_{self.c_i}"; self.c_i += 1; return nm
            if m.group("pct"):
                nm = f"PCT_{self.p_i}"; self.p_i += 1; return nm
            nm = f"VAL_{self.v_i}"; self.v_i += 1; return nm
        delex = TOK_PAT.sub(repl_t, txt_s)
        tags = []
        if INC_CUES.search(txt_s):
            tags.append("OP_INC")
        if DEC_CUES.search(txt_s):
            tags.append("OP_DEC")
        prefix = (" ".join(tags) + " ") if tags else ""
        return prefix + delex


def delex_fineweb_doc(txt: str) -> str:
    txt_s = txt.strip()
    if not txt_s or not TOK_PAT.search(txt_s):
        return txt_s
    c_i = p_i = v_i = 0
    def repl_t(m):
        nonlocal c_i, p_i, v_i
        if m.group("cur"):
            nm = f"CUR_{c_i}"; c_i += 1; return nm
        if m.group("pct"):
            nm = f"PCT_{p_i}"; p_i += 1; return nm
        nm = f"VAL_{v_i}"; v_i += 1; return nm
    delex = TOK_PAT.sub(repl_t, txt_s)
    tags = []
    if INC_CUES.search(txt_s):
        tags.append("OP_INC")
    if DEC_CUES.search(txt_s):
        tags.append("OP_DEC")
    prefix = (" ".join(tags) + " ") if tags else ""
    return prefix + delex

def worker_ingest(worker_id: int, num_workers: int, target_tokens: int,
                  daemon_bin: str, base_cart: str, out_shard: str,
                  tokenizer_name: str, vocab_cap: int,
                  skip_tokens: int = 0, save_every: int = 100_000_000, n_spin: int = 32):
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
    next_save = save_every
    t0 = time.perf_counter()
    buf = []
    delex_fn = GlobalDelex(start_v=worker_id * 10_000_000)
    for row in ds_shard:
        txt = (row.get("text") or "").strip()
        txt = delex_fn(txt)
        #txt = delex_fineweb_doc(txt)
        if not txt:
            continue
        ids = [min(t, vocab_cap - 1) for t in tok.encode(txt, add_special_tokens=False)]
        if skipped < skip_tokens:
            skipped += len(ids)
            if skipped >= skip_tokens:
                print(f"  [Worker {worker_id}] Fast-forwarded {skipped:,} already-ingested tokens in {time.perf_counter()-t0:.1f}s.", flush=True)
                t0 = time.perf_counter()
            continue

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
                print(f"  [Worker {worker_id}] +{ingested:,}/{target_tokens:,} new (total {tot_pos:,} tok @ {ingested/max(1e-3,dt):.0f} tok/s)", flush=True)
            if ingested >= next_save:
                proc.stdin.write(f"SAVE w {out_shard}\n")
                proc.stdin.flush()
                proc.stdout.readline()
                print(f"  [Auto-Save @ total {skip_tokens + ingested:,} tok] -> {out_shard}", flush=True)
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
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t_start = time.perf_counter()

    if args.workers == 1:
        wid, cnt = worker_ingest(
            0, 1, args.tokens, args.daemon, args.base, args.out,
            args.tokenizer, args.vocab_cap, args.skip_tokens, args.save_every, args.n_spin
        )
        print(f"All done ({cnt:,} new tokens, {args.skip_tokens + cnt:,} total) in {(time.perf_counter() - t_start)/60.0:.1f} min.")
        return

    per_worker = args.tokens // args.workers
    skip_per_worker = args.skip_tokens // args.workers
    tmp_dir = args.out + ".shards"
    os.makedirs(tmp_dir, exist_ok=True)
    if True:
        shard_paths = [os.path.join(tmp_dir, f"shard_{i}.pmad") for i in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(worker_ingest, i, args.workers, per_worker, args.daemon,
                          args.base, shard_paths[i], args.tokenizer, args.vocab_cap,
                          skip_per_worker, args.save_every, args.n_spin)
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
