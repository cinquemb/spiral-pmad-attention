#!/usr/bin/env python3
"""
train_wiki_qwen_pmad.py
Ingests local WikiText-103 Parquet shards (train-00000-of-00002.parquet, train-00001-of-00002.parquet)
with Qwen/Qwen2.5-1.5B (V = 152,064) into cartridges/pmad_wiki_qwen_v152064.pmad (~35 seconds).
"""

import argparse
import glob
import os
import subprocess
import time
import pyarrow.parquet as pq
from transformers import AutoTokenizer

V = 152064

def send(proc, cmd: str) -> str:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip()

def main():
    p = argparse.ArgumentParser(description="Ingest local Parquet shards into a 152k Qwen2.5 .pmad cartridge")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--out", default="cartridges/pmad_wiki_qwen_v152064.pmad")
    p.add_argument("--max-tokens", type=int, default=8000000)
    args = p.parse_args()

    shards = sorted(glob.glob("train-*.parquet"))
    if not shards:
        raise FileNotFoundError("No train-*.parquet files found in current directory")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    proc = subprocess.Popen(["./pmad_daemon"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    print(proc.stdout.readline().strip())
    print(send(proc, f"INIT wiki {V} 128"))

    total_articles = 0
    total_toks = 0
    t0 = time.time()
    cur_title = ""
    cur_lines = []

    def flush_article():
        nonlocal total_articles, total_toks
        if not cur_lines:
            return
        body = "\n".join(cur_lines).strip()
        if len(body) < 120:
            return
        passage = (f"User: Tell me about {cur_title}.\nAssistant: {body[:2200]}\n\n"
                   if cur_title else f"{body[:2200]}\n\n")
        ids = [min(i, V - 1) for i in tok.encode(passage, add_special_tokens=False)]
        if len(ids) >= 16:
            send(proc, "LEARN wiki " + " ".join(map(str, ids)))
            total_articles += 1
            total_toks += len(ids)
            if total_articles % 500 == 0:
                dt = time.time() - t0
                print(f"  [{total_articles:,} articles] {total_toks:,} tokens ({total_toks / max(1e-3, dt):,.0f} tok/s)")

    for shard in shards:
        print(f"Reading {shard}...")
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=2048):
            col = batch.column(0).to_pylist()
            for raw in col:
                line = (raw or "").strip()
                if not line:
                    continue
                if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
                    flush_article()
                    cur_title = line.strip("= ").strip()
                    cur_lines = []
                    if total_toks >= args.max_tokens:
                        break
                else:
                    cur_lines.append(line)
            if total_toks >= args.max_tokens:
                break
        if total_toks >= args.max_tokens:
            break

    flush_article()
    print(send(proc, f"SAVE wiki {args.out}"))
    send(proc, "QUIT")
    proc.terminate()
    print(f"\nDone! Saved Qwen2.5 Wiki cartridge: {args.out} ({total_articles:,} articles, {total_toks:,} tokens)")

if __name__ == "__main__":
    main()
