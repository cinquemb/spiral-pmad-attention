#!/usr/bin/env python3
"""
ingest_mmlu_native.py
Ingests all `cais/mmlu` (`auxiliary_train`) multiple-choice Q&A pairs via pmad_daemon's
native forward-only `LEARN` (`ingest_tokens`), updating SU(2)^32 spinors, sideband rotors,
Top-2 MoE experts, and RG n-gram basins in ~60 seconds on a single CPU thread.
"""

import argparse
import subprocess
import tempfile
from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description="Native PMAD LEARN episodic ingestion for MMLU auxiliary_train")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--cart", default="cartridges/pmad_philosophy_sem_v152064.pmad", help="Input .pmad cartridge")
    p.add_argument("--out", default="cartridges/pmad_gsm8k_mmlu_unified_v152064.pmad", help="Output .pmad cartridge")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    proc = subprocess.Popen(
        [args.daemon, f"target:{args.cart}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    print("Daemon:", proc.stdout.readline().strip())
    proc.stdin.write("CLEAR_EPISODES target\n")
    proc.stdin.flush()
    print("Cleared prior episodes:", proc.stdout.readline().strip())

    stored = 0
    with tempfile.TemporaryDirectory(prefix="pmad_mmlu_full_") as tmp:
        mmlu = load_dataset("cais/mmlu", "all", split="auxiliary_train", cache_dir=tmp)
        print(f"Ingesting {len(mmlu):,} MMLU auxiliary_train Q&A episodes via native PMAD LEARN...")
        for idx, row in enumerate(mmlu, 1):
            q = row["question"].strip()
            ans_txt = row["choices"][int(row["answer"])].strip()
            ep = f"Question: {q}\nAnswer: {ans_txt}\n\n"
            ids = [min(t, args.vocab_cap - 1) for t in tok.encode(ep, add_special_tokens=False)]
            if 8 <= len(ids) <= 2048:
                proc.stdin.write("LEARN target " + " ".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                proc.stdout.readline()
                stored += 1
            if idx % 20000 == 0:
                print(f"  Ingested {idx:,}/{len(mmlu):,} rows ({stored:,} episodes stored)...", flush=True)

    proc.stdin.write(f"SAVE target {args.out}\n")
    proc.stdin.flush()
    print(f"Saved ({stored:,} episodes):", proc.stdout.readline().strip())
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()


if __name__ == "__main__":
    main()
