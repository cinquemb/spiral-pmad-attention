#!/usr/bin/env python3
"""
train_reasoning_pmad.py
Streams 70B+ Chain-of-Thought (<think>...</think>) reasoning datasets
(open-thoughts/OpenThoughts-114k & AI-MO/NuminaMath-CoT) in streaming=True mode
into a dedicated .pmad cartridge at full 152,064 Qwen2.5 vocabulary.
"""

import argparse
import os
import subprocess
import time
from datasets import load_dataset
from transformers import AutoTokenizer

V = 152064

def send(proc, cmd: str) -> str:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip()

def iter_cot_traces(max_per_ds: int):
    # 1. open-thoughts/OpenThoughts-114k (DeepSeek-R1 671B verified <think>...</think> traces)
    try:
        ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
        cnt = 0
        for row in ds:
            convs = row.get("conversations") or []
            if len(convs) < 2:
                continue
            q = (convs[0].get("value") or "").strip()
            a = (convs[1].get("value") or "").strip()
            if q and a and len(a) <= 2200:
                yield f"User: {q}\nAssistant: {a}\n\n"
                cnt += 1
                if cnt >= max_per_ds:
                    break
    except Exception as e:
        print(f"[warn] OpenThoughts stream skipped: {e}")

    # 2. AI-MO/NuminaMath-CoT (step-by-step Olympiad math & formal proof reasoning)
    try:
        ds = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
        cnt = 0
        for row in ds:
            prob = (row.get("problem") or "").strip()
            sol = (row.get("solution") or "").strip()
            if prob and sol and len(sol) <= 2000:
                yield f"User: {prob}\nAssistant: <think>\n{sol}\n</think>\n\n"
                cnt += 1
                if cnt >= max_per_ds:
                    break
    except Exception as e:
        print(f"[warn] NuminaMath-CoT stream skipped: {e}")

def main():
    p = argparse.ArgumentParser(description="Distill 70B+ CoT <think> traces into a .pmad cartridge")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--out", default="cartridges/pmad_reasoning_v152064.pmad")
    p.add_argument("--max-examples", type=int, default=40000)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    proc = subprocess.Popen(["./pmad_daemon"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    print(proc.stdout.readline().strip())
    print(send(proc, f"INIT reasoning {V} 128"))

    per_ds = max(1000, args.max_examples // 2)
    total_ex = 0
    total_toks = 0
    t0 = time.time()

    for trace in iter_cot_traces(per_ds):
        ids = [min(i, V - 1) for i in tok.encode(trace, add_special_tokens=False)]
        if len(ids) < 12 or len(ids) > 512:
            continue
        # Feed individual traces (<=512 tokens) so each CoT problem imprints into episode_bank
        send(proc, "LEARN reasoning " + " ".join(map(str, ids)))
        total_ex += 1
        total_toks += len(ids)
        if total_ex % 500 == 0:
            dt = time.time() - t0
            print(f"  [{total_ex:,} CoT traces] {total_toks:,} tokens ({total_toks / max(1e-3, dt):,.0f} tok/s)")

    print(send(proc, f"SAVE reasoning {args.out}"))
    send(proc, "QUIT")
    proc.terminate()
    print(f"\nDone! Saved 70B CoT reasoning cartridge: {args.out} ({total_ex:,} traces, {total_toks:,} tokens)")

if __name__ == "__main__":
    main()
