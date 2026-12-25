#!/usr/bin/env python3
"""
train_dialogue_pmad.py
Streams public Chat / Reasoning / Lean 4 SFT datasets (streaming=True, ~0 disk usage)
and imprints dialogue transitions (`User: ... \nAssistant: ...`) into a .pmad cartridge.

Usage:
  pip install datasets transformers
  # Create a fresh dialogue cartridge from Alpaca + OpenAssistant + Lean-Workbook:
  python3 train_dialogue_pmad.py --out cartridges/pmad_chat_base_v131072.pmad --max-examples 80000

  # Or seed from your existing Qwen2.5-1.5B distilled cartridge so it keeps Qwen's semantic spinors:
  python3 train_dialogue_pmad.py \
    --base-cart cartridges/pmad_qwen_qwen2_5_1_5b_v131072.pmad \
    --out cartridges/pmad_chat_base_v131072.pmad \
    --max-examples 80000
"""

import argparse
import os
import subprocess
import time
from datasets import load_dataset
from transformers import AutoTokenizer

V = 131072

def send(proc, cmd: str) -> str:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip()

def iter_dialogue_turns(max_per_dataset: int):
    """Yields formatted `User: ...\nAssistant: ...\n` strings from streaming HF SFT datasets."""
    # 1. tatsu-lab/alpaca (clean general instruction-following)
    try:
        ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        count = 0
        for row in ds:
            inst = (row.get("instruction") or "").strip()
            inp  = (row.get("input") or "").strip()
            out  = (row.get("output") or "").strip()
            if not inst or not out:
                continue
            user_msg = f"{inst}\n{inp}".strip() if inp else inst
            yield f"User: {user_msg}\nAssistant: {out}\n\n"
            count += 1
            if count >= max_per_dataset:
                break
    except Exception as e:
        print(f"[warn] Alpaca stream skipped: {e}")

    # 2. HuggingFaceH4/ultrachat_200k (multi-turn natural conversation)
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        count = 0
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            parts = []
            for m in msgs[:4]:  # Cap at 2 turns per dialogue to keep context crisp
                role = "User" if m.get("role") == "user" else "Assistant"
                content = (m.get("content") or "").strip()
                if content:
                    parts.append(f"{role}: {content}")
            if len(parts) >= 2:
                yield "\n".join(parts) + "\n\n"
                count += 1
                if count >= max_per_dataset:
                    break
    except Exception as e:
        print(f"[warn] UltraChat stream skipped: {e}")

    # 3. internlm/Lean-Workbook (formal Lean 4 theorem & proof Q&A)
    try:
        ds = load_dataset("internlm/Lean-Workbook", split="train", streaming=True)
        count = 0
        for row in ds:
            nl = (row.get("natural_language_statement") or "").strip()
            fl = (row.get("formal_statement") or "").strip()
            proof = (row.get("proof") or "").strip()
            if fl and proof:
                q = f"Prove in Lean 4: {nl}\n{fl}".strip() if nl else f"Prove in Lean 4:\n{fl}"
                yield f"User: {q}\nAssistant: {proof}\n\n"
                count += 1
                if count >= max_per_dataset:
                    break
    except Exception as e:
        print(f"[warn] Lean-Workbook stream skipped: {e}")

def main():
    p = argparse.ArgumentParser(description="Stream dialogue SFT datasets into a .pmad cartridge")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B", help="HF tokenizer ID")
    p.add_argument("--base-cart", default="", help="Optional existing .pmad cartridge to adapt")
    p.add_argument("--out", default="cartridges/pmad_chat_base_v131072.pmad", help="Output .pmad path")
    p.add_argument("--max-examples", type=int, default=60000, help="Total dialogue examples across datasets")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"Loading tokenizer: {args.tokenizer}...")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    proc = subprocess.Popen(
        ["./pmad_daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    print(proc.stdout.readline().strip())

    if args.base_cart and os.path.exists(args.base_cart):
        print(f"Seeding dialogue cartridge from: {args.base_cart}")
        print(send(proc, f"LOAD chat {args.base_cart}"))
    else:
        print(f"Initializing fresh dialogue cartridge (V={V}, N_osc=128)")
        print(send(proc, f"INIT chat {V} 128"))

    per_ds = max(1000, args.max_examples // 3)
    buf = []
    total_toks = 0
    total_ex = 0
    t0 = time.time()

    for dialogue in iter_dialogue_turns(per_ds):
        ids = [min(i, V - 1) for i in tok.encode(dialogue, add_special_tokens=False)]
        if len(ids) < 4:
            continue
        buf.extend(ids)
        total_ex += 1

        if len(buf) >= 250_000:
            send(proc, "LEARN chat " + " ".join(map(str, buf)))
            total_toks += len(buf)
            buf.clear()
            dt = time.time() - t0
            print(f"  [{total_ex:,} dialogues] {total_toks:,} tokens ingested ({total_toks / max(1e-3, dt):,.0f} tok/s)")

    if len(buf) >= 2:
        send(proc, "LEARN chat " + " ".join(map(str, buf)))
        total_toks += len(buf)

    print(send(proc, f"SAVE chat {args.out}"))
    send(proc, "QUIT")
    proc.terminate()
    print(f"\nDone! Saved dialogue-trained cartridge: {args.out} ({total_ex:,} dialogues, {total_toks:,} tokens).")

if __name__ == "__main__":
    main()
