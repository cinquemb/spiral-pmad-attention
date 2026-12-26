#!/usr/bin/env python3
"""
train_philosophy_pmad.py
Streams classic philosophy & metaphysics works (Plato, Aristotle, Spinoza, Kant,
Marcus Aurelius, Nietzsche, Schopenhauer, etc.) in streaming=True mode with Qwen/Qwen2.5-1.5B
into cartridges/pmad_philosophy_v152064.pmad (~2 minutes, ~650 MB RAM).
"""

import argparse
import os
import subprocess
import time
from datasets import load_dataset
from transformers import AutoTokenizer

V = 152064

PHIL_KEYWORDS = (
    "plato", "aristotle", "spinoza", "kant", "nietzsche", "schopenhauer",
    "aurelius", "descartes", "hume", "leibniz", "hegel", "metaphysics",
    "ethics", "republic", "meditations", "critique", "philosophy", "epistemology",
    "consciousness", "universe", "truth", "being", "existence", "reason"
)

def send(proc, cmd: str) -> str:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip()

def main():
    p = argparse.ArgumentParser(description="Stream philosophy texts into a 152k Qwen2.5 .pmad cartridge")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--out", default="cartridges/pmad_philosophy_v152064.pmad")
    p.add_argument("--max-tokens", type=int, default=4000000)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    proc = subprocess.Popen(["./pmad_daemon"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    print(proc.stdout.readline().strip())
    print(send(proc, f"INIT philosophy {V} 128"))

    total_chunks = 0
    total_toks = 0
    t0 = time.time()

    # Stream Project Gutenberg English books & filter for philosophy/metaphysics works
    ds = load_dataset("sedthh/gutenberg_english", split="train", streaming=True)
    for row in ds:
        meta = (str(row.get("METADATA") or "") + " " + str(row.get("TEXT") or "")[:600]).lower()
        if not any(k in meta for k in PHIL_KEYWORDS):
            continue
        text = (row.get("TEXT") or "").strip()
        # Skip boilerplate Gutenberg header/footer and slice into 1,800-char passages
        body = text[2000:60000]
        for start in range(0, len(body), 1800):
            chunk = body[start : start + 1800].strip()
            if len(chunk) < 200:
                continue
            passage = f"User: Reflect deeply on philosophy, being, and the nature of the universe.\nAssistant: {chunk}\n\n"
            ids = [min(i, V - 1) for i in tok.encode(passage, add_special_tokens=False)]
            if len(ids) >= 24:
                send(proc, "LEARN philosophy " + " ".join(map(str, ids)))
                total_chunks += 1
                total_toks += len(ids)
                if total_chunks % 250 == 0:
                    dt = time.time() - t0
                    print(f"  [{total_chunks:,} passages] {total_toks:,} tokens ({total_toks / max(1e-3, dt):,.0f} tok/s)")
                if total_toks >= args.max_tokens:
                    break
        if total_toks >= args.max_tokens:
            break

    print(send(proc, f"SAVE philosophy {args.out}"))
    send(proc, "QUIT")
    proc.terminate()
    print(f"\nDone! Saved philosophy cartridge: {args.out} ({total_chunks:,} passages, {total_toks:,} tokens)")

if __name__ == "__main__":
    main()
