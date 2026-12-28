#!/usr/bin/env python3
"""
train_philosophy_pmad.py
Streams classic philosophy & metaphysics works (Plato, Aristotle, Spinoza, Kant,
Marcus Aurelius, Nietzsche, Schopenhauer, etc.) on top of a semantic SU(2)^32
cartridge (`--base-cart`) with content-specific `User:` cues so `FUNCTOR_MAP`
and `SCORE` retrieve distinct philosophical attractors cleanly.
"""

import argparse
import os
import re
import subprocess
import tempfile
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
    p.add_argument("--base-cart", default="cartridges/pmad_semantic_v152064.pmad", help="Semantic base .pmad cartridge")
    p.add_argument("--out", default="cartridges/pmad_philosophy_sem_v152064.pmad")
    p.add_argument("--max-tokens", type=int, default=4000000)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    start_args = ["./pmad_daemon"]
    if args.base_cart and os.path.isfile(args.base_cart):
        start_args.append(f"philosophy:{args.base_cart}")
    proc = subprocess.Popen(start_args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    ready = proc.stdout.readline().strip()
    print(ready)
    if '"loaded":0' in ready:
        print(send(proc, f"INIT philosophy {V} 128"))
    else:
        print(send(proc, "CLEAR_EPISODES philosophy"))

    total_chunks = 0
    total_toks = 0
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="pmad_phil_") as tmp_dir:
        ds = load_dataset("sedthh/gutenberg_english", split="train", streaming=True, cache_dir=tmp_dir)
        for row in ds:
            meta_raw = str(row.get("METADATA") or "")
            meta = (meta_raw + " " + str(row.get("TEXT") or "")[:600]).lower()
            if not any(k in meta for k in PHIL_KEYWORDS):
                continue

            # Extract clean work/author title hint from metadata if present
            title_m = re.search(r"title['\"]?\s*:\s*['\"]([^'\"]{3,80})", meta_raw, re.IGNORECASE)
            topic_tag = title_m.group(1).strip() if title_m else "philosophy and metaphysics"

            text = (row.get("TEXT") or "").strip()
            body = text[2000:60000]
            for start in range(0, len(body), 1800):
                chunk = body[start : start + 1800].strip()
                if len(chunk) < 200:
                    continue
                # Use the passage's opening sentence + work title as the User: spinor cue
                first_sent = re.split(r"(?<=[.?!])\s+", chunk, maxsplit=1)[0][:180].replace(":", " ")
                passage = f"User: {topic_tag} — {first_sent}\nAssistant: {chunk}\n\n"
                ids = [min(i, V - 1) for i in tok.encode(passage, add_special_tokens=False)]
                if 24 <= len(ids) <= 2048:
                    send(proc, "LEARN philosophy " + " ".join(map(str, ids)))
                    total_chunks += 1
                    total_toks += len(ids)
                    if total_chunks % 250 == 0:
                        dt = time.time() - t0
                        print(f"  [{total_chunks:,} passages] {total_toks:,} tokens ({total_toks / max(1e-3, dt):,.0f} tok/s)", flush=True)
                    if total_toks >= args.max_tokens:
                        break
            if total_toks >= args.max_tokens:
                break

    print(send(proc, f"SAVE philosophy {args.out}"))
    send(proc, "QUIT")
    proc.terminate()
    print(f"\nDone! Saved semantic philosophy cartridge: {args.out} ({total_chunks:,} passages, {total_toks:,} tokens)")

if __name__ == "__main__":
    main()

