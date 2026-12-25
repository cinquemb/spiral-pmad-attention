#!/usr/bin/env python3
"""
upgrade_qwen_cartridges.py
Upgrades existing Qwen2.5 .pmad cartridges with true directional next-token
transitions from local WikiText-103 parquet + ../PMAD-lean/ files (zero HF weight downloads),
saving to separate `_tuned` cartridges so base distilled files stay untouched.
"""

import os
import subprocess
import time
import pyarrow.parquet as pq
from transformers import AutoTokenizer

V = 131072
GENERAL_BASE  = "cartridges/pmad_qwen_qwen2_5_1_5b_v131072.pmad"
GENERAL_TUNED = "cartridges/pmad_qwen_general_tuned_v131072.pmad"

KIMINA_BASE   = "cartridges/pmad_ai_mo_kimina_prover_preview_distill_1_5b_v131072.pmad"
KIMINA_TUNED  = "cartridges/pmad_kimina_lean_tuned_v131072.pmad"

def send(proc, cmd: str) -> str:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip()

def main():
    print("Loading Qwen2.5 tokenizer (cached locally)...")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", trust_remote_code=True)

    proc = subprocess.Popen(
        ["./pmad_daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    print(proc.stdout.readline().strip())

    # 1. Upgrade General Cartridge on local WikiText-103 parquet (15M tokens) -> separate _tuned file
    if os.path.exists(GENERAL_BASE) and os.path.exists("train-00000-of-00002.parquet"):
        print(f"\n[1/2] Loading {GENERAL_BASE} and streaming WikiText-103 -> {GENERAL_TUNED}...")
        print(send(proc, f"LOAD general {GENERAL_BASE}"))
        pf = pq.ParquetFile("train-00000-of-00002.parquet")
        buf = []
        total = 0
        t0 = time.time()
        for batch in pf.iter_batches(batch_size=512, columns=["text"]):
            for line in batch["text"].to_pylist():
                if not line:
                    continue
                ids = [min(i, V - 1) for i in tok.encode(line, add_special_tokens=False)]
                buf.extend(ids)
            if len(buf) >= 250_000:
                send(proc, "LEARN general " + " ".join(map(str, buf)))
                total += len(buf)
                buf.clear()
                dt = time.time() - t0
                print(f"      Ingested {total:,} WikiText tokens ({total / max(1e-3, dt):,.0f} tok/s)")
            if total >= 15_000_000:
                break
        if len(buf) >= 2:
            send(proc, "LEARN general " + " ".join(map(str, buf)))
            total += len(buf)
        print(send(proc, f"SAVE general {GENERAL_TUNED}"))

    # 2. Upgrade Kimina Prover Cartridge on ../PMAD-lean/ -> separate _tuned file
    if os.path.exists(KIMINA_BASE) and os.path.isdir("../PMAD-lean"):
        print(f"\n[2/2] Loading {KIMINA_BASE} and streaming ../PMAD-lean/ -> {KIMINA_TUNED}...")
        print(send(proc, f"LOAD kimina {KIMINA_BASE}"))
        all_lean = []
        for root, dirs, files in os.walk("../PMAD-lean"):
            dirs.sort()
            for fname in sorted(files):
                if fname.endswith(".lean"):
                    all_lean.append(os.path.join(root, fname))
        lake_files = [p for p in all_lean if "/.lake/" in p or "\\.lake\\" in p]
        repo_files = [p for p in all_lean if p not in set(lake_files)]
        print(f"      Found {len(lake_files)} Mathlib/Physlib + {len(repo_files)} PMADLean files")

        buf = []
        total = 0
        t0 = time.time()
        for idx, path in enumerate(lake_files, 1):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                ids = [min(i, V - 1) for i in tok.encode(f.read(), add_special_tokens=False)]
            buf.extend(ids)
            if len(buf) >= 250_000:
                send(proc, "LEARN kimina " + " ".join(map(str, buf)))
                total += len(buf)
                buf.clear()
                dt = time.time() - t0
                print(f"      [{idx}/{len(lake_files)}] {total:,} Lean tokens ({total / max(1e-3, dt):,.0f} tok/s)")
            if total >= 15_000_000:
                break
        if len(buf) >= 2:
            send(proc, "LEARN kimina " + " ".join(map(str, buf)))
            total += len(buf)
            buf.clear()

        # Dedicated final pass on PMADLean repo files so surprisal boost locks onto your theorems
        for path in repo_files:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                ids = [min(i, V - 1) for i in tok.encode(f.read(), add_special_tokens=False)]
            buf.extend(ids)
        if len(buf) >= 2:
            send(proc, "LEARN kimina " + " ".join(map(str, buf)))
            total += len(buf)
            print(f"      [PMADLean] Ingested {len(repo_files)} repo files (total: {total:,} tokens)")

        print(send(proc, f"SAVE kimina {KIMINA_TUNED}"))

    send(proc, "QUIT")
    proc.terminate()
    print("\nUpgrade complete! Saved separate _tuned cartridges.")

if __name__ == "__main__":
    main()
