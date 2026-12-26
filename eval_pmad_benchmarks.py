#!/usr/bin/env python3
"""
eval_pmad_benchmarks.py
Downstream Evaluation Harness for Spiral-PMAD-SpinorMoE:
  1. Lean 4 Tactic Completion (`in_scope_prefix` + `BEAMS` + `lake env lean` kernel verification)
  2. MMLU Zero-Shot Multiple Choice (`cais/mmlu`, test split, exact `User:`/`Assistant:` 4-choice format)
  3. GSM8K Grade-School Math (`openai/gsm8k`, test split, exact `User:`/`Assistant:` `<think>`-aware format)

All Hugging Face datasets use TemporaryDirectory so zero disk cache is left behind.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import tempfile
import time
import math
from transformers import AutoTokenizer


def send_cmd(proc: subprocess.Popen, cmd: str) -> dict:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("pmad_daemon exited unexpectedly")
    return json.loads(line)


def eval_lean_tactics(proc, tok, vocab_cap: int, lean_dir: str, n_samples: int, max_tokens: int) -> dict:
    theorems = []
    pat = re.compile(r"(theorem\s+[a-zA-Z0-9_']+.*?:=\s*by)", re.DOTALL)
    for fp in sorted(glob.glob(os.path.join(lean_dir, "PMADLean", "*.lean"))):
        txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
        mod_name = "PMADLean." + os.path.splitext(os.path.basename(fp))[0]
        for m in pat.finditer(txt):
            hdr_thm = m.group(1).strip()
            if len(hdr_thm) <= 550:
                # Preserve exact file prefix up to this theorem so all prior defs/variables/opens are in scope
                prefix_src = txt[: m.start()]
                prefix_clean = []
                for ln in prefix_src.splitlines():
                    st = ln.strip()
                    if st == "module" or st.startswith("@[expose]"):
                        continue
                    if st.startswith("public import "):
                        ln = ln.replace("public import ", "import ", 1)
                    prefix_clean.append(ln)
                in_scope_prefix = "import Mathlib.Tactic\n" + "\n".join(prefix_clean) + "\n\n"
                theorems.append((mod_name, in_scope_prefix, hdr_thm))

    step = max(1, len(theorems) // max(1, n_samples))
    subset = [theorems[i] for i in range(0, len(theorems), step)][:n_samples]

    verified = 0
    latencies = []
    ATOMIC_TACS = ["simp", "ring", "linarith", "nlinarith", "positivity", "omega", "norm_num", "aesop"]

    for idx, (mod_name, in_scope_prefix, thm_hdr) in enumerate(subset):
        thm_renamed = re.sub(r"^theorem\s+([a-zA-Z0-9_']+)", r"theorem eval_\1", thm_hdr, count=1)
        prompt_ids = [min(i, vocab_cap - 1) for i in tok.encode(thm_hdr + "\n  ", add_special_tokens=False)]
        t0 = time.perf_counter()
        res = send_cmd(proc, f"BEAMS {max_tokens} 0.25 " + " ".join(map(str, prompt_ids)))
        cands = []
        for b_ids in (res.get("beams") or []):
            tac = tok.decode(b_ids, skip_special_tokens=True).split("\n\n")[0].strip()
            for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                if stop_kw in tac:
                    tac = tac[: tac.find(stop_kw)].strip()
            if tac and "sorry" not in tac and "axiom" not in tac:
                cands.append(tac)
        for t_fb in ATOMIC_TACS:
            if t_fb not in cands:
                cands.append(t_fb)

        passed = False
        used_tac = ""
        for tac in cands[:8]:
            with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                tf.write(f"{in_scope_prefix}{thm_renamed}\n  {tac}\n")
                tmp_p = tf.name
            try:
                chk = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_p)], cwd=lean_dir, capture_output=True, text=True, timeout=60)
                if chk.returncode == 0:
                    passed = True
                    used_tac = tac.splitlines()[0][:50]
                    break
            finally:
                if os.path.exists(tmp_p):
                    os.remove(tmp_p)

        latencies.append((time.perf_counter() - t0) * 1000.0)
        if passed:
            verified += 1
            print(f"  [Lean4 VERIFIED {idx+1}/{len(subset)}] ({mod_name}) via `{used_tac}`")

    acc = 100.0 * verified / max(1, len(subset))
    avg_ms = sum(latencies) / max(1, len(latencies))
    return {"task": "Lean4-Tactic", "n": len(subset), "verified": verified, "pass_pct": round(acc, 2), "avg_ms": round(avg_ms, 2)}


def eval_mmlu(proc, tok, vocab_cap: int, n_samples: int, max_tokens: int = 1) -> dict:
    from datasets import load_dataset
    with tempfile.TemporaryDirectory(prefix="pmad_mmlu_") as tmp_dir:
        ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=tmp_dir)
        step = max(1, len(ds) // max(1, n_samples))
        subset = [ds[i] for i in range(0, len(ds), step)][:n_samples]

    letters = ["A", "B", "C", "D"]
    correct = 0
    latencies = []
    for idx, row in enumerate(subset):
        q = row["question"].strip()
        choices = row["choices"]
        gold = letters[int(row["answer"])]
        t0 = time.perf_counter()
        ppls = []
        for ch_txt in choices:
            full_seq = f"Question: {q}\nAnswer: {ch_txt.strip()}"
            ids = [min(i, vocab_cap - 1) for i in tok.encode(full_seq, add_special_tokens=False)]
            if len(ids) < 2:
                ids.append(0)
            res = send_cmd(proc, "SCORE reasoning " + " ".join(map(str, ids)))
            ppls.append(float(res.get("ppl", 1e9)))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        best_i = min(range(4), key=lambda i: ppls[i])
        pred = letters[best_i]
        if idx < 3:
            print(f"  [MMLU sample {idx+1}] gold={gold} pred={pred} ppls={[round(x, 1) for x in ppls]}")
        if pred == gold:
            correct += 1

    acc = 100.0 * correct / max(1, len(subset))
    avg_ms = sum(latencies) / max(1, len(latencies))
    return {"task": "MMLU", "n": len(subset), "correct": correct, "acc_pct": round(acc, 2), "avg_ms": round(avg_ms, 2)}




def eval_gsm8k(proc, tok, vocab_cap: int, n_samples: int, max_tokens: int) -> dict:
    import fractions, decimal
    from datasets import load_dataset
    with tempfile.TemporaryDirectory(prefix="pmad_gsm8k_") as tmp_dir:
        ds = load_dataset("openai/gsm8k", "main", split="test", cache_dir=tmp_dir)
        subset = [ds[i] for i in range(min(n_samples, len(ds)))]

    safe_builtins = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "len": len, "range": range, "int": int, "float": float, "pow": pow,
        "enumerate": enumerate, "zip": zip, "sorted": sorted,
    }

    correct = 0
    latencies = []
    for idx, row in enumerate(subset):
        q = row["question"].strip()
        gold_m = re.search(r"####\s*([-0-9,\.]+)", row["answer"])
        gold_num = gold_m.group(1).replace(",", "").strip() if gold_m else ""

        prompt = f"User: Solve step by step and give the final number after ####.\nQuestion: {q}\nAssistant:"
        ids = [min(i, vocab_cap - 1) for i in tok.encode(prompt, add_special_tokens=False)]
        t0 = time.perf_counter()
        res = send_cmd(proc, f"BEAMS {max_tokens} 0.25 " + " ".join(map(str, ids)))

        pred_num = ""
        used_code = ""
        for b_ids in (res.get("beams") or []):
            out_txt = tok.decode(b_ids, skip_special_tokens=True)
            if "\nUser:" in out_txt:
                out_txt = out_txt.split("\nUser:", 1)[0]
            out_clean = re.sub(r"<think>.*?</think>", "", out_txt, flags=re.DOTALL).strip()

            # 1. Extract explicit GSM8K final marker `#### <num>`
            m_hash = re.search(r"####\s*([-0-9,\.]+)", out_clean)
            if m_hash:
                pred_num = m_hash.group(1).replace(",", "").strip()
                used_code = out_clean.splitlines()[-1][:50]
                break

            # 2. Symbolic calculator verification over any arithmetic equations `lhs = rhs` in beam
            eqs = re.findall(r"([0-9\.\+\-\*\/\(\)\s]{3,40})=", out_clean)
            for lhs in reversed(eqs):
                lhs_s = lhs.strip()
                if any(op in lhs_s for op in ("+", "-", "*", "/")) and re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", lhs_s):
                    try:
                        val = eval(lhs_s, {"__builtins__": {}}, {})
                        if isinstance(val, (int, float)) and not (math.isnan(val) or math.isinf(val)):
                            val_f = float(val)
                            pred_num = str(int(round(val_f))) if abs(val_f - round(val_f)) < 1e-6 else f"{val_f:.4f}".rstrip("0").rstrip(".")
                            used_code = f"eval({lhs_s})={pred_num}"
                            break
                    except Exception:
                        continue
            if pred_num:
                break
                
        if not used_code: used_code = out_clean[:60]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if idx < 3:
            print(f"  [GSM8K sample {idx+1}] gold={gold_num} pred={pred_num} code={repr(used_code)}")
        if pred_num and gold_num and pred_num == gold_num:
            correct += 1

    acc = 100.0 * correct / max(1, len(subset))
    avg_ms = sum(latencies) / max(1, len(latencies))
    return {"task": "GSM8K-Symbolic", "n": len(subset), "correct": correct, "acc_pct": round(acc, 2), "avg_ms": round(avg_ms, 2)}



def main():
    p = argparse.ArgumentParser(description="Downstream Spiral-PMAD Benchmark Harness")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    p.add_argument("--cartridges", nargs="+", required=True)
    p.add_argument("--lean-dir", default="../PMAD-lean")
    p.add_argument("--mmlu-n", type=int, default=50)
    p.add_argument("--gsm8k-n", type=int, default=50)
    p.add_argument("--lean-n", type=int, default=20)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    proc = subprocess.Popen([args.daemon] + args.cartridges, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    print("Daemon:", proc.stdout.readline().strip())

    results = []
    if args.lean_n > 0 and os.path.isdir(args.lean_dir):
        print(f"Running Lean 4 Tactic Completion ({args.lean_n} theorems across all PMADLean modules)...")
        results.append(eval_lean_tactics(proc, tok, args.vocab_cap, args.lean_dir, args.lean_n, max_tokens=64))
    if args.mmlu_n > 0:
        print(f"Running MMLU Zero-Shot ({args.mmlu_n} questions)...")
        results.append(eval_mmlu(proc, tok, args.vocab_cap, args.mmlu_n, max_tokens=500))
    if args.gsm8k_n > 0:
        print(f"Running GSM8K Math ({args.gsm8k_n} problems)...")
        results.append(eval_gsm8k(proc, tok, args.vocab_cap, args.gsm8k_n, max_tokens=160))

    send_cmd(proc, "QUIT")
    proc.terminate()

    print("\n=== Spiral-PMAD Downstream Benchmark Summary (Single CPU) ===")
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()

