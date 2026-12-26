#!/usr/bin/env python3
"""
ingest_nl_lean_datasets.py
Downloads external (informal English math statement, formal Lean 4 theorem + proof) pairs
from ProofNet / miniF2F-lean4 / NuminaMath-LEAN into a TemporaryDirectory (auto-cleaned on exit)
and ingests them into a .pmad cartridge via pmad_daemon's LEARN command so /asklean
resonates with broader mathematical prose and pulls verified proof bodies via FUNCTOR_MAP.
"""

import argparse
import re
import subprocess
import tempfile
from datasets import load_dataset
from transformers import AutoTokenizer

def extract_nl_lean_pairs(ds) -> list[tuple[str, str]]:
    pairs = []
    nl_keys = ("informal_statement", "informal_prefix", "problem", "nl_statement", "question", "statement")
    lean_keys = ("formal_statement", "lean4_statement", "formal_prefix", "lean_statement", "header_and_statement", "code")
    proof_keys = ("formal_proof", "proof", "lean4_proof", "tactics", "solution_lean")

    for row in ds:
        nl_txt = ""
        for k in nl_keys:
            if k in row and isinstance(row[k], str) and len(row[k].strip()) >= 12:
                nl_txt = row[k].strip()
                break

        lean_txt = ""
        for k in lean_keys:
            if k in row and isinstance(row[k], str) and ("theorem " in row[k] or "lemma " in row[k]):
                lean_txt = row[k].strip()
                break

        if not nl_txt or not lean_txt:
            continue

        proof_txt = ""
        for k in proof_keys:
            if k in row and isinstance(row[k], str) and len(row[k].strip()) >= 4:
                cand_p = row[k].strip()
                if "sorry" not in cand_p and "axiom " not in cand_p:
                    proof_txt = cand_p
                    break

        nl_clean = re.sub(r"\s+", " ", nl_txt).strip()
        if "sorry" in lean_txt:
            lean_txt = lean_txt.split("sorry")[0].rstrip()
        if not lean_txt.endswith("by") and ":=" not in lean_txt:
            lean_txt = lean_txt.rstrip() + " := by"

        if proof_txt:
            # Strip duplicate theorem header if formal_proof contains the whole theorem
            if ":= by" in proof_txt:
                proof_txt = proof_txt.split(":= by", 1)[1].strip()
            if proof_txt and "sorry" not in proof_txt and "axiom " not in proof_txt:
                lean_txt = f"{lean_txt}\n  {proof_txt}"

        if 12 <= len(nl_clean) <= 600 and 16 <= len(lean_txt) <= 2800:
            pairs.append((nl_clean, lean_txt))
    return pairs

def main():
    p = argparse.ArgumentParser(description="Ingest NL<->Lean4 theorem+proof pairs into a .pmad cartridge")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--cart", default="cartridges/pmad_personal_distilled_v152064.pmad")
    p.add_argument("--out", default="cartridges/pmad_personal_distilled_v152064.pmad")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    p.add_argument("--max-per-ds", type=int, default=2000)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    all_pairs: list[tuple[str, str]] = []

    candidates = [
        ("cat-searcher/minif2f-lean4", None, ["validation", "test"]),
        ("AI-MO/NuminaMath-LEAN", None, ["train"]),
    ]

    with tempfile.TemporaryDirectory(prefix="pmad_nl_lean_") as tmp_dir:
        for repo_id, cfg, splits in candidates:
            loaded_any = False
            for sp in splits:
                try:
                    ds = load_dataset(repo_id, cfg, split=sp, cache_dir=tmp_dir)
                    extracted = extract_nl_lean_pairs(ds)[: args.max_per_ds]
                    if extracted:
                        with_proofs = sum(1 for _, l in extracted if "\n  " in l)
                        print(f"[dataset] {repo_id} ({sp}): extracted {len(extracted)} pairs ({with_proofs} with verified proof bodies)")
                        all_pairs.extend(extracted)
                        loaded_any = True
                except Exception as e:
                    print(f"[skip] {repo_id} ({sp}): {type(e).__name__}: {str(e)[:90]}")
            if not loaded_any:
                print(f"[warn] No pairs extracted from {repo_id}")

    if not all_pairs:
        print("No (NL, Lean 4) pairs found. Exiting without modifying cartridge.")
        return

    print(f"\nTotal (informal prose, Lean 4) pairs to ingest: {len(all_pairs)}")
    proc = subprocess.Popen(
        [args.daemon, f"target:{args.cart}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    print("Daemon:", proc.stdout.readline().strip())

    learned = 0
    for idx, (nl_stmt, lean_thm) in enumerate(all_pairs, 1):
        ep = f"User: {nl_stmt}\nAssistant:\n{lean_thm}\n\n"
        ids = [min(t, args.vocab_cap - 1) for t in tok.encode(ep, add_special_tokens=False)]
        if 8 <= len(ids) <= 2048:
            proc.stdin.write("LEARN target " + " ".join(map(str, ids)) + "\n")
            proc.stdin.flush()
            proc.stdout.readline()
            learned += 1
        if idx % 500 == 0:
            print(f"  Ingested {idx}/{len(all_pairs)} pairs ({learned} episodes stored)...")

    proc.stdin.write(f"SAVE target {args.out}\n")
    proc.stdin.flush()
    print("Saved:", proc.stdout.readline().strip())
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()

if __name__ == "__main__":
    main()

