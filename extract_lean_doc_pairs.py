#!/usr/bin/env python3
"""
extract_lean_doc_pairs.py
Extracts `/-- docstring --/` + `theorem` pairs from PMADLean/*.lean and teaches
them into a .pmad cartridge via pmad_daemon so natural-language queries map
directly to real Lean 4 theorem signatures via SU(2)^32 episode resonance.
"""
import argparse, glob, json, os, re, subprocess
from transformers import AutoTokenizer

def extract_pairs(lean_dir: str) -> list[tuple[str, str]]:
    pairs = []
    pat = re.compile(r"/--\s*(.*?)\s*-/\s*(theorem\s+[a-zA-Z0-9_']+.*?)(?=\n(?:/--|theorem\s|lemma\s|def\s|noncomputable\s|structure\s|end\s))", re.DOTALL)
    for fp in sorted(glob.glob(os.path.join(lean_dir, "**", "*.lean"), recursive=True)):
        if "/.lake/" in fp:
            continue
        txt = open(fp, "r", encoding="utf-8", errors="ignore").read() + "\nend "
        for m in pat.finditer(txt):
            doc = re.sub(r"\s+", " ", m.group(1)).strip()
            thm = m.group(2).strip()
            if len(doc) >= 15 and "sorry" not in thm and len(thm) <= 1400:
                pairs.append((doc, thm))
    return pairs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lean-dir", default="../PMAD-lean/PMADLean")
    p.add_argument("--cart", required=True, help="Input .pmad cartridge")
    p.add_argument("--out", required=True, help="Output .pmad cartridge with NL<->Lean episodes")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    pairs = extract_pairs(args.lean_dir)
    print(f"Extracted {len(pairs)} (docstring, theorem) pairs from {args.lean_dir}")

    proc = subprocess.Popen(["./pmad_daemon", f"target:{args.cart}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    print("Daemon:", proc.stdout.readline().strip())
    for doc, thm in pairs:
        ep = f"User: {doc}\nAssistant:\n{thm}\n\n"
        ids = [min(i, args.vocab_cap - 1) for i in tok.encode(ep, add_special_tokens=False)]
        if len(ids) >= 8:
            proc.stdin.write("LEARN target " + " ".join(map(str, ids)) + "\n")
            proc.stdin.flush()
            proc.stdout.readline()
    proc.stdin.write(f"SAVE target {args.out}\n")
    proc.stdin.flush()
    print("Saved:", proc.stdout.readline().strip())
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()

if __name__ == "__main__":
    main()
