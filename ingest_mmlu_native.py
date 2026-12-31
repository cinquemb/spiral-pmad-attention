#!/usr/bin/env python3
"""
ingest_mmlu_native.py
Ingests all `cais/mmlu` (`auxiliary_train`) multiple-choice Q&A pairs via pmad_daemon's
native forward-only `LEARN` (`ingest_tokens`) with typed-slot delexicalization (`CUR_i`,
`PCT_i`, `VAL_i`) + `OP_INC`/`OP_DEC` cues on quantitative questions (prose passes through unchanged).
"""

import argparse
import re
import subprocess
import tempfile
from datasets import load_dataset
from transformers import AutoTokenizer

INC_CUES = re.compile(
    r"\b(more than|in total|altogether|combined|plus|add|added|more|per|each|every|times|multipl\w*|increas\w*|earn\w*|sell\w*|sold|makes?|buy\w*|bought|puts?|gain\w*|both)\b",
    re.IGNORECASE,
)
DEC_CUES = re.compile(
    r"\b(less than|fewer than|minus|subtract\w*|eat\w*|ate|use\w*|used|spend\w*|spent|left|remain\w*|split\w*|divid\w*|los[et]\w*|lost|gave|give\w*|shar\w*|off|discount\w*|reduc\w*|decreas\w*)\b",
    re.IGNORECASE,
)
TOK_PAT = re.compile(
    r"(?P<cur>\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"|(?P<pct>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%)"
    r"|(?P<num>(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_]))"
)

class GlobalDelex:
    def __init__(self, start_c: int = 0, start_p: int = 0, start_v: int = 0):
        self.c_i = start_c
        self.p_i = start_p
        self.v_i = start_v

    def __call__(self, txt: str) -> str:
        txt_s = txt.strip()
        if not txt_s or not TOK_PAT.search(txt_s):
            return txt_s
        def repl_t(m):
            if m.group("cur"):
                nm = f"CUR_{self.c_i}"; self.c_i += 1; return nm
            if m.group("pct"):
                nm = f"PCT_{self.p_i}"; self.p_i += 1; return nm
            nm = f"VAL_{self.v_i}"; self.v_i += 1; return nm
        delex = TOK_PAT.sub(repl_t, txt_s)
        tags = []
        if INC_CUES.search(txt_s):
            tags.append("OP_INC")
        if DEC_CUES.search(txt_s):
            tags.append("OP_DEC")
        prefix = (" ".join(tags) + " ") if tags else ""
        return prefix + delex


def delex_mmlu_pair(q: str, ans_txt: str) -> str:
    combined = f"Question: {q.strip()}\nAnswer: {ans_txt.strip()}"
    if not TOK_PAT.search(combined):
        return combined + "\n\n"
    c_i = p_i = v_i = 0
    def repl_t(m):
        nonlocal c_i, p_i, v_i
        if m.group("cur"):
            nm = f"CUR_{c_i}"; c_i += 1; return nm
        if m.group("pct"):
            nm = f"PCT_{p_i}"; p_i += 1; return nm
        nm = f"VAL_{v_i}"; v_i += 1; return nm
    delex = TOK_PAT.sub(repl_t, combined)
    tags = []
    if INC_CUES.search(q):
        tags.append("OP_INC")
    if DEC_CUES.search(q):
        tags.append("OP_DEC")
    prefix = (" ".join(tags) + " ") if tags else ""
    return prefix + re.sub(r"[ \t]+", " ", delex).strip() + "\n\n"

def main():
    p = argparse.ArgumentParser(description="Native PMAD LEARN episodic ingestion for MMLU auxiliary_train")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--cart", default="cartridges/pmad_mmlu_distilled_v152064.pmad", help="Input .pmad cartridge")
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
    #proc.stdin.write("CLEAR_EPISODES target\n")
    #proc.stdin.flush()
    #print("Cleared prior episodes:", proc.stdout.readline().strip())

    stored = 0
    with tempfile.TemporaryDirectory(prefix="pmad_mmlu_full_") as tmp:
        mmlu = load_dataset("cais/mmlu", "all", split="auxiliary_train", cache_dir=tmp)
        print(f"Ingesting {len(mmlu):,} MMLU auxiliary_train Q&A episodes (typed-slot delex) via native LEARN...")
        
        delex_fn = GlobalDelex()
        for idx, row in enumerate(mmlu, 1):
            q = row["question"].strip()
            gold_i = int(row["answer"])
            ans_txt = row["choices"][gold_i].strip()

            # Positive answer path (unchanged)
            ep = delex_fn(f"Question: {q}\nAnswer: {ans_txt}") + "\n\n"
            ids = [min(t, args.vocab_cap - 1) for t in tok.encode(ep, add_special_tokens=False)]
            if 1 <= len(ids):
                proc.stdin.write("LEARN target " + " ".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                proc.stdout.readline()
                stored += 1

            # Contrastive hard negatives for the 3 wrong choices
            q_pref_txt = delex_fn(f"Question: {q}\nAnswer:") + " "
            q_pref_ids = [min(t, args.vocab_cap - 1) for t in tok.encode(q_pref_txt, add_special_tokens=False)]
            for c_i, wrong_ch in enumerate(row["choices"]):
                if c_i == gold_i:
                    continue
                neg_ep = delex_fn(f"Question: {q}\nAnswer: {wrong_ch.strip()}") + "\n\n"
                neg_ids = [min(t, args.vocab_cap - 1) for t in tok.encode(neg_ep, add_special_tokens=False)]
                if len(neg_ids) > len(q_pref_ids) > 0:
                    proc.stdin.write(f"UNLEARN_NEG target 0.03 {len(q_pref_ids)} " + " ".join(map(str, neg_ids)) + "\n")
                    proc.stdin.flush()
                    proc.stdout.readline()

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

