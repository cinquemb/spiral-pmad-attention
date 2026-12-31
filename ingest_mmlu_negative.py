#!/usr/bin/env python3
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
    p = argparse.ArgumentParser(description="Ingest MMLU hard negative distractors into a negative cartridge")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--cart", default="cartridges/pmad_fineweb_s64_100m_single_v152064.pmad")
    p.add_argument("--out", default="cartridges/pmad_mmlu_neg_v152064.pmad")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    proc = subprocess.Popen(
        [args.daemon, f"neg:{args.cart}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    print("Daemon:", proc.stdout.readline().strip())
    proc.stdin.write("CLEAR_EPISODES neg\n")
    proc.stdin.flush()
    print("Cleared prior episodes:", proc.stdout.readline().strip())

    stored = 0
    with tempfile.TemporaryDirectory(prefix="pmad_mmlu_neg_") as tmp:
        mmlu = load_dataset("cais/mmlu", "all", split="auxiliary_train", cache_dir=tmp)
        print(f"Ingesting 3x wrong distractors across {len(mmlu):,} MMLU auxiliary_train questions...")
        for idx, row in enumerate(mmlu, 1):
            q = row["question"].strip()
            gold_i = int(row["answer"])
            for c_i, wrong_ch in enumerate(row["choices"]):
                if c_i == gold_i:
                    continue
                neg_ep = delex_mmlu_pair(q, wrong_ch.strip())
                ids = [min(t, args.vocab_cap - 1) for t in tok.encode(neg_ep, add_special_tokens=False)]
                if 1 <= len(ids):
                    proc.stdin.write("LEARN neg " + " ".join(map(str, ids)) + "\n")
                    proc.stdin.flush()
                    proc.stdout.readline()
                    stored += 1
            if idx % 20000 == 0:
                print(f"  Processed {idx:,}/{len(mmlu):,} questions ({stored:,} negative episodes stored)...", flush=True)

    proc.stdin.write(f"SAVE neg {args.out}\n")
    proc.stdin.flush()
    print(f"Saved ({stored:,} negative episodes):", proc.stdout.readline().strip())
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()

if __name__ == "__main__":
    main()
