#!/usr/bin/env python3
"""
ingest_math_pot.py
Extracts typed-slot delexicalized (CUR_i, PCT_i, VAL_i) Program-of-Thought Python episodes
from `TIGER-Lab/MathInstruct`, `openai/gsm8k` (train), and `ChilleD/SVAMP` into a
TemporaryDirectory (auto-cleaned on exit) with `# Q: <delex_question>` embedded so
FUNCTOR_MAP retrieves by both SU(2)^32 spinor resonance and question content alignment.
"""

import argparse
import re
import subprocess
import tempfile
from datasets import load_dataset
from transformers import AutoTokenizer

WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "dozen": "12",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "hundred": "100", "twice": "2", "double": "2", "triple": "3",
    "half": "0.5", "quarter": "0.25",
}

TOKEN_PAT = re.compile(
    r"(?P<cur>\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"|(?P<pct>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%)"
    r"|(?P<num>(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_]))"
)

STOP_FILLER = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "was", "were",
    "he", "she", "they", "his", "her", "their", "him", "them", "it", "its", "that", "this", "there",
    "at", "by", "from", "as", "if", "then", "so", "who", "what", "when", "where", "which", "decides", "try",
}


def delexicalize_typed(q: str) -> tuple[str, dict[str, str]]:
    def repl_word(m):
        w = m.group(0).lower()
        return WORD_NUMS.get(w, m.group(0))

    q_norm = re.sub(r"\b(" + "|".join(WORD_NUMS.keys()) + r")\b", repl_word, q, flags=re.IGNORECASE)
    slot_vals: dict[str, str] = dict()
    c_idx = p_idx = v_idx = 0

    def repl_tok(m):
        nonlocal c_idx, p_idx, v_idx
        if m.group("cur"):
            raw = m.group("cur").replace("$", "").replace(",", "").strip()
            name = f"CUR_{c_idx}"
            c_idx += 1
            slot_vals[name] = raw
            return name
        if m.group("pct"):
            raw = m.group("pct").replace("%", "").replace(",", "").strip()
            name = f"PCT_{p_idx}"
            p_idx += 1
            try:
                slot_vals[name] = str(float(raw) / 100.0)
            except ValueError:
                slot_vals[name] = raw
            return name
        raw = m.group("num").replace(",", "").strip()
        name = f"VAL_{v_idx}"
        v_idx += 1
        slot_vals[name] = raw
        return name

    q_delex = TOKEN_PAT.sub(repl_tok, q_norm)
    return re.sub(r"\s+", " ", q_delex).strip(), slot_vals
    
def extract_operator_cue(q_delex: str) -> str:
    # 1. Final question sentence (defines target quantity: total, left, profit, each, etc.)
    sents = [s.strip() for s in re.split(r"[.?!]+", q_delex) if s.strip()]
    final_q = sents[-1] if sents else q_delex
    final_words = [w for w in re.findall(r"[A-Za-z0-9_]+", final_q) if w.lower() not in STOP_FILLER]

    # 2. Local 3-word relational window around every typed slot (CUR_i, PCT_i, VAL_i)
    toks = re.findall(r"[A-Za-z0-9_]+", q_delex)
    slot_windows: list[str] = list()
    for i, tk in enumerate(toks):
        if tk.startswith(("CUR_", "PCT_", "VAL_")):
            left_w = [w for w in toks[max(0, i - 3) : i] if w.lower() not in STOP_FILLER and not w.startswith(("CUR_", "PCT_", "VAL_"))][-2:]
            right_w = [w for w in toks[i + 1 : min(len(toks), i + 4)] if w.lower() not in STOP_FILLER and not w.startswith(("CUR_", "PCT_", "VAL_"))][:2]
            slot_windows.extend(left_w + [tk] + right_w)

    cue = " ".join(slot_windows + final_words).strip()
    return cue if cue else q_delex


def bind_code_to_typed_slots(code: str, slot_vals: dict[str, str]) -> str:
    num_to_slot: dict[str, str] = dict()
    for slot, raw_v in slot_vals.items():
        try:
            fv = float(raw_v)
            k1 = f"{fv:.6f}"
            if k1 not in num_to_slot:
                num_to_slot[k1] = slot
            if slot.startswith("PCT_"):
                k_pct100 = f"{fv * 100.0:.6f}"
                if k_pct100 not in num_to_slot:
                    num_to_slot[k_pct100] = slot
        except ValueError:
            pass

    def repl_num(m):
        s = m.group(0).replace(",", "")
        try:
            k = f"{float(s):.6f}"
        except ValueError:
            return s
        return num_to_slot.get(k, s)

    bound = re.sub(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", repl_num, code)
    bound = re.sub(r"\b(PCT_\d+)\s*/\s*100(?:\.0+)?\b", r"\1", bound)
    bound = re.sub(r"\b(PCT_\d+)\s*\*\s*0\.01\b", r"\1", bound)
    return bound

def extract_pot_episodes(ds, max_items: int) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = list()
    for row in ds:
        if len(pairs) >= max_items:
            break
        q = (row.get("instruction") or row.get("question") or "").strip()
        out = (row.get("output") or row.get("answer") or "").strip()
        if not q or not out or len(q) > 450:
            continue

        m_py = re.search(r"```python\s*(.*?)```", out, re.DOTALL)
        code = ""
        if m_py:
            code = m_py.group(1).strip()
        elif "def solution():" in out or ("return " in out and "=" in out and "```" not in out):
            code = out.strip()

        if not code or any(bad in code for bad in ("import os", "import sys", "open(", "exec(", "eval(", "subprocess", "__")):
            continue

        lines: list[str] = list()
        for ln in code.splitlines():
            st = ln.strip()
            if not st or st.startswith("#") or st.startswith("def solution"):
                continue
            if st.startswith("return "):
                lines.append("ans = " + st[len("return "):].strip())
                break
            lines.append(st)

        clean_code = "\n".join(lines).strip()
        if "ans =" not in clean_code and lines:
            last_lhs = lines[-1].split("=", 1)[0].strip() if "=" in lines[-1] else ""
            if last_lhs and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", last_lhs):
                clean_code += f"\nans = {last_lhs}"

        if "ans =" not in clean_code or not (12 <= len(clean_code) <= 650):
            continue

        q_delex, slot_vals = delexicalize_typed(q)
        if not slot_vals:
            continue
        code_delex = bind_code_to_typed_slots(clean_code, slot_vals)
        if any(tag in code_delex for tag in ("VAL_", "CUR_", "PCT_")):
            pairs.append((q_delex, code_delex))
    return pairs

def extract_gsm8k_train_traces(ds, max_items: int) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = list()
    for row in ds:
        if len(pairs) >= max_items:
            break
        q = (row.get("question") or "").strip()
        ans_txt = (row.get("answer") or "").strip()
        eqs = re.findall(r"<<([^=<>]+)=([^<>]+)>>", ans_txt)
        if not q or not eqs or len(q) > 450:
            continue

        q_delex, slot_vals = delexicalize_typed(q)
        if not slot_vals:
            continue

        num_to_var: dict[str, str] = dict()
        for slot, raw_v in slot_vals.items():
            try:
                fv = float(raw_v)
                num_to_var[f"{fv:.6f}"] = slot
                if slot.startswith("PCT_"):
                    num_to_var[f"{fv * 100.0:.6f}"] = slot
            except ValueError:
                pass

        code_lines: list[str] = list()
        ok_trace = True
        for idx, (expr, rhs_val) in enumerate(eqs):
            expr_c = expr.strip()
            if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expr_c):
                ok_trace = False
                break

            def repl_step_num(m):
                num_s = m.group(0)
                try:
                    k = f"{float(num_s):.6f}"
                except ValueError:
                    return num_s
                return num_to_var.get(k, num_s)

            bound_expr = re.sub(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", repl_step_num, expr_c)
            bound_expr = re.sub(r"\b(PCT_\d+)\s*/\s*100(?:\.0+)?\b", r"\1", bound_expr)
            bound_expr = re.sub(r"\b(PCT_\d+)\s*\*\s*0\.01\b", r"\1", bound_expr)
            var_name = "ans" if idx == len(eqs) - 1 else f"step_{idx + 1}"
            code_lines.append(f"{var_name} = {bound_expr}")
            try:
                num_to_var[f"{float(rhs_val.strip()):.6f}"] = var_name
            except ValueError:
                pass

        if ok_trace and code_lines and any(any(t in ln for t in ("VAL_", "CUR_", "PCT_")) for ln in code_lines):
            pairs.append((q_delex, "\n".join(code_lines)))
    return pairs

def extract_svamp_episodes(ds) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = list()
    for row in ds:
        body = (row.get("Body") or "").strip()
        q_part = (row.get("Question") or "").strip()
        eq = (row.get("Equation") or "").strip()
        if not body or not q_part or not eq:
            continue
        q = f"{body} {q_part}".strip()
        q_delex, slot_vals = delexicalize_typed(q)
        if not slot_vals:
            continue
        bound_eq = bind_code_to_typed_slots(f"ans = {eq}", slot_vals)
        if any(t in bound_eq for t in ("VAL_", "CUR_", "PCT_")):
            pairs.append((q_delex, bound_eq))
    return pairs

def main():
    p = argparse.ArgumentParser(description="Ingest typed-slot (CUR_i, PCT_i, VAL_i) Python PoT episodes")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--cart", default="cartridges/pmad_semantic_v152064.pmad")
    p.add_argument("--out", default="cartridges/pmad_gsm8k_delex_v152064.pmad")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--vocab-cap", type=int, default=152064)
    p.add_argument("--max-pot", type=int, default=100000)
    p.add_argument("--max-gsm", type=int, default=10000)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    episodes: list[tuple[str, str]] = list()

    with tempfile.TemporaryDirectory(prefix="pmad_pot_") as tmp_dir:
        try:
            ds_mi = load_dataset("TIGER-Lab/MathInstruct", split="train", cache_dir=tmp_dir)
            pot_pairs = extract_pot_episodes(ds_mi, args.max_pot)
            print(f"[dataset] TIGER-Lab/MathInstruct: extracted {len(pot_pairs)} typed-slot PoT episodes")
            episodes.extend(pot_pairs)
        except Exception as e:
            print(f"[skip] TIGER-Lab/MathInstruct: {type(e).__name__}: {str(e)[:100]}")

        try:
            ds_gsm = load_dataset("openai/gsm8k", "main", split="train", cache_dir=tmp_dir)
            gsm_pairs = extract_gsm8k_train_traces(ds_gsm, args.max_gsm)
            print(f"[dataset] openai/gsm8k (train): extracted {len(gsm_pairs)} typed-slot equation traces")
            episodes.extend(gsm_pairs)
        except Exception as e:
            print(f"[skip] openai/gsm8k: {type(e).__name__}: {str(e)[:100]}")

        try:
            ds_svamp = load_dataset("ChilleD/SVAMP", split="train", cache_dir=tmp_dir)
            svamp_pairs = extract_svamp_episodes(ds_svamp)
            print(f"[dataset] ChilleD/SVAMP (train): extracted {len(svamp_pairs)} typed-slot equations")
            episodes.extend(svamp_pairs)
        except Exception as e:
            print(f"[skip] ChilleD/SVAMP: {type(e).__name__}: {str(e)[:100]}")

    if not episodes:
        print("No typed-slot episodes extracted.")
        return

    print(f"\nTotal typed-slot math episodes to ingest: {len(episodes)}")
    proc = subprocess.Popen(
        [args.daemon, f"target:{args.cart}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )


    ready_line = proc.stdout.readline().strip()
    print("Daemon:", ready_line)
    if '"loaded":0' in ready_line:
        proc.stdin.write(f"INIT target {args.vocab_cap} 128\n")
        proc.stdin.flush()
        print("Initialized fresh target:", proc.stdout.readline().strip())
    else:
        proc.stdin.write("CLEAR_EPISODES target\n")
        proc.stdin.flush()
        print("Cleared prior episodes:", proc.stdout.readline().strip())

    learned = 0
    for idx, (q_delex, py_code) in enumerate(episodes, 1):
        q_clean = q_delex.replace(":", " ")
        q_cue = extract_operator_cue(q_clean).replace(":", " ")
        py_code_with_q = f"# Q: {q_clean}\n{py_code}"
        ep = (
            f"User: {q_cue}\n"
            f"Assistant:\n```python\n{py_code_with_q}\n```\n\n"
        )
        ids = [min(t, args.vocab_cap - 1) for t in tok.encode(ep, add_special_tokens=False)]
        if 8 <= len(ids) <= 8192:
            proc.stdin.write("LEARN target " + " ".join(map(str, ids)) + "\n")
            proc.stdin.flush()
            proc.stdout.readline()
            learned += 1
        if idx % 1000 == 0:
            print(f"  Ingested {idx}/{len(episodes)} episodes ({learned} stored)...")

    proc.stdin.write(f"SAVE target {args.out}\n")
    proc.stdin.flush()
    print("Saved:", proc.stdout.readline().strip())
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()

if __name__ == "__main__":
    main()

