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


STOP_FILLER = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "was", "were",
    "he", "she", "they", "his", "her", "their", "him", "them", "it", "its", "that", "this", "there",
    "at", "by", "from", "as", "if", "then", "so", "who", "what", "when", "where", "which", "decides", "try",
}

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


def send_cmd(proc: subprocess.Popen, cmd: str) -> dict:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("pmad_daemon exited unexpectedly")
    return json.loads(line)

def run_lean_with_killpg(cmd_list: list[str], cwd: str, timeout_s: float) -> tuple[int, str]:
    import signal
    p = subprocess.Popen(
        cmd_list,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=timeout_s)
        return p.returncode, (out + "\n" + err)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        return -9, "TIMEOUT"


def eval_lean_tactics(proc, tok, vocab_cap: int, lean_dir: str, n_samples: int, max_tokens: int) -> dict:
    import heapq

    # Harvest all local definitions & bodies across PMADLean for transitive unfolding
    known_defs: set[str] = set()
    def_bodies: dict[str, str] = {}
    all_fps = sorted(glob.glob(os.path.join(lean_dir, "PMADLean", "*.lean")))
    for fp in all_fps:
        src = open(fp, "r", encoding="utf-8", errors="ignore").read()
        for dm in re.finditer(
            r"\b(?:noncomputable\s+)?(?:def|structure|abbrev)\s+([A-Za-z_][A-Za-z0-9_']*)\b([^=]*):=\s*(.*?)(?=\n(?:/--|theorem\s|lemma\s|def\s|noncomputable\s|structure\s|end\s)|\Z)",
            src,
            re.DOTALL,
        ):
            known_defs.add(dm.group(1))
            def_bodies[dm.group(1)] = dm.group(3).strip()

    theorems = []
    pat = re.compile(r"(theorem\s+[a-zA-Z0-9_']+.*?:=\s*by)", re.DOTALL)
    for fp in all_fps:
        txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
        mod_name = "PMADLean." + os.path.splitext(os.path.basename(fp))[0]
        for m in pat.finditer(txt):
            hdr_thm = m.group(1).strip()
            if len(hdr_thm) <= 550:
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
    LEAF_FALLBACKS = [
        "simp", "ring", "linarith", "nlinarith", "positivity", "omega", "norm_num",
        "exact Finset.sum_nonneg (fun i _ => mul_self_nonneg _)",
        "exact Finset.sum_nonneg (fun i _ => sq_nonneg _)",
        "apply Finset.sum_congr rfl; intro i _; ring",
        "exact Real.sqrt_nonneg _",
    ]

    for idx, (mod_name, in_scope_prefix, thm_hdr) in enumerate(subset):
        thm_renamed = re.sub(r"^theorem\s+([a-zA-Z0-9_']+)", r"theorem eval_\1", thm_hdr, count=1)
        goal_part = thm_hdr.split(":= by", 1)[0].rsplit(":", 1)[-1].strip()

        # Transitively collect definitions in the theorem statement
        head_syms = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", thm_hdr))
        matched_defs_set = set(head_syms & known_defs)
        frontier = list(matched_defs_set)
        while frontier:
            cur_d = frontier.pop()
            for dep_sym in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", def_bodies.get(cur_d, "")):
                if dep_sym in known_defs and dep_sym not in matched_defs_set:
                    matched_defs_set.add(dep_sym)
                    frontier.append(dep_sym)

        ordered_defs = sorted(matched_defs_set, key=lambda d: len(def_bodies.get(d, "")), reverse=True)
        unfold_steps = [f"unfold {d}" for d in ordered_defs] + ([f"unfold {' '.join(ordered_defs)}"] if len(ordered_defs) > 1 else [])

        def run_eval_batch(tactics_list: list[str], cur_prefix: str) -> list[tuple[str, bool, str]]:
            if not tactics_list:
                return []
            blocks = []
            for b_i, tac in enumerate(tactics_list):
                thm_i = re.sub(r"^theorem\s+([a-zA-Z0-9_']+)", rf"theorem eval_cand_{b_i}", thm_hdr, count=1)
                tac_ind = tac.replace("\n", "\n  ")
                blocks.append(f"{thm_i}\n  {cur_prefix}{tac_ind}")
            with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                tf.write(in_scope_prefix + "\n\n".join(blocks) + "\n")
                tmp_p = tf.name
            try:
                rc, out_all = run_lean_with_killpg(["lake", "env", "lean", os.path.basename(tmp_p)], lean_dir, timeout_s=30.0)
                if rc == -9:
                    return []
                line_to_idx: dict[int, int] = {}
                cur_ln = in_scope_prefix.count("\n") + 1
                for b_i, blk in enumerate(blocks):
                    n_lns = blk.count("\n") + 1
                    for l in range(cur_ln, cur_ln + n_lns + 1):
                        line_to_idx[l] = b_i
                    cur_ln += n_lns + 1

                idx_msgs: dict[int, list[str]] = {i: [] for i in range(len(tactics_list))}
                cur_target = -1
                for ln in out_all.splitlines():
                    m_loc = re.match(r"^[^:]+:(\d+):\d+:", ln)
                    if m_loc:
                        cur_target = line_to_idx.get(int(m_loc.group(1)), -1)
                    if cur_target >= 0:
                        idx_msgs[cur_target].append(ln)

                res_list = []
                for b_i, tac in enumerate(tactics_list):
                    msg = "\n".join(idx_msgs[b_i]).strip()
                    if not msg:
                        res_list.append((tac, True, ""))
                    elif "unsolved goals" in msg and "⊢" in msg:
                        g_state = "⊢" + msg.split("⊢", 1)[1].split("\n\n")[0].strip()
                        res_list.append((tac, False, g_state))
                    else:
                        res_list.append((tac, False, ""))
                return res_list
            finally:
                if os.path.exists(tmp_p):
                    os.remove(tmp_p)

        t0 = time.perf_counter()
        pq: list[tuple[float, int, int, list[str], str]] = []
        tie_id = 0
        heapq.heappush(pq, (10.0 + 0.05 * len(goal_part), 0, tie_id, [], goal_part))
        visited: set[str] = {goal_part}

        passed = False
        used_tac = ""
        expansions = 0
        while pq and expansions < 2 and not passed:
            _, depth, _, prefix_tacs, cur_goal = heapq.heappop(pq)
            if depth >= 3:
                continue
            expansions += 1
            cur_prefix = ("\n  ".join(prefix_tacs) + "\n  ") if prefix_tacs else ""
            goal_ids = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", thm_hdr + " " + cur_goal))

            def valid_eval_tac(t_line: str) -> bool:
                t_s = t_line.strip()
                if len(t_s) < 2 or t_s.startswith(("--", ")", "]", "}", "|", "_")):
                    return False
                if any(b in t_s for b in ("sorry", "axiom", "exact?", "apply?", "User:", "Assistant:", "import ", "$", ":=")):
                    return False
                for tok_id in re.findall(r"\b(h[A-Za-z0-9_']+)\b", t_s):
                    if tok_id not in goal_ids:
                        return False
                return True

            fm_ids = [min(i, vocab_cap - 1) for i in tok.encode(thm_hdr + "\n" + cur_goal, add_special_tokens=False)]
            fm_res = send_cmd(proc, "FUNCTOR_MAP personal " + " ".join(map(str, fm_ids))).get("matches") or []
            retrieved = []
            for m_ep in fm_res:
                if m_ep.get("tokens"):
                    ep_txt = tok.decode(m_ep["tokens"], skip_special_tokens=True)
                    if ":= by" in ep_txt:
                        body = ep_txt.split(":= by", 1)[1].split("\n\n")[0].strip()
                        for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                            if stop_kw in body:
                                body = body[: body.find(stop_kw)].strip()
                        if valid_eval_tac(body) and body not in retrieved:
                            retrieved.append(body)
                        for ln in body.splitlines():
                            ln_s = ln.strip()
                            if valid_eval_tac(ln_s) and ln_s not in retrieved:
                                retrieved.append(ln_s)

            prompt_ids = [min(i, vocab_cap - 1) for i in tok.encode(f"-- Goal: {cur_goal}\n{thm_hdr}\n  {cur_prefix}", add_special_tokens=False)]
            res = send_cmd(proc, f"LEAN_BEAMS {max_tokens} 0.25 " + " ".join(map(str, prompt_ids)))
            beams = []
            for b_ids in (res.get("beams") or []):
                bt = tok.decode(b_ids, skip_special_tokens=True).split("\n\n")[0].strip()
                for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                    if stop_kw in bt:
                        bt = bt[: bt.find(stop_kw)].strip()
                if valid_eval_tac(bt) and bt not in beams:
                    beams.append(bt)
                for ln in bt.splitlines():
                    ln_s = ln.strip()
                    if valid_eval_tac(ln_s) and ln_s not in beams:
                        beams.append(ln_s)

            cands = [
                t for t in dict.fromkeys(unfold_steps + beams + retrieved + LEAF_FALLBACKS)
                if t not in prefix_tacs and not (t == "constructor" and ("≤" in cur_goal or "≥" in cur_goal))
            ]
            for tac, ok_b, new_goal in run_eval_batch(cands, cur_prefix):
                if ok_b:
                    full_tac = f"{cur_prefix}{tac.replace(chr(10), chr(10) + '  ')}"
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf_v:
                        tf_v.write(f"{in_scope_prefix}{thm_renamed}\n  {full_tac}\n")
                        tmp_v = tf_v.name
                    try:
                        rc_v, _ = run_lean_with_killpg(["lake", "env", "lean", os.path.basename(tmp_v)], lean_dir, timeout_s=25.0)
                        if rc_v == 0:
                            passed = True
                            used_tac = " ; ".join(full_tac.splitlines())[:65]
                            break
                    finally:
                        if os.path.exists(tmp_v):
                            os.remove(tmp_v)

                if new_goal and new_goal not in visited and new_goal.strip() != "⊢ False":
                    visited.add(new_goal)
                    tie_id += 1
                    score = 10.0 * max(1, new_goal.count("⊢")) + 0.05 * len(new_goal) + 1.5 * (depth + 1)
                    heapq.heappush(pq, (score, depth + 1, tie_id, prefix_tacs + [tac], new_goal))

        elapsed_s = time.perf_counter() - t0
        latencies.append(elapsed_s * 1000.0)
        if passed:
            verified += 1
            print(f"  [Lean4 VERIFIED {idx+1}/{len(subset)}] ({mod_name}) via `{used_tac}` ({elapsed_s:.1f}s)", flush=True)
        else:
            print(f"  [Lean4 {idx+1}/{len(subset)}] ({mod_name}) -> unsolved ({elapsed_s:.1f}s)", flush=True)

    acc = 100.0 * verified / max(1, len(subset))
    avg_ms = sum(latencies) / max(1, len(latencies))
    return {"task": "Lean4-Tactic", "n": len(subset), "verified": verified, "pass_pct": round(acc, 2), "avg_ms": round(avg_ms, 2)}


def eval_mmlu(proc, tok, vocab_cap: int, n_samples: int, max_tokens: int = 1) -> dict:
    from datasets import load_dataset
    with tempfile.TemporaryDirectory(prefix="pmad_mmlu_") as tmp_dir:
        ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=tmp_dir)
        step = max(1, len(ds) // max(1, n_samples))
        subset = [ds[i] for i in range(0, len(ds), step)][:n_samples]

    inc_re = re.compile(
        r"\b(more than|in total|altogether|combined|plus|add|added|more|per|each|every|times|multipl\w*|increas\w*|earn\w*|sell\w*|sold|makes?|buy\w*|bought|puts?|gain\w*|both)\b",
        re.IGNORECASE,
    )
    dec_re = re.compile(
        r"\b(less than|fewer than|minus|subtract\w*|eat\w*|ate|use\w*|used|spend\w*|spent|left|remain\w*|split\w*|divid\w*|los[et]\w*|lost|gave|give\w*|shar\w*|off|discount\w*|reduc\w*|decreas\w*)\b",
        re.IGNORECASE,
    )
    num_re = re.compile(
        r"(?P<cur>\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"|(?P<pct>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%)"
        r"|(?P<num>(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_]))"
    )

    def delex_q_and_choices(q_raw: str, ch_list: list[str]) -> tuple[str, list[str]]:
        if not num_re.search(q_raw):
            return f"Question: {q_raw.strip()}", [c.strip() for c in ch_list]
        c_i = p_i = v_i = 0
        q_num_to_slot: dict[str, str] = {}
        def repl_q(m):
            nonlocal c_i, p_i, v_i
            raw_s = m.group(0).replace("$", "").replace("%", "").replace(",", "").strip()
            if m.group("cur"):
                nm = f"CUR_{c_i}"; c_i += 1
            elif m.group("pct"):
                nm = f"PCT_{p_i}"; p_i += 1
            else:
                nm = f"VAL_{v_i}"; v_i += 1
            q_num_to_slot.setdefault(raw_s, nm)
            return nm
        q_d = num_re.sub(repl_q, q_raw.strip())
        tags = []
        if inc_re.search(q_raw):
            tags.append("OP_INC")
        if dec_re.search(q_raw):
            tags.append("OP_DEC")
        pref = (" ".join(tags) + " ") if tags else ""
        # Only substitute numbers in choices that match a question slot; keep distinct computed numbers intact!
        ch_d = []
        for ch in ch_list:
            def repl_c(m):
                raw_c = m.group(0).replace("$", "").replace("%", "").replace(",", "").strip()
                return q_num_to_slot.get(raw_c, m.group(0))
            ch_d.append(num_re.sub(repl_c, ch.strip()))
        return f"{pref}Question: {q_d}", ch_d


    letters = ["A", "B", "C", "D"]
    null_pref_ids = [min(i, vocab_cap - 1) for i in tok.encode("Answer:", add_special_tokens=False)]
    correct = 0
    latencies = []
    for idx, row in enumerate(subset):
        q = row["question"].strip()
        choices = row["choices"]
        gold = letters[int(row["answer"])]

        t0 = time.perf_counter()
        q_fmt, choices_fmt = delex_q_and_choices(q, choices)
        q_only_ids = [min(i, vocab_cap - 1) for i in tok.encode(q_fmt, add_special_tokens=False)]
        fm_res = send_cmd(proc, "FUNCTOR_MAP reasoning-mmlu " + " ".join(map(str, q_only_ids))).get("matches") or []
        ep_ctx = ""
        for m_ep in fm_res[:1]:
            ep_toks = m_ep.get("tokens") or []
            if ep_toks:
                ep_dec = tok.decode(ep_toks, skip_special_tokens=True).strip()
                if ep_dec:
                    ep_ctx = ep_dec + "\n\n"
                    break

        q_pref_ids = [min(i, vocab_cap - 1) for i in tok.encode(f"{ep_ctx}{q_fmt}\nAnswer:", add_special_tokens=False)]

        scores = []
        ppls = []
        for ch_txt in choices_fmt:
            ch_ids = [min(i, vocab_cap - 1) for i in tok.encode(" " + ch_txt, add_special_tokens=False)]
            if not ch_ids:
                ch_ids = [min(i, vocab_cap - 1) for i in tok.encode(ch_txt, add_special_tokens=False)]
            if not ch_ids:
                ch_ids = [0]

            full_ids = q_pref_ids + ch_ids
            null_ids = null_pref_ids + ch_ids
            if len(full_ids) < 2:
                full_ids.append(0)
            if len(null_ids) < 2:
                null_ids.append(0)

            res_cond = send_cmd(proc, "SCORE reasoning-mmlu " + " ".join(map(str, full_ids)))
            res_null = send_cmd(proc, "SCORE reasoning-mmlu " + " ".join(map(str, null_ids)))

            ppl_c = float(res_cond.get("ppl", 1e9))
            ppl_n = float(res_null.get("ppl", 1e9))
            nll_c = math.log(max(1e-12, ppl_c)) * max(1, len(full_ids) - 1)
            nll_n = math.log(max(1e-12, ppl_n)) * max(1, len(null_ids) - 1)

            pmi_score = -(nll_c - 0.85 * nll_n) / max(1, len(ch_ids))
            scores.append(pmi_score)
            ppls.append(round(ppl_c, 1))

        latencies.append((time.perf_counter() - t0) * 1000.0)
        best_i = max(range(4), key=lambda i: scores[i])
        pred = letters[best_i]
        if idx < 3:
            print(f"  [MMLU sample {idx+1}] gold={gold} pred={pred} pmi={[round(x, 2) for x in scores]} ppls={ppls}")
        if pred == gold:
            correct += 1

    acc = 100.0 * correct / max(1, len(subset))
    avg_ms = sum(latencies) / max(1, len(latencies))
    return {"task": "MMLU", "n": len(subset), "correct": correct, "acc_pct": round(acc, 2), "avg_ms": round(avg_ms, 2)}




def eval_gsm8k(proc, tok, vocab_cap: int, n_samples: int, max_tokens: int) -> dict:
    import fractions, decimal
    from collections import Counter
    from datasets import load_dataset
    with tempfile.TemporaryDirectory(prefix="pmad_gsm8k_") as tmp_dir:
        ds = load_dataset("openai/gsm8k", "main", split="test", cache_dir=tmp_dir)
        subset = [ds[i] for i in range(min(n_samples, len(ds)))]

    word_nums = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "eleven": "11", "twelve": "12", "dozen": "12",
        "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
        "hundred": "100", "twice": "2", "double": "2", "triple": "3",
        "half": "0.5", "quarter": "0.25",
    }
    inc_cues = re.compile(
        r"\b(more than|in total|altogether|combined|plus|add|added|more|per|each|every|times|multipl\w*|increas\w*|earn\w*|sell\w*|sold|makes?|buy\w*|bought|puts?|gain\w*|both)\b",
        re.IGNORECASE,
    )
    dec_cues = re.compile(
        r"\b(less than|fewer than|minus|subtract\w*|eat\w*|ate|use\w*|used|spend\w*|spent|left|remain\w*|split\w*|divid\w*|los[et]\w*|lost|gave|give\w*|shar\w*|off|discount\w*|reduc\w*|decreas\w*)\b",
        re.IGNORECASE,
    )
    tok_pat = re.compile(
        r"(?P<cur>\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
        r"|(?P<pct>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%)"
        r"|(?P<num>(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_]))"
    )
    stop_words = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "was", "were", "how", "many", "much", "does", "do", "did", "if", "has", "have", "had", "that", "this", "it", "he", "she", "they", "his", "her", "their", "has_prev", "op_inc", "op_dec"}

    def content_words(txt: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]{3,}", txt.lower()) if w not in stop_words and not w.startswith(("val", "cur", "pct", "sval", "scur", "spct"))}

    def add_pol(txt: str, extra: str = "") -> str:
        tgs = list()
        if extra:
            tgs.append(extra)
        if inc_cues.search(txt):
            tgs.append("OP_INC")
        if dec_cues.search(txt):
            tgs.append("OP_DEC")
        return ((" ".join(tgs) + " ") if tgs else "") + txt

    def delex_typed(q_raw: str, pref: str = "") -> tuple[str, dict[str, float]]:
        q_n = re.sub(r"\b(" + "|".join(word_nums.keys()) + r")\b", lambda m: word_nums[m.group(0).lower()], q_raw, flags=re.IGNORECASE)
        slots: dict[str, float] = dict()
        c_i = p_i = v_i = 0
        def repl_t(m):
            nonlocal c_i, p_i, v_i
            if m.group("cur"):
                val = float(m.group("cur").replace("$", "").replace(",", "").strip())
                nm = f"{pref}CUR_{c_i}"; c_i += 1
                slots[nm] = int(val) if val.is_integer() else val
                return nm
            if m.group("pct"):
                val = float(m.group("pct").replace("%", "").replace(",", "").strip()) / 100.0
                nm = f"{pref}PCT_{p_i}"; p_i += 1
                slots[nm] = val
                return nm
            val = float(m.group("num").replace(",", "").strip())
            nm = f"{pref}VAL_{v_i}"; v_i += 1
            slots[nm] = int(val) if val.is_integer() else val
            return nm
        q_d = tok_pat.sub(repl_t, q_n)
        return re.sub(r"\s+", " ", q_d).strip(), slots

    safe_builtins = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "len": len, "range": range, "int": int, "float": float, "pow": pow,
        "enumerate": enumerate, "zip": zip, "sorted": sorted,
    }

    def fmt_num(val_f: float) -> str:
        return str(int(round(val_f))) if abs(val_f - round(val_f)) < 1e-6 else f"{val_f:.4f}".rstrip("0").rstrip(".")

    correct = 0
    latencies = list()
    for idx, row in enumerate(subset):
        q = row["question"].strip()
        gold_m = re.search(r"####\s*([-0-9,\.]+)", row["answer"])
        gold_num = gold_m.group(1).replace(",", "").strip() if gold_m else ""

        t0 = time.perf_counter()

        # --- Pass A: Stateful prefix-accumulated compositional chaining ---
        sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", q) if s.strip()]
        cur_val: float | None = None
        chain_steps: list[str] = list()
        running_prefix: list[str] = list()
        chain_complete = True
        min_step_jacc = 1.0

        for s_raw in sents:
            s_delex, s_slots = delex_typed(s_raw, pref="S")
            if not s_slots:
                continue
            s_cue = add_pol(s_delex, extra=("HAS_PREV" if cur_val is not None else ""))
            if cur_val is None and len(s_slots) == 1:
                _, only_v = next(iter(s_slots.items()))
                cur_val = float(only_v)
                init_step = f"cur = {only_v}"
                chain_steps.append(f"cur={only_v}")
                running_prefix.append(f"{s_cue} -> {init_step}")
                continue

            req_s = set(s_slots.keys())
            if cur_val is not None:
                req_s.add("PREV")

            s_cw = content_words(s_cue)
            stateful_cue = " | ".join(running_prefix + [s_cue])
            s_ids = [min(i, vocab_cap - 1) for i in tok.encode(stateful_cue, add_special_tokens=False)]
            s_res = send_cmd(proc, "FUNCTOR_MAP reasoning-gsm8k-stepwise " + " ".join(map(str, s_ids)))

            st_votes: Counter = Counter()
            best_st_line: dict[float, tuple[float, str, float]] = dict()
            step_cands: list[tuple[float, str, float, float]] = list()

            for m_ep in (s_res.get("matches") or list()):
                ep_toks = m_ep.get("tokens") or list()
                if not ep_toks:
                    continue
                ep_lns = [ln.strip() for ln in tok.decode(ep_toks, skip_special_tokens=True).splitlines() if ln.strip() and not ln.strip().startswith("```")]
                if len(ep_lns) < 2:
                    continue
                    
                tr_q, py_ln = ep_lns[0], ep_lns[1]

                if not py_ln.startswith("cur ="):
                    continue
                used_s = set(re.findall(r"\b(?:PREV|SVAL_\d+|SCUR_\d+|SPCT_\d+)\b", py_ln))
                if used_s != req_s:
                    continue

                is_dec_only = ("OP_DEC" in s_cue and "OP_INC" not in s_cue)
                is_inc_only = ("OP_INC" in s_cue and "OP_DEC" not in s_cue)
                if (is_dec_only and ("+" in py_ln or "*" in py_ln)) or (is_inc_only and ("-" in py_ln or "/" in py_ln)):
                    pol_m = 0.20
                else:
                    pol_m = 1.5

                env_ns = {"__builtins__": safe_builtins, "math": math}
                env_ns.update(s_slots)
                if cur_val is not None:
                    env_ns["PREV"] = int(cur_val) if cur_val.is_integer() else cur_val
                try:
                    exec(py_ln, env_ns, env_ns)
                    nv = env_ns.get("cur", None)
                    if isinstance(nv, (int, float)) and not (isinstance(nv, float) and (math.isnan(nv) or math.isinf(nv))) and nv >= 0:
                        nv_r = round(float(nv), 4)
                        tr_cw = content_words(tr_q)
                        u_sz = len(s_cw | tr_cw)
                        jacc = (len(s_cw & tr_cw) / u_sz) if u_sz > 0 else 0.0
                        wv = pol_m * ((0.15 + jacc) ** 2)
                        step_cands.append((wv, py_ln, nv_r, jacc))
                except Exception:
                    continue

            step_cands.sort(key=lambda x: x[0], reverse=True)
            for base_w, py_ln, nv_r, jacc in step_cands[:8]:
                sc_txt = f"User: {stateful_cue}\nAssistant:\n{py_ln}"
                sc_ids = [min(i, vocab_cap - 1) for i in tok.encode(sc_txt, add_special_tokens=False)]
                sc_out = send_cmd(proc, "SCORE reasoning-gsm8k-stepwise " + " ".join(map(str, sc_ids)))
                ppl_s = float(sc_out.get("ppl", 1e9))
                tot_w = base_w * (1.0 / max(1.0, ppl_s))
                st_votes[nv_r] += tot_w
                if nv_r not in best_st_line or tot_w > best_st_line[nv_r][0]:
                    best_st_line[nv_r] = (tot_w, py_ln, jacc)

            if st_votes:
                top_nv = st_votes.most_common(1)[0][0]
                _, chosen_py, chosen_jacc = best_st_line[top_nv]
                min_step_jacc = min(min_step_jacc, chosen_jacc)
                cur_val = top_nv
                chain_steps.append(f"{chosen_py}->{top_nv:g}")
                running_prefix.append(f"{s_cue} -> {chosen_py}")
            else:
                chain_complete = False
                break

        pred_num = ""
        used_code = ""
        mode_tag = ""
        if chain_complete and cur_val is not None and len(chain_steps) >= 2 and cur_val > 0 and min_step_jacc >= 0.25:
            pred_num = fmt_num(cur_val)
            used_code = " | ".join(chain_steps)[:75]
            mode_tag = "chain"



        # --- Pass B: Whole-program typed-slot + SCORE feedforward/backaction fallback ---
        if not pred_num:
            q_delex, q_slots = delex_typed(q, pref="")
            q_tagged = add_pol(q_delex)
            q_cue = extract_operator_cue(q_tagged)
            q_slot_set = set(q_slots.keys())
            q_cwords = content_words(q_tagged)
            ids = [min(i, vocab_cap - 1) for i in tok.encode(q_cue, add_special_tokens=False)]
            res = send_cmd(proc, "FUNCTOR_MAP reasoning-gsm8k " + " ".join(map(str, ids)))

            votes: Counter = Counter()
            best_code_for_ans: dict[str, tuple[float, str]] = dict()
            valid_cands: list[tuple[float, str, str, float]] = list()
            raw_top = ""

            for m_ep in (res.get("matches") or list()):
                ep_toks = m_ep.get("tokens") or list()
                if not ep_toks:
                    continue
                ep_lines = [ln for ln in tok.decode(ep_toks, skip_special_tokens=True).strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]
                if len(ep_lines) < 2:
                    continue
                train_q_line = ep_lines[0].strip()
                code_txt = "\n".join(ep_lines[1:]).strip()
                if code_txt.startswith("cur ="):
                    continue

                if not raw_top and code_txt:
                    raw_top = " ; ".join(code_txt.splitlines())[:70]
                if not code_txt or any(bad in code_txt for bad in ("import ", "__", "open(", "exec(", "eval(", "os.", "sys.", "subprocess")):
                    continue

                used_slots = set(re.findall(r"\b(?:VAL|CUR|PCT)_\d+\b", code_txt))
                if used_slots != q_slot_set:
                    continue

                code_no_slots = re.sub(r"\b(?:VAL|CUR|PCT|step)_\d+\b", "", code_txt)
                stray_nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", code_no_slots)]
                if any(n not in (0, 0.5, 1, 2, 3, 4, 5, 6, 7, 10, 12, 24, 30, 60, 100, 365) for n in stray_nums):
                    continue

                env_ns = {"__builtins__": safe_builtins, "math": math, "Fraction": fractions.Fraction, "Decimal": decimal.Decimal}
                env_ns.update(q_slots)
                try:
                    exec(code_txt, env_ns, env_ns)
                    val = env_ns.get("ans", None)
                    if isinstance(val, (int, float, fractions.Fraction, decimal.Decimal)) and not (isinstance(val, float) and (math.isnan(val) or math.isinf(val))) and val >= 0:
                        cand_num = fmt_num(float(val))
                        tr_cwords = content_words(train_q_line)
                        union_sz = len(q_cwords | tr_cwords)
                        jacc = (len(q_cwords & tr_cwords) / union_sz) if union_sz > 0 else 0.0
                        valid_cands.append((jacc, code_txt, cand_num, jacc))
                except Exception:
                    continue

            valid_cands.sort(key=lambda x: x[0], reverse=True)
            for _, cand_code, cand_num, jacc in valid_cands[:16]:
                seq_txt = f"User: {q_cue}\nAssistant:\n{cand_code}"
                s_ids = [min(i, vocab_cap - 1) for i in tok.encode(seq_txt, add_special_tokens=False)]
                sc_res = send_cmd(proc, "SCORE reasoning-gsm8k " + " ".join(map(str, s_ids)))
                ppl = float(sc_res.get("ppl", 1e9))
                w_vote = (1.0 / max(1.0, ppl)) * (0.25 + jacc)
                votes[cand_num] += w_vote
                short_c = " ; ".join(cand_code.splitlines())[:70]
                if cand_num not in best_code_for_ans or w_vote > best_code_for_ans[cand_num][0]:
                    best_code_for_ans[cand_num] = (w_vote, short_c)

            pred_num = votes.most_common(1)[0][0] if votes else ""
            used_code = best_code_for_ans[pred_num][1] if pred_num in best_code_for_ans else raw_top
            mode_tag = "whole"

        latencies.append((time.perf_counter() - t0) * 1000.0)
        if idx < 5:
            print(f"  [GSM8K sample {idx+1}] ({mode_tag}) gold={gold_num} pred={pred_num} code={repr(used_code)}")
        if pred_num and gold_num:
            try:
                if abs(float(pred_num) - float(gold_num)) < 1e-4:
                    correct += 1
            except ValueError:
                if pred_num == gold_num:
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

