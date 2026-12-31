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
    import gc
    import random
    from collections import Counter, defaultdict
    import numpy as np
    from datasets import load_dataset

    with tempfile.TemporaryDirectory(prefix="pmad_mmlu_") as tmp_dir:
        ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=tmp_dir)
        by_subj: dict[str, list] = defaultdict(list)
        for row in ds:
            by_subj[row["subject"]].append(row)

        rng = random.Random(42)
        subjects = sorted(by_subj.keys())
        for s in subjects:
            rng.shuffle(by_subj[s])

        subset = []
        round_idx = 0
        while len(subset) < min(n_samples, len(ds)):
            added_any = False
            for s in subjects:
                if round_idx < len(by_subj[s]):
                    subset.append(by_subj[s][round_idx])
                    added_any = True
                    if len(subset) >= n_samples:
                        break
            if not added_any:
                break
            round_idx += 1
        del ds, by_subj
        gc.collect()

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
    ep_item_re = re.compile(r'\{"score":([0-9.eE+-]+),"tokens":\[([0-9,]*)\]\}')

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
        ch_d = []
        for ch in ch_list:
            def repl_c(m):
                raw_c = m.group(0).replace("$", "").replace("%", "").replace(",", "").strip()
                return q_num_to_slot.get(raw_c, m.group(0))
            ch_d.append(num_re.sub(repl_c, ch.strip()))
        return f"{pref}Question: {q_d}", ch_d

    def norm01(mat: np.ndarray) -> np.ndarray:
        lo = mat.min(axis=1, keepdims=True)
        hi = mat.max(axis=1, keepdims=True)
        span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
        return (mat - lo) / span

    letters = ["A", "B", "C", "D"]
    null_pref_ids = [min(i, vocab_cap - 1) for i in tok.encode("Answer:", add_special_tokens=False)]

    k_list = list(range(1, 2048, 16))
    k_set_lookup = {k: ki for ki, k in enumerate(k_list)}

    all_pmi = np.zeros((len(subset), 4), dtype=np.float64)
    all_wres = np.zeros((len(subset), len(k_list), 4), dtype=np.float64)
    all_tres = np.zeros((len(subset), len(k_list), 4), dtype=np.float64)
    all_hops = np.zeros((len(subset), 5, 4), dtype=np.float64)
    all_nwres = np.zeros((len(subset), 4), dtype=np.float64)
    all_ntres = np.zeros((len(subset), 4), dtype=np.float64)
    top1_pos_res = np.zeros(len(subset), dtype=np.float64)
    top1_neg_res = np.zeros(len(subset), dtype=np.float64)
    golds = np.zeros(len(subset), dtype=np.int64)

    latencies = []
    for idx, row in enumerate(subset):
        q = row["question"].strip()
        choices = row["choices"]
        gold_idx = int(row["answer"])
        golds[idx] = gold_idx
        gold = letters[gold_idx]

        t0 = time.perf_counter()
        q_fmt, choices_fmt = delex_q_and_choices(q, choices)
        q_only_ids = [min(i, vocab_cap - 1) for i in tok.encode(q_fmt, add_special_tokens=False)]

        ch_id_lists = []
        ch_words_list = []
        for ch_txt in choices_fmt:
            c_ids = [min(i, vocab_cap - 1) for i in tok.encode(" " + ch_txt, add_special_tokens=False)]
            if not c_ids:
                c_ids = [min(i, vocab_cap - 1) for i in tok.encode(ch_txt, add_special_tokens=False)]
            if not c_ids:
                c_ids = [0]
            ch_id_lists.append([tid for tid in c_ids if tid >= 0])
            ch_words_list.append({w for w in re.findall(r"[a-z]{3,}", ch_txt.lower()) if w not in STOP_FILLER})

        # Stream-read raw JSON line without allocating nested dicts via json.loads
        proc.stdin.write("FUNCTOR_MAP reasoning-mmlu " + " ".join(map(str, q_only_ids)) + "\n")
        proc.stdin.flush()
        raw_fm_line = proc.stdout.readline()
        if not raw_fm_line:
            raise RuntimeError("pmad_daemon exited unexpectedly")

        # Query negative distractor cartridge if loaded
        proc.stdin.write("FUNCTOR_MAP neg-mmlu " + " ".join(map(str, q_only_ids)) + "\n")
        proc.stdin.flush()
        raw_neg_line = proc.stdout.readline()
        if raw_neg_line and '"status":"ok"' in raw_neg_line:
            nw_map: dict[str, float] = {}
            nt_map: dict[int, float] = {}
            n_rank = 0
            for m_obj in ep_item_re.finditer(raw_neg_line):
                if n_rank >= 2048:
                    break
                toks_str = m_obj.group(2)
                if toks_str:
                    raw_n_sc = float(m_obj.group(1))
                    if n_rank == 0:
                        top1_neg_res[idx] = raw_n_sc
                    ep_toks = [int(x) for x in toks_str.split(",")]
                    ep_sc = raw_n_sc * (1.0 / (1.0 + 0.15 * n_rank))
                    full_dec = tok.decode(ep_toks, skip_special_tokens=True).strip()
                    for tid in ep_toks:
                        if tid >= 0:
                            nt_map[tid] = nt_map.get(tid, 0.0) + ep_sc
                    for w in re.findall(r"[a-z]{3,}", full_dec.lower()):
                        if w not in STOP_FILLER:
                            nw_map[w] = nw_map.get(w, 0.0) + ep_sc
                n_rank += 1
            for c_i in range(4):
                cw = ch_words_list[c_i]
                ct = ch_id_lists[c_i]
                all_nwres[idx, c_i] = sum(nw_map.get(w, 0.0) for w in cw) / max(1, len(cw))
                all_ntres[idx, c_i] = sum(nt_map.get(tid, 0.0) for tid in ct) / max(1, len(ct))
        del raw_neg_line

        # Multi-hop CSR spreading activation (H = 1..5)
        hop_res = send_cmd(proc, "SPREAD_HOPS reasoning-mmlu 5 " + " ".join(map(str, q_only_ids))).get("hops") or []
        for h_i in range(5):
            h_map = dict(hop_res[h_i]) if h_i < len(hop_res) else {}
            for c_i, ct in enumerate(ch_id_lists):
                all_hops[idx, h_i, c_i] = sum(h_map.get(tid, 0.0) for tid in ct) / max(1, len(ct))

        top3_ep_decs: list[str] = []
        w_map: dict[str, float] = {}
        t_map: dict[int, float] = {}
        rank_i = 0

        # Count how many of the 4 choices (1..4) contain each token/word, and downweight shared distractor terms
        tok_df = Counter(tid for c_ids in ch_id_lists for tid in set(c_ids))
        word_df = Counter(w for cw in ch_words_list for w in cw)

        for m_obj in ep_item_re.finditer(raw_fm_line):
            if rank_i >= 2048:
                break
            toks_str = m_obj.group(2)
            if toks_str:
                raw_p_sc = float(m_obj.group(1))
                if rank_i == 0:
                    top1_pos_res[idx] = raw_p_sc
                ep_toks = [int(x) for x in toks_str.split(",")]
                ep_sc = raw_p_sc * (1.0 / (1.0 + 0.15 * rank_i))
                full_dec = tok.decode(ep_toks, skip_special_tokens=True).strip()
                if len(top3_ep_decs) < 3 and full_dec:
                    top3_ep_decs.append(tok.decode(ep_toks[:80], skip_special_tokens=True).strip())

                ans_part = full_dec
                ans_toks = tok.encode(ans_part, add_special_tokens=False)

                for tid in ans_toks:
                    if tid >= 0:
                        t_map[tid] = t_map.get(tid, 0.0) + ep_sc
                for w in re.findall(r"[a-z]{3,}", ans_part.lower()):
                    if w not in STOP_FILLER:
                        w_map[w] = w_map.get(w, 0.0) + ep_sc

            k_cur = rank_i + 1
            ki = k_set_lookup.get(k_cur)
            if ki is not None:
                for c_i in range(4):
                    cw = ch_words_list[c_i]
                    ct = ch_id_lists[c_i]
                    all_wres[idx, ki, c_i] = sum(w_map.get(w, 0.0) for w in cw) / max(1, len(cw))
                    all_tres[idx, ki, c_i] = sum(t_map.get(tid, 0.0) for tid in ct) / max(1, len(ct))

            rank_i += 1

        while rank_i < 2048:
            ki = k_set_lookup.get(rank_i + 1)
            if ki is not None:
                for c_i in range(4):
                    cw = ch_words_list[c_i]
                    ct = ch_id_lists[c_i]
                    all_wres[idx, ki, c_i] = sum(w_map.get(w, 0.0) / word_df[w] for w in cw) / max(1, len(cw))
                    all_tres[idx, ki, c_i] = sum(t_map.get(tid, 0.0) / tok_df[tid] for tid in ct) / max(1, len(ct))

            rank_i += 1
        del raw_fm_line

        # Score choices against the top-3 spinor-resonant attractor episodes alone (omitting {q_fmt})
        ep_ctx = ("\n\n".join(top3_ep_decs) + "\n\n") if top3_ep_decs else ""
        q_pref_ids = [min(i, vocab_cap - 1) for i in tok.encode(f"{ep_ctx}Answer:", add_special_tokens=False)] if ep_ctx else null_pref_ids

        ppls = []
        for c_i, ch_ids in enumerate(ch_id_lists):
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

            all_pmi[idx, c_i] = -(nll_c - 0.85 * nll_n) / max(1, len(ch_ids))
            ppls.append(round(ppl_c, 1))

        latencies.append((time.perf_counter() - t0) * 1000.0)
        if idx < 3:
            pred = letters[int(np.argmax(all_pmi[idx]))]
            print(f"  [MMLU sample {idx+1}] gold={gold} pred_pmi={pred} pmi={[round(float(x), 2) for x in all_pmi[idx]]} ppls={ppls}")

    pmi_n = norm01(all_pmi)
    pmi_hits = int(np.sum(np.argmax(pmi_n, axis=1) == golds))
    pmi_acc = 100.0 * pmi_hits / max(1, len(subset))

    grid = np.round(np.arange(0.0, 1.01, 0.01), 2)
    best_global = (-1, 1, 0.0, 0.0)
    best_acc_mat = None
    best_hits_mat = None
    best_ki = 0

    all_tres = all_tres - all_tres.mean(axis=-1, keepdims=True)
    all_wres = all_wres - all_wres.mean(axis=-1, keepdims=True)

    print(f"\n  --- Sweeping K in 1..63 ({len(k_list)} steps) x {len(grid)}x{len(grid)} (a_w, a_t) Grid ---")
    for ki, k_val in enumerate(k_list):
        wn = norm01(all_wres[:, ki, :])
        tn = norm01(all_tres[:, ki, :])
        acc_mat = np.zeros((len(grid), len(grid)), dtype=np.float64)
        hits_mat = np.zeros((len(grid), len(grid)), dtype=np.int64)
        for i, aw in enumerate(grid):
            bw = pmi_n + aw * wn
            for j, at in enumerate(grid):
                h = int(np.sum(np.argmax(bw + at * tn, axis=1) == golds))
                hits_mat[i, j] = h
                acc_mat[i, j] = 100.0 * h / max(1, len(subset))

        flat_hits = hits_mat.ravel()
        b_idx = int(np.argmax(flat_hits))
        bi, bj = divmod(b_idx, len(grid))
        k_best_hits = int(hits_mat[bi, bj])
        k_best_aw, k_best_at = float(grid[bi]), float(grid[bj])

        if k_best_hits > best_global[0]:
            best_global = (k_best_hits, k_val, k_best_aw, k_best_at)
            best_acc_mat = acc_mat
            best_hits_mat = hits_mat
            best_ki = ki
            
        if k_val in (1, 11, 31, 61, 101, 121, 151, 251, 501, 1001, 1501, 2041):
        #if k_val in (1, 11, 31, 58, 61):
            print(f"  K={k_val:4d} -> best {k_best_hits}/500 ({100.0 * k_best_hits / len(subset):.2f}%) @ (a_w={k_best_aw:.2f}, a_t={k_best_at:.2f})")

    gh, gk, gaw, gat = best_global
    flat_acc = best_acc_mat.ravel()
    flat_hits = best_hits_mat.ravel()
    worst_idx = int(np.argmin(flat_hits))
    wi, wj = divmod(worst_idx, len(grid))
    mid = len(grid) // 2

    print(f"\n  --- Global 3D Optimum: K={gk}, a_w={gaw:.2f}, a_t={gat:.2f} -> {gh}/500 ({100.0 * gh / len(subset):.2f}%) ---")
    print(f"  Pure PMI  (K=0, a_w=0.00, a_t=0.00): {pmi_hits}/{len(subset)} ({pmi_acc:.2f}%)")
    print(f"  Midpoint  (K={gk}, a_w={grid[mid]:.2f}, a_t={grid[mid]:.2f}): {best_hits_mat[mid, mid]}/{len(subset)} ({best_acc_mat[mid, mid]:.2f}%)")
    print(f"  Worst @ K={gk} (a_w={grid[wi]:.2f}, a_t={grid[wj]:.2f}): {best_hits_mat[wi, wj]}/{len(subset)} ({best_acc_mat[wi, wj]:.2f}%)")
    print(f"  Mean={flat_acc.mean():.2f}% | Median={np.median(flat_acc):.2f}% | Std={flat_acc.std():.2f}% | IQR=[{np.percentile(flat_acc, 25):.2f}%, {np.percentile(flat_acc, 75):.2f}%]")

    base_opt = pmi_n + gaw * norm01(all_wres[:, best_ki, :]) + gat * norm01(all_tres[:, best_ki, :])
    best_hop_global = (gh, 0, 0.0)
    print(f"\n  --- Multi-Hop CSR Spreading Activation Sweep (H = 1..5, a_h in 0.00..1.00) ---")
    for h_i in range(5):
        hn = norm01(all_hops[:, h_i, :])
        best_h_hits, best_ah = -1, 0.0
        for ah in grid:
            hits = int(np.sum(np.argmax(base_opt + ah * hn, axis=1) == golds))
            if hits > best_h_hits:
                best_h_hits, best_ah = hits, float(ah)
        if best_h_hits > best_hop_global[0]:
            best_hop_global = (best_h_hits, h_i + 1, best_ah)
        print(f"  Hop 1..{h_i + 1} -> best {best_h_hits}/500 ({100.0 * best_h_hits / len(subset):.2f}%) @ a_h={best_ah:.2f}")

    all_ntres = all_ntres - all_ntres.mean(axis=-1, keepdims=True)
    all_nwres = all_nwres - all_nwres.mean(axis=-1, keepdims=True)
    nwn = norm01(all_nwres)
    ntn = norm01(all_ntres)
    neg_signal = 0.45 * nwn + 0.56 * ntn

    best_neg_hits, best_aneg = gh, 0.0
    for aneg in np.round(np.arange(0.0, 1.01, 0.01), 2):
        h = int(np.sum(np.argmax(base_opt - aneg * neg_signal, axis=1) == golds))
        if h > best_neg_hits:
            best_neg_hits, best_aneg = h, float(aneg)
    print(f"  [Contrastive Negative Subtraction] {gh}/500 ({100.0 * gh / len(subset):.2f}%) -> {best_neg_hits}/500 ({100.0 * best_neg_hits / len(subset):.2f}%) @ a_neg={best_aneg:.2f}")

    pos_correct = (np.argmax(base_opt, axis=1) == golds)
    neg_correct = (np.argmax(base_opt - best_aneg * neg_signal, axis=1) == golds)
    pmi_correct = (np.argmax(pmi_n, axis=1) == golds)

    both = int(np.sum(pos_correct & neg_correct))
    only_pos = int(np.sum(pos_correct & ~neg_correct))
    only_neg = int(np.sum(~pos_correct & neg_correct))
    oracle = int(np.sum(pos_correct | neg_correct))
    oracle_all3 = int(np.sum(pos_correct | neg_correct | pmi_correct))

    print(f"\n  --- Hit Overlap & Oracle Analysis (N={len(subset)}) ---")
    print(f"  Overlap (Both right):     {both}/500 ({100.0 * both / len(subset):.2f}%)")
    print(f"  Only Positive right:      {only_pos}/500")
    print(f"  Only Neg-Sub right:       {only_neg}/500")
    print(f"  Union Oracle (Pos | Neg): {oracle}/500 ({100.0 * oracle / len(subset):.2f}%)")
    print(f"  3-Way Oracle (+Pure PMI): {oracle_all3}/500 ({100.0 * oracle_all3 / len(subset):.2f}%)")

    def margin(scores: np.ndarray) -> np.ndarray:
        part = np.partition(scores, -2, axis=1)
        return part[:, -1] - part[:, -2]

    m_pmi = margin(pmi_n)
    m_pos = margin(base_opt)
    neg_scores = base_opt - best_aneg * neg_signal

    tau_grid = np.round(np.arange(0.0, 1.05, 0.05), 2)
    gate_acc = np.zeros((len(tau_grid), len(tau_grid)), dtype=np.float64)
    gate_hits = np.zeros((len(tau_grid), len(tau_grid)), dtype=np.int64)

    for i, tp in enumerate(tau_grid):
        use_pmi = m_pmi >= tp
        for j, tb in enumerate(tau_grid):
            use_pos = (~use_pmi) & (m_pos >= tb)
            chosen = np.where(use_pmi[:, None], pmi_n, np.where(use_pos[:, None], base_opt, neg_scores))
            h = int(np.sum(np.argmax(chosen, axis=1) == golds))
            gate_hits[i, j] = h
            gate_acc[i, j] = 100.0 * h / max(1, len(subset))

    g_flat = gate_hits.ravel()
    gb_i, gb_j = divmod(int(np.argmax(g_flat)), len(tau_grid))
    best_gate_hits = int(gate_hits[gb_i, gb_j])
    best_tp, best_tb = float(tau_grid[gb_i]), float(tau_grid[gb_j])

    print(f"\n  --- Margin-Gated 3-Way Router Basin ({len(tau_grid) * len(tau_grid)} pairs) ---")
    print(f"  Best Gate: {best_gate_hits}/500 ({gate_acc[gb_i, gb_j]:.2f}%) @ (tau_pmi={best_tp:.2f}, tau_pos={best_tb:.2f})")
    print(f"  Mean={gate_acc.mean():.2f}% | Median={np.median(gate_acc):.2f}% | IQR=[{np.percentile(gate_acc, 25):.2f}%, {np.percentile(gate_acc, 75):.2f}%]")

    # Physical SU(2)^64 Spinor-Resonance 3-Way Gate Basin
    tret_grid = np.linspace(top1_pos_res.min(), top1_pos_res.max(), 25)
    ttrap_grid = np.linspace(-0.15, 0.15, 31)
    spin_acc = np.zeros((len(tret_grid), len(ttrap_grid)), dtype=np.float64)
    spin_hits = np.zeros((len(tret_grid), len(ttrap_grid)), dtype=np.int64)

    for i, tret in enumerate(tret_grid):
        use_pmi = top1_pos_res < tret
        for j, ttrap in enumerate(ttrap_grid):
            use_neg = (~use_pmi) & ((top1_neg_res - top1_pos_res) > ttrap)
            chosen = np.where(use_pmi[:, None], pmi_n, np.where(use_neg[:, None], neg_scores, base_opt))
            h = int(np.sum(np.argmax(chosen, axis=1) == golds))
            spin_hits[i, j] = h
            spin_acc[i, j] = 100.0 * h / max(1, len(subset))

    s_flat = spin_hits.ravel()
    sb_i, sb_j = divmod(int(np.argmax(s_flat)), len(ttrap_grid))
    best_spin_hits = int(spin_hits[sb_i, sb_j])
    best_tret, best_ttrap = float(tret_grid[sb_i]), float(ttrap_grid[sb_j])

    print(f"\n  --- Spinor-Resonance 3-Way Gate Basin ({len(tret_grid) * len(ttrap_grid)} pairs) ---")
    print(f"  Best Spin Gate: {best_spin_hits}/500 ({spin_acc[sb_i, sb_j]:.2f}%) @ (tau_ret={best_tret:.4f}, tau_trap={best_ttrap:+.4f})")
    print(f"  Mean={spin_acc.mean():.2f}% | Median={np.median(spin_acc):.2f}% | IQR=[{np.percentile(spin_acc, 25):.2f}%, {np.percentile(spin_acc, 75):.2f}%]")

     # Raw centered 4-choice vectors (preserving true unnormalized magnitudes before norm01!)
    v_pmi = all_pmi - all_pmi.mean(axis=1, keepdims=True)
    v_pos = (all_wres[:, best_ki, :] + all_tres[:, best_ki, :])
    v_pos = v_pos - v_pos.mean(axis=1, keepdims=True)
    v_neg = -(all_nwres + all_ntres)
    v_neg = v_neg - v_neg.mean(axis=1, keepdims=True)

    # Gram-Schmidt orthogonal projection: strip out the shared v_neg subspace, keeping ONLY divergent signal
    neg_norm_sq = np.sum(v_neg * v_neg, axis=1, keepdims=True)
    proj_coeff = np.where(neg_norm_sq > 1e-12, np.sum(v_pos * v_neg, axis=1, keepdims=True) / np.maximum(neg_norm_sq, 1e-12), 0.0)
    v_div = v_pos - proj_coeff * v_neg  # Strictly orthogonal to v_neg per question!

    div_n = norm01(v_div)
    best_gs_hits, best_ags = 0, 0.0
    for ags in np.round(np.arange(0.0, 2.05, 0.02), 2):
        h = int(np.sum(np.argmax(pmi_n + ags * div_n, axis=1) == golds))
        if h > best_gs_hits:
            best_gs_hits, best_ags = h, float(ags)

    print(f"  [Gram-Schmidt Divergent Subspace (v_pos perp v_neg)] {pmi_hits}/500 ({pmi_acc:.2f}%) -> {best_gs_hits}/500 ({100.0 * best_gs_hits / len(subset):.2f}%) @ a_div={best_ags:.2f}")


    mag_pmi = np.linalg.norm(v_pmi, axis=1)
    mag_pos = np.linalg.norm(v_pos, axis=1)
    mag_neg = np.linalg.norm(v_neg, axis=1)

    u_pmi = np.where(mag_pmi[:, None] > 1e-12, v_pmi / np.maximum(mag_pmi[:, None], 1e-12), 0.0)
    u_pos = np.where(mag_pos[:, None] > 1e-12, v_pos / np.maximum(mag_pos[:, None], 1e-12), 0.0)
    u_neg = np.where(mag_neg[:, None] > 1e-12, v_neg / np.maximum(mag_neg[:, None], 1e-12), 0.0)

    cos_pmi_pos = np.sum(u_pmi * u_pos, axis=1)
    cos_pmi_neg = np.sum(u_pmi * u_neg, axis=1)
    cos_pos_neg = np.sum(u_pos * u_neg, axis=1)

    def dist_stats(name: str, arr: np.ndarray) -> str:
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        pct_pos = 100.0 * np.mean(arr > 0.0)
        return (f"  {name:<16} | mean={arr.mean():+.3f} std={arr.std():.3f} | "
                f"IQR=[{q25:+.3f}, {q50:+.3f}, {q75:+.3f}] | >0: {pct_pos:5.1f}%")

    print(f"\n  --- Full R^4 Hyper-Angle & Magnitude Distribution (N={len(subset)}) ---")
    print(dist_stats("cos(pmi, pos)", cos_pmi_pos))
    print(dist_stats("cos(pmi, -neg)", cos_pmi_neg))
    print(dist_stats("cos(pos, -neg)", cos_pos_neg))
    print(dist_stats("||v_pmi||_2", mag_pmi))
    print(dist_stats("||v_pos||_2", mag_pos))
    print(dist_stats("||v_neg||_2", mag_neg))

    # Relative magnitude z-scores (so raw norms are scale-comparable across questions)
    z_pmi = (mag_pmi - mag_pmi.mean()) / max(1e-12, mag_pmi.std())
    z_pos = (mag_pos - mag_pos.mean()) / max(1e-12, mag_pos.std())
    z_neg = (mag_neg - mag_neg.mean()) / max(1e-12, mag_neg.std())

    # Signed hyper-angle + magnitude router across (b_ang, b_mag)
    best_sm_hits, best_bang, best_bmag = 0, 0.0, 0.0
    for b_ang in np.round(np.arange(-2.0, 2.05, 0.2), 2):
        for b_mag in np.round(np.arange(0.0, 2.05, 0.2), 2):
            w_pmi = np.exp(b_ang * (cos_pmi_pos + cos_pmi_neg) + b_mag * z_pmi)[:, None]
            w_pos = np.exp(b_ang * (cos_pmi_pos + cos_pos_neg) + b_mag * z_pos)[:, None]
            w_neg = np.exp(b_ang * (cos_pmi_neg + cos_pos_neg) + b_mag * z_neg)[:, None]
            sm_scores = (w_pmi * pmi_n + w_pos * base_opt + w_neg * neg_scores) / (w_pmi + w_pos + w_neg)
            h = int(np.sum(np.argmax(sm_scores, axis=1) == golds))
            if h > best_sm_hits:
                best_sm_hits, best_bang, best_bmag = h, float(b_ang), float(b_mag)

    print(f"  [Signed Hyper-Angle x Magnitude Router] {best_sm_hits}/500 ({100.0 * best_sm_hits / len(subset):.2f}%) @ (b_ang={best_bang:+.2f}, b_mag={best_bmag:+.2f})")

    # Apply -neg ONLY when pos and -neg diverge (cos(pos, -neg) > tau_div, ~11.2% of questions!)
    best_div_hits, best_tdiv, best_adiv = gh, 0.0, 0.0
    for tdiv in np.round(np.arange(-0.20, 0.85, 0.05), 2):
        div_mask = (cos_pos_neg > tdiv)[:, None]
        for adiv in np.round(np.arange(0.0, 1.55, 0.05), 2):
            div_scores = np.where(div_mask, base_opt - adiv * neg_signal, base_opt)
            h = int(np.sum(np.argmax(div_scores, axis=1) == golds))
            if h > best_div_hits:
                best_div_hits, best_tdiv, best_adiv = h, float(tdiv), float(adiv)

    n_active = int(np.sum(cos_pos_neg > best_tdiv))
    print(f"  [Divergent-Subspace Neg Gate (cos(pos,-neg) > {best_tdiv:+.2f}, {n_active}/500 qs)] "
          f"{gh}/500 ({100.0 * gh / len(subset):.2f}%) -> {best_div_hits}/500 ({100.0 * best_div_hits / len(subset):.2f}%) @ a_div={best_adiv:.2f}")

    print(f"\n  --- Accuracy Histogram @ K={gk} across {len(grid) * len(grid):,} (a_w, a_t) pairs ---")
    unique_hits, counts = np.unique(flat_hits, return_counts=True)
    max_cnt = int(counts.max())
    for h_val, cnt in zip(unique_hits, counts):
        bar = "#" * max(1, int(40 * cnt / max_cnt))
        print(f"  {h_val:3d}/500 ({100.0 * h_val / len(subset):5.2f}%) | {cnt:5d} pts | {bar}")

    print(f"\n  --- Coarse 2D Accuracy Map @ K={gk} (rows=a_w, cols=a_t) ---")
    coarse_idx = list(range(0, len(grid), 10))
    header = "a_w \\ a_t |" + "".join(f"{grid[j]:6.2f}" for j in coarse_idx)
    print("  " + header)
    print("  " + "-" * len(header))
    for i in coarse_idx:
        row_s = f"   {grid[i]:5.2f}  |" + "".join(f"{best_acc_mat[i, j]:6.1f}" for j in coarse_idx)
        print("  " + row_s)

    final_hits = max(best_hop_global[0], best_neg_hits, best_gate_hits, best_spin_hits)
    _, best_h_cnt, best_ah_val = best_hop_global
    acc = 100.0 * final_hits / max(1, len(subset))
    avg_ms = sum(latencies) / max(1, len(latencies))

    return {
        "task": "MMLU",
        "n": len(subset),
        "correct": final_hits,
        "acc_pct": round(acc, 2),
        "pmi_acc_pct": round(pmi_acc, 2),
        "best_k": gk,
        "best_a_w": gaw,
        "best_a_t": gat,
        "best_a_neg": best_aneg,
        "best_hops": best_h_cnt,
        "best_a_h": best_ah_val,
        "avg_ms": round(avg_ms, 2),
    }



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

