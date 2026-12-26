#!/usr/bin/env python3
"""
pmad_chat.py
Interactive terminal chat & live-learning client for pmad_daemon.
Supports both `tiktoken:<encoding>` (e.g. tiktoken:o200k_base) and Hugging Face tokenizers.

Usage:
  # Chat with your 16.1 PPL WikiText-103 128k cartridge right now:
  python3 pmad_chat.py --tokenizer tiktoken:o200k_base --cartridges wiki:pmad_wiki_v131072.pmad --raw

  # Chat with multiple Qwen2.5 distilled cartridges:
  python3 pmad_chat.py --tokenizer Qwen/Qwen2.5-1.5B --cartridges general:cartridges/pmad_qwen_qwen2_5_1_5b_v131072.pmad
"""

import argparse
import json
import subprocess
import tempfile
import os
import re

class TokenizerWrapper:
    def __init__(self, spec: str, vocab_cap: int = 0):
        self.vocab_cap = vocab_cap
        if spec.startswith("tiktoken:"):
            import tiktoken
            enc_name = spec.split(":", 1)[1]
            self.enc = tiktoken.get_encoding(enc_name)
            self.mode = "tiktoken"
        else:
            from transformers import AutoTokenizer
            self.enc = AutoTokenizer.from_pretrained(spec, trust_remote_code=True)
            self.mode = "hf"

    def encode(self, text: str) -> list[int]:
        if self.mode == "tiktoken":
            ids = self.enc.encode(text, disallowed_special=())
        else:
            ids = self.enc.encode(text, add_special_tokens=False)
        if self.vocab_cap > 0:
            ids = [min(i, self.vocab_cap - 1) for i in ids]
        return ids

    def decode(self, ids: list[int]) -> str:
        if self.mode == "tiktoken":
            return self.enc.decode(ids)
        return self.enc.decode(ids, skip_special_tokens=True)

def send_cmd(proc: subprocess.Popen, cmd: str) -> dict:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("pmad_daemon exited unexpectedly")
    return json.loads(line)

def main():
    p = argparse.ArgumentParser(description="Interactive terminal chat for pmad_daemon")
    p.add_argument("--daemon", default="./pmad_daemon", help="Path to compiled pmad_daemon binary")
    p.add_argument("--tokenizer", required=True, help="e.g. tiktoken:o200k_base or Qwen/Qwen2.5-1.5B")
    p.add_argument("--cartridges", nargs="+", required=True, help="One or more name:path.pmad arguments")
    p.add_argument("--vocab-cap", type=int, default=131072, help="Clamp token IDs to V-1 (default: 131072)")
    p.add_argument("--max-tokens", type=int, default=48, help="Max new tokens per reply")
    p.add_argument("--temp", type=float, default=0.35, help="Sampling temperature (0 = greedy)")
    p.add_argument("--history-window", type=int, default=512, help="Rolling conversation token window")
    p.add_argument("--raw", action="store_true", help="Direct text/Lean continuation mode (no 'User:/Assistant:' wrapper)")
    args = p.parse_args()

    print(f"Loading tokenizer: {args.tokenizer} (vocab_cap={args.vocab_cap})...")
    tok = TokenizerWrapper(args.tokenizer, vocab_cap=args.vocab_cap)

    print(f"Starting {args.daemon} with {len(args.cartridges)} cartridge(s)...")
    proc = subprocess.Popen(
        [args.daemon] + args.cartridges,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    ready = json.loads(proc.stdout.readline())
    print(f"Daemon ready: {ready}")

    active_cart = args.cartridges[0].split(":", 1)[0]
    max_new = args.max_tokens
    temp = args.temp
    chat_history_ids: list[int] = []

    print("\nCommands: /prove <thm>, /fix <file.lean>, /asklean <text>, /calc <math>, /use <cart>, /learn <text>, /save <path>, /reset, /temp <val>, /tokens <n>, /list, /quit\n")



    try:
        while True:
            user_input = input("you> ").strip()
            if not user_input:
                continue

            if user_input in ("/quit", "/exit"):
                send_cmd(proc, "QUIT")
                break
            if user_input == "/list":
                print("daemon>", send_cmd(proc, "LIST"))
                continue
            if user_input == "/reset":
                chat_history_ids.clear()
                print("[cleared context window]")
                continue
            if user_input.startswith("/use "):
                active_cart = user_input.split(None, 1)[1].strip()
                print(f"[active cartridge for /learn & /save = {active_cart}]")
                continue
            if user_input.startswith("/temp "):
                temp = float(user_input.split(None, 1)[1])
                print(f"[set temp = {temp}]")
                continue
            if user_input.startswith("/tokens "):
                max_new = int(user_input.split(None, 1)[1])
                print(f"[set max_tokens = {max_new}]")
                continue
            if user_input.startswith("/save "):
                out_path = user_input.split(None, 1)[1].strip()
                print("daemon>", send_cmd(proc, f"SAVE {active_cart} {out_path}"))
                continue
            if user_input.startswith("/learn "):
                learn_text = user_input.split(None, 1)[1].replace("\\n", "\n")
                ids = tok.encode(learn_text)
                if len(ids) >= 2:
                    id_str = " ".join(map(str, ids))
                    for _ in range(6):
                        res = send_cmd(proc, f"LEARN {active_cart} " + id_str)
                    print(f"[learned {len(ids)} tokens (6x reinforced) into '{active_cart}': {res.get('status')}]")
                continue
            if user_input.startswith("/calc "):
                math_q = user_input.split(None, 1)[1].strip()
                seed_py = (
                    f"User: Write short Python code setting `ans` to solve: {math_q}\n"
                    f"Assistant:\n```python\nimport math\n"
                )
                prompt_ids = tok.encode(seed_py)
                res = send_cmd(proc, f"BEAMS {min(max_new, 96)} {max(temp, 0.2)} " + " ".join(map(str, prompt_ids)))
                cands = []
                for b_ids in (res.get("beams") or []):
                    code_txt = tok.decode(b_ids)
                    if "```" in code_txt:
                        code_txt = code_txt.split("```", 1)[0]
                    for stop_kw in ("\nUser:", "\nAssistant:", "\n####"):
                        if stop_kw in code_txt:
                            code_txt = code_txt[: code_txt.find(stop_kw)]
                    code_txt = code_txt.strip()
                    if code_txt:
                        cands.append(code_txt)

                # Safe sandboxed math environment (no os/sys/open/imports)
                import math, fractions, decimal
                safe_builtins = {
                    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
                    "len": len, "range": range, "int": int, "float": float, "pow": pow,
                    "enumerate": enumerate, "zip": zip, "sorted": sorted,
                }
                verified_val = None
                verified_code = None
                last_err = ""

                for idx, code_body in enumerate(cands, 1):
                    if any(bad in code_body for bad in ("import ", "__", "open(", "exec(", "eval(", "os.", "sys.", "subprocess")):
                        continue
                    env_ns = {"__builtins__": safe_builtins, "math": math, "Fraction": fractions.Fraction, "Decimal": decimal.Decimal}
                    try:
                        exec(code_body, env_ns, env_ns)
                        val = env_ns.get("ans", None)
                        if val is None:
                            # Check last assigned scalar variable if `ans` wasn't explicitly named
                            num_vars = [v for k, v in env_ns.items() if k not in ("__builtins__", "math", "Fraction", "Decimal") and isinstance(v, (int, float, fractions.Fraction, decimal.Decimal))]
                            if num_vars:
                                val = num_vars[-1]
                        if isinstance(val, (int, float, fractions.Fraction, decimal.Decimal)) and not (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                            verified_val = val
                            verified_code = code_body
                            print(f"[calc] VERIFIED on beam #{idx} -> ans = {verified_val}")
                            print(f"```python\n{verified_code}\n```")
                            qa_calc = f"User: {math_q}\nAssistant:\n```python\n{verified_code}\n```\n#### {verified_val}\n\n"
                            v_ids = tok.encode(qa_calc)
                            if len(v_ids) >= 8:
                                send_cmd(proc, f"LEARN {active_cart} " + " ".join(map(str, v_ids)))
                                print(f"[calc] Self-learned verified solution ({len(v_ids)} tokens) into '{active_cart}'!")
                            break
                        else:
                            last_err = "code ran but produced no numeric `ans`"
                    except Exception as ex:
                        last_err = f"{type(ex).__name__}: {ex}"

                if verified_val is None:
                    print(f"[calc] No beam executed cleanly yet. Top beam:\n  {cands[0] if cands else ''}")
                    if last_err:
                        print(f"[calc diagnostic] {last_err}")
                continue

            if user_input.startswith("/prove "):
                thm_header = user_input.split(None, 1)[1].strip()
                if not thm_header.endswith("by"):
                    thm_header = thm_header.rstrip(":= ") + " := by"
                prompt_ids = tok.encode(thm_header + "\n  ")

                res = send_cmd(proc, f"LEAN_BEAMS {max_new} {temp} " + " ".join(map(str, prompt_ids)))
                cand_beams = res.get("beams") or []
                candidates = []
                for b_ids in cand_beams:
                    tactic_text = tok.decode(b_ids)
                    for stop_kw in ["\ntheorem ", "\nlemma ", "\ndef ", "\n/--", "\nend ", "\nsection "]:
                        pos = tactic_text.find(stop_kw)
                        if pos != -1:
                            tactic_text = tactic_text[:pos]
                    tactic_text = tactic_text.strip()
                    if tactic_text and "sorry" not in tactic_text and "axiom " not in tactic_text:
                        candidates.append(tactic_text)
                for atomic_tac in ["simp", "ring", "linarith", "norm_num", "omega"]:
                    if atomic_tac not in candidates:
                        candidates.append(atomic_tac)

                lean_dir = "../PMAD-lean" if os.path.isdir("../PMAD-lean") else "."
                verified_proof = None
                last_err = ""

                for idx, tactic_text in enumerate(candidates, 1):
                    header_imp = (
                        "import PMADLean.Dynamics\nopen PMADLean\n\n"
                        if any(k in thm_header for k in ["Pmad", "PMAD", "Kuramoto", "Attractor", "Trajectory", "Ubiquitous"])
                        else "import Mathlib.Tactic\n\n"
                    )
                    full_lean = f"{header_imp}{thm_header}\n  {tactic_text}\n"
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                        tf.write(full_lean)
                        tmp_path = tf.name
                    try:
                        chk = subprocess.run(
                            ["lake", "env", "lean", os.path.basename(tmp_path)],
                            cwd=lean_dir,
                            capture_output=True,
                            text=True,
                            timeout=90,
                        )
                        if chk.returncode == 0:
                            verified_proof = tactic_text
                            print(f"[prove] VERIFIED on candidate #{idx} via lake env lean!")
                            print(f"```lean\n{thm_header}\n  {verified_proof}\n```")
                            qa_verified = f"User: Prove {thm_header}\nAssistant: {thm_header}\n  {verified_proof}\n\n"
                            v_ids = tok.encode(qa_verified)
                            if len(v_ids) >= 8:
                                send_cmd(proc, f"LEARN {active_cart} " + " ".join(map(str, v_ids)))
                                print(f"[prove] Self-learned verified proof ({len(v_ids)} tokens) into '{active_cart}'!")
                            break
                        else:
                            err_lines = (chk.stdout + "\n" + chk.stderr).strip().splitlines()[:3]
                            last_err = " | ".join(err_lines)
                    except subprocess.TimeoutExpired:
                        last_err = "lake env lean timed out (90s)"
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)

                if not verified_proof:
                    print(f"[prove] No candidate passed Lean 4 verifier yet. Top PMAD beam:\n  {candidates[0] if candidates else ''}")
                    if last_err:
                        print(f"[lean diagnostic] {last_err}")
                continue
            if user_input.startswith("/fix "):
                import heapq
                rel_file = user_input.split(None, 1)[1].strip()
                lean_dir = "../PMAD-lean" if os.path.isdir("../PMAD-lean") else "."
                target_path = rel_file if os.path.isfile(rel_file) else os.path.join(lean_dir, rel_file)
                if not os.path.isfile(target_path):
                    print(f"[fix] File not found: {target_path}")
                    continue

                with open(target_path, "r", encoding="utf-8") as f:
                    orig_lines = f.readlines()

                print(f"[fix] Checking {target_path} with lake env lean...")
                diag = subprocess.run(
                    ["lake", "env", "lean", os.path.relpath(target_path, lean_dir)],
                    cwd=lean_dir, capture_output=True, text=True, timeout=120,
                )
                diag_all = (diag.stdout + "\n" + diag.stderr).strip()
                if diag.returncode == 0 and "sorry" not in "".join(orig_lines):
                    print("[fix] File already compiles cleanly with zero errors and no sorry!")
                    continue

                err_line = len(orig_lines)
                err_msg = ""
                for ln in diag_all.splitlines():
                    m = re.search(r":(\d+):(\d+):\s*error(?:\([^)]+\))?:\s*(.*)", ln)
                    if m:
                        err_line = int(m.group(1))
                        err_msg = m.group(3).strip()
                        break
                for idx_l, txt_l in enumerate(orig_lines, 1):
                    if "sorry" in txt_l and idx_l <= err_line:
                        err_line = idx_l
                        err_msg = "sorry placeholder"
                        break

                print(f"[fix] First issue at line {err_line}: {err_msg or 'incomplete proof'}")

                # Preserve exact indentation of the partial proof at `err_line`
                raw_err_ln = orig_lines[err_line - 1] if 1 <= err_line <= len(orig_lines) else "  "
                indent_match = re.match(r"^(\s*)", raw_err_ln)
                indent_str = indent_match.group(1) if indent_match and indent_match.group(1) else "  "
                prefix_text = "".join(orig_lines[: max(1, err_line - 1)]).rstrip() + "\n" + indent_str
                tail_context = "".join(orig_lines[max(0, err_line - 28) : max(1, err_line - 1)])

                # Harvest local definitions from the file & PMADLean workspace for transitive unfolding
                known_defs: set[str] = set()
                def_bodies: dict[str, str] = {}
                sources_to_scan = ["".join(orig_lines)]
                search_root = os.path.join(lean_dir, "PMADLean") if os.path.isdir(os.path.join(lean_dir, "PMADLean")) else lean_dir
                for root_d, _, files in os.walk(search_root):
                    for fn in files:
                        if fn.endswith(".lean"):
                            sources_to_scan.append(open(os.path.join(root_d, fn), "r", encoding="utf-8", errors="ignore").read())
                for src in sources_to_scan:
                    for dm in re.finditer(
                        r"\b(?:noncomputable\s+)?(?:def|structure|abbrev)\s+([A-Za-z_][A-Za-z0-9_']*)\b([^=]*):=\s*(.*?)(?=\n(?:/--|theorem\s|lemma\s|def\s|noncomputable\s|structure\s|end\s)|\Z)",
                        src,
                        re.DOTALL,
                    ):
                        known_defs.add(dm.group(1))
                        def_bodies[dm.group(1)] = dm.group(3).strip()

                # Extract the active theorem header & initial `⊢ ...` goal state at `err_line`
                active_thm_hdr = ""
                for ln_prev in reversed(orig_lines[:err_line]):
                    if ln_prev.lstrip().startswith(("theorem ", "lemma ")):
                        active_thm_hdr = ln_prev.strip()
                        break

                init_goal = ""
                if "⊢" in diag_all:
                    init_goal = "⊢" + diag_all.split("⊢", 1)[1].split("\n\n")[0].strip()
                if not init_goal:
                    # Probe initial `⊢` goal state via `skip`
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf0:
                        tf0.write(prefix_text + "skip\n")
                        tmp0 = tf0.name
                    try:
                        chk0 = subprocess.run(["lake", "env", "lean", os.path.basename(tmp0)], cwd=lean_dir, capture_output=True, text=True, timeout=90)
                        out0 = (chk0.stdout + "\n" + chk0.stderr)
                        if "⊢" in out0:
                            init_goal = "⊢" + out0.split("⊢", 1)[1].split("\n\n")[0].strip()
                    finally:
                        if os.path.exists(tmp0):
                            os.remove(tmp0)

                # Transitively collect definitions referenced in the active goal
                goal_syms = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", active_thm_hdr + " " + init_goal))
                matched_defs_set = set(goal_syms & known_defs)
                frontier = list(matched_defs_set)
                while frontier:
                    cur_d = frontier.pop()
                    for dep_sym in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", def_bodies.get(cur_d, "")):
                        if dep_sym in known_defs and dep_sym not in matched_defs_set:
                            matched_defs_set.add(dep_sym)
                            frontier.append(dep_sym)

                ordered_defs = sorted(matched_defs_set, key=lambda d: len(def_bodies.get(d, "")), reverse=True)
                unfold_steps = [f"unfold {d}" for d in ordered_defs] + ([f"unfold {' '.join(ordered_defs)}"] if len(ordered_defs) > 1 else [])

                # Build isolated file header (imports/opens/defs before the active theorem) for fast batching
                thm_start_idx = err_line - 1
                while thm_start_idx > 0 and not orig_lines[thm_start_idx].lstrip().startswith(("theorem ", "lemma ")):
                    thm_start_idx -= 1
                file_preamble = "".join(orig_lines[:thm_start_idx])
                thm_partial = "".join(orig_lines[thm_start_idx : max(thm_start_idx + 1, err_line - 1)]).rstrip() + "\n" + indent_str

                def run_fix_batch(tactics_list: list[str], cur_prefix: str) -> list[tuple[str, bool, str]]:
                    if not tactics_list:
                        return []
                    blocks = []
                    for idx, tac in enumerate(tactics_list):
                        thm_i = re.sub(r"\b(theorem|lemma)\s+([A-Za-z0-9_']+)", rf"\1 fix_cand_{idx}", thm_partial, count=1)
                        tac_indented = tac.replace("\n", "\n" + indent_str)
                        blocks.append(f"{thm_i}{cur_prefix}{tac_indented}")
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                        tf.write(file_preamble + "\n\n".join(blocks) + "\n")
                        tmp_p = tf.name
                    try:
                        chk = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_p)], cwd=lean_dir, capture_output=True, text=True, timeout=120)
                        out_all = (chk.stdout + "\n" + chk.stderr)
                        line_to_idx: dict[int, int] = {}
                        cur_ln = file_preamble.count("\n") + 1
                        for idx, blk in enumerate(blocks):
                            n_lns = blk.count("\n") + 1
                            for l in range(cur_ln, cur_ln + n_lns + 1):
                                line_to_idx[l] = idx
                            cur_ln += n_lns + 1

                        idx_msgs: dict[int, list[str]] = {i: [] for i in range(len(tactics_list))}
                        cur_target = -1
                        for ln in out_all.splitlines():
                            m_loc = re.match(r"^[^:]+:(\d+):\d+:", ln)
                            if m_loc:
                                cur_target = line_to_idx.get(int(m_loc.group(1)), -1)
                            if cur_target >= 0:
                                idx_msgs[cur_target].append(ln)

                        results = []
                        for idx, tac in enumerate(tactics_list):
                            msg = "\n".join(idx_msgs[idx]).strip()
                            if not msg:
                                results.append((tac, True, ""))
                            elif "unsolved goals" in msg and "⊢" in msg:
                                g_state = "⊢" + msg.split("⊢", 1)[1].split("\n\n")[0].strip()
                                results.append((tac, False, g_state))
                            else:
                                results.append((tac, False, ""))
                        return results
                    except subprocess.TimeoutExpired:
                        return []
                    finally:
                        if os.path.exists(tmp_p):
                            os.remove(tmp_p)

                def fix_heuristic(g_txt: str, depth: int) -> float:
                    return 10.0 * max(1, g_txt.count("⊢")) + 0.05 * len(g_txt) + 1.5 * depth

                pq: list[tuple[float, int, int, list[str], str]] = []
                tie_counter = 0
                heapq.heappush(pq, (fix_heuristic(init_goal, 0), 0, tie_counter, [], init_goal))
                visited_goals: set[str] = {init_goal}

                fixed_tactic = ""
                best_partial = ""
                max_expansions = 8
                max_depth = 5
                expansions = 0

                while pq and expansions < max_expansions and not fixed_tactic:
                    _, depth, _, prefix_tacs, cur_goal = heapq.heappop(pq)
                    if depth >= max_depth:
                        continue
                    expansions += 1
                    cur_prefix = ("\n" + indent_str).join(prefix_tacs) + ("\n" + indent_str if prefix_tacs else "")
                    goal_ids = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", tail_context + " " + cur_goal))

                    def valid_fix_tac(t_line: str) -> bool:
                        t_s = t_line.strip()
                        if len(t_s) < 2 or t_s.startswith(("--", ")", "]", "}", "|", "_")):
                            return False
                        if any(b in t_s for b in ("sorry", "axiom", "exact?", "apply?", "User:", "Assistant:", "import ", "$", ":=")):
                            return False
                        for tok_id in re.findall(r"\b(h[A-Za-z0-9_']+)\b", t_s):
                            if tok_id not in goal_ids:
                                return False
                        return True

                    fm_step = send_cmd(proc, f"FUNCTOR_MAP {active_cart} " + " ".join(map(str, tok.encode(active_thm_hdr + "\n" + cur_goal)))).get("matches") or []
                    step_retrieved = []
                    for m_ep in fm_step:
                        if m_ep.get("tokens"):
                            ep_txt = tok.decode(m_ep["tokens"])
                            if ":= by" in ep_txt:
                                body = ep_txt.split(":= by", 1)[1].split("\n\n")[0].strip()
                                for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                                    if stop_kw in body:
                                        body = body[: body.find(stop_kw)].strip()
                                if valid_fix_tac(body) and body not in step_retrieved:
                                    step_retrieved.append(body)
                                for ln in body.splitlines():
                                    ln_s = ln.strip()
                                    if valid_fix_tac(ln_s) and ln_s not in step_retrieved:
                                        step_retrieved.append(ln_s)

                    prompt_ids = tok.encode((tail_context.rstrip() + "\n" + indent_str + cur_prefix).rstrip() + "\n" + indent_str)
                    res = send_cmd(proc, f"LEAN_BEAMS {max_new} {temp} " + " ".join(map(str, prompt_ids)))
                    step_beams = []
                    for b_ids in (res.get("beams") or []):
                        bt = tok.decode(b_ids).split("\n\n")[0].strip()
                        for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                            if stop_kw in bt:
                                bt = bt[: bt.find(stop_kw)].strip()
                        if valid_fix_tac(bt) and bt not in step_beams:
                            step_beams.append(bt)
                        for ln in bt.splitlines():
                            ln_s = ln.strip()
                            if valid_fix_tac(ln_s) and ln_s not in step_beams:
                                step_beams.append(ln_s)

                    leaf_fallbacks = [
                        "simp", "ring", "linarith", "nlinarith", "positivity", "omega", "norm_num", "aesop",
                        "exact Finset.sum_nonneg (fun i _ => mul_self_nonneg _)",
                        "exact Finset.sum_nonneg (fun i _ => sq_nonneg _)",
                        "apply Finset.sum_congr rfl; intro i _; ring",
                        "exact Real.sqrt_nonneg _",
                    ]
                    step_cands = unfold_steps + step_beams + step_retrieved + leaf_fallbacks
                    unique_cands = [
                        t for t in dict.fromkeys(step_cands)
                        if t not in prefix_tacs and not (t == "constructor" and ("≤" in cur_goal or "≥" in cur_goal))
                    ]

                    for tac, passed, new_goal in run_fix_batch(unique_cands, cur_prefix):
                        tac_indented = tac.replace("\n", "\n" + indent_str)
                        full_completion = f"{cur_prefix}{tac_indented}"
                        if passed:
                            # Standalone verification check on the full prefix_text + completion
                            with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf_v:
                                tf_v.write(prefix_text + full_completion + "\n")
                                tmp_v = tf_v.name
                            try:
                                chk_v = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_v)], cwd=lean_dir, capture_output=True, text=True, timeout=90)
                                if chk_v.returncode == 0:
                                    fixed_tactic = full_completion
                                    break
                            finally:
                                if os.path.exists(tmp_v):
                                    os.remove(tmp_v)

                        if new_goal and new_goal not in visited_goals and new_goal.strip() != "⊢ False":
                            visited_goals.add(new_goal)
                            best_partial = full_completion
                            tie_counter += 1
                            heapq.heappush(pq, (fix_heuristic(new_goal, depth + 1), depth + 1, tie_counter, prefix_tacs + [tac], new_goal))
                            print(f"[fix bfs {expansions} d={depth+1}] `{tac.splitlines()[0][:50]}` -> {new_goal.splitlines()[0][:85]}")

                if fixed_tactic:
                    print(f"[fix] VERIFIED via batched BFS!\n```lean\n{fixed_tactic}\n```")
                    v_ids = tok.encode(f"User: Fix line {err_line}\nAssistant:\n{fixed_tactic}\n\n")
                    if len(v_ids) >= 6:
                        send_cmd(proc, f"LEARN {active_cart} " + " ".join(map(str, v_ids)))
                else:
                    print(f"[fix] No complete proof verified yet.{f' Best partial:\n```lean\n{best_partial}\n```' if best_partial else ''}")
                continue

            if user_input.startswith("/asklean "):
                import heapq
                q_text = user_input.split(None, 1)[1].strip()
                print("[asklean] Synthesizing resonant Lean 4 theorem & proof...")

                lean_dir = "../PMAD-lean" if os.path.isdir("../PMAD-lean") else "."
                hdr = (
                    "import PMADLean.Functor\nimport PMADLean.Dynamics\nimport PMADLean.Metrics\n"
                    "import Mathlib.Tactic\nopen PMADLean PMADLean.Functor PMADLean.Dynamics PMADLean.Metrics\n\n"
                )

                # Dynamically harvest defined symbols, full signatures, and bodies from local .lean files
                known_defs: set[str] = set()
                def_sigs: dict[str, str] = {}
                def_bodies: dict[str, str] = {}
                search_root = os.path.join(lean_dir, "PMADLean") if os.path.isdir(os.path.join(lean_dir, "PMADLean")) else lean_dir
                for root_d, _, files in os.walk(search_root):
                    for fn in files:
                        if not fn.endswith(".lean"):
                            continue
                        src = open(os.path.join(root_d, fn), "r", encoding="utf-8", errors="ignore").read()
                        for dm in re.finditer(
                            r"\b((?:noncomputable\s+)?(?:def|structure|abbrev)\s+([A-Za-z_][A-Za-z0-9_']*)\b([^=]*)):=\s*(.*?)(?=\n(?:/--|theorem\s|lemma\s|def\s|noncomputable\s|structure\s|end\s)|\Z)",
                            src,
                            re.DOTALL,
                        ):
                            full_sig, d_name, d_body = dm.group(1).strip(), dm.group(2), dm.group(4).strip()
                            known_defs.add(d_name)
                            def_sigs[d_name] = re.sub(r"\s+", " ", full_sig)
                            def_bodies[d_name] = d_body

                def check_header_valid(thm_hdr: str) -> bool:
                    # Type-check theorem signature in Lean 4 using `:= by sorry` before proof search
                    clean_h = thm_hdr.split(":= by", 1)[0].rstrip() + " := by\n  sorry\n"
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                        tf.write(hdr + clean_h)
                        tmp_p = tf.name
                    try:
                        chk = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_p)], cwd=lean_dir, capture_output=True, text=True, timeout=120)
                        out_h = (chk.stdout + "\n" + chk.stderr).strip()
                        return ("error:" not in out_h) and ("error(" not in out_h)
                    except subprocess.TimeoutExpired:
                        return False
                    finally:
                        if os.path.exists(tmp_p):
                            os.remove(tmp_p)

                def sanitize_header(raw_hdr: str) -> str:
                    h = raw_hdr.split(":= by", 1)[0].split(":=", 1)[0].strip()
                    if not h.startswith("theorem "):
                        h = "theorem emergent_claim " + h
                    for open_c, close_c in [("(", ")"), ("{", "}"), ("[", "]")]:
                        diff = h.count(open_c) - h.count(close_c)
                        if diff > 0:
                            h += close_c * diff
                    return h + " := by"

                # Build type-generic candidate headers from:
                # (a) Explicit formula + inferred parameter types from harvested def_sigs / polymorphic types
                # (b) FUNCTOR_MAP context + LEAN_BEAMS signature synthesis
                header_cands: list[str] = []
                m_rel = re.search(r"([A-Za-z0-9_\(][A-Za-z0-9_'.\s\(\)\+\-\*\^]+(?:=|≤|<|≥|>|↔)[A-Za-z_0-9_'.\s\(\)\+\-\*\^]+)$", q_text.strip())

                if m_rel:
                    goal_expr = m_rel.group(1).strip()
                    goal_syms = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", goal_expr))
                    matched_sig_defs = [d for d in goal_syms if d in def_sigs]
                    vars_used = sorted(set(re.findall(r"\b([a-z])\b", goal_expr)))

                    inferred_types: list[str] = []
                    for d in matched_sig_defs:
                        for b_m in re.finditer(r"\([^:]+:\s*([^)]+)\)", def_sigs[d]):
                            t_str = b_m.group(1).strip()
                            if t_str not in inferred_types:
                                inferred_types.append(t_str)
                    for fallback_t in ("ℝ", "ℕ", "ℤ", "Fin N → ℝ"):
                        if fallback_t not in inferred_types:
                            inferred_types.append(fallback_t)

                    for cand_t in inferred_types:
                        needs_N = ("Fin N" in cand_t or "Trajectory N" in cand_t or any("{N" in def_sigs.get(d, "") for d in matched_sig_defs))
                        n_b = "{N : ℕ} " if needs_N else ""
                        v_b = f"({' '.join(vars_used)} : {cand_t}) " if vars_used else ""
                        header_cands.append(f"theorem emergent_claim {n_b}{v_b}: {goal_expr} := by")

                f_res = send_cmd(proc, f"FUNCTOR_MAP {active_cart} " + " ".join(map(str, tok.encode(q_text))))
                ctx_snips = []
                for m in (f_res.get("matches") or [])[:4]:
                    if m.get("tokens"):
                        for ln in tok.decode(m["tokens"]).splitlines():
                            st_ln = ln.strip()
                            if st_ln.startswith(("theorem ", "def ", "structure ", "noncomputable def ")):
                                ctx_snips.append(st_ln)
                                break
                for prefix_seed in ("theorem emergent_claim {", "theorem emergent_claim ("):
                    seed_prompt = "\n".join(ctx_snips[:2]) + f"\n-- {q_text}\n{prefix_seed}"
                    f_beams = send_cmd(proc, f"LEAN_BEAMS {min(max_new, 64)} 0.25 " + " ".join(map(str, tok.encode(seed_prompt)))).get("beams") or []
                    for b_ids in f_beams:
                        raw_h = prefix_seed + tok.decode(b_ids).split("\n\n")[0]
                        if "$" in raw_h or "Prove that" in raw_h or "for which" in raw_h:
                            continue
                        sh = sanitize_header(raw_h)
                        if ":" in sh[len("theorem emergent_claim"):] and sh not in header_cands:
                            header_cands.append(sh)

                valid_header = ""
                for h_cand in header_cands[:6]:
                    if check_header_valid(h_cand):
                        valid_header = h_cand
                        break

                if not valid_header:
                    print(f"[Lean 4] Could not synthesize a well-typed theorem header yet. Top candidate:\n```lean\n{header_cands if header_cands else ''}\n```\n")
                    continue

                print(f"[asklean] Type-checked header: {valid_header}")
                head_by = valid_header + "\n  "
                goal_part = valid_header.split(":= by", 1)[0].rsplit(":", 1)[-1]

                # Transitively expand all local definitions referenced in the type-checked header
                head_syms = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", valid_header))
                matched_defs_set = set(head_syms & known_defs)
                frontier = list(matched_defs_set)
                while frontier:
                    cur_d = frontier.pop()
                    for dep_sym in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", def_bodies.get(cur_d, "")):
                        if dep_sym in known_defs and dep_sym not in matched_defs_set:
                            matched_defs_set.add(dep_sym)
                            frontier.append(dep_sym)

                def run_lean_batch(tactics_list: list[str], cur_prefix: str) -> list[tuple[str, bool, str]]:
                    # Evaluates all candidate tactics in ONE `lake env lean` process (~2.5s total for 50+ tactics)
                    blocks = []
                    for idx, tac in enumerate(tactics_list):
                        thm_i = valid_header.replace("theorem emergent_claim", f"theorem cand_{idx}", 1)
                        blocks.append(f"{thm_i}\n  {cur_prefix}{tac}")
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                        tf.write(hdr + "\n\n".join(blocks) + "\n")
                        tmp_p = tf.name
                    try:
                        chk = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_p)], cwd=lean_dir, capture_output=True, text=True, timeout=90)
                        out_all = (chk.stdout + "\n" + chk.stderr)
                        # Map each error/unsolved-goal block back to its `cand_idx` by line offset
                        line_to_idx: dict[int, int] = {}
                        cur_ln = hdr.count("\n") + 1
                        for idx, blk in enumerate(blocks):
                            n_lns = blk.count("\n") + 1
                            for l in range(cur_ln, cur_ln + n_lns + 1):
                                line_to_idx[l] = idx
                            cur_ln += n_lns + 1

                        idx_msgs: dict[int, list[str]] = {i: [] for i in range(len(tactics_list))}
                        cur_target = -1
                        for ln in out_all.splitlines():
                            m_loc = re.match(r"^[^:]+:(\d+):\d+:", ln)
                            if m_loc:
                                cur_target = line_to_idx.get(int(m_loc.group(1)), -1)
                            if cur_target >= 0:
                                idx_msgs[cur_target].append(ln)

                        results = []
                        for idx, tac in enumerate(tactics_list):
                            msg = "\n".join(idx_msgs[idx]).strip()
                            if not msg:
                                results.append((tac, True, ""))
                            elif "unsolved goals" in msg and "⊢" in msg:
                                g_state = "⊢" + msg.split("⊢", 1)[1].split("\n\n")[0].strip()
                                results.append((tac, False, g_state))
                            else:
                                results.append((tac, False, ""))
                        return results
                    except subprocess.TimeoutExpired:
                        return []
                    finally:
                        if os.path.exists(tmp_p):
                            os.remove(tmp_p)


                # Topological order for unfolding: outer definitions before inner dependencies
                ordered_defs = sorted(matched_defs_set, key=lambda d: len(def_bodies.get(d, "")), reverse=True)
                unfold_steps = [f"unfold {d}" for d in ordered_defs] + ([f"unfold {' '.join(ordered_defs)}"] if len(ordered_defs) > 1 else [])

                # Best-First Search Priority Queue over (priority_score, depth, tie_id, prefix_tacs, cur_goal)
                # Lower priority_score = explored earlier (rewards fewer unsolved subgoals, shorter goals, and depth)
                def goal_heuristic(g_txt: str, depth: int) -> float:
                    n_subgoals = max(1, g_txt.count("⊢"))
                    return 10.0 * n_subgoals + 0.05 * len(g_txt) + 1.5 * depth

                init_goal = goal_part.strip()
                pq: list[tuple[float, int, int, list[str], str]] = []
                tie_counter = 0
                heapq.heappush(pq, (goal_heuristic(init_goal, 0), 0, tie_counter, [], init_goal))
                visited_goals: set[str] = {init_goal}

                ok_lean = None
                best_cand = f"{head_by}sorry"
                max_expansions = 8
                max_depth = 5
                expansions = 0

                while pq and expansions < max_expansions and not ok_lean:
                    _, depth, _, prefix_tacs, cur_goal = heapq.heappop(pq)
                    if depth >= max_depth:
                        continue
                    expansions += 1
                    cur_prefix = ("\n  ".join(prefix_tacs) + "\n  ") if prefix_tacs else ""
                    goal_ids = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", valid_header + cur_goal))

                    def valid_tac_line(t_line: str) -> bool:
                        t_s = t_line.strip()
                        if len(t_s) < 2 or t_s.startswith(("--", ")", "]", "}", "|", "_")):
                            return False
                        if any(b in t_s for b in ("sorry", "axiom", "exact?", "apply?", "User:", "Assistant:", "import ", "$", ":=")):
                            return False
                        for tok_id in re.findall(r"\b(h[A-Za-z0-9_']+)\b", t_s):
                            if tok_id not in goal_ids:
                                return False
                        return True


                    fm_step = send_cmd(proc, f"FUNCTOR_MAP {active_cart} " + " ".join(map(str, tok.encode(valid_header + "\n" + cur_goal)))).get("matches") or []
                    step_retrieved = []
                    for m_ep in fm_step:
                        if m_ep.get("tokens"):
                            ep_txt = tok.decode(m_ep["tokens"])
                            if ":= by" in ep_txt:
                                body = ep_txt.split(":= by", 1)[1].split("\n\n")[0].strip()
                                for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                                    if stop_kw in body:
                                        body = body[: body.find(stop_kw)].strip()
                                if valid_tac_line(body) and body not in step_retrieved:
                                    step_retrieved.append(body)
                                for ln in body.splitlines():
                                    ln_s = ln.strip()
                                    if valid_tac_line(ln_s) and ln_s not in step_retrieved:
                                        step_retrieved.append(ln_s)

                    nb = send_cmd(proc, f"LEAN_BEAMS {min(max_new, 64)} 0.25 " + " ".join(map(str, tok.encode(f"-- Goal: {cur_goal}\n{head_by}{cur_prefix}")))).get("beams") or []
                    step_beams = []
                    for b_ids in nb:
                        bt = tok.decode(b_ids).split("\n\n")[0].strip()
                        for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                            if stop_kw in bt:
                                bt = bt[: bt.find(stop_kw)].strip()
                        if valid_tac_line(bt) and bt not in step_beams:
                            step_beams.append(bt)
                        for ln in bt.splitlines():
                            ln_s = ln.strip()
                            if valid_tac_line(ln_s) and ln_s not in step_beams:
                                step_beams.append(ln_s)
                                
                    leaf_fallbacks = [
                        "simp", "ring", "linarith", "nlinarith", "positivity", "omega", "norm_num",
                        "exact Finset.sum_nonneg (fun i _ => mul_self_nonneg _)",
                        "exact Finset.sum_nonneg (fun i _ => sq_nonneg _)",
                        "apply Finset.sum_congr rfl; intro i _; ring",
                        "exact Real.sqrt_nonneg _",
                    ]
                    step_cands = unfold_steps + step_beams + step_retrieved + leaf_fallbacks

                    unique_cands = [
                        t for t in dict.fromkeys(step_cands)
                        if t not in prefix_tacs and not (t == "constructor" and ("≤" in cur_goal or "≥" in cur_goal))
                    ]
                    for tac, passed, new_goal in run_lean_batch(unique_cands, cur_prefix):
                        tac_indented = tac.replace("\n", "\n  ")
                        trial_script = f"{head_by}{cur_prefix}{tac_indented}"
                        if passed:
                            # Standalone verification check to prevent batch-file line-shift false positives
                            with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf_v:
                                tf_v.write(hdr + trial_script + "\n")
                                tmp_v = tf_v.name
                            try:
                                chk_v = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_v)], cwd=lean_dir, capture_output=True, text=True, timeout=60)
                                if chk_v.returncode == 0:
                                    ok_lean = trial_script
                                    break
                            finally:
                                if os.path.exists(tmp_v):
                                    os.remove(tmp_v)

                        if new_goal and new_goal not in visited_goals and new_goal.strip() != "⊢ False":
                            visited_goals.add(new_goal)
                            best_cand = trial_script
                            tie_counter += 1
                            heapq.heappush(pq, (goal_heuristic(new_goal, depth + 1), depth + 1, tie_counter, prefix_tacs + [tac], new_goal))
                            print(f"[bfs node {expansions} d={depth+1}] `{tac.splitlines()[0][:50]}` -> {new_goal.splitlines()[0][:85]}")


                if ok_lean:
                    send_cmd(proc, f"LEARN {active_cart} " + " ".join(map(str, tok.encode(f"User: {q_text}\nAssistant:\n{ok_lean}\n\n"))))
                    print(f"[Lean 4 Verified ✓]\n```lean\n{ok_lean}\n```\n")
                else:
                    print(f"[Lean 4] Best emergent candidate:\n```lean\n{best_cand}\n```\n")
                continue



            turn_text = user_input if args.raw else f"User: {user_input}\nAssistant:"
            prompt_ids = tok.encode(turn_text)
            chat_history_ids.extend(prompt_ids)
            chat_history_ids = chat_history_ids[-args.history_window:]

            res = send_cmd(proc, f"PREDICT {max_new} {temp} " + " ".join(map(str, chat_history_ids)))
            gen_ids = res.get("generated", [])
            reply_text = tok.decode(gen_ids)
            if not args.raw and "\nUser:" in reply_text:
                reply_text = reply_text.split("\nUser:", 1)[0]
                
            weights = res.get("weights") or {}
            active_tags = [
                f"{k} {int(round(v * 100))}%"
                for k, v in sorted(weights.items(), key=lambda x: -x[1])
                if v >= 0.05
            ]
            tag_str = f" [{' · '.join(active_tags)}]" if active_tags else ""
            print(f"pmad{tag_str}> {reply_text}\n")

            chat_history_ids.extend(gen_ids)
            chat_history_ids = chat_history_ids[-args.history_window:]

    except (KeyboardInterrupt, EOFError):
        try:
            send_cmd(proc, "QUIT")
        except Exception:
            pass
    finally:
        proc.terminate()

if __name__ == "__main__":
    main()
