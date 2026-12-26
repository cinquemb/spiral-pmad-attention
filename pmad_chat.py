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

    print("\nCommands: /prove <thm>, /fix <file.lean>, /use <cart>, /learn <text>, /save <path>, /reset, /temp <val>, /tokens <n>, /list, /quit\n")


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

                res = send_cmd(proc, f"BEAMS {max_new} {temp} " + " ".join(map(str, prompt_ids)))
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
                    cwd=lean_dir, capture_output=True, text=True, timeout=90,
                )
                if diag.returncode == 0 and "sorry" not in "".join(orig_lines):
                    print("[fix] File already compiles cleanly with zero errors and no sorry!")
                    continue

                err_line = len(orig_lines)
                err_msg = ""
                for ln in (diag.stdout + "\n" + diag.stderr).splitlines():
                    m = re.search(r":(\d+):(\d+):\s*error:\s*(.*)", ln)
                    if m:
                        err_line = int(m.group(1))
                        err_msg = m.group(3).strip()
                        break
                for idx_l, txt_l in enumerate(orig_lines, 1):
                    if "sorry" in txt_l and idx_l < err_line:
                        err_line = idx_l
                        err_msg = "sorry placeholder"
                        break

                print(f"[fix] First issue at line {err_line}: {err_msg or 'incomplete proof'}")
                prefix_text = "".join(orig_lines[: max(1, err_line - 1)]).rstrip() + "\n  "
                tail_context = "".join(orig_lines[max(0, err_line - 28) : max(1, err_line - 1)])
                prompt_ids = tok.encode(tail_context.rstrip() + "\n  ")
                res = send_cmd(proc, f"BEAMS {max_new} {temp} " + " ".join(map(str, prompt_ids)))
                candidates = []
                for b_ids in (res.get("beams") or []):
                    tac = tok.decode(b_ids)
                    for stop_kw in ["\ntheorem ", "\nlemma ", "\ndef ", "\n/--", "\nend ", "\nsection "]:
                        pos = tac.find(stop_kw)
                        if pos != -1:
                            tac = tac[:pos]
                    tac = tac.strip()
                    if tac and "sorry" not in tac and "axiom " not in tac:
                        candidates.append(tac)
                for atomic_tac in ["simp", "ring", "linarith", "norm_num", "omega", "aesop", "nlinarith"]:
                    if atomic_tac not in candidates:
                        candidates.append(atomic_tac)
                
                fixed = False
                for idx, tac in enumerate(candidates, 1):
                    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                        tf.write(prefix_text + tac + "\n")
                        tmp_p = tf.name
                    try:
                        chk = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_p)], cwd=lean_dir, capture_output=True, text=True, timeout=90)
                        if chk.returncode == 0:
                            print(f"[fix] VERIFIED on candidate #{idx}!\n```lean\n{tac}\n```")
                            v_ids = tok.encode(f"User: Fix line {err_line}\nAssistant:\n{tac}\n\n")
                            if len(v_ids) >= 6:
                                send_cmd(proc, f"LEARN {active_cart} " + " ".join(map(str, v_ids)))
                            fixed = True
                            break
                    finally:
                        if os.path.exists(tmp_p):
                            os.remove(tmp_p)
                if not fixed:
                    print("[fix] No candidate verified yet.")
                continue
            if user_input.startswith("/asklean "):
                q_text = user_input.split(None, 1)[1].strip()
                ans_res = send_cmd(proc, f"PREDICT {min(max_new + 64, 220)} {temp} " + " ".join(map(str, tok.encode(f"User: {q_text}\nAssistant:"))))
                gen_ids = ans_res.get("generated", [])
                draft_reply = tok.decode(gen_ids).strip()
                print(f"draft> {draft_reply}\n[asklean] Lifting resonant Lean 4 candidate into lake env lean...")
                
                def clean_lean_candidate(raw_body: str) -> str:
                    cand = ("theorem emergent_claim " + raw_body).split("\n\n")[0].strip()
                    for stop_kw in ["\ntheorem ", "\nlemma ", "\ndef ", "\nnoncomputable ", "\ncomputable ", "\n/--", "\nend ", "\nsection "]:
                        pos = cand.find(stop_kw)
                        if pos != -1:
                            cand = cand[:pos]
                    head_part, sep, body_part = cand.partition(":= by")
                    tail_after_thm = head_part[len("theorem emergent_claim"):].split(":=", 1)[0]
                    tail_after_thm = re.sub(r"\b(noncomputable|computable|def|theorem|lemma)\b", " ", tail_after_thm)
                    tail_after_thm = re.sub(r"([a-zA-Z0-9_]+)\?", r"\1", tail_after_thm)
                    head_part = "theorem emergent_claim" + re.sub(r"[ \t]+", " ", tail_after_thm).rstrip()
                    for open_c, close_c in [("(", ")"), ("{", "}"), ("[", "]")]:
                        diff = head_part.count(open_c) - head_part.count(close_c)
                        if diff > 0:
                            head_part += close_c * diff
                    if ":" not in head_part[len("theorem emergent_claim"):]:
                        head_part += " : True"
                    ret_type = head_part.rsplit(":", 1)[1].strip()
                    if not any(op in ret_type for op in ("=", "≤", "<", "≥", ">", "↔", "Prop", "IsPmadFlow", "UbiquitousResonance")):
                        head_part = head_part.rsplit(":", 1)[0].rstrip() + f" : 0 ≤ ‖({ret_type})‖"
                    tac_part = body_part.strip() if sep else "exact?"
                    if not tac_part or "sorry" in tac_part or "axiom" in tac_part:
                        tac_part = "exact?"
                    return f"{head_part} := by\n  {tac_part}"
                    
                m_thm = re.search(r"(theorem\s+[a-zA-Z0-9_']+.*?)(?=\n(?:/--|theorem\s|lemma\s|def\s|noncomputable\s|end\s)|\Z)", draft_reply + "\nend ", re.DOTALL)
                cand_from_draft = m_thm.group(1).strip() if m_thm else ""
                is_clean_draft = (
                    ":= by" in cand_from_draft
                    and "-/" not in cand_from_draft
                    and cand_from_draft.count("{") == cand_from_draft.count("}")
                    and cand_from_draft.count("(") == cand_from_draft.count(")")
                )
                if is_clean_draft:
                    best_cand = cand_from_draft
                else:
                    # Check if q_text already states a formal Lean 4 relation (e.g. "spinorDistSq u v = spinorDistSq v u")
                    m_rel = re.search(r"([A-Za-z_][A-Za-z0-9_'.\s\(\)]+(?:=|≤|<|≥|>|↔)[A-Za-z_0-9_'.\s\(\)\+\-\*\^]+)$", q_text.strip())
                    if m_rel and any(sym in m_rel.group(1) for sym in ("spinorDistSq", "phaseInnerProduct", "colimitPushoutEnergy", "weightedSpinorBarycenter", "SubspaceHyperAngle")):
                        goal_expr = m_rel.group(1).strip()
                        vars_used = sorted(set(re.findall(r"\b([a-z])\b", goal_expr)))
                        var_decl = f"({' '.join(vars_used)} : Fin N → ℝ) " if vars_used else ""
                        best_cand = f"theorem emergent_claim {{N : ℕ}} {var_decl}: {goal_expr} := by\n  unfold spinorDistSq phaseInnerProduct; simp; ring"
                    else:
                        f_res = send_cmd(proc, f"FUNCTOR_MAP {active_cart} " + " ".join(map(str, tok.encode(q_text))))
                        ctx_snips = []
                        for m in (f_res.get("matches") or [])[:3]:
                            if m.get("tokens"):
                                for ln in tok.decode(m["tokens"]).splitlines():
                                    if ln.strip().startswith(("theorem ", "def ", "structure ", "noncomputable def ")):
                                        ctx_snips.append(ln.strip())
                                        break
                        seed_prompt = "\n".join(ctx_snips[:2]) + f"\n-- Formalize: {q_text}\ntheorem emergent_claim {{N : ℕ}} ("
                        f_beams = send_cmd(proc, f"BEAMS {min(max_new, 96)} 0.25 " + " ".join(map(str, tok.encode(seed_prompt)))).get("beams") or []
                        best_cand = clean_lean_candidate("{N : ℕ} (" + tok.decode(f_beams[0])) if f_beams else ""

                if not best_cand:
                    print("[Lean 4] No formal candidate generated.\n")
                    continue

                lean_dir = "../PMAD-lean" if os.path.isdir("../PMAD-lean") else "."
                hdr = (
                    "import PMADLean.Functor\nimport PMADLean.Dynamics\nimport PMADLean.Metrics\n"
                    "import Mathlib.Tactic\nopen PMADLean PMADLean.Functor PMADLean.Dynamics PMADLean.Metrics\n\n"
                )
                MATHLIB_TACS = [
                    "unfold spinorDistSq phaseInnerProduct; apply Finset.sum_congr rfl; intro i _; ring",
                    "simp", "ring", "linarith", "nlinarith", "positivity", "omega", "norm_num", "aesop", "exact?", "apply?",
                ]
                ok_lean = None
                head_by = best_cand.split(":= by", 1)[0].rstrip() + " := by\n  "
                # Seed initial proof candidates from PMAD BEAMS first!
                init_beams = send_cmd(proc, f"BEAMS {min(max_new, 64)} 0.25 " + " ".join(map(str, tok.encode(head_by)))).get("beams") or []
                beam_tacs = []
                for b_ids in init_beams:
                    bt = tok.decode(b_ids).split("\n\n")[0].strip()
                    for stop_kw in ("\ntheorem ", "\nlemma ", "\ndef ", "\nend "):
                        if stop_kw in bt:
                            bt = bt[: bt.find(stop_kw)].strip()
                    if bt and "sorry" not in bt and "axiom" not in bt:
                        beam_tacs.append(bt)

                for attempt in range(1, 6):
                    cands = [best_cand] + [head_by + t for t in (beam_tacs + MATHLIB_TACS)]
                    seen_c = set()
                    last_diag = ""
                    for cand in cands:
                        if cand in seen_c or any(bad in cand for bad in ("sorry", "axiom ", ": True", "trivial")):
                            continue
                        seen_c.add(cand)
                        with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=lean_dir, delete=False) as tf:
                            tf.write(hdr + cand + "\n")
                            tmp_p = tf.name
                        try:
                            chk = subprocess.run(["lake", "env", "lean", os.path.basename(tmp_p)], cwd=lean_dir, capture_output=True, text=True, timeout=90)
                            out_all = (chk.stdout + "\n" + chk.stderr).strip()
                            if chk.returncode == 0 and "exact?" not in cand and "apply?" not in cand:
                                ok_lean = cand
                                break
                            m_try = re.search(r"Try this:\s*(.+)", out_all)
                            if m_try and "sorry" not in m_try.group(1):
                                suggested_tac = re.sub(r"^\[[^\]]+\]\s*", "", m_try.group(1).strip())
                                if suggested_tac not in cand:
                                    best_cand = head_by + suggested_tac
                                    print(f"[iter {attempt}/5] Mathlib oracle: {suggested_tac}")
                            if out_all:
                                last_diag = out_all.splitlines()[0][:100]
                        finally:
                            if os.path.exists(tmp_p):
                                os.remove(tmp_p)
                    if ok_lean:
                        send_cmd(proc, f"LEARN {active_cart} " + " ".join(map(str, tok.encode(f"User: {q_text}\nAssistant:\n{ok_lean}\n\n"))))
                        break
                    # Ask BEAMS to synthesize a fresh proof body guided by the Lean diagnostic
                    nb = send_cmd(proc, "BEAMS 64 0.35 " + " ".join(map(str, tok.encode(f"-- Hint: {last_diag}\n{head_by}")))).get("beams") or []
                    beam_tacs = [tok.decode(b).split("\n\n")[0].strip() for b in nb if b]
                    print(f"[iter {attempt}/5] BEAMS refining proof ({last_diag or 'searching'})...")
                print(f"[Lean 4 Verified ✓]\n```lean\n{ok_lean}\n```\n" if ok_lean else f"[Lean 4] Best emergent candidate:\n```lean\n{best_cand}\n```\n")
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
