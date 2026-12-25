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

    print("\nCommands: /use <cart>, /learn <text>, /save <path>, /reset, /temp <val>, /tokens <n>, /list, /quit\n")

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


            turn_text = user_input if args.raw else f"User: {user_input}\nAssistant:"
            prompt_ids = tok.encode(turn_text)
            chat_history_ids.extend(prompt_ids)
            chat_history_ids = chat_history_ids[-args.history_window:]

            res = send_cmd(proc, f"PREDICT {max_new} {temp} " + " ".join(map(str, chat_history_ids)))
            gen_ids = res.get("generated", [])
            reply_text = tok.decode(gen_ids)
            if not args.raw and "\nUser:" in reply_text:
                reply_text = reply_text.split("\nUser:", 1)[0]

            print(f"pmad> {reply_text}\n")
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
