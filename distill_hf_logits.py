#!/usr/bin/env python3
"""
distill_hf_logits.py
Ultra-low-RAM streaming soft-logit distillation piping teacher top-K probabilities
directly into `pmad_daemon`'s C++ `DISTILL_BATCH` command (< 350 MB C++ cartridge RAM,
zero NumPy CSR/basin buffers in Python, periodic auto-save, and graceful Ctrl+C save).
"""

import argparse
import gc
import glob
import os
import signal
import subprocess
import tempfile
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def iter_corpus_texts(corpus_path: str = "", hf_dataset: str = "", hf_config: str = "", hf_split: str = "train"):
    if corpus_path:
        if os.path.isfile(corpus_path):
            with open(corpus_path, "r", encoding="utf-8", errors="ignore") as f:
                yield f.read()
        else:
            for ext in ("*.lean", "*.txt", "*.md", "*.cpp", "*.hpp", "*.py"):
                for fp in sorted(glob.glob(os.path.join(corpus_path, "**", ext), recursive=True)):
                    if "/.lake/" in fp or "/.git/" in fp:
                        continue
                    try:
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            txt = f.read()
                            if txt.strip():
                                yield txt
                    except Exception:
                        pass

    if hf_dataset:
        from datasets import load_dataset
        with tempfile.TemporaryDirectory(prefix="pmad_stream_ds_") as ds_tmp:
            cfg = hf_config if hf_config else None
            ds = load_dataset(hf_dataset, cfg, split=hf_split, streaming=True, cache_dir=ds_tmp)
            for row in ds:
                if isinstance(row.get("train"), dict):
                    row = row["train"]
                elif len(row) == 1 and isinstance(next(iter(row.values())), dict):
                    row = next(iter(row.values()))

                if "question" in row and isinstance(row.get("choices"), list) and "answer" in row:
                    q_s = str(row["question"]).strip()
                    ch_list = row["choices"]
                    ans_idx = int(row["answer"]) if isinstance(row["answer"], int) else -1
                    if 0 <= ans_idx < len(ch_list):
                        yield f"Question: {q_s}\nAnswer: {str(ch_list[ans_idx]).strip()}"
                        continue

                parts = []
                for k in ("question", "instruction", "problem", "text", "content", "choices", "answer", "output", "solution"):
                    val = row.get(k)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                    elif isinstance(val, list):
                        parts.extend(str(x).strip() for x in val if str(x).strip())
                if parts:
                    yield "\n".join(parts)

def main():
    def _sigterm_to_kbint(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _sigterm_to_kbint)

    p = argparse.ArgumentParser(description="Low-RAM C++ daemon streaming HF soft-logit distillation")
    p.add_argument("--daemon", default="./pmad_daemon")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--corpus", default="")
    p.add_argument("--hf-dataset", default="")
    p.add_argument("--hf-config", default="")
    p.add_argument("--hf-split", default="train")
    p.add_argument("--base-pmad", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab-cap", type=int, default=152064)
    p.add_argument("--max-tokens", type=int, default=10000000)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--temp", type=float, default=1.2)
    p.add_argument("--logit-scale", type=float, default=4.0)
    p.add_argument("--save-every", type=int, default=1048576, help="Periodic checkpoint interval in tokens")
    args = p.parse_args()

    assert args.corpus or args.hf_dataset, "Provide --corpus or --hf-dataset"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    V = args.vocab_cap
    B = max(1, args.batch_size)
    L = args.seq_len
    batch_stride = B * L

    proc = subprocess.Popen(
        [args.daemon, f"target:{args.base_pmad}"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    print("Daemon:", proc.stdout.readline().strip(), flush=True)

    def save_now(tag: str):
        proc.stdin.write(f"SAVE target {args.out}\n")
        proc.stdin.flush()
        resp = proc.stdout.readline().strip()
        print(f"[{tag}] {resp}", flush=True)

    processed = 0
    batch_num = 0
    next_save = args.save_every

    with tempfile.TemporaryDirectory(prefix="pmad_logit_distill_") as tmp_dir:
        print(f"Loading teacher {args.model} on CPU in float32 (batch_size={B}, seq_len={L})...", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model, cache_dir=tmp_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, cache_dir=tmp_dir, trust_remote_code=True
        )
        model.eval()

        buf_ids: list[int] = list()
        try:
            with torch.no_grad():
                for doc_txt in iter_corpus_texts(args.corpus, args.hf_dataset, args.hf_config, args.hf_split):
                    if processed >= args.max_tokens:
                        break
                    doc_ids = [t for t in tok.encode(doc_txt, add_special_tokens=False) if 0 <= t < V]
                    buf_ids.extend(doc_ids)

                    while len(buf_ids) >= batch_stride + 1 and processed < args.max_tokens:
                        batch_seqs = [buf_ids[b * L : (b + 1) * L] for b in range(B)]
                        del buf_ids[:batch_stride]

                        inp = torch.tensor(batch_seqs, dtype=torch.long)
                        logits = model(inp).logits[:, :, :V]
                        top_l, top_i = torch.topk(logits, k=min(args.top_k, logits.shape[-1]), dim=-1)
                        top_p = torch.softmax(top_l / max(args.temp, 1e-3), dim=-1)

                        # Stream each sequence's sparse top-K triples directly into C++ DISTILL_BATCH
                        top_p_list = top_p.tolist()
                        top_i_list = top_i.tolist()
                        for b_i, seq_u in enumerate(batch_seqs):
                            triples: list[str] = list()
                            top1_seq: list[str] = list()
                            p_rows = top_p_list[b_i]
                            i_rows = top_i_list[b_i]
                            for pos, u_tok in enumerate(seq_u):
                                pr = p_rows[pos]
                                ir = i_rows[pos]
                                top1_seq.append(str(ir[0]))
                                for k_idx in range(len(ir)):
                                    pv = pr[k_idx]
                                    if pv > 2e-4:
                                        triples.append(f"{u_tok} {ir[k_idx]} {pv:.5f}")
                            n_tr = len(triples)
                            cmd_str = (
                                f"DISTILL_BATCH target {args.logit_scale} {n_tr} "
                                + " ".join(triples)
                                + f" | {len(seq_u)} "
                                + " ".join(map(str, seq_u))
                                + " "
                                + " ".join(top1_seq)
                                + "\n"
                            )
                            proc.stdin.write(cmd_str)
                            proc.stdin.flush()
                            proc.stdout.readline()

                        del inp, logits, top_l, top_i, top_p
                        processed += batch_stride
                        batch_num += 1
                        if batch_num % 8 == 0:
                            gc.collect()
                            rate = processed / max(1e-3, time.time() - t0)
                            print(f"  Streamed {processed:,}/{args.max_tokens:,} tokens ({time.time() - t0:.1f}s, {rate:.1f} tok/s)...", flush=True)
                        if processed >= next_save:
                            save_now(f"Auto-Save @ {processed:,} tok")
                            next_save += args.save_every
        except KeyboardInterrupt:
            print(f"\n[Graceful Stop] Caught interrupt at {processed:,} tokens — saving checkpoint...", flush=True)

        del model
        gc.collect()

    save_now(f"Final @ {processed:,} tok")
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.terminate()

if __name__ == "__main__":
    main()

