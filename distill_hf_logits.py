#!/usr/bin/env python3
"""
distill_hf_logits.py
Distills full top-K next-token probability distributions (soft logits) AND
pretrained SU(2)^32 semantic embeddings from a Hugging Face teacher model
directly into a .pmad cartridge on CPU.

Usage:
  python3 distill_hf_logits.py \
    --model Qwen/Qwen2.5-0.5B \
    --corpus /path/to/PMADLean \
    --base-pmad cartridges/pmad_personal_v152064.pmad \
    --out cartridges/pmad_personal_distilled_v152064.pmad \
    --max-tokens 32768 --top-k 32
"""

import argparse
import glob
import os
import struct
import tempfile
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAGIC_PMAD = 0x504D4144
MAGIC_EPIS = 0x45504953


def collect_corpus_text(corpus_path: str) -> str:
    if os.path.isfile(corpus_path):
        with open(corpus_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    texts = []
    for ext in ("*.lean", "*.txt", "*.md", "*.cpp", "*.hpp", "*.py"):
        for fp in sorted(glob.glob(os.path.join(corpus_path, "**", ext), recursive=True)):
            if "/.lake/" in fp or "/.git/" in fp:
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    texts.append(f.read())
            except Exception:
                pass
    return "\n\n".join(texts)


def project_to_su2_spinors(emb: np.ndarray, target_v: int, n_spin: int = 32, seed: int = 2026) -> np.ndarray:
    V_raw, D = emb.shape
    target_dim = n_spin * 4
    col_mean = emb.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    gauss = rng.standard_normal((D, target_dim), dtype=np.float32)
    q_proj, _ = np.linalg.qr(gauss, mode="reduced")

    quats = np.zeros((target_v, n_spin, 4), dtype=np.float64)
    quats[..., 0] = 1.0
    chunk = 8192
    for s in range(0, min(V_raw, target_v), chunk):
        e = min(V_raw, target_v, s + chunk)
        block = emb[s:e] - col_mean
        block /= np.linalg.norm(block, axis=1, keepdims=True) + 1e-12
        proj = (block @ q_proj).reshape(e - s, n_spin, 4).astype(np.float64)
        proj /= np.linalg.norm(proj, axis=2, keepdims=True) + 1e-12
        quats[s:e] = proj
    return quats


def read_vec(f, dtype):
    n = struct.unpack("<Q", f.read(8))[0]
    if n == 0:
        return np.empty(0, dtype=dtype)
    return np.frombuffer(f.read(n * np.dtype(dtype).itemsize), dtype=dtype).copy()


def write_vec(f, arr: np.ndarray):
    f.write(struct.pack("<Q", int(arr.size)))
    if arr.size > 0:
        f.write(arr.tobytes())


def main():
    p = argparse.ArgumentParser(description="Distill HF teacher soft logits + embeddings into .pmad")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Teacher HF causal LM")
    p.add_argument("--corpus", required=True, help="File or directory of domain text / .lean files")
    p.add_argument("--base-pmad", required=True, help="Input .pmad cartridge to upgrade")
    p.add_argument("--out", required=True, help="Output distilled .pmad cartridge")
    p.add_argument("--vocab-cap", type=int, default=152064, help="Cartridge vocab size V")
    p.add_argument("--max-tokens", type=int, default=32768, help="Max corpus tokens to distill")
    p.add_argument("--seq-len", type=int, default=256, help="Chunk sequence length for teacher forward pass")
    p.add_argument("--top-k", type=int, default=32, help="Top-K teacher probabilities per token")
    p.add_argument("--temp", type=float, default=1.2, help="Soft-logit distillation temperature")
    p.add_argument("--logit-scale", type=float, default=4.0, help="CSR weight multiplier for teacher probs")
    p.add_argument("--alpha-spin", type=float, default=0.85, help="Blend weight for pretrained semantic word_spin")
    p.add_argument("--max-csr-deg", type=int, default=64, help="Max outgoing CSR neighbors per token")
    args = p.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    raw_text = collect_corpus_text(args.corpus)
    assert len(raw_text) > 0, f"No text found in {args.corpus}"

    with tempfile.TemporaryDirectory(prefix="pmad_logit_distill_") as tmp_dir:
        print(f"Loading teacher {args.model} on CPU (temp cache auto-cleaned)...")
        tok = AutoTokenizer.from_pretrained(args.model, cache_dir=tmp_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32, cache_dir=tmp_dir, trust_remote_code=True
        )
        model.eval()

        # 1. Extract & project pretrained embed_tokens onto SU(2)^32
        emb_raw = model.get_input_embeddings().weight.detach().cpu().numpy().astype(np.float32)
        V = args.vocab_cap

        # 2. Read existing .pmad cartridge
        with open(args.base_pmad, "rb") as fin:
            magic, v_file, n_osc = struct.unpack("<III", fin.read(12))
            assert magic == MAGIC_PMAD and v_file == V, f"Header mismatch: {hex(magic)}, V={v_file}"
            n_spin = max(8, n_osc // 4)
            n_quats = struct.unpack("<Q", fin.read(8))[0]
            assert n_quats == V * n_spin
            old_word_spin = np.frombuffer(fin.read(n_quats * 32), dtype=np.float64).reshape(V, n_spin, 4).copy()

            n_exp_q = struct.unpack("<Q", fin.read(8))[0]
            expert_spin_bytes = fin.read(n_exp_q * 32)
            n_sb_q = struct.unpack("<Q", fin.read(8))[0]
            sideband_rot_bytes = fin.read(n_sb_q * 32)
            n_esb_q = struct.unpack("<Q", fin.read(8))[0]
            exp_sb_rot_bytes = fin.read(n_esb_q * 32)
            n_ssb_q = struct.unpack("<Q", fin.read(8))[0]
            skip_sb_rot_bytes = fin.read(n_ssb_q * 32)

            class_trans = read_vec(fin, np.float64)
            class_row_sum = read_vec(fin, np.float64)
            class_rep_tok = read_vec(fin, np.int32)
            class_rep_prob = read_vec(fin, np.float64)

            adj_row_ptr = read_vec(fin, np.uint32)
            adj_tok = read_vec(fin, np.int32)
            adj_weight = read_vec(fin, np.float64)

            ng_tok = read_vec(fin, np.int32)
            ng_cnt = read_vec(fin, np.uint16)
            ng_tot_cnt = read_vec(fin, np.uint16)
            word_total_out = read_vec(fin, np.float64)
            word_class = read_vec(fin, np.int32)
            p_uni = read_vec(fin, np.float64)
            tail_episodes = fin.read()

        print(f"Projecting {emb_raw.shape[0]:,} x {emb_raw.shape[1]} embeddings onto SU(2)^{n_spin}...")
        sem_quats = project_to_su2_spinors(emb_raw, target_v=V, n_spin=n_spin)
        del emb_raw
        dots = np.sum(old_word_spin * sem_quats, axis=2, keepdims=True)
        aligned_sem = np.where(dots < 0.0, -sem_quats, sem_quats)
        blended_spin = (1.0 - args.alpha_spin) * old_word_spin + args.alpha_spin * aligned_sem
        blended_spin /= np.linalg.norm(blended_spin, axis=2, keepdims=True) + 1e-12
        del old_word_spin, sem_quats, aligned_sem

        # 3. Tokenize corpus & run teacher forward passes to harvest soft top-K distributions
        ids = tok.encode(raw_text, add_special_tokens=False)[: args.max_tokens]
        ids = [t for t in ids if 0 <= t < V]
        print(f"Distilling top-{args.top_k} soft teacher logits across {len(ids):,} tokens (seq_len={args.seq_len})...")

        # Load existing CSR into Python dicts for sparse merge
        csr_map = [dict() for _ in range(V)]
        for u in range(V):
            s_idx, e_idx = int(adj_row_ptr[u]), int(adj_row_ptr[u + 1])
            for idx in range(s_idx, e_idx):
                v = int(adj_tok[idx])
                if 0 <= v < V:
                    csr_map[u][v] = float(adj_weight[idx])

        uni_counts = p_uni * max(float(len(ids)), 1000.0)
        n_chunks = (len(ids) - 1 + args.seq_len - 1) // args.seq_len

        with torch.no_grad():
            for c_idx in range(n_chunks):
                s = c_idx * args.seq_len
                e = min(len(ids), s + args.seq_len + 1)
                if e - s < 2:
                    break
                inp = torch.tensor([ids[s : e - 1]], dtype=torch.long)
                logits = model(inp).logits[0] / max(args.temp, 1e-3)  # [L, V_model]
                probs = torch.softmax(logits[:, :V], dim=-1)
                top_p, top_i = torch.topk(probs, k=min(args.top_k, probs.shape[-1]), dim=-1)
                top_p_np = top_p.cpu().numpy()
                top_i_np = top_i.cpu().numpy()

                for pos in range(top_p_np.shape[0]):
                    u = ids[s + pos]
                    row = csr_map[u]
                    for k in range(top_p_np.shape[1]):
                        v = int(top_i_np[pos, k])
                        w_add = float(top_p_np[pos, k]) * args.logit_scale
                        if w_add > 1e-4:
                            row[v] = row.get(v, 0.0) + w_add
                            uni_counts[v] += float(top_p_np[pos, k])

                if (c_idx + 1) % 16 == 0 or (c_idx + 1) == n_chunks:
                    print(f"  Chunk {c_idx + 1}/{n_chunks} ({min(e, len(ids)):,}/{len(ids):,} tokens)")

        del model

    # 4. Prune & pack updated CSR arrays
    new_row_ptr = np.zeros(V + 1, dtype=np.uint32)
    new_tok_list = []
    new_w_list = []
    for u in range(V):
        items = sorted(csr_map[u].items(), key=lambda kv: -kv[1])[: args.max_csr_deg]
        new_row_ptr[u + 1] = new_row_ptr[u] + len(items)
        tot_w = 0.0
        for v, w_val in items:
            new_tok_list.append(v)
            new_w_list.append(w_val)
            tot_w += w_val
        word_total_out[u] = max(1.0, tot_w)

    new_adj_tok = np.array(new_tok_list, dtype=np.int32)
    new_adj_weight = np.array(new_w_list, dtype=np.float64)
    new_p_uni = np.maximum(1e-12, uni_counts)
    new_p_uni /= np.sum(new_p_uni)

    # 5. Save upgraded .pmad cartridge
    with open(args.out, "wb") as fout:
        fout.write(struct.pack("<III", MAGIC_PMAD, V, n_osc))
        fout.write(struct.pack("<Q", V * n_spin))
        fout.write(blended_spin.astype(np.float64).tobytes())

        fout.write(struct.pack("<Q", n_exp_q))
        fout.write(expert_spin_bytes)
        fout.write(struct.pack("<Q", n_sb_q))
        fout.write(sideband_rot_bytes)
        fout.write(struct.pack("<Q", n_esb_q))
        fout.write(exp_sb_rot_bytes)
        fout.write(struct.pack("<Q", n_ssb_q))
        fout.write(skip_sb_rot_bytes)

        write_vec(fout, class_trans)
        write_vec(fout, class_row_sum)
        write_vec(fout, class_rep_tok)
        write_vec(fout, class_rep_prob)

        write_vec(fout, new_row_ptr)
        write_vec(fout, new_adj_tok)
        write_vec(fout, new_adj_weight)

        write_vec(fout, ng_tok)
        write_vec(fout, ng_cnt)
        write_vec(fout, ng_tot_cnt)
        write_vec(fout, word_total_out)
        write_vec(fout, word_class)
        write_vec(fout, new_p_uni)
        fout.write(tail_episodes)

    print(
        f"Saved logit-distilled cartridge -> {args.out} "
        f"(CSR edges: {len(adj_tok):,} -> {len(new_adj_tok):,}) in {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
