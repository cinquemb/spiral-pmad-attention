#!/usr/bin/env python3
"""
distill_hf_logits.py
Low-RAM streaming soft-logit + SU(2)^32 embedding distillation from a Hugging Face
teacher model directly into a .pmad cartridge on CPU.
Supports local files/directories OR streaming Hugging Face datasets (`--hf-dataset`)
with flat preallocated NumPy CSR buffers (~116 MB) and TemporaryDirectory cleanup.
"""

import argparse
import gc
import glob
import os
import struct
import tempfile
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAGIC_PMAD = 0x504D4144
NGRAM_BASINS = 8388608
BASIN_K = 2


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

                # Format MMLU multiple-choice rows to match eval_mmlu (`Question: ...\nAnswer: ...`)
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


def update_flat_csr_row(row_tok: np.ndarray, row_w: np.ndarray, v: int, w_add: float):
    # In-place update on fixed-width [K] NumPy row (zero dict allocation)
    match = np.where(row_tok == v)[0]
    if match.size > 0:
        row_w[match[0]] += w_add
        return
    empty = np.where(row_tok == -1)[0]
    if empty.size > 0:
        idx = empty[0]
        row_tok[idx] = v
        row_w[idx] = w_add
        return
    min_idx = int(np.argmin(row_w))
    if w_add > row_w[min_idx]:
        row_tok[min_idx] = v
        row_w[min_idx] = w_add


def record_basin_np(ng_tok: np.ndarray, ng_cnt: np.ndarray, ng_tot_cnt: np.ndarray, b_idx: int, v: int):
    if ng_tot_cnt[b_idx] < 65000:
        ng_tot_cnt[b_idx] += 1
    base = b_idx * BASIN_K
    for r in range(BASIN_K):
        if ng_tok[base + r] == v:
            if ng_cnt[base + r] < 65000:
                ng_cnt[base + r] += 1
            if r > 0 and ng_cnt[base + r] > ng_cnt[base + r - 1]:
                ng_tok[base + r], ng_tok[base + r - 1] = ng_tok[base + r - 1], ng_tok[base + r]
                ng_cnt[base + r], ng_cnt[base + r - 1] = ng_cnt[base + r - 1], ng_cnt[base + r]
            return
    for r in range(BASIN_K):
        if ng_tok[base + r] == -1:
            ng_tok[base + r] = v
            ng_cnt[base + r] = 1
            return
    last = base + BASIN_K - 1
    if ng_cnt[last] > 1:
        ng_cnt[last] -= 1
    else:
        ng_tok[last] = v
        ng_cnt[last] = 1


def main():
    import signal
    np.seterr(over="ignore")

    def _sigterm_to_kbint(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _sigterm_to_kbint)

    p = argparse.ArgumentParser(description="Batched low-RAM streaming HF soft-logit + embedding distillation")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Teacher HF causal LM")
    p.add_argument("--corpus", default="", help="Optional local file or directory")
    p.add_argument("--hf-dataset", default="", help="Optional streaming HF dataset (e.g. cais/mmlu or HuggingFaceFW/fineweb-edu)")
    p.add_argument("--hf-config", default="", help="Optional HF dataset config (e.g. all or sample-10BT)")
    p.add_argument("--hf-split", default="train", help="HF dataset split")
    p.add_argument("--base-pmad", required=True, help="Input .pmad cartridge to upgrade")
    p.add_argument("--out", required=True, help="Output distilled .pmad cartridge")
    p.add_argument("--vocab-cap", type=int, default=152064, help="Cartridge vocab size V")
    p.add_argument("--max-tokens", type=int, default=10000000, help="Max streaming tokens to distill")
    p.add_argument("--seq-len", type=int, default=256, help="Chunk sequence length for teacher forward pass")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for CPU AVX2 GEMM speedup")
    p.add_argument("--top-k", type=int, default=64, help="Top-K teacher probabilities per token")
    p.add_argument("--temp", type=float, default=1.2, help="Soft-logit distillation temperature")
    p.add_argument("--logit-scale", type=float, default=4.0, help="CSR weight multiplier for teacher probs")
    p.add_argument("--alpha-spin", type=float, default=0.85, help="Blend weight for pretrained semantic word_spin")
    p.add_argument("--max-csr-deg", type=int, default=64, help="Max outgoing CSR neighbors per token")
    args = p.parse_args()

    assert args.corpus or args.hf_dataset, "Provide --corpus or --hf-dataset"
    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    V = args.vocab_cap

    # 1. Read existing .pmad cartridge into flat NumPy buffers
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

    # Flat fixed-width CSR tables (~116 MB for V=152064, K=64) instead of 152k Python dicts
    K_deg = args.max_csr_deg
    flat_tok = np.full((V, K_deg), -1, dtype=np.int32)
    flat_w = np.zeros((V, K_deg), dtype=np.float32)
    for u in range(V):
        s_idx, e_idx = int(adj_row_ptr[u]), int(adj_row_ptr[u + 1])
        cnt = min(K_deg, e_idx - s_idx)
        if cnt > 0:
            flat_tok[u, :cnt] = adj_tok[s_idx : s_idx + cnt]
            flat_w[u, :cnt] = adj_weight[s_idx : s_idx + cnt].astype(np.float32)
    del adj_row_ptr, adj_tok, adj_weight
    gc.collect()

    uni_counts = p_uni * max(float(args.max_tokens), 1000.0)
    B = max(1, args.batch_size)
    L = args.seq_len
    batch_stride = B * L

    def run_batch(model_ref, batch_seqs: list[list[int]]):
        inp = torch.tensor([s[:-1] for s in batch_seqs], dtype=torch.long)  # [B_cur, L]
        logits = model_ref(inp).logits[:, :, :V]  # keep in float32 for fast topk!
        top_l, top_i = torch.topk(logits, k=min(args.top_k, logits.shape[-1]), dim=-1)
        top_p = torch.softmax(top_l.float() / max(args.temp, 1e-3), dim=-1)

        top_p_np = top_p.cpu().numpy()                         # [B_cur, L, K]
        top_i_np = top_i.cpu().numpy().astype(np.int32)        # [B_cur, L, K]
        seq_arr = np.asarray([s[:-1] for s in batch_seqs], dtype=np.int32)  # [B_cur, L]

        # 1. Vectorized unigram + CSR update across all B_cur * L * K pairs at once
        u_flat = np.repeat(seq_arr.reshape(-1), top_i_np.shape[2])
        v_flat = top_i_np.reshape(-1)
        w_flat = (top_p_np.reshape(-1) * args.logit_scale).astype(np.float32)

        mask = w_flat > 1e-4
        u_m, v_m, w_m = u_flat[mask], v_flat[mask], w_flat[mask]
        np.add.at(uni_counts, v_m, w_m / max(args.logit_scale, 1e-6))

        # Group by unique source token `u` so each row is updated once in NumPy
        order_u = np.argsort(u_m, kind="mergesort")
        u_s, v_s, w_s = u_m[order_u], v_m[order_u], w_m[order_u]
        uniq_u, start_idx = np.unique(u_s, return_index=True)
        end_idx = np.append(start_idx[1:], len(u_s))

        for idx_u, u_val in enumerate(uniq_u):
            s0, e0 = start_idx[idx_u], end_idx[idx_u]
            vs_row = v_s[s0:e0]
            ws_row = w_s[s0:e0]
            # Combine duplicate target tokens `v` within this batch for `u_val`
            uv_row, inv_row = np.unique(vs_row, return_inverse=True)
            uw_row = np.bincount(inv_row, weights=ws_row).astype(np.float32)

            cur_t = flat_tok[u_val]
            cur_w = flat_w[u_val]
            valid_c = cur_t >= 0
            if np.any(valid_c):
                comb_t = np.concatenate([cur_t[valid_c], uv_row])
                comb_w = np.concatenate([cur_w[valid_c], uw_row])
                ut_all, inv_all = np.unique(comb_t, return_inverse=True)
                uw_all = np.bincount(inv_all, weights=comb_w).astype(np.float32)
            else:
                ut_all, uw_all = uv_row, uw_row

            if ut_all.size > K_deg:
                top_k_idx = np.argpartition(-uw_all, K_deg)[:K_deg]
                ut_all = ut_all[top_k_idx]
                uw_all = uw_all[top_k_idx]
            flat_tok[u_val, : ut_all.size] = ut_all
            flat_w[u_val, : ut_all.size] = uw_all
            if ut_all.size < K_deg:
                flat_tok[u_val, ut_all.size :] = -1
                flat_w[u_val, ut_all.size :] = 0.0

        # 2. Vectorized 3-gram & 4-gram RG basin hashes across batch
        v_top1 = top_i_np[:, :, 0]  # [B_cur, L]
        if L >= 3:
            s0 = seq_arr[:, 2:].astype(np.uint32)
            s1 = seq_arr[:, 1:-1].astype(np.uint32)
            s2 = seq_arr[:, :-2].astype(np.uint32)
            h3 = s0 * np.uint32(2654435761)
            h3 = (h3 * np.uint32(1315423911)) ^ (s1 * np.uint32(2246822519) + np.uint32(2))
            h3 = (h3 * np.uint32(1315423911)) ^ (s2 * np.uint32(2246822519) + np.uint32(3))
            b3 = (h3 & np.uint32(NGRAM_BASINS - 1)).reshape(-1)
            t3 = v_top1[:, 2:].reshape(-1)
            for b_idx, tv in zip(b3.tolist(), t3.tolist()):
                record_basin_np(ng_tok, ng_cnt, ng_tot_cnt, b_idx, tv)
        if L >= 4:
            s3 = seq_arr[:, :-3].astype(np.uint32)
            h4 = (h3[:, 1:] * np.uint32(1315423911)) ^ (s3 * np.uint32(2246822519) + np.uint32(4))
            b4 = (h4 & np.uint32(NGRAM_BASINS - 1)).reshape(-1)
            t4 = v_top1[:, 3:].reshape(-1)
            for b_idx, tv in zip(b4.tolist(), t4.tolist()):
                record_basin_np(ng_tok, ng_cnt, ng_tot_cnt, b_idx, tv)

    with tempfile.TemporaryDirectory(prefix="pmad_logit_distill_") as tmp_dir:
        print(f"Loading teacher {args.model} on CPU in float32 (batch_size={B}, seq_len={L})...")
        tok = AutoTokenizer.from_pretrained(args.model, cache_dir=tmp_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, cache_dir=tmp_dir, trust_remote_code=True
        )
        model.eval()

        emb_raw = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        print(f"Projecting {emb_raw.shape[0]:,} x {emb_raw.shape[1]} embeddings onto SU(2)^{n_spin}...")
        sem_quats = project_to_su2_spinors(emb_raw, target_v=V, n_spin=n_spin)
        del emb_raw
        dots = np.sum(old_word_spin * sem_quats, axis=2, keepdims=True)
        aligned_sem = np.where(dots < 0.0, -sem_quats, sem_quats)
        blended_spin = (1.0 - args.alpha_spin) * old_word_spin + args.alpha_spin * aligned_sem
        blended_spin /= np.linalg.norm(blended_spin, axis=2, keepdims=True) + 1e-12
        del old_word_spin, sem_quats, aligned_sem
        gc.collect()

        print(f"Streaming & distilling up to {args.max_tokens:,} tokens (Ctrl+C or kill saves progress)...")
        buf_ids: list[int] = list()
        processed = 0
        batch_num = 0

        try:
            with torch.no_grad():
                for doc_txt in iter_corpus_texts(args.corpus, args.hf_dataset, args.hf_config, args.hf_split):
                    if processed >= args.max_tokens:
                        break
                    doc_ids = [t for t in tok.encode(doc_txt, add_special_tokens=False) if 0 <= t < V]
                    buf_ids.extend(doc_ids)

                    while len(buf_ids) >= batch_stride + 1 and processed < args.max_tokens:
                        batch_seqs = [buf_ids[b * L : (b + 1) * L + 1] for b in range(B)]
                        del buf_ids[:batch_stride]
                        run_batch(model, batch_seqs)
                        processed += batch_stride
                        batch_num += 1
                        if batch_num % 4 == 0:
                            gc.collect()
                            rate = processed / max(1e-3, time.time() - t0)
                            print(f"  Streamed {processed:,}/{args.max_tokens:,} tokens ({time.time() - t0:.1f}s, {rate:.1f} tok/s)...", flush=True)
        except KeyboardInterrupt:
            print(f"\n[Graceful Stop] Caught interrupt at {processed:,} tokens — packing & saving checkpoint...", flush=True)

        del model
        gc.collect()

    # Pack flat NumPy CSR buffers back into sorted CSR arrays
    new_row_ptr = np.zeros(V + 1, dtype=np.uint32)
    new_tok_chunks = []
    new_w_chunks = []
    for u in range(V):
        valid = flat_tok[u] >= 0
        toks_u = flat_tok[u, valid]
        ws_u = flat_w[u, valid].astype(np.float64)
        if toks_u.size > 0:
            order = np.argsort(-ws_u)
            toks_u = toks_u[order]
            ws_u = ws_u[order]
            new_tok_chunks.append(toks_u)
            new_w_chunks.append(ws_u)
            word_total_out[u] = max(1.0, float(np.sum(ws_u)))
        else:
            word_total_out[u] = 1.0
        new_row_ptr[u + 1] = new_row_ptr[u] + toks_u.size

    new_adj_tok = np.concatenate(new_tok_chunks) if new_tok_chunks else np.empty(0, dtype=np.int32)
    new_adj_weight = np.concatenate(new_w_chunks) if new_w_chunks else np.empty(0, dtype=np.float64)
    new_p_uni = np.maximum(1e-12, uni_counts)
    new_p_uni /= np.sum(new_p_uni)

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
        f"Saved streaming logit-distilled cartridge -> {args.out} "
        f"(processed {processed:,} tokens, total CSR edges: {len(new_adj_tok):,}) in {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()

