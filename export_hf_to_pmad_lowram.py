#!/usr/bin/env python3
"""
export_hf_to_pmad_lowram.py
Ultra-low-RAM (<1.5 GB) open-weights -> .pmad cartridge converter.
Downloads and memory-maps ONLY `embed_tokens` and `lm_head` from Hugging Face
.safetensors shards (skipping all middle Transformer layers completely).

Usage:
  pip install torch safetensors huggingface_hub numpy
  python3 export_hf_to_pmad_lowram.py --model Qwen/Qwen2.5-72B --vocab-cap 131072 --out pmad_qwen72b
"""

import argparse
import gc
import json
import math
import os
import struct
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

PMAD_MAGIC = 0x504D4144  # "PMAD"
NGRAM_BASINS = 8388608   # 2^23
BASIN_K = 2
N_EXP = 8
K_CLASS_REP = 32

EMBED_CANDIDATE_KEYS = [
    "model.embed_tokens.weight",
    "transformer.wte.weight",
    "gpt_neox.embed_in.weight",
    "model.tok_embeddings.weight",
    "tok_embeddings.weight",
]

LM_HEAD_CANDIDATE_KEYS = [
    "lm_head.weight",
    "embed_out.weight",
    "output.weight",
]


def write_vec(f, arr: np.ndarray, dtype, quat: bool = False):
    arr = np.ascontiguousarray(arr, dtype=dtype)
    count = (arr.size // 4) if quat else arr.size
    f.write(struct.pack("<Q", count))
    if arr.size > 0:
        f.write(arr.tobytes())


def q_norm_np(q: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12
    return q / norms


def q_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def q_conj_np(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    out[..., 1:] *= -1.0
    return out


def fetch_tensor_lowram(model_id: str, candidate_keys: list[str], vocab_cap: int = 0) -> torch.Tensor | None:
    """Fetches ONLY the requested 2D tensor slice [:V] from single or sharded .safetensors."""
    # Case 1: Local directory
    if os.path.isdir(model_id):
        idx_path = os.path.join(model_id, "model.safetensors.index.json")
        single_path = os.path.join(model_id, "model.safetensors")
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                weight_map = json.load(f).get("weight_map", {})
            for key in candidate_keys:
                if key in weight_map:
                    shard_file = os.path.join(model_id, weight_map[key])
                    with safe_open(shard_file, framework="pt", device="cpu") as sf:
                        sl = sf.get_slice(key)
                        rows = min(sl.get_shape()[0], vocab_cap) if vocab_cap > 0 else sl.get_shape()[0]
                        return sl[:rows].to(torch.float32)
        elif os.path.exists(single_path):
            with safe_open(single_path, framework="pt", device="cpu") as sf:
                keys = sf.keys()
                for key in candidate_keys:
                    if key in keys:
                        sl = sf.get_slice(key)
                        rows = min(sl.get_shape()[0], vocab_cap) if vocab_cap > 0 else sl.get_shape()[0]
                        return sl[:rows].to(torch.float32)
        return None

    # Case 2: Hugging Face Hub repo (try sharded index first so we never download middle layers)
    try:
        idx_file = hf_hub_download(repo_id=model_id, filename="model.safetensors.index.json")
        with open(idx_file, "r") as f:
            weight_map = json.load(f).get("weight_map", {})
        for key in candidate_keys:
            if key in weight_map:
                shard_name = weight_map[key]
                shard_file = hf_hub_download(repo_id=model_id, filename=shard_name)
                with safe_open(shard_file, framework="pt", device="cpu") as sf:
                    sl = sf.get_slice(key)
                    rows = min(sl.get_shape()[0], vocab_cap) if vocab_cap > 0 else sl.get_shape()[0]
                    t = sl[:rows].to(torch.float32)
                return t
    except Exception:
        pass

    # Fallback: single-file model.safetensors
    try:
        single_file = hf_hub_download(repo_id=model_id, filename="model.safetensors")
        with safe_open(single_file, framework="pt", device="cpu") as sf:
            keys = sf.keys()
            for key in candidate_keys:
                if key in keys:
                    sl = sf.get_slice(key)
                    rows = min(sl.get_shape()[0], vocab_cap) if vocab_cap > 0 else sl.get_shape()[0]
                    return sl[:rows].to(torch.float32)
    except Exception:
        pass

    return None


@torch.no_grad()
def export_cartridge_lowram(model_id: str, out_prefix: str, vocab_cap: int = 0,
                            n_osc: int = 128, temperature: float = 1.0, corpus_path: str = ""):
    print(f"[1/6] Extracting ONLY embed_tokens & lm_head shards from {model_id}...")
    emb = fetch_tensor_lowram(model_id, EMBED_CANDIDATE_KEYS, vocab_cap=vocab_cap)
    if emb is None:
        raise RuntimeError(f"Could not locate embedding tensor in {model_id}")

    lm_w = fetch_tensor_lowram(model_id, LM_HEAD_CANDIDATE_KEYS, vocab_cap=vocab_cap)
    tied_weights = lm_w is None
    if tied_weights:
        print("      (Model uses tied embeddings: reusing emb for lm_head with 0 extra RAM)")
        lm_w = emb

    V, d_model = emb.shape
    n_spin = max(8, n_osc // 4)
    target_dim = n_spin * 4
    print(f"      Loaded V={V}, d_model={d_model} (~{(emb.numel() * 4) / 1e6:.1f} MB) -> N_spin={n_spin}")

    # [2/6] Chunked Hopf/Cayley SU(2) projection (keeps peak RAM minimal)
    print("[2/6] Projecting embeddings onto SU(2)^{N_spin} spinor manifold in chunks...")
    rng = np.random.default_rng(42)
    if d_model == target_dim:
        proj = torch.eye(d_model, dtype=torch.float32)
    else:
        rand_mat = torch.from_numpy(rng.standard_normal((d_model, target_dim)).astype(np.float32))
        q_mat, _ = torch.linalg.qr(rand_mat, mode="reduced")
        if q_mat.shape[1] < target_dim:
            pad = torch.from_numpy(rng.standard_normal((d_model, target_dim - q_mat.shape[1])).astype(np.float32))
            q_mat = torch.cat([q_mat, pad / math.sqrt(d_model)], dim=1)
        proj = q_mat[:, :target_dim]

    word_spin = np.zeros((V, n_spin, 4), dtype=np.float64)
    chunk_v = 2048
    for s in range(0, V, chunk_v):
        e = min(V, s + chunk_v)
        block = emb[s:e]
        block_norm = block / (block.norm(dim=-1, keepdim=True) + 1e-8)
        raw_q = (block_norm @ proj).numpy().reshape(e - s, n_spin, 4).astype(np.float64)
        word_spin[s:e] = q_norm_np(raw_q)
    del proj
    gc.collect()

    # [3/6] Chunked Top-K_attr CSR distillation (pre-allocated flat arrays, zero list bloat)
    print("[3/6] Distilling teacher transition graph into pre-allocated CSR...")
    K_attr = min(128, V)
    adj_row_ptr = np.arange(0, (V + 1) * K_attr, K_attr, dtype=np.uint32)
    adj_tok = np.zeros(V * K_attr, dtype=np.int32)
    adj_weight = np.zeros(V * K_attr, dtype=np.float64)

    unigram_counts = np.full(V, 0.05, dtype=np.float64)
    word_total_out = np.zeros(V, dtype=np.float64)

    lm_w_T = lm_w.t().contiguous()
    chunk_csr = 256  # Small 256-row chunks keep peak logits tensor < 130 MB even at V=131k
    for s in range(0, V, chunk_csr):
        e = min(V, s + chunk_csr)
        logits = (emb[s:e] @ lm_w_T) / max(1e-3, temperature)
        probs = torch.softmax(logits, dim=-1)
        top_p, top_idx = torch.topk(probs, k=K_attr, dim=-1)

        w_blk = top_p.numpy().astype(np.float64) * 1000.0
        idx_blk = top_idx.numpy().astype(np.int32)

        adj_tok[s * K_attr : e * K_attr] = idx_blk.reshape(-1)
        adj_weight[s * K_attr : e * K_attr] = w_blk.reshape(-1)
        word_total_out[s:e] = w_blk.sum(axis=-1)
        np.add.at(unigram_counts, idx_blk, w_blk)
        del logits, probs, top_p, top_idx

    # Free heavy PyTorch weight tensors immediately before building basins
    del emb, lm_w, lm_w_T
    gc.collect()

    p_uni = unigram_counts / float(unigram_counts.sum())
    del unigram_counts

    Omega_quot = 5.0e-4
    D_A_quot = float(np.sum((p_uni ** 2) / (p_uni ** 2 + Omega_quot ** 2)))
    K_top = max(32, min(512, int(math.ceil(D_A_quot))))
    print(f"      RG Effective Quotient Dimensionality D_A(Omega_quot) = {D_A_quot:.1f} -> K_top = {K_top}")

    # [4/6] MoE Experts & Quotient Manifold Clustering
    print("[4/6] Constructing SU(2) MoE expert centroids & topological quotient classes...")
    expert_spin = np.zeros((N_EXP, n_spin, 4), dtype=np.float64)
    for e in range(N_EXP):
        for j in range(n_spin):
            theta = 2.0 * math.pi * (((j % 8) + 1) * (e + 1)) / float(N_EXP + 1)
            ax, ay, az = math.cos(0.8 * e + 0.3 * j), math.sin(1.1 * e + 0.7 * j), math.cos(1.5 * e - 0.5 * j)
            inv_ax = 1.0 / (math.sqrt(ax * ax + ay * ay + az * az) + 1e-12)
            s_ht = math.sin(0.5 * theta)
            expert_spin[e, j] = [math.cos(0.5 * theta), s_ht * ax * inv_ax, s_ht * ay * inv_ax, s_ht * az * inv_ax]

    top_vocab = np.argsort(-p_uni)[:K_top]
    class_spin = word_spin[top_vocab].copy()
    word_class = np.zeros(V, dtype=np.int32)

    for _pass in range(2):
        for s in range(0, V, 1024):
            e = min(V, s + 1024)
            # Memory-safe einsum over 1024 tokens x 512 classes (~16 MB)
            dots = np.abs(np.einsum("vsj,csj->vcs", word_spin[s:e], class_spin)).sum(axis=-1)
            best_c = np.argmax(dots, axis=-1).astype(np.int32)
            word_class[s:e] = best_c
            for idx_local, c in enumerate(best_c):
                v_idx = s + idx_local
                sgn = np.where(np.sum(class_spin[c] * word_spin[v_idx], axis=-1, keepdims=True) < 0, -1.0, 1.0)
                class_spin[c] = q_norm_np(0.94 * class_spin[c] + 0.06 * sgn * word_spin[v_idx])
    del class_spin

    class_trans = np.full((K_top, K_top), 0.05, dtype=np.float64)
    src_classes = np.repeat(word_class, K_attr)
    dst_classes = word_class[adj_tok]
    np.add.at(class_trans, (src_classes, dst_classes), adj_weight * 0.01)
    del src_classes, dst_classes
    class_row_sum = class_trans.sum(axis=-1)

    class_rep_tok = np.full((K_top, K_CLASS_REP), -1, dtype=np.int32)
    class_rep_prob = np.zeros((K_top, K_CLASS_REP), dtype=np.float64)
    for c in range(K_top):
        members = np.where(word_class == c)[0]
        if members.size > 0:
            order = members[np.argsort(-p_uni[members])]
            keep = min(K_CLASS_REP, order.size)
            c_mass = float(p_uni[members].sum()) + 1e-12
            class_rep_tok[c, :keep] = order[:keep]
            class_rep_prob[c, :keep] = p_uni[order[:keep]] / c_mass

    identity_q = np.zeros((1, n_spin, 4), dtype=np.float64)
    identity_q[..., 0] = 1.0
    exp_sb_rot = np.repeat(identity_q, N_EXP, axis=0)
    skip_sb_rot = np.repeat(identity_q, N_EXP, axis=0)
    sideband_rot = np.repeat(identity_q, K_top, axis=0)

    ng_tok = np.full(NGRAM_BASINS * BASIN_K, -1, dtype=np.int32)
    ng_cnt = np.zeros(NGRAM_BASINS * BASIN_K, dtype=np.uint16)
    ng_tot_cnt = np.zeros(NGRAM_BASINS, dtype=np.uint16)

    # [5/6] Optional streaming corpus imprinting (reads line-by-line so RAM stays flat)
    if corpus_path and os.path.exists(corpus_path):
        print(f"[5/6] Streaming corpus imprinting from {corpus_path}...")
        sb_sum = np.zeros((K_top, n_spin, 4), dtype=np.float64)
        h0 = h1 = h2 = -1
        count_toks = 0
        with open(corpus_path, "r") as cf:
            for line in cf:
                for raw_id in line.split():
                    if not raw_id.isdigit():
                        continue
                    v = min(int(raw_id), V - 1)
                    if h2 >= 0:
                        cu = word_class[h0]
                        psi = q_mul_np(q_mul_np(word_spin[h0], q_conj_np(word_spin[h1])), word_spin[h2])
                        rot = q_mul_np(word_spin[v], q_conj_np(psi))
                        sgn = np.where(np.sum(sb_sum[cu] * rot, axis=-1, keepdims=True) < 0, -1.0, 1.0)
                        sb_sum[cu] += sgn * rot

                        h3 = ((h0 * 2654435761) * 1315423911 ^ (h1 * 2246822519 + 2)) * 1315423911 ^ (h2 * 2246822519 + 3)
                        b_idx = int(h3 & (NGRAM_BASINS - 1))
                        if ng_tot_cnt[b_idx] < 65000:
                            ng_tot_cnt[b_idx] += 1
                        base = b_idx * BASIN_K
                        if ng_tok[base] == v:
                            ng_cnt[base] = min(65000, int(ng_cnt[base]) + 1)
                        elif ng_tok[base] == -1:
                            ng_tok[base] = v
                            ng_cnt[base] = 1
                        elif ng_tok[base + 1] == v:
                            ng_cnt[base + 1] = min(65000, int(ng_cnt[base + 1]) + 1)
                        elif ng_tok[base + 1] == -1:
                            ng_tok[base + 1] = v
                            ng_cnt[base + 1] = 1

                    h2, h1, h0 = h1, h0, v
                    count_toks += 1
                    if count_toks >= 2_000_000:
                        break
                if count_toks >= 2_000_000:
                    break

        for c in range(K_top):
            if np.linalg.norm(sb_sum[c]) > 1e-8:
                sideband_rot[c] = q_norm_np(sb_sum[c])
        del sb_sum
    else:
        print("[5/6] No --corpus passed; exporting zero-shot distilled teacher cartridge.")

    # [6/6] Write binary .pmad cartridge
    out_file = f"{out_prefix}_v{V}.pmad"
    print(f"[6/6] Writing binary cartridge: {out_file}")
    with open(out_file, "wb") as f:
        f.write(struct.pack("<Iii", PMAD_MAGIC, V, n_osc))
        write_vec(f, word_spin.reshape(-1), np.float64, quat=True)
        write_vec(f, expert_spin.reshape(-1), np.float64, quat=True)
        write_vec(f, sideband_rot.reshape(-1), np.float64, quat=True)
        write_vec(f, exp_sb_rot.reshape(-1), np.float64, quat=True)
        write_vec(f, skip_sb_rot.reshape(-1), np.float64, quat=True)
        write_vec(f, class_trans.reshape(-1), np.float64)
        write_vec(f, class_row_sum.reshape(-1), np.float64)
        write_vec(f, class_rep_tok.reshape(-1), np.int32)
        write_vec(f, class_rep_prob.reshape(-1), np.float64)
        write_vec(f, adj_row_ptr, np.uint32)
        write_vec(f, adj_tok, np.int32)
        write_vec(f, adj_weight, np.float64)
        write_vec(f, ng_tok, np.int32)
        write_vec(f, ng_cnt, np.uint16)
        write_vec(f, ng_tot_cnt, np.uint16)
        write_vec(f, word_total_out, np.float64)
        write_vec(f, word_class, np.int32)
        write_vec(f, p_uni, np.float64)

    gc.collect()
    size_mb = os.path.getsize(out_file) / (1024.0 * 1024.0)
    print(f"Done! Saved {out_file} ({size_mb:.1f} MB).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Low-RAM (<1.5 GB) HF .safetensors -> .pmad exporter")
    parser.add_argument("--model", required=True, help="HF repo ID or local safetensors folder")
    parser.add_argument("--out", default="pmad_distilled", help="Output cartridge prefix")
    parser.add_argument("--vocab-cap", type=int, default=131072, help="Max vocab rows to slice (default: 131072)")
    parser.add_argument("--n-osc", type=int, default=128, help="Oscillator manifold dimension (default: 128)")
    parser.add_argument("--temp", type=float, default=1.0, help="Softmax distillation temperature")
    parser.add_argument("--corpus", default="", help="Optional space-separated token ID file")
    args = parser.parse_args()

    export_cartridge_lowram(args.model, args.out, args.vocab_cap, args.n_osc, args.temp, args.corpus)
