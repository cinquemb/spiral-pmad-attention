#!/usr/bin/env python3
"""
distill_hf_embeddings.py
Projects pretrained open-weights token embeddings (e.g. Qwen/Qwen2.5-1.5B, V=152064)
onto SU(2)^32 unit-quaternion spinors (`word_spin`) in a .pmad binary cartridge.

Usage:
  # 1. Create a fresh semantically-grounded Qwen2.5-1.5B 152k cartridge (~8s on CPU):
  python3 distill_hf_embeddings.py --model Qwen/Qwen2.5-1.5B --out cartridges/pmad_semantic_v152064.pmad

  # 2. Or upgrade an existing .pmad cartridge's word_spin in-place while keeping its CSR/episodes:
  python3 distill_hf_embeddings.py --model Qwen/Qwen2.5-1.5B \
      --base-pmad cartridges/pmad_philosophy_v152064.pmad \
      --out cartridges/pmad_philosophy_sem_v152064.pmad
"""

import argparse
import os
import struct
import time
import numpy as np
import torch
import tempfile

from huggingface_hub import hf_hub_download
from safetensors import safe_open

MAGIC_PMAD = 0x504D4144
MAGIC_EPIS = 0x45504953


def load_embed_matrix(model_id: str) -> np.ndarray:
    """Downloads only the embedding shard into a temporary directory, extracts
    `embed_tokens.weight`, and immediately deletes the downloaded safetensors file."""
    with tempfile.TemporaryDirectory(prefix="pmad_hf_tmp_") as tmp_dir:
        for fname in ("model.safetensors", "model-00001-of-00002.safetensors", "model-00001-of-00003.safetensors"):
            try:
                path = hf_hub_download(repo_id=model_id, filename=fname, cache_dir=tmp_dir)
                with safe_open(path, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        if "embed_tokens.weight" in key or "wte.weight" in key:
                            w = f.get_tensor(key).float().numpy().copy()
                            print(f"Loaded {key} from {fname}: shape={w.shape} (temp cache auto-cleaned)")
                            return w
            except Exception:
                continue
        from transformers import AutoModel
        m = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32, cache_dir=tmp_dir)
        w = m.get_input_embeddings().weight.detach().cpu().numpy().copy()
        del m
        print(f"Loaded embeddings via AutoModel: shape={w.shape} (temp cache auto-cleaned)")
        return w



def project_to_su2_spinors(emb: np.ndarray, target_v: int, n_spin: int = 32, seed: int = 2026) -> np.ndarray:
    """Projects [V_raw, D] embeddings onto [target_v, n_spin, 4] unit quaternions in low-RAM chunks."""
    V_raw, D = emb.shape
    target_dim = n_spin * 4
    col_mean = emb.mean(axis=0, keepdims=True)

    rng = np.random.default_rng(seed)
    gauss = rng.standard_normal((D, target_dim), dtype=np.float32)
    q_proj, _ = np.linalg.qr(gauss, mode="reduced")  # [D, target_dim] float32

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
    p = argparse.ArgumentParser(description="Distill HF token embeddings onto SU(2)^32 .pmad spinors")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B", help="HF model repo ID")
    p.add_argument("--base-pmad", default="", help="Optional existing .pmad cartridge to inject word_spin into")
    p.add_argument("--out", default="cartridges/pmad_semantic_v152064.pmad", help="Output .pmad path")
    p.add_argument("--vocab-cap", type=int, default=152064, help="Vocabulary size V")
    p.add_argument("--n-osc", type=int, default=128, help="Oscillator dimension (N_spin = N_osc / 4)")
    p.add_argument("--alpha-blend", type=float, default=0.85, help="Blend weight for semantic spinors when updating --base-pmad")
    args = p.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    emb_raw = load_embed_matrix(args.model)
    V = args.vocab_cap
    n_spin = max(8, args.n_osc // 4)

    print(f"Projecting {emb_raw.shape[0]:,} x {emb_raw.shape[1]} embeddings onto SU(2)^{n_spin} (V={V:,})...")
    sem_quats = project_to_su2_spinors(emb_raw, target_v=V, n_spin=n_spin)

    if args.base_pmad and os.path.isfile(args.base_pmad):
        del emb_raw
        print(f"Injecting semantic SU(2)^{n_spin} manifold into {args.base_pmad}...")
        with open(args.base_pmad, "rb") as fin:
            magic, v_file, n_osc_file = struct.unpack("<III", fin.read(12))
            assert magic == MAGIC_PMAD and v_file == V, f"Mismatch: magic={hex(magic)}, V={v_file}"
            n_quats = struct.unpack("<Q", fin.read(8))[0]
            assert n_quats == V * n_spin, f"Expected {V * n_spin} quats, got {n_quats}"
            old_word_spin = np.frombuffer(fin.read(n_quats * 32), dtype=np.float64).reshape(V, n_spin, 4).copy()
            tail_bytes = fin.read()

        dots = np.sum(old_word_spin * sem_quats, axis=2, keepdims=True)
        aligned_sem = np.where(dots < 0.0, -sem_quats, sem_quats)
        blended = (1.0 - args.alpha_blend) * old_word_spin + args.alpha_blend * aligned_sem
        blended /= np.linalg.norm(blended, axis=2, keepdims=True) + 1e-12

        with open(args.out, "wb") as fout:
            fout.write(struct.pack("<III", MAGIC_PMAD, V, n_osc_file))
            fout.write(struct.pack("<Q", V * n_spin))
            fout.write(blended.astype(np.float64).tobytes())
            fout.write(tail_bytes)

        print(f"Saved upgraded semantic cartridge -> {args.out} in {time.time() - t0:.2f}s")
        return


    # Fresh cartridge initialization with semantic word_spin + quotient classes
    K_top = min(512, max(32, V // 64))
    N_EXP = 8
    K_CLASS_REP = 32
    NGRAM_BASINS = 8388608
    BASIN_K = 2

    rng = np.random.default_rng(2026)
    expert_spin = rng.standard_normal((N_EXP, n_spin, 4))
    expert_spin /= np.linalg.norm(expert_spin, axis=2, keepdims=True) + 1e-12

    id_quat = np.zeros((1, n_spin, 4), dtype=np.float64)
    id_quat[..., 0] = 1.0
    sideband_rot = np.repeat(id_quat, K_top, axis=0)
    exp_sb_rot = np.repeat(id_quat, N_EXP, axis=0)
    skip_sb_rot = np.repeat(id_quat, N_EXP, axis=0)

    class_trans = np.full((K_top, K_top), 0.05, dtype=np.float64)
    class_row_sum = np.full(K_top, 0.05 * K_top, dtype=np.float64)
    class_rep_tok = np.full((K_top, K_CLASS_REP), -1, dtype=np.int32)
    class_rep_prob = np.zeros((K_top, K_CLASS_REP), dtype=np.float64)

    # Seed top-16 semantic nearest neighbors per token in CSR adjacency (low-RAM 256-row blocks)
    K_NN = 16
    emb_u = emb_raw[:V] / (np.linalg.norm(emb_raw[:V], axis=1, keepdims=True) + 1e-12)
    del emb_raw
    adj_row_ptr = np.arange(0, (V + 1) * K_NN, K_NN, dtype=np.uint32)
    adj_tok = np.zeros((V, K_NN), dtype=np.int32)
    adj_weight = np.zeros((V, K_NN), dtype=np.float64)

    V_avail = emb_u.shape[0]
    blk = 256
    for s in range(0, V_avail, blk):
        e = min(V_avail, s + blk)
        sims = emb_u[s:e] @ emb_u.T  # [blk, V_avail]
        for r in range(e - s):
            sims[r, s + r] = -1e9
        top_idx = np.argpartition(-sims, K_NN, axis=1)[:, :K_NN]
        row_ar = np.arange(e - s)[:, None]
        top_vals = sims[row_ar, top_idx]
        order = np.argsort(-top_vals, axis=1)
        adj_tok[s:e] = top_idx[row_ar, order]
        adj_weight[s:e] = np.maximum(0.01, top_vals[row_ar, order])
    del emb_u


    ng_tok = np.full(NGRAM_BASINS * BASIN_K, -1, dtype=np.int32)
    ng_cnt = np.zeros(NGRAM_BASINS * BASIN_K, dtype=np.uint16)
    ng_tot_cnt = np.zeros(NGRAM_BASINS, dtype=np.uint16)
    word_total_out = np.full(V, 1.0, dtype=np.float64)
    word_class = (np.arange(V, dtype=np.int32) % K_top)
    p_uni = np.full(V, 1.0 / V, dtype=np.float64)

    with open(args.out, "wb") as fout:
        fout.write(struct.pack("<III", MAGIC_PMAD, V, args.n_osc))
        write_vec(fout, sem_quats.reshape(-1))
        write_vec(fout, expert_spin.reshape(-1))
        write_vec(fout, sideband_rot.reshape(-1))
        write_vec(fout, exp_sb_rot.reshape(-1))
        write_vec(fout, skip_sb_rot.reshape(-1))
        write_vec(fout, class_trans.reshape(-1))
        write_vec(fout, class_row_sum)
        write_vec(fout, class_rep_tok.reshape(-1))
        write_vec(fout, class_rep_prob.reshape(-1))
        write_vec(fout, adj_row_ptr)
        write_vec(fout, adj_tok.reshape(-1))
        write_vec(fout, adj_weight.reshape(-1))
        write_vec(fout, ng_tok)
        write_vec(fout, ng_cnt)
        write_vec(fout, ng_tot_cnt)
        write_vec(fout, word_total_out)
        write_vec(fout, word_class)
        write_vec(fout, p_uni)
        fout.write(struct.pack("<IQ", MAGIC_EPIS, 0))

    print(f"Saved distilled semantic cartridge -> {args.out} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
