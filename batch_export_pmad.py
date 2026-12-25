#!/usr/bin/env python3
"""
batch_export_pmad.py
Loops over Hugging Face open-weights models using the low-RAM (<1.5 GB) shard
extractor (`export_cartridge_lowram`), saves each ~160-276 MB .pmad cartridge,
and purges the downloaded safetensors cache after each export.

Usage:
  python3 batch_export_pmad.py
  python3 batch_export_pmad.py --models-file my_models.txt --vocab-cap 131072 --out-dir cartridges
"""

import argparse
import gc
import os
import re
import shutil
import torch
from export_hf_to_pmad_lowram import export_cartridge_lowram

DEFAULT_MODELS = [
    # Math / Lean 4 / Theorem Proving
    "deepseek-ai/DeepSeek-Prover-V1.5-RL",
    "AI-MO/Kimina-Prover-Preview-Distill-1.5B",
    "Qwen/Qwen2.5-Math-1.5B",
    # Code / Systems / Formal Verification
    "Qwen/Qwen2.5-Coder-1.5B",
    # General Reasoning / Science
    "Qwen/Qwen2.5-1.5B",
    "meta-llama/Llama-3.2-1B",
]


def slugify(model_id: str) -> str:
    return "pmad_" + re.sub(r"[^a-zA-Z0-9]+", "_", model_id).strip("_").lower()


def clear_hf_model_cache(model_id: str):
    hf_hub = os.path.expanduser("~/.cache/huggingface/hub")
    repo_dir = os.path.join(hf_hub, "models--" + model_id.replace("/", "--"))
    if os.path.isdir(repo_dir):
        shutil.rmtree(repo_dir, ignore_errors=True)
    blobs_dir = os.path.join(hf_hub, "blobs")
    if os.path.isdir(blobs_dir):
        shutil.rmtree(blobs_dir, ignore_errors=True)
        os.makedirs(blobs_dir, exist_ok=True)
    print(f"      [cleanup] Cleared HF cache & shared blobs for {model_id}")

def load_model_list(models_file: str) -> list[str]:
    if not models_file:
        return DEFAULT_MODELS
    models = []
    with open(models_file, "r") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                models.append(line)
    return models


def main():
    parser = argparse.ArgumentParser(description="Low-RAM batch exporter for Hugging Face -> .pmad cartridges")
    parser.add_argument("--models-file", default="", help="Optional newline-separated file of HF model IDs")
    parser.add_argument("--out-dir", default="cartridges", help="Output directory for .pmad files")
    parser.add_argument("--vocab-cap", type=int, default=131072, help="Vocab cap (0 = full model vocab)")
    parser.add_argument("--n-osc", type=int, default=128, help="Oscillator manifold dimension (default: 128)")
    parser.add_argument("--temp", type=float, default=1.0, help="Teacher softmax distillation temperature")
    parser.add_argument("--corpus", default="", help="Optional domain token ID file to imprint RG basins")
    parser.add_argument("--keep-cache", action="store_true", help="Keep downloaded Hugging Face shard cache")
    args = parser.parse_args()

    models = load_model_list(args.models_file)
    os.makedirs(args.out_dir, exist_ok=True)
    exported = []

    for idx, model_id in enumerate(models, 1):
        prefix = os.path.join(args.out_dir, slugify(model_id))
        expected_file = f"{prefix}_v{args.vocab_cap}.pmad" if args.vocab_cap > 0 else ""

        if expected_file and os.path.exists(expected_file):
            print(f"[{idx}/{len(models)}] Skipping {model_id} (already exists: {expected_file})")
            exported.append(expected_file)
            continue

        print("\n============================================================")
        print(f"[{idx}/{len(models)}] Low-RAM Exporting: {model_id} -> {prefix}_v*.pmad")
        print("============================================================")
        try:
            export_cartridge_lowram(
                model_id=model_id,
                out_prefix=prefix,
                vocab_cap=args.vocab_cap,
                n_osc=args.n_osc,
                temperature=args.temp,
                corpus_path=args.corpus,
            )
            exported.append(prefix)
        except Exception as e:
            print(f"[!] Failed on {model_id}: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not args.keep_cache and not os.path.exists(model_id):
                clear_hf_model_cache(model_id)

    print("\n=== Batch Export Complete ===")
    for p in exported:
        print(" ->", p)


if __name__ == "__main__":
    main()
