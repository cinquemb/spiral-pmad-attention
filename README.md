# With PMAD: CPUs Are All You Need — Replication Package

**Author:** Cinque McFarlane-Blake  
**Preprint DOI (Paper):** [10.13140/RG.2.2.13111.36000](https://doi.org/10.13140/RG.2.2.13111.36000)  
**Zenodo DOI (Code & Archival Release):** [10.5281/zenodo.25516659](https://doi.org/10.5281/zenodo.25516659])  

**Related Repositories:**
* **PMAD-lean (Machine-checked Lean 4 formalizations):** https://github.com/cinquemb/PMAD-lean
* **Spiral-VM:** https://github.com/cinquemb/spiral-vm

## Overview

This repository contains seven standalone, zero-dependency C++17 benchmark executables accompanying the paper *"With PMAD: CPUs Are All You Need; A Phase-Based Alternative to Dense Attention Computation."*

Each executable reproduces the single-threaded CPU timing, live vector-allocation memory ratios, autonomous attractor recall metrics, and sequence-modeling benchmarks reported in **Tables II–X** of the manuscript against dense Euclidean attention baselines.

## Repository Contents & Table Mapping

| File | Benchmark Regime | Paper Reference | Key Capabilities Evaluated |
| :--- | :--- | :--- | :--- |
| `spiral_pmad_bench_5.cpp` | Single-Basin Synchronization & Recall | Table II (Sections IV-A–G, VII-A–D) | Mean-field Kuramoto sync (`O(N)`), dual-tone FDM synthesis, coherent lock-in demodulation, forward-only phase-memory training, and single-pattern autonomous recall (`E_auto = 4.15 × 10⁻¹⁵` at `N = 2048`). |
| `spiral_pmad_bench_9.cpp` | RG-Scaled Multi-Harmonic Multi-Pattern Recall | Tables III & IV (Sections IV-H, VII-E) | End-to-end retrieval across `P = 32` correlated, non-orthogonal attractors using `H = clamp(⌊D_A(Ω)/10⌋, 1, 8)` harmonics and annealed coherence gating, plus capacity sweeps up to `P = 128` (`P/N = 0.0625`). |
| `spiral_pmad_bench_11.cpp` | Equivariant Phase-Overlap State-Space Model (`Spiral-PMAD-SSM`) | Table V (Sections IV-I, VII-F) | Discrete token embedding (`V = 32`) onto `𝕋^{N_osc}` (`N_osc = d = 128`), forward-only circular phase-rotation learning, coherence-gated Kuramoto denoising under 15% test token corruption, and head-to-head perplexity/accuracy vs. a 250-epoch trained causal Transformer. |
| `spiral_pmad_bench_12.cpp` | State-Routed Non-Abelian A₅ Sequence Model (`Spiral-PMAD-StateRouted`) | Table VI (Sections IV-J, VII-G) | Non-Abelian Alternating Group `A₅` (`V = 60`, `ab ≠ ba`) with state-dependent generator switching, single-pass forward-only circular phasor accumulation (`9,054×` total training speedup at `L = 2048`), self-healing coherence gating under 15% impulse corruption (`93%–96%` accuracy for `L ≥ 512`), and state-space sampling threshold characterization. |
| `spiral_pmad_bench_13.cpp` | Extreme-Context Scaling (`2k → 20M`) & Live Concept Drift | Tables VII & VIII (Sections IV-K, VII-H) | `O(1)`-memory streaming non-Abelian `A₅` state tracking up to `L = 20,000,000` tokens on a single CPU thread (`95%` accuracy, `2.48` PPL, constant `1.1 MB` live vector memory vs. `1.4 PB` analytical FP32 dense attention matrix) and real-time exponential-forgetting recovery (`γ_mem = 0.985`) re-locking onto an abrupt mid-stream generator swap within 150 tokens (`91%` post-shift accuracy vs. `0%` for frozen weights). |
| `spiral_pmad_bench_14.cpp` | Context-Free Dyck-2 LIFO Stack Model (`Spiral-PMAD-Stack`) | Table IX (Sections IV-L, VII-I) | Chomsky-hierarchy stochastic Dyck-2 nested parentheses (`V = 4`, `D_max = 16`, `d = N_osc = 128`, zero intermediate stack hints) via continuous phase-winding depth + non-commuting LIFO stack phasors, achieving `100%` exact closing-bracket recovery for `L ≥ 1024` through `L = 1,000,000` tokens (`310×` inference speedup, `78,456×` training speedup, and `382×` memory reduction at `L = 2048` vs. a trained causal Transformer). |
| `spiral_pmad_bench_17.cpp` | Large-Vocabulary WikiText-103 BPE Language Modeling (`Spiral-PMAD-SpinorMoE`) | Table X (Sections IV-M, VII-J) | Real tokenized WikiText-103 subword BPE benchmark across frontier vocabulary scales (`V ∈ {32768, 65536, 131072}`, `L = 1024`, `d = N_osc = 128`, single CPU thread) unifying non-commuting `SU(2)` quaternion spinor rotors, an endogenous `D_max = 16` LIFO clause-stack register, RG-scaled capacity allocation, and annealed Top-2 phase-routed MoE basins (`E = 8`). Sustains flat `17.75–17.89 ms` causal inference (up to `231×` inference speedup and `5.3×` memory reduction at `V = 131,072` vs. dense causal attention) and achieves `28.3–58.9` test perplexity (`21%–23%` Top-1 / `39%–43%` Top-5 next-token accuracy) after ingesting `2,000,000` training tokens in a single forward-only pass (`9.41–11.12 s`, `24×` wall-clock training speedup) without backpropagation. |

## Build & Run Instructions

### Requirements
* A C++17-compliant compiler (`g++ 9+` or `clang++ 10+`)
* Standard C++ library only (no external BLAS, Eigen, CUDA, or third-party dependencies)

### Compilation & Execution

Compile and run each standalone benchmark on a single CPU thread using `-O3 -march=native -std=c++17`:

```bash
# 1. Single-Basin Benchmark (Reproduces Table II)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_5.cpp -o spiral_pmad_bench_5
./spiral_pmad_bench_5

# 2. RG-Scaled Multi-Pattern Recall & Capacity Sweep (Reproduces Tables III & IV)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_9.cpp -o spiral_pmad_bench_9
./spiral_pmad_bench_9

# 3. Stateful Abelian Sequence Modeling Benchmark (Reproduces Table V)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_11.cpp -o spiral_pmad_bench_11
./spiral_pmad_bench_11

# 4. Non-Abelian A_5 Context-Switched Sequence Modeling Benchmark (Reproduces Table VI)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_12.cpp -o spiral_pmad_bench_12
./spiral_pmad_bench_12

# 5. Extreme-Context (2k -> 20M) & Live Concept-Drift Benchmark (Reproduces Tables VII & VIII)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_13.cpp -o spiral_pmad_bench_13
./spiral_pmad_bench_13

# 6. Context-Free Dyck-2 Nested Parentheses Benchmark (Reproduces Table IX)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_14.cpp -o spiral_pmad_bench_14
./spiral_pmad_bench_14

# 7. Large-Vocabulary WikiText-103 BPE Language Modeling Benchmark (Reproduces Table X; accepts optional token ID file)
g++ -O3 -march=native -std=c++17 spiral_pmad_bench_17.cpp -o spiral_pmad_bench_17
./spiral_pmad_bench_17


(Note: Absolute millisecond timings will vary slightly depending on host CPU clock speed and cache architecture, while asymptotic scaling ratios, recall errors, crosstalk margins, perplexities, and accuracies are deterministic via fixed PRNG seeds.)

Citation

If you use this code or reference the Phase-Mediated Attractor Dynamics (PMAD) framework, please cite:
bibtex
@misc{mcfarlaneblake2026pmad,
  author       = {McFarlane-Blake, Cinque},
  title        = {With PMAD: CPUs Are All You Need; A Phase-Based Alternative to Dense Attention Computation},
  year         = {2026},
  publisher    = {ResearchGate},
  doi          = {10.13140/RG.2.2.13111.36000},
  url          = {https://doi.org/10.13140/RG.2.2.13111.36000}
}


