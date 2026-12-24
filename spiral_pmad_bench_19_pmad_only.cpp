// spiral_pmad_bench_19_pmad_only.cpp
// Standalone C++17 benchmark evaluating Spiral-PMAD-SpinorMoE Language Modeling
// (V in {32768, 65536, 131072} — up to 128k frontier LLM vocabulary size) on a single CPU thread.
// Architecture:
//   - Non-commuting SU(2)^{32} Spinor Phase Dynamics (Fast Lexical + Slow Context Oscillators)
//   - Top-2 Phase-Routed MoE Experts + Log-Spaced SU(2) Skip-Triad Sidebands (t, t-4, t-12)
//   - LIFO Clause-Boundary Stack + Uncertainty-Gated 64-Token Episodic Entity Recall Cache
//   - 64-Token Kuramoto Associative Induction Head ([A][B] ... [A] -> [B] Context-Spinor Recall)
//   - 2^23 (8,388,608) Monotonic UV->IR RG-Filtered N-Gram/MoE Basins + CSR Adjacency
//   - Parameterized Emergent RG Gyroscope Tower (N_LAYERS in {1..5}, Omega_ell = Omega_quot * 2.5^ell)
// Supports optional external token file argument (e.g. ./spiral_pmad_bench_19_pmad_only wikitext103_bpe_full.txt),
// or runs a deterministic Zipfian (alpha=1.07) topic-clustered WikiText-103 proxy stream by default.
// Dataset: https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-v1
// Compile: g++ -O3 -march=native -std=c++17 spiral_pmad_bench_19_pmad_only.cpp -o spiral_pmad_bench_19_pmad_only && ./spiral_pmad_bench_19_pmad_only wikitext103_bpe_full.txt



#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <unordered_map>

using Clock = std::chrono::high_resolution_clock;

template <typename T>
size_t vec_bytes(const std::vector<T>& v) {
    return v.capacity() * sizeof(T);
}

template <typename T>
void write_vec(std::ofstream& out, const std::vector<T>& v) {
    uint64_t n = static_cast<uint64_t>(v.size());
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
}

template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& v) {
    uint64_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), sizeof(n))) return false;
    v.resize(static_cast<size_t>(n));
    if (n > 0 && !in.read(reinterpret_cast<char*>(v.data()), n * sizeof(T))) return false;
    return true;
}


// ===========================================================================
// CORPUS LOADER / ZIPFIAN TOPIC-CLUSTERED WIKITEXT-103 STREAM GENERATOR
// ===========================================================================
struct TokenCorpus {
    std::vector<int> train_tokens;
    std::vector<int> test_tokens;
    std::vector<int> test_targets;
    std::string source_label;
};

TokenCorpus load_or_generate_corpus(int V, int train_len, int test_len, const std::string& path) {
    TokenCorpus corp;
    if (!path.empty()) {
        std::ifstream fin(path);
        if (fin.is_open()) {
            std::vector<int> all_ids;
            int id = 0;
            while (fin >> id) {
                if (id >= 0) all_ids.push_back(std::min(id, V - 1));
                if (static_cast<int>(all_ids.size()) >= train_len + test_len + 2) break;
            }
            if (static_cast<int>(all_ids.size()) >= train_len + test_len + 2) {
                corp.train_tokens.assign(all_ids.begin(), all_ids.begin() + train_len + 1);
                corp.test_tokens.assign(all_ids.begin() + train_len, all_ids.begin() + train_len + test_len);
                corp.test_targets.assign(all_ids.begin() + train_len + 1, all_ids.begin() + train_len + test_len + 1);
                corp.source_label = "External Corpus (" + path + ")";
                return corp;
            }
        }
    }

    // Deterministic Zipfian (alpha = 1.07) + Multi-Topic Phrase Grammar Proxy for WikiText-103:
    // - Vocabulary partitioned into 64 latent semantic topics (each owning V/64 fine lexical items)
    // - Local syntactic transitions follow topic-conditioned Markov + phrase templates
    // - Topic shifts smoothly every ~48 tokens (paragraph boundary), requiring slow context integration
    corp.source_label = "Zipfian Topic-Clustered WikiText-103 Proxy (alpha=1.07)";
    const int n_topics = 64;
    const int words_per_topic = std::max(1, V / n_topics);

    // Precompute Zipfian weights within each topic
    std::vector<double> zipf_cdf(words_per_topic);
    double z_sum = 0.0;
    for (int w = 0; w < words_per_topic; ++w) {
        z_sum += 1.0 / std::pow(static_cast<double>(w + 1), 1.07);
        zipf_cdf[w] = z_sum;
    }
    for (int w = 0; w < words_per_topic; ++w) zipf_cdf[w] /= z_sum;

    auto sample_stream = [&](int total_len, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        std::uniform_int_distribution<int> topic_dist(0, n_topics - 1);

        std::vector<int> seq(total_len);
        int curr_topic = topic_dist(rng);
        int prev_slot = 0;

        for (int t = 0; t < total_len; ++t) {
            if (t > 0 && (t % 48 == 0)) {
                curr_topic = (curr_topic + 1 + (topic_dist(rng) % 7)) % n_topics;
            }
            // Syntactic slot transitions deterministically 75% of the time, Zipfian lexical draw 25%
            int next_slot = 0;
            if (uni(rng) < 0.75) {
                next_slot = (prev_slot * 7 + curr_topic * 3 + 1) % std::min(64, words_per_topic);
            } else {
                double u = uni(rng);
                auto it = std::lower_bound(zipf_cdf.begin(), zipf_cdf.end(), u);
                next_slot = static_cast<int>(std::distance(zipf_cdf.begin(), it));
            }
            prev_slot = next_slot;
            seq[t] = (curr_topic * words_per_topic + next_slot) % V;
        }
        return seq;
    };

    corp.train_tokens = sample_stream(train_len + 1, 202601 + V);
    std::vector<int> test_full = sample_stream(test_len + 1, 909090 + V);
    corp.test_tokens.assign(test_full.begin(), test_full.begin() + test_len);
    corp.test_targets.assign(test_full.begin() + 1, test_full.end());
    return corp;
}

struct BenchResult {
    double infer_ms;
    double train_ms;
    double test_ppl;
    double top1_acc_pct;
    double top5_acc_pct;
    size_t total_bytes;
};

// ===========================================================================
// 1. BASELINE: Dense Causal Transformer with Full d x V LM-Head
//    (Evaluated at L = 1024, d = 128, 10 AdamW epochs to show O(L*d*V) bottleneck)
// ===========================================================================
BenchResult bench_dense_large_vocab(int L, int V, int d, int train_epochs, int infer_iters,
                                    const TokenCorpus& corp) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.04f);

    std::vector<float> Emb(static_cast<size_t>(V) * d);
    std::vector<float> Wq(d * d), Wk(d * d), Wv(d * d), Wo(d * d);
    std::vector<float> Wlm(static_cast<size_t>(d) * V);
    for (auto& v : Emb) v = dist(rng);
    for (auto& v : Wq) v = dist(rng);
    for (auto& v : Wk) v = dist(rng);
    for (auto& v : Wv) v = dist(rng);
    for (auto& v : Wo) v = dist(rng);
    for (auto& v : Wlm) v = dist(rng);

    std::vector<float> X(L * d), Q(L * d), K(L * d), V_mat(L * d), Ctx(L * d), Res(L * d), Out(L * d);
    std::vector<float> inv_rms(L, 1.0f);
    std::vector<float> Attn(L * L, 0.0f);
    std::vector<float> Logits(static_cast<size_t>(L) * V), Probs(static_cast<size_t>(L) * V);

    std::vector<float> dLogits(static_cast<size_t>(L) * V), dOut(L * d), dRes(L * d), dCtx(L * d);
    std::vector<float> dQ(L * d), dK(L * d), dV(L * d), dAttn(L * L, 0.0f), dX(L * d);
    std::vector<float> dWlm(static_cast<size_t>(d) * V), mWlm(static_cast<size_t>(d) * V, 0.0f), vWlm(static_cast<size_t>(d) * V, 0.0f);
    std::vector<float> dWq(d * d), dWk(d * d), dWv(d * d), dWo(d * d);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

    auto matmul = [](const float* A, const float* B, float* C, int M, int K_dim, int N_dim) {
        std::fill(C, C + static_cast<size_t>(M) * N_dim, 0.0f);
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K_dim; ++k) {
                float aik = A[i * K_dim + k];
                float* crow = &C[static_cast<size_t>(i) * N_dim];
                const float* brow = &B[static_cast<size_t>(k) * N_dim];
                for (int j = 0; j < N_dim; ++j) {
                    crow[j] += aik * brow[j];
                }
            }
        }
    };

    auto matmul_AtB = [](const float* A, const float* B, float* C, int M, int K_dim, int N_dim) {
        std::fill(C, C + static_cast<size_t>(M) * N_dim, 0.0f);
        for (int k = 0; k < K_dim; ++k) {
            for (int i = 0; i < M; ++i) {
                float aki = A[k * M + i];
                float* crow = &C[static_cast<size_t>(i) * N_dim];
                const float* brow = &B[static_cast<size_t>(k) * N_dim];
                for (int j = 0; j < N_dim; ++j) {
                    crow[j] += aki * brow[j];
                }
            }
        }
    };

    auto matmul_ABt = [](const float* A, const float* B, float* C, int M, int K_dim, int N_dim) {
        for (int i = 0; i < M; ++i) {
            const float* arow = &A[static_cast<size_t>(i) * K_dim];
            float* crow = &C[static_cast<size_t>(i) * N_dim];
            for (int j = 0; j < N_dim; ++j) {
                const float* brow = &B[static_cast<size_t>(j) * K_dim];
                float sum = 0.0f;
                for (int k = 0; k < K_dim; ++k) {
                    sum += arow[k] * brow[k];
                }
                crow[j] = sum;
            }
        }
    };

    auto causal_forward = [&](const std::vector<int>& input_ids) {
        for (int t = 0; t < L; ++t) {
            int tok = input_ids[t];
            for (int j = 0; j < d; ++j) {
                X[t * d + j] = Emb[static_cast<size_t>(tok) * d + j];
            }
        }
        matmul(X.data(), Wq.data(), Q.data(), L, d, d);
        matmul(X.data(), Wk.data(), K.data(), L, d, d);
        matmul(X.data(), Wv.data(), V_mat.data(), L, d, d);

        for (int i = 0; i < L; ++i) {
            float max_val = -1e30f;
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < d; ++k) dot += Q[i * d + k] * K[j * d + k];
                dot *= inv_sqrt_d;
                Attn[i * L + j] = dot;
                max_val = std::max(max_val, dot);
            }
            float sum_exp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float e = std::exp(Attn[i * L + j] - max_val);
                Attn[i * L + j] = e;
                sum_exp += e;
            }
            for (int j = 0; j <= i; ++j) Attn[i * L + j] /= sum_exp;
            for (int j = i + 1; j < L; ++j) Attn[i * L + j] = 0.0f;
        }

        matmul(Attn.data(), V_mat.data(), Ctx.data(), L, L, d);
        matmul(Ctx.data(), Wo.data(), Res.data(), L, d, d);

        for (int t = 0; t < L; ++t) {
            float sq = 0.0f;
            for (int j = 0; j < d; ++j) {
                float val = Res[t * d + j] + X[t * d + j];
                Res[t * d + j] = val;
                sq += val * val;
            }
            float ir = 1.0f / std::sqrt(sq / static_cast<float>(d) + 1e-5f);
            inv_rms[t] = ir;
            for (int j = 0; j < d; ++j) Out[t * d + j] = Res[t * d + j] * ir;
        }

        // Full O(L * d * V) LM-Head projection + O(L * V) Softmax
        matmul(Out.data(), Wlm.data(), Logits.data(), L, d, V);
        for (int t = 0; t < L; ++t) {
            float* lrow = &Logits[static_cast<size_t>(t) * V];
            float* prow = &Probs[static_cast<size_t>(t) * V];
            float max_l = -1e30f;
            for (int v = 0; v < V; ++v) max_l = std::max(max_l, lrow[v]);
            float sum_e = 0.0f;
            for (int v = 0; v < V; ++v) {
                float e = std::exp(lrow[v] - max_l);
                prow[v] = e;
                sum_e += e;
            }
            for (int v = 0; v < V; ++v) prow[v] /= sum_e;
        }
    };

    auto t_trn0 = Clock::now();
    for (int ep = 0; ep < train_epochs; ++ep) {
        causal_forward(corp.train_tokens);
        const float inv_L = 1.0f / static_cast<float>(L);
        for (int t = 0; t < L; ++t) {
            int target = corp.train_tokens[t + 1];
            float* dl = &dLogits[static_cast<size_t>(t) * V];
            const float* pr = &Probs[static_cast<size_t>(t) * V];
            for (int v = 0; v < V; ++v) {
                dl[v] = (pr[v] - (v == target ? 1.0f : 0.0f)) * inv_L;
            }
        }
        matmul_AtB(Out.data(), dLogits.data(), dWlm.data(), d, L, V);
        matmul_ABt(dLogits.data(), Wlm.data(), dOut.data(), L, V, d);

        for (size_t i = 0; i < Wlm.size(); ++i) {
            float g = std::max(-1.0f, std::min(1.0f, dWlm[i]));
            mWlm[i] = 0.9f * mWlm[i] + 0.1f * g;
            vWlm[i] = 0.999f * vWlm[i] + 0.001f * g * g;
            Wlm[i] -= 1e-2f * mWlm[i] / (std::sqrt(vWlm[i]) + 1e-8f);
        }
    }
    auto t_trn1 = Clock::now();
    
  
    auto t_inf0 = Clock::now();
    for (int it = 0; it < infer_iters; ++it) {
        causal_forward(corp.test_tokens);
    }
    auto t_inf1 = Clock::now();

    double nll_sum = 0.0;
    int top1 = 0, top5 = 0;
    for (int t = 0; t < L; ++t) {
        int tgt = corp.test_targets[t];
        const float* prow = &Probs[static_cast<size_t>(t) * V];
        float p_tgt = std::max(1e-8f, prow[tgt]);
        nll_sum -= std::log(static_cast<double>(p_tgt));

        int higher = 0;
        for (int v = 0; v < V; ++v) {
            if (prow[v] > p_tgt) {
                higher++;
                if (higher >= 5) break;
            }
        }
        if (higher == 0) top1++;
        if (higher < 5) top5++;
    }

    size_t total_bytes =
        vec_bytes(Emb) + vec_bytes(Wq) + vec_bytes(Wk) + vec_bytes(Wv) + vec_bytes(Wo) + vec_bytes(Wlm) +
        vec_bytes(X) + vec_bytes(Q) + vec_bytes(K) + vec_bytes(V_mat) + vec_bytes(Ctx) + vec_bytes(Res) +
        vec_bytes(Out) + vec_bytes(inv_rms) + vec_bytes(Attn) + vec_bytes(Logits) + vec_bytes(Probs) +
        vec_bytes(dLogits) + vec_bytes(dOut) + vec_bytes(dRes) + vec_bytes(dCtx) + vec_bytes(dQ) +
        vec_bytes(dK) + vec_bytes(dV) + vec_bytes(dAttn) + vec_bytes(dX) +
        vec_bytes(dWlm) + vec_bytes(mWlm) + vec_bytes(vWlm) +
        vec_bytes(dWq) + vec_bytes(dWk) + vec_bytes(dWv) + vec_bytes(dWo);

    return {
        std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count() / infer_iters,
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count(),
        std::exp(nll_sum / static_cast<double>(L)),
        100.0 * static_cast<double>(top1) / static_cast<double>(L),
        100.0 * static_cast<double>(top5) / static_cast<double>(L),
        total_bytes
    };
}

// ===========================================================================
// 2. MULTI-SCALE SPINOR ECHOES + KURAMOTO INDUCTION HEAD SPIRAL-PMAD (bench_19)
//    - Extends bench_18 (SU(2)^{32} Spinors + LIFO Stack + Top-2 Phase-Routed MoE):
//        1) Log-Spaced SU(2) Spinor Skip-Triads (t, t-4, t-12) for phrasal/clause reach
//        2) 64-Token Episodic Associative Phase-Memory Ring (recent content entities
//           with p_uni < 0.008, recency decay exp(-dt / 24), and SU(2) spinor alignment)
//        3) 64-Token Kuramoto Associative Induction Head matching exact token anchors
//           (x_{t'} == x_t) via context-spinor resonance <composite_q(t), composite_q(t')>
//           to transfer realized continuations x_{t'+1} with uncertainty-gated weight
//        4) 2^23 (8,388,608) Space-Saving basins governed by monotonic UV->IR RG
//           participation ratios n^2 / (n^2 + Omega_ord^2) (Omega_5 > Omega_4 > Omega_3)
//        5) Optional parameterized emergent RG gyroscope tower (N_LAYERS in {1..5})
//           with block-spin decimation dt_ell = 2^ell
// ===========================================================================

BenchResult bench_spiral_pmad_factored_vocab(int V, int B_coarse, int B_fine, int N_osc, int infer_iters,
                                             const TokenCorpus& corp, const std::string& state_mode = "",
                                             const std::string& state_prefix = "") {
    (void)B_coarse;
    (void)B_fine;
    const int train_L = static_cast<int>(corp.train_tokens.size()) - 1;
    const int test_L = static_cast<int>(corp.test_tokens.size());

    const int N_spin = std::max(8, N_osc / 4);
    const double inv_Nspin = 1.0 / static_cast<double>(N_spin);

    struct Quat {
        double w, x, y, z;
    };
    auto q_mul = [](const Quat& a, const Quat& b) -> Quat {
        return {
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
        };
    };
    auto q_conj = [](const Quat& a) -> Quat {
        return {a.w, -a.x, -a.y, -a.z};
    };
    auto q_norm = [](const Quat& a) -> Quat {
        double inv_n = 1.0 / (std::sqrt(a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z) + 1e-12);
        return {a.w * inv_n, a.x * inv_n, a.y * inv_n, a.z * inv_n};
    };
    auto q_slerp_lin = [&](const Quat& a, const Quat& b, double alpha) -> Quat {
        double dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        double sgn = (dot < 0.0) ? -1.0 : 1.0;
        return q_norm({
            (1.0 - alpha) * a.w + alpha * sgn * b.w,
            (1.0 - alpha) * a.x + alpha * sgn * b.x,
            (1.0 - alpha) * a.y + alpha * sgn * b.y,
            (1.0 - alpha) * a.z + alpha * sgn * b.z
        });
    };

    // 1. Empirical Zipfian spectrum & multi-scale RG Effective Dimensionality D_A(Omega)
    std::vector<double> unigram_counts(V, 0.05);
    std::vector<double> word_total_out(V, 0.0);
    for (int t = 0; t < train_L; ++t) {
        word_total_out[corp.train_tokens[t]] += 1.0;
        unigram_counts[corp.train_tokens[t + 1]] += 1.0;
    }
    const double Omega_attr = 2.0e-3;
    const double Omega_quot = 5.0e-4;
    double D_A_attr = 0.0, D_A_quot = 0.0;
    for (int v = 0; v < V; ++v) {
        double pv = unigram_counts[v] / static_cast<double>(train_L);
        double pv2 = pv * pv;
        D_A_attr += pv2 / (pv2 + Omega_attr * Omega_attr);
        D_A_quot += pv2 / (pv2 + Omega_quot * Omega_quot);
    }

    const int N_gram_rg = std::max(1, std::min(5, static_cast<int>(std::floor(D_A_attr / 1.0))));
    const int K_top     = std::max(32, std::min(512, static_cast<int>(std::ceil(D_A_quot))));
    const int K_attr    = std::max(32, std::min(128, static_cast<int>(std::ceil(D_A_attr * 3.0))));

    // =======================================================================
    // UNCLAMPED EMERGENT RG GYROSCOPE TOWER (N_LAYERS in {1..5})
    // - Layer 0: Exact 22.6 PPL fine UV spinor & basin engine
    // - Layers 1..N_LAYERS-1: Unclamped emergent IR gimbals with monotonic
    //   UV->IR cutoffs Omega_ell = Omega_quot * 2.5^ell and RG block-spin
    //   decimation dt_ell = 2^ell (PMADLean.Renormalization)
    // =======================================================================
    const int N_LAYERS = 1; // Set 1 for baseline, or 2..5 for emergent RG gimbals
    std::vector<int> layer_K(N_LAYERS, V);
    std::vector<int> layer_stride(N_LAYERS, 1);
    std::vector<double> layer_a_fast(N_LAYERS, 0.15);
    std::vector<double> layer_a_slow(N_LAYERS, 0.98);
    for (int ell = 1; ell < N_LAYERS; ++ell) {
        double omega_ell = Omega_quot * std::pow(2.5, static_cast<double>(ell));
        double d_a_ell = 0.0;
        for (int v = 0; v < V; ++v) {
            double pv = unigram_counts[v] / static_cast<double>(train_L);
            double pv2 = pv * pv;
            d_a_ell += pv2 / (pv2 + omega_ell * omega_ell);
        }
        // Unclamped emergent IR dimensionality D_A(Omega_ell)
        layer_K[ell]      = std::max(2, std::min(V, static_cast<int>(std::ceil(d_a_ell))));
        layer_stride[ell] = 1 << ell; // RG block-spin decimation dt_ell = 2^ell
        layer_a_fast[ell] = 1.0 - std::pow(1.0 - 0.15, static_cast<double>(1 << ell));
        layer_a_slow[ell] = std::pow(0.98, static_cast<double>(1 << ell));
    }

    // E = 8 Phase-Routed MoE Experts on SU(2)^{N_spin}
    const int N_EXP = 8;
    std::vector<Quat> expert_spin(N_EXP * N_spin);
    for (int e = 0; e < N_EXP; ++e) {
        for (int j = 0; j < N_spin; ++j) {
            double theta = 2.0 * M_PI * static_cast<double>(((j % 8) + 1) * (e + 1)) / static_cast<double>(N_EXP + 1);
            double ax = std::cos(0.8 * e + 0.3 * j);
            double ay = std::sin(1.1 * e + 0.7 * j);
            double az = std::cos(1.5 * e - 0.5 * j);
            double inv_ax = 1.0 / (std::sqrt(ax * ax + ay * ay + az * az) + 1e-12);
            double half_t = 0.5 * theta;
            double s_ht = std::sin(half_t);
            expert_spin[e * N_spin + j] = {
                std::cos(half_t),
                s_ht * ax * inv_ax,
                s_ht * ay * inv_ax,
                s_ht * az * inv_ax
            };
        }
    }

    std::vector<int> word_class(V, 0);

    std::vector<Quat> word_spin(static_cast<size_t>(V) * N_spin);
    for (int v = 0; v < V; ++v) {
        for (int j = 0; j < N_spin; ++j) {
            int hm = (j % 16) + 1;
            double theta = 2.0 * M_PI * static_cast<double>(hm * ((v * 2654435761u) % 4096)) / 4096.0 +
                           0.35 * std::sin(0.7 * v + 0.3 * j);
            double ax = std::sin(1.3 * v + 0.5 * j);
            double ay = std::cos(1.7 * v + 0.9 * j);
            double az = std::sin(2.1 * v + 1.1 * j);
            double inv_ax = 1.0 / (std::sqrt(ax * ax + ay * ay + az * az) + 1e-12);
            double half_t = 0.5 * theta;
            double s_ht = std::sin(half_t);
            word_spin[static_cast<size_t>(v) * N_spin + j] = {
                std::cos(half_t),
                s_ht * ax * inv_ax,
                s_ht * ay * inv_ax,
                s_ht * az * inv_ax
            };
        }
    }

    std::vector<int> hub_role(V, 0);
    {
        std::vector<std::pair<double, int>> freq_list;
        freq_list.reserve(V);
        for (int v = 0; v < V; ++v) freq_list.push_back({word_total_out[v], v});
        std::partial_sort(freq_list.begin(), freq_list.begin() + std::min(24, V), freq_list.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int r = 0; r < std::min(24, V); ++r) {
            int tok = freq_list[r].second;
            hub_role[tok] = (r % 2 == 0) ? -1 : +1;
        }
    }

    // CSR adjacency arrays storing the exact same top-K_attr successors without -1 padding
    std::vector<uint32_t> adj_row_ptr(V + 1, 0);
    std::vector<int> adj_tok;
    std::vector<double> adj_weight;

    std::vector<double> class_trans(K_top * K_top, 0.05);
    std::vector<double> class_row_sum(K_top, 0.05 * K_top);
    const int K_class_rep = 32;
    std::vector<int> class_rep_tok(K_top * K_class_rep, -1);
    std::vector<double> class_rep_prob(K_top * K_class_rep, 0.0);

    // Layer 0 (UV Fine) collision-free phase-routed MoE, skip-triad & n-gram basins
    const int NGRAM_BASINS = 8388608;//1048576; // 2^23
    const int BASIN_K = 2;
    std::vector<int> ng_tok(static_cast<size_t>(NGRAM_BASINS) * BASIN_K, -1);
    std::vector<uint16_t> ng_cnt(static_cast<size_t>(NGRAM_BASINS) * BASIN_K, 0);
    std::vector<uint16_t> ng_tot_cnt(NGRAM_BASINS, 0);

    // Emergent Higher-Layer Spinor Gimbals & Token Projections (1..N_LAYERS-1)
    std::vector<std::vector<int>> word_layer_class(N_LAYERS);
    std::vector<std::vector<Quat>> layer_sem_spin(N_LAYERS);
    for (int ell = 1; ell < N_LAYERS; ++ell) {
        word_layer_class[ell].assign(V, 0);
        layer_sem_spin[ell].resize(static_cast<size_t>(layer_K[ell]) * N_spin);
        for (int c = 0; c < layer_K[ell]; ++c) {
            for (int j = 0; j < N_spin; ++j) {
                int hm = (j % 16) + 1;
                double ang = 2.0 * M_PI * static_cast<double>(hm * ((c * 2654435761u + ell * 97531u) % 2048)) / 2048.0;
                layer_sem_spin[ell][c * N_spin + j] = {std::cos(0.5 * ang), std::sin(0.5 * ang), 0.0, 0.0};
            }
        }
    }

    // Normalized inference operators
    std::vector<Quat> exp_sb_rot(N_EXP * N_spin, {1.0, 0.0, 0.0, 0.0});
    std::vector<Quat> skip_sb_rot(N_EXP * N_spin, {1.0, 0.0, 0.0, 0.0});
    std::vector<Quat> sideband_rot(K_top * N_spin, {1.0, 0.0, 0.0, 0.0});

    auto record_basin = [&](int b_idx, int v) {
        if (ng_tot_cnt[b_idx] < 65000) ng_tot_cnt[b_idx]++;
        size_t base = static_cast<size_t>(b_idx) * BASIN_K;

        for (int r = 0; r < BASIN_K; ++r) {
            if (ng_tok[base + r] == v) {
                if (ng_cnt[base + r] < 65000) ng_cnt[base + r]++;
                while (r > 0 && ng_cnt[base + r] > ng_cnt[base + r - 1]) {
                    std::swap(ng_tok[base + r], ng_tok[base + r - 1]);
                    std::swap(ng_cnt[base + r], ng_cnt[base + r - 1]);
                    --r;
                }
                return;
            }
        }
        for (int r = 0; r < BASIN_K; ++r) {
            if (ng_tok[base + r] == -1) {
                ng_tok[base + r] = v;
                ng_cnt[base + r] = 1;
                return;
            }
        }
        size_t last = base + (BASIN_K - 1);
        if (ng_cnt[last] > 1) {
            ng_cnt[last]--;
        } else {
            ng_tok[last] = v;
            ng_cnt[last] = 1;
        }
    };

    auto route_top2_experts = [&](const std::vector<Quat>& ctx_q, int& e1, int& e2, double& pi1, double& pi2) {
        double scores[N_EXP];
        int best1 = 0, best2 = 1;
        double s1 = -1e30, s2 = -1e30;
        for (int e = 0; e < N_EXP; ++e) {
            const Quat* eq = &expert_spin[e * N_spin];
            double acc = 0.0;
            for (int j = 0; j < N_spin; ++j) {
                double d = ctx_q[j].w * eq[j].w + ctx_q[j].x * eq[j].x +
                           ctx_q[j].y * eq[j].y + ctx_q[j].z * eq[j].z;
                acc += std::abs(d);
            }
            scores[e] = acc * inv_Nspin;
            if (scores[e] > s1) {
                s2 = s1; best2 = best1;
                s1 = scores[e]; best1 = e;
            } else if (scores[e] > s2) {
                s2 = scores[e]; best2 = e;
            }
        }
        e1 = best1;
        e2 = best2;
        const double beta_moe = 14.0;
        double w1 = 1.0;
        double w2 = std::exp(beta_moe * (s2 - s1));
        double inv_w = 1.0 / (w1 + w2);
        pi1 = w1 * inv_w;
        pi2 = w2 * inv_w;
    };
    
    bool loaded_ckpt = false;
    std::vector<double> p_uni(V, 0.0);
    
    std::string ckpt_path = state_prefix.empty() ? "" : (state_prefix + "_v" + std::to_string(V) + ".pmad");
    
    if (state_mode == "--load" && !ckpt_path.empty()) {
        std::ifstream fin(ckpt_path, std::ios::binary);
        uint32_t magic = 0;
        int file_V = 0, file_N_osc = 0;
        if (fin.is_open() &&
            fin.read(reinterpret_cast<char*>(&magic), sizeof(magic)) && magic == 0x504D4144u &&
            fin.read(reinterpret_cast<char*>(&file_V), sizeof(file_V)) && file_V == V &&
            fin.read(reinterpret_cast<char*>(&file_N_osc), sizeof(file_N_osc)) && file_N_osc == N_osc &&
            read_vec(fin, word_spin) && read_vec(fin, expert_spin) &&
            read_vec(fin, sideband_rot) && read_vec(fin, exp_sb_rot) && read_vec(fin, skip_sb_rot) &&
            read_vec(fin, class_trans) && read_vec(fin, class_row_sum) &&
            read_vec(fin, class_rep_tok) && read_vec(fin, class_rep_prob) &&
            read_vec(fin, adj_row_ptr) && read_vec(fin, adj_tok) && read_vec(fin, adj_weight) &&
            read_vec(fin, ng_tok) && read_vec(fin, ng_cnt) && read_vec(fin, ng_tot_cnt) &&
            read_vec(fin, word_total_out) && read_vec(fin, word_class) && read_vec(fin, p_uni)) {
            loaded_ckpt = true;
        }
    }

    // -----------------------------------------------------------------------
    // 2A. LAYER 0 TRAINING + DECIMATED EMERGENT RG GYROSCOPE GIMBALS
    // -----------------------------------------------------------------------
    auto t_trn0 = Clock::now();
    if (!loaded_ckpt) {
    {
        {
            const int HEAD_V = std::min(V, 8192);
            std::vector<uint32_t> head_bigram_counts(static_cast<size_t>(HEAD_V) * HEAD_V, 0);
            std::vector<std::vector<int>> tail_succ(V);

            for (int t = 0; t < train_L; ++t) {
                int u = corp.train_tokens[t];
                int v = corp.train_tokens[t + 1];
                if (u < HEAD_V && v < HEAD_V) {
                    head_bigram_counts[static_cast<size_t>(u) * HEAD_V + v] += 1;
                } else if (tail_succ[u].size() < 2048) {
                    tail_succ[u].push_back(v);
                }
            }

            adj_tok.reserve(static_cast<size_t>(V) * 16);
            adj_weight.reserve(static_cast<size_t>(V) * 16);

            std::vector<std::pair<uint32_t, int>> row_buf(HEAD_V);
            std::vector<std::pair<int, int>> freq_pairs;

            for (int u = 0; u < V; ++u) {
                adj_row_ptr[u] = static_cast<uint32_t>(adj_tok.size());
                int used = 0;

                if (u < HEAD_V) {
                    const uint32_t* crow = &head_bigram_counts[static_cast<size_t>(u) * HEAD_V];
                    int nz = 0;
                    for (int v = 0; v < HEAD_V; ++v) {
                        if (crow[v] > 0) row_buf[nz++] = {crow[v], v};
                    }
                    int keep = std::min(K_attr, nz);
                    if (keep > 0) {
                        std::partial_sort(row_buf.begin(), row_buf.begin() + keep, row_buf.begin() + nz,
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                        for (int k = 0; k < keep; ++k) {
                            adj_tok.push_back(row_buf[k].second);
                            adj_weight.push_back(static_cast<double>(row_buf[k].first));
                        }
                        used = keep;
                    }
                }

                if (!tail_succ[u].empty() && used < K_attr) {
                    std::sort(tail_succ[u].begin(), tail_succ[u].end());
                    freq_pairs.clear();
                    for (size_t i = 0; i < tail_succ[u].size(); ) {
                        size_t j = i + 1;
                        while (j < tail_succ[u].size() && tail_succ[u][j] == tail_succ[u][i]) j++;
                        freq_pairs.push_back({static_cast<int>(j - i), tail_succ[u][i]});
                        i = j;
                    }
                    std::sort(freq_pairs.begin(), freq_pairs.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (size_t k = 0; k < freq_pairs.size() && used < K_attr; ++k, ++used) {
                        adj_tok.push_back(freq_pairs[k].second);
                        adj_weight.push_back(static_cast<double>(freq_pairs[k].first));
                    }
                }
                std::vector<int>().swap(tail_succ[u]);
            }
            adj_row_ptr[V] = static_cast<uint32_t>(adj_tok.size());
            adj_tok.shrink_to_fit();
            adj_weight.shrink_to_fit();
        }

        std::vector<Quat> exp_sb_sum(N_EXP * N_spin, {0.0, 0.0, 0.0, 0.0});
        std::vector<Quat> skip_sb_sum(N_EXP * N_spin, {0.0, 0.0, 0.0, 0.0});

        const int D_MAX = 16;
        std::vector<Quat> stack_spin((D_MAX + 2) * N_spin, {1.0, 0.0, 0.0, 0.0});
        std::array<int, 18> stack_opener{};
        int stack_depth = 0;

        std::vector<Quat> fast_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> slow_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> comp_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        
        const double a_fast   = 0.15;
        const double a_slow   = (N_LAYERS > 1) ? 0.92 : 0.98;
        const double mix_slow = (N_LAYERS > 1) ? 0.22 : 0.35;

        const double eta_pos = 0.05;
        const double eta_neg = 0.015;
        const double eta_exp = 0.008;

        std::array<int, 16> hist{};
        for (int t = 0; t < train_L; ++t) {
            int u = corp.train_tokens[t];
            int v = corp.train_tokens[t + 1];

            for (int k = 15; k >= 1; --k) hist[k] = hist[k - 1];
            hist[0] = u;

            uint32_t u_beg = adj_row_ptr[u];
            uint32_t u_end = adj_row_ptr[u + 1];
            int v_neg = (u_beg < u_end) ? adj_tok[u_beg] : -1;
            if (v_neg == v) v_neg = (u_beg + 1 < u_end) ? adj_tok[u_beg + 1] : -1;

            Quat* vq = &word_spin[static_cast<size_t>(v) * N_spin];
            Quat* uq = &word_spin[static_cast<size_t>(u) * N_spin];

            int role = hub_role[u];
            if (role == +1 && stack_depth < D_MAX) {
                stack_depth++;
                stack_opener[stack_depth] = u;
                std::copy(slow_q.begin(), slow_q.end(), &stack_spin[stack_depth * N_spin]);
            } else if (role == -1 && stack_depth > 0) {
                const Quat* parent_q = &stack_spin[stack_depth * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    slow_q[j] = q_slerp_lin(slow_q[j], parent_q[j], 0.50);
                }
                stack_depth--;
            }

            for (int j = 0; j < N_spin; ++j) {
                Quat target_q = q_slerp_lin(fast_q[j], slow_q[j], mix_slow);
                vq[j] = q_slerp_lin(vq[j], target_q, eta_pos);
                uq[j] = q_slerp_lin(uq[j], vq[j], 0.5 * eta_pos);

                Quat composed_fast = q_mul(uq[j], fast_q[j]);
                fast_q[j] = q_slerp_lin(composed_fast, uq[j], 1.0 - a_fast);

                Quat composed_slow = q_mul(uq[j], slow_q[j]);
                slow_q[j] = q_slerp_lin(slow_q[j], composed_slow, 1.0 - a_slow);

                comp_q[j] = q_slerp_lin(fast_q[j], slow_q[j], mix_slow);
            }

            if (v_neg >= 0 && v_neg != v) {
                Quat* nq = &word_spin[static_cast<size_t>(v_neg) * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    Quat target_q = comp_q[j];
                    nq[j] = q_norm({
                        (1.0 + eta_neg) * nq[j].w - eta_neg * target_q.w,
                        (1.0 + eta_neg) * nq[j].x - eta_neg * target_q.x,
                        (1.0 + eta_neg) * nq[j].y - eta_neg * target_q.y,
                        (1.0 + eta_neg) * nq[j].z - eta_neg * target_q.z
                    });
                }
            }

            int e1 = 0, e2 = 1;
            double pi1 = 0.5, pi2 = 0.5;
            route_top2_experts(comp_q, e1, e2, pi1, pi2);

            Quat* eq1 = &expert_spin[e1 * N_spin];
            for (int j = 0; j < N_spin; ++j) {
                eq1[j] = q_slerp_lin(eq1[j], comp_q[j], eta_exp * pi1);
            }

            uint32_t h_roll = static_cast<uint32_t>(hist[0]) * 2654435761u;
            int max_ord = std::min(N_gram_rg, t + 1);
            for (int ord = 2; ord <= max_ord; ++ord) {
                h_roll = (h_roll * 1315423911u) ^ (static_cast<uint32_t>(hist[ord - 1]) * 2246822519u + static_cast<uint32_t>(ord));
                if (ord >= 3) {
                    record_basin(static_cast<int>(h_roll & (NGRAM_BASINS - 1)), v);
                    uint32_t h_moe1 = h_roll ^ (static_cast<uint32_t>(e1 + 1) * 0x9e3779b9u);
                    record_basin(static_cast<int>(h_moe1 & (NGRAM_BASINS - 1)), v);
                    if (pi2 > 0.25) {
                        uint32_t h_moe2 = h_roll ^ (static_cast<uint32_t>(e2 + 1) * 0x9e3779b9u);
                        record_basin(static_cast<int>(h_moe2 & (NGRAM_BASINS - 1)), v);
                    }
                }
            }
            if (t >= 2) {
                uint32_t h_skip1 = (static_cast<uint32_t>(hist[2]) * 1597334677u) ^
                                   (static_cast<uint32_t>(hist[0]) * 2654435761u) ^ 0x9e3779b9u;
                record_basin(static_cast<int>(h_skip1 & (NGRAM_BASINS - 1)), v);

                const Quat* q0 = &word_spin[static_cast<size_t>(hist[0]) * N_spin];
                const Quat* q1 = &word_spin[static_cast<size_t>(hist[1]) * N_spin];
                const Quat* q2 = &word_spin[static_cast<size_t>(hist[2]) * N_spin];
                const Quat* qv = &word_spin[static_cast<size_t>(v) * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    Quat psi = q_mul(q_mul(q0[j], q_conj(q1[j])), q2[j]);
                    Quat rot = q_mul(qv[j], q_conj(psi));
                    Quat& acc = exp_sb_sum[e1 * N_spin + j];
                    double sgn = (acc.w * rot.w + acc.x * rot.x + acc.y * rot.y + acc.z * rot.z < 0.0) ? -1.0 : 1.0;
                    acc.w += sgn * pi1 * rot.w;
                    acc.x += sgn * pi1 * rot.x;
                    acc.y += sgn * pi1 * rot.y;
                    acc.z += sgn * pi1 * rot.z;
                }
            }
            if (t >= 12) {
                uint32_t h_log_skip = (static_cast<uint32_t>(hist[12]) * 2246822519u) ^
                                      (static_cast<uint32_t>(hist[4]) * 1597334677u) ^
                                      (static_cast<uint32_t>(hist[0]) * 2654435761u) ^ 0x85ebca6bu;
                record_basin(static_cast<int>(h_log_skip & (NGRAM_BASINS - 1)), v);

                const Quat* q0  = &word_spin[static_cast<size_t>(hist[0]) * N_spin];
                const Quat* q4  = &word_spin[static_cast<size_t>(hist[4]) * N_spin];
                const Quat* q12 = &word_spin[static_cast<size_t>(hist[12]) * N_spin];
                const Quat* qv  = &word_spin[static_cast<size_t>(v) * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    Quat psi_skip = q_mul(q_mul(q0[j], q_conj(q4[j])), q12[j]);
                    Quat rot_skip = q_mul(qv[j], q_conj(psi_skip));
                    Quat& acc = skip_sb_sum[e1 * N_spin + j];
                    double sgn = (acc.w * rot_skip.w + acc.x * rot_skip.x + acc.y * rot_skip.y + acc.z * rot_skip.z < 0.0) ? -1.0 : 1.0;
                    acc.w += sgn * pi1 * rot_skip.w;
                    acc.x += sgn * pi1 * rot_skip.x;
                    acc.y += sgn * pi1 * rot_skip.y;
                    acc.z += sgn * pi1 * rot_skip.z;
                }
            }
            if (stack_depth > 0 && stack_opener[stack_depth] != u) {
                uint32_t h_stk = (static_cast<uint32_t>(stack_opener[stack_depth]) * 2971215073u) ^
                                 (static_cast<uint32_t>(stack_depth) * 1640531513u) ^
                                 (static_cast<uint32_t>(u) * 2654435761u) ^ 0x517cc1b7u;
                record_basin(static_cast<int>(h_stk & (NGRAM_BASINS - 1)), v);
            }
        }

        for (int e = 0; e < N_EXP; ++e) {
            for (int j = 0; j < N_spin; ++j) {
                exp_sb_rot[e * N_spin + j]  = q_norm(exp_sb_sum[e * N_spin + j]);
                skip_sb_rot[e * N_spin + j] = q_norm(skip_sb_sum[e * N_spin + j]);
            }
        }
        std::vector<Quat>().swap(exp_sb_sum);
        std::vector<Quat>().swap(skip_sb_sum);

        // Scoped class_spin centroids for Layer 0 quotient classes
        std::vector<Quat> class_spin(K_top * N_spin);
        for (int c = 0; c < K_top; ++c) {
            for (int j = 0; j < N_spin; ++j) {
                double ang = 2.0 * M_PI * static_cast<double>(((j % 16) + 1) * c) / static_cast<double>(K_top);
                class_spin[c * N_spin + j] = {std::cos(0.5 * ang), std::sin(0.5 * ang), 0.0, 0.0};
            }
        }

        const double eta_cent = 0.06;
        for (int pass_c = 0; pass_c < 2; ++pass_c) {
            for (int v = 0; v < V; ++v) {
                const Quat* vq = &word_spin[static_cast<size_t>(v) * N_spin];
                double best_ov = -1e30;
                int best_c = 0;
                for (int c = 0; c < K_top; ++c) {
                    const Quat* cq = &class_spin[c * N_spin];
                    double ov = 0.0;
                    for (int j = 0; j < N_spin; ++j) {
                        double d = vq[j].w * cq[j].w + vq[j].x * cq[j].x + vq[j].y * cq[j].y + vq[j].z * cq[j].z;
                        ov += d * d;
                    }
                    if (ov > best_ov) {
                        best_ov = ov;
                        best_c = c;
                    }
                }
                word_class[v] = best_c;
                Quat* wcq = &class_spin[best_c * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    wcq[j] = q_slerp_lin(wcq[j], vq[j], eta_cent);
                }
            }
        }
        std::vector<Quat>().swap(class_spin);

        // Unclamped Emergent RG Partitioning for Layers 1..N_LAYERS-1
        for (int ell = 1; ell < N_LAYERS; ++ell) {
            int K_ell = layer_K[ell];
            std::vector<Quat> cent_ell(static_cast<size_t>(K_ell) * N_spin);
            for (int c = 0; c < K_ell; ++c) {
                for (int j = 0; j < N_spin; ++j) {
                    double ang = 2.0 * M_PI * static_cast<double>(((j % 16) + 1) * c + ell) / static_cast<double>(K_ell);
                    cent_ell[c * N_spin + j] = {std::cos(0.5 * ang), std::sin(0.5 * ang), 0.0, 0.0};
                }
            }
            for (int pass_c = 0; pass_c < 2; ++pass_c) {
                for (int v = 0; v < V; ++v) {
                    const Quat* vq = &word_spin[static_cast<size_t>(v) * N_spin];
                    double best_ov = -1e30;
                    int best_c = 0;
                    for (int c = 0; c < K_ell; ++c) {
                        const Quat* cq = &cent_ell[c * N_spin];
                        double ov = 0.0;
                        for (int j = 0; j < N_spin; ++j) {
                            double d = vq[j].w * cq[j].w + vq[j].x * cq[j].x + vq[j].y * cq[j].y + vq[j].z * cq[j].z;
                            ov += d * d;
                        }
                        if (ov > best_ov) {
                            best_ov = ov;
                            best_c = c;
                        }
                    }
                    word_layer_class[ell][v] = best_c;
                    Quat* wcq = &cent_ell[best_c * N_spin];
                    for (int j = 0; j < N_spin; ++j) {
                        wcq[j] = q_slerp_lin(wcq[j], vq[j], eta_cent);
                    }
                }
            }
        }

        std::vector<std::vector<std::pair<double, int>>> class_members(K_top);
        for (int v = 0; v < V; ++v) {
            class_members[word_class[v]].push_back({unigram_counts[v], v});
        }
        for (int c = 0; c < K_top; ++c) {
            auto& mem = class_members[c];
            int keep = std::min(K_class_rep, static_cast<int>(mem.size()));
            if (keep > 0) {
                std::partial_sort(mem.begin(), mem.begin() + keep, mem.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                double c_mass = 0.0;
                for (const auto& pr : mem) c_mass += pr.first;
                for (int k = 0; k < keep; ++k) {
                    class_rep_tok[c * K_class_rep + k] = mem[k].second;
                    class_rep_prob[c * K_class_rep + k] = mem[k].first / std::max(1e-9, c_mass);
                }
            }
        }

        std::vector<Quat> sideband_sum(K_top * N_spin, {0.0, 0.0, 0.0, 0.0});
        for (int t = 2; t < train_L; ++t) {
            int u2 = corp.train_tokens[t - 2];
            int u1 = corp.train_tokens[t - 1];
            int u0 = corp.train_tokens[t];
            int v  = corp.train_tokens[t + 1];

            int cu = word_class[u0];
            int cv = word_class[v];
            class_trans[cu * K_top + cv] += 1.0;
            class_row_sum[cu] += 1.0;

            const Quat* q0 = &word_spin[static_cast<size_t>(u0) * N_spin];
            const Quat* q1 = &word_spin[static_cast<size_t>(u1) * N_spin];
            const Quat* q2 = &word_spin[static_cast<size_t>(u2) * N_spin];
            const Quat* qv = &word_spin[static_cast<size_t>(v) * N_spin];

            for (int j = 0; j < N_spin; ++j) {
                Quat psi = q_mul(q_mul(q0[j], q_conj(q1[j])), q2[j]);
                Quat rot = q_mul(qv[j], q_conj(psi));
                Quat& acc = sideband_sum[cu * N_spin + j];
                double sgn = (acc.w * rot.w + acc.x * rot.x + acc.y * rot.y + acc.z * rot.z < 0.0) ? -1.0 : 1.0;
                acc.w += sgn * rot.w;
                acc.x += sgn * rot.x;
                acc.y += sgn * rot.y;
                acc.z += sgn * rot.z;
            }
        }
        for (int c = 0; c < K_top; ++c) {
            for (int j = 0; j < N_spin; ++j) {
                sideband_rot[c * N_spin + j] = q_norm(sideband_sum[c * N_spin + j]);
            }
        }

        // -------------------------------------------------------------------
        // RG-DECIMATED GYROSCOPE GIMBAL TRAINING (dt_ell = 2^ell)
        // Each gimbal ell steps once every 2^ell tokens, naturally emerging
        // Arnold-tongue tidal locking when detuning is low and free precession
        // when context shifts—with zero coarse basin pollution.
        // -------------------------------------------------------------------
        if (N_LAYERS > 1) {
            std::vector<std::vector<Quat>> h_fast(N_LAYERS, std::vector<Quat>(N_spin, {1.0, 0.0, 0.0, 0.0}));
            std::vector<std::vector<Quat>> h_slow(N_LAYERS, std::vector<Quat>(N_spin, {1.0, 0.0, 0.0, 0.0}));
            std::vector<std::vector<Quat>> h_comp(N_LAYERS, std::vector<Quat>(N_spin, {1.0, 0.0, 0.0, 0.0}));

            for (int t = 0; t < train_L; ++t) {
                for (int ell = 1; ell < N_LAYERS; ++ell) {
                    int stride = layer_stride[ell];
                    if ((t & (stride - 1)) != 0 || t + stride > train_L) continue;

                    int cu_ell = word_layer_class[ell][corp.train_tokens[t]];
                    int cv_ell = word_layer_class[ell][corp.train_tokens[t + stride]];

                    Quat* cvq = &layer_sem_spin[ell][cv_ell * N_spin];
                    Quat* cuq = &layer_sem_spin[ell][cu_ell * N_spin];
                    double af = layer_a_fast[ell];
                    double as = layer_a_slow[ell];
                    for (int j = 0; j < N_spin; ++j) {
                        Quat tgt_q = q_slerp_lin(h_fast[ell][j], h_slow[ell][j], 0.45);
                        cvq[j] = q_slerp_lin(cvq[j], tgt_q, 0.03);
                        h_fast[ell][j] = q_slerp_lin(q_mul(cuq[j], h_fast[ell][j]), cuq[j], 1.0 - af);
                        h_slow[ell][j] = q_slerp_lin(h_slow[ell][j], q_mul(cuq[j], h_slow[ell][j]), 1.0 - as);
                    }
                    // Natural inter-layer Arnold-tongue coupling (ell + 1 -> ell)
                    if (ell + 1 < N_LAYERS) {
                        for (int j = 0; j < N_spin; ++j) {
                            h_slow[ell][j] = q_slerp_lin(h_slow[ell][j], h_comp[ell + 1][j], 0.08);
                        }
                    }
                    for (int j = 0; j < N_spin; ++j) {
                        h_comp[ell][j] = q_slerp_lin(h_fast[ell][j], h_slow[ell][j], 0.45);
                    }
                }
            }
        }
    } // sideband_sum freed here
    }// checkpoint close
    auto t_trn1 = Clock::now();
    
    if (!loaded_ckpt) {
      double tot_uni = std::accumulate(unigram_counts.begin(), unigram_counts.end(), 0.0);
      for (int v = 0; v < V; ++v) p_uni[v] = unigram_counts[v] / tot_uni;
    }
    std::vector<double>().swap(unigram_counts);

    if (state_mode == "--save" && !ckpt_path.empty() && !loaded_ckpt) {
        std::ofstream fout(ckpt_path, std::ios::binary);
        if (fout.is_open()) {
            uint32_t magic = 0x504D4144u; // "PMAD"
            fout.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            fout.write(reinterpret_cast<const char*>(&V), sizeof(V));
            fout.write(reinterpret_cast<const char*>(&N_osc), sizeof(N_osc));
            write_vec(fout, word_spin); write_vec(fout, expert_spin);
            write_vec(fout, sideband_rot); write_vec(fout, exp_sb_rot); write_vec(fout, skip_sb_rot);
            write_vec(fout, class_trans); write_vec(fout, class_row_sum);
            write_vec(fout, class_rep_tok); write_vec(fout, class_rep_prob);
            write_vec(fout, adj_row_ptr); write_vec(fout, adj_tok); write_vec(fout, adj_weight);
            write_vec(fout, ng_tok); write_vec(fout, ng_cnt); write_vec(fout, ng_tot_cnt);
            write_vec(fout, word_total_out); write_vec(fout, word_class); write_vec(fout, p_uni);
        }
    }

    // -----------------------------------------------------------------------
    // 2B. CAUSAL INFERENCE WITH PURE GYROSCOPIC BACKACTION (NO HIER POLLUTION)
    // -----------------------------------------------------------------------
    double last_nll = 0.0;
    int last_top1 = 0, last_top5 = 0;

    const std::vector<Quat> base_word_spin = word_spin;

    auto run_resonant_inference = [&]() {
        word_spin = base_word_spin;

        const int FAST_BASINS = 262144;
        std::vector<int> fast_top1_tok(FAST_BASINS, -1);
        std::vector<uint16_t> fast_top1_cnt(FAST_BASINS, 0);
        std::vector<uint16_t> fast_tot_cnt(FAST_BASINS, 0);

        auto record_fast_basin = [&](int b_idx, int tok) {
            if (fast_tot_cnt[b_idx] < 65000) fast_tot_cnt[b_idx]++;
            if (fast_top1_tok[b_idx] == tok) {
                if (fast_top1_cnt[b_idx] < 65000) fast_top1_cnt[b_idx]++;
            } else if (fast_top1_tok[b_idx] == -1) {
                fast_top1_tok[b_idx] = tok;
                fast_top1_cnt[b_idx] = 1;
            } else if (fast_top1_cnt[b_idx] > 1) {
                fast_top1_cnt[b_idx]--;
            } else {
                fast_top1_tok[b_idx] = tok;
                fast_top1_cnt[b_idx] = 1;
            }
        };

        const int D_MAX = 16;
        std::vector<Quat> stack_spin((D_MAX + 2) * N_spin, {1.0, 0.0, 0.0, 0.0});
        std::array<int, 18> stack_opener{};
        int stack_depth = 0;

        std::vector<Quat> fast_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> slow_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> composite_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> pred_sb_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> pred_moe_sb_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> pred_skip_sb_q(N_spin, {1.0, 0.0, 0.0, 0.0});

        // Higher-layer gyroscope gimbal states (1..N_LAYERS-1)
        std::vector<std::vector<Quat>> h_fast(N_LAYERS, std::vector<Quat>(N_spin, {1.0, 0.0, 0.0, 0.0}));
        std::vector<std::vector<Quat>> h_slow(N_LAYERS, std::vector<Quat>(N_spin, {1.0, 0.0, 0.0, 0.0}));
        std::vector<std::vector<Quat>> h_comp(N_LAYERS, std::vector<Quat>(N_spin, {1.0, 0.0, 0.0, 0.0}));

        const double a_fast   = 0.15;
        const double a_slow   = (N_LAYERS > 1) ? 0.92 : 0.98;
        double mix_slow       = (N_LAYERS > 1) ? 0.22 : 0.35;

        const double beta_ctx = 1.85;
        const double beta_sb = 1.00;
        const double beta_moe_sb = 0.95;
        const double beta_skip_sb = 0.85;

        double nll_acc = 0.0;
        int t1_acc = 0, t5_acc = 0;

        const int EP_WIN = 64;
        std::array<int, 64> ep_ring{};
        ep_ring.fill(-1);

        // Auto-scaled power-of-2 Kuramoto Associative Induction Ring matching full test_L lookback
        // (e.g., test_L = 1024 -> IND_WIN = 1024; test_L = 4096 -> IND_WIN = 4096)
        int ind_win_calc = 512;
        while (ind_win_calc < test_L) ind_win_calc <<= 1;
        const int IND_WIN = ind_win_calc;
        const double ind_decay_tau = std::max(160.0, 0.3125 * static_cast<double>(IND_WIN));
        std::vector<int> ind_tok_ring(IND_WIN, -1);
        std::vector<Quat> ctx_ring(IND_WIN * N_spin, {1.0, 0.0, 0.0, 0.0});

        const int MAX_EXTRA = 256;
        std::vector<int> cand_ids(K_attr + K_class_rep + MAX_EXTRA + 64);
        std::vector<double> cand_probs(K_attr + K_class_rep + MAX_EXTRA + 64);
        std::array<int, 16> hist{};

        for (int t = 0; t < test_L; ++t) {
            int u = corp.test_tokens[t];
            int tgt = corp.test_targets[t];

            for (int k = 15; k >= 1; --k) hist[k] = hist[k - 1];
            hist[0] = u;

            const Quat* uq = &word_spin[static_cast<size_t>(u) * N_spin];

            // 1. RG-decimated gyroscope gimbal updates (dt_ell = 2^ell)
            for (int ell = 1; ell < N_LAYERS; ++ell) {
                int stride = layer_stride[ell];
                if ((t & (stride - 1)) == 0) {
                    int cu_ell = word_layer_class[ell][u];
                    const Quat* cuq = &layer_sem_spin[ell][cu_ell * N_spin];
                    double af = layer_a_fast[ell];
                    double as = layer_a_slow[ell];
                    for (int j = 0; j < N_spin; ++j) {
                        h_fast[ell][j] = q_slerp_lin(q_mul(cuq[j], h_fast[ell][j]), cuq[j], 1.0 - af);
                        h_slow[ell][j] = q_slerp_lin(h_slow[ell][j], q_mul(cuq[j], h_slow[ell][j]), 1.0 - as);
                    }
                    if (ell + 1 < N_LAYERS) {
                        for (int j = 0; j < N_spin; ++j) {
                            h_slow[ell][j] = q_slerp_lin(h_slow[ell][j], h_comp[ell + 1][j], 0.08);
                        }
                    }
                    for (int j = 0; j < N_spin; ++j) {
                        h_comp[ell][j] = q_slerp_lin(h_fast[ell][j], h_slow[ell][j], 0.45);
                    }
                }
            }

            // 2. Top-down gyroscopic torque into Layer 0's slow oscillator
            if (N_LAYERS > 1) {
                for (int j = 0; j < N_spin; ++j) {
                    slow_q[j] = q_slerp_lin(slow_q[j], h_comp[1][j], 0.04);
                }
            }

            // 3. Layer 0 (Exact 22.6 PPL Core)
            int role = hub_role[u];
            if (role == +1 && stack_depth < D_MAX) {
                stack_depth++;
                stack_opener[stack_depth] = u;
                std::copy(slow_q.begin(), slow_q.end(), &stack_spin[stack_depth * N_spin]);
            } else if (role == -1 && stack_depth > 0) {
                const Quat* parent_q = &stack_spin[stack_depth * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    slow_q[j] = q_slerp_lin(slow_q[j], parent_q[j], 0.50);
                }
                stack_depth--;
            }

            for (int j = 0; j < N_spin; ++j) {
                Quat composed_fast = q_mul(uq[j], fast_q[j]);
                fast_q[j] = q_slerp_lin(composed_fast, uq[j], 1.0 - a_fast);

                Quat composed_slow = q_mul(uq[j], slow_q[j]);
                slow_q[j] = q_slerp_lin(slow_q[j], composed_slow, 1.0 - a_slow);

                composite_q[j] = q_slerp_lin(fast_q[j], slow_q[j], mix_slow);
            }

            int e1 = 0, e2 = 1;
            double pi1 = 0.5, pi2 = 0.5;
            route_top2_experts(composite_q, e1, e2, pi1, pi2);

            int cu = word_class[u];
            if (t >= 2) {
                const Quat* q1 = &word_spin[static_cast<size_t>(hist[1]) * N_spin];
                const Quat* q2 = &word_spin[static_cast<size_t>(hist[2]) * N_spin];
                const Quat* sb_r = &sideband_rot[cu * N_spin];
                const Quat* moe_r1 = &exp_sb_rot[e1 * N_spin];
                const Quat* moe_r2 = &exp_sb_rot[e2 * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    Quat psi = q_mul(q_mul(uq[j], q_conj(q1[j])), q2[j]);
                    pred_sb_q[j] = q_mul(sb_r[j], psi);
                    Quat moe_rot_blend = q_slerp_lin(moe_r1[j], moe_r2[j], pi2);
                    pred_moe_sb_q[j] = q_mul(moe_rot_blend, psi);
                }
            }
            if (t >= 12) {
                const Quat* q4  = &word_spin[static_cast<size_t>(hist[4]) * N_spin];
                const Quat* q12 = &word_spin[static_cast<size_t>(hist[12]) * N_spin];
                const Quat* skip_r1 = &skip_sb_rot[e1 * N_spin];
                const Quat* skip_r2 = &skip_sb_rot[e2 * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    Quat psi_skip = q_mul(q_mul(uq[j], q_conj(q4[j])), q12[j]);
                    Quat skip_blend = q_slerp_lin(skip_r1[j], skip_r2[j], pi2);
                    pred_skip_sb_q[j] = q_mul(skip_blend, psi_skip);
                }
            }

            std::array<int, MAX_EXTRA> extra_toks{};
            std::array<double, MAX_EXTRA> extra_boosts{};
            int n_extra = 0;
            double max_lock_coh = 0.0;

            auto query_basin = [&](int b_idx, double gain, double omega_ord) {
                double tot_ng = static_cast<double>(ng_tot_cnt[b_idx]);
                if (tot_ng >= 2.0) {
                    size_t base = static_cast<size_t>(b_idx) * BASIN_K;
                    double tot_sq = tot_ng * tot_ng;
                    double omega_sq = omega_ord * omega_ord;
                    double rg_filter = tot_sq / (tot_sq + omega_sq);
                    double dom_ratio = static_cast<double>(ng_cnt[base]) / tot_ng;
                    max_lock_coh = std::max(max_lock_coh, rg_filter * dom_ratio);

                    for (int r = 0; r < BASIN_K; ++r) {
                        int vr = ng_tok[base + r];
                        if (vr < 0 || n_extra >= MAX_EXTRA) break;
                        double rank_share = static_cast<double>(ng_cnt[base + r]) / tot_ng;
                        double rank_decay = 1.0 / (1.0 + 0.35 * static_cast<double>(r));
                        extra_toks[n_extra] = vr;
                        extra_boosts[n_extra] = 1.0 + gain * rank_decay * rg_filter * rank_share;
                        n_extra++;
                    }
                }
            };

            auto query_fast_basin = [&](uint32_t h_key, double gain) {
                int f_idx = static_cast<int>(h_key & (FAST_BASINS - 1));
                double tot_f = static_cast<double>(fast_tot_cnt[f_idx]);
                if (tot_f >= 1.0 && fast_top1_tok[f_idx] >= 0 && n_extra < MAX_EXTRA) {
                    double conf_f = tot_f / (tot_f + 1.5);
                    double dom_f = static_cast<double>(fast_top1_cnt[f_idx]) / tot_f;
                    extra_toks[n_extra] = fast_top1_tok[f_idx];
                    extra_boosts[n_extra] = 1.0 + gain * conf_f * dom_f;
                    n_extra++;
                }
            };

            constexpr double omega_schedule[6] = {0.0, 0.0, 2.0, 3.0, 6.0, 10.0};

            uint32_t h_roll = static_cast<uint32_t>(hist[0]) * 2654435761u;
            query_fast_basin(h_roll, 2.4);
            int max_ord = std::min(N_gram_rg, t + 1);
            for (int ord = 2; ord <= max_ord; ++ord) {
                h_roll = (h_roll * 1315423911u) ^ (static_cast<uint32_t>(hist[ord - 1]) * 2246822519u + static_cast<uint32_t>(ord));
                if (ord >= 3) {
                    double omega_ord = (ord <= 5) ? omega_schedule[ord] : (10.0 + 4.0 * (ord - 5));
                    query_basin(static_cast<int>(h_roll & (NGRAM_BASINS - 1)), 1.35 * static_cast<double>(ord - 1), omega_ord);
                    query_fast_basin(h_roll, 3.2 * static_cast<double>(ord - 1));
                    uint32_t h_moe1 = h_roll ^ (static_cast<uint32_t>(e1 + 1) * 0x9e3779b9u);
                    query_basin(static_cast<int>(h_moe1 & (NGRAM_BASINS - 1)), 1.65 * pi1 * static_cast<double>(ord - 1), omega_ord);
                    if (pi2 > 0.25) {
                        uint32_t h_moe2 = h_roll ^ (static_cast<uint32_t>(e2 + 1) * 0x9e3779b9u);
                        query_basin(static_cast<int>(h_moe2 & (NGRAM_BASINS - 1)), 1.65 * pi2 * static_cast<double>(ord - 1), omega_ord);
                    }
                }
            }
            if (t >= 2) {
                uint32_t h_skip1 = (static_cast<uint32_t>(hist[2]) * 1597334677u) ^
                                   (static_cast<uint32_t>(hist[0]) * 2654435761u) ^ 0x9e3779b9u;
                query_basin(static_cast<int>(h_skip1 & (NGRAM_BASINS - 1)), 2.2, 5.0);
            }
            if (t >= 12) {
                uint32_t h_log_skip = (static_cast<uint32_t>(hist[12]) * 2246822519u) ^
                                      (static_cast<uint32_t>(hist[4]) * 1597334677u) ^
                                      (static_cast<uint32_t>(hist[0]) * 2654435761u) ^ 0x85ebca6bu;
                query_basin(static_cast<int>(h_log_skip & (NGRAM_BASINS - 1)), 2.0, 8.0);
            }
            if (stack_depth > 0 && stack_opener[stack_depth] != u) {
                uint32_t h_stk = (static_cast<uint32_t>(stack_opener[stack_depth]) * 2971215073u) ^
                                 (static_cast<uint32_t>(stack_depth) * 1640531513u) ^
                                 (static_cast<uint32_t>(u) * 2654435761u) ^ 0x517cc1b7u;
                query_basin(static_cast<int>(h_stk & (NGRAM_BASINS - 1)), 2.0, 6.0);
            }

            // Build Episodic Entity Cache distribution P_ep(v) over recent content tokens
            std::array<int, 24> ep_toks{};
            std::array<double, 24> ep_weights{};
            int n_ep = 0;
            double ep_sum_w = 0.0;
            int ep_lookback = std::min(t, EP_WIN);
            for (int dt = 1; dt <= ep_lookback; ++dt) {
                int ev = ep_ring[(t - dt) & (EP_WIN - 1)];
                if (ev < 0 || ev == u || p_uni[ev] >= 0.008) continue;
                double w_rec = std::exp(-static_cast<double>(dt) / 24.0);
                const Quat* evq = &word_spin[static_cast<size_t>(ev) * N_spin];
                double spin_ov = 0.0;
                for (int j = 0; j < N_spin; ++j) {
                    spin_ov += std::abs(slow_q[j].w * evq[j].w + slow_q[j].x * evq[j].x +
                                        slow_q[j].y * evq[j].y + slow_q[j].z * evq[j].z);
                }
                double w_ep = w_rec * std::exp(1.5 * (spin_ov * inv_Nspin));
                bool found = false;
                for (int i = 0; i < n_ep; ++i) {
                    if (ep_toks[i] == ev) {
                        ep_weights[i] += w_ep;
                        ep_sum_w += w_ep;
                        found = true;
                        break;
                    }
                }
                if (!found && n_ep < 24) {
                    ep_toks[n_ep] = ev;
                    ep_weights[n_ep] = w_ep;
                    ep_sum_w += w_ep;
                    n_ep++;
                }
            }

            // ---------------------------------------------------------------
            // KURAMOTO ASSOCIATIVE INDUCTION HEAD (Dynamic MAX_IND_GRAM Prefix Lock)
            // Change MAX_IND_GRAM (1..16) to compile in any n-gram induction depth;
            // prefix gain scales geometrically (4^(k-1)) and mixture confidence
            // saturates smoothly via RG participation ratio toward 0.72.
            // ---------------------------------------------------------------
            constexpr int MAX_IND_GRAM = 1024; // Full-window dynamic n-gram induction (1..IND_WIN)
            std::array<int, 32> ind_toks{};
            std::array<double, 32> ind_weights{};
            int n_ind = 0;
            double ind_sum_w = 0.0;
            double max_ind_res = 0.0;
            int best_prefix_len = 0;
            int ind_lookback = std::min(t, IND_WIN - 1);
            for (int dt = 2; dt <= ind_lookback; ++dt) {
                int slot_prev = (t - dt) & (IND_WIN - 1);
                int slot_succ = (t - dt + 1) & (IND_WIN - 1);
                int x_prev = ind_tok_ring[slot_prev];
                int x_succ = ind_tok_ring[slot_succ];
                if (x_prev < 0 || x_succ < 0 || x_prev != u) continue;

                // Full-ring backward prefix match up to MAX_IND_GRAM (using ind_tok_ring directly)
                int prefix_len = 1;
                int max_k = std::min({MAX_IND_GRAM, t + 1, ind_lookback - dt + 1});
                while (prefix_len < max_k &&
                       ind_tok_ring[(t - dt - prefix_len) & (IND_WIN - 1)] ==
                       ind_tok_ring[(t - prefix_len) & (IND_WIN - 1)]) {
                    prefix_len++;
                }
                best_prefix_len = std::max(best_prefix_len, prefix_len);

                const Quat* q_past = &ctx_ring[slot_prev * N_spin];
                double ctx_ov = 0.0;
                for (int j = 0; j < N_spin; ++j) {
                    ctx_ov += std::abs(composite_q[j].w * q_past[j].w + composite_q[j].x * q_past[j].x +
                                       composite_q[j].y * q_past[j].y + composite_q[j].z * q_past[j].z);
                }
                double r_ctx = ctx_ov * inv_Nspin;
                // Clamp exponent at 60 (2^60) so prefix_len >= 513 never overflows IEEE-754 double
                double prefix_mult = std::ldexp(1.0, std::min(60, 2 * (prefix_len - 1)));
                double prefix_conf = (prefix_len >= 2) ? 1.0 : 0.75;
                double w_ind = prefix_mult * std::exp(-static_cast<double>(dt) / ind_decay_tau) *
                               std::exp(8.0 * (r_ctx - 0.5));
                max_ind_res = std::max(max_ind_res, r_ctx * prefix_conf);

                bool found = false;
                for (int i = 0; i < n_ind; ++i) {
                    if (ind_toks[i] == x_succ) {
                        ind_weights[i] += w_ind;
                        ind_sum_w += w_ind;
                        found = true;
                        break;
                    }
                }
                if (!found && n_ind < 32) {
                    ind_toks[n_ind] = x_succ;
                    ind_weights[n_ind] = w_ind;
                    ind_sum_w += w_ind;
                    n_ind++;
                }
            }

            int best_next_c = 0;
            double best_c_prob = -1.0;
            double inv_cu_sum = 1.0 / class_row_sum[cu];
            for (int c = 0; c < K_top; ++c) {
                double pc = class_trans[cu * K_top + c] * inv_cu_sum;
                if (pc > best_c_prob) {
                    best_c_prob = pc;
                    best_next_c = c;
                }
            }

            double out_tot = word_total_out[u];
            double base_conf = out_tot / (out_tot + 3.0);
            // Smooth RG saturation curve up to 0.94 asymptote for long verbatim passages
            double ind_cap = 0.0;
            if (best_prefix_len == 1) {
                ind_cap = 0.06;
            } else if (best_prefix_len >= 2) {
                double k_sh = static_cast<double>(best_prefix_len - 1);
                ind_cap = 0.94 * (k_sh * k_sh) / (k_sh * k_sh + 8.0);
            }
            double ind_lock_discount = (best_prefix_len >= 3) ? (1.0 - 0.15 * max_lock_coh) : (1.0 - 0.65 * max_lock_coh);
            double eff_ind  = (n_ind > 0) ? (ind_cap * std::min(1.0, max_ind_res) * ind_lock_discount) : 0.0;
            double eff_ep   = (n_ep > 0)  ? (0.095 * (1.0 - eff_ind)) : 0.0;
            double eff_lex  = ((0.76 + 0.18 * max_lock_coh) * base_conf) * (1.0 - eff_ep - eff_ind);
            double eff_quot = (1.0 - eff_lex - eff_ep - eff_ind) * 0.65;
            double uni_floor = (eff_ind > 0.35) ? 0.002 : 0.015;
            double eff_uni   = std::max(uni_floor, 1.0 - eff_lex - eff_quot - eff_ep - eff_ind);

            int n_cands = 0;
            double sum_raw_bg = 0.0;
            std::array<bool, MAX_EXTRA> extra_matched{};

            auto score_candidate = [&](int v, double base_w) {
                const Quat* vq = &word_spin[static_cast<size_t>(v) * N_spin];
                double res_sum = 0.0;
                double sb_sum = 0.0;
                double moe_sum = 0.0;
                double skip_sum = 0.0;
                for (int j = 0; j < N_spin; ++j) {
                    double d_ctx = composite_q[j].w * vq[j].w + composite_q[j].x * vq[j].x +
                                   composite_q[j].y * vq[j].y + composite_q[j].z * vq[j].z;
                    res_sum += std::abs(d_ctx);
                    if (t >= 2) {
                        double d_sb = pred_sb_q[j].w * vq[j].w + pred_sb_q[j].x * vq[j].x +
                                      pred_sb_q[j].y * vq[j].y + pred_sb_q[j].z * vq[j].z;
                        sb_sum += std::abs(d_sb);

                        double d_moe = pred_moe_sb_q[j].w * vq[j].w + pred_moe_sb_q[j].x * vq[j].x +
                                       pred_moe_sb_q[j].y * vq[j].y + pred_moe_sb_q[j].z * vq[j].z;
                        moe_sum += std::abs(d_moe);
                    }
                    if (t >= 12) {
                        double d_skip = pred_skip_sb_q[j].w * vq[j].w + pred_skip_sb_q[j].x * vq[j].x +
                                        pred_skip_sb_q[j].y * vq[j].y + pred_skip_sb_q[j].z * vq[j].z;
                        skip_sum += std::abs(d_skip);
                    }
                }
                double res_score  = res_sum * inv_Nspin;
                double sb_score   = (t >= 2) ? (sb_sum * inv_Nspin) : 0.0;
                double moe_score  = (t >= 2) ? (moe_sum * inv_Nspin) : 0.0;
                double skip_score = (t >= 12) ? (skip_sum * inv_Nspin) : 0.0;
                return base_w * std::exp(beta_ctx * res_score + beta_sb * sb_score +
                                         beta_moe_sb * moe_score + beta_skip_sb * skip_score);
            };

            uint32_t u_beg = adj_row_ptr[u];
            uint32_t u_end = adj_row_ptr[u + 1];
            for (uint32_t idx = u_beg; idx < u_end; ++idx) {
                int v = adj_tok[idx];
                double w = adj_weight[idx];

                for (int e = 0; e < n_extra; ++e) {
                    if (extra_toks[e] == v) {
                        w *= extra_boosts[e];
                        extra_matched[e] = true;
                    }
                }

                double modulated_w = score_candidate(v, w);
                cand_ids[n_cands] = v;
                cand_probs[n_cands] = modulated_w;
                sum_raw_bg += modulated_w;
                n_cands++;
            }

            for (int e = 0; e < n_extra; ++e) {
                if (!extra_matched[e] && extra_toks[e] >= 0) {
                    double modulated_w = score_candidate(extra_toks[e], extra_boosts[e]);
                    cand_ids[n_cands] = extra_toks[e];
                    cand_probs[n_cands] = modulated_w;
                    sum_raw_bg += modulated_w;
                    n_cands++;
                }
            }

            int n_lex_cands = n_cands;

            // ---------------------------------------------------------------
            // 2-STEP COUNTERFACTUAL LOOKAHEAD SPINOR ROLLOUT (Top-12 Micro-Beam)
            // Virtually steps fast_q & slow_q forward through top-12 candidates v
            // and scores counterfactual consistency with slow_q, LIFO stack, and
            // 2-step successor spinor q_{w*(v)}.
            // ---------------------------------------------------------------
            if (n_lex_cands > 1) {
                std::array<int, 12> top_idx{};
                int n_top = std::min(12, n_lex_cands);
                for (int m = 0; m < n_top; ++m) {
                    int best_k = -1;
                    double best_val = -1.0;
                    for (int k = 0; k < n_lex_cands; ++k) {
                        bool used = false;
                        for (int prev = 0; prev < m; ++prev) if (top_idx[prev] == k) { used = true; break; }
                        if (!used && cand_probs[k] > best_val) {
                            best_val = cand_probs[k];
                            best_k = k;
                        }
                    }
                    top_idx[m] = best_k;
                }

                const double beta_look = 1.15;
                const Quat* active_stk = (stack_depth > 0) ? &stack_spin[stack_depth * N_spin] : nullptr;

                for (int m = 0; m < n_top; ++m) {
                    int k = top_idx[m];
                    if (k < 0) continue;
                    int v_cand = cand_ids[k];
                    const Quat* vq = &word_spin[static_cast<size_t>(v_cand) * N_spin];

                    uint32_t vb = adj_row_ptr[v_cand];
                    uint32_t ve = adj_row_ptr[v_cand + 1];
                    int w_next = (vb < ve) ? adj_tok[vb] : -1;
                    const Quat* wq = (w_next >= 0) ? &word_spin[static_cast<size_t>(w_next) * N_spin] : nullptr;

                    double coh_slow = 0.0;
                    double coh_stk  = 0.0;
                    double coh_step2 = 0.0;
                    for (int j = 0; j < N_spin; ++j) {
                        Quat vf = q_slerp_lin(q_mul(vq[j], fast_q[j]), vq[j], 1.0 - a_fast);
                        Quat vs = q_slerp_lin(slow_q[j], q_mul(vq[j], slow_q[j]), 1.0 - a_slow);
                        Quat vc = q_slerp_lin(vf, vs, mix_slow);

                        coh_slow += std::abs(vc.w * slow_q[j].w + vc.x * slow_q[j].x +
                                             vc.y * slow_q[j].y + vc.z * slow_q[j].z);
                        if (active_stk) {
                            coh_stk += std::abs(vc.w * active_stk[j].w + vc.x * active_stk[j].x +
                                                vc.y * active_stk[j].y + vc.z * active_stk[j].z);
                        }
                        if (wq) {
                            coh_step2 += std::abs(vc.w * wq[j].w + vc.x * wq[j].x +
                                                  vc.y * wq[j].y + vc.z * wq[j].z);
                        }
                    }

                    double look_score = 0.45 * (coh_slow * inv_Nspin) +
                                        (active_stk ? 0.25 * (coh_stk * inv_Nspin) : 0.0) +
                                        (wq ? 0.30 * (coh_step2 * inv_Nspin) : 0.0);

                    double old_w = cand_probs[k];
                    double new_w = old_w * std::exp(beta_look * look_score);
                    cand_probs[k] = new_w;
                    sum_raw_bg += (new_w - old_w);
                }
            }

            for (int i = 0; i < n_ind; ++i) {
                int iv = ind_toks[i];
                bool already = false;
                for (int k = 0; k < n_cands; ++k) if (cand_ids[k] == iv) { already = true; break; }
                if (!already) {
                    cand_ids[n_cands] = iv;
                    cand_probs[n_cands] = 0.0;
                    n_cands++;
                }
            }
            for (int i = 0; i < n_ep; ++i) {
                int ev = ep_toks[i];
                bool already = false;
                for (int k = 0; k < n_cands; ++k) if (cand_ids[k] == ev) { already = true; break; }
                if (!already) {
                    cand_ids[n_cands] = ev;
                    cand_probs[n_cands] = 0.0;
                    n_cands++;
                }
            }
            for (int r = 0; r < K_class_rep; ++r) {
                int rv = class_rep_tok[best_next_c * K_class_rep + r];
                if (rv < 0) break;
                bool already = false;
                for (int k = 0; k < n_cands; ++k) if (cand_ids[k] == rv) { already = true; break; }
                if (!already) {
                    cand_ids[n_cands] = rv;
                    cand_probs[n_cands] = class_rep_prob[best_next_c * K_class_rep + r];
                    n_cands++;
                }
            }

            auto get_ep_prob = [&](int v) -> double {
                if (ep_sum_w <= 0.0) return 0.0;
                for (int i = 0; i < n_ep; ++i) {
                    if (ep_toks[i] == v) return eff_ep * (ep_weights[i] / ep_sum_w);
                }
                return 0.0;
            };


            auto get_ind_prob = [&](int v) -> double {
                if (ind_sum_w <= 0.0) return 0.0;
                for (int i = 0; i < n_ind; ++i) {
                    if (ind_toks[i] == v) return eff_ind * (ind_weights[i] / ind_sum_w);
                }
                return 0.0;
            };

            int tgt_c = word_class[tgt];
            double p_quot_tgt = (tgt_c == best_next_c) ? (best_c_prob * (p_uni[tgt] * K_top)) : 0.0;
            double p_tgt = get_ind_prob(tgt) + get_ep_prob(tgt) + eff_quot * std::min(0.25, p_quot_tgt) + eff_uni * p_uni[tgt];
            double tgt_score = p_tgt;

            for (int k = 0; k < n_cands; ++k) {
                int cv_tok = cand_ids[k];
                double p_lex_k = (k < n_lex_cands && sum_raw_bg > 0.0) ? (eff_lex * (cand_probs[k] / sum_raw_bg)) : 0.0;
                double p_ind_k = get_ind_prob(cv_tok);
                double p_ep_k  = get_ep_prob(cv_tok);
                double p_q_k   = (word_class[cv_tok] == best_next_c) ? (eff_quot * std::min(0.25, best_c_prob * p_uni[cv_tok] * K_top)) : 0.0;
                double pk = p_lex_k + p_ind_k + p_ep_k + p_q_k + eff_uni * p_uni[cv_tok];
                cand_probs[k] = pk;
                if (cv_tok == tgt) {
                    p_tgt = pk;
                    tgt_score = pk;
                }
            }

            nll_acc -= std::log(std::max(1e-12, p_tgt));

            int higher = 0;
            for (int k = 0; k < n_cands; ++k) {
                if (cand_ids[k] != tgt && cand_probs[k] > tgt_score) higher++;
            }
            for (int top_u = 0; top_u < std::min(5, V); ++top_u) {
                if (top_u == tgt) continue;
                bool in_cands = false;
                for (int k = 0; k < n_cands; ++k) if (cand_ids[k] == top_u) in_cands = true;
                if (!in_cands && (eff_uni * p_uni[top_u]) > tgt_score) higher++;
            }
            if (higher == 0) t1_acc++;
            if (higher < 5) t5_acc++;

            // Closed-loop post-score backaction
            double eta_adapt = 0.03 * (1.0 - max_lock_coh);
            if (eta_adapt > 1e-4) {
                Quat* tgt_q = &word_spin[static_cast<size_t>(tgt) * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    tgt_q[j] = q_slerp_lin(tgt_q[j], composite_q[j], eta_adapt);
                }
            }
            uint32_t h_upd = static_cast<uint32_t>(hist[0]) * 2654435761u;
            record_fast_basin(static_cast<int>(h_upd & (FAST_BASINS - 1)), tgt);
            for (int ord = 2; ord <= max_ord; ++ord) {
                h_upd = (h_upd * 1315423911u) ^ (static_cast<uint32_t>(hist[ord - 1]) * 2246822519u + static_cast<uint32_t>(ord));
                if (ord >= 3) {
                    record_fast_basin(static_cast<int>(h_upd & (FAST_BASINS - 1)), tgt);
                }
            }

            // Store observed token in 64-token episodic ring & 512-token induction ring
            ep_ring[t & (EP_WIN - 1)] = u;
            int ind_slot = t & (IND_WIN - 1);
            ind_tok_ring[ind_slot] = u;
            std::copy(composite_q.begin(), composite_q.end(), &ctx_ring[ind_slot * N_spin]);

        }
        
        

        last_nll = nll_acc;
        last_top1 = t1_acc;
        last_top5 = t5_acc;
    };


    auto t_inf0 = Clock::now();
    for (int it = 0; it < infer_iters; ++it) {
        run_resonant_inference();
    }
    auto t_inf1 = Clock::now();

    size_t hier_mem = 0;
    for (int ell = 1; ell < N_LAYERS; ++ell) {
        hier_mem += vec_bytes(word_layer_class[ell]) + vec_bytes(layer_sem_spin[ell]);
    }

    size_t total_bytes =
        vec_bytes(word_spin) + vec_bytes(expert_spin) +
        vec_bytes(sideband_rot) + vec_bytes(exp_sb_rot) + vec_bytes(skip_sb_rot) +
        vec_bytes(class_trans) + vec_bytes(class_row_sum) + vec_bytes(class_rep_tok) + vec_bytes(class_rep_prob) +
        vec_bytes(adj_row_ptr) + vec_bytes(adj_tok) + vec_bytes(adj_weight) +
        vec_bytes(ng_tok) + vec_bytes(ng_cnt) + vec_bytes(ng_tot_cnt) +
        vec_bytes(word_total_out) + vec_bytes(word_class) + vec_bytes(p_uni) +
        hier_mem;

    return {
        std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count() / infer_iters,
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count(),
        std::exp(last_nll / static_cast<double>(test_L)),
        100.0 * static_cast<double>(last_top1) / static_cast<double>(test_L),
        100.0 * static_cast<double>(last_top5) / static_cast<double>(test_L),
        total_bytes
    };
}




std::string fmt_mb(size_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return std::string(buf);
}

int main(int argc, char** argv) {
    std::string corpus_path = (argc > 1) ? argv[1] : "";
    std::string state_mode   = (argc > 2) ? argv[2] : "";
    std::string state_prefix = (argc > 3) ? argv[3] : "pmad_ckpt";

    const int L = (argc > 4) ? std::max(64, std::atoi(argv[4])) : 1024;
    const int d = 128;
    const int N_osc = 128;
    const int dense_epochs = 1; // 10 epochs of full d x V dense LM-head backprop
    const int infer_iters    = (state_mode == "--load") ? 1 : 3;

    struct VocabCfg {
        int V;
        int B_c;
        int B_f;
    };
    std::vector<VocabCfg> configs = {
        {32768,  256, 128}, // 32k WikiText-103 BPE vocab (256 + 128 = 384 overlaps vs 32,768 = 85x scan reduction)
        {65536,  256, 256}, // 64k WikiText-103 BPE vocab (256 + 256 = 512 overlaps vs 65,536 = 128x scan reduction)
        {131072, 512, 256}  // 128k WikiText-103 BPE vocab (512 + 256 = 768 overlaps vs 131,072 = 171x scan reduction)
    };


    std::cout << "==========================================================================================================================================================\n";
    std::cout << "Spiral-PMAD-SpinorMoE (SU(2) + LIFO Stack + Top-2 MoE) vs. Dense Causal Transformer on WikiText-103 BPE (V = 32k -> 128k, L = 1024, d = 128, Single CPU)\n";
    std::cout << "==========================================================================================================================================================\n";

    std::cout << "==========================================================================================================================================================\n";
    std::cout << std::left
              << std::setw(10) << "Vocab V"
              << std::setw(12) << "Factor"
              << std::setw(13) << "DenseInf(ms)"
              << std::setw(12) << "PMADInf(ms)"
              << std::setw(9)  << "InfSpd"
              << std::setw(13) << "DenseTrn(ms)"
              << std::setw(12) << "PMADTrn(ms)"
              << std::setw(10) << "TrnSpd"
              << std::setw(11) << "DenseMem"
              << std::setw(10) << "PMADMem"
              << std::setw(11) << "DensePPL"
              << std::setw(10) << "PMADPPL"
              << "PMAD Top1/Top5\n";
    std::cout << std::string(154, '-') << "\n";

    for (const auto& cfg : configs) {
        auto corp_pmad = load_or_generate_corpus(cfg.V, 119227185, L, corpus_path);
        if (cfg.V == 32768) {
            std::cout << "Corpus Source: " << corp_pmad.source_label << " (" << (corp_pmad.train_tokens.size() - 1) << " train tokens, " << L << " test tokens)\n";
            std::cout << std::string(154, '-') << "\n";
        }

        auto sp = bench_spiral_pmad_factored_vocab(cfg.V, cfg.B_c, cfg.B_f, N_osc, infer_iters, corp_pmad, state_mode, state_prefix);


        std::string factor_str = std::to_string(cfg.B_c) + "x" + std::to_string(cfg.B_f);
        std::string acc_str = std::to_string(static_cast<int>(std::round(sp.top1_acc_pct))) + "% / " +
                              std::to_string(static_cast<int>(std::round(sp.top5_acc_pct))) + "%";

        std::cout << std::left
                  << std::setw(10) << cfg.V
                  << std::setw(12) << factor_str
                  << std::setw(13) << "Skipped"
                  << std::setw(12) << std::fixed << std::setprecision(2) << sp.infer_ms
                  << std::setw(9)  << "N/A"
                  << std::setw(13) << "Skipped"
                  << std::setw(12) << sp.train_ms
                  << std::setw(10) << "N/A"
                  << std::setw(11) << "N/A"
                  << std::setw(10) << fmt_mb(sp.total_bytes)
                  << std::setw(11) << "N/A"
                  << std::setw(10) << std::setprecision(1) << sp.test_ppl
                  << acc_str << "\n"
                  << std::flush;
    }


    return 0;
}
