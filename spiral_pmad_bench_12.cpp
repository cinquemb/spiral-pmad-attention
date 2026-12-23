// spiral_pmad_bench_12.cpp
// Standalone C++17 benchmark comparing a Trained Dense Causal Transformer (RMSNorm + Backprop + AdamW)
// against Spiral-PMAD-StateRouted (State-Dependent RG-Scaled Multi-Harmonic Phase-Overlap SSM, Zero Backprop)
// on a Non-Abelian / Context-Dependent Sequence-Modeling Benchmark (A_5 Alternating Group Word Composition
// + Context-Switched Non-Abelian Generators) under 15% Test Token Corruption:
// Compile: g++ -O3 -march=native -std=c++17 spiral_pmad_bench_12.cpp -o spiral_pmad_bench_12 && ./spiral_pmad_bench_12

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

template <typename T>
size_t vec_bytes(const std::vector<T>& v) {
    return v.capacity() * sizeof(T);
}

struct A5Group {
    std::vector<std::array<int, 5>> elems;
    std::vector<std::vector<int>> mul_table;

    A5Group() {
        std::array<int, 5> p = {0, 1, 2, 3, 4};
        std::map<std::array<int, 5>, int> idx_map;
        do {
            int inv = 0;
            for (int i = 0; i < 5; ++i)
                for (int j = i + 1; j < 5; ++j)
                    if (p[i] > p[j]) inv++;
            if (inv % 2 == 0) {
                idx_map[p] = static_cast<int>(elems.size());
                elems.push_back(p);
            }
        } while (std::next_permutation(p.begin(), p.end()));

        int V = static_cast<int>(elems.size()); // 60
        mul_table.assign(V, std::vector<int>(V, 0));
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                std::array<int, 5> prod;
                for (int k = 0; k < 5; ++k) {
                    prod[k] = elems[a][elems[b][k]];
                }
                mul_table[a][b] = idx_map[prod];
            }
        }
    }

    int find_elem(const std::array<int, 5>& target) const {
        for (size_t i = 0; i < elems.size(); ++i) {
            if (elems[i] == target) return static_cast<int>(i);
        }
        return 0;
    }
};

struct SequenceDataset {
    std::vector<int> train_tokens;
    std::vector<int> test_tokens_noisy;
    std::vector<int> test_targets_clean;
};

SequenceDataset generate_nonabelian_a5_sequences(int seq_len, const A5Group& a5, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int V = static_cast<int>(a5.elems.size()); // 60
    std::uniform_int_distribution<int> rand_tok(0, V - 1);

    // Non-commuting generators in A_5
    int gen_A0 = a5.find_elem({1, 2, 0, 3, 4}); // (0 1 2)
    int gen_A1 = a5.find_elem({1, 2, 3, 4, 0}); // (0 1 2 3 4)
    int gen_B0 = a5.find_elem({2, 1, 4, 3, 0}); // (0 2 4)
    int gen_B1 = a5.find_elem({1, 0, 3, 2, 4}); // (0 1)(2 3)

    auto step_a5 = [&](int state_idx, int step_parity) -> int {
        bool context_A = (a5.elems[state_idx][0] == 0) || (a5.elems[state_idx][1] == 1);
        int gen = context_A ? ((step_parity == 0) ? gen_A0 : gen_A1)
                            : ((step_parity == 0) ? gen_B0 : gen_B1);
        return a5.mul_table[state_idx][gen];
    };

    SequenceDataset ds;
    ds.train_tokens.resize(seq_len + 1);
    ds.test_tokens_noisy.resize(seq_len);
    ds.test_targets_clean.resize(seq_len);

    // Multi-start coverage across all V = 60 A_5 states (excluding held-out test start 17)
    int curr = 0;
    ds.train_tokens[0] = curr;
    for (int t = 0; t < seq_len; ++t) {
        if (t > 0 && (t % 8 == 0)) {
            int next_start = (t / 8) % V;
            if (next_start == (17 % V)) next_start = (next_start + 1) % V;
            curr = next_start;
            ds.train_tokens[t] = curr;
        }
        curr = step_a5(curr, t % 2);
        ds.train_tokens[t + 1] = curr;
    }

    // Held-out test sequence starting from unseen group element (17) + 15% random corruption
    curr = 17 % V;
    for (int t = 0; t < seq_len; ++t) {
        int clean_nxt = step_a5(curr, t % 2);
        ds.test_targets_clean[t] = clean_nxt;
        ds.test_tokens_noisy[t] = (uni(rng) < 0.15) ? rand_tok(rng) : curr;
        curr = clean_nxt;
    }

    return ds;
}

struct ModelBenchmarkResult {
    double infer_ms;
    double train_ms;
    double test_ppl;
    double test_acc_pct;
    size_t total_bytes;
};

// ===========================================================================
// 1. BASELINE: Trained Dense Causal Self-Attention Model (RMSNorm + Backprop + AdamW)
// ===========================================================================
ModelBenchmarkResult bench_dense_causal_transformer(int L, int V, int d, int train_epochs, int infer_iters,
                                                    const SequenceDataset& ds) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.05f);

    std::vector<float> Emb(V * d), Wq(d * d), Wk(d * d), Wv(d * d), Wo(d * d), Wlm(d * V);
    for (auto& v : Emb) v = dist(rng);
    for (auto& v : Wq) v = dist(rng);
    for (auto& v : Wk) v = dist(rng);
    for (auto& v : Wv) v = dist(rng);
    for (auto& v : Wo) v = dist(rng);
    for (auto& v : Wlm) v = dist(rng);

    std::vector<float> X(L * d), Q(L * d), K(L * d), V_mat(L * d), Ctx(L * d), Res(L * d), Out(L * d);
    std::vector<float> inv_rms(L, 1.0f);
    std::vector<float> Attn(L * L, 0.0f), Logits(L * V), Probs(L * V);

    std::vector<float> dLogits(L * V), dOut(L * d), dRes(L * d), dCtx(L * d), dQ(L * d), dK(L * d), dV(L * d);
    std::vector<float> dAttn(L * L, 0.0f), dX(L * d);
    std::vector<float> dEmb(V * d), dWq(d * d), dWk(d * d), dWv(d * d), dWo(d * d), dWlm(d * V);
    std::vector<float> mEmb(V * d, 0.0f), vEmb(V * d, 0.0f);
    std::vector<float> mWq(d * d, 0.0f), vWq(d * d, 0.0f);
    std::vector<float> mWk(d * d, 0.0f), vWk(d * d, 0.0f);
    std::vector<float> mWv(d * d, 0.0f), vWv(d * d, 0.0f);
    std::vector<float> mWo(d * d, 0.0f), vWo(d * d, 0.0f);
    std::vector<float> mWlm(d * V, 0.0f), vWlm(d * V, 0.0f);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

    auto matmul = [](const float* A, const float* B, float* C, int M, int K_dim, int N_dim) {
        std::fill(C, C + M * N_dim, 0.0f);
        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K_dim; ++k) {
                float aik = A[i * K_dim + k];
                for (int j = 0; j < N_dim; ++j) {
                    C[i * N_dim + j] += aik * B[k * N_dim + j];
                }
            }
        }
    };

    auto matmul_AtB = [](const float* A, const float* B, float* C, int M, int K_dim, int N_dim) {
        std::fill(C, C + M * N_dim, 0.0f);
        for (int k = 0; k < K_dim; ++k) {
            for (int i = 0; i < M; ++i) {
                float aki = A[k * M + i];
                for (int j = 0; j < N_dim; ++j) {
                    C[i * N_dim + j] += aki * B[k * N_dim + j];
                }
            }
        }
    };

    auto matmul_ABt = [](const float* A, const float* B, float* C, int M, int K_dim, int N_dim) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N_dim; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < K_dim; ++k) {
                    sum += A[i * K_dim + k] * B[j * K_dim + k];
                }
                C[i * N_dim + j] = sum;
            }
        }
    };

    auto causal_forward = [&](const std::vector<int>& input_ids) {
        for (int t = 0; t < L; ++t) {
            int tok = input_ids[t];
            float p1 = std::sin(2.0f * static_cast<float>(M_PI) * (t % 2) / 2.0f);
            float p2 = std::cos(2.0f * static_cast<float>(M_PI) * (t % 2) / 2.0f);
            for (int j = 0; j < d; ++j) {
                X[t * d + j] = Emb[tok * d + j] + 0.15f * ((j % 2 == 0) ? p1 : p2);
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
            for (int j = 0; j < d; ++j) {
                Out[t * d + j] = Res[t * d + j] * ir;
            }
        }

        matmul(Out.data(), Wlm.data(), Logits.data(), L, d, V);
        for (int t = 0; t < L; ++t) {
            float max_l = -1e30f;
            for (int v = 0; v < V; ++v) max_l = std::max(max_l, Logits[t * V + v]);
            float sum_e = 0.0f;
            for (int v = 0; v < V; ++v) {
                float e = std::exp(Logits[t * V + v] - max_l);
                Probs[t * V + v] = e;
                sum_e += e;
            }
            for (int v = 0; v < V; ++v) Probs[t * V + v] /= sum_e;
        }
    };

    auto adamw_step = [](std::vector<float>& W, const std::vector<float>& dW,
                         std::vector<float>& m, std::vector<float>& v, float lr = 1e-2f) {
        for (size_t i = 0; i < W.size(); ++i) {
            float g = std::max(-1.0f, std::min(1.0f, dW[i]));
            m[i] = 0.9f * m[i] + 0.1f * g;
            v[i] = 0.999f * v[i] + 0.001f * g * g;
            W[i] -= lr * m[i] / (std::sqrt(v[i]) + 1e-8f);
        }
    };

    auto t_trn0 = Clock::now();
    for (int ep = 0; ep < train_epochs; ++ep) {
        causal_forward(ds.train_tokens);
        const float inv_L = 1.0f / static_cast<float>(L);
        for (int t = 0; t < L; ++t) {
            int target = ds.train_tokens[t + 1];
            for (int v = 0; v < V; ++v) {
                dLogits[t * V + v] = (Probs[t * V + v] - (v == target ? 1.0f : 0.0f)) * inv_L;
            }
        }

        matmul_AtB(Out.data(), dLogits.data(), dWlm.data(), d, L, V);
        matmul_ABt(dLogits.data(), Wlm.data(), dOut.data(), L, V, d);

        for (int t = 0; t < L; ++t) {
            float ir = inv_rms[t];
            float dot_dy_y = 0.0f;
            for (int j = 0; j < d; ++j) {
                dot_dy_y += dOut[t * d + j] * Out[t * d + j];
            }
            float mean_dy_y = dot_dy_y / static_cast<float>(d);
            for (int j = 0; j < d; ++j) {
                dRes[t * d + j] = ir * (dOut[t * d + j] - Out[t * d + j] * mean_dy_y);
            }
        }

        matmul_AtB(Ctx.data(), dRes.data(), dWo.data(), d, L, d);
        matmul_ABt(dRes.data(), Wo.data(), dCtx.data(), L, d, d);
        matmul_AtB(Attn.data(), dCtx.data(), dV.data(), L, L, d);
        matmul_ABt(dCtx.data(), V_mat.data(), dAttn.data(), L, d, L);

        for (int i = 0; i < L; ++i) {
            float row_dot = 0.0f;
            for (int j = 0; j <= i; ++j) row_dot += Attn[i * L + j] * dAttn[i * L + j];
            for (int j = 0; j <= i; ++j) {
                dAttn[i * L + j] = Attn[i * L + j] * (dAttn[i * L + j] - row_dot) * inv_sqrt_d;
            }
            for (int j = i + 1; j < L; ++j) dAttn[i * L + j] = 0.0f;
        }

        matmul(dAttn.data(), K.data(), dQ.data(), L, L, d);
        matmul_AtB(dAttn.data(), Q.data(), dK.data(), L, L, d);
        matmul_AtB(X.data(), dQ.data(), dWq.data(), d, L, d);
        matmul_AtB(X.data(), dK.data(), dWk.data(), d, L, d);
        matmul_AtB(X.data(), dV.data(), dWv.data(), d, L, d);

        std::copy(dRes.begin(), dRes.end(), dX.begin());
        matmul_ABt(dQ.data(), Wq.data(), dCtx.data(), L, d, d);
        for (int i = 0; i < L * d; ++i) dX[i] += dCtx[i];
        matmul_ABt(dK.data(), Wk.data(), dCtx.data(), L, d, d);
        for (int i = 0; i < L * d; ++i) dX[i] += dCtx[i];
        matmul_ABt(dV.data(), Wv.data(), dCtx.data(), L, d, d);
        for (int i = 0; i < L * d; ++i) dX[i] += dCtx[i];

        std::fill(dEmb.begin(), dEmb.end(), 0.0f);
        for (int t = 0; t < L; ++t) {
            int tok = ds.train_tokens[t];
            for (int j = 0; j < d; ++j) dEmb[tok * d + j] += dX[t * d + j];
        }

        adamw_step(Emb, dEmb, mEmb, vEmb);
        adamw_step(Wq, dWq, mWq, vWq);
        adamw_step(Wk, dWk, mWk, vWk);
        adamw_step(Wv, dWv, mWv, vWv);
        adamw_step(Wo, dWo, mWo, vWo);
        adamw_step(Wlm, dWlm, mWlm, vWlm);
    }
    auto t_trn1 = Clock::now();

    auto t_inf0 = Clock::now();
    for (int it = 0; it < infer_iters; ++it) {
        causal_forward(ds.test_tokens_noisy);
    }
    auto t_inf1 = Clock::now();

    double nll_sum = 0.0;
    int correct = 0;
    for (int t = 0; t < L; ++t) {
        int tgt = ds.test_targets_clean[t];
        float p_tgt = std::max(1e-7f, Probs[t * V + tgt]);
        nll_sum -= std::log(static_cast<double>(p_tgt));
        int pred = 0;
        float best_p = Probs[t * V];
        for (int v = 1; v < V; ++v) {
            if (Probs[t * V + v] > best_p) {
                best_p = Probs[t * V + v];
                pred = v;
            }
        }
        if (pred == tgt) correct++;
    }

    size_t total_bytes =
        vec_bytes(Emb) + vec_bytes(Wq) + vec_bytes(Wk) + vec_bytes(Wv) + vec_bytes(Wo) + vec_bytes(Wlm) +
        vec_bytes(X) + vec_bytes(Q) + vec_bytes(K) + vec_bytes(V_mat) + vec_bytes(Ctx) + vec_bytes(Res) +
        vec_bytes(Out) + vec_bytes(inv_rms) + vec_bytes(Attn) + vec_bytes(Logits) + vec_bytes(Probs) +
        vec_bytes(dLogits) + vec_bytes(dOut) + vec_bytes(dRes) + vec_bytes(dCtx) + vec_bytes(dQ) +
        vec_bytes(dK) + vec_bytes(dV) + vec_bytes(dAttn) + vec_bytes(dX) +
        vec_bytes(dEmb) + vec_bytes(dWq) + vec_bytes(dWk) + vec_bytes(dWv) + vec_bytes(dWo) + vec_bytes(dWlm) +
        vec_bytes(mEmb) + vec_bytes(vEmb) + vec_bytes(mWq) + vec_bytes(vWq) + vec_bytes(mWk) + vec_bytes(vWk) +
        vec_bytes(mWv) + vec_bytes(vWv) + vec_bytes(mWo) + vec_bytes(vWo) + vec_bytes(mWlm) + vec_bytes(vWlm);

    return {
        std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count() / infer_iters,
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count(), // Total training wall-clock time
        std::exp(nll_sum / static_cast<double>(L)),
        100.0 * static_cast<double>(correct) / static_cast<double>(L),
        total_bytes
    };
}

// ===========================================================================
// 2. SPIRAL-PMAD-STATE-ROUTED:
//    State-Dependent RG-Scaled Multi-Harmonic Phase-Overlap SSM (Zero Backprop)
// ===========================================================================
struct Tone {
    double amp;
    double freq;
    double phase;
    int logical_id;
};

ModelBenchmarkResult bench_spiral_pmad_state_routed(int L, int V, int N_osc, int infer_iters,
                                                    const SequenceDataset& ds) {
    const double h1 = 2.5 / 4.4;
    const double freq_base = 1000.0;
    const double freq_spacing = 50.0;
    const double lowpass_cutoff = 0.85;
    const double T = 1.0 / freq_spacing;
    const int k_stiff = static_cast<int>(std::ceil(std::log2(static_cast<double>(N_osc)))) + 2;

    std::vector<Tone> tones;
    tones.reserve(2 * N_osc);
    std::vector<double> mu(N_osc);
    double max_freq = 0.0;

    for (int qid = 0; qid < N_osc; ++qid) {
        double carrier = freq_base + qid * freq_spacing;
        double phase = (qid % 2 ? M_PI / 3.0 : -M_PI / 3.0);
        tones.push_back({h1, carrier, phase, qid});

        double helper_freq = carrier + 0.1 * freq_spacing;
        double helper_amp = 0.02 * h1;
        double helper_phase = M_PI / 4.0 + 0.1 * qid;
        tones.push_back({helper_amp, helper_freq, helper_phase, qid});

        max_freq = std::max(max_freq, helper_freq);
        mu[qid] = 1.0 / (1.0 + 0.1 * qid);
    }

    const double cutoff = lowpass_cutoff * max_freq;
    for (auto& tn : tones) {
        if (std::abs(tn.freq) > cutoff) {
            tn.amp *= (cutoff / std::abs(tn.freq));
        }
    }

    const double T_int = 10.0 * T;
    const int n_samples = 4 * k_stiff;
    const double dt_sample = T_int / n_samples;
    std::vector<double> iq_re(n_samples, 0.0), iq_im(n_samples, 0.0);

    auto compute_DA = [&](double Om) {
        double da = 0.0;
        for (int i = 0; i < N_osc; ++i) {
            double m2 = mu[i] * mu[i];
            da += m2 / (m2 + Om * Om);
        }
        return da;
    };

    double Omega_scale = 0.08;
    const double final_DA = compute_DA(Omega_scale);
    const int H_harm = std::max(1, std::min(8, static_cast<int>(std::floor(final_DA / 10.0))));
    std::vector<double> harm_w(H_harm);
    double harm_norm = 0.0;
    for (int h = 0; h < H_harm; ++h) {
        harm_w[h] = 1.0 / static_cast<double>(h + 1);
        harm_norm += harm_w[h];
    }
    for (int h = 0; h < H_harm; ++h) {
        harm_w[h] /= harm_norm;
    }

    std::vector<double> emb_cos(V * N_osc);
    std::vector<double> emb_sin(V * N_osc);
    for (int v = 0; v < V; ++v) {
        for (int j = 0; j < N_osc; ++j) {
            int harm_m = (j % 16) + 1;
            int twist_k = ((j / 16) % 8) + 1;
            double ang = 2.0 * M_PI * static_cast<double>(harm_m * v) / static_cast<double>(V) +
                         0.37 * std::sin(2.0 * M_PI * static_cast<double>(twist_k * v) / static_cast<double>(V) + 0.5 * j);
            emb_cos[v * N_osc + j] = std::cos(ang);
            emb_sin[v * N_osc + j] = std::sin(ang);
        }
    }

    const int P_basins = 2 * V;
    std::vector<double> ctx_re(P_basins * N_osc, 0.0);
    std::vector<double> ctx_im(P_basins * N_osc, 0.0);
    std::vector<double> ctx_cos(P_basins * N_osc, 1.0);
    std::vector<double> ctx_sin(P_basins * N_osc, 0.0);
    std::vector<double> shift_re(P_basins * N_osc, 0.0);
    std::vector<double> shift_im(P_basins * N_osc, 0.0);
    std::vector<double> rot_cos(P_basins * N_osc, 1.0);
    std::vector<double> rot_sin(P_basins * N_osc, 0.0);

    std::vector<double> basin_score(V);
    std::vector<double> basin_pi(V);
    const double inv_N = 1.0 / static_cast<double>(N_osc);
    const double beta_gate = 28.0;

    auto compute_state_routing_weights = [&](const std::vector<double>& sc, const std::vector<double>& ss, int par) {
        double max_logit = -1e30;
        const int base_offset = par * V;
        for (int p = 0; p < V; ++p) {
            const double* cc = &ctx_cos[(base_offset + p) * N_osc];
            const double* cs = &ctx_sin[(base_offset + p) * N_osc];
            double z1_r = 0.0, z1_i = 0.0;
            double z2_r = 0.0, z2_i = 0.0;
            double z3_r = 0.0, z3_i = 0.0;

            for (int j = 0; j < N_osc; ++j) {
                double c1 = sc[j] * cc[j] + ss[j] * cs[j];
                double s1 = ss[j] * cc[j] - sc[j] * cs[j];
                z1_r += c1;
                z1_i += s1;
                if (H_harm >= 2) {
                    double c2 = c1 * c1 - s1 * s1;
                    double s2 = 2.0 * s1 * c1;
                    z2_r += c2;
                    z2_i += s2;
                    if (H_harm >= 3) {
                        double c3 = c2 * c1 - s2 * s1;
                        double s3 = s2 * c1 + c2 * s1;
                        z3_r += c3;
                        z3_i += s3;
                    }
                }
            }

            double score = harm_w[0] * ((z1_r * z1_r + z1_i * z1_i) * inv_N * inv_N);
            if (H_harm >= 2) {
                score += harm_w[1] * ((z2_r * z2_r + z2_i * z2_i) * inv_N * inv_N);
            }
            if (H_harm >= 3) {
                score += harm_w[2] * ((z3_r * z3_r + z3_i * z3_i) * inv_N * inv_N);
            }
            basin_score[p] = score;
            max_logit = std::max(max_logit, beta_gate * score);
        }

        double sum_w = 0.0;
        for (int p = 0; p < V; ++p) {
            double w = std::exp(beta_gate * basin_score[p] - max_logit);
            basin_pi[p] = w;
            sum_w += w;
        }
        for (int p = 0; p < V; ++p) {
            basin_pi[p] /= sum_w;
        }
    };

    // -----------------------------------------------------------------------
    // 2A. SINGLE-PASS FORWARD-ONLY TRAINING (Zero Backprop)
    // -----------------------------------------------------------------------
    std::vector<double> trn_sc(N_osc), trn_ss(N_osc);
    auto t_trn0 = Clock::now();
    for (int par = 0; par < 2; ++par) {
        for (int p = 0; p < V; ++p) {
            int idx = par * V + p;
            for (int j = 0; j < N_osc; ++j) {
                ctx_re[idx * N_osc + j] = emb_cos[p * N_osc + j];
                ctx_im[idx * N_osc + j] = emb_sin[p * N_osc + j];
                ctx_cos[idx * N_osc + j] = emb_cos[p * N_osc + j];
                ctx_sin[idx * N_osc + j] = emb_sin[p * N_osc + j];
            }
        }
    }

    for (int t = 0; t < L; ++t) {
        int u = ds.train_tokens[t];
        int v = ds.train_tokens[t + 1];
        int par = t % 2;
        const double* cu = &emb_cos[u * N_osc];
        const double* su = &emb_sin[u * N_osc];
        const double* cv = &emb_cos[v * N_osc];
        const double* sv = &emb_sin[v * N_osc];

        std::copy(cu, cu + N_osc, trn_sc.begin());
        std::copy(su, su + N_osc, trn_ss.begin());

        compute_state_routing_weights(trn_sc, trn_ss, par);

        const int base_offset = par * V;
        for (int p = 0; p < V; ++p) {
            double wp = basin_pi[p];
            if (wp < 1e-3) continue;
            int b_idx = base_offset + p;
            double* sr = &shift_re[b_idx * N_osc];
            double* si = &shift_im[b_idx * N_osc];
            double* cr = &ctx_re[b_idx * N_osc];
            double* ci = &ctx_im[b_idx * N_osc];
            for (int j = 0; j < N_osc; ++j) {
                double d_cos = cv[j] * cu[j] + sv[j] * su[j];
                double d_sin = sv[j] * cu[j] - cv[j] * su[j];
                sr[j] += wp * d_cos;
                si[j] += wp * d_sin;

                cr[j] += 0.05 * wp * trn_sc[j];
                ci[j] += 0.05 * wp * trn_ss[j];
            }
        }
    }

    for (int b_idx = 0; b_idx < P_basins; ++b_idx) {
        for (int j = 0; j < N_osc; ++j) {
            double re = shift_re[b_idx * N_osc + j];
            double im = shift_im[b_idx * N_osc + j];
            double mag = std::hypot(re, im) + 1e-12;
            rot_cos[b_idx * N_osc + j] = re / mag;
            rot_sin[b_idx * N_osc + j] = im / mag;

            double cre = ctx_re[b_idx * N_osc + j];
            double cim = ctx_im[b_idx * N_osc + j];
            double cmag = std::hypot(cre, cim) + 1e-12;
            ctx_cos[b_idx * N_osc + j] = cre / cmag;
            ctx_sin[b_idx * N_osc + j] = cim / cmag;
        }
    }
    auto t_trn1 = Clock::now();

    // -----------------------------------------------------------------------
    // 2B. CAUSAL INFERENCE WITH SELF-HEALING COHERENCE GATING
    // -----------------------------------------------------------------------
    std::vector<double> state_cos(N_osc), state_sin(N_osc);
    std::vector<double> pred_cos(N_osc), pred_sin(N_osc);
    std::vector<double> u_rot_cos(N_osc), u_rot_sin(N_osc);
    std::vector<double> logits(V), next_probs(L * V);
    const double temp_readout = 16.0;

    auto run_pmad_sequence = [&]() {
        int tok0 = ds.test_tokens_noisy[0];
        std::copy(&emb_cos[tok0 * N_osc], &emb_cos[tok0 * N_osc] + N_osc, state_cos.begin());
        std::copy(&emb_sin[tok0 * N_osc], &emb_sin[tok0 * N_osc] + N_osc, state_sin.begin());
        int mismatch_streak = 0;

        for (int t = 0; t < L; ++t) {
            int obs_tok = ds.test_tokens_noisy[t];
            int par = t % 2;
            const double* obs_c = &emb_cos[obs_tok * N_osc];
            const double* obs_s = &emb_sin[obs_tok * N_osc];

            if (t > 0) {
                double coh_re = 0.0, coh_im = 0.0;
                for (int j = 0; j < N_osc; ++j) {
                    coh_re += state_cos[j] * obs_c[j] + state_sin[j] * obs_s[j];
                    coh_im += state_sin[j] * obs_c[j] - state_cos[j] * obs_s[j];
                }
                double coherence = std::hypot(coh_re * inv_N, coh_im * inv_N);
                if (coherence > 0.45) {
                    mismatch_streak = 0;
                } else {
                    mismatch_streak++;
                }

                // Re-lock immediately if t=0 was corrupted (t==1 && coherence<=0.45)
                // or if 2 consecutive tokens disagree with an un-anchored rollout;
                // otherwise reject single-step impulse corruption spikes (alpha_obs = 0.02).
                double alpha_obs = (coherence > 0.45 || t == 1 || mismatch_streak >= 2) ? 0.92 : 0.02;
                if (alpha_obs > 0.5) mismatch_streak = 0;
                double alpha_rec = 1.0 - alpha_obs;
                for (int j = 0; j < N_osc; ++j) {
                    double mix_c = alpha_rec * state_cos[j] + alpha_obs * obs_c[j];
                    double mix_s = alpha_rec * state_sin[j] + alpha_obs * obs_s[j];
                    double norm = std::hypot(mix_c, mix_s) + 1e-12;
                    state_cos[j] = mix_c / norm;
                    state_sin[j] = mix_s / norm;
                }
            }

            compute_state_routing_weights(state_cos, state_sin, par);
            std::fill(u_rot_cos.begin(), u_rot_cos.end(), 0.0);
            std::fill(u_rot_sin.begin(), u_rot_sin.end(), 0.0);
            const int base_offset = par * V;
            for (int p = 0; p < V; ++p) {
                double wp = basin_pi[p];
                if (wp < 0.02) continue;
                int b_idx = base_offset + p;
                const double* rc = &rot_cos[b_idx * N_osc];
                const double* rs = &rot_sin[b_idx * N_osc];
                for (int j = 0; j < N_osc; ++j) {
                    u_rot_cos[j] += wp * rc[j];
                    u_rot_sin[j] += wp * rs[j];
                }
            }

            for (int j = 0; j < N_osc; ++j) {
                double unorm = std::hypot(u_rot_cos[j], u_rot_sin[j]) + 1e-12;
                double rc = u_rot_cos[j] / unorm;
                double rs = u_rot_sin[j] / unorm;
                pred_cos[j] = state_cos[j] * rc - state_sin[j] * rs;
                pred_sin[j] = state_sin[j] * rc + state_cos[j] * rs;
            }

            double max_l = -1e30;
            for (int v = 0; v < V; ++v) {
                const double* vc = &emb_cos[v * N_osc];
                const double* vs = &emb_sin[v * N_osc];
                double re = 0.0, im = 0.0;
                for (int j = 0; j < N_osc; ++j) {
                    re += pred_cos[j] * vc[j] + pred_sin[j] * vs[j];
                    im += pred_sin[j] * vc[j] - pred_cos[j] * vs[j];
                }
                double overlap = std::hypot(re * inv_N, im * inv_N);
                logits[v] = temp_readout * overlap;
                max_l = std::max(max_l, logits[v]);
            }

            double* out_p = &next_probs[t * V];
            double sum_e = 0.0;
            for (int v = 0; v < V; ++v) {
                double e = std::exp(logits[v] - max_l);
                out_p[v] = e;
                sum_e += e;
            }
            for (int v = 0; v < V; ++v) out_p[v] /= sum_e;

            std::copy(pred_cos.begin(), pred_cos.end(), state_cos.begin());
            std::copy(pred_sin.begin(), pred_sin.end(), state_sin.begin());
        }

        std::fill(iq_re.begin(), iq_re.end(), 0.0);
        std::fill(iq_im.begin(), iq_im.end(), 0.0);
        for (int s = 0; s < n_samples; ++s) {
            double t = s * dt_sample;
            for (int idx = 0; idx < 2 * k_stiff; ++idx) {
                const auto& tn = tones[idx];
                double phi_q = std::atan2(state_sin[tn.logical_id], state_cos[tn.logical_id]);
                double arg = 2.0 * M_PI * tn.freq * t + tn.phase + phi_q;
                iq_re[s] += tn.amp * std::cos(arg);
                iq_im[s] += tn.amp * std::sin(arg);
            }
        }
        double acc_re = 0.0, acc_im = 0.0;
        double f0 = tones[0].freq;
        for (int s = 0; s < n_samples; ++s) {
            double angle = 2.0 * M_PI * f0 * (s * dt_sample);
            double lo_re = std::cos(angle);
            double lo_im = -std::sin(angle);
            acc_re += iq_re[s] * lo_re - iq_im[s] * lo_im;
            acc_im += iq_re[s] * lo_im + iq_im[s] * lo_re;
        }
        volatile double lock_amp = (1.0 / n_samples) * std::hypot(acc_re, acc_im);
        (void)lock_amp;
    };

    auto t_inf0 = Clock::now();
    for (int it = 0; it < infer_iters; ++it) {
        run_pmad_sequence();
    }
    auto t_inf1 = Clock::now();

    double nll_sum = 0.0;
    int correct = 0;
    for (int t = 0; t < L; ++t) {
        int tgt = ds.test_targets_clean[t];
        double p_tgt = std::max(1e-7, next_probs[t * V + tgt]);
        nll_sum -= std::log(p_tgt);
        int pred = 0;
        double best_p = next_probs[t * V];
        for (int v = 1; v < V; ++v) {
            if (next_probs[t * V + v] > best_p) {
                best_p = next_probs[t * V + v];
                pred = v;
            }
        }
        if (pred == tgt) correct++;
    }

    size_t total_bytes =
        vec_bytes(tones) + vec_bytes(mu) + vec_bytes(harm_w) +
        vec_bytes(emb_cos) + vec_bytes(emb_sin) +
        vec_bytes(ctx_re) + vec_bytes(ctx_im) + vec_bytes(ctx_cos) + vec_bytes(ctx_sin) +
        vec_bytes(shift_re) + vec_bytes(shift_im) + vec_bytes(rot_cos) + vec_bytes(rot_sin) +
        vec_bytes(basin_score) + vec_bytes(basin_pi) +
        vec_bytes(trn_sc) + vec_bytes(trn_ss) +
        vec_bytes(state_cos) + vec_bytes(state_sin) + vec_bytes(pred_cos) + vec_bytes(pred_sin) +
        vec_bytes(u_rot_cos) + vec_bytes(u_rot_sin) +
        vec_bytes(logits) + vec_bytes(next_probs) + vec_bytes(iq_re) + vec_bytes(iq_im);

    return {
        std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count() / infer_iters,
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count(), // Single-pass total training time
        std::exp(nll_sum / static_cast<double>(L)),
        100.0 * static_cast<double>(correct) / static_cast<double>(L),
        total_bytes
    };
}

int main() {
    A5Group a5;
    const int V = static_cast<int>(a5.elems.size()); // 60 (Non-Abelian Alternating Group A_5)
    const int d = 128;                                // Dense Transformer model dimension
    const int N_osc = 128;                            // Spiral-PMAD oscillator manifold dimension
    const int train_epochs = 250;
    const int infer_iters = 10;

    std::cout << "======================================================================================================================================================\n";
    std::cout << "Spiral-PMAD (State-Dependent RG-Routed) vs. Dense Causal Transformer on Non-Abelian A_5 Context-Switched Sequences (V = "
              << V << ", d = N_osc = " << d << ", 15% Noise)\n";
    std::cout << "======================================================================================================================================================\n";
    std::cout << std::left
              << std::setw(7)  << "SeqL"
              << std::setw(12) << "DenseInf"
              << std::setw(12) << "PMADInf"
              << std::setw(9)  << "InfSpd"
              << std::setw(12) << "DenseTrn"
              << std::setw(12) << "PMADTrn"
              << std::setw(10) << "TrnSpd"
              << std::setw(8)  << "MemRat"
              << std::setw(11) << "DensePPL"
              << std::setw(11) << "PMADPPL"
              << std::setw(11) << "DenseAcc"
              << "PMADAcc\n";
    std::cout << std::string(138, '-') << "\n";

    for (int L : {128, 512, 1024, 2048}) {
        auto ds = generate_nonabelian_a5_sequences(L, a5, 2026 + L);
        auto dn = bench_dense_causal_transformer(L, V, d, train_epochs, infer_iters, ds);
        auto sp = bench_spiral_pmad_state_routed(L, V, N_osc, infer_iters, ds);

        double mem_ratio = static_cast<double>(dn.total_bytes) / static_cast<double>(sp.total_bytes);

        std::cout << std::left
                  << std::setw(7)  << L
                  << std::setw(12) << std::fixed << std::setprecision(3) << dn.infer_ms
                  << std::setw(12) << sp.infer_ms
                  << std::setw(9)  << (std::to_string(static_cast<int>(dn.infer_ms / sp.infer_ms)) + "x")
                  << std::setw(12) << dn.train_ms
                  << std::setw(12) << sp.train_ms
                  << std::setw(10) << (std::to_string(static_cast<int>(dn.train_ms / sp.train_ms)) + "x")
                  << std::setw(8)  << (std::to_string(static_cast<int>(mem_ratio)) + "x")
                  << std::setw(11) << std::setprecision(2) << dn.test_ppl
                  << std::setw(11) << sp.test_ppl
                  << std::setw(11) << (std::to_string(static_cast<int>(std::round(dn.test_acc_pct))) + "%")
                  << std::to_string(static_cast<int>(std::round(sp.test_acc_pct))) + "%\n";
    }
    return 0;
}

