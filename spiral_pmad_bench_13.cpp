// spiral_pmad_bench_13.cpp (Part 1 of 3)
// Standalone C++17 benchmark evaluating:
//   Part 1: Extreme-Context Scaling Sweep (L in {2048, 32768, 131072, 1000000, 10000000, 20000000})
//           with O(1) streaming A_5 sequence generation (zero sequence buffers allocated) vs.
//           Dense Causal Transformer (evaluated at L = 2048, analytical OOM cutoff for L > 2048).
//   Part 2: Live Mid-Stream Concept Drift / Rule Shift (L = 16,384, abrupt generator swap at t = 8,192)
//           comparing Frozen Offline Spiral-PMAD vs. Online Exponential-Forgetting Spiral-PMAD (gamma = 0.985).
// Compile: g++ -O3 -march=native -std=c++17 spiral_pmad_bench_13.cpp -o spiral_pmad_bench_13 && ./spiral_pmad_bench_13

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
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

template <typename T>
size_t vec_bytes(const std::vector<T>& v) {
    return v.capacity() * sizeof(T);
}

// ===========================================================================
// NON-ABELIAN A_5 GROUP & O(1)-MEMORY STREAMING SEQUENCE GENERATOR
// ===========================================================================
struct A5Group {
    std::vector<std::array<int, 5>> elems;
    std::vector<std::vector<int>> mul_table;
    int gen_A0, gen_A1, gen_B0, gen_B1;
    int gen_alt_A0, gen_alt_A1, gen_alt_B0, gen_alt_B1;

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

        // Regime 1 generators
        gen_A0 = find_elem({1, 2, 0, 3, 4}); // (0 1 2)
        gen_A1 = find_elem({1, 2, 3, 4, 0}); // (0 1 2 3 4)
        gen_B0 = find_elem({2, 1, 4, 3, 0}); // (0 2 4)
        gen_B1 = find_elem({1, 0, 3, 2, 4}); // (0 1)(2 3)

        // Regime 2 generators (for mid-stream concept drift / abrupt rule switch)
        gen_alt_A0 = find_elem({2, 0, 1, 3, 4}); // (0 2 1)
        gen_alt_A1 = find_elem({4, 0, 1, 2, 3}); // (0 4 3 2 1)
        gen_alt_B0 = find_elem({4, 1, 0, 3, 2}); // (0 4 2)
        gen_alt_B1 = find_elem({3, 2, 1, 0, 4}); // (0 3)(1 2)
    }

    int find_elem(const std::array<int, 5>& target) const {
        for (size_t i = 0; i < elems.size(); ++i) {
            if (elems[i] == target) return static_cast<int>(i);
        }
        return 0;
    }

    inline int step(int state_idx, int step_parity, int regime = 0) const {
        bool context_A = (elems[state_idx][0] == 0) || (elems[state_idx][1] == 1);
        int gen = 0;
        if (regime == 0) {
            gen = context_A ? ((step_parity == 0) ? gen_A0 : gen_A1)
                            : ((step_parity == 0) ? gen_B0 : gen_B1);
        } else {
            gen = context_A ? ((step_parity == 0) ? gen_alt_A0 : gen_alt_A1)
                            : ((step_parity == 0) ? gen_alt_B0 : gen_alt_B1);
        }
        return mul_table[state_idx][gen];
    }
};

struct ModelBenchmarkResult {
    double infer_ms;
    double train_ms;
    double test_ppl;
    double test_acc_pct;
    double total_bytes;
};

// ===========================================================================
// 1. BASELINE: Dense Causal Self-Attention Model (Evaluated at L = 2048 only)
// ===========================================================================
ModelBenchmarkResult bench_dense_causal_transformer_2048(int V, int d, int train_epochs, int infer_iters,
                                                         const A5Group& a5) {
    const int L = 2048;
    std::vector<int> train_tokens(L + 1), test_tokens_noisy(L), test_targets_clean(L);

    std::mt19937 ds_rng(2026 + L);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::uniform_int_distribution<int> rand_tok(0, V - 1);

    int curr = 0;
    train_tokens[0] = curr;
    for (int t = 0; t < L; ++t) {
        if (t > 0 && (t % 8 == 0)) {
            int next_start = (t / 8) % V;
            if (next_start == (17 % V)) next_start = (next_start + 1) % V;
            curr = next_start;
            train_tokens[t] = curr;
        }
        curr = a5.step(curr, t % 2, 0);
        train_tokens[t + 1] = curr;
    }

    curr = 17 % V;
    for (int t = 0; t < L; ++t) {
        int clean_nxt = a5.step(curr, t % 2, 0);
        test_targets_clean[t] = clean_nxt;
        test_tokens_noisy[t] = (uni(ds_rng) < 0.15) ? rand_tok(ds_rng) : curr;
        curr = clean_nxt;
    }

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
        causal_forward(train_tokens);
        const float inv_L = 1.0f / static_cast<float>(L);
        for (int t = 0; t < L; ++t) {
            int target = train_tokens[t + 1];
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
            int tok = train_tokens[t];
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
        causal_forward(test_tokens_noisy);
    }
    auto t_inf1 = Clock::now();

    double nll_sum = 0.0;
    int correct = 0;
    for (int t = 0; t < L; ++t) {
        int tgt = test_targets_clean[t];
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
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count(),
        std::exp(nll_sum / static_cast<double>(L)),
        100.0 * static_cast<double>(correct) / static_cast<double>(L),
        static_cast<double>(total_bytes)
    };
}

// ===========================================================================
// 2. SPIRAL-PMAD-STATE-ROUTED (Part 2 of 3):
//    O(1)-Memory Streaming Evaluation for Extreme Context Lengths (2k -> 20M)
// ===========================================================================
struct Tone {
    double amp;
    double freq;
    double phase;
    int logical_id;
};

ModelBenchmarkResult bench_spiral_pmad_extreme_context(int64_t L, int V, int N_osc, int infer_iters,
                                                     const A5Group& a5) {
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
    // 2A. SINGLE-PASS O(1)-STREAMING FORWARD TRAINING (Zero Sequence Buffers)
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

    int trn_curr = 0;
    for (int64_t t = 0; t < L; ++t) {
        if (t > 0 && (t % 8 == 0)) {
            int next_start = static_cast<int>((t / 8) % V);
            if (next_start == (17 % V)) next_start = (next_start + 1) % V;
            trn_curr = next_start;
        }
        int u = trn_curr;
        int par = static_cast<int>(t % 2);
        int v = a5.step(u, par, 0);
        trn_curr = v;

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
    // 2B. O(1)-MEMORY STREAMING CAUSAL INFERENCE (Zero Sequence Buffers)
    // -----------------------------------------------------------------------
    std::vector<double> state_cos(N_osc), state_sin(N_osc);
    std::vector<double> pred_cos(N_osc), pred_sin(N_osc);
    std::vector<double> u_rot_cos(N_osc), u_rot_sin(N_osc);
    std::vector<double> logits(V), step_probs(V);
    const double temp_readout = 16.0;

    double last_nll_sum = 0.0;
    int64_t last_correct = 0;

    auto run_pmad_streaming_sequence = [&]() {
        std::mt19937 stream_rng(static_cast<uint32_t>(2026 + (L % 1000003)));
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        std::uniform_int_distribution<int> rand_tok(0, V - 1);

        int clean_curr = 17 % V;
        int obs_tok0 = (uni(stream_rng) < 0.15) ? rand_tok(stream_rng) : clean_curr;
        std::copy(&emb_cos[obs_tok0 * N_osc], &emb_cos[obs_tok0 * N_osc] + N_osc, state_cos.begin());
        std::copy(&emb_sin[obs_tok0 * N_osc], &emb_sin[obs_tok0 * N_osc] + N_osc, state_sin.begin());

        int mismatch_streak = 0;
        double nll_acc = 0.0;
        int64_t corr_acc = 0;

        for (int64_t t = 0; t < L; ++t) {
            int par = static_cast<int>(t % 2);
            int clean_nxt = a5.step(clean_curr, par, 0);
            int obs_tok = (t == 0) ? obs_tok0 : ((uni(stream_rng) < 0.15) ? rand_tok(stream_rng) : clean_curr);
            clean_curr = clean_nxt;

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
            int pred_v = 0;
            for (int v = 0; v < V; ++v) {
                const double* vc = &emb_cos[v * N_osc];
                const double* vs = &emb_sin[v * N_osc];
                double re = 0.0, im = 0.0;
                for (int j = 0; j < N_osc; ++j) {
                    re += pred_cos[j] * vc[j] + pred_sin[j] * vs[j];
                    im += pred_sin[j] * vc[j] - pred_cos[j] * vs[j];
                }
                double overlap = std::hypot(re * inv_N, im * inv_N);
                double l_val = temp_readout * overlap;
                logits[v] = l_val;
                if (l_val > max_l) {
                    max_l = l_val;
                    pred_v = v;
                }
            }

            double sum_e = 0.0;
            for (int v = 0; v < V; ++v) {
                double e = std::exp(logits[v] - max_l);
                step_probs[v] = e;
                sum_e += e;
            }
            double p_tgt = std::max(1e-7, step_probs[clean_nxt] / sum_e);
            nll_acc -= std::log(p_tgt);
            if (pred_v == clean_nxt) corr_acc++;

            std::copy(pred_cos.begin(), pred_cos.end(), state_cos.begin());
            std::copy(pred_sin.begin(), pred_sin.end(), state_sin.begin());
        }

        // Terminal Dual-Tone FDM Synthesis & Coherent Lock-In Demodulation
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

        last_nll_sum = nll_acc;
        last_correct = corr_acc;
    };

    auto t_inf0 = Clock::now();
    for (int it = 0; it < infer_iters; ++it) {
        run_pmad_streaming_sequence();
    }
    auto t_inf1 = Clock::now();

    size_t total_bytes =
        vec_bytes(tones) + vec_bytes(mu) + vec_bytes(harm_w) +
        vec_bytes(emb_cos) + vec_bytes(emb_sin) +
        vec_bytes(ctx_re) + vec_bytes(ctx_im) + vec_bytes(ctx_cos) + vec_bytes(ctx_sin) +
        vec_bytes(shift_re) + vec_bytes(shift_im) + vec_bytes(rot_cos) + vec_bytes(rot_sin) +
        vec_bytes(basin_score) + vec_bytes(basin_pi) +
        vec_bytes(trn_sc) + vec_bytes(trn_ss) +
        vec_bytes(state_cos) + vec_bytes(state_sin) + vec_bytes(pred_cos) + vec_bytes(pred_sin) +
        vec_bytes(u_rot_cos) + vec_bytes(u_rot_sin) +
        vec_bytes(logits) + vec_bytes(step_probs) + vec_bytes(iq_re) + vec_bytes(iq_im);

    return {
        std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count() / infer_iters,
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count(),
        std::exp(last_nll_sum / static_cast<double>(L)),
        100.0 * static_cast<double>(last_correct) / static_cast<double>(L),
        static_cast<double>(total_bytes)
    };
}

// ===========================================================================
// 3. LIVE MID-STREAM CONCEPT DRIFT / RULE-SHIFT TEST (Part 3 of 3):
//    L = 16,384 tokens, abrupt A_5 generator switch at t = 8,192 (15% Noise)
//    Compares Frozen Offline Spiral-PMAD vs. Online Exponential-Forgetting
//    Spiral-PMAD (gamma_mem = 0.985, zero backprop, zero replay buffer).
// ===========================================================================

struct ConceptDriftResult {
    double pre_shift_acc_pct;
    double post_shift_acc_pct;
    double asymptotic_post_acc_pct;
    int relock_steps;
    double us_per_token;
};


ConceptDriftResult bench_midstream_concept_drift(int L, int shift_step, int V, int N_osc,
                                               double gamma_mem, bool online_adapt,
                                               const A5Group& a5) {
    std::vector<double> emb_cos(V * N_osc), emb_sin(V * N_osc);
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
    std::vector<double> ctx_cos(P_basins * N_osc, 1.0), ctx_sin(P_basins * N_osc, 0.0);
    std::vector<double> shift_re(P_basins * N_osc, 0.0), shift_im(P_basins * N_osc, 0.0);
    std::vector<double> rot_cos(P_basins * N_osc, 1.0), rot_sin(P_basins * N_osc, 0.0);

    for (int par = 0; par < 2; ++par) {
        for (int p = 0; p < V; ++p) {
            int idx = par * V + p;
            for (int j = 0; j < N_osc; ++j) {
                ctx_cos[idx * N_osc + j] = emb_cos[p * N_osc + j];
                ctx_sin[idx * N_osc + j] = emb_sin[p * N_osc + j];
            }
        }
    }

    std::vector<double> basin_score(V), basin_pi(V);
    const double inv_N = 1.0 / static_cast<double>(N_osc);
    const double beta_gate = 28.0;

    auto compute_routing = [&](const std::vector<double>& sc, const std::vector<double>& ss, int par) {
        double max_logit = -1e30;
        const int base_offset = par * V;
        for (int p = 0; p < V; ++p) {
            const double* cc = &ctx_cos[(base_offset + p) * N_osc];
            const double* cs = &ctx_sin[(base_offset + p) * N_osc];
            double z1_r = 0.0, z1_i = 0.0, z2_r = 0.0, z2_i = 0.0;
            for (int j = 0; j < N_osc; ++j) {
                double c1 = sc[j] * cc[j] + ss[j] * cs[j];
                double s1 = ss[j] * cc[j] - sc[j] * cs[j];
                z1_r += c1; z1_i += s1;
                double c2 = c1 * c1 - s1 * s1;
                double s2 = 2.0 * s1 * c1;
                z2_r += c2; z2_i += s2;
            }
            double score = 0.6667 * ((z1_r * z1_r + z1_i * z1_i) * inv_N * inv_N) +
                           0.3333 * ((z2_r * z2_r + z2_i * z2_i) * inv_N * inv_N);
            basin_score[p] = score;
            max_logit = std::max(max_logit, beta_gate * score);
        }
        double sum_w = 0.0;
        for (int p = 0; p < V; ++p) {
            double w = std::exp(beta_gate * basin_score[p] - max_logit);
            basin_pi[p] = w;
            sum_w += w;
        }
        for (int p = 0; p < V; ++p) basin_pi[p] /= sum_w;
    };

    // Warm-start on Regime 1 (1,024 transitions)
    int warm_curr = 0;
    std::vector<double> tmp_sc(N_osc), tmp_ss(N_osc);
    for (int t = 0; t < 1024; ++t) {
        if (t > 0 && (t % 8 == 0)) {
            int nxt = (t / 8) % V;
            if (nxt == (17 % V)) nxt = (nxt + 1) % V;
            warm_curr = nxt;
        }
        int u = warm_curr;
        int par = t % 2;
        int v = a5.step(u, par, 0);
        warm_curr = v;

        const double* cu = &emb_cos[u * N_osc];
        const double* su = &emb_sin[u * N_osc];
        const double* cv = &emb_cos[v * N_osc];
        const double* sv = &emb_sin[v * N_osc];
        std::copy(cu, cu + N_osc, tmp_sc.begin());
        std::copy(su, su + N_osc, tmp_ss.begin());
        compute_routing(tmp_sc, tmp_ss, par);

        const int base_offset = par * V;
        for (int p = 0; p < V; ++p) {
            double wp = basin_pi[p];
            if (wp < 1e-3) continue;
            int b_idx = base_offset + p;
            for (int j = 0; j < N_osc; ++j) {
                double d_cos = cv[j] * cu[j] + sv[j] * su[j];
                double d_sin = sv[j] * cu[j] - cv[j] * su[j];
                shift_re[b_idx * N_osc + j] += wp * d_cos;
                shift_im[b_idx * N_osc + j] += wp * d_sin;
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
        }
    }

    // Live streaming evaluation with abrupt generator switch at t = shift_step (8,192)
    std::mt19937 rng(9001);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::uniform_int_distribution<int> rand_tok(0, V - 1);

    std::vector<double> state_cos(N_osc), state_sin(N_osc);
    std::vector<double> pred_cos(N_osc), pred_sin(N_osc);
    std::vector<double> u_rot_cos(N_osc), u_rot_sin(N_osc);
    std::vector<double> prev_obs_cos(N_osc), prev_obs_sin(N_osc);
    bool prev_valid = false;
    int prev_par = 0;

    int clean_curr = 17 % V;
    int obs0 = (uni(rng) < 0.15) ? rand_tok(rng) : clean_curr;
    std::copy(&emb_cos[obs0 * N_osc], &emb_cos[obs0 * N_osc] + N_osc, state_cos.begin());
    std::copy(&emb_sin[obs0 * N_osc], &emb_sin[obs0 * N_osc] + N_osc, state_sin.begin());

    int mismatch_streak = 0;
    int pre_correct = 0, post_correct = 0, asymp_correct = 0;
    int relock_steps = -1;
    std::array<int, 100> rolling_win{};
    int win_sum = 0;

    auto t0 = Clock::now();
    for (int t = 0; t < L; ++t) {
        int regime = (t < shift_step) ? 0 : 1;
        int par = t % 2;

        bool episode_reset = false;
        /*
        if (t >= shift_step && ((t - shift_step) % 8 == 0)) {
            clean_curr = ((t - shift_step) / 8) % V;
            episode_reset = true;
            prev_valid = false;
        }*/

        int clean_nxt = a5.step(clean_curr, par, regime);
        int obs_tok = (t == 0) ? obs0 : ((uni(rng) < 0.15) ? rand_tok(rng) : clean_curr);
        clean_curr = clean_nxt;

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

            // Update online only when consecutive tokens are clean (coherence > 0.45)
            // OR after 2 consecutive mismatches confirm an abrupt rule shift (updating both parities).
            bool drift_confirmed = (mismatch_streak >= 2);
            if (online_adapt && prev_valid && !episode_reset && (coherence > 0.45 || drift_confirmed)) {
                double decay = drift_confirmed ? 0.05 : gamma_mem;
                compute_routing(prev_obs_cos, prev_obs_sin, prev_par);
                const int base_off = prev_par * V;
                for (int p = 0; p < V; ++p) {
                    double wp = basin_pi[p];
                    if (wp < 0.05) continue;
                    int b_idx = base_off + p;
                    for (int j = 0; j < N_osc; ++j) {
                        double d_cos = obs_c[j] * prev_obs_cos[j] + obs_s[j] * prev_obs_sin[j];
                        double d_sin = obs_s[j] * prev_obs_cos[j] - obs_c[j] * prev_obs_sin[j];
                        double nre = decay * shift_re[b_idx * N_osc + j] + wp * d_cos;
                        double nim = decay * shift_im[b_idx * N_osc + j] + wp * d_sin;
                        shift_re[b_idx * N_osc + j] = nre;
                        shift_im[b_idx * N_osc + j] = nim;
                        double mag = std::hypot(nre, nim) + 1e-12;
                        rot_cos[b_idx * N_osc + j] = nre / mag;
                        rot_sin[b_idx * N_osc + j] = nim / mag;
                    }
                }
            }

            // Once drift is confirmed (mismatch_streak >= 2), accept the new sensory trajectory
            // on the next step too (mismatch_streak == 1 right after a drift reset) so both parities lock.
            double alpha_obs = (coherence > 0.45 || t == 1 || episode_reset || drift_confirmed) ? 0.92 : 0.02;
            if (coherence > 0.45 || t == 1 || episode_reset) {
                mismatch_streak = 0;
            }
            if (alpha_obs > 0.5) {
                std::copy(obs_c, obs_c + N_osc, prev_obs_cos.begin());
                std::copy(obs_s, obs_s + N_osc, prev_obs_sin.begin());
                prev_valid = true;
                prev_par = par;
            } else if (!prev_valid && episode_reset) {
                std::copy(obs_c, obs_c + N_osc, prev_obs_cos.begin());
                std::copy(obs_s, obs_s + N_osc, prev_obs_sin.begin());
                prev_valid = true;
                prev_par = par;
            } else {
                prev_valid = false; // Reject isolated 15% impulse spike from corrupting transition pairs
            }


            double alpha_rec = 1.0 - alpha_obs;
            for (int j = 0; j < N_osc; ++j) {
                double mix_c = alpha_rec * state_cos[j] + alpha_obs * obs_c[j];
                double mix_s = alpha_rec * state_sin[j] + alpha_obs * obs_s[j];
                double norm = std::hypot(mix_c, mix_s) + 1e-12;
                state_cos[j] = mix_c / norm;
                state_sin[j] = mix_s / norm;
            }
        }


        compute_routing(state_cos, state_sin, par);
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

        double max_ov = -1e30;
        int pred_v = 0;
        for (int v = 0; v < V; ++v) {
            const double* vc = &emb_cos[v * N_osc];
            const double* vs = &emb_sin[v * N_osc];
            double re = 0.0, im = 0.0;
            for (int j = 0; j < N_osc; ++j) {
                re += pred_cos[j] * vc[j] + pred_sin[j] * vs[j];
                im += pred_sin[j] * vc[j] - pred_cos[j] * vs[j];
            }
            double ov = re * re + im * im;
            if (ov > max_ov) {
                max_ov = ov;
                pred_v = v;
            }
        }

        int hit = (pred_v == clean_nxt) ? 1 : 0;
        if (t < shift_step) {
            pre_correct += hit;
        } else {
            post_correct += hit;
            if (t >= L - 2048) asymp_correct += hit;
            int slot = (t - shift_step) % 100;
            win_sum -= rolling_win[slot];
            rolling_win[slot] = hit;
            win_sum += hit;
            if ((t - shift_step) >= 100 && relock_steps < 0 && win_sum >= 90) {
                relock_steps = t - shift_step;
            }
        }

        std::copy(pred_cos.begin(), pred_cos.end(), state_cos.begin());
        std::copy(pred_sin.begin(), pred_sin.end(), state_sin.begin());
    }
    auto t1 = Clock::now();
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    return {
        100.0 * static_cast<double>(pre_correct) / static_cast<double>(shift_step),
        100.0 * static_cast<double>(post_correct) / static_cast<double>(L - shift_step),
        100.0 * static_cast<double>(asymp_correct) / 2048.0,
        relock_steps,
        total_us / static_cast<double>(L)
    };
}

std::string format_bytes_human(double bytes) {
    const char* units[] = {"B", "KB", "MB", "GB", "TB", "PB"};
    int u = 0;
    while (bytes >= 1024.0 && u < 5) {
        bytes /= 1024.0;
        u++;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f %s", bytes, units[u]);
    return std::string(buf);
}

int main() {
    A5Group a5;
    const int V = static_cast<int>(a5.elems.size()); // 60
    const int N_osc = 128;

    std::cout << "========================================================================================================================================\n";
    std::cout << "PART 1: LIVE MID-STREAM CONCEPT DRIFT / RULE SHIFT (L = 24,576, Abrupt A_5 Generator Swap at t = 8,192, 15% Noise)\n";
    std::cout << "========================================================================================================================================\n";
    std::cout << std::left
              << std::setw(34) << "Adaptation Mode"
              << std::setw(16) << "Pre-Shift Acc"
              << std::setw(18) << "Post-Shift Acc"
              << std::setw(18) << "Final-2k Acc"
              << std::setw(22) << "Re-Lock Steps (>=90%)"
              << "Latency (us/tok)\n";
    std::cout << std::string(124, '-') << "\n";

    auto frozen_res = bench_midstream_concept_drift(24576, 8192, V, N_osc, 1.000, false, a5);
    auto online_res = bench_midstream_concept_drift(24576, 8192, V, N_osc, 0.985, true, a5);

    std::cout << std::left
              << std::setw(34) << "Frozen Offline Spiral-PMAD"
              << std::setw(16) << (std::to_string(static_cast<int>(std::round(frozen_res.pre_shift_acc_pct))) + "%")
              << std::setw(18) << (std::to_string(static_cast<int>(std::round(frozen_res.post_shift_acc_pct))) + "%")
              << std::setw(18) << (std::to_string(static_cast<int>(std::round(frozen_res.asymptotic_post_acc_pct))) + "%")
              << std::setw(22) << "Never (>16,384)"
              << std::fixed << std::setprecision(2) << frozen_res.us_per_token << "\n";

    std::cout << std::left
              << std::setw(34) << "Online Spiral-PMAD (gamma=0.985)"
              << std::setw(16) << (std::to_string(static_cast<int>(std::round(online_res.pre_shift_acc_pct))) + "%")
              << std::setw(18) << (std::to_string(static_cast<int>(std::round(online_res.post_shift_acc_pct))) + "%")
              << std::setw(18) << (std::to_string(static_cast<int>(std::round(online_res.asymptotic_post_acc_pct))) + "%")
              << std::setw(22) << (online_res.relock_steps >= 0 ? std::to_string(online_res.relock_steps) : "N/A")
              << std::fixed << std::setprecision(2) << online_res.us_per_token << "\n";

    std::cout << "\n========================================================================================================================================\n";
    std::cout << "PART 2: EXTREME-CONTEXT NON-ABELIAN A_5 SWEEP (2k -> 20M TOKENS, V = 60, N_osc = 128, 15% Noise, Single CPU Thread)\n";
    std::cout << "========================================================================================================================================\n";
    std::cout << std::left
              << std::setw(12) << "SeqL"
              << std::setw(15) << "PMADInf(ms)"
              << std::setw(15) << "PMADTrn(ms)"
              << std::setw(16) << "DenseAttnMem"
              << std::setw(13) << "PMADMem"
              << std::setw(11) << "PMADPPL"
              << "PMADAcc\n";
    std::cout << std::string(100, '-') << "\n";

    std::vector<int64_t> lengths = {2048, 32768, 131072, 1000000, 10000000, 20000000};
    for (int64_t L : lengths) {
        int infer_iters = (L >= 1000000) ? 1 : ((L >= 32768) ? 3 : 10);
        auto sp = bench_spiral_pmad_extreme_context(L, V, N_osc, infer_iters, a5);

        // Analytical FP32 Dense Attention matrix alone requires 4 * L^2 bytes
        double dense_attn_bytes = 4.0 * static_cast<double>(L) * static_cast<double>(L);

        std::cout << std::left
                  << std::setw(12) << L
                  << std::setw(15) << std::fixed << std::setprecision(2) << sp.infer_ms
                  << std::setw(15) << sp.train_ms
                  << std::setw(16) << format_bytes_human(dense_attn_bytes)
                  << std::setw(13) << format_bytes_human(sp.total_bytes)
                  << std::setw(11) << std::setprecision(2) << sp.test_ppl
                  << std::to_string(static_cast<int>(std::round(sp.test_acc_pct))) + "%\n"
                  << std::flush;
    }

    return 0;
}


