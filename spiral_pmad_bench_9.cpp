// spiral_pmad_bench_9.cpp
// Standalone C++17 benchmark comparing Dense Euclidean Attention (Forward + Backprop/AdamW)
// against Spiral-PMAD with RG-Scaled Multi-Harmonic Associative Phase Memory:
//   1. Adaptive Harmonic Order H = clamp(floor(D_A(Omega) / 10), 1, H_max)
//      evaluated via zero-trig complex phasor recurrence exp(i*h*dphi) = exp(i*(h-1)*dphi)*exp(i*dphi)
//   2. End-to-End Timed Inference: Noisy Cue -> Multi-Harmonic O(H*P*N) Attractor Recall
//      -> Dual-Tone FDM Waveform Synthesis -> Coherent Lock-In Demodulation
//   3. Forward-Only Multi-Pattern Hebbian Phase-Memory & Amplitude Training
//   4. Table 1: Sequence-Length Scaling Benchmark (N in {128, 512, 1024, 2048}, P = 32 correlated attractors)
//   5. Table 2: Associative Capacity Sweep (P in {4, 8, 16, 32, 64, 128} at N = 2048)
// Compile: g++ -O3 -march=native -std=c++17 spiral_pmad_bench_9.cpp -o spiral_pmad_bench_9 && ./spiral_pmad_bench_9

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

template <typename T>
size_t vec_bytes(const std::vector<T>& v) {
    return v.capacity() * sizeof(T);
}

struct DenseResult {
    double infer_ms;
    double train_ms;
    size_t total_bytes;
};

// ===========================================================================
// 1. BASELINE: Dense Euclidean Attention + Projections (Inference & Backprop+AdamW)
// ===========================================================================
DenseResult bench_dense_transformer(int N, int d, int iters) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.1f);

    std::vector<float> X(N * d), Wq(d * d), Wk(d * d), Wv(d * d), Wo(d * d);
    for (auto& v : X) v = dist(rng);
    for (auto& v : Wq) v = dist(rng);
    for (auto& v : Wk) v = dist(rng);
    for (auto& v : Wv) v = dist(rng);
    for (auto& v : Wo) v = dist(rng);

    std::vector<float> Q(N * d), K(N * d), V(N * d), Ctx(N * d), Attn(N * N), Out(N * d);

    std::vector<float> dOut(N * d, 0.01f), dCtx(N * d), dQ(N * d), dK(N * d), dV(N * d), dAttn(N * N);
    std::vector<float> dWq(d * d), dWk(d * d), dWv(d * d), dWo(d * d);
    std::vector<float> mWq(d * d, 0.0f), vWq(d * d, 0.0f);
    std::vector<float> mWk(d * d, 0.0f), vWk(d * d, 0.0f);
    std::vector<float> mWv(d * d, 0.0f), vWv(d * d, 0.0f);
    std::vector<float> mWo(d * d, 0.0f), vWo(d * d, 0.0f);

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

    auto forward_pass = [&]() {
        matmul(X.data(), Wq.data(), Q.data(), N, d, d);
        matmul(X.data(), Wk.data(), K.data(), N, d, d);
        matmul(X.data(), Wv.data(), V.data(), N, d, d);

        for (int i = 0; i < N; ++i) {
            float max_val = -1e30f;
            for (int j = 0; j < N; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < d; ++k) dot += Q[i * d + k] * K[j * d + k];
                dot *= inv_sqrt_d;
                Attn[i * N + j] = dot;
                max_val = std::max(max_val, dot);
            }
            float sum_exp = 0.0f;
            for (int j = 0; j < N; ++j) {
                float e = std::exp(Attn[i * N + j] - max_val);
                Attn[i * N + j] = e;
                sum_exp += e;
            }
            for (int j = 0; j < N; ++j) Attn[i * N + j] /= sum_exp;
        }

        matmul(Attn.data(), V.data(), Ctx.data(), N, N, d);
        matmul(Ctx.data(), Wo.data(), Out.data(), N, d, d);
    };

    auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        forward_pass();
    }
    auto t1 = Clock::now();
    double infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    auto adamw_step = [](std::vector<float>& W, const std::vector<float>& dW,
                         std::vector<float>& m, std::vector<float>& v, float lr = 1e-3f) {
        for (size_t i = 0; i < W.size(); ++i) {
            float g = dW[i];
            m[i] = 0.9f * m[i] + 0.1f * g;
            v[i] = 0.999f * v[i] + 0.001f * g * g;
            W[i] -= lr * m[i] / (std::sqrt(v[i]) + 1e-8f);
        }
    };

    auto t2 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        forward_pass();

        matmul_AtB(Ctx.data(), dOut.data(), dWo.data(), d, N, d);
        matmul_ABt(dOut.data(), Wo.data(), dCtx.data(), N, d, d);

        matmul_AtB(Attn.data(), dCtx.data(), dV.data(), N, N, d);
        matmul_ABt(dCtx.data(), V.data(), dAttn.data(), N, d, N);

        for (int i = 0; i < N; ++i) {
            float row_dot = 0.0f;
            for (int j = 0; j < N; ++j) row_dot += Attn[i * N + j] * dAttn[i * N + j];
            for (int j = 0; j < N; ++j) {
                dAttn[i * N + j] = Attn[i * N + j] * (dAttn[i * N + j] - row_dot) * inv_sqrt_d;
            }
        }

        matmul(dAttn.data(), K.data(), dQ.data(), N, N, d);
        matmul_AtB(dAttn.data(), Q.data(), dK.data(), N, N, d);

        matmul_AtB(X.data(), dQ.data(), dWq.data(), d, N, d);
        matmul_AtB(X.data(), dK.data(), dWk.data(), d, N, d);
        matmul_AtB(X.data(), dV.data(), dWv.data(), d, N, d);

        adamw_step(Wq, dWq, mWq, vWq);
        adamw_step(Wk, dWk, mWk, vWk);
        adamw_step(Wv, dWv, mWv, vWv);
        adamw_step(Wo, dWo, mWo, vWo);
    }
    auto t3 = Clock::now();
    double train_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;

    size_t total_bytes =
        vec_bytes(X) + vec_bytes(Wq) + vec_bytes(Wk) + vec_bytes(Wv) + vec_bytes(Wo) +
        vec_bytes(Q) + vec_bytes(K) + vec_bytes(V) + vec_bytes(Ctx) + vec_bytes(Attn) + vec_bytes(Out) +
        vec_bytes(dOut) + vec_bytes(dCtx) + vec_bytes(dQ) + vec_bytes(dK) + vec_bytes(dV) + vec_bytes(dAttn) +
        vec_bytes(dWq) + vec_bytes(dWk) + vec_bytes(dWv) + vec_bytes(dWo) +
        vec_bytes(mWq) + vec_bytes(vWq) + vec_bytes(mWk) + vec_bytes(vWk) +
        vec_bytes(mWv) + vec_bytes(vWv) + vec_bytes(mWo) + vec_bytes(vWo);

    return {infer_ms, train_ms, total_bytes};
}

// ===========================================================================
// 2. SPIRAL-PMAD ENGINE (v9: RG-Scaled Multi-Harmonic Attractor Memory)
//    - Active harmonic count H = clamp(floor(D_A(Omega) / 10), 1, 8)
//    - Evaluates multi-harmonic order parameters Z_{mem, h}^{(p)} via complex
//      phasor recurrence exp(i*h*rel) = exp(i*(h-1)*rel) * exp(i*rel) (zero extra trig!)
//    - Sharper annealed selectivity (beta_start = 24.0, growth = 1.22) breaks
//      near-degenerate basin collisions across correlated patterns
// ===========================================================================
struct Tone {
    double amp;
    double freq;
    double phase;
    int logical_id;
};

struct SpiralPmadResult {
    double infer_ms;
    double train_ms;
    double winner_coh;          // Mean final order parameter |Z_win| of recalled attractor
    double lockin_fid;          // Coherent lock-in demodulation fidelity
    double e_auto_recall_mean;  // Mean circular recall error across all P patterns
    double e_auto_recall_worst; // Worst-case circular recall error across all P patterns
    double crosstalk_sep;       // Minimum coherence margin |Z_win| - |Z_2nd| across all P patterns
    double amp_err;
    double eff_dim_DA;
    int active_harmonics_H;     // H = clamp(floor(D_A / 10), 1, 8)
    size_t total_bytes;
};

SpiralPmadResult bench_spiral_pmad(int N, int P, int iters) {
    const double h1 = 2.5 / 4.4;
    const double freq_base = 1000.0;
    const double freq_spacing = 50.0;
    const double lowpass_cutoff = 0.85;
    const double T = 1.0 / freq_spacing;

    const int k_stiff = static_cast<int>(std::ceil(std::log2(static_cast<double>(N)))) + 2;

    std::vector<Tone> tones;
    tones.reserve(2 * N);
    std::vector<double> mu(N);
    double max_freq = 0.0;

    for (int qid = 0; qid < N; ++qid) {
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

    std::vector<double> phi(N, 0.0), omega(N);
    std::vector<double> theta_mem(P * N, 0.0);
    std::vector<double> mem_cos(P * N, 1.0);
    std::vector<double> mem_sin(P * N, 0.0);
    std::vector<double> phi_targets(P * N, 0.0);
    std::vector<double> amp_target(k_stiff);

    // Generate P correlated, non-orthogonal multi-harmonic phase patterns on T^N
    std::mt19937 pat_rng(4242);
    std::uniform_real_distribution<double> rand_phase(-M_PI, M_PI);
    std::uniform_real_distribution<double> rand_freq(1.0, 16.0);

    for (int p = 0; p < P; ++p) {
        double f1 = rand_freq(pat_rng);
        double f2 = rand_freq(pat_rng);
        double f3 = rand_freq(pat_rng);
        double p1 = rand_phase(pat_rng);
        double p2 = rand_phase(pat_rng);
        double p3 = rand_phase(pat_rng);
        for (int i = 0; i < N; ++i) {
            double u = 2.0 * M_PI * i / static_cast<double>(N);
            // Shared 0.35 * sin(u) background correlation + multi-harmonic structure
            phi_targets[p * N + i] = 0.35 * std::sin(u) +
                                     0.65 * std::sin(std::round(f1) * u + p1) +
                                     0.45 * std::cos(std::round(f2) * u + p2) +
                                     0.25 * std::sin(std::round(f3) * u + p3);
        }
    }

    for (int m = 0; m < k_stiff; ++m) {
        amp_target[m] = h1 * (1.0 + 0.15 * std::cos(static_cast<double>(m)));
    }

    // -----------------------------------------------------------------------
    // 2A. TRAINING BENCHMARK (Forward-Only Multi-Pattern Phase-Memory Imprinting)
    // -----------------------------------------------------------------------
    std::fill(omega.begin(), omega.end(), 0.0);
    std::fill(theta_mem.begin(), theta_mem.end(), 0.0);
    double Omega_scale = 0.5;
    const double eta_omega = 0.35;
    const double eta_mem = 0.35;
    const double eta_amp = 0.15;
    const double eta_scale = 0.05;
    const double dt_train = 0.25;
    const int num_subharmonics = 5;

    auto compute_DA = [&](double Om) {
        double da = 0.0;
        for (int i = 0; i < N; ++i) {
            double m2 = mu[i] * mu[i];
            da += m2 / (m2 + Om * Om);
        }
        return da;
    };

    auto t_trn0 = Clock::now();
    double amp_err = 0.0;

    for (int p = 0; p < P; ++p) {
        std::fill(phi.begin(), phi.end(), 0.0);
        const double* target_p = &phi_targets[p * N];
        double* mem_p = &theta_mem[p * N];

        for (int it = 0; it < iters; ++it) {
            for (int step = 0; step < k_stiff; ++step) {
                int global_step = it * k_stiff + step;
                double i_drv = 0.0, q_drv = 0.0;
                const double omega_base = 2.0 * M_PI / T;
                for (int n = 0; n <= num_subharmonics; ++n) {
                    double factor = std::pow(2.0, n);
                    double arg = global_step * (omega_base / factor);
                    i_drv += (1.0 / factor) * std::sin(arg);
                    q_drv += (1.0 / factor) * std::cos(arg);
                }
                double sub_dither = 1e-4 * (i_drv + q_drv) * std::exp(-0.2 * global_step);

                for (int i = 0; i < N; ++i) {
                    double phase_err = std::sin(target_p[i] - phi[i]);
                    omega[i] += eta_omega * phase_err + sub_dither;
                    phi[i] += dt_train * (0.25 * omega[i] + 1.8 * phase_err);
                    mem_p[i] += eta_mem * std::sin(phi[i] - mem_p[i]);
                }

                if (p == 0) {
                    double amp_sq_sum = 0.0;
                    for (int m = 0; m < k_stiff; ++m) {
                        double diff = amp_target[m] - tones[2 * m].amp;
                        tones[2 * m].amp += eta_amp * diff;
                        double post_diff = amp_target[m] - tones[2 * m].amp;
                        amp_sq_sum += post_diff * post_diff;
                    }
                    amp_err = std::sqrt(amp_sq_sum / static_cast<double>(k_stiff));

                    double dA_curr = compute_DA(Omega_scale);
                    double dA_next = compute_DA(Omega_scale + 1.0);
                    double gradE = (dA_curr - dA_next) + 1.0 + 1e-3 * (i_drv + q_drv);
                    Omega_scale = std::max(0.05, Omega_scale - eta_scale * gradE);
                }
            }
        }

        double* c_p = &mem_cos[p * N];
        double* s_p = &mem_sin[p * N];
        for (int i = 0; i < N; ++i) {
            c_p[i] = std::cos(mem_p[i]);
            s_p[i] = std::sin(mem_p[i]);
        }
    }
    auto t_trn1 = Clock::now();

    // -----------------------------------------------------------------------
    // 2B. RG-SCALED MULTI-HARMONIC END-TO-END INFERENCE BENCHMARK:
    //     Active harmonic order H = clamp(floor(D_A(Omega) / 10), 1, 8)
    //     Uses complex phasor recurrence exp(i*h*rel) = exp(i*(h-1)*rel) * exp(i*rel)
    //     for zero-trig multi-harmonic angular sharpening!
    // -----------------------------------------------------------------------
    const double final_DA = compute_DA(Omega_scale);
    const int H_harm = std::max(1, std::min(8, static_cast<int>(std::floor(final_DA / 10.0))));

    // Precompute harmonic attenuation weights w_h = 1 / h and normalization sum
    std::vector<double> harm_w(H_harm);
    double harm_norm = 0.0;
    for (int h = 0; h < H_harm; ++h) {
        harm_w[h] = 1.0 / static_cast<double>(h + 1);
        harm_norm += harm_w[h];
    }
    for (int h = 0; h < H_harm; ++h) {
        harm_w[h] /= harm_norm; // Normalized so effective K_heb remains scale-consistent across H
    }

    std::mt19937 cue_rng(1337);
    std::uniform_real_distribution<double> cue_noise(-0.65, 0.65);

    std::vector<double> noisy_cues(P * N);
    for (int p = 0; p < P; ++p) {
        for (int i = 0; i < N; ++i) {
            noisy_cues[p * N + i] = phi_targets[p * N + i] + cue_noise(cue_rng);
        }
    }

    const int recall_steps = 16;
    const double K_heb = 4.6;
    const double dt_recall = 0.20;
    const double beta_start = 24.0;  // Sharper initial basin discrimination prevents twin collisions
    const double beta_growth = 1.22; // Rapid annealing into pure winner-take-all attractor

    std::vector<double> phi_cos(N), phi_sin(N);
    // Flattened multi-harmonic order parameters: [P * H_harm]
    std::vector<double> z_re(P * H_harm), z_im(P * H_harm);
    std::vector<double> z_score(P), weights(P);

    double demod_amp = 0.0;
    double mean_winner_coh = 0.0;
    double mean_auto_recall = 0.0;
    double worst_auto_recall = 0.0;
    double min_crosstalk_sep = 1e9;

    const int total_infer_runs = P * iters;
    auto t_inf0 = Clock::now();

    for (int run = 0; run < total_infer_runs; ++run) {
        int target_p = run % P;
        const double* cue_ptr = &noisy_cues[target_p * N];
        std::copy(cue_ptr, cue_ptr + N, phi.begin());

        // Step 1: RG-Scaled Multi-Harmonic O(H * P * N) Attractor Recall
        double beta = beta_start;
        for (int rstep = 0; rstep < recall_steps; ++rstep) {
            for (int j = 0; j < N; ++j) {
                phi_cos[j] = std::cos(phi[j]);
                phi_sin[j] = std::sin(phi[j]);
            }

            double max_logit = -1e30;
            for (int p = 0; p < P; ++p) {
                const double* c_p = &mem_cos[p * N];
                const double* s_p = &mem_sin[p * N];
                double* zr_p = &z_re[p * H_harm];
                double* zi_p = &z_im[p * H_harm];

                for (int h = 0; h < H_harm; ++h) {
                    zr_p[h] = 0.0;
                    zi_p[h] = 0.0;
                }

                // Zero-trig complex phasor recurrence across harmonics h = 1..H_harm
                for (int j = 0; j < N; ++j) {
                    double c1 = phi_cos[j] * c_p[j] + phi_sin[j] * s_p[j];
                    double s1 = phi_sin[j] * c_p[j] - phi_cos[j] * s_p[j];
                    double ch = c1;
                    double sh = s1;
                    zr_p[0] += ch;
                    zi_p[0] += sh;
                    for (int h = 1; h < H_harm; ++h) {
                        double next_c = ch * c1 - sh * s1;
                        double next_s = sh * c1 + ch * s1;
                        ch = next_c;
                        sh = next_s;
                        zr_p[h] += ch;
                        zi_p[h] += sh;
                    }
                }

                double score = 0.0;
                const double inv_N = 1.0 / static_cast<double>(N);
                for (int h = 0; h < H_harm; ++h) {
                    zr_p[h] *= inv_N;
                    zi_p[h] *= inv_N;
                    double mag2 = zr_p[h] * zr_p[h] + zi_p[h] * zi_p[h];
                    score += harm_w[h] * mag2;
                }
                z_score[p] = score;
                max_logit = std::max(max_logit, beta * score);
            }

            double sum_w = 0.0;
            for (int p = 0; p < P; ++p) {
                weights[p] = std::exp(beta * z_score[p] - max_logit);
                sum_w += weights[p];
            }
            for (int p = 0; p < P; ++p) {
                weights[p] /= sum_w;
            }

            // Multi-harmonic phasor torque update
            for (int i = 0; i < N; ++i) {
                double pc = phi_cos[i];
                double ps = phi_sin[i];
                double total_torque = 0.0;
                for (int p = 0; p < P; ++p) {
                    double wp = weights[p];
                    if (wp < 1e-8) continue;
                    const double* zr_p = &z_re[p * H_harm];
                    const double* zi_p = &z_im[p * H_harm];

                    double c1 = pc * mem_cos[p * N + i] + ps * mem_sin[p * N + i];
                    double s1 = ps * mem_cos[p * N + i] - pc * mem_sin[p * N + i];
                    double ch = c1;
                    double sh = s1;

                    double torque_p = harm_w[0] * (zi_p[0] * ch - zr_p[0] * sh);
                    for (int h = 1; h < H_harm; ++h) {
                        double next_c = ch * c1 - sh * s1;
                        double next_s = sh * c1 + ch * s1;
                        ch = next_c;
                        sh = next_s;
                        torque_p += harm_w[h] * (zi_p[h] * ch - zr_p[h] * sh);
                    }
                    total_torque += wp * torque_p;
                }
                phi[i] += dt_recall * K_heb * total_torque;
            }
            beta *= beta_growth;
        }

        // Step 2: Dual-Tone FDM Waveform Synthesis over active modes
        std::fill(iq_re.begin(), iq_re.end(), 0.0);
        std::fill(iq_im.begin(), iq_im.end(), 0.0);
        for (int s = 0; s < n_samples; ++s) {
            double t = s * dt_sample;
            for (int idx = 0; idx < 2 * k_stiff; ++idx) {
                const auto& tn = tones[idx];
                double arg = 2.0 * M_PI * tn.freq * t + tn.phase + phi[tn.logical_id];
                iq_re[s] += tn.amp * std::cos(arg);
                iq_im[s] += tn.amp * std::sin(arg);
            }
        }

        // Step 3: Coherent Lock-In Demodulation readout
        double acc_re = 0.0, acc_im = 0.0;
        double f0 = tones[0].freq;
        for (int s = 0; s < n_samples; ++s) {
            double angle = 2.0 * M_PI * f0 * (s * dt_sample);
            double lo_re = std::cos(angle);
            double lo_im = -std::sin(angle);
            acc_re += iq_re[s] * lo_re - iq_im[s] * lo_im;
            acc_im += iq_re[s] * lo_im + iq_im[s] * lo_re;
        }
        demod_amp = (1.0 / n_samples) * std::hypot(acc_re, acc_im);

        // Evaluate recall fidelity & crosstalk separation on final pass over all P patterns
        if (run >= total_infer_runs - P) {
            double win_coh = 0.0;
            double runner_up_coh = 0.0;
            for (int p = 0; p < P; ++p) {
                double re = 0.0, im = 0.0;
                const double* mem_p = &theta_mem[p * N];
                for (int j = 0; j < N; ++j) {
                    double rel = phi[j] - mem_p[j];
                    re += std::cos(rel);
                    im += std::sin(rel);
                }
                double mag = std::hypot(re / N, im / N);
                if (p == target_p) win_coh = mag;
                else runner_up_coh = std::max(runner_up_coh, mag);
            }
            mean_winner_coh += win_coh / static_cast<double>(P);
            min_crosstalk_sep = std::min(min_crosstalk_sep, win_coh - runner_up_coh);

            double g_re = 0.0, g_im = 0.0;
            const double* target_ptr = &phi_targets[target_p * N];
            for (int i = 0; i < N; ++i) {
                double diff = phi[i] - target_ptr[i];
                g_re += std::cos(diff);
                g_im += std::sin(diff);
            }
            double gauge_shift = std::atan2(g_im, g_re);

            double auto_circ_sum = 0.0;
            for (int i = 0; i < N; ++i) {
                auto_circ_sum += 1.0 - std::cos((phi[i] - gauge_shift) - target_ptr[i]);
            }
            double err_p = auto_circ_sum / static_cast<double>(N);
            mean_auto_recall += err_p / static_cast<double>(P);
            worst_auto_recall = std::max(worst_auto_recall, err_p);
        }
    }
    auto t_inf1 = Clock::now();

    size_t total_bytes =
        vec_bytes(tones) + vec_bytes(mu) + vec_bytes(phi) + vec_bytes(omega) +
        vec_bytes(theta_mem) + vec_bytes(mem_cos) + vec_bytes(mem_sin) +
        vec_bytes(phi_targets) + vec_bytes(amp_target) +
        vec_bytes(iq_re) + vec_bytes(iq_im) + vec_bytes(phi_cos) + vec_bytes(phi_sin) +
        vec_bytes(z_re) + vec_bytes(z_im) + vec_bytes(z_score) + vec_bytes(weights);

    return {
        std::chrono::duration<double, std::milli>(t_inf1 - t_inf0).count() / total_infer_runs,
        std::chrono::duration<double, std::milli>(t_trn1 - t_trn0).count() / total_infer_runs,
        mean_winner_coh,
        demod_amp / tones[0].amp,
        mean_auto_recall,
        worst_auto_recall,
        min_crosstalk_sep,
        amp_err,
        final_DA,
        H_harm,
        total_bytes
    };
}

int main() {
    const int d = 256;
    const int P_main = 32;
    const int iters = 20;

    std::cout << "========================================================================================================================================================\n";
    std::cout << "TABLE 1: End-to-End RG-Scaled Multi-Harmonic Spiral-PMAD vs. Dense Attention (P = " << P_main << " correlated attractors, H = floor(D_A / 10))\n";
    std::cout << "========================================================================================================================================================\n";
    std::cout << std::left
              << std::setw(7)  << "N"
              << std::setw(12) << "DenseInf"
              << std::setw(12) << "PMADInf"
              << std::setw(9)  << "InfSpd"
              << std::setw(12) << "DenseTrn"
              << std::setw(12) << "PMADTrn"
              << std::setw(9)  << "TrnSpd"
              << std::setw(8)  << "MemRat"
              << std::setw(8)  << "WinCoh"
              << std::setw(8)  << "LockFid"
              << std::setw(11) << "MeanRec"
              << std::setw(11) << "WorstRec"
              << std::setw(10) << "XtalkSep"
              << std::setw(8)  << "D_A"
              << "H\n";
    std::cout << std::string(148, '-') << "\n";

    for (int N : {128, 512, 1024, 2048}) {
        auto dn = bench_dense_transformer(N, d, iters);
        auto sp = bench_spiral_pmad(N, P_main, iters);

        double mem_ratio = static_cast<double>(dn.total_bytes) / static_cast<double>(sp.total_bytes);

        std::cout << std::left
                  << std::setw(7)  << N
                  << std::setw(12) << std::fixed << std::setprecision(3) << dn.infer_ms
                  << std::setw(12) << sp.infer_ms
                  << std::setw(9)  << (std::to_string(static_cast<int>(dn.infer_ms / sp.infer_ms)) + "x")
                  << std::setw(12) << dn.train_ms
                  << std::setw(12) << sp.train_ms
                  << std::setw(9)  << (std::to_string(static_cast<int>(dn.train_ms / sp.train_ms)) + "x")
                  << std::setw(8)  << (std::to_string(static_cast<int>(mem_ratio)) + "x")
                  << std::setw(8)  << std::setprecision(4) << sp.winner_coh
                  << std::setw(8)  << sp.lockin_fid
                  << std::setw(11) << std::scientific << std::setprecision(2) << sp.e_auto_recall_mean
                  << std::setw(11) << sp.e_auto_recall_worst
                  << std::setw(10) << std::fixed << std::setprecision(4) << sp.crosstalk_sep
                  << std::setw(8)  << std::fixed << std::setprecision(2) << sp.eff_dim_DA
                  << sp.active_harmonics_H << "\n";
    }

    std::cout << "\n========================================================================================================\n";
    std::cout << "TABLE 2: Associative Memory Capacity Sweep at N = 2048 (Correlated Patterns, H = floor(D_A / 10))\n";
    std::cout << "========================================================================================================\n";
    std::cout << std::left
              << std::setw(7)  << "P"
              << std::setw(10) << "Load(P/N)"
              << std::setw(13) << "PMADInf(ms)"
              << std::setw(13) << "PMADTrn(ms)"
              << std::setw(9)  << "WinCoh"
              << std::setw(12) << "MeanRec"
              << std::setw(12) << "WorstRec"
              << std::setw(11) << "XtalkSep"
              << "H\n";
    std::cout << std::string(100, '-') << "\n";

    const int N_sweep = 2048;
    for (int P_val : {4, 8, 16, 32, 64, 128}) {
        auto sp = bench_spiral_pmad(N_sweep, P_val, iters);
        std::cout << std::left
                  << std::setw(7)  << P_val
                  << std::setw(10) << std::fixed << std::setprecision(4) << (static_cast<double>(P_val) / N_sweep)
                  << std::setw(13) << std::setprecision(3) << sp.infer_ms
                  << std::setw(13) << sp.train_ms
                  << std::setw(9)  << std::setprecision(4) << sp.winner_coh
                  << std::setw(12) << std::scientific << std::setprecision(2) << sp.e_auto_recall_mean
                  << std::setw(12) << sp.e_auto_recall_worst
                  << std::setw(11) << std::fixed << std::setprecision(4) << sp.crosstalk_sep
                  << sp.active_harmonics_H << "\n";
    }

    return 0;
}
