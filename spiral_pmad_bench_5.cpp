// spiral_pmad_bench_5.cpp
// Standalone C++17 benchmark comparing Dense Euclidean Attention (Forward + Backprop/AdamW)
// against Spiral-PMAD with:
//   1. Multi-step Mean-Field Sync + Dual-Tone FDM Coherent Lock-In Inference
//   2. Forward-Only Hebbian Phase-Memory & Amplitude Training (Zero Backprop)
//   3. Autonomous Attractor Recall from Noisy Cue AFTER Removal of Target Drive (O(N) Rank-2 Hebbian Order Parameter)
// Compile: g++ -O3 -march=native -std=c++17 spiral_pmad_bench_5.cpp -o spiral_pmad_bench_5 && ./spiral_pmad_bench_5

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
// 2. SPIRAL-PMAD ENGINE
//    - Dual-tone FDM multiplexing (dominant carrier + 0.02*h1 orthogonal helper tone)
//    - Low-pass RG mode compression (lowpass_filter_waveform)
//    - Multi-step Mean-Field IsPmadFlow basin convergence + Coherent Lock-In Demodulation
//    - Forward-Only Hebbian Phase-Memory Training (theta_mem_i, omega_i, A_m, Omega)
//    - Autonomous Attractor Recall from Noisy Cue (±0.8 rad) with ZERO Target Drive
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
    double order_R;
    double lockin_fid;
    double e_circ;
    double e_auto_recall;
    double amp_err;
    double eff_dim_DA;
    size_t total_bytes;
};

SpiralPmadResult bench_spiral_pmad(int N, int iters) {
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

    std::vector<double> phi(N, 0.0), omega(N), theta_mem(N, 0.0), phi_target(N);
    std::vector<double> amp_target(k_stiff);
    const int sync_substeps = 10;

    for (int i = 0; i < N; ++i) {
        phi_target[i] = 0.8 * std::sin(2.0 * M_PI * i / static_cast<double>(N)) +
                        0.4 * std::cos(4.0 * M_PI * i / static_cast<double>(N));
    }
    for (int m = 0; m < k_stiff; ++m) {
        amp_target[m] = h1 * (1.0 + 0.15 * std::cos(static_cast<double>(m)));
    }

    auto reset_phases = [&]() {
        for (int i = 0; i < N; ++i) {
            phi[i] = (i % 2 ? 0.35 : -0.35);
            omega[i] = 0.01 * std::sin(static_cast<double>(i));
        }
    };

    // -----------------------------------------------------------------------
    // INFERENCE BENCHMARK
    // -----------------------------------------------------------------------
    auto t0 = Clock::now();
    double demod_amp = 0.0;
    double R_final = 0.0;

    for (int it = 0; it < iters; ++it) {
        reset_phases();

        for (int sub = 0; sub < sync_substeps; ++sub) {
            double sc = 0.0, ss = 0.0;
            for (int i = 0; i < N; ++i) {
                sc += std::cos(phi[i]);
                ss += std::sin(phi[i]);
            }
            R_final = std::hypot(sc / N, ss / N);
            double psi = std::atan2(ss / N, sc / N);
            for (int i = 0; i < N; ++i) {
                phi[i] += 0.15 * (omega[i] + 3.0 * R_final * std::sin(psi - phi[i]));
            }
        }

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
    }
    auto t1 = Clock::now();

    // -----------------------------------------------------------------------
    // TRAINING BENCHMARK (Accumulated Across All 20 Iterations):
    //   Learns:
    //     1. Hebbian phase-memory couplings theta_mem_i (for autonomous recall)
    //     2. Oscillator quasienergies omega_i
    //     3. Stiff-mode carrier amplitudes tones[2*m].amp
    //     4. RG scale Omega
    // -----------------------------------------------------------------------
    std::fill(phi.begin(), phi.end(), 0.0);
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

    auto t2 = Clock::now();
    double e_circ = 0.0;
    double amp_err = 0.0;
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

            double circ_sum = 0.0;
            for (int i = 0; i < N; ++i) {
                double phase_err = std::sin(phi_target[i] - phi[i]);
                omega[i] += eta_omega * phase_err + sub_dither;
                phi[i] += dt_train * (0.25 * omega[i] + 1.8 * phase_err);
                // Imprint Hebbian phase-memory register theta_mem_i from locked phase
                theta_mem[i] += eta_mem * std::sin(phi[i] - theta_mem[i]);
                circ_sum += 1.0 - std::cos(phi[i] - phi_target[i]);
            }
            e_circ = circ_sum / static_cast<double>(N);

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
    auto t3 = Clock::now();

    // -----------------------------------------------------------------------
    // AUTONOMOUS ATTRACTOR RECALL TEST (ZERO TARGET DRIVE):
    //   1. Remove phi_target completely from the dynamics.
    //   2. Corrupt initial state with ±0.8 rad (~46 deg) uniform cue noise.
    //   3. Evolve autonomous rank-2 Hebbian Kuramoto flow:
    //        d(phi_i)/dt = (K_heb / N) * sum_j cos(theta_mem_i - theta_mem_j) * sin(phi_j - phi_i)
    //                    = K_heb * Im(Z_heb * exp(-i * (phi_i - theta_mem_i)))
    //      evaluated in exact O(N) time per step!
    // -----------------------------------------------------------------------
    std::mt19937 cue_rng(1337);
    std::uniform_real_distribution<double> cue_noise(-0.8, 0.8);
    for (int i = 0; i < N; ++i) {
        phi[i] = phi_target[i] + cue_noise(cue_rng);
    }

    const int recall_steps = 15;
    const double K_heb = 4.0;
    const double dt_recall = 0.20;
    for (int rstep = 0; rstep < recall_steps; ++rstep) {
        double z_re = 0.0, z_im = 0.0;
        for (int j = 0; j < N; ++j) {
            double rel = phi[j] - theta_mem[j];
            z_re += std::cos(rel);
            z_im += std::sin(rel);
        }
        z_re /= static_cast<double>(N);
        z_im /= static_cast<double>(N);

        for (int i = 0; i < N; ++i) {
            double rel = phi[i] - theta_mem[i];
            // Im((z_re + i z_im) * (cos(rel) - i sin(rel))) = z_im * cos(rel) - z_re * sin(rel)
            double heb_torque = K_heb * (z_im * std::cos(rel) - z_re * std::sin(rel));
            phi[i] += dt_recall * heb_torque;
        }
    }

    // Align global U(1) gauge offset Psi_mem before evaluating autonomous recall error
    double g_re = 0.0, g_im = 0.0;
    for (int i = 0; i < N; ++i) {
        double diff = phi[i] - phi_target[i];
        g_re += std::cos(diff);
        g_im += std::sin(diff);
    }
    double gauge_shift = std::atan2(g_im, g_re);

    double auto_circ_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        auto_circ_sum += 1.0 - std::cos((phi[i] - gauge_shift) - phi_target[i]);
    }
    double e_auto_recall = auto_circ_sum / static_cast<double>(N);

    size_t total_bytes =
        vec_bytes(tones) + vec_bytes(mu) + vec_bytes(phi) + vec_bytes(omega) +
        vec_bytes(theta_mem) + vec_bytes(phi_target) + vec_bytes(amp_target) +
        vec_bytes(iq_re) + vec_bytes(iq_im);

    return {
        std::chrono::duration<double, std::milli>(t1 - t0).count() / iters,
        std::chrono::duration<double, std::milli>(t3 - t2).count() / iters,
        R_final,
        demod_amp / h1,
        e_circ,
        e_auto_recall,
        amp_err,
        compute_DA(Omega_scale),
        total_bytes
    };
}

int main() {
    const int d = 256;
    const int iters = 20;

    std::cout << std::left
              << std::setw(7)  << "N"
              << std::setw(13) << "DenseInf(ms)"
              << std::setw(13) << "PMADInf(ms)"
              << std::setw(10) << "InfSpd"
              << std::setw(13) << "DenseTrn(ms)"
              << std::setw(13) << "PMADTrn(ms)"
              << std::setw(10) << "TrnSpd"
              << std::setw(9)  << "MemRat"
              << std::setw(8)  << "OrderR"
              << std::setw(9)  << "LockFid"
              << std::setw(11) << "E_circ"
              << std::setw(11) << "AutoRec"
              << std::setw(11) << "AmpErr"
              << "D_A\n";
    std::cout << std::string(148, '-') << "\n";

    for (int N : {128, 512, 1024, 2048}) {
        auto dn = bench_dense_transformer(N, d, iters);
        auto sp = bench_spiral_pmad(N, iters);

        double mem_ratio = static_cast<double>(dn.total_bytes) / static_cast<double>(sp.total_bytes);

        std::cout << std::left
                  << std::setw(7)  << N
                  << std::setw(13) << std::fixed << std::setprecision(3) << dn.infer_ms
                  << std::setw(13) << sp.infer_ms
                  << std::setw(10) << (std::to_string(static_cast<int>(dn.infer_ms / sp.infer_ms)) + "x")
                  << std::setw(13) << dn.train_ms
                  << std::setw(13) << sp.train_ms
                  << std::setw(10) << (std::to_string(static_cast<int>(dn.train_ms / sp.train_ms)) + "x")
                  << std::setw(9)  << (std::to_string(static_cast<int>(mem_ratio)) + "x")
                  << std::setw(8)  << std::setprecision(4) << sp.order_R
                  << std::setw(9)  << sp.lockin_fid
                  << std::setw(11) << std::scientific << std::setprecision(2) << sp.e_circ
                  << std::setw(11) << sp.e_auto_recall
                  << std::setw(11) << sp.amp_err
                  << std::fixed << std::setprecision(2) << sp.eff_dim_DA << "\n";
    }
    return 0;
}
