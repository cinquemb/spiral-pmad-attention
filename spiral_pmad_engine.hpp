// spiral_pmad_engine.hpp
// Reusable C++17 header extracted from spiral_pmad_bench_19_pmad_only.cpp
// Supports loading/saving .pmad binary cartridges, online continual ingestion,
// and stateful causal next-token probability scoring.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <numeric>

namespace pmad {

struct Quat {
    double w, x, y, z;
};

inline Quat q_mul(const Quat& a, const Quat& b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

inline Quat q_conj(const Quat& a) {
    return {a.w, -a.x, -a.y, -a.z};
}

inline Quat q_norm(const Quat& a) {
    double inv_n = 1.0 / (std::sqrt(a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z) + 1e-12);
    return {a.w * inv_n, a.x * inv_n, a.y * inv_n, a.z * inv_n};
}

inline Quat q_slerp_lin(const Quat& a, const Quat& b, double alpha) {
    double dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    double sgn = (dot < 0.0) ? -1.0 : 1.0;
    return q_norm({
        (1.0 - alpha) * a.w + alpha * sgn * b.w,
        (1.0 - alpha) * a.x + alpha * sgn * b.x,
        (1.0 - alpha) * a.y + alpha * sgn * b.y,
        (1.0 - alpha) * a.z + alpha * sgn * b.z
    });
}

struct Quat16 {
    int16_t w, x, y, z;
};

inline Quat16 q_to_16(const Quat& q) {
    auto clamp16 = [](double v) -> int16_t {
        double scaled = std::round(std::max(-1.0, std::min(1.0, v)) * 32767.0);
        return static_cast<int16_t>(scaled);
    };
    return {clamp16(q.w), clamp16(q.x), clamp16(q.y), clamp16(q.z)};
}

inline Quat q_from_16(const Quat16& q) {
    constexpr double inv_32767 = 1.0 / 32767.0;
    return {q.w * inv_32767, q.x * inv_32767, q.y * inv_32767, q.z * inv_32767};
}


template <typename T>
inline void write_vec(std::ofstream& out, const std::vector<T>& v) {
    uint64_t n = static_cast<uint64_t>(v.size());
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
}

template <typename T>
inline bool read_vec(std::ifstream& in, std::vector<T>& v) {
    uint64_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), sizeof(n))) return false;
    v.resize(static_cast<size_t>(n));
    if (n > 0 && !in.read(reinterpret_cast<char*>(v.data()), n * sizeof(T))) return false;
    return true;
}

// Per-session causal inference state (fast/slow SU(2) oscillators, LIFO stack, episodic & induction rings)
struct SessionState {
    int t = 0;
    int N_spin = 32;
    int stack_depth = 0;
    double phi_depth = 0.0;   // bench_14 continuous phase-winding stack coordinate
    double prev_align = 1.0;  // bench_13 sensory alignment C_{t-1} for drift detection
    double mean_align = 0.0;

    std::vector<Quat> stack_spin;
    std::array<int, 18> stack_opener{};
    std::vector<Quat> fast_q;
    std::vector<Quat> slow_q;
    std::vector<Quat> composite_q;
    std::vector<Quat> pred_sb_q;
    std::vector<Quat> pred_moe_sb_q;
    std::vector<Quat> pred_skip_sb_q;
    std::array<int, 16> hist{};

    static constexpr int EP_WIN = 64;
    std::array<int, 64> ep_ring{};

    static constexpr int IND_WIN = 1024;
    std::vector<int> ind_tok_ring;
    std::vector<Quat> ctx_ring;

    static constexpr int FAST_BASINS = 262144;
    std::vector<int> fast_top1_tok;
    std::vector<uint16_t> fast_top1_cnt;
    std::vector<uint16_t> fast_tot_cnt;

    void reset(int n_spin) {
        t = 0;
        N_spin = n_spin;
        stack_depth = 0;
        phi_depth = 0.0; 
        prev_align = 1.0;
        stack_spin.assign(18 * N_spin, {1.0, 0.0, 0.0, 0.0});
        stack_opener.fill(0);
        fast_q.assign(N_spin, {1.0, 0.0, 0.0, 0.0});
        slow_q.assign(N_spin, {1.0, 0.0, 0.0, 0.0});
        composite_q.assign(N_spin, {1.0, 0.0, 0.0, 0.0});
        pred_sb_q.assign(N_spin, {1.0, 0.0, 0.0, 0.0});
        pred_moe_sb_q.assign(N_spin, {1.0, 0.0, 0.0, 0.0});
        pred_skip_sb_q.assign(N_spin, {1.0, 0.0, 0.0, 0.0});
        hist.fill(0);
        ep_ring.fill(-1);
        ind_tok_ring.assign(IND_WIN, -1);
        ctx_ring.assign(IND_WIN * N_spin, {1.0, 0.0, 0.0, 0.0});
        fast_top1_tok.assign(FAST_BASINS, -1);
        fast_top1_cnt.assign(FAST_BASINS, 0);
        fast_tot_cnt.assign(FAST_BASINS, 0);
    }

    void record_fast_basin(int b_idx, int tok) {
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
    }
};

struct PMADCartridge {
    std::string name;
    int V = 0;
    int N_osc = 128;
    int N_spin = 32;
    int K_top = 512;
    static constexpr int N_EXP = 8;
    static constexpr int K_CLASS_REP = 32;
    static constexpr int NGRAM_BASINS = 8388608;
    static constexpr int BASIN_K = 2;

    std::vector<Quat> word_spin;
    std::vector<Quat> expert_spin;
    std::vector<Quat> sideband_rot;
    std::vector<Quat> exp_sb_rot;
    std::vector<Quat> skip_sb_rot;
    std::vector<double> class_trans;
    std::vector<double> class_row_sum;
    std::vector<int> class_rep_tok;
    std::vector<double> class_rep_prob;
    std::vector<uint32_t> adj_row_ptr;
    std::vector<int> adj_tok;
    std::vector<double> adj_weight;
    std::vector<int> ng_tok;
    std::vector<uint16_t> ng_cnt;
    std::vector<uint16_t> ng_tot_cnt;
    std::vector<double> word_total_out;
    std::vector<int> word_class;
    std::vector<double> p_uni;
    std::vector<int> hub_role;

    // Online dynamic bigram overlay for streaming daemon updates (new PDFs / .lean files)
    std::unordered_map<uint64_t, double> online_bigrams;
    
    // bench_12 Non-Abelian State-Routed Generator Mask: 8-bit expert affinity per CSR edge
    std::vector<uint8_t> exp_edge_mask;
    
    // Flat CSR Phase-Memory Episode Bank (zero per-episode heap allocations, linear L3 cache streaming):
    // Episode p occupies:
    //   - spinor slice: ep_spin_pool[p * N_spin .. (p + 1) * N_spin)
    //   - token slice:  ep_tok_pool[ep_row_ptr[p] .. ep_row_ptr[p + 1])
    std::vector<Quat16> ep_spin_pool;
    std::vector<uint32_t> ep_row_ptr{0};
    std::vector<int32_t> ep_tok_pool;

    size_t num_episodes() const {
        return ep_row_ptr.empty() ? 0 : (ep_row_ptr.size() - 1);
    }

    void clear_episodes() {
        ep_spin_pool.clear();
        ep_row_ptr.assign(1, 0);
        ep_tok_pool.clear();
        tok_to_episodes.clear();
        ep_index_dirty = true;
    }

    void truncate_episodes(size_t p_keep) {
        if (p_keep >= num_episodes()) return;
        ep_spin_pool.resize(p_keep * static_cast<size_t>(N_spin));
        uint32_t tok_end = ep_row_ptr[p_keep];
        ep_row_ptr.resize(p_keep + 1);
        ep_tok_pool.resize(tok_end);
        tok_to_episodes.clear();
        ep_index_dirty = true;
    }

    void append_episode(const std::vector<Quat16>& spin, const int* toks, size_t n_toks) {
        if (num_episodes() >= 5000000) return; // Cap at 5,000,000 flat CSR episodes
        uint32_t new_id = static_cast<uint32_t>(num_episodes());
        ep_spin_pool.insert(ep_spin_pool.end(), spin.begin(), spin.end());
        ep_tok_pool.insert(ep_tok_pool.end(), toks, toks + n_toks);
        ep_row_ptr.push_back(static_cast<uint32_t>(ep_tok_pool.size()));

        // Only maintain inverted index incrementally if already materialized
        if (!ep_index_dirty) {
            std::vector<int> seen;
            seen.reserve(n_toks);
            for (size_t i = 0; i < n_toks; ++i) {
                int t = toks[i];
                if (t >= 0 && t < V && p_uni[t] <= 0.012 &&
                    std::find(seen.begin(), seen.end(), t) == seen.end()) {
                    seen.push_back(t);
                    tok_to_episodes[t].push_back(new_id);
                }
            }
        }
    }

    // Lazy inverted index: only built on demand if candidate_episodes() is called (skipped during MMLU sweep!)
    mutable std::unordered_map<int, std::vector<uint32_t>> tok_to_episodes;
    mutable bool ep_index_dirty = true;

    void ensure_episode_index() const {
        if (!ep_index_dirty) return;
        tok_to_episodes.clear();
        size_t P = num_episodes();
        for (uint32_t p = 0; p < static_cast<uint32_t>(P); ++p) {
            uint32_t beg = ep_row_ptr[p];
            uint32_t end = ep_row_ptr[p + 1];
            std::vector<int> seen;
            seen.reserve(end - beg);
            for (uint32_t idx = beg; idx < end; ++idx) {
                int t = ep_tok_pool[idx];
                if (t >= 0 && t < V && p_uni[t] <= 0.012 &&
                    std::find(seen.begin(), seen.end(), t) == seen.end()) {
                    seen.push_back(t);
                    tok_to_episodes[t].push_back(p);
                }
            }
        }
        ep_index_dirty = false;
    }

    // Returns top-K candidate episode indices sharing rare content tokens with `q_chain` (zero-allocation flat array)
    std::vector<uint32_t> candidate_episodes(const std::vector<int>& q_chain, size_t max_cands = 2048) const {
        std::vector<uint32_t> out;
        size_t P = num_episodes();
        if (P == 0) return out;
        ensure_episode_index();
        if (tok_to_episodes.empty() || q_chain.empty()) {
            size_t lim = std::min(max_cands, P);
            out.reserve(lim);
            for (uint32_t p = 0; p < static_cast<uint32_t>(lim); ++p) out.push_back(p);
            return out;
        }
        std::vector<uint16_t> hit_counts(P, 0);
        std::vector<uint32_t> touched;
        touched.reserve(std::min<size_t>(P, 32768));

        for (int qt : q_chain) {
            auto it = tok_to_episodes.find(qt);
            if (it == tok_to_episodes.end()) continue;
            for (uint32_t ep_id : it->second) {
                if (hit_counts[ep_id] == 0) touched.push_back(ep_id);
                if (hit_counts[ep_id] < 65535) hit_counts[ep_id]++;
            }
        }
        if (touched.empty()) {
            size_t lim = std::min(max_cands, P);
            out.reserve(lim);
            for (uint32_t p = 0; p < static_cast<uint32_t>(lim); ++p) out.push_back(p);
            return out;
        }
        std::vector<std::pair<uint16_t, uint32_t>> ranked;
        ranked.reserve(touched.size());
        for (uint32_t ep_id : touched) ranked.push_back({hit_counts[ep_id], ep_id});
        size_t keep = std::min(max_cands, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        out.reserve(keep);
        for (size_t i = 0; i < keep; ++i) out.push_back(ranked[i].second);
        return out;
    }

    // Computes a non-commuting SU(2)^{N_spin} sequence spinor + ordered content subword chain
    std::vector<Quat> compute_cue_spinor(const int* toks, size_t len, std::vector<int>* out_chain = nullptr) const {
        std::vector<Quat> q_cue(N_spin, {1.0, 0.0, 0.0, 0.0});
        for (size_t i = 0; i < len; ++i) {
            int u = std::max(0, std::min(V - 1, toks[i]));
            if (p_uni[u] > 0.012) continue; // Keep subwords of identifiers ('Is', 'Pmad', 'Flow'); skip 'User', ':', '?', '\n'
            if (out_chain) out_chain->push_back(u);
            const Quat* uq = &word_spin[static_cast<size_t>(u) * N_spin];
            for (int j = 0; j < N_spin; ++j) {
                // Non-commuting left-multiplication preserves exact subword order: q(Is) * q(Pmad) * q(Flow)
                q_cue[j] = q_slerp_lin(q_mul(uq[j], q_cue[j]), uq[j], 0.50);
            }
        }
        return q_cue;
    }

    // Dual-attractor retrieval: compares BOTH non-commuting SU(2) spinor resonance (bench_9)
    // AND exact contiguous subword-chain overlap against stored episodes
    std::unordered_map<int, double> recall_associative_tokens(const std::vector<int>& query_toks,
                                                              int H_harm = 4,
                                                              double beta_recall = 32.0) const {
        std::unordered_map<int, double> boost_map;
        size_t P = num_episodes();
        if (P == 0 || query_toks.empty()) return boost_map;

        std::vector<int> q_chain;
        std::vector<Quat> query_q = compute_cue_spinor(query_toks.data(), query_toks.size(), &q_chain);
        const double inv_N = 1.0 / static_cast<double>(N_spin);
        std::vector<double> harm_w(H_harm);
        double w_sum = 0.0;
        for (int h = 0; h < H_harm; ++h) {
            harm_w[h] = 1.0 / static_cast<double>(h + 1);
            w_sum += harm_w[h];
        }
        for (int h = 0; h < H_harm; ++h) harm_w[h] /= w_sum;

        std::vector<double> scores(P, 0.0);
        double max_s = -1e30;

        for (size_t p = 0; p < P; ++p) {
            if ((p + 1) * static_cast<size_t>(N_spin) > ep_spin_pool.size()) continue;
            const Quat16* attr = &ep_spin_pool[p * static_cast<size_t>(N_spin)];

            // 1) Non-commuting SU(2) multi-harmonic spinor attractor score (bench_9)
            std::vector<double> zr(H_harm, 0.0), zi(H_harm, 0.0);
            for (int j = 0; j < N_spin; ++j) {
                Quat dq = q_mul(query_q[j], q_conj(q_from_16(attr[j])));
                double c1 = dq.w;
                double s1 = std::sqrt(dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
                double ch = c1, sh = s1;
                zr[0] += ch; zi[0] += sh;
                for (int h = 1; h < H_harm; ++h) {
                    double nc = ch * c1 - sh * s1;
                    double ns = sh * c1 + ch * s1;
                    ch = nc; sh = ns;
                    zr[h] += ch; zi[h] += sh;
                }
            }
            double spin_score = 0.0;
            for (int h = 0; h < H_harm; ++h) {
                double re = zr[h] * inv_N;
                double im = zi[h] * inv_N;
                spin_score += harm_w[h] * (re * re + im * im);
            }

            // 2) Exact contiguous subword chain match inside episode header (first 20 answer tokens)
            uint32_t ep_beg = ep_row_ptr[p];
            uint32_t ep_end = ep_row_ptr[p + 1];
            size_t header_lim = std::min<size_t>(20, ep_end - ep_beg);
            int best_run = 0;
            for (size_t qi = 0; qi < q_chain.size(); ++qi) {
                for (size_t ei = 0; ei < header_lim; ++ei) {
                    int run = 0;
                    while (qi + run < q_chain.size() && ei + run < header_lim &&
                           q_chain[qi + run] == ep_tok_pool[ep_beg + ei + run]) {
                        run++;
                    }
                    if (run > best_run) best_run = run;
                }
            }
            double chain_score = q_chain.empty() ? 0.0 : (static_cast<double>(best_run) / static_cast<double>(q_chain.size()));

            // Combine both attractors: exact subword-chain lock + SU(2) spinor resonance
            scores[p] = 0.30 * spin_score + 0.70 * chain_score;
            max_s = std::max(max_s, scores[p]);
        }

        std::vector<double> pi(P, 0.0);
        double pi_sum = 0.0;
        for (size_t p = 0; p < P; ++p) {
            pi[p] = std::exp(beta_recall * (scores[p] - max_s));
            pi_sum += pi[p];
        }
        for (size_t p = 0; p < P; ++p) {
            pi[p] /= std::max(1e-12, pi_sum);
            if (pi[p] < 0.10) continue;
            uint32_t ep_beg = ep_row_ptr[p];
            uint32_t ep_end = ep_row_ptr[p + 1];
            for (uint32_t idx = ep_beg; idx < ep_end; ++idx) {
                double pos_w = 1.0 / (1.0 + 0.01 * static_cast<double>(idx - ep_beg));
                boost_map[ep_tok_pool[idx]] += pi[p] * pos_w;
            }
        }
        return boost_map;
    }



    void init_fresh(int vocab_size, int n_osc = 128) {
        V = vocab_size;
        N_osc = n_osc;
        N_spin = std::max(8, N_osc / 4);
        K_top = std::min(512, std::max(32, V / 64));

        word_spin.resize(static_cast<size_t>(V) * N_spin);
        for (int v = 0; v < V; ++v) {
            for (int j = 0; j < N_spin; ++j) {
                int hm = j + 1;
                double theta = 2.0 * M_PI * static_cast<double>(hm * ((v * 2654435761u) % 4096)) / 4096.0 +
                               0.35 * std::sin(0.7 * v + 0.3 * j);
                double ax = std::sin(1.3 * v + 0.5 * j);
                double ay = std::cos(1.7 * v + 0.9 * j);
                double az = std::sin(2.1 * v + 1.1 * j);
                double inv_ax = 1.0 / (std::sqrt(ax * ax + ay * ay + az * az) + 1e-12);
                double s_ht = std::sin(0.5 * theta);
                word_spin[static_cast<size_t>(v) * N_spin + j] = {
                    std::cos(0.5 * theta), s_ht * ax * inv_ax, s_ht * ay * inv_ax, s_ht * az * inv_ax
                };
            }
        }
        expert_spin.resize(N_EXP * N_spin);
        for (int e = 0; e < N_EXP; ++e) {
            for (int j = 0; j < N_spin; ++j) {
                double theta = 2.0 * M_PI * static_cast<double>(((j % 8) + 1) * (e + 1)) / static_cast<double>(N_EXP + 1);
                double ax = std::cos(0.8 * e + 0.3 * j), ay = std::sin(1.1 * e + 0.7 * j), az = std::cos(1.5 * e - 0.5 * j);
                double inv_ax = 1.0 / (std::sqrt(ax * ax + ay * ay + az * az) + 1e-12);
                double s_ht = std::sin(0.5 * theta);
                expert_spin[e * N_spin + j] = {std::cos(0.5 * theta), s_ht * ax * inv_ax, s_ht * ay * inv_ax, s_ht * az * inv_ax};
            }
        }
        sideband_rot.assign(K_top * N_spin, {1.0, 0.0, 0.0, 0.0});
        exp_sb_rot.assign(N_EXP * N_spin, {1.0, 0.0, 0.0, 0.0});
        skip_sb_rot.assign(N_EXP * N_spin, {1.0, 0.0, 0.0, 0.0});
        class_trans.assign(K_top * K_top, 0.05);
        class_row_sum.assign(K_top, 0.05 * K_top);
        class_rep_tok.assign(K_top * K_CLASS_REP, -1);
        class_rep_prob.assign(K_top * K_CLASS_REP, 0.0);
        adj_row_ptr.assign(V + 1, 0);
        adj_tok.clear();
        adj_weight.clear();
        ng_tok.assign(static_cast<size_t>(NGRAM_BASINS) * BASIN_K, -1);
        ng_cnt.assign(static_cast<size_t>(NGRAM_BASINS) * BASIN_K, 0);
        ng_tot_cnt.assign(NGRAM_BASINS, 0);
        word_total_out.assign(V, 0.0);
        word_class.resize(V);
        for (int v = 0; v < V; ++v) word_class[v] = v % K_top;
        p_uni.assign(V, 1.0 / static_cast<double>(V));
        rebuild_hub_roles();
    }

    void rebuild_hub_roles() {
        hub_role.assign(V, 0);
        std::vector<std::pair<double, int>> freq_list;
        freq_list.reserve(V);
        for (int v = 0; v < V; ++v) freq_list.push_back({word_total_out[v], v});
        int top_n = std::min(24, V);
        std::partial_sort(freq_list.begin(), freq_list.begin() + top_n, freq_list.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int r = 0; r < top_n; ++r) {
            hub_role[freq_list[r].second] = (r % 2 == 0) ? -1 : +1;
        }
    }

    bool load_pmad(const std::string& path, const std::string& label = "") {
        std::ifstream fin(path, std::ios::binary);
        uint32_t magic = 0;
        if (!fin.is_open() ||
            !fin.read(reinterpret_cast<char*>(&magic), sizeof(magic)) || magic != 0x504D4144u ||
            !fin.read(reinterpret_cast<char*>(&V), sizeof(V)) ||
            !fin.read(reinterpret_cast<char*>(&N_osc), sizeof(N_osc))) {
            return false;
        }
        N_spin = std::max(8, N_osc / 4);
        if (!read_vec(fin, word_spin) || !read_vec(fin, expert_spin) ||
            !read_vec(fin, sideband_rot) || !read_vec(fin, exp_sb_rot) || !read_vec(fin, skip_sb_rot) ||
            !read_vec(fin, class_trans) || !read_vec(fin, class_row_sum) ||
            !read_vec(fin, class_rep_tok) || !read_vec(fin, class_rep_prob) ||
            !read_vec(fin, adj_row_ptr) || !read_vec(fin, adj_tok) || !read_vec(fin, adj_weight) ||
            !read_vec(fin, ng_tok) || !read_vec(fin, ng_cnt) || !read_vec(fin, ng_tot_cnt) ||
            !read_vec(fin, word_total_out) || !read_vec(fin, word_class) || !read_vec(fin, p_uni)) {
            return false;
        }
        exp_edge_mask.assign(adj_tok.size(), 0xFFu);
        K_top = static_cast<int>(class_row_sum.size());
        name = label.empty() ? path : label;
        rebuild_hub_roles();
        
        //convert to new format old formated ones
        clear_episodes();
        uint32_t ep_magic = 0;
        uint64_t n_ep = 0;
        if (fin.read(reinterpret_cast<char*>(&ep_magic), sizeof(ep_magic)) &&
            (ep_magic == 0x45504953u || ep_magic == 0x45504951u) &&
            fin.read(reinterpret_cast<char*>(&n_ep), sizeof(n_ep))) {
            ep_spin_pool.reserve(static_cast<size_t>(n_ep) * static_cast<size_t>(N_spin));
            ep_row_ptr.reserve(static_cast<size_t>(n_ep) + 1);
            ep_tok_pool.reserve(static_cast<size_t>(n_ep) * 32);
            if (ep_magic == 0x45504951u) {
                std::vector<Quat16> tmp_spin;
                std::vector<int> tmp_toks;
                for (uint64_t i = 0; i < n_ep; ++i) {
                    read_vec(fin, tmp_spin);
                    read_vec(fin, tmp_toks);
                    ep_spin_pool.insert(ep_spin_pool.end(), tmp_spin.begin(), tmp_spin.end());
                    ep_tok_pool.insert(ep_tok_pool.end(), tmp_toks.begin(), tmp_toks.end());
                    ep_row_ptr.push_back(static_cast<uint32_t>(ep_tok_pool.size()));
                }
            } else {
                std::vector<Quat> legacy_spin;
                std::vector<int> tmp_toks;
                for (uint64_t i = 0; i < n_ep; ++i) {
                    read_vec(fin, legacy_spin);
                    for (size_t j = 0; j < legacy_spin.size(); ++j) {
                        ep_spin_pool.push_back(q_to_16(legacy_spin[j]));
                    }
                    read_vec(fin, tmp_toks);
                    ep_tok_pool.insert(ep_tok_pool.end(), tmp_toks.begin(), tmp_toks.end());
                    ep_row_ptr.push_back(static_cast<uint32_t>(ep_tok_pool.size()));
                }
            }
        }
        return true;

    }


    bool save_pmad(const std::string& path) const {
        std::ofstream fout(path, std::ios::binary);
        if (!fout.is_open()) return false;
        uint32_t magic = 0x504D4144u;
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
        uint32_t ep_magic = 0x45504951u; // "EPIQ" (Quat16 compressed episodes)
        uint64_t n_ep = static_cast<uint64_t>(num_episodes());
        fout.write(reinterpret_cast<const char*>(&ep_magic), sizeof(ep_magic));
        fout.write(reinterpret_cast<const char*>(&n_ep), sizeof(n_ep));
        std::vector<Quat16> tmp_spin(N_spin);
        std::vector<int> tmp_toks;
        for (uint64_t p = 0; p < n_ep; ++p) {
            const Quat16* sp_src = &ep_spin_pool[p * static_cast<size_t>(N_spin)];
            std::copy(sp_src, sp_src + N_spin, tmp_spin.begin());
            uint32_t beg = ep_row_ptr[p];
            uint32_t end = ep_row_ptr[p + 1];
            tmp_toks.assign(ep_tok_pool.begin() + beg, ep_tok_pool.begin() + end);
            write_vec(fout, tmp_spin);
            write_vec(fout, tmp_toks);
        }
        return true;
    }


    void record_basin(int b_idx, int v) {
        size_t base = static_cast<size_t>(b_idx) * BASIN_K;
        if (ng_tot_cnt[b_idx] >= 60000) {
            ng_tot_cnt[b_idx] >>= 1;
            for (int r = 0; r < BASIN_K; ++r) ng_cnt[base + r] >>= 1;
        }
        ng_tot_cnt[b_idx]++;
        for (int r = 0; r < BASIN_K; ++r) {
            if (ng_tok[base + r] == v) {
                ng_cnt[base + r]++;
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
    }


    void route_top2_experts(const std::vector<Quat>& ctx_q, int& e1, int& e2, double& pi1, double& pi2) const {
        int best1 = 0, best2 = 1;
        double s1 = -1e30, s2 = -1e30, s_sum = 0.0;
        const double inv_Nspin = 1.0 / static_cast<double>(N_spin);
        for (int e = 0; e < N_EXP; ++e) {
            const Quat* eq = &expert_spin[e * N_spin];
            double acc = 0.0;
            for (int j = 0; j < N_spin; ++j) {
                double d = ctx_q[j].w * eq[j].w + ctx_q[j].x * eq[j].x +
                           ctx_q[j].y * eq[j].y + ctx_q[j].z * eq[j].z;
                acc += std::abs(d);
            }
            double sc = acc * inv_Nspin;
            s_sum += sc;
            if (sc > s1) { s2 = s1; best2 = best1; s1 = sc; best1 = e; }
            else if (sc > s2) { s2 = sc; best2 = e; }
        }
        e1 = best1; e2 = best2;
        // Emergent expert-spectrum spread gating (replaces static beta_moe = 14.0)
        double s_mean = s_sum / static_cast<double>(N_EXP);
        double beta_moe = std::min(40.0, 0.70 / std::max(0.015, s1 - s_mean));
        double w2 = std::exp(beta_moe * (s2 - s1));
        double inv_w = 1.0 / (1.0 + w2);
        pi1 = inv_w;
        pi2 = w2 * inv_w;
    }

    // Recomputes quotient classes, class transitions, and class representatives from current word_spin & CSR
    void rebuild_quotient_classes() {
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
                if (word_total_out[v] <= 0.0 && p_uni[v] <= (1.0 / V)) continue;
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
                    if (ov > best_ov) { best_ov = ov; best_c = c; }
                }
                word_class[v] = best_c;
                Quat* wcq = &class_spin[best_c * N_spin];
                for (int j = 0; j < N_spin; ++j) wcq[j] = q_slerp_lin(wcq[j], vq[j], eta_cent);
            }
        }

        class_trans.assign(K_top * K_top, 0.05);
        class_row_sum.assign(K_top, 0.05 * K_top);
        for (int u = 0; u < V; ++u) {
            int cu = word_class[u];
            for (uint32_t idx = adj_row_ptr[u]; idx < adj_row_ptr[u + 1]; ++idx) {
                int cv = word_class[adj_tok[idx]];
                double w = adj_weight[idx];
                class_trans[cu * K_top + cv] += w;
                class_row_sum[cu] += w;
            }
        }

        std::vector<std::vector<std::pair<double, int>>> class_members(K_top);
        for (int v = 0; v < V; ++v) {
            if (p_uni[v] > 0.0) class_members[word_class[v]].push_back({p_uni[v], v});
        }
        class_rep_tok.assign(K_top * K_CLASS_REP, -1);
        class_rep_prob.assign(K_top * K_CLASS_REP, 0.0);
        for (int c = 0; c < K_top; ++c) {
            auto& mem = class_members[c];
            int keep = std::min(K_CLASS_REP, static_cast<int>(mem.size()));
            if (keep > 0) {
                std::partial_sort(mem.begin(), mem.begin() + keep, mem.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                double c_mass = 0.0;
                for (const auto& pr : mem) c_mass += pr.first;
                for (int k = 0; k < keep; ++k) {
                    class_rep_tok[c * K_CLASS_REP + k] = mem[k].second;
                    class_rep_prob[c * K_CLASS_REP + k] = mem[k].first / std::max(1e-12, c_mass);
                }
            }
        }
    }

    // Online expert-mask overlay alongside online_bigrams
    std::unordered_map<uint64_t, uint8_t> online_edge_exp;

    void flush_online_to_csr(int max_k = 128) {
        if (online_bigrams.empty()) {
            if (exp_edge_mask.size() != adj_tok.size()) exp_edge_mask.assign(adj_tok.size(), 0xFFu);
            return;
        }
        struct EdgeItem { double w; int tok; uint8_t mask; };
        std::vector<std::vector<EdgeItem>> rows(V);
        for (int u = 0; u < V; ++u) {
            for (uint32_t idx = adj_row_ptr[u]; idx < adj_row_ptr[u + 1]; ++idx) {
                uint8_t m = (idx < exp_edge_mask.size()) ? exp_edge_mask[idx] : 0xFFu;
                rows[u].push_back({adj_weight[idx], adj_tok[idx], m});
            }
        }
        for (const auto& kv : online_bigrams) {
            int u = static_cast<int>(kv.first >> 32);
            int v = static_cast<int>(kv.first & 0xFFFFFFFFu);
            if (u < 0 || u >= V || v < 0 || v >= V) continue;
            uint8_t em = online_edge_exp.count(kv.first) ? online_edge_exp[kv.first] : 0xFFu;
            bool merged = false;
            for (auto& item : rows[u]) {
                if (item.tok == v) {
                    item.w += kv.second;
                    item.mask |= em;
                    merged = true;
                    break;
                }
            }
            if (!merged) rows[u].push_back({kv.second, v, em});
        }
        online_bigrams.clear();
        online_edge_exp.clear();

        adj_row_ptr.assign(V + 1, 0);
        adj_tok.clear();
        adj_weight.clear();
        exp_edge_mask.clear();
        std::vector<double> uni(V, 0.05);
        for (int u = 0; u < V; ++u) {
            adj_row_ptr[u] = static_cast<uint32_t>(adj_tok.size());
            auto& r = rows[u];
            if (static_cast<int>(r.size()) > max_k) {
                std::partial_sort(r.begin(), r.begin() + max_k, r.end(),
                                  [](const auto& a, const auto& b) { return a.w > b.w; });
                r.resize(max_k);
            } else {
                std::sort(r.begin(), r.end(),
                          [](const auto& a, const auto& b) { return a.w > b.w; });
            }
            for (const auto& item : r) {
                adj_tok.push_back(item.tok);
                adj_weight.push_back(item.w);
                exp_edge_mask.push_back(item.mask);
                uni[item.tok] += item.w;
            }
        }
        adj_row_ptr[V] = static_cast<uint32_t>(adj_tok.size());
        double tot_u = std::accumulate(uni.begin(), uni.end(), 0.0);
        for (int v = 0; v < V; ++v) p_uni[v] = uni[v] / tot_u;
    }

    void ingest_tokens(const std::vector<int>& tokens, double boost_weight = 1.0, bool store_episode = true)  {
        if (tokens.size() < 2) return;

        std::vector<Quat> exp_sb_sum(N_EXP * N_spin, {0.0, 0.0, 0.0, 0.0});
        std::vector<Quat> skip_sb_sum(N_EXP * N_spin, {0.0, 0.0, 0.0, 0.0});
        std::vector<Quat> sideband_sum(K_top * N_spin, {0.0, 0.0, 0.0, 0.0});
        for (int i = 0; i < N_EXP * N_spin; ++i) {
            exp_sb_sum[i]  = exp_sb_rot[i];
            skip_sb_sum[i] = skip_sb_rot[i];
        }
        for (int i = 0; i < K_top * N_spin; ++i) {
            sideband_sum[i] = sideband_rot[i];
        }

        std::vector<Quat> stack_spin(18 * N_spin, {1.0, 0.0, 0.0, 0.0});
        std::array<int, 18> stack_opener{};
        int stack_depth = 0;
        double phi_depth = 0.0; // bench_14 continuous phase-winding depth coordinate
        const double d_theta_d = 2.0 * M_PI / 20.0;

        std::vector<Quat> fast_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> slow_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::vector<Quat> comp_q(N_spin, {1.0, 0.0, 0.0, 0.0});
        std::array<int, 16> hist{};

        const double a_fast = 0.15, a_slow = 0.98, mix_slow = 0.35;
        const double eta_pos = 0.05, eta_neg = 0.015, eta_exp = 0.008;
        std::vector<Quat> query_snapshot_q;
        
        for (size_t t = 0; t + 1 < tokens.size(); ++t) {
            int u = std::max(0, std::min(V - 1, tokens[t]));
            int v = std::max(0, std::min(V - 1, tokens[t + 1]));
            for (int k = 15; k >= 1; --k) hist[k] = hist[k - 1];
            hist[0] = u;

            uint32_t u_beg = adj_row_ptr[u];
            uint32_t u_end = adj_row_ptr[u + 1];
            int v_neg = (u_beg < u_end) ? adj_tok[u_beg] : -1;
            if (v_neg == v) v_neg = (u_beg + 1 < u_end) ? adj_tok[u_beg + 1] : -1;

            bool known_top = false;
            for (uint32_t idx = u_beg; idx < std::min(u_end, u_beg + 4); ++idx) {
                if (adj_tok[idx] == v) { known_top = true; break; }
            }
            double step_gain = boost_weight * (known_top ? 1.0 : 2.5);

            Quat* vq = &word_spin[static_cast<size_t>(v) * N_spin];
            Quat* uq = &word_spin[static_cast<size_t>(u) * N_spin];

            // bench_14 Phase-Winding LIFO Stack Push/Pop
            int role = hub_role[u];
            if (role == +1 && stack_depth < 16) {
                stack_depth++;
                phi_depth += d_theta_d;
                stack_opener[stack_depth] = u;
                std::copy(slow_q.begin(), slow_q.end(), &stack_spin[stack_depth * N_spin]);
            } else if (role == -1 && stack_depth > 0) {
                const Quat* parent_q = &stack_spin[stack_depth * N_spin];
                for (int j = 0; j < N_spin; ++j) slow_q[j] = q_slerp_lin(slow_q[j], parent_q[j], 0.50);
                stack_depth--;
                phi_depth = std::max(0.0, phi_depth - d_theta_d);
            }

            double eff_eta_pos = std::min(0.15, eta_pos * step_gain);
            for (int j = 0; j < N_spin; ++j) {
                Quat target_q = q_slerp_lin(fast_q[j], slow_q[j], mix_slow);
                vq[j] = q_slerp_lin(vq[j], target_q, eff_eta_pos);
                uq[j] = q_slerp_lin(uq[j], vq[j], 0.5 * eff_eta_pos);
                fast_q[j] = q_slerp_lin(q_mul(uq[j], fast_q[j]), uq[j], 1.0 - a_fast);
                slow_q[j] = q_slerp_lin(slow_q[j], q_mul(uq[j], slow_q[j]), 1.0 - a_slow);
                comp_q[j] = q_slerp_lin(fast_q[j], slow_q[j], mix_slow);
            }
            
            if (query_snapshot_q.empty() && t >= 5 && t <= 20) {
               query_snapshot_q = slow_q;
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

            // bench_12 State-Routed Generator Bitmask per CSR edge
            uint8_t exp_mask = static_cast<uint8_t>(1u << e1);
            if (pi2 > 0.25) exp_mask |= static_cast<uint8_t>(1u << e2);

            word_total_out[u] += step_gain;
            uint64_t edge_key = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v);
            online_bigrams[edge_key] += step_gain;
            online_edge_exp[edge_key] |= exp_mask;

            Quat* eq1 = &expert_spin[e1 * N_spin];
            for (int j = 0; j < N_spin; ++j) eq1[j] = q_slerp_lin(eq1[j], comp_q[j], eta_exp * pi1);

            int basin_reps = (step_gain >= 2.0) ? 3 : 1;
            uint32_t h_roll = static_cast<uint32_t>(hist[0]) * 2654435761u;
            int max_ord = std::min(5, static_cast<int>(t) + 1);
            for (int ord = 2; ord <= max_ord; ++ord) {
                h_roll = (h_roll * 1315423911u) ^ (static_cast<uint32_t>(hist[ord - 1]) * 2246822519u + static_cast<uint32_t>(ord));
                if (ord >= 3) {
                    for (int rep = 0; rep < basin_reps; ++rep) {
                        record_basin(static_cast<int>(h_roll & (NGRAM_BASINS - 1)), v);
                        uint32_t h_moe1 = h_roll ^ (static_cast<uint32_t>(e1 + 1) * 0x9e3779b9u);
                        record_basin(static_cast<int>(h_moe1 & (NGRAM_BASINS - 1)), v);
                        if (pi2 > 0.25) {
                            uint32_t h_moe2 = h_roll ^ (static_cast<uint32_t>(e2 + 1) * 0x9e3779b9u);
                            record_basin(static_cast<int>(h_moe2 & (NGRAM_BASINS - 1)), v);
                        }
                    }
                }
            }
            if (t >= 2) {
                uint32_t h_skip1 = (static_cast<uint32_t>(hist[2]) * 1597334677u) ^
                                   (static_cast<uint32_t>(hist[0]) * 2654435761u) ^ 0x9e3779b9u;
                record_basin(static_cast<int>(h_skip1 & (NGRAM_BASINS - 1)), v);

                int cu = word_class[u];
                const Quat* q0 = &word_spin[static_cast<size_t>(hist[0]) * N_spin];
                const Quat* q1 = &word_spin[static_cast<size_t>(hist[1]) * N_spin];
                const Quat* q2 = &word_spin[static_cast<size_t>(hist[2]) * N_spin];
                const Quat* qv = &word_spin[static_cast<size_t>(v) * N_spin];
                for (int j = 0; j < N_spin; ++j) {
                    Quat psi = q_mul(q_mul(q0[j], q_conj(q1[j])), q2[j]);
                    Quat rot = q_mul(qv[j], q_conj(psi));
                    Quat& acc_e = exp_sb_sum[e1 * N_spin + j];
                    double sgn_e = (acc_e.w * rot.w + acc_e.x * rot.x + acc_e.y * rot.y + acc_e.z * rot.z < 0.0) ? -1.0 : 1.0;
                    acc_e.w += sgn_e * pi1 * rot.w; acc_e.x += sgn_e * pi1 * rot.x;
                    acc_e.y += sgn_e * pi1 * rot.y; acc_e.z += sgn_e * pi1 * rot.z;

                    Quat& acc_c = sideband_sum[cu * N_spin + j];
                    double sgn_c = (acc_c.w * rot.w + acc_c.x * rot.x + acc_c.y * rot.y + acc_c.z * rot.z < 0.0) ? -1.0 : 1.0;
                    acc_c.w += sgn_c * rot.w; acc_c.x += sgn_c * rot.x;
                    acc_c.y += sgn_c * rot.y; acc_c.z += sgn_c * rot.z;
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
                    acc.w += sgn * pi1 * rot_skip.w; acc.x += sgn * pi1 * rot_skip.x;
                    acc.y += sgn * pi1 * rot_skip.y; acc.z += sgn * pi1 * rot_skip.z;
                }
            }
            if (stack_depth > 0 && stack_opener[stack_depth] != u) {
                uint32_t wind_bin = static_cast<uint32_t>(std::round(phi_depth / d_theta_d));
                uint32_t h_stk = (static_cast<uint32_t>(stack_opener[stack_depth]) * 2971215073u) ^
                                 (wind_bin * 1640531513u) ^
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
        for (int c = 0; c < K_top; ++c) {
            for (int j = 0; j < N_spin; ++j) {
                sideband_rot[c * N_spin + j] = q_norm(sideband_sum[c * N_spin + j]);
            }
        }
        
        if (store_episode && tokens.size() >= 1) {
            int colon_tok = tokens[1];
            size_t ans_start = 0;
            for (size_t i = 2; i + 1 < tokens.size(); ++i) {
                if (tokens[i] == colon_tok) { ans_start = i + 1; break; }
            }
            auto raw_cue = compute_cue_spinor(tokens.data(), ans_start);
            std::vector<Quat16> q16_cue(raw_cue.size());
            for (size_t j = 0; j < raw_cue.size(); ++j) q16_cue[j] = q_to_16(raw_cue[j]);

            std::vector<int> clamped_toks;
            clamped_toks.reserve(tokens.size() - ans_start);
            for (size_t i = ans_start; i < tokens.size(); ++i) {
                clamped_toks.push_back(std::max(0, std::min(V - 1, tokens[i])));
            }
            append_episode(q16_cue, clamped_toks.data(), clamped_toks.size());
        }
    }

 // Merges another shard cartridge (same V and N_spin) via geodesic quaternion averaging
 // and additive bigram / n-gram heavy-hitter accumulation.
 void merge_from(const PMADCartridge& other) {
     if (other.V != V || other.N_spin != N_spin) return;

     // 1. Geodesic SLERP merge of word_spin weighted by token out-degree
     for (int v = 0; v < V; ++v) {
         double w_self = word_total_out[v] + 1.0;
         double w_oth  = other.word_total_out[v];
         if (w_oth <= 0.0) continue;
         double alpha = w_oth / (w_self + w_oth);
         Quat* dst = &word_spin[static_cast<size_t>(v) * N_spin];
         const Quat* src = &other.word_spin[static_cast<size_t>(v) * N_spin];
         for (int j = 0; j < N_spin; ++j) {
             dst[j] = q_slerp_lin(dst[j], src[j], alpha);
         }
         word_total_out[v] += w_oth;
     }

     // 2. Merge expert_spin & sideband rotors
     for (size_t i = 0; i < expert_spin.size() && i < other.expert_spin.size(); ++i) {
         expert_spin[i] = q_slerp_lin(expert_spin[i], other.expert_spin[i], 0.5);
     }
     for (size_t i = 0; i < sideband_rot.size() && i < other.sideband_rot.size(); ++i) {
         sideband_rot[i] = q_slerp_lin(sideband_rot[i], other.sideband_rot[i], 0.5);
     }
     for (size_t i = 0; i < exp_sb_rot.size() && i < other.exp_sb_rot.size(); ++i) {
         exp_sb_rot[i] = q_slerp_lin(exp_sb_rot[i], other.exp_sb_rot[i], 0.5);
     }
     for (size_t i = 0; i < skip_sb_rot.size() && i < other.skip_sb_rot.size(); ++i) {
         skip_sb_rot[i] = q_slerp_lin(skip_sb_rot[i], other.skip_sb_rot[i], 0.5);
     }

     // 3. Merge CSR bigrams into online_bigrams
     for (int u = 0; u < V; ++u) {
         for (uint32_t idx = other.adj_row_ptr[u]; idx < other.adj_row_ptr[u + 1]; ++idx) {
             int v = other.adj_tok[idx];
             double w = other.adj_weight[idx];
             uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v);
             online_bigrams[key] += w;
             if (idx < other.exp_edge_mask.size()) online_edge_exp[key] |= other.exp_edge_mask[idx];
         }
     }
     flush_online_to_csr(128);

     // 4. Merge 3..5-gram heavy-hitter basins
     for (size_t b = 0; b < NGRAM_BASINS; ++b) {
         if (other.ng_tot_cnt[b] == 0) continue;
         size_t base = b * BASIN_K;
         for (int r = 0; r < BASIN_K; ++r) {
             int tok = other.ng_tok[base + r];
             uint16_t cnt = other.ng_cnt[base + r];
             if (tok < 0 || cnt == 0) break;
             int reps = std::min<int>(8, std::max<int>(1, cnt / 4));
             for (int k = 0; k < reps; ++k) record_basin(static_cast<int>(b), tok);
         }
     }
 }



    // Causal step combining full bench_19 (14.0 PPL) + bench_12 state-routed CSR
    // + bench_13 concept-drift turn reset + bench_14 phase-winding LIFO stack
    void step_and_score(SessionState& st, int raw_u,
                        std::vector<int>& out_cand_ids,
                        std::vector<double>& out_cand_probs,
                        double& out_uni_scale) const {
        int u = std::max(0, std::min(V - 1, raw_u));
        int t = st.t;
        const double inv_Nspin = 1.0 / static_cast<double>(N_spin);
        const double d_theta_d = 2.0 * M_PI / 20.0;

        for (int k = 15; k >= 1; --k) st.hist[k] = st.hist[k - 1];
        st.hist[0] = u;

        const Quat* uq = &word_spin[static_cast<size_t>(u) * N_spin];

        // bench_13: Sensory phase alignment C_t -> concept-drift forgetting gate at turn boundaries
        double cur_align = 1.0;
        if (t > 0) {
            double al_sum = 0.0;
            for (int j = 0; j < N_spin; ++j) {
                al_sum += std::abs(st.composite_q[j].w * uq[j].w + st.composite_q[j].x * uq[j].x +
                                   st.composite_q[j].y * uq[j].y + st.composite_q[j].z * uq[j].z);
            }
            cur_align = al_sum * inv_Nspin;
        }

        st.prev_align = cur_align;

        // bench_14: Phase-winding LIFO stack push/pop
        int role = hub_role[u];
        if (role == +1 && st.stack_depth < 16) {
            st.stack_depth++;
            st.phi_depth += d_theta_d;
            st.stack_opener[st.stack_depth] = u;
            std::copy(st.slow_q.begin(), st.slow_q.end(), &st.stack_spin[st.stack_depth * N_spin]);
        } else if (role == -1 && st.stack_depth > 0) {
            const Quat* parent_q = &st.stack_spin[st.stack_depth * N_spin];
            for (int j = 0; j < N_spin; ++j) {
                st.slow_q[j] = q_slerp_lin(st.slow_q[j], parent_q[j], 0.50);
            }
            st.stack_depth--;
            st.phi_depth = std::max(0.0, st.phi_depth - d_theta_d);
        }
        

        // 1. Emergent Kuramoto Order Parameter R_slow -> Adaptive Timescales
        double r_w = 0.0, r_x = 0.0, r_y = 0.0, r_z = 0.0;
        for (int j = 0; j < N_spin; ++j) {
            r_w += st.slow_q[j].w;
            r_x += st.slow_q[j].x;
            r_y += st.slow_q[j].y;
            r_z += st.slow_q[j].z;
        }
        double R_slow = std::sqrt(r_w * r_w + r_x * r_x + r_y * r_y + r_z * r_z) * inv_Nspin;

        double drift_thresh = 0.72 * st.mean_align;
        bool drift_confirmed = (t >= 2 && cur_align < drift_thresh && st.prev_align < drift_thresh);
        double drift_gate = drift_confirmed ? 0.05 : 1.0;
        st.mean_align = 0.90 * st.mean_align + 0.10 * cur_align;
        st.prev_align = cur_align;


        const double eff_a_slow = drift_gate * (0.80 + 0.192 * std::min(1.0, R_slow * (0.5 + 0.5 * cur_align)));
        const double eff_a_fast = 0.12 + 0.08 * (1.0 - cur_align);
        const double eff_mix_slow = 0.22 + 0.26 * std::min(1.0, R_slow);

        for (int j = 0; j < N_spin; ++j) {
            st.fast_q[j] = q_slerp_lin(q_mul(uq[j], st.fast_q[j]), uq[j], 1.0 - eff_a_fast);
            st.slow_q[j] = q_slerp_lin(st.slow_q[j], q_mul(uq[j], st.slow_q[j]), 1.0 - eff_a_slow);
            st.composite_q[j] = q_slerp_lin(st.fast_q[j], st.slow_q[j], eff_mix_slow);
        }

        int e1 = 0, e2 = 1;
        double pi1 = 0.5, pi2 = 0.5;
        route_top2_experts(st.composite_q, e1, e2, pi1, pi2);

        int cu = word_class[u];
        if (t >= 2) {
            const Quat* q1 = &word_spin[static_cast<size_t>(st.hist[1]) * N_spin];
            const Quat* q2 = &word_spin[static_cast<size_t>(st.hist[2]) * N_spin];
            const Quat* sb_r = &sideband_rot[cu * N_spin];
            const Quat* moe_r1 = &exp_sb_rot[e1 * N_spin];
            const Quat* moe_r2 = &exp_sb_rot[e2 * N_spin];
            for (int j = 0; j < N_spin; ++j) {
                Quat psi = q_mul(q_mul(uq[j], q_conj(q1[j])), q2[j]);
                st.pred_sb_q[j] = q_mul(sb_r[j], psi);
                st.pred_moe_sb_q[j] = q_mul(q_slerp_lin(moe_r1[j], moe_r2[j], pi2), psi);
            }
        }
        if (t >= 12) {
            const Quat* q4 = &word_spin[static_cast<size_t>(st.hist[4]) * N_spin];
            const Quat* q12 = &word_spin[static_cast<size_t>(st.hist[12]) * N_spin];
            const Quat* skip_r1 = &skip_sb_rot[e1 * N_spin];
            const Quat* skip_r2 = &skip_sb_rot[e2 * N_spin];
            for (int j = 0; j < N_spin; ++j) {
                Quat psi_skip = q_mul(q_mul(uq[j], q_conj(q4[j])), q12[j]);
                st.pred_skip_sb_q[j] = q_mul(q_slerp_lin(skip_r1[j], skip_r2[j], pi2), psi_skip);
            }
        }

        constexpr int MAX_EXTRA = 256;
        std::array<int, MAX_EXTRA> extra_toks{};
        std::array<double, MAX_EXTRA> extra_boosts{};
        int n_extra = 0;
        double max_lock_coh = 0.0;

        auto query_basin = [&](int b_idx, double gain, double omega_ord) {
            double tot_ng = static_cast<double>(ng_tot_cnt[b_idx]);
            if (tot_ng >= 2.0) {
                size_t base = static_cast<size_t>(b_idx) * BASIN_K;
                double tot_sq = tot_ng * tot_ng;
                double rg_filter = tot_sq / (tot_sq + omega_ord * omega_ord);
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
            int f_idx = static_cast<int>(h_key & (SessionState::FAST_BASINS - 1));
            double tot_f = static_cast<double>(st.fast_tot_cnt[f_idx]);
            if (tot_f >= 1.0 && st.fast_top1_tok[f_idx] >= 0 && n_extra < MAX_EXTRA) {
                double conf_f = tot_f / (tot_f + 1.5);
                double dom_f = static_cast<double>(st.fast_top1_cnt[f_idx]) / tot_f;
                extra_toks[n_extra] = st.fast_top1_tok[f_idx];
                extra_boosts[n_extra] = 1.0 + gain * conf_f * dom_f;
                n_extra++;
            }
        };

        constexpr double omega_schedule[6] = {0.0, 0.0, 2.0, 3.0, 6.0, 10.0};
        uint32_t h_roll = static_cast<uint32_t>(st.hist[0]) * 2654435761u;
        query_fast_basin(h_roll, 2.4);
        int max_ord = std::min(5, t + 1);
        for (int ord = 2; ord <= max_ord; ++ord) {
            h_roll = (h_roll * 1315423911u) ^ (static_cast<uint32_t>(st.hist[ord - 1]) * 2246822519u + static_cast<uint32_t>(ord));
            if (ord >= 3) {
                double omega_ord = omega_schedule[ord];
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
            uint32_t h_skip1 = (static_cast<uint32_t>(st.hist[2]) * 1597334677u) ^
                               (static_cast<uint32_t>(st.hist[0]) * 2654435761u) ^ 0x9e3779b9u;
            query_basin(static_cast<int>(h_skip1 & (NGRAM_BASINS - 1)), 2.2, 5.0);
        }
        if (t >= 12) {
            uint32_t h_log_skip = (static_cast<uint32_t>(st.hist[12]) * 2246822519u) ^
                                  (static_cast<uint32_t>(st.hist[4]) * 1597334677u) ^
                                  (static_cast<uint32_t>(st.hist[0]) * 2654435761u) ^ 0x85ebca6bu;
            query_basin(static_cast<int>(h_log_skip & (NGRAM_BASINS - 1)), 2.0, 8.0);
        }
        // bench_14 + bench_19: Phase-winding LIFO stack-conditioned basin query
        if (st.stack_depth > 0 && st.stack_opener[st.stack_depth] != u) {
            uint32_t wind_bin = static_cast<uint32_t>(std::round(st.phi_depth / d_theta_d));
            uint32_t h_stk = (static_cast<uint32_t>(st.stack_opener[st.stack_depth]) * 2971215073u) ^
                             (wind_bin * 1640531513u) ^
                             (static_cast<uint32_t>(u) * 2654435761u) ^ 0x517cc1b7u;
            query_basin(static_cast<int>(h_stk & (NGRAM_BASINS - 1)), 2.0, 6.0);
        }

        // Episodic Entity Cache (bench_18 / bench_19)
        std::array<int, 24> ep_toks{};
        std::array<double, 24> ep_weights{};
        int n_ep = 0;
        double ep_sum_w = 0.0;
        int ep_lookback = std::min(t, SessionState::EP_WIN);
        for (int dt = 1; dt <= ep_lookback; ++dt) {
            int ev = st.ep_ring[(t - dt) & (SessionState::EP_WIN - 1)];
            if (ev < 0 || ev == u || p_uni[ev] >= 0.008) continue;
            double w_rec = std::exp(-static_cast<double>(dt) / 24.0);
            const Quat* evq = &word_spin[static_cast<size_t>(ev) * N_spin];
            double spin_ov = 0.0;
            for (int j = 0; j < N_spin; ++j) {
                spin_ov += std::abs(st.slow_q[j].w * evq[j].w + st.slow_q[j].x * evq[j].x +
                                    st.slow_q[j].y * evq[j].y + st.slow_q[j].z * evq[j].z);
            }
            double w_ep = w_rec * std::exp(1.5 * (spin_ov * inv_Nspin));
            bool found = false;
            for (int i = 0; i < n_ep; ++i) {
                if (ep_toks[i] == ev) { ep_weights[i] += w_ep; ep_sum_w += w_ep; found = true; break; }
            }
            if (!found && n_ep < 24) { ep_toks[n_ep] = ev; ep_weights[n_ep] = w_ep; ep_sum_w += w_ep; n_ep++; }
        }

        // Full-Window 1024-Gram Kuramoto Associative Induction Head (bench_19)
        std::array<int, 32> ind_toks{};
        std::array<double, 32> ind_weights{};
        int n_ind = 0;
        double ind_sum_w = 0.0;
        double max_ind_res = 0.0;
        int best_prefix_len = 0;
        int ind_lookback = std::min(t, SessionState::IND_WIN - 1);
        for (int dt = 2; dt <= ind_lookback; ++dt) {
            int slot_prev = (t - dt) & (SessionState::IND_WIN - 1);
            int slot_succ = (t - dt + 1) & (SessionState::IND_WIN - 1);
            int x_prev = st.ind_tok_ring[slot_prev];
            int x_succ = st.ind_tok_ring[slot_succ];
            if (x_prev < 0 || x_succ < 0 || x_prev != u) continue;

            int prefix_len = 1;
            int max_k = std::min({1024, t + 1, ind_lookback - dt + 1});
            while (prefix_len < max_k &&
                   st.ind_tok_ring[(t - dt - prefix_len) & (SessionState::IND_WIN - 1)] ==
                   st.ind_tok_ring[(t - prefix_len) & (SessionState::IND_WIN - 1)]) {
                prefix_len++;
            }
            best_prefix_len = std::max(best_prefix_len, prefix_len);

            const Quat* q_past = &st.ctx_ring[slot_prev * N_spin];
            double ctx_ov = 0.0;
            for (int j = 0; j < N_spin; ++j) {
                ctx_ov += std::abs(st.composite_q[j].w * q_past[j].w + st.composite_q[j].x * q_past[j].x +
                                   st.composite_q[j].y * q_past[j].y + st.composite_q[j].z * q_past[j].z);
            }
            double r_ctx = ctx_ov * inv_Nspin;
            double prefix_mult = std::ldexp(1.0, std::min(60, 2 * (prefix_len - 1)));
            double prefix_conf = (prefix_len >= 2) ? 1.0 : 0.75;
            double w_ind = prefix_mult * std::exp(-static_cast<double>(dt) / 320.0) * std::exp(8.0 * (r_ctx - 0.5));
            max_ind_res = std::max(max_ind_res, r_ctx * prefix_conf);

            bool found = false;
            for (int i = 0; i < n_ind; ++i) {
                if (ind_toks[i] == x_succ) { ind_weights[i] += w_ind; ind_sum_w += w_ind; found = true; break; }
            }
            if (!found && n_ind < 32) { ind_toks[n_ind] = x_succ; ind_weights[n_ind] = w_ind; ind_sum_w += w_ind; n_ind++; }
        }

        int best_next_c = 0;
        double best_c_prob = -1.0;
        double inv_cu_sum = 1.0 / class_row_sum[cu];
        for (int c = 0; c < K_top; ++c) {
            double pc = class_trans[cu * K_top + c] * inv_cu_sum;
            if (pc > best_c_prob) { best_c_prob = pc; best_next_c = c; }
        }

        // 2. Coherence & Mass-Adaptive Mixture Gating (replaces static eff_ep=0.095, eff_quot=0.65, uni_floor=0.015)
        double out_tot = word_total_out[u];
        double base_conf = out_tot / (out_tot + 3.0);
        double ind_cap = 0.0;
        if (best_prefix_len == 1) ind_cap = 0.06;
        else if (best_prefix_len >= 2) {
            double k_sh = static_cast<double>(best_prefix_len - 1);
            ind_cap = 0.94 * (k_sh * k_sh) / (k_sh * k_sh + 8.0);
        }
        double ind_lock_discount = (best_prefix_len >= 3) ? (1.0 - 0.15 * max_lock_coh) : (1.0 - 0.65 * max_lock_coh);
        double eff_ind   = (n_ind > 0) ? (ind_cap * std::min(1.0, max_ind_res) * ind_lock_discount) : 0.0;
        double ep_gain   = (n_ep > 0) ? (0.16 * (ep_sum_w / (ep_sum_w + 3.5))) : 0.0;
        double eff_ep    = ep_gain * (1.0 - eff_ind);
        double eff_lex   = ((0.74 + 0.22 * max_lock_coh) * base_conf) * (1.0 - eff_ep - eff_ind);
        double quot_gain = 0.45 + 0.40 * (best_c_prob / (best_c_prob + 0.12));
        double eff_quot  = (1.0 - eff_lex - eff_ep - eff_ind) * quot_gain;
        double lock_tot  = std::min(1.0, max_lock_coh + eff_ind);
        double uni_floor = 0.015 * (1.0 - 0.85 * lock_tot) + 0.002 * lock_tot;
        double eff_uni   = std::max(uni_floor, 1.0 - eff_lex - eff_quot - eff_ep - eff_ind);
        out_uni_scale = eff_uni;

        out_cand_ids.clear();
        out_cand_probs.clear();
        double sum_raw_bg = 0.0;
        std::array<bool, MAX_EXTRA> extra_matched{};

        // 3. RG Vocabulary-Scale & Coherence Inverse Temperatures (replaces static 1.85 / 1.00 / 0.95 / 0.85)
        double rg_v_scale = std::sqrt(std::log(static_cast<double>(std::max(32, V))) / std::log(32768.0));
        double coh_sharp  = 1.0 + 0.18 * (R_slow - 0.5);
        const double beta_ctx     = 1.85 * rg_v_scale * coh_sharp;
        const double beta_sb      = 1.00 * rg_v_scale;
        const double beta_moe_sb  = 0.95 * rg_v_scale * (0.85 + 0.30 * pi1);
        const double beta_skip_sb = 0.85 * rg_v_scale;

        auto score_candidate = [&](int v, double base_w) {
            const Quat* vq = &word_spin[static_cast<size_t>(v) * N_spin];
            double res_sum = 0.0, sb_sum = 0.0, moe_sum = 0.0, skip_sum = 0.0;
            for (int j = 0; j < N_spin; ++j) {
                res_sum += std::abs(st.composite_q[j].w * vq[j].w + st.composite_q[j].x * vq[j].x +
                                    st.composite_q[j].y * vq[j].y + st.composite_q[j].z * vq[j].z);
                if (t >= 2) {
                    sb_sum += std::abs(st.pred_sb_q[j].w * vq[j].w + st.pred_sb_q[j].x * vq[j].x +
                                       st.pred_sb_q[j].y * vq[j].y + st.pred_sb_q[j].z * vq[j].z);
                    moe_sum += std::abs(st.pred_moe_sb_q[j].w * vq[j].w + st.pred_moe_sb_q[j].x * vq[j].x +
                                        st.pred_moe_sb_q[j].y * vq[j].y + st.pred_moe_sb_q[j].z * vq[j].z);
                }
                if (t >= 12) {
                    skip_sum += std::abs(st.pred_skip_sb_q[j].w * vq[j].w + st.pred_skip_sb_q[j].x * vq[j].x +
                                         st.pred_skip_sb_q[j].y * vq[j].y + st.pred_skip_sb_q[j].z * vq[j].z);
                }
            }
            return base_w * std::exp(beta_ctx * (res_sum * inv_Nspin) +
                                     ((t >= 2) ? (beta_sb * sb_sum * inv_Nspin + beta_moe_sb * moe_sum * inv_Nspin) : 0.0) +
                                     ((t >= 12) ? (beta_skip_sb * skip_sum * inv_Nspin) : 0.0));
        };


        uint8_t active_exp_bit = static_cast<uint8_t>(1u << e1);
        uint32_t u_beg = adj_row_ptr[u];
        uint32_t u_end = adj_row_ptr[u + 1];
        for (uint32_t idx = u_beg; idx < u_end; ++idx) {
            int v = adj_tok[idx];
            double w = adj_weight[idx];
            // bench_12: State-routed generator affinity boost when active MoE expert matches edge mask
            if (idx < exp_edge_mask.size() && (exp_edge_mask[idx] & active_exp_bit)) {
                w *= (1.15 * pi1);
            }
            auto it_on = online_bigrams.find((static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v));
            if (it_on != online_bigrams.end()) w += it_on->second;
            for (int e = 0; e < n_extra; ++e) {
                if (extra_toks[e] == v) { w *= extra_boosts[e]; extra_matched[e] = true; }
            }
            double mod_w = score_candidate(v, w);
            out_cand_ids.push_back(v);
            out_cand_probs.push_back(mod_w);
            sum_raw_bg += mod_w;
        }

        for (int e = 0; e < n_extra; ++e) {
            if (!extra_matched[e] && extra_toks[e] >= 0) {
                double mod_w = score_candidate(extra_toks[e], extra_boosts[e]);
                out_cand_ids.push_back(extra_toks[e]);
                out_cand_probs.push_back(mod_w);
                sum_raw_bg += mod_w;
            }
        }

        int n_lex_cands = static_cast<int>(out_cand_ids.size());

        // 12-Candidate 2-Step Counterfactual Spinor Lookahead (bench_19)
        if (n_lex_cands > 1) {
            std::array<int, 12> top_idx{};
            int n_top = std::min(12, n_lex_cands);
            for (int m = 0; m < n_top; ++m) {
                int best_k = -1;
                double best_val = -1.0;
                for (int k = 0; k < n_lex_cands; ++k) {
                    bool used = false;
                    for (int prev = 0; prev < m; ++prev) if (top_idx[prev] == k) { used = true; break; }
                    if (!used && out_cand_probs[k] > best_val) { best_val = out_cand_probs[k]; best_k = k; }
                }
                top_idx[m] = best_k;
            }
            const double beta_look = 1.15 * rg_v_scale * (0.85 + 0.30 * R_slow);
            const Quat* active_stk = (st.stack_depth > 0) ? &st.stack_spin[st.stack_depth * N_spin] : nullptr;
            double w_stk = active_stk ? std::min(0.45, 0.12 * static_cast<double>(st.stack_depth)) : 0.0;

            for (int m = 0; m < n_top; ++m) {
                int k = top_idx[m];
                if (k < 0) continue;
                int v_cand = out_cand_ids[k];
                const Quat* vq = &word_spin[static_cast<size_t>(v_cand) * N_spin];
                uint32_t vb = adj_row_ptr[v_cand];
                uint32_t ve = adj_row_ptr[v_cand + 1];
                int w_next = (vb < ve) ? adj_tok[vb] : -1;
                const Quat* wq = (w_next >= 0) ? &word_spin[static_cast<size_t>(w_next) * N_spin] : nullptr;

                double coh_slow = 0.0, coh_stk = 0.0, coh_step2 = 0.0;
                for (int j = 0; j < N_spin; ++j) {
                    Quat vf = q_slerp_lin(q_mul(vq[j], st.fast_q[j]), vq[j], 1.0 - eff_a_fast);
                    Quat vs = q_slerp_lin(st.slow_q[j], q_mul(vq[j], st.slow_q[j]), 1.0 - eff_a_slow);
                    Quat vc = q_slerp_lin(vf, vs, eff_mix_slow);
                    coh_slow += std::abs(vc.w * st.slow_q[j].w + vc.x * st.slow_q[j].x + vc.y * st.slow_q[j].y + vc.z * st.slow_q[j].z);
                    if (active_stk) coh_stk += std::abs(vc.w * active_stk[j].w + vc.x * active_stk[j].x + vc.y * active_stk[j].y + vc.z * active_stk[j].z);
                    if (wq) coh_step2 += std::abs(vc.w * wq[j].w + vc.x * wq[j].x + vc.y * wq[j].y + vc.z * wq[j].z);
                }
                double w_step2 = wq ? 0.30 : 0.0;
                double w_slow = std::max(0.15, 1.0 - w_stk - w_step2);
                double look_score = (w_slow * (coh_slow * inv_Nspin) +
                                     (active_stk ? w_stk * (coh_stk * inv_Nspin) : 0.0) +
                                     (wq ? w_step2 * (coh_step2 * inv_Nspin) : 0.0)) / (w_slow + w_stk + w_step2);
                double old_w = out_cand_probs[k];
                double new_w = old_w * std::exp(beta_look * look_score);
                out_cand_probs[k] = new_w;
                sum_raw_bg += (new_w - old_w);
            }

        }

        auto ensure_cand = [&](int tok) {
            for (int id : out_cand_ids) if (id == tok) return;
            out_cand_ids.push_back(tok);
            out_cand_probs.push_back(0.0);
        };
        for (int i = 0; i < n_ind; ++i) ensure_cand(ind_toks[i]);
        for (int i = 0; i < n_ep; ++i) ensure_cand(ep_toks[i]);
        for (int r = 0; r < K_CLASS_REP; ++r) {
            int rv = class_rep_tok[best_next_c * K_CLASS_REP + r];
            if (rv < 0) break;
            ensure_cand(rv);
        }

        auto get_ep_prob = [&](int v) -> double {
            if (ep_sum_w <= 0.0) return 0.0;
            for (int i = 0; i < n_ep; ++i) if (ep_toks[i] == v) return eff_ep * (ep_weights[i] / ep_sum_w);
            return 0.0;
        };
        auto get_ind_prob = [&](int v) -> double {
            if (ind_sum_w <= 0.0) return 0.0;
            for (int i = 0; i < n_ind; ++i) if (ind_toks[i] == v) return eff_ind * (ind_weights[i] / ind_sum_w);
            return 0.0;
        };

        for (size_t k = 0; k < out_cand_ids.size(); ++k) {
            int cv_tok = out_cand_ids[k];
            double p_lex_k = (static_cast<int>(k) < n_lex_cands && sum_raw_bg > 0.0)
                                 ? (eff_lex * (out_cand_probs[k] / sum_raw_bg))
                                 : 0.0;
            double p_q_k = (word_class[cv_tok] == best_next_c)
                               ? (eff_quot * std::min(0.25, best_c_prob * p_uni[cv_tok] * K_top))
                               : 0.0;
            out_cand_probs[k] = p_lex_k + get_ind_prob(cv_tok) + get_ep_prob(cv_tok) + p_q_k + eff_uni * p_uni[cv_tok];
        }

        // Advance session rings
        st.ep_ring[t & (SessionState::EP_WIN - 1)] = u;
        int ind_slot = t & (SessionState::IND_WIN - 1);
        st.ind_tok_ring[ind_slot] = u;
        std::copy(st.composite_q.begin(), st.composite_q.end(), &st.ctx_ring[ind_slot * N_spin]);
        st.t++;
    }
};

// Exact C++ realization of PMADLean/Functor.lean:
// 1. weightedSpinorBarycenter (Theorem 2 & 3): computes mu_j in SU(2)^{N_spin} minimizing colimitPushoutEnergy
// 2. SubspaceHyperAngle & CLVComplianceFloor (Theorem 4): computes eps_clv = alpha * cot(theta_clv) > 0
// 3. exact_functor_commutes_on_spinors (Theorem 1): evaluates full N_spin-channel rotor closure
//    across all active cartridges (personal, kimina, reasoning) on vague/multi-domain queries.
inline void apply_functorial_colimit_reweight(
    const std::unordered_map<std::string, std::unique_ptr<PMADCartridge>>& cartridges,
    const std::unordered_map<std::string, double>& cart_weight,
    const std::unordered_map<std::string, SessionState>& sessions,
    int last_tok,
    std::unordered_map<int, double>& pooled_scores,
    double alpha_clv = 0.25) {

    if (cartridges.empty() || pooled_scores.empty()) return;

    int N_sp = 0;
    for (const auto& kv : cartridges) {
        if (cart_weight.at(kv.first) >= 1e-4) {
            N_sp = kv.second->N_spin;
            break;
        }
    }
    if (N_sp <= 0) return;
    const double inv_N = 1.0 / static_cast<double>(N_sp);

    // 1. Compute weightedSpinorBarycenter mu_j & CLV subspace hyper-angle cosine r_clv
    std::vector<Quat> mu_q(N_sp, {0.0, 0.0, 0.0, 0.0});
    double clv_cos_acc = 0.0;
    double active_w_sum = 0.0;

    for (const auto& kv : cartridges) {
        double wc = cart_weight.at(kv.first);
        if (wc < 1e-4) continue;
        const auto& st = sessions.at(kv.first);
        if (static_cast<int>(st.composite_q.size()) < N_sp) continue;

        active_w_sum += wc;
        for (int j = 0; j < N_sp; ++j) {
            const Quat& qj = st.composite_q[j];
            double dot = mu_q[j].w * qj.w + mu_q[j].x * qj.x + mu_q[j].y * qj.y + mu_q[j].z * qj.z;
            double sgn = (dot < 0.0) ? -1.0 : 1.0;
            mu_q[j].w += wc * sgn * qj.w;
            mu_q[j].x += wc * sgn * qj.x;
            mu_q[j].y += wc * sgn * qj.y;
            mu_q[j].z += wc * sgn * qj.z;

            clv_cos_acc += wc * std::abs(st.fast_q[j].w * st.slow_q[j].w +
                                         st.fast_q[j].x * st.slow_q[j].x +
                                         st.fast_q[j].y * st.slow_q[j].y +
                                         st.fast_q[j].z * st.slow_q[j].z);
        }
    }
    if (active_w_sum <= 1e-12) return;
    for (int j = 0; j < N_sp; ++j) {
        mu_q[j] = q_norm(mu_q[j]);
    }

    // SubspaceHyperAngle theta_clv & CLVComplianceFloor eps_clv = alpha * cot(theta_clv)
    double r_clv = std::max(1e-4, std::min(1.0 - 1e-4, (clv_cos_acc / active_w_sum) * inv_N));
    double eps_clv = alpha_clv * (r_clv / std::sqrt(std::max(1e-8, 1.0 - r_clv * r_clv)));

    // 2. Score each candidate token across all N_spin channels for:
    //    (a) CLV-regularized colimit barycenter alignment: (1 + eps_clv) * <q(v), mu>
    //    (b) Full N_spin-channel functorial rotor closure across active cartridges
    std::vector<Quat> ref_rot(N_sp, {1.0, 0.0, 0.0, 0.0});
    for (auto& pr : pooled_scores) {
        int v_cand = pr.first;
        double bary_ov = 0.0;
        double rotor_closure = 0.0;
        bool has_ref = false;

        for (const auto& kv : cartridges) {
            double wc = cart_weight.at(kv.first);
            if (wc < 1e-4) continue;
            const auto& cart = *kv.second;
            if (cart.N_spin != N_sp) continue;

            int vc = std::max(0, std::min(cart.V - 1, v_cand));
            int uc = std::max(0, std::min(cart.V - 1, last_tok));
            const Quat* vq = &cart.word_spin[static_cast<size_t>(vc) * N_sp];
            const Quat* uq = &cart.word_spin[static_cast<size_t>(uc) * N_sp];

            double cart_bary = 0.0;
            double cart_rot_ov = 0.0;
            for (int j = 0; j < N_sp; ++j) {
                cart_bary += std::abs(vq[j].w * mu_q[j].w + vq[j].x * mu_q[j].x +
                                      vq[j].y * mu_q[j].y + vq[j].z * mu_q[j].z);
                Quat rot = q_mul(vq[j], q_conj(uq[j]));
                if (!has_ref) {
                    ref_rot[j] = rot;
                    cart_rot_ov += 1.0;
                } else {
                    cart_rot_ov += std::abs(rot.w * ref_rot[j].w + rot.x * ref_rot[j].x +
                                            rot.y * ref_rot[j].y + rot.z * ref_rot[j].z);
                }
            }
            has_ref = true;
            bary_ov += wc * (cart_bary * inv_N);
            rotor_closure += wc * (cart_rot_ov * inv_N);
        }

        double colimit_gain = (1.0 + eps_clv) * (bary_ov / active_w_sum) +
                              0.45 * (rotor_closure / active_w_sum);
        pr.second *= std::exp(colimit_gain);
    }
}

    // Functorial Projection F : C_source -> C_target (PMADLean/Functor.lean):
    // Maps a realized token sequence onto the top-K nearest episodes in `target`
    // via parameterized H-harmonic SU(2)^{N_spin} geodesic spinor resonance
    // (scalar dot-product Chebyshev recurrence over flat Quat16 CSR pools).
    inline std::vector<std::pair<double, uint32_t>> functor_project_episodes(
        const PMADCartridge& target,
        const std::vector<int>& reply_tokens,
        size_t top_k = 3,
        int h_harm = 1) {

        std::vector<std::pair<double, uint32_t>> scored;
        size_t P = target.num_episodes();
        if (P == 0 || reply_tokens.empty()) return scored;

        h_harm = std::max(1, std::min(64, h_harm));
        double harm_w[64] = {0.0};
        double w_sum = 0.0;
        for (int h = 0; h < h_harm; ++h) {
            harm_w[h] = 1.0 / static_cast<double>(h + 1);
            w_sum += harm_w[h];
        }
        for (int h = 0; h < h_harm; ++h) harm_w[h] /= w_sum;

        const int N_sp = target.N_spin;
        const double inv_N = 1.0 / static_cast<double>(N_sp);
        std::vector<int> q_chain;
        std::vector<Quat> reply_q = target.compute_cue_spinor(
            reply_tokens.data(), reply_tokens.size(), &q_chain);

        scored.reserve(P);
        for (uint32_t p = 0; p < static_cast<uint32_t>(P); ++p) {
            const Quat16* attr = &target.ep_spin_pool[static_cast<size_t>(p) * N_sp];

            double zr[64] = {0.0};
            double zi[64] = {0.0};
            for (int j = 0; j < N_sp; ++j) {
                Quat aj = q_from_16(attr[j]);
                Quat dq = q_mul(reply_q[j], q_conj(aj));
                double c1 = dq.w;
                double s1 = std::sqrt(dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
                double ch = c1, sh = s1;
                zr[0] += ch; zi[0] += sh;
                for (int h = 1; h < h_harm; ++h) {
                    double nc = ch * c1 - sh * s1;
                    double ns = sh * c1 + ch * s1;
                    ch = nc; sh = ns;
                    zr[h] += ch; zi[h] += sh;
                }
            }
            double sp = 0.0;
            for (int h = 0; h < h_harm; ++h) {
                double re = zr[h] * inv_N;
                double im = zi[h] * inv_N;
                sp += harm_w[h] * (re * re + im * im);
            }
            scored.push_back({sp, p});
        }
        size_t keep = std::min(top_k, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        scored.resize(keep);
        return scored;
    }
} // namespace pmad
