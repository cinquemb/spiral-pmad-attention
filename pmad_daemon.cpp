// pmad_daemon.cpp
// Multi-cartridge streaming Spiral-PMAD-SpinorMoE daemon built directly on spiral_pmad_engine.hpp
//
// Compile:
//   g++ -O3 -march=native -std=c++17 pmad_daemon.cpp -o pmad_daemon
//
// Interactive / Pipe Commands (one per line on stdin):
//   LOAD <name> <path.pmad>                  -> Loads a distilled open-weights or domain .pmad cartridge
//   INIT <name> <V> [N_osc]                  -> Initializes a fresh online-learning cartridge
//   LIST                                     -> Lists all loaded cartridges, vocab sizes, and RAM usage
//   LEARN <name> <id1> <id2> ...             -> Continually ingests tokens into cartridge <name> (0 backprop)
//   SAVE <name> <path.pmad>                  -> Persists updated cartridge state to disk
//   SCORE <name> <id1> <id2> ...             -> Computes causal PPL & Top-1/Top-5 on token sequence
//   PREDICT <max_new> <temp> <id1> <id2> ... -> Multi-cartridge ensemble generation across all loaded cartridges
//   QUIT                                     -> Exits cleanly

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdio>

#include "spiral_pmad_engine.hpp"

template <typename T>
size_t vec_bytes(const std::vector<T>& v) {
    return v.capacity() * sizeof(T);
}

size_t cartridge_mem_bytes(const pmad::PMADCartridge& c) {
    return vec_bytes(c.word_spin) + vec_bytes(c.expert_spin) +
           vec_bytes(c.sideband_rot) + vec_bytes(c.exp_sb_rot) + vec_bytes(c.skip_sb_rot) +
           vec_bytes(c.class_trans) + vec_bytes(c.class_row_sum) +
           vec_bytes(c.class_rep_tok) + vec_bytes(c.class_rep_prob) +
           vec_bytes(c.adj_row_ptr) + vec_bytes(c.adj_tok) + vec_bytes(c.adj_weight) +
           vec_bytes(c.ng_tok) + vec_bytes(c.ng_cnt) + vec_bytes(c.ng_tot_cnt) +
           vec_bytes(c.word_total_out) + vec_bytes(c.word_class) + vec_bytes(c.p_uni);
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::unordered_map<std::string, std::unique_ptr<pmad::PMADCartridge>> cartridges;
    std::mt19937 rng(2026);
    std::vector<std::vector<uint64_t>> tok_word_hashes;


    // Optional CLI preload: ./pmad_daemon name1:path1.pmad name2:path2.pmad
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto pos = arg.find(':');
        if (pos != std::string::npos) {
            std::string name = arg.substr(0, pos);
            std::string path = arg.substr(pos + 1);
            auto cart = std::make_unique<pmad::PMADCartridge>();
            if (cart->load_pmad(path, name)) {
                cartridges[name] = std::move(cart);
            }
        }
    }

    std::cout << "{\"status\":\"ready\",\"loaded\":" << cartridges.size() << "}\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "QUIT" || cmd == "EXIT") {
            std::cout << "{\"status\":\"bye\"}\n" << std::flush;
            break;
        } else if (cmd == "LOAD") {
            std::string name, path;
            iss >> name >> path;
            auto cart = std::make_unique<pmad::PMADCartridge>();
            if (cart->load_pmad(path, name)) {
                size_t mb = cartridge_mem_bytes(*cart) / (1024 * 1024);
                int v = cart->V;
                cartridges[name] = std::move(cart);
                std::cout << "{\"status\":\"ok\",\"cmd\":\"LOAD\",\"name\":\"" << name
                          << "\",\"V\":" << v << ",\"mem_mb\":" << mb << "}\n" << std::flush;
            } else {
                std::cout << "{\"status\":\"error\",\"msg\":\"failed to load " << path << "\"}\n" << std::flush;
            }
        } else if (cmd == "INIT") {
            std::string name;
            int V = 32768, N_osc = 128;
            iss >> name >> V;
            if (iss >> N_osc) {}
            auto cart = std::make_unique<pmad::PMADCartridge>();
            cart->name = name;
            cart->init_fresh(V, N_osc);
            size_t mb = cartridge_mem_bytes(*cart) / (1024 * 1024);
            cartridges[name] = std::move(cart);
            std::cout << "{\"status\":\"ok\",\"cmd\":\"INIT\",\"name\":\"" << name
                      << "\",\"V\":" << V << ",\"mem_mb\":" << mb << "}\n" << std::flush;
        } else if (cmd == "LIST") {
            std::cout << "{\"status\":\"ok\",\"cartridges\":[";
            bool first = true;
            for (const auto& kv : cartridges) {
                if (!first) std::cout << ",";
                first = false;
                std::cout << "{\"name\":\"" << kv.first << "\",\"V\":" << kv.second->V
                          << ",\"mem_mb\":" << (cartridge_mem_bytes(*kv.second) / (1024 * 1024)) << "}";
            }
            std::cout << "]}\n" << std::flush;
        } else if (cmd == "LEARN") {
            std::string name;
            iss >> name;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::vector<int> toks;
            int id = 0;
            while (iss >> id) toks.push_back(id);
            it->second->ingest_tokens(toks);
            std::cout << "{\"status\":\"ok\",\"cmd\":\"LEARN\",\"name\":\"" << name
                      << "\",\"tokens\":" << toks.size() << "}\n" << std::flush;
        } else if (cmd == "CLEAR_EPISODES") {
            std::string name;
            iss >> name;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            
            it->second->clear_episodes();
            std::cout << "{\"status\":\"ok\",\"cmd\":\"CLEAR_EPISODES\",\"name\":\"" << name << "\"}\n" << std::flush;
        } else if (cmd == "TRUNCATE_EPISODES") {
            std::string name;
            size_t p_keep = 0;
            iss >> name >> p_keep;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            it->second->truncate_episodes(p_keep);
            std::cout << "{\"status\":\"ok\",\"cmd\":\"TRUNCATE_EPISODES\",\"name\":\"" << name
                      << "\",\"episodes\":" << it->second->num_episodes() << "}\n" << std::flush;
        } else if (cmd == "COUNT_EPISODES") {
            std::string name;
            iss >> name;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::cout << "{\"status\":\"ok\",\"cmd\":\"COUNT_EPISODES\",\"episodes\":"
                      << it->second->num_episodes() << "}\n" << std::flush;
        } else if (cmd == "LEARN_STREAM") {
            std::string name;
            iss >> name;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::vector<int> toks;
            int id = 0;
            while (iss >> id) toks.push_back(id);
            it->second->ingest_tokens(toks, 1.0, false);
            if (it->second->online_bigrams.size() >= 65536) {
                it->second->flush_online_to_csr(128);
            }
            std::cout << "{\"status\":\"ok\",\"cmd\":\"LEARN_STREAM\"}\n" << std::flush;
        } else if (cmd == "MERGE") {
            std::string dst_name, src_name;
            iss >> dst_name >> src_name;
            auto it_d = cartridges.find(dst_name);
            auto it_s = cartridges.find(src_name);
            if (it_d == cartridges.end() || it_s == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            it_d->second->merge_from(*it_s->second);
            std::cout << "{\"status\":\"ok\",\"cmd\":\"MERGE\",\"dst\":\"" << dst_name
                      << "\",\"src\":\"" << src_name << "\"}\n" << std::flush;
        } else if (cmd == "LEARN_QA") {
            std::string name;
            iss >> name;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::vector<int> toks;
            int id = 0;
            while (iss >> id) toks.push_back(id);
            auto& c = *it->second;
            c.ingest_tokens(toks, 1.0, false); // Train parametric weights once
            if (toks.size() >= 8 && toks.size() <= 2048) {
                // Compute cue spinor over the Question prefix (up to "\nAnswer:")
                int colon_tok = toks[1];
                size_t q_end = toks.size();
                for (size_t i = 2; i + 1 < toks.size(); ++i) {
                    if (toks[i] == colon_tok) { q_end = i + 1; break; }
                }
                auto raw_cue = c.compute_cue_spinor(toks.data(), q_end);
                std::vector<pmad::Quat16> q16_cue(raw_cue.size());
                for (size_t j = 0; j < raw_cue.size(); ++j) q16_cue[j] = pmad::q_to_16(raw_cue[j]);

                // Store FULL Question + Answer tokens so tok_to_episodes indexes Question keywords
                // AND ep_ctx provides a complete 1-shot Q&A example!
                std::vector<int> clamped_toks;
                clamped_toks.reserve(toks.size());
                for (int tk : toks) clamped_toks.push_back(std::max(0, std::min(c.V - 1, tk)));
                c.append_episode(q16_cue, clamped_toks.data(), clamped_toks.size());
            }
            std::cout << "{\"status\":\"ok\",\"cmd\":\"LEARN_QA\",\"name\":\"" << name
                      << "\",\"tokens\":" << toks.size() << "}\n" << std::flush;

       } else if (cmd == "DISTILL_BATCH") {
            // Format: DISTILL_BATCH <name> <scale> <n_triples> <u0> <v0> <w0> ... | <n_seq> <t0> <t1> ... <top1_0> <top1_1> ...
            std::string name;
            double scale = 4.0;
            int n_triples = 0;
            iss >> name >> scale >> n_triples;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            auto& c = *it->second;
            for (int i = 0; i < n_triples; ++i) {
                int u = 0, v = 0;
                double prob = 0.0;
                iss >> u >> v >> prob;
                if (u >= 0 && u < c.V && v >= 0 && v < c.V && prob > 1e-5) {
                    double w_add = prob * scale;
                    uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v);
                    c.online_bigrams[key] += w_add;
                    c.word_total_out[u] += w_add;
                    c.p_uni[v] += prob / static_cast<double>(std::max(100000, c.V));
                }
            }
            std::string sep;
            int n_seq = 0;
            if ((iss >> sep >> n_seq) && sep == "|" && n_seq > 0) {
                std::vector<int> seq_u(n_seq), seq_top1(n_seq);
                for (int i = 0; i < n_seq; ++i) iss >> seq_u[i];
                for (int i = 0; i < n_seq; ++i) iss >> seq_top1[i];
                for (int pos = 2; pos < n_seq; ++pos) {
                    int v1 = seq_top1[pos];
                    if (v1 < 0 || v1 >= c.V) continue;
                    uint32_t h3 = static_cast<uint32_t>(seq_u[pos]) * 2654435761u;
                    h3 = (h3 * 1315423911u) ^ (static_cast<uint32_t>(seq_u[pos - 1]) * 2246822519u + 2u);
                    h3 = (h3 * 1315423911u) ^ (static_cast<uint32_t>(seq_u[pos - 2]) * 2246822519u + 3u);
                    c.record_basin(static_cast<int>(h3 & (pmad::PMADCartridge::NGRAM_BASINS - 1)), v1);
                    if (pos >= 3) {
                        uint32_t h4 = (h3 * 1315423911u) ^ (static_cast<uint32_t>(seq_u[pos - 3]) * 2246822519u + 4u);
                        c.record_basin(static_cast<int>(h4 & (pmad::PMADCartridge::NGRAM_BASINS - 1)), v1);
                    }
                }
            }
            // Periodically merge online_bigrams into CSR so hash map stays tiny (< 5 MB)
            if (c.online_bigrams.size() >= 65536) {
                c.flush_online_to_csr(64);
            }
            std::cout << "{\"status\":\"ok\",\"cmd\":\"DISTILL_BATCH\"}\n" << std::flush;

        } else if (cmd == "SAVE") {
            std::string name, path;
            iss >> name >> path;
            auto it = cartridges.find(name);
            if (it != cartridges.end()) {
                it->second->flush_online_to_csr(128);
                it->second->rebuild_quotient_classes();
                it->second->rebuild_hub_roles();
                if (it->second->save_pmad(path)) {
                    std::cout << "{\"status\":\"ok\",\"cmd\":\"SAVE\",\"path\":\"" << path << "\"}\n" << std::flush;
                } else {
                    std::cout << "{\"status\":\"error\",\"msg\":\"save failed\"}\n" << std::flush;
                }
            } else {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
            }

        } else if (cmd == "SCORE") {
            std::string name;
            iss >> name;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::vector<int> toks;
            int id = 0;
            while (iss >> id) toks.push_back(id);
            if (toks.size() < 2) {
                std::cout << "{\"status\":\"error\",\"msg\":\"need >= 2 tokens\"}\n" << std::flush;
                continue;
            }
            auto& c = *it->second;
            pmad::SessionState st;
            st.reset(c.N_spin);

            // Track touched word_spin rows so closed-loop backaction matches bench_19
            // within each sequence without leaking across independent SCORE queries
            std::unordered_map<int, std::vector<pmad::Quat>> saved_spin_rows;

            double nll = 0.0;
            int t1 = 0, t5 = 0;
            std::vector<int> c_ids;
            std::vector<double> c_probs;
            for (size_t t = 0; t + 1 < toks.size(); ++t) {
                int tgt = std::max(0, std::min(c.V - 1, toks[t + 1]));
                double eff_uni = 0.015;
                c.step_and_score(st, toks[t], c_ids, c_probs, eff_uni);
                double p_tgt = eff_uni * c.p_uni[tgt];
                for (size_t k = 0; k < c_ids.size(); ++k) {
                    if (c_ids[k] == tgt) { p_tgt = c_probs[k]; break; }
                }
                nll -= std::log(std::max(1e-12, p_tgt));
                int higher = 0;
                for (size_t k = 0; k < c_ids.size(); ++k) {
                    if (c_ids[k] != tgt && c_probs[k] > p_tgt) higher++;
                }
                if (higher == 0) t1++;
                if (higher < 5) t5++;

                // Closed-loop post-score spinor backaction (bench_19 Eq. Section IV-M4)
                double lock_coh = std::max(0.0, std::min(1.0, 1.0 - (eff_uni / 0.015) * 0.5));
                double eta_adapt = 0.03 * (1.0 - lock_coh);
                if (eta_adapt > 1e-4) {
                    if (saved_spin_rows.find(tgt) == saved_spin_rows.end()) {
                        const pmad::Quat* src = &c.word_spin[static_cast<size_t>(tgt) * c.N_spin];
                        saved_spin_rows[tgt].assign(src, src + c.N_spin);
                    }
                    pmad::Quat* tgt_q = &c.word_spin[static_cast<size_t>(tgt) * c.N_spin];
                    for (int j = 0; j < c.N_spin; ++j) {
                        tgt_q[j] = pmad::q_slerp_lin(tgt_q[j], st.composite_q[j], eta_adapt);
                    }
                }

                // Online fast-basin transition recording across the scored window
                uint32_t h_upd = static_cast<uint32_t>(st.hist[0]) * 2654435761u;
                st.record_fast_basin(static_cast<int>(h_upd & (pmad::SessionState::FAST_BASINS - 1)), tgt);
                int max_ord = std::min(5, static_cast<int>(t) + 1);
                for (int ord = 2; ord <= max_ord; ++ord) {
                    h_upd = (h_upd * 1315423911u) ^ (static_cast<uint32_t>(st.hist[ord - 1]) * 2246822519u + static_cast<uint32_t>(ord));
                    if (ord >= 3) {
                        st.record_fast_basin(static_cast<int>(h_upd & (pmad::SessionState::FAST_BASINS - 1)), tgt);
                    }
                }
            }

            // Restore untouched baseline word_spin rows for next SCORE call
            for (const auto& sr : saved_spin_rows) {
                pmad::Quat* dst = &c.word_spin[static_cast<size_t>(sr.first) * c.N_spin];
                std::copy(sr.second.begin(), sr.second.end(), dst);
            }

            double eval_n = static_cast<double>(toks.size() - 1);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"status\":\"ok\",\"cmd\":\"SCORE\",\"ppl\":" << std::exp(nll / eval_n)
                      << ",\"top1_pct\":" << (100.0 * t1 / eval_n)
                      << ",\"top5_pct\":" << (100.0 * t5 / eval_n) << "}\n" << std::flush;
} else if (cmd == "PREDICT" || cmd == "BEAMS" || cmd == "LEAN_BEAMS") {
            int max_new = 32;
            double temp = 0.7;
            iss >> max_new >> temp;
            std::vector<int> prompt;
            int id = 0;
            while (iss >> id) prompt.push_back(id);

            if (cartridges.empty() || prompt.empty()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"no cartridges loaded or empty prompt\"}\n" << std::flush;
                continue;
            }

            using SessionMap = std::unordered_map<std::string, pmad::SessionState>;
            SessionMap base_sessions;
            std::unordered_map<std::string, double> cart_log_ev;
            for (const auto& kv : cartridges) {
                base_sessions[kv.first].reset(kv.second->N_spin);
                cart_log_ev[kv.first] = 0.0;
            }

            // Prime all cartridges on the prompt & accumulate Bayesian log-evidence per cartridge
            std::vector<int> c_ids;
            std::vector<double> c_probs;
            for (size_t p = 0; p + 1 < prompt.size(); ++p) {
                int next_p = prompt[p + 1];
                for (const auto& kv : cartridges) {
                    const auto& cart = *kv.second;
                    double eu = 0.015;
                    cart.step_and_score(base_sessions[kv.first], prompt[p], c_ids, c_probs, eu);
                    int clamped_next = std::max(0, std::min(cart.V - 1, next_p));
                    double p_match = eu * cart.p_uni[clamped_next];
                    for (size_t k = 0; k < c_ids.size(); ++k) {
                        if (c_ids[k] == clamped_next) { p_match = c_probs[k]; break; }
                    }
                    cart_log_ev[kv.first] += std::log(std::max(1e-9, p_match));
                }
            }

            // Softmax over prompt log-evidence to compute sharp cartridge routing weights
            double max_ev = -1e30;
            for (const auto& kv : cart_log_ev) max_ev = std::max(max_ev, kv.second);
            std::unordered_map<std::string, double> cart_weight;
            double sum_w = 0.0;
            for (const auto& kv : cart_log_ev) {
                double w = std::exp(std::max(-30.0, kv.second - max_ev));
                cart_weight[kv.first] = w;
                sum_w += w;
            }
            for (auto& kv : cart_weight) kv.second /= std::max(1e-12, sum_w);
            bool episode_completed = false;
            
            // Helper: Dynamic Rolling-Context Phase-Annealed Attractor Retrieval
            // with Monotonic Causal Order Phase Cursor (prevents jumping backward or skipping ahead)
            auto apply_dynamic_attractor_guidance = [&](int step_idx,
                                                        const std::vector<int>& prompt_toks,
                                                        const std::vector<int>& gen_so_far,
                                                        std::unordered_map<int, double>& scores_out) {

                // Keep original question anchor + most recent 16 generated tokens
                std::vector<int> anchored_ctx = prompt_toks;
                size_t g_start = (gen_so_far.size() > 16) ? (gen_so_far.size() - 16) : 0;
                anchored_ctx.insert(anchored_ctx.end(), gen_so_far.begin() + g_start, gen_so_far.end());

                for (const auto& kv : cartridges) {
                    const auto& cart = *kv.second;
                    double w_cart = cart_weight[kv.first];
                    const size_t P_bank = cart.num_episodes();
                    if (w_cart < 1e-4 || P_bank == 0) continue;

                    // Uncapped Shannon-Nyquist harmonic resolution & logarithmic relaxation budget with early convergence exit
                    const int H_harm = std::max(1, static_cast<int>(std::ceil(std::log2(static_cast<double>(std::max<size_t>(2, P_bank))))));
                    const int max_rsteps = std::min(24, std::max(8, static_cast<int>(6.0 + 2.0 * std::log2(std::max<size_t>(2, P_bank)))));
                    std::vector<double> harm_w(H_harm, 0.0);
                    double hw_sum = 0.0;
                    for (int h = 0; h < H_harm; ++h) {
                        harm_w[h] = 1.0 / static_cast<double>(h + 1);
                        hw_sum += harm_w[h];
                    }
                    for (int h = 0; h < H_harm; ++h) harm_w[h] /= hw_sum;

                    const int N_sp = cart.N_spin;
                    const double inv_N = 1.0 / static_cast<double>(N_sp);
                    std::vector<int> q_chain;
                    std::vector<pmad::Quat> phi_q = cart.compute_cue_spinor(anchored_ctx.data(), anchored_ctx.size(), &q_chain);
                    std::vector<uint32_t> cand_eps = cart.candidate_episodes(q_chain, 96);
                    const size_t C_sz = cand_eps.size();
                    if (C_sz == 0) continue;

                    std::vector<double> ep_scores(C_sz, 0.0), pi_p(C_sz, 0.0), chain_scores(C_sz, 0.0);

                    // Symmetric F1 subword-chain overlap against episode's declaration header
                    for (size_t ci = 0; ci < C_sz; ++ci) {
                        uint32_t p = cand_eps[ci];
                        uint32_t ep_beg = cart.ep_row_ptr[p];
                        uint32_t ep_end = cart.ep_row_ptr[p + 1];
                        size_t ep_len = ep_end - ep_beg;
                        const int32_t* ep_toks = &cart.ep_tok_pool[ep_beg];

                        size_t header_end = std::min<size_t>(32, ep_len);
                        size_t ep_header_cnt = 0;
                        for (size_t ei = 0; ei < header_end; ++ei) {
                            int et = ep_toks[ei];
                            if (ei >= 3 && cart.p_uni[et] > 0.004) { header_end = ei; break; }
                            if (cart.p_uni[et] <= 0.012) ep_header_cnt++;
                        }
                        size_t search_lim = gen_so_far.empty() ? header_end : ep_len;
                        int best_run = 0;
                        for (size_t qi = 0; qi < q_chain.size(); ++qi) {
                            for (size_t ei = 0; ei < search_lim; ++ei) {
                                int run = 0;
                                while (qi + run < q_chain.size() && ei + run < search_lim &&
                                       q_chain[qi + run] == ep_toks[ei + run]) {
                                    run++;
                                }
                                if (run > best_run) best_run = run;
                            }
                        }
                        double denom = static_cast<double>(q_chain.size() + std::max<size_t>(1, ep_header_cnt));
                        chain_scores[ci] = (best_run > 0) ? (2.0 * static_cast<double>(best_run) / denom) : 0.0;
                    }

                    // Dynamic annealed relaxation steps over candidate attractors
                    std::vector<double> zr(H_harm, 0.0), zi(H_harm, 0.0);
                    double beta = 28.0;
                    for (int rstep = 0; rstep < max_rsteps; ++rstep) {
                        double max_s = -1e30;
                        for (size_t ci = 0; ci < C_sz; ++ci) {
                            uint32_t p = cand_eps[ci];
                            if ((static_cast<size_t>(p) + 1) * N_sp > cart.ep_spin_pool.size()) continue;
                            const pmad::Quat16* attr = &cart.ep_spin_pool[static_cast<size_t>(p) * N_sp];
                            std::fill(zr.begin(), zr.end(), 0.0);
                            std::fill(zi.begin(), zi.end(), 0.0);
                            for (int j = 0; j < N_sp; ++j) {
                                pmad::Quat dq = pmad::q_mul(phi_q[j], pmad::q_conj(pmad::q_from_16(attr[j])));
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
                            double sp = 0.0;
                            for (int h = 0; h < H_harm; ++h) {
                                double re = zr[h] * inv_N;
                                double im = zi[h] * inv_N;
                                sp += harm_w[h] * (re * re + im * im);
                            }
                            ep_scores[ci] = 0.25 * sp + 0.75 * chain_scores[ci];
                            max_s = std::max(max_s, ep_scores[ci]);
                        }
                        double pi_sum = 0.0;
                        for (size_t ci = 0; ci < C_sz; ++ci) {
                            pi_p[ci] = std::exp(std::min(40.0, beta * (ep_scores[ci] - max_s)));
                            pi_sum += pi_p[ci];
                        }
                        for (size_t ci = 0; ci < C_sz; ++ci) pi_p[ci] /= std::max(1e-12, pi_sum);

                        double max_shift = 0.0;
                        for (size_t ci = 0; ci < C_sz; ++ci) {
                            if (pi_p[ci] < 0.05) continue;
                            uint32_t p = cand_eps[ci];
                            const pmad::Quat16* attr = &cart.ep_spin_pool[static_cast<size_t>(p) * N_sp];
                            double step_alpha = std::min(0.45, 0.25 * pi_p[ci]);
                            for (int j = 0; j < N_sp; ++j) {
                                pmad::Quat old_q = phi_q[j];
                                phi_q[j] = pmad::q_slerp_lin(phi_q[j], pmad::q_from_16(attr[j]), step_alpha);

                                double dq_shift = std::abs(phi_q[j].w - old_q.w) + std::abs(phi_q[j].x - old_q.x) +
                                                  std::abs(phi_q[j].y - old_q.y) + std::abs(phi_q[j].z - old_q.z);
                                max_shift = std::max(max_shift, dq_shift);
                            }
                        }
                        if (max_shift < 1e-4) break; // Early exit once phase trajectory locks onto attractor
                        beta = std::min(250.0, beta * 1.25);
                    }

                    // Causal Left-to-Right Order Alignment
                    for (size_t ci = 0; ci < C_sz; ++ci) {
                        if (pi_p[ci] < 0.12) continue;
                        uint32_t p = cand_eps[ci];
                        uint32_t ep_beg = cart.ep_row_ptr[p];
                        uint32_t ep_end = cart.ep_row_ptr[p + 1];
                        size_t ep_len = ep_end - ep_beg;
                        if (ep_len == 0) continue;
                        const int32_t* toks = &cart.ep_tok_pool[ep_beg];

                        if (step_idx == 0) {
                            scores_out[toks[0]] += w_cart * pi_p[ci] * 35.0;
                            if (ep_len > 1) scores_out[toks[1]] += w_cart * pi_p[ci] * 12.0;
                            continue;
                        }

                        size_t best_next_idx = std::min(ep_len - 1, static_cast<size_t>(step_idx));
                        int best_suffix_len = 0;
                        double best_align_score = -1.0;

                        for (size_t end_i = 0; end_i + 1 < ep_len; ++end_i) {
                            int match_len = 0;
                            while (match_len < static_cast<int>(gen_so_far.size()) &&
                                   match_len <= static_cast<int>(end_i) &&
                                   toks[end_i - match_len] == gen_so_far[gen_so_far.size() - 1 - match_len]) {
                                match_len++;
                            }
                            if (match_len > 0) {
                                double order_dist = std::abs(static_cast<double>(end_i + 1) - static_cast<double>(step_idx));
                                double align_sc = static_cast<double>(match_len) * std::exp(-0.12 * order_dist);
                                if (align_sc > best_align_score) {
                                    best_align_score = align_sc;
                                    best_suffix_len = match_len;
                                    best_next_idx = end_i + 1;
                                }
                            }
                        }

                        double order_boost = (best_suffix_len > 0) ? (15.0 * best_align_score) : 6.0;
                        if (pi_p[ci] >= 0.45 && (best_next_idx >= ep_len - 1 || step_idx >= static_cast<int>(ep_len))) {
                            episode_completed = true;
                        }

                        scores_out[toks[best_next_idx]] += w_cart * pi_p[ci] * order_boost;
                    }
                }
            };


            // 4-Beam Search over value-semantic SessionState maps
            struct Beam {
                double score = 0.0;
                int last_tok = 0;
                std::vector<int> tokens;
                SessionMap sessions;
            };

            const int BEAM_W = (temp <= 1e-3) ? 4 : 3;
            const int BRANCH_K = 4;
            std::vector<Beam> beams(1);
            beams[0].score = 0.0;
            beams[0].last_tok = prompt.back();
            beams[0].sessions = std::move(base_sessions);

            int tail_beg = std::max(0, static_cast<int>(prompt.size()) - 3);

            std::unordered_map<int, double> pooled_scores;
            for (int step = 0; step < max_new; ++step) {
                episode_completed = false;
                std::vector<Beam> next_beams;
                next_beams.reserve(beams.size() * BRANCH_K);

                for (size_t b = 0; b < beams.size(); ++b) {
                    pooled_scores.clear();
                    int cur_last = beams[b].last_tok;
                    for (const auto& kv : cartridges) {
                        const auto& cart = *kv.second;
                        double w_cart = cart_weight[kv.first];
                        if (w_cart < 1e-4) continue;
                        double eu = 0.015;
                        cart.step_and_score(beams[b].sessions[kv.first], cur_last, c_ids, c_probs, eu);
                        for (size_t k = 0; k < c_ids.size(); ++k) {
                            int tok_id = c_ids[k];
                            if (tok_id == cart.V - 1) continue;
                            double signal = std::max(0.0, c_probs[k] - eu * cart.p_uni[tok_id]);
                            if (signal > 0.0) {
                                pooled_scores[tok_id] += w_cart * signal;
                            }
                        }
                    }

                    // Dynamic rolling-window associative recall with monotonic causal order alignment
                    std::vector<int> rolling_ctx = prompt;
                    rolling_ctx.insert(rolling_ctx.end(), beams[b].tokens.begin(), beams[b].tokens.end());
                    apply_dynamic_attractor_guidance(step, prompt, beams[b].tokens, pooled_scores);
                    if (pooled_scores.empty()) continue;
                    
                    
                    // LEAN_MASK: When running BEAMS for formal Lean 4 synthesis, mask out tokens
                    // that have zero support in formal Lean cartridges (personal / kimina)
                    if (cmd == "LEAN_BEAMS") {
                        for (auto it_ps = pooled_scores.begin(); it_ps != pooled_scores.end(); ) {
                            int tid = it_ps->first;
                            bool in_lean_vocab = false;
                            for (const auto& kv : cartridges) {
                                if (kv.first == "personal" || kv.first == "kimina") {
                                    const auto& lc = *kv.second;
                                    if (tid >= 0 && tid < lc.V && lc.word_total_out[tid] > 0.0) {
                                        in_lean_vocab = true;
                                        break;
                                    }
                                }
                            }
                            if (!in_lean_vocab) it_ps = pooled_scores.erase(it_ps);
                            else ++it_ps;
                        }
                    }

                    
                    pmad::apply_functorial_colimit_reweight(
                        cartridges, cart_weight, beams[b].sessions, beams[b].last_tok, pooled_scores, 0.25);


                    // Penalize only the 3-token prompt boundary (`?`, `\n`, `Assistant:`)
                    for (int pr_idx = tail_beg; pr_idx < static_cast<int>(prompt.size()); ++pr_idx) {
                        auto it_pr = pooled_scores.find(prompt[pr_idx]);
                        if (it_pr != pooled_scores.end()) it_pr->second /= 2.5;
                    }

                    // 5-gram anti-cycle filter over generated tokens only
                    const auto& gen_seq = beams[b].tokens;
                    if (gen_seq.size() >= 5) {
                        size_t n_g = gen_seq.size();
                        for (size_t idx = 0; idx + 4 < n_g; ++idx) {
                            if (gen_seq[idx]     == gen_seq[n_g - 4] &&
                                gen_seq[idx + 1] == gen_seq[n_g - 3] &&
                                gen_seq[idx + 2] == gen_seq[n_g - 2] &&
                                gen_seq[idx + 3] == gen_seq[n_g - 1]) {
                                int forbidden_next = gen_seq[idx + 4];
                                auto it_f = pooled_scores.find(forbidden_next);
                                if (it_f != pooled_scores.end()) it_f->second *= 1e-4;
                            }
                        }
                    }

                    double norm_sum = 0.0;
                    std::vector<std::pair<double, int>> ranked;
                    ranked.reserve(pooled_scores.size());
                    for (const auto& pr : pooled_scores) {
                        norm_sum += pr.second;
                        ranked.push_back({pr.second, pr.first});
                    }
                    int k_keep = std::min(BRANCH_K, static_cast<int>(ranked.size()));
                    std::partial_sort(ranked.begin(), ranked.begin() + k_keep, ranked.end(),
                                      [](const auto& x, const auto& y) { return x.first > y.first; });

                    for (int m = 0; m < k_keep; ++m) {
                        double p_norm = ranked[m].first / std::max(1e-12, norm_sum);
                        double step_logp = std::log(std::max(1e-12, p_norm));
                        if (temp > 1e-3) {
                            std::uniform_real_distribution<double> u01(1e-9, 1.0 - 1e-9);
                            double gumbel = -std::log(-std::log(u01(rng)));
                            step_logp += temp * gumbel;
                        }
                        Beam nb;
                        nb.score = beams[b].score + step_logp;
                        nb.last_tok = ranked[m].second;
                        nb.tokens = beams[b].tokens;
                        nb.tokens.push_back(ranked[m].second);
                        nb.sessions = beams[b].sessions;
                        next_beams.push_back(std::move(nb));
                    }
                }

                if (next_beams.empty()) break;
                int keep_beams = std::min(BEAM_W, static_cast<int>(next_beams.size()));
                std::partial_sort(next_beams.begin(), next_beams.begin() + keep_beams, next_beams.end(),
                                  [](const Beam& a, const Beam& b) { return a.score > b.score; });
                next_beams.resize(keep_beams);
                beams = std::move(next_beams);
                if (episode_completed) break;

                
                // Information-density cutoff: halt & trim when trailing 12 tokens
                // collapse into low-entropy whitespace/punctuation filler
                if (!beams.empty() && beams[0].tokens.size() >= 12) {
                    const auto& bt = beams[0].tokens;
                    const auto& ref_cart = *cartridges.begin()->second;
                    const size_t W = 12;
                    size_t start_w = bt.size() - W;
                    int uniq_cnt = 0;
                    int content_cnt = 0;
                    for (size_t i = start_w; i < bt.size(); ++i) {
                        int tid = bt[i];
                        bool seen = false;
                        for (size_t j = start_w; j < i; ++j) {
                            if (bt[j] == tid) { seen = true; break; }
                        }
                        if (!seen) uniq_cnt++;
                        if (tid >= 0 && tid < ref_cart.V && ref_cart.p_uni[tid] <= 0.012) {
                            content_cnt++;
                        }
                    }
                    if (uniq_cnt <= 3 || content_cnt == 0) {
                        // Trim trailing non-content filler tokens back to last real content token
                        while (!beams[0].tokens.empty()) {
                            int tail_id = beams[0].tokens.back();
                            if (tail_id >= 0 && tail_id < ref_cart.V && ref_cart.p_uni[tail_id] <= 0.012) break;
                            beams[0].tokens.pop_back();
                        }
                        break;
                    }
                }

            }

            const std::vector<int>& generated = beams.empty() ? std::vector<int>{} : beams[0].tokens;

            if (cmd == "BEAMS" || cmd == "LEAN_BEAMS") {
                std::cout << "{\"status\":\"ok\",\"cmd\":\"BEAMS\",\"beams\":[";
                for (size_t b = 0; b < beams.size(); ++b) {
                    if (b > 0) std::cout << ",";
                    std::cout << "[";
                    for (size_t i = 0; i < beams[b].tokens.size(); ++i) {
                        if (i > 0) std::cout << ",";
                        std::cout << beams[b].tokens[i];
                    }
                    std::cout << "]";
                }
                std::cout << "]}\n" << std::flush;
            } else {
                const std::vector<int>& generated = beams.empty() ? std::vector<int>{} : beams[0].tokens;
            std::cout << "{\"status\":\"ok\",\"cmd\":\"PREDICT\",\"weights\":{";
            bool first_w = true;
            for (const auto& kv : cart_weight) {
                if (!first_w) std::cout << ",";
                first_w = false;
                std::cout << "\"" << kv.first << "\":" << std::fixed << std::setprecision(3) << kv.second;
            }
            std::cout << "},\"generated\":[";
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << generated[i];
            }
            std::cout << "]}\n" << std::flush;

            }

        } else if (cmd == "SCORE_ENSEMBLE") {
            std::vector<int> toks;
            int id = 0;
            while (iss >> id) toks.push_back(id);
            if (cartridges.empty() || toks.size() < 2) {
                std::cout << "{\"status\":\"error\",\"msg\":\"need loaded cartridges and >= 2 tokens\"}\n" << std::flush;
                continue;
            }

            std::unordered_map<std::string, pmad::SessionState> sessions;
            std::unordered_map<std::string, double> cart_log_ev;
            std::unordered_map<std::string, double> cart_w;
            for (const auto& kv : cartridges) {
                sessions[kv.first].reset(kv.second->N_spin);
                cart_log_ev[kv.first] = 0.0;
                cart_w[kv.first] = 1.0 / static_cast<double>(cartridges.size());
            }

            double nll = 0.0;
            int t1 = 0, t5 = 0;
            std::vector<int> c_ids;
            std::vector<double> c_probs;
            std::unordered_map<int, double> pooled_probs;

            for (size_t t = 0; t + 1 < toks.size(); ++t) {
                int tgt = toks[t + 1];
                pooled_probs.clear();
                double p_tgt_ens = 0.0;

                for (const auto& kv : cartridges) {
                    const auto& c = *kv.second;
                    double wc = cart_w[kv.first];
                    double eff_uni = 0.015;
                    c.step_and_score(sessions[kv.first], toks[t], c_ids, c_probs, eff_uni);

                    int clamped_tgt = std::max(0, std::min(c.V - 1, tgt));
                    double p_c = eff_uni * c.p_uni[clamped_tgt];
                    for (size_t k = 0; k < c_ids.size(); ++k) {
                        int cid = c_ids[k];
                        if (cid == clamped_tgt) p_c = c_probs[k];
                        if (wc >= 1e-4) pooled_probs[cid] += wc * c_probs[k];
                    }
                    p_tgt_ens += wc * p_c;
                    cart_log_ev[kv.first] += std::log(std::max(1e-9, p_c));
                }

                // Update Bayesian cartridge weights online as the question unfolds
                double max_ev = -1e30;
                for (const auto& kv : cart_log_ev) max_ev = std::max(max_ev, kv.second);
                double sum_w = 0.0;
                for (const auto& kv : cart_log_ev) {
                    double w = std::exp(std::max(-30.0, kv.second - max_ev));
                    cart_w[kv.first] = w;
                    sum_w += w;
                }
                for (auto& kv : cart_w) kv.second /= std::max(1e-12, sum_w);

                nll -= std::log(std::max(1e-12, p_tgt_ens));
                int higher = 0;
                for (const auto& pr : pooled_probs) {
                    if (pr.first != tgt && pr.second > p_tgt_ens) higher++;
                }
                if (higher == 0) t1++;
                if (higher < 5) t5++;
            }

            double eval_n = static_cast<double>(toks.size() - 1);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"status\":\"ok\",\"cmd\":\"SCORE_ENSEMBLE\",\"ppl\":" << std::exp(nll / eval_n)
                      << ",\"top1_pct\":" << (100.0 * t1 / eval_n)
                      << ",\"top5_pct\":" << (100.0 * t5 / eval_n) << "}\n" << std::flush;
} else if (cmd == "FUNCTOR_MAP") {
            std::string target_name;
            iss >> target_name;
            auto it = cartridges.find(target_name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::vector<int> r_toks;
            int id = 0;
            while (iss >> id) r_toks.push_back(id);
            auto matches = pmad::functor_project_episodes(*it->second, r_toks, 2048);
            std::cout << "{\"status\":\"ok\",\"cmd\":\"FUNCTOR_MAP\",\"matches\":[";
            for (size_t i = 0; i < matches.size(); ++i) {
                if (i > 0) std::cout << ",";
                uint32_t ep_id = matches[i].second;
                uint32_t beg = it->second->ep_row_ptr[ep_id];
                uint32_t end = it->second->ep_row_ptr[ep_id + 1];
                std::cout << "{\"score\":" << std::fixed << std::setprecision(4) << matches[i].first << ",\"tokens\":[";
                for (uint32_t k = beg; k < end; ++k) {
                    if (k > beg) std::cout << ",";
                    std::cout << it->second->ep_tok_pool[k];
                }
                std::cout << "]}";
            }
            std::cout << "]}\n" << std::flush;
        } else if (cmd == "SCORE_CHOICES") {
            int n_ch = 0;
            iss >> n_ch;
            std::vector<int> choice_ids(std::max(0, n_ch), -1);
            for (int i = 0; i < n_ch; ++i) iss >> choice_ids[i];
            std::string sep;
            iss >> sep; // "|"
            std::vector<int> prompt;
            int id = 0;
            while (iss >> id) prompt.push_back(id);
            if (cartridges.empty() || prompt.empty()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"empty prompt\"}\n" << std::flush;
                continue;
            }

            std::unordered_map<std::string, pmad::SessionState> sessions;
            std::unordered_map<std::string, double> cart_log_ev;
            for (const auto& kv : cartridges) {
                sessions[kv.first].reset(kv.second->N_spin);
                cart_log_ev[kv.first] = 0.0;
            }

            std::vector<int> c_ids;
            std::vector<double> c_probs;
            for (size_t p = 0; p + 1 < prompt.size(); ++p) {
                int next_p = prompt[p + 1];
                for (const auto& kv : cartridges) {
                    const auto& cart = *kv.second;
                    double eu = 0.015;
                    cart.step_and_score(sessions[kv.first], prompt[p], c_ids, c_probs, eu);
                    int clamped_next = std::max(0, std::min(cart.V - 1, next_p));
                    double p_match = eu * cart.p_uni[clamped_next];
                    for (size_t k = 0; k < c_ids.size(); ++k) {
                        if (c_ids[k] == clamped_next) { p_match = c_probs[k]; break; }
                    }
                    cart_log_ev[kv.first] += std::log(std::max(1e-9, p_match));
                }
            }

            double max_ev = -1e30;
            for (const auto& kv : cart_log_ev) max_ev = std::max(max_ev, kv.second);
            std::unordered_map<std::string, double> cart_weight;
            double sum_w = 0.0;
            for (const auto& kv : cart_log_ev) {
                double w = std::exp(std::max(-30.0, kv.second - max_ev));
                cart_weight[kv.first] = w;
                sum_w += w;
            }
            for (auto& kv : cart_weight) kv.second /= std::max(1e-12, sum_w);

            std::unordered_map<int, double> pooled_scores;
            int last_tok = prompt.back();
            for (const auto& kv : cartridges) {
                const auto& cart = *kv.second;
                double w_cart = cart_weight[kv.first];
                if (w_cart < 1e-4) continue;
                double eu = 0.015;
                cart.step_and_score(sessions[kv.first], last_tok, c_ids, c_probs, eu);
                for (int cid : choice_ids) {
                    int clamped_c = std::max(0, std::min(cart.V - 1, cid));
                    pooled_scores[cid] += w_cart * (eu * cart.p_uni[clamped_c]);
                }
                for (size_t k = 0; k < c_ids.size(); ++k) {
                    int tok_id = c_ids[k];
                    double signal = std::max(0.0, c_probs[k] - eu * cart.p_uni[tok_id]);
                    if (signal > 0.0) pooled_scores[tok_id] += w_cart * signal;
                }
            }
            pmad::apply_functorial_colimit_reweight(cartridges, cart_weight, sessions, last_tok, pooled_scores, 0.25);

            std::cout << "{\"status\":\"ok\",\"scores\":[";
            for (int i = 0; i < n_ch; ++i) {
                if (i > 0) std::cout << ",";
                auto it = pooled_scores.find(choice_ids[i]);
                std::cout << std::scientific << std::setprecision(6) << (it != pooled_scores.end() ? it->second : 0.0);
            }
            std::cout << "],\"weights\":{";
            bool first_w = true;
            for (const auto& kv : cart_weight) {
                if (!first_w) std::cout << ",";
                first_w = false;
                std::cout << "\"" << kv.first << "\":" << std::fixed << std::setprecision(3) << kv.second;
            }
            std::cout << "}}\n" << std::flush;
        } else if (cmd == "SPREAD_HOPS") {
            // Format: SPREAD_HOPS <cart_name> <max_hops> <id1> <id2> ...
            std::string target_name;
            int max_hops = 5;
            iss >> target_name >> max_hops;
            max_hops = std::max(1, std::min(8, max_hops));
            auto it = cartridges.find(target_name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            const auto& c = *it->second;
            std::vector<int> q_toks;
            int id = 0;
            while (iss >> id) q_toks.push_back(id);

            // Hop 0: Seed rare content tokens from the question
            std::unordered_map<int, double> cur_act;
            for (int raw_u : q_toks) {
                int u = std::max(0, std::min(c.V - 1, raw_u));
                if (c.p_uni[u] <= 0.012) {
                    cur_act[u] += -std::log(std::max(1e-9, c.p_uni[u]));
                }
            }

            auto diffuse = [&](const std::unordered_map<int, double>& src, size_t keep_k) {
                std::unordered_map<int, double> dst;
                for (const auto& kv : src) {
                    int u = kv.first;
                    double act_u = kv.second;
                    double denom = std::max(1e-9, c.word_total_out[u]);
                    uint32_t beg = c.adj_row_ptr[u];
                    uint32_t end = c.adj_row_ptr[u + 1];
                    for (uint32_t idx = beg; idx < end; ++idx) {
                        int v = c.adj_tok[idx];
                        if (c.p_uni[v] > 0.015) continue;
                        double trans_p = c.adj_weight[idx] / denom;
                        double idf_v = -std::log(std::max(1e-9, c.p_uni[v]));
                        dst[v] += act_u * trans_p * idf_v;
                    }
                }
                std::vector<std::pair<double, int>> ranked;
                ranked.reserve(dst.size());
                for (const auto& kv : dst) ranked.push_back({kv.second, kv.first});
                size_t k = std::min(keep_k, ranked.size());
                std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                std::unordered_map<int, double> pruned;
                pruned.reserve(k);
                for (size_t i = 0; i < k; ++i) pruned[ranked[i].second] = ranked[i].first;
                return pruned;
            };

            // Emit cumulative decayed activation for every hop 1..max_hops in one JSON payload
            std::unordered_map<int, double> cum_act;
            double decay = 1.0;
            std::cout << "{\"status\":\"ok\",\"cmd\":\"SPREAD_HOPS\",\"hops\":[";
            for (int h = 1; h <= max_hops; ++h) {
                size_t cap_k = (h == 1) ? 256 : 512;
                cur_act = diffuse(cur_act, cap_k);
                for (const auto& kv : cur_act) cum_act[kv.first] += decay * kv.second;
                decay *= 0.65;

                if (h > 1) std::cout << ",";
                std::cout << "[";
                bool first = true;
                for (const auto& kv : cum_act) {
                    if (!first) std::cout << ",";
                    first = false;
                    std::cout << "[" << kv.first << "," << std::scientific << std::setprecision(4) << kv.second << "]";
                }
                std::cout << "]";
            }
            std::cout << "]}\n" << std::flush;
        } else if (cmd == "UNLEARN_NEG") {
            // Format: UNLEARN_NEG <cart_name> <eta_neg> <q_len> <id0> <id1> ...
            std::string name;
            double eta_neg = 0.04;
            size_t q_len = 0;
            iss >> name >> eta_neg >> q_len;
            auto it = cartridges.find(name);
            if (it == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown cartridge\"}\n" << std::flush;
                continue;
            }
            std::vector<int> toks;
            int id = 0;
            while (iss >> id) toks.push_back(id);
            auto& c = *it->second;
            if (toks.size() <= q_len || q_len == 0) {
                std::cout << "{\"status\":\"ok\",\"cmd\":\"UNLEARN_NEG\",\"skipped\":1}\n" << std::flush;
                continue;
            }

            // Evolve fast/slow spinors through the Question + "\nAnswer:" prefix
            std::vector<pmad::Quat> fast_q(c.N_spin, {1, 0, 0, 0});
            std::vector<pmad::Quat> slow_q(c.N_spin, {1, 0, 0, 0});
            std::vector<pmad::Quat> comp_q(c.N_spin, {1, 0, 0, 0});
            const double a_fast = std::exp(-1.0 / 3.0);
            const double a_slow = std::exp(-1.0 / 28.0);
            const double mix_slow = 0.42;

            for (size_t t = 0; t < q_len; ++t) {
                int u = std::max(0, std::min(c.V - 1, toks[t]));
                const pmad::Quat* uq = &c.word_spin[static_cast<size_t>(u) * c.N_spin];
                for (int j = 0; j < c.N_spin; ++j) {
                    fast_q[j] = pmad::q_slerp_lin(pmad::q_mul(uq[j], fast_q[j]), uq[j], 1.0 - a_fast);
                    slow_q[j] = pmad::q_slerp_lin(slow_q[j], pmad::q_mul(uq[j], slow_q[j]), 1.0 - a_slow);
                    comp_q[j] = pmad::q_slerp_lin(fast_q[j], slow_q[j], mix_slow);
                }
            }

            // Repel every distractor choice token's spinor away from comp_q[j]
            // (and downweight direct CSR edge from "Answer:" colon token to first distractor token)
            int ans_colon = std::max(0, std::min(c.V - 1, toks[q_len - 1]));
            int first_neg = std::max(0, std::min(c.V - 1, toks[q_len]));
            for (uint32_t idx = c.adj_row_ptr[ans_colon]; idx < c.adj_row_ptr[ans_colon + 1]; ++idx) {
                if (c.adj_tok[idx] == first_neg) {
                    double dec = std::min(c.adj_weight[idx] * 0.5, eta_neg * 2.0);
                    c.adj_weight[idx] = std::max(1e-6, c.adj_weight[idx] - dec);
                    c.word_total_out[ans_colon] = std::max(1e-6, c.word_total_out[ans_colon] - dec);
                    break;
                }
            }

            for (size_t t = q_len; t < toks.size(); ++t) {
                int v_neg = std::max(0, std::min(c.V - 1, toks[t]));
                if (c.p_uni[v_neg] > 0.015) continue; // Only repel content tokens, not glue words
                pmad::Quat* nq = &c.word_spin[static_cast<size_t>(v_neg) * c.N_spin];
                for (int j = 0; j < c.N_spin; ++j) {
                    nq[j] = pmad::q_norm({
                        (1.0 + eta_neg) * nq[j].w - eta_neg * comp_q[j].w,
                        (1.0 + eta_neg) * nq[j].x - eta_neg * comp_q[j].x,
                        (1.0 + eta_neg) * nq[j].y - eta_neg * comp_q[j].y,
                        (1.0 + eta_neg) * nq[j].z - eta_neg * comp_q[j].z
                    });
                }
            }

            std::cout << "{\"status\":\"ok\",\"cmd\":\"UNLEARN_NEG\",\"name\":\"" << name << "\"}\n" << std::flush;
        } else if (cmd == "SCORE_MMLU_QUERY") {
            // Format: SCORE_MMLU_QUERY <pos_cart> <neg_cart_or_none> <h_harm> <q_len> <q_ids...> | <c0_len> <c0...> ...
            std::string pos_name, neg_name;
            int h_harm = 1;
            size_t q_len = 0;
            iss >> pos_name >> neg_name >> h_harm >> q_len;
            auto it_pos = cartridges.find(pos_name);
            if (it_pos == cartridges.end()) {
                std::cout << "{\"status\":\"error\",\"msg\":\"unknown pos cartridge\"}\n" << std::flush;
                continue;
            }
            auto& pos_c = *it_pos->second;
            const pmad::PMADCartridge* neg_c = nullptr;
            if (neg_name != "none") {
                auto it_neg = cartridges.find(neg_name);
                if (it_neg != cartridges.end()) neg_c = it_neg->second.get();
            }

            std::vector<int> q_toks(q_len);
            for (size_t i = 0; i < q_len; ++i) iss >> q_toks[i];
            std::string bar;
            iss >> bar; // "|"

            std::array<std::vector<int>, 4> ch_toks;
            for (int c_i = 0; c_i < 4; ++c_i) {
                size_t clen = 0;
                iss >> clen;
                ch_toks[c_i].resize(clen);
                for (size_t k = 0; k < clen; ++k) iss >> ch_toks[c_i][k];
            }

            // 1. In-memory SU(2) spinor projection over positive & negative episode banks
            auto pos_matches = pmad::functor_project_episodes(pos_c, q_toks, 2048, h_harm);
            double top1_pos = pos_matches.empty() ? 0.0 : pos_matches[0].first;

            std::vector<std::pair<double, uint32_t>> neg_matches;
            double top1_neg = 0.0;
            if (neg_c) {
                neg_matches = pmad::functor_project_episodes(*neg_c, q_toks, 2048, h_harm);
                if (!neg_matches.empty()) top1_neg = neg_matches[0].first;
            }
            
            // 2. Accumulate token-level resonance across all 128 K-checkpoints (1, 17, ..., 2033) directly in C++
            std::vector<double> t_map(pos_c.V, 0.0);
            std::array<std::array<double, 4>, 128> tres_k{};
            std::vector<int> tok_df(pos_c.V, 0);
            std::unordered_map<uint64_t, double> w_map;
            std::array<std::array<double, 4>, 128> wres_k{};
            std::array<std::vector<uint64_t>, 4> ch_whashes;
            std::unordered_map<uint64_t, int> word_df;
            for (int c_i = 0; c_i < 4; ++c_i) {
                std::vector<uint64_t> uw;
                for (int tid : ch_toks[c_i]) {
                    if (tid >= 0 && static_cast<size_t>(tid) < tok_word_hashes.size()) {
                        for (uint64_t wh : tok_word_hashes[tid]) uw.push_back(wh);
                    }
                }
                std::sort(uw.begin(), uw.end());
                uw.erase(std::unique(uw.begin(), uw.end()), uw.end());
                ch_whashes[c_i] = uw;
                for (uint64_t wh : uw) word_df[wh]++;
            }


            for (int c_i = 0; c_i < 4; ++c_i) {
                std::vector<int> uniq = ch_toks[c_i];
                std::sort(uniq.begin(), uniq.end());
                uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
                for (int tid : uniq) {
                    if (tid >= 0 && tid < pos_c.V) tok_df[tid]++;
                }
            }

            for (size_t r = 0; r < 2048; ++r) {
                if (r < pos_matches.size()) {
                    double ep_sc = pos_matches[r].first * (1.0 / (1.0 + 0.15 * static_cast<double>(r)));
                    uint32_t ep_id = pos_matches[r].second;
                    uint32_t beg = pos_c.ep_row_ptr[ep_id];
                    uint32_t end = pos_c.ep_row_ptr[ep_id + 1];
                    for (uint32_t idx = beg; idx < end; ++idx) {
                        int tid = pos_c.ep_tok_pool[idx];
                        if (tid >= 0 && tid < pos_c.V) t_map[tid] += ep_sc;
                        if (tid >= 0 && static_cast<size_t>(tid) < tok_word_hashes.size()) {
                            for (uint64_t wh : tok_word_hashes[tid]) w_map[wh] += ep_sc;
                        }
                    }
                }
                if ((r & 15u) == 0u) {
                    size_t ki = r >> 4;
                    bool past_end = (r >= pos_matches.size());
                    for (int c_i = 0; c_i < 4; ++c_i) {
                        double acc = 0.0;
                        for (int tid : ch_toks[c_i]) {
                            if (tid >= 0 && tid < pos_c.V) {
                                acc += past_end ? (t_map[tid] / std::max(1, tok_df[tid])) : t_map[tid];
                            }
                        }
                        tres_k[ki][c_i] = acc / std::max<size_t>(1, ch_toks[c_i].size());
                        double wacc = 0.0;
                        for (uint64_t wh : ch_whashes[c_i]) {
                            auto it_w = w_map.find(wh);
                            if (it_w != w_map.end()) {
                                wacc += past_end ? (it_w->second / std::max(1, word_df[wh])) : it_w->second;
                            }
                        }
                        wres_k[ki][c_i] = wacc / std::max<size_t>(1, ch_whashes[c_i].size());
                    }
                }
            }

            // Negative distractor token- & word-level resonance
            std::array<double, 4> ntres{0.0, 0.0, 0.0, 0.0};
            std::array<double, 4> nwres{0.0, 0.0, 0.0, 0.0};
            if (neg_c && !neg_matches.empty()) {
                std::vector<double> nt_map(neg_c->V, 0.0);
                std::unordered_map<uint64_t, double> nw_map;
                for (size_t r = 0; r < neg_matches.size(); ++r) {
                    double ep_sc = neg_matches[r].first * (1.0 / (1.0 + 0.15 * static_cast<double>(r)));
                    uint32_t ep_id = neg_matches[r].second;
                    uint32_t beg = neg_c->ep_row_ptr[ep_id];
                    uint32_t end = neg_c->ep_row_ptr[ep_id + 1];
                    for (uint32_t idx = beg; idx < end; ++idx) {
                        int tid = neg_c->ep_tok_pool[idx];
                        if (tid >= 0 && tid < neg_c->V) {
                            nt_map[tid] += ep_sc;
                            if (static_cast<size_t>(tid) < tok_word_hashes.size()) {
                                for (uint64_t wh : tok_word_hashes[tid]) nw_map[wh] += ep_sc;
                            }
                        }
                    }
                }
                for (int c_i = 0; c_i < 4; ++c_i) {
                    double acc = 0.0;
                    for (int tid : ch_toks[c_i]) {
                        if (tid >= 0 && tid < neg_c->V) acc += nt_map[tid];
                    }
                    ntres[c_i] = acc / std::max<size_t>(1, ch_toks[c_i].size());
                    double wacc = 0.0;
                    for (uint64_t wh : ch_whashes[c_i]) {
                        auto it_nw = nw_map.find(wh);
                        if (it_nw != nw_map.end()) wacc += it_nw->second;
                    }
                    nwres[c_i] = wacc / std::max<size_t>(1, ch_whashes[c_i].size());
                }
            }

            // Emit top-3 positive & top-3 negative episodes + tres_k + ntres in one compact JSON response
            std::cout << "{\"status\":\"ok\",\"top1_pos\":" << std::fixed << std::setprecision(6) << top1_pos
                      << ",\"top1_neg\":" << top1_neg << ",\"top3_pos\":[";
            size_t n_p3 = std::min<size_t>(3, pos_matches.size());
            for (size_t i = 0; i < n_p3; ++i) {
                if (i > 0) std::cout << ",";
                uint32_t ep_id = pos_matches[i].second;
                uint32_t beg = pos_c.ep_row_ptr[ep_id];
                uint32_t end = std::min<uint32_t>(pos_c.ep_row_ptr[ep_id + 1], beg + 80);
                std::cout << "{\"score\":" << pos_matches[i].first << ",\"tokens\":[";
                for (uint32_t k = beg; k < end; ++k) {
                    if (k > beg) std::cout << ",";
                    std::cout << pos_c.ep_tok_pool[k];
                }
                std::cout << "]}";
            }
            std::cout << "],\"top3_neg\":[";
            size_t n_n3 = std::min<size_t>(3, neg_matches.size());
            for (size_t i = 0; i < n_n3; ++i) {
                if (i > 0) std::cout << ",";
                uint32_t ep_id = neg_matches[i].second;
                uint32_t beg = neg_c->ep_row_ptr[ep_id];
                uint32_t end = std::min<uint32_t>(neg_c->ep_row_ptr[ep_id + 1], beg + 80);
                std::cout << "{\"score\":" << neg_matches[i].first << ",\"tokens\":[";
                for (uint32_t k = beg; k < end; ++k) {
                    if (k > beg) std::cout << ",";
                    std::cout << neg_c->ep_tok_pool[k];
                }
                std::cout << "]}";
            }

            
            std::cout << "],\"nwres\":[" << nwres[0] << "," << nwres[1] << "," << nwres[2] << "," << nwres[3]
                 << "],\"ntres\":[" << ntres[0] << "," << ntres[1] << "," << ntres[2] << "," << ntres[3] << "],\"wres\":[";
            for (size_t ki = 0; ki < 128; ++ki) {
                if (ki > 0) std::cout << ",";
                std::cout << "[" << wres_k[ki][0] << "," << wres_k[ki][1] << "," << wres_k[ki][2] << "," << wres_k[ki][3] << "]";
            }
            std::cout << "],\"tres\":[";
            for (size_t ki = 0; ki < 128; ++ki) {
                if (ki > 0) std::cout << ",";
                std::cout << "[" << tres_k[ki][0] << "," << tres_k[ki][1] << "," << tres_k[ki][2] << "," << tres_k[ki][3] << "]";
            }
            std::cout << "]}\n" << std::flush;

     } else if (cmd == "SET_WORD_HASHES") {
         // Format: SET_WORD_HASHES <V> <tid0> <n_h0> <h0_0> ...
         size_t v_sz = 0;
         iss >> v_sz;
         tok_word_hashes.assign(v_sz, {});
         size_t tid = 0, nh = 0;
         while (iss >> tid >> nh) {
             if (tid < v_sz) tok_word_hashes[tid].resize(nh);
             for (size_t k = 0; k < nh; ++k) {
                 uint64_t hv = 0;
                 iss >> hv;
                 if (tid < v_sz) tok_word_hashes[tid][k] = hv;
             }
         }
         std::cout << "{\"status\":\"ok\",\"cmd\":\"SET_WORD_HASHES\",\"V\":" << v_sz << "}\n" << std::flush;

      }

 else {
            std::cout << "{\"status\":\"error\",\"msg\":\"unknown command: " << cmd << "\"}\n" << std::flush;
        }
    }

    return 0;
}

