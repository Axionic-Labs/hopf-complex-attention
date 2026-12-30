// ============================================================================
// Clean-Room Flat-Arena Virtual-Loss Batched PUCT-MCTS Go Engine (9x9 & 19x19)
// ============================================================================
// Standalone zero-dependency C++20 shared library embedding `go_core.cpp`:
//   - Flat contiguous `GoNode` + `GoEdge` arena (zero per-node mallocs)
//   - Virtual-loss batched leaf collection (`B = 16..64`) with per-wave deduplication
//   - Zero-copy contiguous feature fill into `float32 [B, 14, N, N]` + `[B, 6]`
//   - Exact double-pass Tromp-Taylor terminal evaluation (zero wasted NN slots)
//   - KataGo score-utility + winrate backup: `u = winrate + score_weight * tanh(score / 20)`
//   - Root Dirichlet noise + KataGo forced-playout exploration + LCB root selection
//   - Leak-free BFS subtree compaction (`go_tree_advance_root`)
//
// Compile (Windows MinGW):
//   g++ -std=c++20 -O3 -march=native -shared cpp/go_tree.cpp -o cpp/go_tree.dll -static -static-libgcc -static-libstdc++
// Compile (Linux/H100):
//   g++ -std=c++20 -O3 -march=native -fPIC -shared cpp/go_tree.cpp -o cpp/libgo_tree.so -pthread
// ============================================================================

#define GO_CORE_NO_EXPORTS
#include "go_core.cpp"

#include <cmath>
#include <limits>
#include <random>

#ifdef _WIN32
#define GO_TREE_EXPORT extern "C" __declspec(dllexport)
#else
#define GO_TREE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace go_tree {

using go_core::GoBoard;
using go_core::MAX_PTS;
using go_core::NUM_GLOBAL_CH;
using go_core::NUM_SPATIAL_CH;

// Fast partial-board copy (copies only active 0..n_pts-1 arrays instead of full 19x19 struct!)
inline void fast_copy_board(GoBoard& dst, const GoBoard& src) noexcept {
    dst.side               = src.side;
    dst.n_pts              = src.n_pts;
    dst.pass_action        = src.pass_action;
    dst.komi               = src.komi;
    dst.use_superko        = src.use_superko;
    dst.to_move            = src.to_move;
    dst.ko_point           = src.ko_point;
    dst.consecutive_passes = src.consecutive_passes;
    dst.last_move_1        = src.last_move_1;
    dst.last_move_2        = src.last_move_2;
    dst.ply                = src.ply;
    dst.black_stones       = src.black_stones;
    dst.white_stones       = src.white_stones;
    dst.board_hash         = src.board_hash;

    const size_t n = static_cast<size_t>(src.n_pts);
    std::memcpy(dst.color, src.color, n * sizeof(int8_t));
    std::memcpy(dst.head, src.head, n * sizeof(int16_t));
    std::memcpy(dst.next_stone, src.next_stone, n * sizeof(int16_t));
    std::memcpy(dst.chain_size, src.chain_size, n * sizeof(int16_t));
    std::memcpy(dst.chain_libs, src.chain_libs, n * sizeof(go_core::Bitset361));
    if (src.use_superko) {
        dst.history = src.history;
    } else {
        dst.history.count = 0;
    }
}

struct GoEdge {
    int32_t child_idx = -1; // -1 until child node is allocated
    int16_t action    = 0;  // 0..N^2-1 or N^2 (pass)
    uint16_t pad      = 0;
    float   prior     = 0.0f;
};
static_assert(sizeof(GoEdge) == 12, "GoEdge must be 12 bytes");

struct GoNode {
    int32_t parent       = -1;
    int32_t edge_start   = 0;
    int16_t num_edges    = 0;
    int16_t action_from_parent = -1;

    uint32_t visits      = 0;
    uint32_t vloss       = 0;

    float sum_u          = 0.0f; // sum of backed-up utilities from THIS node's to_move perspective
    float sum_u2         = 0.0f; // sum of squared utilities (for LCB variance!)
    float sum_score      = 0.0f; // sum of backed-up scores from THIS node's to_move perspective

    float term_u         = 0.0f;
    float term_score     = 0.0f;

    uint8_t expanded     = 0;
    uint8_t is_terminal  = 0;
    uint8_t noise_added  = 0;
    uint8_t pad          = 0;

    inline float mean_u() const noexcept {
        return (visits > 0) ? (sum_u / static_cast<float>(visits)) : 0.0f;
    }
    inline float mean_score() const noexcept {
        return (visits > 0) ? (sum_score / static_cast<float>(visits)) : 0.0f;
    }
    inline float var_u() const noexcept {
        if (visits <= 1) return 1.0f;
        const float n = static_cast<float>(visits);
        const float m = sum_u / n;
        const float v = (sum_u2 / n) - m * m;
        return (v > 1e-6f) ? v : 1e-6f;
    }
};

struct PendingPath {
    int32_t leaf_idx = -1;
    int32_t wave_slot = -1; // index into unique wave leaves [0..n_unique-1]
    std::vector<int32_t> path;
};

struct GoTreeSession {
    GoBoard root_board;
    std::vector<GoNode> nodes;
    std::vector<GoEdge> edges;

    // Active search configuration
    int   target_sims     = 64;
    int   sims_done       = 0;
    int   batch_leaves    = 16;
    float c_puct          = 1.5f;
    float fpu_reduction   = 0.25f;
    float score_weight    = 0.15f;
    float virtual_loss    = 1.0f;
    float dirichlet_alpha = 0.0f;
    float dirichlet_eps   = 0.0f;
    float forced_playout_k = 0.0f;
    float lcb_z           = 2.0f;

    std::mt19937_64 rng{42};

    // Wave tracking (zero allocations between waves!)
    std::vector<int32_t> wave_leaf_nodes;     // unique unexpanded node indices in current wave
    std::vector<int32_t> wave_leaf_mark;      // maps node_idx -> wave_slot (or -1)
    std::vector<PendingPath> pending_paths;   // all paths in current wave needing backup
    GoBoard scratch_board;

    // Stats: [0]=sims_done, [1]=nn_leaves, [2]=nn_waves, [3]=terminal_hits, [4]=arena_nodes, [5]=subtree_reuses
    uint64_t stats[6] = {0, 0, 0, 0, 0, 0};

    GoTreeSession(int board_size, float komi, bool use_superko) {
        root_board.reset(board_size, komi, use_superko);
        nodes.reserve(16384);
        edges.reserve(131072);
        reset_arena();
    }

    void reset_arena() {
        nodes.clear();
        edges.clear();
        wave_leaf_nodes.clear();
        pending_paths.clear();
        GoNode root;
        root.parent = -1;
        root.action_from_parent = -1;
        nodes.push_back(root);
    }

    void set_position(const int8_t* flat, int to_move, float komi,
                      int ko_point, int passes, int last1, int last2, int ply) {
        root_board.set_from_array(flat, to_move, komi, ko_point, passes, last1, last2, ply);
        reset_arena();
    }

    // Leak-free BFS subtree compaction when advancing root by `action`.
    // Returns 1 if an existing child subtree was preserved, 0 if arena was reset.
    int advance_root(int action) {
        if (!root_board.play(action)) {
            return 0;
        }
        int32_t target_child = -1;
        if (!nodes.empty() && nodes[0].expanded) {
            const GoNode& r = nodes[0];
            for (int i = 0; i < r.num_edges; ++i) {
                const GoEdge& e = edges[r.edge_start + i];
                if (e.action == action && e.child_idx >= 0) {
                    target_child = e.child_idx;
                    break;
                }
            }
        }
        if (target_child < 0) {
            reset_arena();
            return 0;
        }

        // BFS compaction into fresh contiguous arena (strictly zero leaked/orphan nodes!)
        std::vector<int32_t> remap(nodes.size(), -1);
        std::vector<int32_t> bfs;
        bfs.reserve(nodes.size() / 2 + 16);
        std::vector<GoNode> new_nodes;
        std::vector<GoEdge> new_edges;
        new_nodes.reserve(nodes.size() / 2 + 16);
        new_edges.reserve(edges.size() / 2 + 64);

        remap[target_child] = 0;
        bfs.push_back(target_child);

        for (size_t q = 0; q < bfs.size(); ++q) {
            const int32_t old_idx = bfs[q];
            const GoNode& old_n = nodes[old_idx];
            if (old_n.expanded) {
                for (int i = 0; i < old_n.num_edges; ++i) {
                    const int32_t old_c = edges[old_n.edge_start + i].child_idx;
                    if (old_c >= 0 && remap[old_c] < 0) {
                        remap[old_c] = static_cast<int32_t>(bfs.size());
                        bfs.push_back(old_c);
                    }
                }
            }
        }

        new_nodes.resize(bfs.size());
        for (size_t q = 0; q < bfs.size(); ++q) {
            const int32_t old_idx = bfs[q];
            GoNode nn = nodes[old_idx];
            nn.parent = (q == 0) ? -1 : remap[nn.parent];
            if (q == 0) {
                nn.action_from_parent = -1;
                nn.noise_added = 0; // allow fresh Dirichlet noise on new root if requested
            }
            nn.vloss = 0;
            if (nn.expanded && nn.num_edges > 0) {
                const int32_t new_es = static_cast<int32_t>(new_edges.size());
                for (int i = 0; i < nn.num_edges; ++i) {
                    GoEdge ne = edges[nn.edge_start + i];
                    if (ne.child_idx >= 0) ne.child_idx = remap[ne.child_idx];
                    new_edges.push_back(ne);
                }
                nn.edge_start = new_es;
            } else {
                nn.edge_start = 0;
                nn.num_edges = 0;
            }
            new_nodes[q] = nn;
        }

        nodes.swap(new_nodes);
        edges.swap(new_edges);
        wave_leaf_nodes.clear();
        pending_paths.clear();
        ++stats[5];
        return 1;
    }

    inline float compute_utility(float winrate, float score) const noexcept {
        return winrate + score_weight * std::tanh(score / 20.0f);
    }

    void apply_dirichlet_to_root() {
        if (nodes.empty() || !nodes[0].expanded || nodes[0].noise_added) return;
        if (dirichlet_alpha <= 0.0f || dirichlet_eps <= 0.0f || nodes[0].num_edges <= 1) return;

        GoNode& r = nodes[0];
        std::gamma_distribution<float> gamma_dist(dirichlet_alpha, 1.0f);
        std::vector<float> noise(static_cast<size_t>(r.num_edges));
        float sum = 0.0f;
        for (int i = 0; i < r.num_edges; ++i) {
            const float g = std::max(1e-8f, gamma_dist(rng));
            noise[i] = g;
            sum += g;
        }
        const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(r.num_edges));
        const float eps = std::clamp(dirichlet_eps, 0.0f, 1.0f);
        for (int i = 0; i < r.num_edges; ++i) {
            GoEdge& e = edges[r.edge_start + i];
            e.prior = (1.0f - eps) * e.prior + eps * (noise[i] * inv_s);
        }
        r.noise_added = 1;
    }

    int begin_search(int num_sims, int max_batch_leaves,
                     float cpuct, float fpu_red, float sc_w, float vloss,
                     float dir_alpha, float dir_eps, float forced_k, float lcb_z_val,
                     uint64_t seed) {
        target_sims      = std::max(1, num_sims);
        sims_done        = 0;
        batch_leaves     = std::max(1, max_batch_leaves);
        c_puct           = cpuct;
        fpu_reduction    = fpu_red;
        score_weight     = sc_w;
        virtual_loss     = vloss;
        dirichlet_alpha  = dir_alpha;
        dirichlet_eps    = dir_eps;
        forced_playout_k = forced_k;
        lcb_z            = lcb_z_val;
        rng.seed(seed | 1ULL);

        stats[0] = 0;
        stats[1] = 0;
        stats[2] = 0;
        stats[3] = 0;
        stats[4] = static_cast<uint64_t>(nodes.size());

        wave_leaf_nodes.clear();
        pending_paths.clear();

        if (root_board.is_terminal()) {
            const float sc = root_board.tromp_taylor_score_relative();
            const float wr = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            nodes[0].is_terminal = 1;
            nodes[0].term_score  = sc;
            nodes[0].term_u      = compute_utility(wr, sc);
            return 1;
        }
        if (nodes[0].expanded) {
            apply_dirichlet_to_root();
        }
        return 0;
    }

    inline void backpropagate(const std::vector<int32_t>& path, float leaf_u, float leaf_score, bool revert_vloss) noexcept {
        float u = leaf_u;
        float sc = leaf_score;
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            GoNode& n = nodes[path[i]];
            if (revert_vloss && n.vloss > 0) --n.vloss;
            ++n.visits;
            n.sum_u     += u;
            n.sum_u2    += u * u;
            n.sum_score += sc;
            u  = -u;
            sc = -sc;
        }
    }

    int32_t select_edge_puct(int32_t node_idx, bool is_root) const noexcept {
        const GoNode& n = nodes[node_idx];
        const float parent_n = static_cast<float>(n.visits + n.vloss);
        const float sqrt_parent = std::sqrt(std::max(1.0f, parent_n));
        const float parent_q = (n.visits > 0) ? n.mean_u() : 0.0f;

        // First-Play Urgency (KataGo-style FPU reduction scaled by visited prior mass)
        float visited_prior = 0.0f;
        for (int i = 0; i < n.num_edges; ++i) {
            const int32_t cidx = edges[n.edge_start + i].child_idx;
            if (cidx >= 0 && (nodes[cidx].visits + nodes[cidx].vloss) > 0) {
                visited_prior += edges[n.edge_start + i].prior;
            }
        }
        const float fpu_val = parent_q - fpu_reduction * std::sqrt(std::max(0.0f, visited_prior));

        int32_t best_edge_off = 0;
        float best_score = -std::numeric_limits<float>::infinity();

        for (int i = 0; i < n.num_edges; ++i) {
            const GoEdge& e = edges[n.edge_start + i];
            const int32_t cidx = e.child_idx;
            uint32_t cv = 0, cvl = 0;
            float q_from_parent = fpu_val;

            if (cidx >= 0) {
                const GoNode& cn = nodes[cidx];
                cv  = cn.visits;
                cvl = cn.vloss;
                const uint32_t eff_n = cv + cvl;
                if (eff_n > 0) {
                    // Virtual loss penalizes the child from parent's perspective (raises child's own sum_u)
                    const float eff_child_u = (cn.sum_u + static_cast<float>(cvl) * virtual_loss) / static_cast<float>(eff_n);
                    q_from_parent = -eff_child_u;
                }
            }

            const float denom = 1.0f + static_cast<float>(cv + cvl);
            float score = q_from_parent + c_puct * e.prior * sqrt_parent / denom;

            // KataGo forced-playout exploration at root
            if (is_root && forced_playout_k > 0.0f && parent_n > 1.0f) {
                const float n_forced = std::sqrt(forced_playout_k * e.prior * parent_n);
                if (static_cast<float>(cv + cvl) < n_forced) {
                    score += 1.0e6f + (n_forced - static_cast<float>(cv + cvl));
                }
            }

            if (score > best_score) {
                best_score = score;
                best_edge_off = i;
            }
        }
        return n.edge_start + best_edge_off;
    }

    int collect_wave(float* out_spatial, float* out_global, int max_batch) {
        if (sims_done >= target_sims) return 0;

        const int budget = std::min({max_batch, batch_leaves, target_sims - sims_done});
        wave_leaf_nodes.clear();
        pending_paths.clear();
        wave_leaf_mark.assign(nodes.size() + static_cast<size_t>(budget) + 16, -1);

        const size_t sp_stride = static_cast<size_t>(NUM_SPATIAL_CH * root_board.n_pts);
        int sims_this_wave = 0;
        int terminal_guard = 0;

        while (sims_this_wave < budget && sims_done + sims_this_wave < target_sims) {
            if (static_cast<int>(wave_leaf_nodes.size()) >= max_batch) break;

            fast_copy_board(scratch_board, root_board);
            int32_t cur = 0;
            std::vector<int32_t> path;
            path.reserve(64);
            path.push_back(0);

            while (nodes[cur].expanded && !nodes[cur].is_terminal && nodes[cur].num_edges > 0) {
                const int32_t e_idx = select_edge_puct(cur, cur == 0);
                int32_t child = edges[e_idx].child_idx;
                const int act = edges[e_idx].action;

                if (child < 0) {
                    child = static_cast<int32_t>(nodes.size());
                    GoNode cn;
                    cn.parent = cur;
                    cn.action_from_parent = static_cast<int16_t>(act);
                    nodes.push_back(cn);
                    edges[e_idx].child_idx = child;
                    if (static_cast<size_t>(child) >= wave_leaf_mark.size()) {
                        wave_leaf_mark.resize(static_cast<size_t>(child) + 64, -1);
                    }
                }
                scratch_board.play(act);
                cur = child;
                path.push_back(cur);
            }

            // Exact double-pass terminal handling (0 GPU NN calls!)
            if (nodes[cur].is_terminal || scratch_board.is_terminal()) {
                if (!nodes[cur].is_terminal) {
                    const float sc = scratch_board.tromp_taylor_score_relative();
                    const float wr = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
                    nodes[cur].is_terminal = 1;
                    nodes[cur].term_score  = sc;
                    nodes[cur].term_u      = compute_utility(wr, sc);
                }
                backpropagate(path, nodes[cur].term_u, nodes[cur].term_score, false);
                ++sims_done;
                ++stats[0];
                ++stats[3];
                ++terminal_guard;
                if (terminal_guard > budget * 8 && !wave_leaf_nodes.empty()) break;
                continue;
            }

            // Apply virtual loss along path
            for (int32_t nid : path) ++nodes[nid].vloss;

            int32_t slot = wave_leaf_mark[cur];
            if (slot < 0) {
                slot = static_cast<int32_t>(wave_leaf_nodes.size());
                wave_leaf_mark[cur] = slot;
                wave_leaf_nodes.push_back(cur);
                scratch_board.extract_features(
                    out_spatial + static_cast<size_t>(slot) * sp_stride,
                    out_global  + static_cast<size_t>(slot) * NUM_GLOBAL_CH);
            }

            PendingPath pp;
            pp.leaf_idx = cur;
            pp.wave_slot = slot;
            pp.path = std::move(path);
            pending_paths.push_back(std::move(pp));
            ++sims_this_wave;
        }

        const int n_unique = static_cast<int>(wave_leaf_nodes.size());
        if (n_unique > 0) {
            ++stats[2];
            stats[1] += static_cast<uint64_t>(n_unique);
        }
        stats[4] = static_cast<uint64_t>(nodes.size());
        return n_unique;
    }

    void expand_node_from_logits(int32_t node_idx, const GoBoard& board, const float* logits) {
        if (nodes[node_idx].expanded) return;

        uint8_t lmask[MAX_PTS + 1];
        const int n_acts = board.n_pts + 1;
        board.compute_legal_mask(lmask);

        float max_l = -std::numeric_limits<float>::infinity();
        int n_legal = 0;
        for (int a = 0; a < n_acts; ++a) {
            if (lmask[a]) {
                if (logits[a] > max_l) max_l = logits[a];
                ++n_legal;
            }
        }

        float probs[MAX_PTS + 1];
        float sum_p = 0.0f;
        for (int a = 0; a < n_acts; ++a) {
            if (lmask[a]) {
                const float p = std::exp(std::clamp(logits[a] - max_l, -40.0f, 0.0f));
                probs[a] = p;
                sum_p += p;
            } else {
                probs[a] = 0.0f;
            }
        }
        const float inv_s = (sum_p > 1e-12f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(std::max(1, n_legal)));

        const int32_t es = static_cast<int32_t>(edges.size());
        int16_t cnt = 0;
        for (int a = 0; a < n_acts; ++a) {
            if (lmask[a]) {
                GoEdge e;
                e.child_idx = -1;
                e.action    = static_cast<int16_t>(a);
                e.prior     = probs[a] * inv_s;
                edges.push_back(e);
                ++cnt;
            }
        }
        nodes[node_idx].edge_start = es;
        nodes[node_idx].num_edges  = cnt;
        nodes[node_idx].expanded   = 1;

        if (node_idx == 0) {
            apply_dirichlet_to_root();
        }
    }

    int apply_wave(const float* winrate_B, const float* score_B,
                   const float* policy_logits_B, int n_leaves) {
        if (n_leaves <= 0 || pending_paths.empty()) return 0;

        const int n_acts = root_board.n_pts + 1;
        std::vector<uint8_t> expanded_slot(static_cast<size_t>(n_leaves), 0);

        for (const auto& pp : pending_paths) {
            const int slot = pp.wave_slot;
            if (slot < 0 || slot >= n_leaves) continue;

            if (!expanded_slot[slot] && !nodes[pp.leaf_idx].expanded) {
                fast_copy_board(scratch_board, root_board);
                for (size_t i = 1; i < pp.path.size(); ++i) {
                    scratch_board.play(nodes[pp.path[i]].action_from_parent);
                }
                expand_node_from_logits(
                    pp.leaf_idx, scratch_board, policy_logits_B + static_cast<size_t>(slot) * n_acts);
                expanded_slot[slot] = 1;
            }

            const float wr = std::clamp(winrate_B[slot], -1.0f, 1.0f);
            const float sc = score_B[slot];
            const float u  = compute_utility(wr, sc);
            backpropagate(pp.path, u, sc, true);
            ++sims_done;
            ++stats[0];
        }

        wave_leaf_nodes.clear();
        pending_paths.clear();
        stats[4] = static_cast<uint64_t>(nodes.size());
        return sims_done;
    }

    void get_result(int* out_best_move, float* out_q, float* out_score_est,
                    float* out_policy, uint64_t* out_stats) const {
        const int n_acts = root_board.n_pts + 1;
        if (out_policy) std::memset(out_policy, 0, static_cast<size_t>(n_acts) * sizeof(float));
        if (out_stats)  std::memcpy(out_stats, stats, 6 * sizeof(uint64_t));

        const GoNode& r = nodes[0];
        if (r.is_terminal || !r.expanded || r.num_edges == 0) {
            if (out_best_move) *out_best_move = root_board.pass_action;
            if (out_q)         *out_q         = r.is_terminal ? r.term_u : r.mean_u();
            if (out_score_est) *out_score_est = r.is_terminal ? r.term_score : r.mean_score();
            if (out_policy)    out_policy[root_board.pass_action] = 1.0f;
            return;
        }

        // Gather root child visits & find max visits
        uint32_t max_vis = 0;
        uint32_t total_vis = 0;
        for (int i = 0; i < r.num_edges; ++i) {
            const int32_t cidx = edges[r.edge_start + i].child_idx;
            const uint32_t v = (cidx >= 0) ? nodes[cidx].visits : 0;
            if (v > max_vis) max_vis = v;
            total_vis += v;
        }

        // KataGo LCB root move selection (with safe fallback to highest visits / prior)
        const uint32_t lcb_min_v = std::max<uint32_t>(2U, max_vis / 4U);
        int best_act = edges[r.edge_start].action;
        float best_lcb = -std::numeric_limits<float>::infinity();
        uint32_t best_v = 0;
        float best_prior = -1.0f;
        bool any_lcb = false;

        for (int i = 0; i < r.num_edges; ++i) {
            const GoEdge& e = edges[r.edge_start + i];
            const int32_t cidx = e.child_idx;
            const uint32_t v = (cidx >= 0) ? nodes[cidx].visits : 0;
            if (v >= lcb_min_v && cidx >= 0) {
                const GoNode& cn = nodes[cidx];
                const float q = -cn.mean_u();
                const float se = std::sqrt(cn.var_u() / static_cast<float>(v));
                const float lcb = q - lcb_z * se;
                if (!any_lcb || lcb > best_lcb || (lcb == best_lcb && v > best_v)) {
                    any_lcb = true;
                    best_lcb = lcb;
                    best_act = e.action;
                    best_v = v;
                }
            }
            if (!any_lcb) {
                if (v > best_v || (v == best_v && e.prior > best_prior)) {
                    best_v = v;
                    best_prior = e.prior;
                    best_act = e.action;
                }
            }
        }

        // Normalized visit policy (with gentle forced-playout pruning for non-best moves)
        if (out_policy) {
            if (total_vis > 0) {
                float pol_sum = 0.0f;
                const float parent_n = static_cast<float>(r.visits);
                for (int i = 0; i < r.num_edges; ++i) {
                    const GoEdge& e = edges[r.edge_start + i];
                    const int32_t cidx = e.child_idx;
                    float v = (cidx >= 0) ? static_cast<float>(nodes[cidx].visits) : 0.0f;
                    if (forced_playout_k > 0.0f && e.action != best_act && v > 0.0f) {
                        const float n_forced = std::sqrt(forced_playout_k * e.prior * parent_n);
                        v = std::max(0.0f, v - n_forced);
                    }
                    out_policy[e.action] = v;
                    pol_sum += v;
                }
                if (pol_sum > 1e-9f) {
                    const float inv = 1.0f / pol_sum;
                    for (int i = 0; i < r.num_edges; ++i) {
                        out_policy[edges[r.edge_start + i].action] *= inv;
                    }
                } else {
                    out_policy[best_act] = 1.0f;
                }
            } else {
                for (int i = 0; i < r.num_edges; ++i) {
                    const GoEdge& e = edges[r.edge_start + i];
                    out_policy[e.action] = e.prior;
                }
            }
        }

        if (out_best_move) *out_best_move = best_act;
        if (out_q)         *out_q         = r.mean_u();
        if (out_score_est) *out_score_est = r.mean_score();
    }
};

} // namespace go_tree

// ----------------------------------------------------------------------------
// Exported Zero-Copy C ABI for Python/PyTorch Go Arena PUCT-MCTS
// ----------------------------------------------------------------------------

GO_TREE_EXPORT void* go_tree_create(int board_size, float komi, int use_superko) {
    return new go_tree::GoTreeSession(board_size, komi, use_superko != 0);
}

GO_TREE_EXPORT void go_tree_destroy(void* h) {
    delete static_cast<go_tree::GoTreeSession*>(h);
}

GO_TREE_EXPORT void go_tree_reset(void* h, const int8_t* board_flat, int to_move, float komi,
                                  int ko_point, int passes, int last1, int last2, int ply) {
    if (!h) return;
    auto* sess = static_cast<go_tree::GoTreeSession*>(h);
    if (board_flat) {
        sess->set_position(board_flat, to_move, komi, ko_point, passes, last1, last2, ply);
    } else {
        sess->root_board.reset(sess->root_board.side, komi, sess->root_board.use_superko);
        sess->reset_arena();
    }
}

GO_TREE_EXPORT int go_tree_advance_root(void* h, int action) {
    if (!h) return 0;
    return static_cast<go_tree::GoTreeSession*>(h)->advance_root(action);
}

GO_TREE_EXPORT int go_tree_begin_search(void* h, int num_sims, int batch_leaves,
                                        float c_puct, float fpu_reduction, float score_weight,
                                        float virtual_loss, float dirichlet_alpha, float dirichlet_eps,
                                        float forced_playout_k, float lcb_z, uint64_t seed) {
    if (!h) return 1;
    return static_cast<go_tree::GoTreeSession*>(h)->begin_search(
        num_sims, batch_leaves, c_puct, fpu_reduction, score_weight,
        virtual_loss, dirichlet_alpha, dirichlet_eps, forced_playout_k, lcb_z, seed);
}

GO_TREE_EXPORT int go_tree_collect_wave(void* h, float* out_spatial, float* out_global, int max_batch) {
    if (!h || !out_spatial || !out_global || max_batch <= 0) return 0;
    return static_cast<go_tree::GoTreeSession*>(h)->collect_wave(out_spatial, out_global, max_batch);
}

GO_TREE_EXPORT int go_tree_apply_wave(void* h, const float* winrate_B, const float* score_B,
                                      const float* policy_logits_B, int n_leaves) {
    if (!h) return 0;
    return static_cast<go_tree::GoTreeSession*>(h)->apply_wave(winrate_B, score_B, policy_logits_B, n_leaves);
}

GO_TREE_EXPORT void go_tree_get_result(const void* h, int* out_best_move, float* out_q,
                                       float* out_score_est, float* out_policy, uint64_t* out_stats) {
    if (!h) return;
    static_cast<const go_tree::GoTreeSession*>(h)->get_result(
        out_best_move, out_q, out_score_est, out_policy, out_stats);
}
