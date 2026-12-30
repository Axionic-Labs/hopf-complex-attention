// ============================================================================
// Clean-Room High-Throughput C++20 Go Engine Core (9x9 & 19x19, board_size <= 19)
// ============================================================================
// Zero external dependencies. Supports:
//   - Incremental circular-list stone chains with exact 384-bit liberty bitsets
//   - Exact capture, suicide rejection, simple ko, and optional positional superko
//   - Deterministic 64-bit SplitMix64 Zobrist hashing with O(1) superko history table
//   - Exact Tromp-Taylor Chinese area scoring & per-intersection ownership (+1 B, -1 W, 0 dame)
//   - Batched strictly D4-equivariant 14-channel spatial + 6-scalar global feature extraction
//
// Compile (Windows MinGW):
//   g++ -std=c++20 -O3 -march=native -shared cpp/go_core.cpp -o cpp/go_core.dll -static -static-libgcc -static-libstdc++
// Compile (Linux/H100):
//   g++ -std=c++20 -O3 -march=native -fPIC -shared cpp/go_core.cpp -o cpp/libgo_core.so -pthread
// ============================================================================

#ifndef OTHELLO_HOPF_GO_CORE_INCLUDED
#define OTHELLO_HOPF_GO_CORE_INCLUDED

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define GO_EXPORT extern "C" __declspec(dllexport)
#else
#define GO_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace go_core {

constexpr int MAX_SIDE = 19;
constexpr int MAX_PTS  = MAX_SIDE * MAX_SIDE; // 361
constexpr int NUM_SPATIAL_CH = 14;
constexpr int NUM_GLOBAL_CH  = 6;

// ----------------------------------------------------------------------------
// 384-bit Bitset (Exact Liberty Sets for up to 19x19 = 361 Intersections)
// ----------------------------------------------------------------------------
struct Bitset361 {
    uint64_t w[6] = {0, 0, 0, 0, 0, 0};

    inline void clear_all() noexcept {
        w[0] = w[1] = w[2] = w[3] = w[4] = w[5] = 0ULL;
    }
    inline void set(int i) noexcept {
        w[i >> 6] |= (1ULL << (i & 63));
    }
    inline void clear(int i) noexcept {
        w[i >> 6] &= ~(1ULL << (i & 63));
    }
    inline bool test(int i) const noexcept {
        return ((w[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
    }
    inline void or_with(const Bitset361& o) noexcept {
        w[0] |= o.w[0];
        w[1] |= o.w[1];
        w[2] |= o.w[2];
        w[3] |= o.w[3];
        w[4] |= o.w[4];
        w[5] |= o.w[5];
    }
    inline int popcount() const noexcept {
        return std::popcount(w[0]) + std::popcount(w[1]) + std::popcount(w[2])
             + std::popcount(w[3]) + std::popcount(w[4]) + std::popcount(w[5]);
    }
    inline bool empty() const noexcept {
        return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5]) == 0ULL;
    }
};

// ----------------------------------------------------------------------------
// Static Geometry & Deterministic Zobrist Tables
// ----------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct ZobristTables {
    uint64_t stone[MAX_PTS][2]; // [sq][0=Black, 1=White]
    uint64_t side_to_move;      // XORed for full-state hash when needed
    uint64_t empty_board_seed;

    ZobristTables() {
        uint64_t s = 0x20260419A1B2C3D4ULL;
        empty_board_seed = splitmix64(s) | 1ULL;
        side_to_move = splitmix64(s) | 1ULL;
        for (int sq = 0; sq < MAX_PTS; ++sq) {
            stone[sq][0] = splitmix64(s) | 1ULL;
            stone[sq][1] = splitmix64(s) | 1ULL;
        }
    }
};

inline const ZobristTables& zobrist() noexcept {
    static const ZobristTables tbl;
    return tbl;
}

struct BoardTopology {
    int side = 0;
    int n_pts = 0;
    uint8_t nb_count[MAX_PTS];
    int16_t nb[MAX_PTS][4];
    float   border_dist[MAX_PTS];

    void init(int s) noexcept {
        side = s;
        n_pts = s * s;
        const float denom = (s > 1) ? (0.5f * static_cast<float>(s - 1)) : 1.0f;
        for (int r = 0; r < s; ++r) {
            for (int c = 0; c < s; ++c) {
                const int sq = r * s + c;
                uint8_t cnt = 0;
                if (r > 0)     nb[sq][cnt++] = static_cast<int16_t>((r - 1) * s + c);
                if (r + 1 < s) nb[sq][cnt++] = static_cast<int16_t>((r + 1) * s + c);
                if (c > 0)     nb[sq][cnt++] = static_cast<int16_t>(r * s + (c - 1));
                if (c + 1 < s) nb[sq][cnt++] = static_cast<int16_t>(r * s + (c + 1));
                nb_count[sq] = cnt;
                const int d = std::min({r, s - 1 - r, c, s - 1 - c});
                border_dist[sq] = static_cast<float>(d) / denom;
            }
        }
    }
};

inline const BoardTopology& get_topology(int side) noexcept {
    static std::array<BoardTopology, MAX_SIDE + 1> cache;
    static std::array<bool, MAX_SIDE + 1> ready{};
    const int s = std::clamp(side, 2, MAX_SIDE);
    if (!ready[s]) {
        cache[s].init(s);
        ready[s] = true;
    }
    return cache[s];
}

// ----------------------------------------------------------------------------
// Compact Fixed-Capacity Superko Hash History (Open Addressing, Zero Heap!)
// ----------------------------------------------------------------------------
struct SuperkoHistory {
    static constexpr int CAP  = 2048; // Power of 2; holds >1000-ply 19x19 games cleanly!
    static constexpr int MASK = CAP - 1;

    uint64_t slots[CAP];
    int count = 0;

    inline void clear() noexcept {
        std::memset(slots, 0, sizeof(slots));
        count = 0;
    }

    inline bool contains(uint64_t h) const noexcept {
        const uint64_t key = (h == 0ULL) ? 1ULL : h;
        int idx = static_cast<int>(key & MASK);
        while (slots[idx] != 0ULL) {
            if (slots[idx] == key) return true;
            idx = (idx + 1) & MASK;
        }
        return false;
    }

    inline void insert(uint64_t h) noexcept {
        if (count >= CAP - 64) return; // safety guard against pathological infinite games
        const uint64_t key = (h == 0ULL) ? 1ULL : h;
        int idx = static_cast<int>(key & MASK);
        while (slots[idx] != 0ULL) {
            if (slots[idx] == key) return;
            idx = (idx + 1) & MASK;
        }
        slots[idx] = key;
        ++count;
    }
};

// ----------------------------------------------------------------------------
// Fast Incremental Go Board State (9x9 & 19x19)
// ----------------------------------------------------------------------------
struct GoBoard {
    int side = 9;
    int n_pts = 81;
    int pass_action = 81;
    float komi = 7.5f;
    bool use_superko = true;

    int8_t  color[MAX_PTS];         // 0=empty, +1=Black, -1=White
    int16_t head[MAX_PTS];          // -1=empty, else chain root [0..n_pts-1]
    int16_t next_stone[MAX_PTS];    // circular singly-linked stone ring per chain
    int16_t chain_size[MAX_PTS];    // valid at chain root
    Bitset361 chain_libs[MAX_PTS];  // exact liberty bitset at chain root

    int to_move = 1;                // +1=Black, -1=White
    int ko_point = -1;              // simple-ko forbidden square or -1
    int consecutive_passes = 0;
    int last_move_1 = -1;           // t-1 move (-1 for pass/none)
    int last_move_2 = -1;           // t-2 move (-1 for pass/none)
    int ply = 0;
    int black_stones = 0;
    int white_stones = 0;
    uint64_t board_hash = 0ULL;

    SuperkoHistory history;

    GoBoard() {
        reset(9, 7.5f, true);
    }

    void reset(int board_size, float komi_val, bool superko) noexcept {
        side = std::clamp(board_size, 2, MAX_SIDE);
        n_pts = side * side;
        pass_action = n_pts;
        komi = komi_val;
        use_superko = superko;

        std::memset(color, 0, sizeof(color));
        std::fill_n(head, n_pts, static_cast<int16_t>(-1));
        std::fill_n(next_stone, n_pts, static_cast<int16_t>(-1));
        std::memset(chain_size, 0, sizeof(chain_size));
        for (int i = 0; i < n_pts; ++i) chain_libs[i].clear_all();

        to_move = 1;
        ko_point = -1;
        consecutive_passes = 0;
        last_move_1 = -1;
        last_move_2 = -1;
        ply = 0;
        black_stones = 0;
        white_stones = 0;
        board_hash = zobrist().empty_board_seed;

        history.clear();
        if (use_superko) history.insert(board_hash);
    }

    // Rebuilds all chain rings, liberty bitsets, stone counts, and Zobrist hash from flat board
    void set_from_array(const int8_t* flat, int move_color, float komi_val,
                        int ko, int passes, int last1, int last2, int move_ply) noexcept {
        const auto& topo = get_topology(side);
        const auto& zob = zobrist();

        std::memset(color, 0, sizeof(color));
        std::fill_n(head, n_pts, static_cast<int16_t>(-1));
        std::fill_n(next_stone, n_pts, static_cast<int16_t>(-1));
        std::memset(chain_size, 0, sizeof(chain_size));
        for (int i = 0; i < n_pts; ++i) chain_libs[i].clear_all();

        black_stones = 0;
        white_stones = 0;
        board_hash = zob.empty_board_seed;
        for (int sq = 0; sq < n_pts; ++sq) {
            const int8_t c = flat[sq];
            color[sq] = c;
            if (c == 1) {
                ++black_stones;
                board_hash ^= zob.stone[sq][0];
            } else if (c == -1) {
                ++white_stones;
                board_hash ^= zob.stone[sq][1];
            }
        }

        // Flood-fill 4-connected chains
        int16_t stack_buf[MAX_PTS];
        for (int sq = 0; sq < n_pts; ++sq) {
            const int8_t c = color[sq];
            if (c == 0 || head[sq] != -1) continue;
            int top = 0;
            stack_buf[top++] = static_cast<int16_t>(sq);
            head[sq] = static_cast<int16_t>(sq);
            int16_t prev = static_cast<int16_t>(sq);
            int16_t cnt = 0;
            Bitset361& libs = chain_libs[sq];
            libs.clear_all();

            while (top > 0) {
                const int cur = stack_buf[--top];
                ++cnt;
                if (cur != sq) {
                    next_stone[prev] = static_cast<int16_t>(cur);
                    prev = static_cast<int16_t>(cur);
                }
                const uint8_t nc = topo.nb_count[cur];
                for (uint8_t k = 0; k < nc; ++k) {
                    const int nb = topo.nb[cur][k];
                    const int8_t col = color[nb];
                    if (col == 0) {
                        libs.set(nb);
                    } else if (col == c && head[nb] == -1) {
                        head[nb] = static_cast<int16_t>(sq);
                        stack_buf[top++] = static_cast<int16_t>(nb);
                    }
                }
            }
            next_stone[prev] = static_cast<int16_t>(sq); // close circular ring
            chain_size[sq] = cnt;
        }

        to_move = (move_color >= 0) ? 1 : -1;
        komi = komi_val;
        ko_point = ko;
        consecutive_passes = passes;
        last_move_1 = last1;
        last_move_2 = last2;
        ply = move_ply;

        history.clear();
        if (use_superko) history.insert(board_hash);
    }

    inline bool is_terminal() const noexcept {
        return consecutive_passes >= 2;
    }

    inline uint64_t state_hash() const noexcept {
        return (to_move == 1) ? board_hash : (board_hash ^ zobrist().side_to_move);
    }

    // Zero-mutation exact move legality (captures, suicide, simple ko, optional positional superko)
    inline bool is_legal(int action) const noexcept {
        if (action == pass_action) return true;
        if (static_cast<unsigned>(action) >= static_cast<unsigned>(n_pts)) return false;
        if (color[action] != 0 || action == ko_point) return false;

        const auto& topo = get_topology(side);
        const int8_t c = static_cast<int8_t>(to_move);
        const int8_t opp = static_cast<int8_t>(-to_move);
        const uint8_t nc = topo.nb_count[action];

        bool ok = false;
        int16_t cap_heads[4];
        int n_cap_heads = 0;

        for (uint8_t k = 0; k < nc; ++k) {
            const int nb = topo.nb[action][k];
            const int8_t col = color[nb];
            if (col == 0) {
                ok = true;
            } else if (col == opp) {
                const int16_t oh = head[nb];
                if (chain_libs[oh].popcount() == 1) {
                    ok = true;
                    bool dup = false;
                    for (int j = 0; j < n_cap_heads; ++j) {
                        if (cap_heads[j] == oh) { dup = true; break; }
                    }
                    if (!dup) cap_heads[n_cap_heads++] = oh;
                }
            } else {
                const int16_t fh = head[nb];
                if (chain_libs[fh].popcount() >= 2) {
                    ok = true;
                }
            }
        }
        if (!ok) return false;

        if (use_superko) {
            const auto& zob = zobrist();
            const int my_idx = (c == 1) ? 0 : 1;
            const int opp_idx = 1 - my_idx;
            uint64_t next_h = board_hash ^ zob.stone[action][my_idx];
            for (int j = 0; j < n_cap_heads; ++j) {
                const int16_t oh = cap_heads[j];
                int16_t s = oh;
                do {
                    next_h ^= zob.stone[s][opp_idx];
                    s = next_stone[s];
                } while (s != oh);
            }
            if (history.contains(next_h)) return false;
        }
        return true;
    }

    // Play legal action (0..n_pts-1 or pass=n_pts). Returns true if legal and applied.
    bool play(int action) noexcept {
        if (action == pass_action) {
            to_move = -to_move;
            ko_point = -1;
            ++consecutive_passes;
            last_move_2 = last_move_1;
            last_move_1 = -1;
            ++ply;
            return true;
        }
        if (!is_legal(action)) return false;

        const auto& topo = get_topology(side);
        const auto& zob = zobrist();
        const int8_t c = static_cast<int8_t>(to_move);
        const int8_t opp = static_cast<int8_t>(-to_move);
        const int my_idx = (c == 1) ? 0 : 1;
        const int opp_idx = 1 - my_idx;

        // 1. Place new single-stone chain
        color[action] = c;
        head[action] = static_cast<int16_t>(action);
        next_stone[action] = static_cast<int16_t>(action);
        chain_size[action] = 1;
        chain_libs[action].clear_all();
        board_hash ^= zob.stone[action][my_idx];
        if (c == 1) ++black_stones; else ++white_stones;

        // 2. Update neighbor liberties & collect own empty liberties
        const uint8_t nc = topo.nb_count[action];
        for (uint8_t k = 0; k < nc; ++k) {
            const int nb = topo.nb[action][k];
            if (color[nb] == 0) {
                chain_libs[action].set(nb);
            } else {
                chain_libs[head[nb]].clear(action);
            }
        }

        // 3. Capture any adjacent opponent chain reduced to 0 liberties
        int16_t captured[MAX_PTS];
        int n_cap = 0;
        for (uint8_t k = 0; k < nc; ++k) {
            const int nb = topo.nb[action][k];
            if (color[nb] == opp) {
                const int16_t oh = head[nb];
                if (chain_libs[oh].empty()) {
                    const int cap_start = n_cap;
                    int16_t s = oh;
                    do {
                        captured[n_cap++] = s;
                        color[s] = 0;
                        head[s] = -1;
                        board_hash ^= zob.stone[s][opp_idx];
                        s = next_stone[s];
                    } while (s != oh);
                    // Restore captured squares as liberties to all adjacent surviving stones
                    for (int idx = cap_start; idx < n_cap; ++idx) {
                        const int cs = captured[idx];
                        const uint8_t cnc = topo.nb_count[cs];
                        for (uint8_t j = 0; j < cnc; ++j) {
                            const int anb = topo.nb[cs][j];
                            if (color[anb] != 0) {
                                chain_libs[head[anb]].set(cs);
                            }
                        }
                    }
                }
            }
        }
        if (opp == 1) black_stones -= n_cap; else white_stones -= n_cap;

        // 4. Merge adjacent friendly chains into one circular ring & OR liberty bitsets
        int16_t my_h = static_cast<int16_t>(action);
        for (uint8_t k = 0; k < nc; ++k) {
            const int nb = topo.nb[action][k];
            if (color[nb] == c) {
                const int16_t fh = head[nb];
                if (fh != my_h) {
                    const int16_t dst = (chain_size[my_h] >= chain_size[fh]) ? my_h : fh;
                    const int16_t src = (dst == my_h) ? fh : my_h;
                    int16_t s = src;
                    do {
                        head[s] = dst;
                        s = next_stone[s];
                    } while (s != src);
                    std::swap(next_stone[dst], next_stone[src]);
                    chain_size[dst] = static_cast<int16_t>(chain_size[dst] + chain_size[src]);
                    chain_libs[dst].or_with(chain_libs[src]);
                    my_h = dst;
                }
            }
        }

        // 5. Simple-ko rule (exact match with GoBoardAdapter):
        //    captured exactly 1 stone, own chain is size 1 with exactly 1 liberty
        int new_ko = -1;
        if (n_cap == 1 && chain_size[my_h] == 1 && chain_libs[my_h].popcount() == 1) {
            new_ko = captured[0];
        }

        to_move = opp;
        ko_point = new_ko;
        consecutive_passes = 0;
        last_move_2 = last_move_1;
        last_move_1 = action;
        ++ply;
        if (use_superko) history.insert(board_hash);
        return true;
    }

    int compute_legal_mask(uint8_t* out_mask) const noexcept {
        int cnt = 0;
        for (int sq = 0; sq < n_pts; ++sq) {
            const uint8_t ok = is_legal(sq) ? 1 : 0;
            out_mask[sq] = ok;
            cnt += ok;
        }
        out_mask[pass_action] = 1;
        return cnt + 1;
    }

    // Exact Tromp-Taylor Chinese area scoring & per-intersection ownership (+1 B, -1 W, 0 dame).
    // Returns score from Black's perspective: black_area - white_area - komi.
    float tromp_taylor_score(int8_t* out_ownership = nullptr) const noexcept {
        const auto& topo = get_topology(side);
        int8_t own[MAX_PTS];
        uint8_t visited[MAX_PTS];
        int16_t queue[MAX_PTS];
        std::memset(visited, 0, static_cast<size_t>(n_pts));

        int black_area = 0;
        int white_area = 0;
        for (int sq = 0; sq < n_pts; ++sq) {
            own[sq] = color[sq];
            if (color[sq] == 1) ++black_area;
            else if (color[sq] == -1) ++white_area;
        }

        for (int sq = 0; sq < n_pts; ++sq) {
            if (color[sq] != 0 || visited[sq]) continue;
            int qh = 0, qt = 0;
            queue[qt++] = static_cast<int16_t>(sq);
            visited[sq] = 1;
            bool sees_b = false, sees_w = false;

            while (qh < qt) {
                const int cur = queue[qh++];
                const uint8_t nc = topo.nb_count[cur];
                for (uint8_t k = 0; k < nc; ++k) {
                    const int nb = topo.nb[cur][k];
                    const int8_t col = color[nb];
                    if (col == 0) {
                        if (!visited[nb]) {
                            visited[nb] = 1;
                            queue[qt++] = static_cast<int16_t>(nb);
                        }
                    } else if (col == 1) {
                        sees_b = true;
                    } else {
                        sees_w = true;
                    }
                }
            }

            if (sees_b && !sees_w) {
                black_area += qt;
                for (int i = 0; i < qt; ++i) own[queue[i]] = 1;
            } else if (sees_w && !sees_b) {
                white_area += qt;
                for (int i = 0; i < qt; ++i) own[queue[i]] = -1;
            }
        }

        if (out_ownership) {
            std::memcpy(out_ownership, own, static_cast<size_t>(n_pts));
        }
        return static_cast<float>(black_area - white_area) - komi;
    }

    inline float tromp_taylor_score_relative(int8_t* out_ownership_abs = nullptr) const noexcept {
        const float b_score = tromp_taylor_score(out_ownership_abs);
        return (to_move == 1) ? b_score : -b_score;
    }

    // Strictly D4-equivariant 14-channel spatial + 6-scalar global feature extraction
    // Spatial channels [14, N*N]:
    //   0: own stones          1: opp stones           2: empty              3: legal moves
    //   4: own 1-lib chains    5: own 2-lib chains     6: own 3+-lib chains
    //   7: opp 1-lib chains    8: opp 2-lib chains     9: opp 3+-lib chains
    //  10: last move (t-1)    11: prev move (t-2)     12: ko square         13: norm border dist
    // Global scalars [6]:
    //   0: ply/(N^2)   1: own/(N^2)   2: opp/(N^2)   3: is_black   4: komi/10   5: pass_prev
    void extract_features(float* spatial_out, float* global_out) const noexcept {
        const auto& topo = get_topology(side);
        const int N2 = n_pts;
        std::memset(spatial_out, 0, static_cast<size_t>(NUM_SPATIAL_CH * N2) * sizeof(float));

        const int8_t c = static_cast<int8_t>(to_move);
        float* ch0  = spatial_out + 0 * N2;
        float* ch1  = spatial_out + 1 * N2;
        float* ch2  = spatial_out + 2 * N2;
        float* ch3  = spatial_out + 3 * N2;
        float* ch4  = spatial_out + 4 * N2;
        float* ch5  = spatial_out + 5 * N2;
        float* ch6  = spatial_out + 6 * N2;
        float* ch7  = spatial_out + 7 * N2;
        float* ch8  = spatial_out + 8 * N2;
        float* ch9  = spatial_out + 9 * N2;
        float* ch10 = spatial_out + 10 * N2;
        float* ch11 = spatial_out + 11 * N2;
        float* ch12 = spatial_out + 12 * N2;
        float* ch13 = spatial_out + 13 * N2;

        // Cache per-chain liberty bucket so each chain's popcount is computed once
        int8_t chain_lib_bucket[MAX_PTS];
        std::memset(chain_lib_bucket, -1, static_cast<size_t>(N2));

        for (int sq = 0; sq < N2; ++sq) {
            const int8_t col = color[sq];
            if (col == 0) {
                ch2[sq] = 1.0f;
                if (is_legal(sq)) ch3[sq] = 1.0f;
            } else {
                const int16_t h = head[sq];
                int8_t lb = chain_lib_bucket[h];
                if (lb < 0) {
                    const int cnt = chain_libs[h].popcount();
                    lb = static_cast<int8_t>((cnt <= 1) ? 0 : ((cnt == 2) ? 1 : 2));
                    chain_lib_bucket[h] = lb;
                }
                if (col == c) {
                    ch0[sq] = 1.0f;
                    if (lb == 0) ch4[sq] = 1.0f;
                    else if (lb == 1) ch5[sq] = 1.0f;
                    else ch6[sq] = 1.0f;
                } else {
                    ch1[sq] = 1.0f;
                    if (lb == 0) ch7[sq] = 1.0f;
                    else if (lb == 1) ch8[sq] = 1.0f;
                    else ch9[sq] = 1.0f;
                }
            }
        }

        if (last_move_1 >= 0 && last_move_1 < N2) ch10[last_move_1] = 1.0f;
        if (last_move_2 >= 0 && last_move_2 < N2) ch11[last_move_2] = 1.0f;
        if (ko_point >= 0 && ko_point < N2)       ch12[ko_point]    = 1.0f;
        std::memcpy(ch13, topo.border_dist, static_cast<size_t>(N2) * sizeof(float));

        const float inv_n2 = 1.0f / static_cast<float>(N2);
        const int own_cnt = (to_move == 1) ? black_stones : white_stones;
        const int opp_cnt = (to_move == 1) ? white_stones : black_stones;
        global_out[0] = static_cast<float>(ply) * inv_n2;
        global_out[1] = static_cast<float>(own_cnt) * inv_n2;
        global_out[2] = static_cast<float>(opp_cnt) * inv_n2;
        global_out[3] = (to_move == 1) ? 1.0f : 0.0f;
        global_out[4] = komi / 10.0f;
        global_out[5] = (consecutive_passes > 0) ? 1.0f : 0.0f;
    }
};

} // namespace go_core

#ifndef GO_CORE_NO_EXPORTS

#include <chrono>

GO_EXPORT void* go_create(int board_size, float komi, int use_superko) {
    auto* b = new go_core::GoBoard();
    b->reset(board_size, komi, use_superko != 0);
    return b;
}

GO_EXPORT void* go_clone(const void* h) {
    if (!h) return nullptr;
    return new go_core::GoBoard(*static_cast<const go_core::GoBoard*>(h));
}

GO_EXPORT void go_destroy(void* h) {
    delete static_cast<go_core::GoBoard*>(h);
}

GO_EXPORT void go_reset(void* h, int board_size, float komi, int use_superko) {
    if (!h) return;
    static_cast<go_core::GoBoard*>(h)->reset(board_size, komi, use_superko != 0);
}

GO_EXPORT void go_set_from_array(void* h, const int8_t* board_flat, int to_move, float komi,
                                 int ko_point, int consecutive_passes,
                                 int last1, int last2, int ply) {
    if (!h || !board_flat) return;
    static_cast<go_core::GoBoard*>(h)->set_from_array(
        board_flat, to_move, komi, ko_point, consecutive_passes, last1, last2, ply);
}

GO_EXPORT void go_get_board(const void* h, int8_t* out_flat) {
    if (!h || !out_flat) return;
    const auto* b = static_cast<const go_core::GoBoard*>(h);
    std::memcpy(out_flat, b->color, static_cast<size_t>(b->n_pts));
}

GO_EXPORT void go_get_meta(const void* h, int* out_to_move, int* out_ko, int* out_passes,
                           int* out_last1, int* out_last2, int* out_ply, uint64_t* out_hash) {
    if (!h) return;
    const auto* b = static_cast<const go_core::GoBoard*>(h);
    if (out_to_move) *out_to_move = b->to_move;
    if (out_ko)      *out_ko      = b->ko_point;
    if (out_passes)  *out_passes  = b->consecutive_passes;
    if (out_last1)   *out_last1   = b->last_move_1;
    if (out_last2)   *out_last2   = b->last_move_2;
    if (out_ply)     *out_ply     = b->ply;
    if (out_hash)    *out_hash    = b->state_hash();
}

GO_EXPORT int go_is_legal(const void* h, int action) {
    if (!h) return 0;
    return static_cast<const go_core::GoBoard*>(h)->is_legal(action) ? 1 : 0;
}

GO_EXPORT int go_legal_mask(const void* h, uint8_t* out_mask_n2p1) {
    if (!h || !out_mask_n2p1) return 0;
    return static_cast<const go_core::GoBoard*>(h)->compute_legal_mask(out_mask_n2p1);
}

GO_EXPORT int go_play(void* h, int action) {
    if (!h) return 0;
    return static_cast<go_core::GoBoard*>(h)->play(action) ? 1 : 0;
}

GO_EXPORT int go_is_terminal(const void* h) {
    if (!h) return 1;
    return static_cast<const go_core::GoBoard*>(h)->is_terminal() ? 1 : 0;
}

GO_EXPORT float go_tromp_taylor_score(const void* h, int8_t* out_ownership_n2) {
    if (!h) return 0.0f;
    return static_cast<const go_core::GoBoard*>(h)->tromp_taylor_score(out_ownership_n2);
}

GO_EXPORT void go_extract_features(const void* h, float* out_spatial_14_n2, float* out_global_6) {
    if (!h || !out_spatial_14_n2 || !out_global_6) return;
    static_cast<const go_core::GoBoard*>(h)->extract_features(out_spatial_14_n2, out_global_6);
}

GO_EXPORT void go_extract_features_batch(const void* const* handles, int B,
                                         float* out_spatial, float* out_global) {
    if (!handles || B <= 0 || !out_spatial || !out_global) return;
    for (int i = 0; i < B; ++i) {
        const auto* b = static_cast<const go_core::GoBoard*>(handles[i]);
        const size_t sp_stride = static_cast<size_t>(go_core::NUM_SPATIAL_CH * b->n_pts);
        b->extract_features(out_spatial + static_cast<size_t>(i) * sp_stride,
                            out_global  + static_cast<size_t>(i) * go_core::NUM_GLOBAL_CH);
    }
}

GO_EXPORT double go_random_playout_bench(int board_size, int num_games, uint64_t seed,
                                         uint64_t* out_moves) {
    const auto t0 = std::chrono::steady_clock::now();
    go_core::GoBoard b;
    uint64_t rng = seed | 1ULL;
    uint64_t total_moves = 0;
    int legal_buf[go_core::MAX_PTS + 1];
    const int max_plies = board_size * board_size * 2;

    for (int g = 0; g < num_games; ++g) {
        b.reset(board_size, 7.5f, true);
        for (int p = 0; p < max_plies && !b.is_terminal(); ++p) {
            int n_leg = 0;
            for (int sq = 0; sq < b.n_pts; ++sq) {
                if (b.is_legal(sq)) legal_buf[n_leg++] = sq;
            }
            const int act = (n_leg > 0)
                ? legal_buf[go_core::splitmix64(rng) % static_cast<uint64_t>(n_leg)]
                : b.pass_action;
            b.play(act);
            ++total_moves;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_moves) *out_moves = total_moves;
    return std::chrono::duration<double>(t1 - t0).count();
}

#endif // GO_CORE_NO_EXPORTS

#endif // OTHELLO_HOPF_GO_CORE_INCLUDED
