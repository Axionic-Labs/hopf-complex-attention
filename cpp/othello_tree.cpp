// ============================================================================
// High-Throughput C++20 Arena-Allocated Batched Virtual-Loss PUCT-MCTS Engine
// + Embedded AVX2 Bitboards + Championship Exact Endgame Solver
// ============================================================================
// Compiles cleanly as a standalone zero-dependency shared library:
//   Windows: src/othello_hopf/game/othello_tree.dll
//   Linux  : src/othello_hopf/game/libothello_tree.so
//   macOS  : src/othello_hopf/game/libothello_tree.dylib
//
// Zero-Copy Wave Protocol eliminates per-node Python callbacks:
//   1. tree_create(tt_log2_entries) -> void*
//   2. tree_begin_search(handle, P, O, ...) -> 1 if solved at root, 0 if NN needed
//   3. Loop: n = tree_collect_wave(handle, spatial_buf, global_buf, max_batch)
//            -> GPU batched eval on [n, 15, 8, 8] & [n, 6]
//            -> tree_apply_wave(handle, disc, wdl_probs, policy_logits, n)
//   4. tree_get_result(handle, &best_move, &disc_est, &q, policy_65, stats_6)
//   5. tree_destroy(handle)
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define TREE_EXPORT extern "C" __declspec(dllexport)
#else
#define TREE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace othello_tree {

constexpr uint64_t FILE_A       = 0x0101010101010101ULL;
constexpr uint64_t FILE_H       = 0x8080808080808080ULL;
constexpr uint64_t NOT_A        = ~FILE_A;
constexpr uint64_t NOT_H        = ~FILE_H;
constexpr uint64_t INNER_COLS   = 0x7E7E7E7E7E7E7E7EULL;
constexpr uint64_t INNER_ROWS   = 0x00FFFFFFFFFFFF00ULL;
constexpr uint64_t RANK_1       = 0x00000000000000FFULL;
constexpr uint64_t RANK_8       = 0xFF00000000000000ULL;
constexpr uint64_t EDGE_MASK    = FILE_A | FILE_H | RANK_1 | RANK_8;
constexpr uint64_t CORNER_MASK  = 0x8100000000000081ULL;
constexpr uint64_t X_SQUARE_MASK = 0x0042000000004200ULL;
constexpr uint64_t C_SQUARE_MASK = 0x4281000000008142ULL;

constexpr uint8_t PASS_ACTION = 64;

constexpr std::array<uint64_t, 4> QUAD_MASKS = {
    0x000000000F0F0F0FULL,
    0x00000000F0F0F0F0ULL,
    0x0F0F0F0F00000000ULL,
    0xF0F0F0F000000000ULL
};

static constexpr int8_t PSQ[64] = {
    120, -25,  20,   5,   5,  20, -25, 120,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
    120, -25,  20,   5,   5,  20, -25, 120,
};

inline int popcnt(uint64_t x) noexcept { return std::popcount(x); }
inline int ctz(uint64_t x) noexcept { return std::countr_zero(x); }

inline uint64_t shift_e(uint64_t x) noexcept  { return (x & NOT_H) << 1; }
inline uint64_t shift_w(uint64_t x) noexcept  { return (x & NOT_A) >> 1; }
inline uint64_t shift_s(uint64_t x) noexcept  { return x << 8; }
inline uint64_t shift_n(uint64_t x) noexcept  { return x >> 8; }
inline uint64_t shift_se(uint64_t x) noexcept { return (x & NOT_H) << 9; }
inline uint64_t shift_nw(uint64_t x) noexcept { return (x & NOT_A) >> 9; }
inline uint64_t shift_sw(uint64_t x) noexcept { return (x & NOT_A) << 7; }
inline uint64_t shift_ne(uint64_t x) noexcept { return (x & NOT_H) >> 7; }

// ----------------------------------------------------------------------------
// 1. AVX2 4-Way Kogge-Stone Bitboard Mobility & Flips (with Scalar Fallback)
// ----------------------------------------------------------------------------

#if defined(__AVX2__)

inline uint64_t legal_moves(uint64_t P, uint64_t O) noexcept {
    const uint64_t empty = ~(P | O);
    const __m256i vP = _mm256_set1_epi64x(static_cast<long long>(P));
    const __m256i vMask = _mm256_setr_epi64x(
        static_cast<long long>(INNER_COLS),
        static_cast<long long>(INNER_ROWS),
        static_cast<long long>(INNER_COLS),
        static_cast<long long>(INNER_COLS));
    const __m256i mO = _mm256_and_si256(_mm256_set1_epi64x(static_cast<long long>(O)), vMask);

    const __m256i s1 = _mm256_setr_epi64x(1, 8, 9, 7);
    const __m256i s2 = _mm256_setr_epi64x(2, 16, 18, 14);

    __m256i fl = _mm256_and_si256(mO, _mm256_sllv_epi64(vP, s1));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO, _mm256_sllv_epi64(fl, s1)));
    __m256i mO2 = _mm256_and_si256(mO, _mm256_sllv_epi64(mO, s1));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO2, _mm256_sllv_epi64(fl, s2)));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO2, _mm256_sllv_epi64(fl, s2)));
    __m256i moves = _mm256_sllv_epi64(fl, s1);

    __m256i fr = _mm256_and_si256(mO, _mm256_srlv_epi64(vP, s1));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO, _mm256_srlv_epi64(fr, s1)));
    __m256i mO2r = _mm256_and_si256(mO, _mm256_srlv_epi64(mO, s1));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO2r, _mm256_srlv_epi64(fr, s2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO2r, _mm256_srlv_epi64(fr, s2)));
    moves = _mm256_or_si256(moves, _mm256_srlv_epi64(fr, s1));

    const __m128i lo = _mm256_castsi256_si128(moves);
    const __m128i hi = _mm256_extracti128_si256(moves, 1);
    const __m128i m128 = _mm_or_si128(lo, hi);
    const uint64_t r0 = static_cast<uint64_t>(_mm_cvtsi128_si64(m128));
    const uint64_t r1 = static_cast<uint64_t>(_mm_extract_epi64(m128, 1));
    return (r0 | r1) & empty;
}

inline uint64_t compute_flips(uint64_t P, uint64_t O, int sq) noexcept {
    if (static_cast<unsigned>(sq) >= 64U) return 0ULL;
    const uint64_t m = 1ULL << sq;
    if ((P | O) & m) return 0ULL;

    const __m256i vM = _mm256_set1_epi64x(static_cast<long long>(m));
    const __m256i vP = _mm256_set1_epi64x(static_cast<long long>(P));
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vMask = _mm256_setr_epi64x(
        static_cast<long long>(INNER_COLS),
        static_cast<long long>(INNER_ROWS),
        static_cast<long long>(INNER_COLS),
        static_cast<long long>(INNER_COLS));
    const __m256i mO = _mm256_and_si256(_mm256_set1_epi64x(static_cast<long long>(O)), vMask);

    const __m256i s1 = _mm256_setr_epi64x(1, 8, 9, 7);
    const __m256i s2 = _mm256_setr_epi64x(2, 16, 18, 14);

    __m256i fl = _mm256_and_si256(mO, _mm256_sllv_epi64(vM, s1));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO, _mm256_sllv_epi64(fl, s1)));
    __m256i mO2 = _mm256_and_si256(mO, _mm256_sllv_epi64(mO, s1));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO2, _mm256_sllv_epi64(fl, s2)));
    fl = _mm256_or_si256(fl, _mm256_and_si256(mO2, _mm256_sllv_epi64(fl, s2)));
    __m256i cap_l = _mm256_and_si256(_mm256_sllv_epi64(fl, s1), vP);
    fl = _mm256_andnot_si256(_mm256_cmpeq_epi64(cap_l, vZero), fl);

    __m256i fr = _mm256_and_si256(mO, _mm256_srlv_epi64(vM, s1));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO, _mm256_srlv_epi64(fr, s1)));
    __m256i mO2r = _mm256_and_si256(mO, _mm256_srlv_epi64(mO, s1));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO2r, _mm256_srlv_epi64(fr, s2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO2r, _mm256_srlv_epi64(fr, s2)));
    __m256i cap_r = _mm256_and_si256(_mm256_srlv_epi64(fr, s1), vP);
    fr = _mm256_andnot_si256(_mm256_cmpeq_epi64(cap_r, vZero), fr);

    const __m256i tot = _mm256_or_si256(fl, fr);
    const __m128i lo = _mm256_castsi256_si128(tot);
    const __m128i hi = _mm256_extracti128_si256(tot, 1);
    const __m128i m128 = _mm_or_si128(lo, hi);
    return static_cast<uint64_t>(_mm_cvtsi128_si64(m128)) |
           static_cast<uint64_t>(_mm_extract_epi64(m128, 1));
}

#else

template <int SHIFT>
inline uint64_t ks_moves_pos(uint64_t P, uint64_t mO) noexcept {
    uint64_t fl = mO & (P << SHIFT);
    fl |= mO & (fl << SHIFT);
    uint64_t mO2 = mO & (mO << SHIFT);
    fl |= mO2 & (fl << (2 * SHIFT));
    fl |= mO2 & (fl << (2 * SHIFT));
    return fl << SHIFT;
}

template <int SHIFT>
inline uint64_t ks_moves_neg(uint64_t P, uint64_t mO) noexcept {
    uint64_t fr = mO & (P >> SHIFT);
    fr |= mO & (fr >> SHIFT);
    uint64_t mO2 = mO & (mO >> SHIFT);
    fr |= mO2 & (fr >> (2 * SHIFT));
    fr |= mO2 & (fr >> (2 * SHIFT));
    return fr >> SHIFT;
}

inline uint64_t legal_moves(uint64_t P, uint64_t O) noexcept {
    const uint64_t empty = ~(P | O);
    const uint64_t mC = O & INNER_COLS;
    const uint64_t mR = O & INNER_ROWS;
    return (ks_moves_pos<1>(P, mC) | ks_moves_neg<1>(P, mC) |
            ks_moves_pos<8>(P, mR) | ks_moves_neg<8>(P, mR) |
            ks_moves_pos<9>(P, mC) | ks_moves_neg<9>(P, mC) |
            ks_moves_pos<7>(P, mC) | ks_moves_neg<7>(P, mC)) & empty;
}

template <int SHIFT>
inline uint64_t ks_flips_pos(uint64_t m, uint64_t P, uint64_t mO) noexcept {
    uint64_t fl = mO & (m << SHIFT);
    fl |= mO & (fl << SHIFT);
    uint64_t mO2 = mO & (mO << SHIFT);
    fl |= mO2 & (fl << (2 * SHIFT));
    fl |= mO2 & (fl << (2 * SHIFT));
    return ((fl << SHIFT) & P) ? fl : 0ULL;
}

template <int SHIFT>
inline uint64_t ks_flips_neg(uint64_t m, uint64_t P, uint64_t mO) noexcept {
    uint64_t fr = mO & (m >> SHIFT);
    fr |= mO & (fr >> SHIFT);
    uint64_t mO2 = mO & (mO >> SHIFT);
    fr |= mO2 & (fr >> (2 * SHIFT));
    fr |= mO2 & (fr >> (2 * SHIFT));
    return ((fr >> SHIFT) & P) ? fr : 0ULL;
}

inline uint64_t compute_flips(uint64_t P, uint64_t O, int sq) noexcept {
    if (static_cast<unsigned>(sq) >= 64U) return 0ULL;
    const uint64_t m = 1ULL << sq;
    if ((P | O) & m) return 0ULL;
    const uint64_t mC = O & INNER_COLS;
    const uint64_t mR = O & INNER_ROWS;
    return ks_flips_pos<1>(m, P, mC) | ks_flips_neg<1>(m, P, mC) |
           ks_flips_pos<8>(m, P, mR) | ks_flips_neg<8>(m, P, mR) |
           ks_flips_pos<9>(m, P, mC) | ks_flips_neg<9>(m, P, mC) |
           ks_flips_pos<7>(m, P, mC) | ks_flips_neg<7>(m, P, mC);
}

#endif

// ----------------------------------------------------------------------------
// 2. Precomputed Tables (Lines, Neighbors, L1-Resident Byte->8xFloat LUT)
// ----------------------------------------------------------------------------

struct Tables {
    std::array<uint64_t, 8> rows{};
    std::array<uint64_t, 8> cols{};
    std::array<uint64_t, 15> d1{};
    std::array<uint64_t, 15> d2{};
    std::array<uint64_t, 64> adj4{};
    std::array<uint8_t, 64> sq_quad{};
    std::array<std::array<float, 64>, 4> geom_lut{};
    std::array<std::array<uint8_t, 65>, 8> d4_map{};
    alignas(32) float byte_to_f32[256][8]{};

    Tables() {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int sq = r * 8 + c;
                const uint64_t b = 1ULL << sq;
                rows[r] |= b;
                cols[c] |= b;
                d1[r - c + 7] |= b;
                d2[r + c] |= b;

                uint64_t n4 = 0ULL;
                if (c > 0) n4 |= (1ULL << (sq - 1));
                if (c < 7) n4 |= (1ULL << (sq + 1));
                if (r > 0) n4 |= (1ULL << (sq - 8));
                if (r < 7) n4 |= (1ULL << (sq + 8));
                adj4[sq] = n4;
                sq_quad[sq] = static_cast<uint8_t>(((r >> 2) << 1) | (c >> 2));

                geom_lut[0][sq] = static_cast<float>((CORNER_MASK >> sq) & 1ULL);
                geom_lut[1][sq] = static_cast<float>((C_SQUARE_MASK >> sq) & 1ULL);
                geom_lut[2][sq] = static_cast<float>((X_SQUARE_MASK >> sq) & 1ULL);
                geom_lut[3][sq] = static_cast<float>((EDGE_MASK >> sq) & 1ULL);

                // Exact D4 square permutation table matching bitboard.py & othello_core.cpp:
                // 0=id, 1=cw90, 2=180, 3=ccw90, 4=flipH, 5=anti-diag, 6=flipV, 7=transpose
                const int nr[8] = { r,     c,     7 - r, 7 - c, r,     7 - c, 7 - r, c };
                const int nc[8] = { c,     7 - r, 7 - c, r,     7 - c, 7 - r, c,     r };
                for (int s = 0; s < 8; ++s) {
                    d4_map[s][sq] = static_cast<uint8_t>(nr[s] * 8 + nc[s]);
                }
            }
        }
        for (int s = 0; s < 8; ++s) {
            d4_map[s][PASS_ACTION] = PASS_ACTION;
        }
        for (int byte_val = 0; byte_val < 256; ++byte_val) {
            for (int bit = 0; bit < 8; ++bit) {
                byte_to_f32[byte_val][bit] = static_cast<float>((byte_val >> bit) & 1);
            }
        }
    }
};

inline uint64_t flip_v_bb(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(x);
#else
    x = ((x >> 8)  & 0x00FF00FF00FF00FFULL) | ((x & 0x00FF00FF00FF00FFULL) << 8);
    x = ((x >> 16) & 0x0000FFFF0000FFFFULL) | ((x & 0x0000FFFF0000FFFFULL) << 16);
    return (x >> 32) | (x << 32);
#endif
}

inline uint64_t flip_h_bb(uint64_t x) noexcept {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return x;
}

inline uint64_t transpose_bb(uint64_t x) noexcept {
    uint64_t t;
    t = (x ^ (x >> 7))  & 0x00AA00AA00AA00AAULL; x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL; x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL; x = x ^ t ^ (t << 28);
    return x;
}

// Compute lexicographically minimal 8-way D4 canonical (P_can, O_can) and the symmetry `sym`
// such that `P_can = T_sym(P)` and `O_can = T_sym(O)` (takes ~10 ns via 1 transpose + 2 flipH + 4 bswap!).
inline void canonical_d4_board(uint64_t P, uint64_t O,
                               uint64_t& out_P, uint64_t& out_O, int& out_sym) noexcept {
    const uint64_t P4 = flip_h_bb(P);
    const uint64_t O4 = flip_h_bb(O);
    const uint64_t P6 = flip_v_bb(P);
    const uint64_t O6 = flip_v_bb(O);
    const uint64_t P2 = flip_v_bb(P4);
    const uint64_t O2 = flip_v_bb(O4);

    const uint64_t P7 = transpose_bb(P);
    const uint64_t O7 = transpose_bb(O);
    const uint64_t P1 = flip_h_bb(P7);
    const uint64_t O1 = flip_h_bb(O7);
    const uint64_t P3 = flip_v_bb(P7);
    const uint64_t O3 = flip_v_bb(O7);
    const uint64_t P5 = flip_v_bb(P1);
    const uint64_t O5 = flip_v_bb(O1);

    const uint64_t ps[8] = { P, P1, P2, P3, P4, P5, P6, P7 };
    const uint64_t os[8] = { O, O1, O2, O3, O4, O5, O6, O7 };

    uint64_t best_p = ps[0];
    uint64_t best_o = os[0];
    int best_s = 0;
    for (int s = 1; s < 8; ++s) {
        if (ps[s] < best_p || (ps[s] == best_p && os[s] < best_o)) {
            best_p = ps[s];
            best_o = os[s];
            best_s = s;
        }
    }
    out_P = best_p;
    out_O = best_o;
    out_sym = best_s;
}

inline uint64_t nn_hash_key(uint64_t P, uint64_t O) noexcept {
    auto smix = [](uint64_t z) noexcept -> uint64_t {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    return smix(P ^ 0x9e3779b97f4a7c15ULL) ^ smix(O * 0xd6e8feb86659fd93ULL + 0x517cc1b727220a95ULL);
}

// Analytical Gaussian Expected Value of Information unit factor: phi(z) - z * (1 - Phi(z))
// Uses Abramowitz & Stegun 7.1.26 rational erfc (<1.5e-7 max err), sharing a single exp(-0.5*z^2)!
inline double gaussian_voi_unit(double z) noexcept {
    if (z <= 0.0) return 0.3989422804014327; // phi(0) = 1/sqrt(2*pi)
    if (z >= 6.0) return 0.0;                // < 2e-10
    constexpr double INV_SQRT_2PI = 0.3989422804014327;
    constexpr double INV_SQRT_2   = 0.7071067811865475;
    const double x = z * INV_SQRT_2;
    const double t = 1.0 / (1.0 + 0.3275911 * x);
    const double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
                        t * (-1.453152027 + t * 1.061405429))));
    const double ei = std::exp(-0.5 * z * z) * (INV_SQRT_2PI - 0.5 * z * poly);
    return (ei > 0.0) ? ei : 0.0;
}

inline const Tables& tbl() noexcept {
    static const Tables t;
    return t;
}

inline void unpack_bb_fast(uint64_t bb, float* dst) noexcept {
    const auto& lut = tbl().byte_to_f32;
    for (int k = 0; k < 8; ++k) {
        const uint8_t b = static_cast<uint8_t>((bb >> (k * 8)) & 0xFFULL);
        std::memcpy(dst + k * 8, lut[b], 8 * sizeof(float));
    }
}

inline void compute_stable_both(uint64_t P, uint64_t O, uint64_t occ,
                                uint64_t& out_sp, uint64_t& out_so) noexcept {
    if (!P && !O) { out_sp = 0ULL; out_so = 0ULL; return; }
    const auto& t = tbl();
    uint64_t full_h = 0, full_v = 0, full_d1 = 0, full_d2 = 0;
    for (int i = 0; i < 8; ++i) {
        if ((occ & t.rows[i]) == t.rows[i]) full_h |= t.rows[i];
        if ((occ & t.cols[i]) == t.cols[i]) full_v |= t.cols[i];
    }
    for (int i = 0; i < 15; ++i) {
        if ((occ & t.d1[i]) == t.d1[i]) full_d1 |= t.d1[i];
        if ((occ & t.d2[i]) == t.d2[i]) full_d2 |= t.d2[i];
    }
    const uint64_t base_h   = full_h  | FILE_A | FILE_H;
    const uint64_t base_v   = full_v  | RANK_1 | RANK_8;
    const uint64_t base_d1  = full_d1 | EDGE_MASK;
    const uint64_t base_d2  = full_d2 | EDGE_MASK;
    const uint64_t base_all = base_h & base_v & base_d1 & base_d2;

    auto propagate = [&](uint64_t C) noexcept -> uint64_t {
        if (!C) return 0ULL;
        uint64_t s = C & base_all;
        if (!s) return 0ULL;
        while (true) {
            const uint64_t sh  = base_h  | shift_e(s)  | shift_w(s);
            const uint64_t sv  = base_v  | shift_s(s)  | shift_n(s);
            const uint64_t sd1 = base_d1 | shift_se(s) | shift_nw(s);
            const uint64_t sd2 = base_d2 | shift_sw(s) | shift_ne(s);
            const uint64_t nxt = s | (C & sh & sv & sd1 & sd2);
            if (nxt == s) break;
            s = nxt;
        }
        return s;
    };
    out_sp = propagate(P);
    out_so = propagate(O);
}

inline uint64_t compute_frontier(uint64_t C, uint64_t empty) noexcept {
    const uint64_t adj = shift_e(empty)  | shift_w(empty)  |
                         shift_s(empty)  | shift_n(empty)  |
                         shift_se(empty) | shift_nw(empty) |
                         shift_sw(empty) | shift_ne(empty);
    return C & adj;
}

inline uint64_t compute_odd_holes_fast(uint64_t empty, uint64_t& singletons_out) noexcept {
    const uint64_t adj = shift_e(empty) | shift_w(empty) | shift_s(empty) | shift_n(empty);
    const uint64_t singletons = empty & ~adj;
    singletons_out = singletons;
    uint64_t odd_mask = singletons;
    uint64_t rem = empty ^ singletons;
    while (rem) {
        uint64_t comp = rem & (~rem + 1ULL);
        while (true) {
            const uint64_t nxt = (comp | shift_e(comp) | shift_w(comp) | shift_s(comp) | shift_n(comp)) & rem;
            if (nxt == comp) break;
            comp = nxt;
        }
        if (popcnt(comp) & 1) odd_mask |= comp;
        rem ^= comp;
    }
    return odd_mask;
}

inline uint64_t compute_quadrant_odd_mask(uint64_t empty) noexcept {
    uint64_t mask = 0ULL;
    if (popcnt(empty & QUAD_MASKS[0]) & 1) mask |= QUAD_MASKS[0];
    if (popcnt(empty & QUAD_MASKS[1]) & 1) mask |= QUAD_MASKS[1];
    if (popcnt(empty & QUAD_MASKS[2]) & 1) mask |= QUAD_MASKS[2];
    if (popcnt(empty & QUAD_MASKS[3]) & 1) mask |= QUAD_MASKS[3];
    return mask & empty;
}

inline void compute_empty_parity(uint64_t empty, uint64_t& odd_mask, float* hole_inv, int& beta0_odd) noexcept {
    odd_mask = 0ULL;
    beta0_odd = 0;
    std::memset(hole_inv, 0, 64 * sizeof(float));
    uint64_t rem = empty;
    while (rem) {
        uint64_t comp = rem & (~rem + 1ULL);
        while (true) {
            const uint64_t nxt = (comp | shift_e(comp) | shift_w(comp) | shift_s(comp) | shift_n(comp)) & rem;
            if (nxt == comp) break;
            comp = nxt;
        }
        const int sz = popcnt(comp);
        if (sz & 1) {
            odd_mask |= comp;
            ++beta0_odd;
        }
        const float inv_sz = 1.0f / static_cast<float>(sz);
        uint64_t bits = comp;
        while (bits) {
            const int sq = ctz(bits);
            hole_inv[sq] = inv_sz;
            bits &= bits - 1ULL;
        }
        rem ^= comp;
    }
}

inline int terminal_score(uint64_t P, uint64_t O) noexcept {
    const int p = popcnt(P);
    const int o = popcnt(O);
    const int e = 64 - p - o;
    if (p > o) return p - o + e;
    if (p < o) return p - o - e;
    return 0;
}

inline double exact_disc_to_utility(double disc_diff, double score_weight) noexcept {
    const double wdl = (disc_diff > 0.0) ? 1.0 : ((disc_diff < 0.0) ? -1.0 : 0.0);
    return wdl + score_weight * std::tanh(disc_diff / 24.0);
}

// Fast in-place 15-channel spatial + 6-scalar global feature extraction (exact parity with features.py)
inline void extract_features_inplace(uint64_t P, uint64_t O, float* sp_out, float* gl_out) noexcept {
    const uint64_t occ = P | O;
    const uint64_t empty = ~occ;

    const uint64_t legal_p = legal_moves(P, O);
    const uint64_t legal_o = legal_moves(O, P);
    uint64_t stable_p = 0ULL, stable_o = 0ULL;
    compute_stable_both(P, O, occ, stable_p, stable_o);
    const uint64_t front_p = compute_frontier(P, empty);
    const uint64_t front_o = compute_frontier(O, empty);

    uint64_t odd_mask = 0ULL;
    int beta0_odd = 0;
    compute_empty_parity(empty, odd_mask, sp_out + 10 * 64, beta0_odd);

    unpack_bb_fast(P,        sp_out + 0 * 64);
    unpack_bb_fast(O,        sp_out + 1 * 64);
    unpack_bb_fast(empty,    sp_out + 2 * 64);
    unpack_bb_fast(legal_p,  sp_out + 3 * 64);
    unpack_bb_fast(legal_o,  sp_out + 4 * 64);
    unpack_bb_fast(stable_p, sp_out + 5 * 64);
    unpack_bb_fast(stable_o, sp_out + 6 * 64);
    unpack_bb_fast(front_p,  sp_out + 7 * 64);
    unpack_bb_fast(front_o,  sp_out + 8 * 64);
    unpack_bb_fast(odd_mask, sp_out + 9 * 64);

    const auto& gm = tbl().geom_lut;
    std::memcpy(sp_out + 11 * 64, gm[0].data(), 64 * sizeof(float));
    std::memcpy(sp_out + 12 * 64, gm[1].data(), 64 * sizeof(float));
    std::memcpy(sp_out + 13 * 64, gm[2].data(), 64 * sizeof(float));
    std::memcpy(sp_out + 14 * 64, gm[3].data(), 64 * sizeof(float));

    const int empties = popcnt(empty);
    gl_out[0] = static_cast<float>(empties) / 60.0f;
    gl_out[1] = static_cast<float>(empties & 1);
    gl_out[2] = static_cast<float>(beta0_odd) / 8.0f;
    gl_out[3] = static_cast<float>(popcnt(legal_p) - popcnt(legal_o)) / 16.0f;
    gl_out[4] = static_cast<float>(popcnt(stable_p) - popcnt(stable_o)) / 32.0f;
    gl_out[5] = static_cast<float>(popcnt(P) - popcnt(O)) / 64.0f;
}

// ----------------------------------------------------------------------------
// 3. Per-Session Thread-Safe 2-Way Depth-Preferred Exact Endgame Solver
// ----------------------------------------------------------------------------

struct TTEntry {
    uint64_t key = 0;
    int16_t  score = 0;
    int8_t   depth = -1;
    uint8_t  flag = 0;       // 0=empty, 1=exact, 2=lower, 3=upper
    int8_t   best_move = -1;
    uint8_t  pad[3] = {0, 0, 0};
};
static_assert(sizeof(TTEntry) == 16);

struct TTBucket {
    TTEntry deep;
    TTEntry always;
};
static_assert(sizeof(TTBucket) == 32);

inline uint64_t mix64(uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

class ExactSolver {
public:
    explicit ExactSolver(int log2_entries = 20) {
        const int clamped = std::clamp(log2_entries, 14, 22);
        const size_t n_buckets = (1ULL << clamped) / 2;
        tt_.assign(n_buckets, TTBucket{});
        tt_mask_ = n_buckets - 1;
    }

    void clear_tt() noexcept {
        std::fill(tt_.begin(), tt_.end(), TTBucket{});
    }

    int solve_score(uint64_t P, uint64_t O, uint64_t& nodes) noexcept {
        int sc = 0;
        (void)solve_root(P, O, sc, nodes);
        return sc;
    }

    int solve_best_move(uint64_t P, uint64_t O, int& out_score, uint64_t& nodes) noexcept {
        return solve_root(P, O, out_score, nodes);
    }

private:
    std::vector<TTBucket> tt_;
    size_t tt_mask_ = 0;

    inline void hash_pair(uint64_t P, uint64_t O, size_t& idx, uint64_t& lock) const noexcept {
        const uint64_t h1 = mix64(P ^ 0x9e3779b97f4a7c15ULL) ^ mix64(O * 0xd6e8feb86659fd93ULL + 0x517cc1b727220a95ULL);
        const uint64_t h2 = mix64(P * 0xa24baed4963ee407ULL + 0x9fb21c651e98df25ULL) ^ mix64(O ^ 0x2545f4914f6cdd1dULL);
        idx  = static_cast<size_t>(h1 & tt_mask_);
        lock = h2 | 1ULL;
    }

    inline const TTEntry* probe_exact(size_t idx, uint64_t lock, int req_depth) const noexcept {
        const TTBucket& b = tt_[idx];
        if (b.deep.key == lock && b.deep.flag != 0 && b.deep.depth >= req_depth) return &b.deep;
        if (b.always.key == lock && b.always.flag != 0 && b.always.depth >= req_depth) return &b.always;
        return nullptr;
    }

    inline const TTEntry* probe_mid(size_t idx, uint64_t lock, int req_depth) const noexcept {
        const TTBucket& b = tt_[idx];
        if (b.deep.key == lock && b.deep.flag != 0 && b.deep.depth < 100 && b.deep.depth >= req_depth) return &b.deep;
        if (b.always.key == lock && b.always.flag != 0 && b.always.depth < 100 && b.always.depth >= req_depth) return &b.always;
        return nullptr;
    }

    inline int probe_move(size_t idx, uint64_t lock) const noexcept {
        const TTBucket& b = tt_[idx];
        if (b.deep.key == lock && b.deep.flag != 0) return b.deep.best_move;
        if (b.always.key == lock && b.always.flag != 0) return b.always.best_move;
        return -1;
    }

    inline void store(size_t idx, uint64_t lock, int score, int depth, uint8_t flag, int best_move) noexcept {
        TTBucket& b = tt_[idx];
        const TTEntry entry{
            lock, static_cast<int16_t>(score), static_cast<int8_t>(depth),
            flag, static_cast<int8_t>(best_move), {0, 0, 0}
        };
        const bool is_eg = (depth >= 100);
        if (b.deep.key == lock && b.deep.flag != 0) {
            if (depth > b.deep.depth || (depth == b.deep.depth && (flag == 1 || b.deep.flag != 1))) {
                b.deep = entry;
            }
            return;
        }
        if (is_eg) {
            if (b.deep.flag == 0 || b.deep.depth < 100 || depth >= b.deep.depth) {
                if (b.deep.flag != 0 && b.deep.depth >= 100 && b.deep.depth >= b.always.depth) {
                    b.always = b.deep;
                }
                b.deep = entry;
            } else {
                b.always = entry;
            }
        } else {
            if (b.deep.flag == 0 || (b.deep.depth < 100 && depth >= b.deep.depth)) {
                b.deep = entry;
            } else if (b.always.flag == 0 || b.always.depth < 100) {
                b.always = entry;
            }
        }
    }

    static inline int heuristic_eval(uint64_t P, uint64_t O) noexcept {
        const uint64_t occ = P | O;
        const uint64_t empty = ~occ;
        const int empties = popcnt(empty);
        if (empties == 0) return terminal_score(P, O) * 16;
        const uint64_t mp = legal_moves(P, O);
        const uint64_t mo = legal_moves(O, P);
        if (!mp && !mo) return terminal_score(P, O) * 16;
        uint64_t sp = 0ULL, so = 0ULL;
        compute_stable_both(P, O, occ, sp, so);
        const int corner_diff = popcnt(P & CORNER_MASK) - popcnt(O & CORNER_MASK);
        const int mob_diff = popcnt(mp) - popcnt(mo);
        const int stab_diff = popcnt(sp) - popcnt(so);
        const int front_diff = popcnt(compute_frontier(O, empty)) - popcnt(compute_frontier(P, empty));
        const int disc_diff = popcnt(P) - popcnt(O);
        int sc = corner_diff * 96 + stab_diff * 28 + mob_diff * 20 + front_diff * 6 + disc_diff * 6;
        return std::clamp(sc, -1024, 1024);
    }

    int shallow_pvs(uint64_t P, uint64_t O, int depth, int alpha, int beta, bool prev_passed) noexcept {
        if (depth <= 0 || popcnt(P | O) == 64) return heuristic_eval(P, O);
        const uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (prev_passed) return terminal_score(P, O) * 16;
            return -shallow_pvs(O, P, depth, -beta, -alpha, true);
        }
        size_t idx; uint64_t lock;
        hash_pair(P, O, idx, lock);
        int tt_mv = -1;
        if (const TTEntry* e = probe_mid(idx, lock, depth)) {
            if (e->flag == 1) return e->score;
            if (e->flag == 2 && e->score > alpha) alpha = e->score;
            else if (e->flag == 3 && e->score < beta) beta = e->score;
            if (alpha >= beta) return e->score;
            tt_mv = e->best_move;
        }
        int mvs[36], msc[36]; uint64_t fls[36];
        int n = 0; uint64_t m = moves;
        while (m) {
            const int sq = ctz(m);
            mvs[n] = sq; fls[n] = compute_flips(P, O, sq);
            msc[n] = (sq == tt_mv) ? 10000 : static_cast<int>(PSQ[sq]);
            ++n; m &= m - 1ULL;
        }
        const int oa = alpha, ob = beta;
        int best = -2000, bsq = mvs[0];
        for (int i = 0; i < n; ++i) {
            int bi = i;
            for (int j = i + 1; j < n; ++j) if (msc[j] > msc[bi]) bi = j;
            if (bi != i) { std::swap(mvs[i], mvs[bi]); std::swap(fls[i], fls[bi]); std::swap(msc[i], msc[bi]); }
            const int sq = mvs[i]; const uint64_t f = fls[i];
            const int v = -shallow_pvs(O ^ f, P | f | (1ULL << sq), depth - 1, -beta, -alpha, false);
            if (v > best) { best = v; bsq = sq; if (v > alpha) { alpha = v; if (alpha >= beta) break; } }
        }
        store(idx, lock, best, depth, (best <= oa) ? 3 : ((best >= ob) ? 2 : 1), bsq);
        return best;
    }

    static inline int solve_1(uint64_t P, uint64_t O, int sq0, uint64_t& nodes) noexcept {
        ++nodes;
        const uint64_t f = compute_flips(P, O, sq0);
        if (f) return 2 * (popcnt(P) + popcnt(f) + 1) - 64;
        const uint64_t fo = compute_flips(O, P, sq0);
        if (fo) return 64 - 2 * (popcnt(O) + popcnt(fo) + 1);
        return terminal_score(P, O);
    }

    static inline int solve_2(uint64_t P, uint64_t O, int alpha, int beta,
                              int sq0, int sq1, bool prev_passed, uint64_t& nodes) noexcept {
        ++nodes;
        int best = -65; bool moved = false;
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) {
            moved = true;
            const int v = -solve_1(O ^ f0, P | f0 | (1ULL << sq0), sq1, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
        const uint64_t f1 = compute_flips(P, O, sq1);
        if (f1) {
            moved = true;
            const int v = -solve_1(O ^ f1, P | f1 | (1ULL << sq1), sq0, nodes);
            if (v > best) best = v;
        }
        if (!moved) {
            if (prev_passed) return terminal_score(P, O);
            return -solve_2(O, P, -beta, -alpha, sq0, sq1, true, nodes);
        }
        return best;
    }

    static inline int solve_3(uint64_t P, uint64_t O, int alpha, int beta,
                              int sq0, int sq1, int sq2, bool prev_passed, uint64_t& nodes) noexcept {
        ++nodes;
        int best = -65; bool moved = false;
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) {
            moved = true;
            const int v = -solve_2(O ^ f0, P | f0 | (1ULL << sq0), -beta, -alpha, sq1, sq2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
        const uint64_t f1 = compute_flips(P, O, sq1);
        if (f1) {
            moved = true;
            const int v = -solve_2(O ^ f1, P | f1 | (1ULL << sq1), -beta, -alpha, sq0, sq2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
        const uint64_t f2 = compute_flips(P, O, sq2);
        if (f2) {
            moved = true;
            const int v = -solve_2(O ^ f2, P | f2 | (1ULL << sq2), -beta, -alpha, sq0, sq1, false, nodes);
            if (v > best) best = v;
        }
        if (!moved) {
            if (prev_passed) return terminal_score(P, O);
            return -solve_3(O, P, -beta, -alpha, sq0, sq1, sq2, true, nodes);
        }
        return best;
    }

    static inline int solve_4(uint64_t P, uint64_t O, int alpha, int beta,
                              int sq0, int sq1, int sq2, int sq3,
                              bool prev_passed, uint64_t& nodes) noexcept {
        ++nodes;
        const uint64_t empty = (1ULL << sq0) | (1ULL << sq1) | (1ULL << sq2) | (1ULL << sq3);
        const auto& t = tbl();
        int sqs[4] = {sq0, sq1, sq2, sq3};
        int qc[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) ++qc[t.sq_quad[sqs[i]]];
        int pri[4];
        for (int i = 0; i < 4; ++i) {
            const int s = sqs[i];
            int p = (qc[t.sq_quad[s]] & 1) ? 16 : 0;
            if ((t.adj4[s] & empty) == 0ULL) p += 32;
            if ((1ULL << s) & CORNER_MASK) p += 8;
            pri[i] = p;
        }
        for (int i = 1; i < 4; ++i) {
            const int ks = sqs[i], kp = pri[i];
            int j = i - 1;
            while (j >= 0 && pri[j] < kp) { sqs[j + 1] = sqs[j]; pri[j + 1] = pri[j]; --j; }
            sqs[j + 1] = ks; pri[j + 1] = kp;
        }
        int best = -65; bool moved = false;
        for (int i = 0; i < 4; ++i) {
            const int s = sqs[i];
            const uint64_t f = compute_flips(P, O, s);
            if (!f) continue;
            moved = true;
            int r0, r1, r2;
            if (i == 0)      { r0 = sqs[1]; r1 = sqs[2]; r2 = sqs[3]; }
            else if (i == 1) { r0 = sqs[0]; r1 = sqs[2]; r2 = sqs[3]; }
            else if (i == 2) { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[3]; }
            else             { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[2]; }
            const int v = -solve_3(O ^ f, P | f | (1ULL << s), -beta, -alpha, r0, r1, r2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
        if (!moved) {
            if (prev_passed) return terminal_score(P, O);
            return -solve_4(O, P, -beta, -alpha, sqs[0], sqs[1], sqs[2], sqs[3], true, nodes);
        }
        return best;
    }

    int exact_ab(uint64_t P, uint64_t O, int alpha, int beta, bool prev_passed, uint64_t& nodes) noexcept {
        const uint64_t occ = P | O;
        const uint64_t empty = ~occ;
        const int empties = popcnt(empty);
        if (empties <= 4) {
            if (empties == 0) { ++nodes; return terminal_score(P, O); }
            uint64_t e = empty;
            const int sq0 = ctz(e); e &= e - 1ULL;
            if (empties == 1) return solve_1(P, O, sq0, nodes);
            const int sq1 = ctz(e); e &= e - 1ULL;
            if (empties == 2) return solve_2(P, O, alpha, beta, sq0, sq1, prev_passed, nodes);
            const int sq2 = ctz(e); e &= e - 1ULL;
            if (empties == 3) return solve_3(P, O, alpha, beta, sq0, sq1, sq2, prev_passed, nodes);
            const int sq3 = ctz(e);
            return solve_4(P, O, alpha, beta, sq0, sq1, sq2, sq3, prev_passed, nodes);
        }

        ++nodes;
        const uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (prev_passed) return terminal_score(P, O);
            return -exact_ab(O, P, -beta, -alpha, true, nodes);
        }

        const int orig_alpha = alpha;
        const int orig_beta  = beta;
        int stab_min = -64, stab_max = 64;
        if (empties >= 6 && ((occ & CORNER_MASK) != 0ULL || empties <= 10)) {
            uint64_t sp = 0ULL, so = 0ULL;
            compute_stable_both(P, O, occ, sp, so);
            stab_max = 64 - 2 * popcnt(so);
            if (stab_max <= alpha) return stab_max;
            if (stab_max < beta) beta = stab_max;
            stab_min = 2 * popcnt(sp) - 64;
            if (stab_min >= beta) return stab_min;
            if (stab_min > alpha) alpha = stab_min;
            if (alpha >= beta) return alpha;
        }

        size_t tt_idx = 0; uint64_t tt_lock = 0;
        int tt_move = -1;
        const int req_depth = 100 + empties;
        if (empties >= 6) {
            hash_pair(P, O, tt_idx, tt_lock);
            if (const TTEntry* e = probe_exact(tt_idx, tt_lock, req_depth)) {
                if (e->flag == 1) return e->score;
                if (e->flag == 2 && e->score > alpha) alpha = e->score;
                else if (e->flag == 3 && e->score < beta) beta = e->score;
                if (alpha >= beta) return e->score;
                tt_move = e->best_move;
            } else {
                tt_move = probe_move(tt_idx, tt_lock);
            }
        }

        uint64_t singletons = 0ULL;
        const uint64_t odd_mask = (empties <= 14) ? compute_odd_holes_fast(empty, singletons)
                                                  : compute_quadrant_odd_mask(empty);

        int mvs[36], msc[36];
        uint64_t fls[36];
        int n = 0;
        uint64_t m = moves;
        while (m) {
            const int sq = ctz(m);
            const uint64_t bit = 1ULL << sq;
            const uint64_t f = compute_flips(P, O, sq);
            const uint64_t np = P | f | bit;
            const uint64_t no = O ^ f;

            if (empties >= 8) {
                size_t ci; uint64_t cl;
                hash_pair(no, np, ci, cl);
                if (const TTEntry* ce = probe_exact(ci, cl, req_depth - 1)) {
                    const int neg_sc = -static_cast<int>(ce->score);
                    if ((ce->flag == 1 || ce->flag == 3) && neg_sc >= beta) {
                        store(tt_idx, tt_lock, neg_sc, req_depth, 2, sq);
                        return neg_sc;
                    }
                }
            }

            mvs[n] = sq; fls[n] = f;
            int sc = 0;
            if (sq == tt_move) {
                sc = 100000;
            } else {
                if (bit & singletons) sc += 44;
                else if (bit & odd_mask) sc += 24;
                if (bit & CORNER_MASK) sc += 32;
                if (empties >= 6) {
                    const uint64_t om = legal_moves(no, np);
                    const int omob = popcnt(om);
                    if (omob == 0) sc += 72;
                    else {
                        sc -= omob * 18;
                        if (om & CORNER_MASK) sc -= 28;
                    }
                }
                sc += (PSQ[sq] >> 3);
            }
            msc[n] = sc;
            ++n;
            m &= m - 1ULL;
        }

        int best = -65, bsq = mvs[0];
        for (int i = 0; i < n; ++i) {
            int bi = i;
            for (int j = i + 1; j < n; ++j) if (msc[j] > msc[bi]) bi = j;
            if (bi != i) { std::swap(mvs[i], mvs[bi]); std::swap(fls[i], fls[bi]); std::swap(msc[i], msc[bi]); }
            const int sq = mvs[i]; const uint64_t f = fls[i];
            const uint64_t np = P | f | (1ULL << sq);
            const uint64_t no = O ^ f;
            int v;
            if (i == 0) {
                v = -exact_ab(no, np, -beta, -alpha, false, nodes);
            } else {
                v = -exact_ab(no, np, -alpha - 1, -alpha, false, nodes);
                if (v > alpha && v < beta) v = -exact_ab(no, np, -beta, -v, false, nodes);
            }
            if (v > best) {
                best = v; bsq = sq;
                if (v > alpha) { alpha = v; if (alpha >= beta) break; }
            }
        }
        best = std::clamp(best, stab_min, stab_max);
        if (empties >= 6) {
            const uint8_t fl = (best <= orig_alpha) ? 3 : ((best >= orig_beta) ? 2 : 1);
            store(tt_idx, tt_lock, best, req_depth, fl, bsq);
        }
        return best;
    }

    int root_window(uint64_t P, uint64_t O, int alpha, int beta,
                    int* mvs, uint64_t* fls, int n, int& bsq_out, uint64_t& nodes) noexcept {
        int best = -65, bsq = mvs[0];
        for (int i = 0; i < n; ++i) {
            const int sq = mvs[i]; const uint64_t f = fls[i];
            const uint64_t np = P | f | (1ULL << sq);
            const uint64_t no = O ^ f;
            int v;
            if (i == 0) v = -exact_ab(no, np, -beta, -alpha, false, nodes);
            else {
                v = -exact_ab(no, np, -alpha - 1, -alpha, false, nodes);
                if (v > alpha && v < beta) v = -exact_ab(no, np, -beta, -v, false, nodes);
            }
            if (v > best) {
                best = v; bsq = sq;
                if (v > alpha) { alpha = v; if (alpha >= beta) break; }
            }
        }
        bsq_out = bsq;
        return best;
    }

    int solve_root(uint64_t P, uint64_t O, int& out_score, uint64_t& nodes) noexcept {
        const uint64_t empty = ~(P | O);
        const int empties = popcnt(empty);
        if (empties == 0) { ++nodes; out_score = terminal_score(P, O); return -1; }
        const uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (!legal_moves(O, P)) { ++nodes; out_score = terminal_score(P, O); return -1; }
            out_score = -exact_ab(O, P, -64, 64, true, nodes);
            return -1;
        }
        if ((moves & (moves - 1ULL)) == 0ULL) {
            const int sq = ctz(moves);
            const uint64_t f = compute_flips(P, O, sq);
            out_score = -exact_ab(O ^ f, P | f | (1ULL << sq), -64, 64, false, nodes);
            return sq;
        }

        size_t tt_idx = 0; uint64_t tt_lock = 0; int tt_move = -1;
        if (empties >= 6) {
            hash_pair(P, O, tt_idx, tt_lock);
            tt_move = probe_move(tt_idx, tt_lock);
        }
        uint64_t singletons = 0ULL;
        const uint64_t odd_mask = (empties <= 14) ? compute_odd_holes_fast(empty, singletons)
                                                  : compute_quadrant_odd_mask(empty);
        int mvs[36], msc[36]; uint64_t fls[36];
        int n = 0; int est_best = 0; bool have_est = false;
        uint64_t m = moves;
        while (m) {
            const int sq = ctz(m);
            const uint64_t bit = 1ULL << sq;
            const uint64_t f = compute_flips(P, O, sq);
            const uint64_t np = P | f | bit;
            const uint64_t no = O ^ f;
            mvs[n] = sq; fls[n] = f;
            int sc = 0;
            if (empties >= 12) {
                const int h = -shallow_pvs(no, np, 3, -1024, 1024, false);
                if (!have_est || h > est_best) { est_best = h; have_est = true; }
                sc = h + ((sq == tt_move) ? 256 : 0) + ((bit & singletons) ? 48 : ((bit & odd_mask) ? 24 : 0));
            } else if (sq == tt_move) {
                sc = 100000;
            } else {
                if (bit & singletons) sc += 44;
                else if (bit & odd_mask) sc += 24;
                if (bit & CORNER_MASK) sc += 32;
                const uint64_t om = legal_moves(no, np);
                const int omob = popcnt(om);
                sc += (omob == 0) ? 72 : (-omob * 18 - ((om & CORNER_MASK) ? 28 : 0));
                sc += (PSQ[sq] >> 3);
            }
            msc[n] = sc;
            ++n; m &= m - 1ULL;
        }
        for (int i = 0; i < n; ++i) {
            int bi = i;
            for (int j = i + 1; j < n; ++j) if (msc[j] > msc[bi]) bi = j;
            if (bi != i) { std::swap(mvs[i], mvs[bi]); std::swap(fls[i], fls[bi]); std::swap(msc[i], msc[bi]); }
        }

        int bsq = mvs[0], score = 0;
        if (empties >= 13 && have_est) {
            int center = std::clamp(est_best / 16, -60, 60);
            int delta = 4;
            while (true) {
                const int wa = std::max(-64, center - delta);
                const int wb = std::min(64, center + delta);
                score = root_window(P, O, wa, wb, mvs, fls, n, bsq, nodes);
                if ((score > wa || wa == -64) && (score < wb || wb == 64)) break;
                for (int i = 1; i < n; ++i) {
                    if (mvs[i] == bsq) { std::swap(mvs[0], mvs[i]); std::swap(fls[0], fls[i]); break; }
                }
                center = (score <= wa) ? std::max(-64, score - delta) : std::min(64, score + delta);
                delta = (delta < 16) ? (delta * 3) : 64;
            }
        } else {
            score = root_window(P, O, -64, 64, mvs, fls, n, bsq, nodes);
        }
        if (empties >= 6) store(tt_idx, tt_lock, score, 100 + empties, 1, bsq);
        out_score = score;
        return bsq;
    }
};

// ----------------------------------------------------------------------------
// 4. Flat Arena-Allocated Virtual-Loss Batched PUCT-MCTS Session
// ----------------------------------------------------------------------------

constexpr uint8_t FLAG_EXPANDED = 1 << 0;
constexpr uint8_t FLAG_EXACT    = 1 << 1;
constexpr uint8_t FLAG_TERMINAL = 1 << 2;
constexpr uint8_t FLAG_PASS     = 1 << 3;
constexpr uint8_t FLAG_QUEUED   = 1 << 4;
constexpr uint8_t FLAG_HAS_FBV  = 1 << 5;

constexpr size_t NN_CACHE_SIZE  = 1ULL << 16; // 65,536 canonical D4 NN cache slots (~10.5 MB lazy)
constexpr size_t NN_CACHE_MASK  = NN_CACHE_SIZE - 1;
constexpr double SVOI_PRIOR_VAR = 0.09;       // sigma_0 = 0.30 posterior prior std

struct NNCacheEntry {
    uint64_t P_can = 0ULL;
    uint64_t O_can = 0ULL;
    float    disc  = 0.0f;
    float    wdl_p[3] = {0.0f, 0.0f, 0.0f};
    uint16_t prob_q[65] = {}; // Canonical legal-masked softmax priors quantized to [0..65535]
    uint16_t valid = 0;
};

struct TreeNode {
    uint64_t P = 0;
    uint64_t O = 0;
    double   W_u = 0.0;
    double   W_disc = 0.0;
    double   welford_mean = 0.0;   // Running Welford mean of backed-up utilities
    int32_t  child_start = -1;
    int32_t  N = 0;
    int32_t  in_flight = 0;
    int32_t  total_in_flight = 0;
    float    value_u = 0.0f;       // Initial NN value OR exact utility when FLAG_EXACT is set
    float    value_disc = 0.0f;    // Initial NN disc  OR exact disc    when FLAG_EXACT is set
    float    W_u2 = 0.0f;          // Sum of squared backed-up utilities for LCB root selection
    float    value_m2 = 0.0f;      // Welford M2 sum of squared deviations for VoI sigma_hat
    float    bound_L = -2.0f;      // Exact Negamax proven lower bound on STM utility
    float    bound_U =  2.0f;      // Exact Negamax proven upper bound on STM utility
    float    q_fbv   =  0.0f;      // F_BV Free-Energy Minimax value estimate (STM)
    uint8_t  empties = 0;
    uint8_t  num_actions = 0;
    uint8_t  flags = 0;
    int8_t   proven_outcome = 0;   // 0=unproven, +1=proven win (STM), -1=proven loss (STM), 2=proven draw
};
static_assert(sizeof(TreeNode) == 88, "TreeNode expected to be 88 bytes");

struct TreeEdge {
    int32_t child_idx = -1;
    float   prior = 0.0f;
    uint8_t action = 0;
    uint8_t pad[3] = {0, 0, 0};
};
static_assert(sizeof(TreeEdge) == 12);

struct PathStep {
    int32_t parent;
    int32_t child;
};

struct PendingPath {
    int32_t path_offset; // index into flat path_steps_ buffer
    int32_t path_len;
    int32_t leaf_idx;
};

struct ImmediateBackup {
    int32_t path_offset;
    int32_t path_len;
    double  leaf_u;
    double  leaf_disc;
};

struct TreeSession {
    ExactSolver solver;

    // Pre-allocated flat arenas (reused with 0 mallocs across moves!)
    std::vector<TreeNode> nodes;
    std::vector<TreeEdge> edges;
    std::vector<TreeNode> nodes_tmp;
    std::vector<TreeEdge> edges_tmp;
    std::vector<int32_t>  remap_tmp;

    // Per-wave reusable scratch buffers
    std::vector<PathStep>        path_steps;
    std::vector<PendingPath>     pending_nn;
    std::vector<int32_t>         unique_leaves;
    std::vector<ImmediateBackup> immediate_backups;

    // Current search parameters
    int      num_sims           = 128;
    int      batch_leaves       = 16;
    int      exact_root_empties = 14;
    int      exact_leaf_empties = 12;
    double   c_puct             = 1.5;
    double   fpu_reduction      = 0.25;
    double   score_weight       = 0.12;
    double   virtual_loss       = 1.0;
    double   dirichlet_alpha    = 0.3;
    double   dirichlet_eps      = 0.0;
    std::mt19937_64 rng{42};

    // Current search state
    int      sims_done            = 0;
    int      pending_wave_sims    = 0;
    bool     solved_at_root       = false;
    bool     root_exact_flag      = false;
    bool     root_forced_unvalued = false;
    bool     wave_is_root         = false;
    int      root_solved_move     = -1;
    float    root_solved_disc     = 0.0f;
    float    root_solved_q        = 0.0f;
    int32_t  last_reused_visits   = 0;
    double   prev_score_weight    = -1.0;
    int      prev_exact_leaf_emp  = -1;

    // Telemetry counters for current search:
    // [0]=sims_done, [1]=nn_leaves, [2]=nn_waves, [3]=exact_calls, [4]=exact_cache_hits, [5]=terminal_hits
    uint64_t stats[6] = {0, 0, 0, 0, 0, 0};

    // SVoI-F_BV configuration (default disabled for 100% bit-exact Track-1 compatibility!)
    bool     enable_svoi             = false;
    double   f_bv_beta               = 0.0;
    double   voi_weight              = 0.0;
    double   voi_stop_thresh         = 0.0;
    bool     use_transposition_cache = false;

    // Canonical 8-way D4 NN transposition cache (lazily allocated on first use; 0 hot-loop mallocs)
    std::vector<NNCacheEntry> nn_cache;

    // SVoI-F_BV per-search telemetry counters
    uint64_t svoi_tt_hits     = 0;
    uint64_t svoi_tt_probes   = 0;
    uint64_t svoi_pruned_edges = 0;

    explicit TreeSession(int tt_log2_entries = 20) : solver(tt_log2_entries) {
        nodes.reserve(65536);
        edges.reserve(524288);
        nodes_tmp.reserve(65536);
        edges_tmp.reserve(524288);
        remap_tmp.reserve(65536);
        path_steps.reserve(4096);
        pending_nn.reserve(256);
        unique_leaves.reserve(256);
        immediate_backups.reserve(256);
    }

    void ensure_nn_cache() {
        if (nn_cache.empty()) {
            nn_cache.resize(NN_CACHE_SIZE);
        }
    }

    void clear_nn_cache() noexcept {
        if (!nn_cache.empty()) {
            std::fill(nn_cache.begin(), nn_cache.end(), NNCacheEntry{});
        }
    }

    void set_svoi_config(int p_enable_svoi, float p_f_bv_beta, float p_voi_weight,
                         float p_voi_stop_thresh, int p_use_tc) {
        enable_svoi             = (p_enable_svoi != 0);
        f_bv_beta               = std::max(0.0, static_cast<double>(p_f_bv_beta));
        voi_weight              = std::max(0.0, static_cast<double>(p_voi_weight));
        voi_stop_thresh         = std::max(0.0, static_cast<double>(p_voi_stop_thresh));
        use_transposition_cache = (p_use_tc != 0);
        if (use_transposition_cache) {
            ensure_nn_cache();
        }
    }

    void clear_tree() noexcept {
        nodes.clear();
        edges.clear();
        last_reused_visits = 0;
        prev_score_weight = -1.0;
        prev_exact_leaf_emp = -1;
    }

    static inline int8_t disc_to_proven(double d) noexcept {
        if (d > 0.5) return 1;
        if (d < -0.5) return -1;
        return 2;
    }

    int32_t alloc_node(uint64_t P, uint64_t O) {
        const int32_t idx = static_cast<int32_t>(nodes.size());
        TreeNode nd{};
        nd.P = P;
        nd.O = O;
        nd.empties = static_cast<uint8_t>(64 - popcnt(P | O));

        const uint64_t moves = legal_moves(P, O);
        if (moves) {
            nd.num_actions = static_cast<uint8_t>(popcnt(moves));
        } else if (legal_moves(O, P)) {
            nd.num_actions = 1;
            nd.flags |= FLAG_PASS;
        } else {
            nd.num_actions = 0;
            nd.flags |= (FLAG_TERMINAL | FLAG_EXACT | FLAG_EXPANDED);
            nd.value_disc = static_cast<float>(terminal_score(P, O));
            nd.value_u = static_cast<float>(exact_disc_to_utility(nd.value_disc, score_weight));
            nd.bound_L = nd.value_u;
            nd.bound_U = nd.value_u;
            nd.q_fbv   = nd.value_u;
            nd.proven_outcome = disc_to_proven(nd.value_disc);
        }
        nodes.push_back(nd);
        return idx;
    }

    void apply_dirichlet_priors(double* priors, int n_act) {
        if (n_act <= 1 || dirichlet_eps <= 0.0 || dirichlet_alpha <= 0.0) return;
        std::gamma_distribution<double> gdist(dirichlet_alpha, 1.0);
        double noise[36];
        double nsum = 0.0;
        for (int k = 0; k < n_act; ++k) {
            noise[k] = gdist(rng);
            nsum += noise[k];
        }
        if (nsum > 0.0) {
            const double eps = dirichlet_eps;
            const double one_m = 1.0 - eps;
            for (int k = 0; k < n_act; ++k) {
                priors[k] = one_m * priors[k] + eps * (noise[k] / nsum);
            }
        }
    }

    void expand_node_from_cache(int32_t node_idx, const NNCacheEntry& entry, int sym, bool apply_dirichlet) {
        TreeNode& nd = nodes[node_idx];
        const uint8_t n_act = nd.num_actions;
        const int32_t e_start = static_cast<int32_t>(edges.size());
        nd.child_start = e_start;

        uint8_t actions[36];
        if (nd.flags & FLAG_PASS) {
            actions[0] = PASS_ACTION;
        } else {
            uint64_t m = legal_moves(nd.P, nd.O);
            int k = 0;
            while (m && k < 36) {
                actions[k++] = static_cast<uint8_t>(ctz(m));
                m &= m - 1ULL;
            }
        }

        double priors[36];
        if (n_act == 1) {
            priors[0] = 1.0;
        } else if (n_act > 1) {
            const auto& dmap = tbl().d4_map[sym];
            double psum = 0.0;
            for (int k = 0; k < n_act; ++k) {
                const double p = static_cast<double>(entry.prob_q[dmap[actions[k]]]) / 65535.0;
                priors[k] = p;
                psum += p;
            }
            if (psum > 1e-9) {
                const double inv = 1.0 / psum;
                for (int k = 0; k < n_act; ++k) priors[k] *= inv;
            } else {
                const double inv = 1.0 / static_cast<double>(n_act);
                for (int k = 0; k < n_act; ++k) priors[k] = inv;
            }
            if (apply_dirichlet) apply_dirichlet_priors(priors, n_act);
        }

        for (int k = 0; k < n_act; ++k) {
            TreeEdge e{};
            e.child_idx = -1;
            e.prior = static_cast<float>(priors[k]);
            e.action = actions[k];
            edges.push_back(e);
        }

        TreeNode& nd2 = nodes[node_idx];
        const double d_clamped = std::clamp(static_cast<double>(entry.disc), -64.0, 64.0);
        const double wdl_val = static_cast<double>(entry.wdl_p[2]) - static_cast<double>(entry.wdl_p[0]);
        const double u_val = wdl_val + score_weight * std::tanh(d_clamped / 24.0);
        nd2.value_disc = static_cast<float>(d_clamped);
        nd2.value_u = static_cast<float>(u_val);
        nd2.flags |= FLAG_EXPANDED;
    }

    void expand_node_from_nn(int32_t node_idx, float disc, const float* wdl_probs_3,
                             const float* pol_logits_65, bool apply_dirichlet) {
        TreeNode& nd = nodes[node_idx];
        const uint8_t n_act = nd.num_actions;
        const int32_t e_start = static_cast<int32_t>(edges.size());
        nd.child_start = e_start;

        uint8_t actions[36];
        if (nd.flags & FLAG_PASS) {
            actions[0] = PASS_ACTION;
        } else {
            uint64_t m = legal_moves(nd.P, nd.O);
            int k = 0;
            while (m && k < 36) {
                actions[k++] = static_cast<uint8_t>(ctz(m));
                m &= m - 1ULL;
            }
        }

        // Numerically stable masked softmax over legal actions
        double priors[36];
        if (n_act == 1) {
            priors[0] = 1.0;
        } else if (n_act > 1) {
            double max_l = -1e30;
            for (int k = 0; k < n_act; ++k) {
                const double v = static_cast<double>(pol_logits_65[actions[k]]);
                if (v > max_l) max_l = v;
            }
            double sum_e = 0.0;
            for (int k = 0; k < n_act; ++k) {
                priors[k] = std::exp(static_cast<double>(pol_logits_65[actions[k]]) - max_l);
                sum_e += priors[k];
            }
            if (sum_e > 0.0 && std::isfinite(sum_e)) {
                const double inv = 1.0 / sum_e;
                for (int k = 0; k < n_act; ++k) priors[k] *= inv;
            } else {
                const double inv = 1.0 / static_cast<double>(n_act);
                for (int k = 0; k < n_act; ++k) priors[k] = inv;
            }
        }

        const double d_clamped = std::clamp(static_cast<double>(disc), -64.0, 64.0);

        // Populate canonical 8-way D4 NN transposition cache BEFORE Dirichlet root noise!
        if (use_transposition_cache && !nn_cache.empty()) {
            uint64_t P_can = 0ULL, O_can = 0ULL;
            int sym = 0;
            canonical_d4_board(nd.P, nd.O, P_can, O_can, sym);
            const size_t slot = static_cast<size_t>(nn_hash_key(P_can, O_can) & NN_CACHE_MASK);
            NNCacheEntry& ce = nn_cache[slot];
            ce.P_can = P_can;
            ce.O_can = O_can;
            ce.disc  = static_cast<float>(d_clamped);
            ce.wdl_p[0] = wdl_probs_3[0];
            ce.wdl_p[1] = wdl_probs_3[1];
            ce.wdl_p[2] = wdl_probs_3[2];
            std::memset(ce.prob_q, 0, sizeof(ce.prob_q));
            const auto& dmap = tbl().d4_map[sym];
            for (int k = 0; k < n_act; ++k) {
                const long qv = std::lround(priors[k] * 65535.0);
                ce.prob_q[dmap[actions[k]]] = static_cast<uint16_t>(std::clamp(qv, 0L, 65535L));
            }
            ce.valid = 1;
        }

        if (apply_dirichlet) {
            apply_dirichlet_priors(priors, n_act);
        }

        for (int k = 0; k < n_act; ++k) {
            TreeEdge e{};
            e.child_idx = -1;
            e.prior = static_cast<float>(priors[k]);
            e.action = actions[k];
            edges.push_back(e);
        }

        // Re-fetch `nodes[node_idx]` by index
        TreeNode& nd2 = nodes[node_idx];
        const double wdl_val = static_cast<double>(wdl_probs_3[2]) - static_cast<double>(wdl_probs_3[0]);
        const double u_val = wdl_val + score_weight * std::tanh(d_clamped / 24.0);

        nd2.value_disc = static_cast<float>(d_clamped);
        nd2.value_u = static_cast<float>(u_val);
        nd2.flags |= FLAG_EXPANDED;
    }

    int32_t select_child_index(int32_t parent_idx) {
        const TreeNode& par = nodes[parent_idx];
        const int32_t e_start = par.child_start;
        const int n_act = par.num_actions;

        int best_edge_offset = 0;
        if (n_act > 1) {
            double visited_prior_sum = 0.0;
            bool has_non_loss_child = false;
            bool has_undominated_child = false;
            const bool check_interval = (enable_svoi && par.bound_L > -1.5f);

            for (int k = 0; k < n_act; ++k) {
                const int32_t cidx = edges[e_start + k].child_idx;
                if (cidx >= 0) {
                    const TreeNode& ch = nodes[cidx];
                    if ((ch.N + ch.in_flight) > 0) {
                        visited_prior_sum += static_cast<double>(edges[e_start + k].prior);
                    }
                    if (ch.proven_outcome != 1) {
                        has_non_loss_child = true;
                    }
                    if (!check_interval || (-ch.bound_L >= par.bound_L - 1e-6f)) {
                        has_undominated_child = true;
                    }
                } else {
                    has_non_loss_child = true;
                    has_undominated_child = true;
                }
            }

            const double max_u = 1.0 + score_weight;
            const double eff_vl = virtual_loss * max_u;
            const double eff_fpu_red = (parent_idx == 0) ? std::min(fpu_reduction, 0.05) : fpu_reduction;
            const double parent_q = (enable_svoi && f_bv_beta > 0.0 && (par.flags & FLAG_HAS_FBV))
                ? static_cast<double>(par.q_fbv)
                : ((par.N > 0) ? (par.W_u / static_cast<double>(par.N))
                               : static_cast<double>(par.value_u));
            const double fpu_u = parent_q - eff_fpu_red * std::sqrt(std::max(0.0, visited_prior_sum));
            const double sqrt_par = std::sqrt(static_cast<double>(par.N + par.total_in_flight) + 1.0);

            // Precompute child Q estimates & find best_q for analytical Bayes-VoI when SVoI is active
            double child_qs[36];
            double child_denoms[36];
            double child_sigs[36];
            bool   child_skip[36];
            bool   child_exact[36];
            double best_q_for_voi = -1e30;

            for (int k = 0; k < n_act; ++k) {
                const TreeEdge& ed = edges[e_start + k];
                double q_parent = fpu_u;
                double denom = 1.0;
                double sig = std::sqrt(SVOI_PRIOR_VAR);
                bool skip = false;
                bool is_exact_known = false;

                if (ed.child_idx >= 0) {
                    const TreeNode& ch = nodes[ed.child_idx];
                    if (has_non_loss_child && ch.proven_outcome == 1) {
                        skip = true;
                    }
                    if (!skip && check_interval && has_undominated_child &&
                        (-ch.bound_L < par.bound_L - 1e-6f)) {
                        skip = true;
                        svoi_pruned_edges += 1;
                    }
                    is_exact_known = (((ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) != 0) && (ch.N > 0))
                                  || (enable_svoi && (ch.bound_U - ch.bound_L <= 1e-5f) && (ch.N > 0));
                    const int eff_n = ch.N + ch.in_flight;
                    if (eff_n == 0) {
                        q_parent = fpu_u;
                    } else if (ch.N == 0) {
                        q_parent = std::min(fpu_u, -max_u);
                    } else {
                        const double base_ch_q = (enable_svoi && f_bv_beta > 0.0 && (ch.flags & FLAG_HAS_FBV))
                            ? static_cast<double>(ch.q_fbv)
                            : (ch.W_u / static_cast<double>(ch.N));
                        const double eff_w = static_cast<double>(ch.N) * base_ch_q
                                           + static_cast<double>(ch.in_flight) * eff_vl;
                        q_parent = -eff_w / static_cast<double>(eff_n);
                        sig = is_exact_known
                            ? 0.0
                            : std::sqrt((static_cast<double>(ch.value_m2) + SVOI_PRIOR_VAR) /
                                        static_cast<double>(ch.N + 1));
                    }
                    denom = 1.0 + static_cast<double>(eff_n);
                }

                child_qs[k]     = q_parent;
                child_denoms[k] = denom;
                child_sigs[k]   = sig;
                child_skip[k]   = skip;
                child_exact[k]  = is_exact_known;
                if (!skip && ed.child_idx >= 0 && nodes[ed.child_idx].N > 0 && q_parent > best_q_for_voi) {
                    best_q_for_voi = q_parent;
                }
            }
            if (best_q_for_voi < -1e20) best_q_for_voi = parent_q;

            double best_score = -1e30;
            for (int k = 0; k < n_act; ++k) {
                if (child_skip[k]) continue;
                const TreeEdge& ed = edges[e_start + k];
                const double u_bonus = child_exact[k]
                    ? 0.0
                    : (c_puct * static_cast<double>(ed.prior) * (sqrt_par / child_denoms[k]));
                double voi_bonus = 0.0;
                if (enable_svoi && voi_weight > 0.0 && !child_exact[k] && child_sigs[k] > 1e-6) {
                    const double z = std::max(0.0, best_q_for_voi - child_qs[k]) /
                                     std::max(1e-4, child_sigs[k]);
                    voi_bonus = voi_weight * child_sigs[k] * gaussian_voi_unit(z);
                }
                const double score = child_qs[k] + u_bonus + voi_bonus;
                if (score > best_score) {
                    best_score = score;
                    best_edge_offset = k;
                }
            }
        }

        const int32_t edge_idx = e_start + best_edge_offset;
        int32_t child_idx = edges[edge_idx].child_idx;
        if (child_idx < 0) {
            const uint8_t act = edges[edge_idx].action;
            const uint64_t P = nodes[parent_idx].P;
            const uint64_t O = nodes[parent_idx].O;
            uint64_t next_P, next_O;
            if (act == PASS_ACTION) {
                next_P = O;
                next_O = P;
            } else {
                const uint64_t f = compute_flips(P, O, static_cast<int>(act));
                next_O = P | f | (1ULL << act);
                next_P = O ^ f;
            }
            // Allocate child in arena (may reallocate `nodes`, never `edges`)
            child_idx = alloc_node(next_P, next_O);
            edges[edge_idx].child_idx = child_idx;
        }
        return child_idx;
    }

    inline void update_bounds_from_children(int32_t par_idx) noexcept {
        TreeNode& par = nodes[par_idx];
        if (par.child_start < 0 || par.num_actions == 0) return;
        float best_L = -2.0f;
        float best_U = -2.0f;
        for (int k = 0; k < par.num_actions; ++k) {
            const int32_t cidx = edges[par.child_start + k].child_idx;
            if (cidx < 0) {
                best_U = 2.0f;
            } else {
                const TreeNode& ch = nodes[cidx];
                const float c_lo_for_par = -ch.bound_U;
                const float c_hi_for_par = -ch.bound_L;
                if (c_lo_for_par > best_L) best_L = c_lo_for_par;
                if (c_hi_for_par > best_U) best_U = c_hi_for_par;
            }
        }
        if (best_L > par.bound_L) par.bound_L = best_L;
        if (best_U < par.bound_U) par.bound_U = best_U;
        if (par.bound_L > par.bound_U) par.bound_L = par.bound_U;
        if (par.proven_outcome == 0 && (par.bound_U - par.bound_L) <= 1e-5f) {
            const double exact_u = 0.5 * (static_cast<double>(par.bound_L) + static_cast<double>(par.bound_U));
            if (exact_u > 0.5) par.proven_outcome = 1;
            else if (exact_u < -0.5) par.proven_outcome = -1;
            else par.proven_outcome = 2;
        }
    }

    inline void update_fbv_value(int32_t par_idx) noexcept {
        TreeNode& par = nodes[par_idx];
        if (par.child_start < 0 || par.num_actions == 0) return;
        int64_t n_tot = 0;
        double v_c[36];
        int32_t n_c[36];
        int cnt = 0;
        double v_max = -1e30;
        for (int k = 0; k < par.num_actions; ++k) {
            const int32_t cidx = edges[par.child_start + k].child_idx;
            if (cidx < 0) continue;
            const TreeNode& ch = nodes[cidx];
            if (ch.N <= 0) continue;
            const double ch_q = (ch.flags & FLAG_HAS_FBV)
                ? static_cast<double>(ch.q_fbv)
                : (ch.W_u / static_cast<double>(ch.N));
            const double val_for_par = -ch_q;
            v_c[cnt] = val_for_par;
            n_c[cnt] = ch.N;
            n_tot += ch.N;
            if (val_for_par > v_max) v_max = val_for_par;
            ++cnt;
        }
        if (cnt == 0 || n_tot <= 0) return;
        double q_val;
        if (cnt == 1) {
            q_val = v_c[0];
        } else {
            const double beta_eff = std::clamp(
                f_bv_beta * std::sqrt(std::log(1.0 + static_cast<double>(n_tot))), 1e-4, 60.0);
            const double inv_n = 1.0 / static_cast<double>(n_tot);
            double sum_exp = 0.0;
            for (int i = 0; i < cnt; ++i) {
                sum_exp += (static_cast<double>(n_c[i]) * inv_n) * std::exp(beta_eff * (v_c[i] - v_max));
            }
            q_val = v_max + std::log(std::max(1e-300, sum_exp)) / beta_eff;
        }
        par.q_fbv = static_cast<float>(
            std::clamp(q_val, static_cast<double>(par.bound_L), static_cast<double>(par.bound_U)));
        par.flags |= FLAG_HAS_FBV;
    }

    inline void update_welford(TreeNode& nd, double u) noexcept {
        const double delta = u - nd.welford_mean;
        nd.welford_mean += delta / static_cast<double>(nd.N);
        const double delta2 = u - nd.welford_mean;
        nd.value_m2 += static_cast<float>(delta * delta2);
    }

    inline void propagate_proven_outcome(int32_t parent_idx, int8_t child_proven) noexcept {
        if (child_proven == 0) return;
        TreeNode& par = nodes[parent_idx];
        if (par.proven_outcome != 0) return;
        // If child is proven lost for opponent, parent has a forced win!
        if (child_proven == -1) {
            par.proven_outcome = 1;
            return;
        }
        // Child is proven win (+1) or proven draw (2) for opponent -> check if ALL children proven
        if (par.child_start < 0 || par.num_actions == 0) return;
        bool has_draw = false;
        for (int k = 0; k < par.num_actions; ++k) {
            const int32_t cidx = edges[par.child_start + k].child_idx;
            if (cidx < 0) return;
            const int8_t cp = nodes[cidx].proven_outcome;
            if (cp == 0) return;
            if (cp == -1) {
                par.proven_outcome = 1;
                return;
            }
            if (cp == 2) has_draw = true;
        }
        par.proven_outcome = has_draw ? 2 : -1;
    }

    void backup_path(int32_t path_offset, int32_t path_len, double leaf_u, double leaf_disc) noexcept {
        double cur_u = leaf_u;
        double cur_d = leaf_disc;
        for (int i = path_len - 1; i >= 0; --i) {
            const PathStep step = path_steps[path_offset + i];
            TreeNode& ch  = nodes[step.child];
            TreeNode& par = nodes[step.parent];
            ch.in_flight -= 1;
            par.total_in_flight -= 1;
            ch.N += 1;
            ch.W_u += cur_u;
            ch.W_disc += cur_d;
            ch.W_u2 += static_cast<float>(cur_u * cur_u);
            update_welford(ch, cur_u);
            if (ch.proven_outcome != 0 && par.proven_outcome == 0) {
                propagate_proven_outcome(step.parent, ch.proven_outcome);
            }
            if (ch.bound_L > -1.9f || ch.bound_U < 1.9f) {
                update_bounds_from_children(step.parent);
            }
            if (enable_svoi && f_bv_beta > 0.0) {
                update_fbv_value(step.parent);
            }
            cur_u = -cur_u;
            cur_d = -cur_d;
        }
        nodes[0].N += 1;
        nodes[0].W_u += cur_u;
        nodes[0].W_disc += cur_d;
        nodes[0].W_u2 += static_cast<float>(cur_u * cur_u);
        update_welford(nodes[0], cur_u);
    }

    float compute_root_top2_voi() const noexcept {
        if (solved_at_root || nodes.empty()) return 0.0f;
        const TreeNode& root = nodes[0];
        if (!(root.flags & FLAG_EXPANDED) || root.child_start < 0 || root.num_actions <= 1) return 0.0f;
        if (root.proven_outcome != 0) return 0.0f;

        const int n_act = root.num_actions;
        const int32_t e_start = root.child_start;
        double cand_q[36];
        double cand_sig[36];
        bool   dominated[36];
        int    best_k = -1;
        double best_q = -1e30;
        int    active_cnt = 0;

        const double parent_q = (enable_svoi && f_bv_beta > 0.0 && (root.flags & FLAG_HAS_FBV))
            ? static_cast<double>(root.q_fbv)
            : ((root.N > 0) ? (root.W_u / static_cast<double>(root.N))
                            : static_cast<double>(root.value_u));

        for (int k = 0; k < n_act; ++k) {
            const TreeEdge& ed = edges[e_start + k];
            dominated[k] = false;
            if (ed.child_idx < 0) {
                cand_q[k] = parent_q - 0.05;
                cand_sig[k] = std::sqrt(SVOI_PRIOR_VAR);
                ++active_cnt;
            } else {
                const TreeNode& ch = nodes[ed.child_idx];
                if (enable_svoi && root.bound_L > -1.5f && (-ch.bound_L < root.bound_L - 1e-6f)) {
                    dominated[k] = true;
                    continue;
                }
                if (ch.proven_outcome == -1) return 0.0f; // root has a proven winning move
                ++active_cnt;
                if (ch.N > 0) {
                    const double ch_q = (enable_svoi && f_bv_beta > 0.0 && (ch.flags & FLAG_HAS_FBV))
                        ? static_cast<double>(ch.q_fbv)
                        : (ch.W_u / static_cast<double>(ch.N));
                    cand_q[k] = -ch_q;
                    if ((ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) || (ch.bound_U - ch.bound_L <= 1e-5f)) {
                        cand_sig[k] = 0.0;
                    } else {
                        cand_sig[k] = std::sqrt((static_cast<double>(ch.value_m2) + SVOI_PRIOR_VAR) /
                                                static_cast<double>(ch.N + 1));
                    }
                    if (cand_q[k] > best_q) {
                        best_q = cand_q[k];
                        best_k = k;
                    }
                } else {
                    cand_q[k] = parent_q - 0.05;
                    cand_sig[k] = std::sqrt(SVOI_PRIOR_VAR);
                }
            }
        }
        if (active_cnt <= 1) return 0.0f;
        if (best_k < 0) return static_cast<float>(std::sqrt(SVOI_PRIOR_VAR) * 0.3989422804);

        double max_voi = 0.0;
        for (int k = 0; k < n_act; ++k) {
            if (dominated[k] || k == best_k) continue;
            const double sig = cand_sig[k];
            if (sig <= 1e-6) continue;
            const double z = std::max(0.0, best_q - cand_q[k]) / sig;
            const double voi = sig * gaussian_voi_unit(z);
            if (voi > max_voi) max_voi = voi;
        }
        return static_cast<float>(max_voi);
    }

    bool try_reuse_subtree(uint64_t P, uint64_t O) {
        if (nodes.empty() || !(nodes[0].flags & FLAG_EXPANDED) || nodes[0].child_start < 0) {
            return false;
        }
        int32_t match_idx = -1;
        const TreeNode& r0 = nodes[0];
        // Search depth 1 (our move) and depth 2 (our move + opponent reply / pass)
        for (int k = 0; k < r0.num_actions && match_idx < 0; ++k) {
            const int32_t c1 = edges[r0.child_start + k].child_idx;
            if (c1 <= 0) continue;
            const TreeNode& n1 = nodes[c1];
            if (n1.P == P && n1.O == O && (n1.flags & FLAG_EXPANDED) &&
                !(n1.flags & (FLAG_EXACT | FLAG_TERMINAL))) {
                match_idx = c1;
                break;
            }
            if ((n1.flags & FLAG_EXPANDED) && n1.child_start >= 0) {
                for (int j = 0; j < n1.num_actions; ++j) {
                    const int32_t c2 = edges[n1.child_start + j].child_idx;
                    if (c2 <= 0) continue;
                    const TreeNode& n2 = nodes[c2];
                    if (n2.P == P && n2.O == O && (n2.flags & FLAG_EXPANDED) &&
                        !(n2.flags & (FLAG_EXACT | FLAG_TERMINAL))) {
                        match_idx = c2;
                        break;
                    }
                }
            }
        }
        if (match_idx <= 0) return false;

        // Clean BFS arena compaction from `match_idx` -> `nodes_tmp` / `edges_tmp` (0 stale indices!)
        nodes_tmp.clear();
        edges_tmp.clear();
        remap_tmp.assign(nodes.size(), -1);

        auto copy_node = [&](int32_t old_idx) -> int32_t {
            if (remap_tmp[old_idx] >= 0) return remap_tmp[old_idx];
            const int32_t new_idx = static_cast<int32_t>(nodes_tmp.size());
            TreeNode cp = nodes[old_idx];
            cp.in_flight = 0;
            cp.total_in_flight = 0;
            cp.flags &= static_cast<uint8_t>(~FLAG_QUEUED);
            cp.child_start = -1;
            nodes_tmp.push_back(cp);
            remap_tmp[old_idx] = new_idx;
            return new_idx;
        };

        // Track `(old_idx, new_idx)` queue via parallel vectors? No: iterate `q_idx` over `nodes_tmp`
        // by storing `old_idx` temporarily in `child_start` before wiring!
        std::vector<int32_t> bfs_old;
        bfs_old.reserve(std::min<size_t>(nodes.size(), 4096));
        (void)copy_node(match_idx);
        bfs_old.push_back(match_idx);

        for (size_t q = 0; q < bfs_old.size(); ++q) {
            const int32_t old_u = bfs_old[q];
            const int32_t new_u = remap_tmp[old_u];
            const TreeNode& orig = nodes[old_u];
            if ((orig.flags & FLAG_EXPANDED) && orig.child_start >= 0 && orig.num_actions > 0) {
                const int32_t new_e_start = static_cast<int32_t>(edges_tmp.size());
                nodes_tmp[new_u].child_start = new_e_start;
                for (int k = 0; k < orig.num_actions; ++k) {
                    TreeEdge ed = edges[orig.child_start + k];
                    if (ed.child_idx >= 0) {
                        const int32_t old_c = ed.child_idx;
                        const bool unseen = (remap_tmp[old_c] < 0);
                        ed.child_idx = copy_node(old_c);
                        if (unseen) bfs_old.push_back(old_c);
                    }
                    edges_tmp.push_back(ed);
                }
            }
        }

        nodes.swap(nodes_tmp);
        edges.swap(edges_tmp);
        last_reused_visits = nodes[0].N;
        return true;
    }

    int begin_search(uint64_t P, uint64_t O,
                     int p_num_sims, int p_batch_leaves,
                     int p_exact_root_empties, int p_exact_leaf_empties,
                     float p_c_puct, float p_fpu_reduction,
                     float p_score_weight, float p_virtual_loss,
                     float p_dir_alpha, float p_dir_eps, uint64_t p_seed) {
        path_steps.clear();
        pending_nn.clear();
        unique_leaves.clear();
        immediate_backups.clear();
        std::memset(stats, 0, sizeof(stats));
        svoi_tt_hits      = 0;
        svoi_tt_probes    = 0;
        svoi_pruned_edges = 0;
        if (use_transposition_cache) ensure_nn_cache();

        const int new_exact_leaf = std::max(0, p_exact_leaf_empties);
        const double new_score_w = static_cast<double>(p_score_weight);
        const bool can_reuse = (p_dir_eps <= 0.0f && !solved_at_root && !nodes.empty() &&
                                std::abs(prev_score_weight - new_score_w) < 1e-9 &&
                                prev_exact_leaf_emp == new_exact_leaf);

        num_sims           = std::max(1, p_num_sims);
        batch_leaves       = std::max(1, p_batch_leaves);
        exact_root_empties = std::max(0, p_exact_root_empties);
        exact_leaf_empties = new_exact_leaf;
        c_puct             = static_cast<double>(p_c_puct);
        fpu_reduction      = static_cast<double>(p_fpu_reduction);
        score_weight       = new_score_w;
        virtual_loss       = static_cast<double>(p_virtual_loss);
        dirichlet_alpha    = static_cast<double>(p_dir_alpha);
        dirichlet_eps      = static_cast<double>(p_dir_eps);
        if (p_seed != 0) rng.seed(p_seed);

        sims_done            = 0;
        pending_wave_sims    = 0;
        solved_at_root       = false;
        root_exact_flag      = false;
        root_forced_unvalued = false;
        wave_is_root         = false;
        root_solved_move     = -1;
        root_solved_disc     = 0.0f;
        root_solved_q        = 0.0f;
        last_reused_visits   = 0;

        const int empties = 64 - popcnt(P | O);
        const uint64_t mv_mask = legal_moves(P, O);
        const bool is_pass = (mv_mask == 0ULL && legal_moves(O, P) != 0ULL);
        const bool is_term = (mv_mask == 0ULL && !is_pass);
        const int n_act = is_term ? 0 : (is_pass ? 1 : popcnt(mv_mask));

        // 1. Terminal board fast path
        if (is_term) {
            nodes.clear();
            edges.clear();
            (void)alloc_node(P, O);
            stats[5] += 1; // terminal_hits
            solved_at_root   = true;
            root_exact_flag  = true;
            root_solved_move = -1;
            root_solved_disc = nodes[0].value_disc;
            root_solved_q    = nodes[0].value_u;
            prev_score_weight = score_weight;
            prev_exact_leaf_emp = exact_leaf_empties;
            return 1;
        }

        // 2. Exact C++20 endgame solver handoff at root (100% mathematically optimal!)
        if (exact_root_empties > 0 && empties <= exact_root_empties) {
            nodes.clear();
            edges.clear();
            (void)alloc_node(P, O);
            uint64_t dummy_nodes = 0;
            int ex_sc = 0;
            const int best_sq = solver.solve_best_move(P, O, ex_sc, dummy_nodes);
            stats[3] += 1; // exact_calls
            solved_at_root   = true;
            root_exact_flag  = true;
            root_solved_move = best_sq;
            root_solved_disc = static_cast<float>(ex_sc);
            root_solved_q    = static_cast<float>(exact_disc_to_utility(ex_sc, score_weight));
            prev_score_weight = score_weight;
            prev_exact_leaf_emp = exact_leaf_empties;
            return 1;
        }

        // 3. Forced pass at root (no move decision; explicitly flagged unvalued!)
        if (is_pass) {
            nodes.clear();
            edges.clear();
            (void)alloc_node(P, O);
            solved_at_root       = true;
            root_exact_flag      = false;
            root_forced_unvalued = true;
            root_solved_move     = -1;
            root_solved_disc     = 0.0f;
            root_solved_q        = 0.0f;
            prev_score_weight = score_weight;
            prev_exact_leaf_emp = exact_leaf_empties;
            return 1;
        }

        // 4. Single forced legal move at root (when not collecting training policy with Dirichlet noise)
        // Flagged `root_forced_unvalued = true` so self-play NEVER poisons retrograde chains with 0.0!
        if (n_act == 1 && dirichlet_eps <= 0.0) {
            nodes.clear();
            edges.clear();
            (void)alloc_node(P, O);
            solved_at_root       = true;
            root_exact_flag      = false;
            root_forced_unvalued = true;
            root_solved_move     = ctz(mv_mask);
            root_solved_disc     = 0.0f;
            root_solved_q        = 0.0f;
            prev_score_weight = score_weight;
            prev_exact_leaf_emp = exact_leaf_empties;
            return 1;
        }

        prev_score_weight = score_weight;
        prev_exact_leaf_emp = exact_leaf_empties;

        // 5. Subtree reuse across consecutive game moves (zero stale indices!)
        if (can_reuse && try_reuse_subtree(P, O)) {
            return 0;
        }

        nodes.clear();
        edges.clear();
        (void)alloc_node(P, O); // nodes[0] = fresh root
        return 0; // NN evaluation waves needed
    }

    int collect_wave(float* out_spatial, float* out_global, int max_batch) {
        if (solved_at_root || max_batch <= 0) return 0;

        // Wave 0: expand root node (with instant D4 canonical transposition cache check!)
        if (!(nodes[0].flags & FLAG_EXPANDED)) {
            bool root_hydrated = false;
            if (use_transposition_cache && !nn_cache.empty()) {
                svoi_tt_probes += 1;
                uint64_t P_can = 0ULL, O_can = 0ULL;
                int sym = 0;
                canonical_d4_board(nodes[0].P, nodes[0].O, P_can, O_can, sym);
                const size_t slot = static_cast<size_t>(nn_hash_key(P_can, O_can) & NN_CACHE_MASK);
                const NNCacheEntry& ce = nn_cache[slot];
                if (ce.valid && ce.P_can == P_can && ce.O_can == O_can) {
                    svoi_tt_hits += 1;
                    expand_node_from_cache(0, ce, sym, true);
                    nodes[0].N = 1;
                    nodes[0].W_u = nodes[0].value_u;
                    nodes[0].W_disc = nodes[0].value_disc;
                    nodes[0].W_u2 = nodes[0].value_u * nodes[0].value_u;
                    nodes[0].welford_mean = nodes[0].value_u;
                    nodes[0].value_m2 = 0.0f;
                    root_hydrated = true;
                }
            }
            if (!root_hydrated) {
                unique_leaves.clear();
                pending_nn.clear();
                path_steps.clear();
                immediate_backups.clear();

                unique_leaves.push_back(0);
                nodes[0].flags |= FLAG_QUEUED;
                wave_is_root = true;
                pending_wave_sims = 0;

                extract_features_inplace(nodes[0].P, nodes[0].O, out_spatial, out_global);
                stats[1] += 1; // nn_leaves
                stats[2] += 1; // nn_waves
                return 1;
            }
        }

        // Waves 1..N: loop until we collect >= 1 unique NN leaf OR finish all simulations
        while (sims_done < num_sims) {
            path_steps.clear();
            pending_nn.clear();
            unique_leaves.clear();
            immediate_backups.clear();
            wave_is_root = false;

            if (use_transposition_cache) {
                // Full-Batch Wave Packing: TT-hydrated, exact, and terminal hits back up immediately
                // in ~50 ns (freeing virtual loss at once!) while packing up to `eff_target` genuine
                // uncached NN leaves so every GPU CUDAGraph wave runs 100% saturated!
                const int target_batch = std::min(batch_leaves, max_batch);
                const int eff_target = (sims_done == 0 && nodes[0].N <= 1)
                    ? std::min(target_batch, static_cast<int>(nodes[0].num_actions))
                    : target_batch;
                const int max_pending = std::max(eff_target, eff_target * 2);

                while (sims_done + static_cast<int>(pending_nn.size()) < num_sims &&
                       static_cast<int>(unique_leaves.size()) < eff_target &&
                       static_cast<int>(pending_nn.size()) < max_pending) {
                    const int32_t p_off = static_cast<int32_t>(path_steps.size());
                    int32_t cur = 0;

                    while ((nodes[cur].flags & FLAG_EXPANDED) &&
                           !(nodes[cur].flags & (FLAG_EXACT | FLAG_TERMINAL))) {
                        const int32_t ch = select_child_index(cur);
                        nodes[ch].in_flight += 1;
                        nodes[cur].total_in_flight += 1;
                        path_steps.push_back({cur, ch});
                        cur = ch;
                    }
                    const int32_t p_len = static_cast<int32_t>(path_steps.size()) - p_off;

                    TreeNode& leaf = nodes[cur];
                    if (leaf.flags & FLAG_TERMINAL) {
                        stats[5] += 1;
                        backup_path(p_off, p_len, leaf.value_u, leaf.value_disc);
                        path_steps.resize(static_cast<size_t>(p_off));
                        sims_done += 1;
                    } else if (leaf.flags & FLAG_EXACT) {
                        stats[4] += 1;
                        backup_path(p_off, p_len, leaf.value_u, leaf.value_disc);
                        path_steps.resize(static_cast<size_t>(p_off));
                        sims_done += 1;
                    } else if (exact_leaf_empties > 0 && static_cast<int>(leaf.empties) <= exact_leaf_empties) {
                        uint64_t dummy_nodes = 0;
                        const int ex_sc = solver.solve_score(leaf.P, leaf.O, dummy_nodes);
                        stats[3] += 1;
                        leaf.value_disc = static_cast<float>(ex_sc);
                        leaf.value_u = static_cast<float>(exact_disc_to_utility(ex_sc, score_weight));
                        leaf.bound_L = leaf.value_u;
                        leaf.bound_U = leaf.value_u;
                        leaf.q_fbv   = leaf.value_u;
                        leaf.proven_outcome = disc_to_proven(ex_sc);
                        leaf.flags |= (FLAG_EXACT | FLAG_EXPANDED);
                        backup_path(p_off, p_len, leaf.value_u, leaf.value_disc);
                        path_steps.resize(static_cast<size_t>(p_off));
                        sims_done += 1;
                    } else {
                        bool tc_hit = false;
                        if (!nn_cache.empty() && !(leaf.flags & FLAG_QUEUED)) {
                            svoi_tt_probes += 1;
                            uint64_t P_can = 0ULL, O_can = 0ULL;
                            int sym = 0;
                            canonical_d4_board(leaf.P, leaf.O, P_can, O_can, sym);
                            const size_t slot = static_cast<size_t>(nn_hash_key(P_can, O_can) & NN_CACHE_MASK);
                            const NNCacheEntry& ce = nn_cache[slot];
                            if (ce.valid && ce.P_can == P_can && ce.O_can == O_can) {
                                svoi_tt_hits += 1;
                                expand_node_from_cache(cur, ce, sym, false);
                                backup_path(p_off, p_len, nodes[cur].value_u, nodes[cur].value_disc);
                                path_steps.resize(static_cast<size_t>(p_off));
                                sims_done += 1;
                                tc_hit = true;
                            }
                        }
                        if (!tc_hit) {
                            if (!(leaf.flags & FLAG_QUEUED)) {
                                const int slot = static_cast<int>(unique_leaves.size());
                                leaf.flags |= FLAG_QUEUED;
                                unique_leaves.push_back(cur);
                                extract_features_inplace(
                                    leaf.P, leaf.O,
                                    out_spatial + static_cast<size_t>(slot) * (15 * 64),
                                    out_global  + static_cast<size_t>(slot) * 6);
                            }
                            pending_nn.push_back({p_off, p_len, cur});
                        }
                    }
                }

                stats[0] = static_cast<uint64_t>(sims_done);
                if (!unique_leaves.empty()) {
                    pending_wave_sims = static_cast<int>(pending_nn.size());
                    stats[1] += static_cast<uint64_t>(unique_leaves.size());
                    stats[2] += 1;
                    return static_cast<int>(unique_leaves.size());
                }
                continue;
            }

            // Track-1 exact compatibility path (when D4 transposition cache is disabled)
            const int rem = num_sims - sims_done;
            int cur_batch = std::min({batch_leaves, max_batch, rem});
            if (sims_done == 0 && nodes[0].N <= 1) {
                cur_batch = std::min(cur_batch, static_cast<int>(nodes[0].num_actions));
            }

            for (int s = 0; s < cur_batch; ++s) {
                const int32_t p_off = static_cast<int32_t>(path_steps.size());
                int32_t cur = 0;

                while ((nodes[cur].flags & FLAG_EXPANDED) &&
                       !(nodes[cur].flags & (FLAG_EXACT | FLAG_TERMINAL))) {
                    const int32_t ch = select_child_index(cur);
                    nodes[ch].in_flight += 1;
                    nodes[cur].total_in_flight += 1;
                    path_steps.push_back({cur, ch});
                    cur = ch;
                }
                const int32_t p_len = static_cast<int32_t>(path_steps.size()) - p_off;

                TreeNode& leaf = nodes[cur];
                if (leaf.flags & FLAG_TERMINAL) {
                    stats[5] += 1; // terminal_hits
                    immediate_backups.push_back({p_off, p_len, leaf.value_u, leaf.value_disc});
                } else if (leaf.flags & FLAG_EXACT) {
                    stats[4] += 1; // exact_cache_hits
                    immediate_backups.push_back({p_off, p_len, leaf.value_u, leaf.value_disc});
                } else if (exact_leaf_empties > 0 && static_cast<int>(leaf.empties) <= exact_leaf_empties) {
                    uint64_t dummy_nodes = 0;
                    const int ex_sc = solver.solve_score(leaf.P, leaf.O, dummy_nodes);
                    stats[3] += 1; // exact_calls
                    leaf.value_disc = static_cast<float>(ex_sc);
                    leaf.value_u = static_cast<float>(exact_disc_to_utility(ex_sc, score_weight));
                    leaf.bound_L = leaf.value_u;
                    leaf.bound_U = leaf.value_u;
                    leaf.q_fbv   = leaf.value_u;
                    leaf.proven_outcome = disc_to_proven(ex_sc);
                    leaf.flags |= (FLAG_EXACT | FLAG_EXPANDED);
                    immediate_backups.push_back({p_off, p_len, leaf.value_u, leaf.value_disc});
                } else {
                    if (!(leaf.flags & FLAG_QUEUED)) {
                        const int slot = static_cast<int>(unique_leaves.size());
                        leaf.flags |= FLAG_QUEUED;
                        unique_leaves.push_back(cur);
                        extract_features_inplace(
                            leaf.P, leaf.O,
                            out_spatial + static_cast<size_t>(slot) * (15 * 64),
                            out_global  + static_cast<size_t>(slot) * 6);
                    }
                    pending_nn.push_back({p_off, p_len, cur});
                }
            }

            // Immediately back up terminal and exact-solved paths
            for (const auto& ib : immediate_backups) {
                backup_path(ib.path_offset, ib.path_len, ib.leaf_u, ib.leaf_disc);
            }

            if (!unique_leaves.empty()) {
                // Defer remaining `cur_batch` sim completion count until `apply_wave` finishes
                pending_wave_sims = cur_batch;
                stats[1] += static_cast<uint64_t>(unique_leaves.size());
                stats[2] += 1;
                return static_cast<int>(unique_leaves.size());
            }

            // Entire wave hit terminal or cached exact leaves -> keep looping!
            sims_done += cur_batch;
            stats[0] = static_cast<uint64_t>(sims_done);
        }

        return 0; // All simulations finished!
    }

    int apply_wave(const float* disc_B, const float* wdl_probs_B_3,
                   const float* policy_logits_B_65, int n_leaves) {
        if (n_leaves != static_cast<int>(unique_leaves.size())) return -1;

        for (int i = 0; i < n_leaves; ++i) {
            const int32_t nidx = unique_leaves[i];
            nodes[nidx].flags &= static_cast<uint8_t>(~FLAG_QUEUED);
            const bool is_root_dir = (wave_is_root && nidx == 0);
            expand_node_from_nn(
                nidx,
                disc_B[i],
                wdl_probs_B_3 + static_cast<size_t>(i) * 3,
                policy_logits_B_65 + static_cast<size_t>(i) * 65,
                is_root_dir);
        }

        if (wave_is_root) {
            nodes[0].N = 1;
            nodes[0].W_u = nodes[0].value_u;
            nodes[0].W_disc = nodes[0].value_disc;
            nodes[0].W_u2 = nodes[0].value_u * nodes[0].value_u;
            nodes[0].welford_mean = nodes[0].value_u;
            nodes[0].value_m2 = 0.0f;
            wave_is_root = false;
        } else {
            for (const auto& pp : pending_nn) {
                const TreeNode& leaf = nodes[pp.leaf_idx];
                backup_path(pp.path_offset, pp.path_len, leaf.value_u, leaf.value_disc);
            }
            sims_done += pending_wave_sims;
            stats[0] = static_cast<uint64_t>(sims_done);
            pending_wave_sims = 0;
        }

        unique_leaves.clear();
        pending_nn.clear();
        return (sims_done >= num_sims) ? 1 : 0;
    }

    void get_result(int* out_best_move, float* out_disc_est, float* out_q,
                    float* out_policy_65, uint64_t* out_stats_6) const noexcept {
        if (out_policy_65) std::memset(out_policy_65, 0, 65 * sizeof(float));
        if (out_stats_6) std::memcpy(out_stats_6, stats, 6 * sizeof(uint64_t));

        if (solved_at_root) {
            if (out_best_move) *out_best_move = root_solved_move;
            if (out_disc_est)  *out_disc_est  = root_solved_disc;
            if (out_q)         *out_q         = root_solved_q;
            if (out_policy_65) {
                if (root_solved_move >= 0 && root_solved_move < 64) {
                    out_policy_65[root_solved_move] = 1.0f;
                } else if (nodes[0].flags & FLAG_PASS) {
                    out_policy_65[PASS_ACTION] = 1.0f;
                }
            }
            return;
        }

        const TreeNode& root = nodes[0];
        const int n_act = root.num_actions;
        const int32_t e_start = root.child_start;

        double total_visits = 0.0;
        int    cand_v[36];
        double cand_q[36];
        double cand_var[36];
        int8_t cand_child_proven[36]; // child's STM outcome: -1=root wins, +1=root loses, 2=draw, 0=unproven
        bool   has_proven_win = false;
        bool   has_non_loss   = false;

        for (int k = 0; k < n_act; ++k) {
            const TreeEdge& ed = edges[e_start + k];
            int v = 0;
            double q = -1e6 + static_cast<double>(ed.prior);
            double var_q = 0.25;
            int8_t cp = 0;
            if (ed.child_idx >= 0) {
                const TreeNode& ch = nodes[ed.child_idx];
                v = ch.N;
                cp = ch.proven_outcome;
                if (v > 0) {
                    const double ch_q = (enable_svoi && f_bv_beta > 0.0 && (ch.flags & FLAG_HAS_FBV))
                        ? static_cast<double>(ch.q_fbv)
                        : (ch.W_u / static_cast<double>(v));
                    q = -ch_q;
                    var_q = std::max(0.0, (static_cast<double>(ch.W_u2) / static_cast<double>(v))
                                         - (ch.W_u / static_cast<double>(v)) * (ch.W_u / static_cast<double>(v)));
                } else if (ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) {
                    q = -static_cast<double>(ch.value_u);
                    var_q = 0.0;
                }
                // Defensive check on exact/terminal loss even if proven_outcome wasn't propagated
                if ((ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) && cp == 0) {
                    cp = disc_to_proven(ch.value_disc);
                }
            }
            cand_v[k] = v;
            cand_q[k] = q;
            cand_var[k] = var_q;
            cand_child_proven[k] = cp;
            total_visits += static_cast<double>(v);
            if (cp == -1) has_proven_win = true;
            if (cp != 1)  has_non_loss = true;
        }

        int best_k = 0;
        if (has_proven_win) {
            // 1. Proven win strictly beats all unproven/draw/losing moves; maximize exact Q/margin!
            double best_q = -1e30;
            int best_v = -1;
            for (int k = 0; k < n_act; ++k) {
                if (cand_child_proven[k] != -1) continue;
                if (cand_q[k] > best_q + 1e-9 ||
                    (std::abs(cand_q[k] - best_q) <= 1e-9 && cand_v[k] > best_v)) {
                    best_q = cand_q[k];
                    best_v = cand_v[k];
                    best_k = k;
                }
            }
        } else if (!has_non_loss) {
            // 2. All moves are proven losses: minimize disc loss (avoid -64 wipeouts!)
            double best_q = -1e30;
            int best_v = -1;
            for (int k = 0; k < n_act; ++k) {
                if (cand_q[k] > best_q + 1e-9 ||
                    (std::abs(cand_q[k] - best_q) <= 1e-9 && cand_v[k] > best_v)) {
                    best_q = cand_q[k];
                    best_v = cand_v[k];
                    best_k = k;
                }
            }
        } else {
            // 3. Veto proven losses; apply KataGo LCB among eligible moves with N >= 0.2 * max_N
            int max_v = 0;
            for (int k = 0; k < n_act; ++k) {
                if (cand_child_proven[k] == 1) continue;
                if (cand_v[k] > max_v) max_v = cand_v[k];
            }

            if (max_v < 4) {
                int best_v = -1;
                double best_q = -1e30;
                for (int k = 0; k < n_act; ++k) {
                    if (cand_child_proven[k] == 1) continue;
                    const TreeEdge& ed = edges[e_start + k];
                    if (enable_svoi && root.bound_L > -1.5f && ed.child_idx >= 0 &&
                        (-nodes[ed.child_idx].bound_L < root.bound_L - 1e-6f)) continue;
                    if (cand_v[k] > best_v || (cand_v[k] == best_v && cand_q[k] > best_q)) {
                        best_v = cand_v[k];
                        best_q = cand_q[k];
                        best_k = k;
                    }
                }
            } else {
                const int min_lcb_v = std::max(2, static_cast<int>(std::ceil(0.20 * static_cast<double>(max_v))));
                double best_lcb = -1e30;
                int best_v = -1;
                double best_q = -1e30;
                for (int k = 0; k < n_act; ++k) {
                    if (cand_child_proven[k] == 1) continue;
                    const TreeEdge& ed = edges[e_start + k];
                    if (enable_svoi && root.bound_L > -1.5f && ed.child_idx >= 0 &&
                        (-nodes[ed.child_idx].bound_L < root.bound_L - 1e-6f)) continue;
                    const bool is_draw_proof = (cand_child_proven[k] == 2 && cand_v[k] >= 1);
                    if (!is_draw_proof && cand_v[k] < min_lcb_v) continue;

                    double lcb;
                    if (is_draw_proof) {
                        lcb = 0.0;
                    } else {
                        // Empirical variance + conservative floor (sigma0 = 0.20) prevents 2-visit noise
                        const double std_err = std::sqrt((cand_var[k] + 0.04) / static_cast<double>(cand_v[k]));
                        lcb = cand_q[k] - 1.5 * std_err;
                    }
                    if (lcb > best_lcb + 1e-9 ||
                        (std::abs(lcb - best_lcb) <= 1e-9 &&
                         (cand_v[k] > best_v || (cand_v[k] == best_v && cand_q[k] > best_q)))) {
                        best_lcb = lcb;
                        best_v = cand_v[k];
                        best_q = cand_q[k];
                        best_k = k;
                    }
                }
            }
        }

        if (out_policy_65) {
            for (int k = 0; k < n_act; ++k) {
                const TreeEdge& ed = edges[e_start + k];
                if (total_visits > 0.0) {
                    const int v = (ed.child_idx >= 0) ? nodes[ed.child_idx].N : 0;
                    out_policy_65[ed.action] = static_cast<float>(static_cast<double>(v) / total_visits);
                } else {
                    out_policy_65[ed.action] = ed.prior;
                }
            }
        }

        const TreeEdge& best_ed = edges[e_start + best_k];
        const int best_move = (best_ed.action == PASS_ACTION) ? -1 : static_cast<int>(best_ed.action);
        double disc_est = root.W_disc / static_cast<double>(std::max(1, root.N));
        double root_q = root.W_u / static_cast<double>(std::max(1, root.N));
        if (best_ed.child_idx >= 0) {
            const TreeNode& bch = nodes[best_ed.child_idx];
            if (bch.N > 0) {
                disc_est = -bch.W_disc / static_cast<double>(bch.N);
                root_q   = (enable_svoi && f_bv_beta > 0.0 && (bch.flags & FLAG_HAS_FBV))
                    ? -static_cast<double>(bch.q_fbv)
                    : (-bch.W_u / static_cast<double>(bch.N));
            } else if (bch.flags & (FLAG_EXACT | FLAG_TERMINAL)) {
                disc_est = -static_cast<double>(bch.value_disc);
                root_q   = -static_cast<double>(bch.value_u);
            }
        }

        if (out_best_move) *out_best_move = best_move;
        if (out_disc_est)  *out_disc_est  = static_cast<float>(std::clamp(disc_est, -64.0, 64.0));
        if (out_q)         *out_q         = static_cast<float>(root_q);
    }

    int get_root_visits(int* out_actions, int* out_visits, float* out_q) const noexcept {
        if (solved_at_root) {
            if (root_solved_move >= 0 && root_solved_move < 64) {
                if (out_actions) out_actions[0] = root_solved_move;
                if (out_visits)  out_visits[0]  = 1;
                if (out_q)       out_q[0]       = root_solved_q;
                return 1;
            }
            if (nodes[0].flags & FLAG_PASS) {
                if (out_actions) out_actions[0] = PASS_ACTION;
                if (out_visits)  out_visits[0]  = 1;
                if (out_q)       out_q[0]       = root_solved_q;
                return 1;
            }
            return 0;
        }
        const TreeNode& root = nodes[0];
        if (root.child_start < 0) return 0;
        const int n_act = root.num_actions;
        for (int k = 0; k < n_act; ++k) {
            const TreeEdge& ed = edges[root.child_start + k];
            int v = 0;
            float q = 0.0f;
            if (ed.child_idx >= 0) {
                const TreeNode& ch = nodes[ed.child_idx];
                v = ch.N;
                if (v > 0) q = static_cast<float>(-ch.W_u / static_cast<double>(v));
            }
            if (out_actions) out_actions[k] = static_cast<int>(ed.action);
            if (out_visits)  out_visits[k]  = v;
            if (out_q)       out_q[k]       = q;
        }
        return n_act;
    }
};

} // namespace othello_tree

// ----------------------------------------------------------------------------
// 5. Zero-Copy Exported C ABI
// ----------------------------------------------------------------------------

TREE_EXPORT void* tree_create(int tt_log2_entries) {
    return new othello_tree::TreeSession(tt_log2_entries > 0 ? tt_log2_entries : 20);
}

TREE_EXPORT void tree_destroy(void* handle) {
    delete static_cast<othello_tree::TreeSession*>(handle);
}

TREE_EXPORT void tree_clear_tt(void* handle) {
    if (!handle) return;
    auto* sess = static_cast<othello_tree::TreeSession*>(handle);
    sess->solver.clear_tt();
    sess->clear_nn_cache();
}

TREE_EXPORT void tree_set_svoi_config(
    void* handle,
    int enable_svoi,
    float f_bv_beta,
    float voi_weight,
    float voi_stop_thresh,
    int use_transposition_cache)
{
    if (!handle) return;
    static_cast<othello_tree::TreeSession*>(handle)->set_svoi_config(
        enable_svoi, f_bv_beta, voi_weight, voi_stop_thresh, use_transposition_cache);
}

TREE_EXPORT void tree_get_svoi_stats(
    void* handle,
    uint64_t* tt_hits,
    uint64_t* tt_probes,
    uint64_t* pruned_edges,
    float* root_top2_voi)
{
    if (!handle) return;
    const auto* sess = static_cast<const othello_tree::TreeSession*>(handle);
    if (tt_hits)       *tt_hits       = sess->svoi_tt_hits;
    if (tt_probes)     *tt_probes     = sess->svoi_tt_probes;
    if (pruned_edges)  *pruned_edges  = sess->svoi_pruned_edges;
    if (root_top2_voi) *root_top2_voi = sess->compute_root_top2_voi();
}

TREE_EXPORT int tree_begin_search(
    void* handle,
    uint64_t P,
    uint64_t O,
    int num_sims,
    int batch_leaves,
    int exact_root_empties,
    int exact_leaf_empties,
    float c_puct,
    float fpu_reduction,
    float score_weight,
    float virtual_loss,
    float dirichlet_alpha,
    float dirichlet_eps,
    uint64_t seed)
{
    if (!handle) return -1;
    return static_cast<othello_tree::TreeSession*>(handle)->begin_search(
        P, O, num_sims, batch_leaves, exact_root_empties, exact_leaf_empties,
        c_puct, fpu_reduction, score_weight, virtual_loss,
        dirichlet_alpha, dirichlet_eps, seed);
}

TREE_EXPORT int tree_collect_wave(
    void* handle,
    float* out_spatial_B_15_64,
    float* out_global_B_6,
    int max_batch)
{
    if (!handle) return 0;
    return static_cast<othello_tree::TreeSession*>(handle)->collect_wave(
        out_spatial_B_15_64, out_global_B_6, max_batch);
}

TREE_EXPORT int tree_apply_wave(
    void* handle,
    const float* disc_B,
    const float* wdl_probs_B_3,
    const float* policy_logits_B_65,
    int n_leaves)
{
    if (!handle) return -1;
    return static_cast<othello_tree::TreeSession*>(handle)->apply_wave(
        disc_B, wdl_probs_B_3, policy_logits_B_65, n_leaves);
}

TREE_EXPORT void tree_get_result(
    void* handle,
    int* out_best_move,
    float* out_disc_est,
    float* out_q,
    float* out_policy_65,
    uint64_t* out_stats_6)
{
    if (!handle) return;
    static_cast<const othello_tree::TreeSession*>(handle)->get_result(
        out_best_move, out_disc_est, out_q, out_policy_65, out_stats_6);
}

TREE_EXPORT int tree_was_exact_root(void* handle) {
    if (!handle) return 0;
    return static_cast<const othello_tree::TreeSession*>(handle)->root_exact_flag ? 1 : 0;
}

TREE_EXPORT int tree_was_forced_unvalued(void* handle) {
    if (!handle) return 0;
    return static_cast<const othello_tree::TreeSession*>(handle)->root_forced_unvalued ? 1 : 0;
}

TREE_EXPORT void tree_clear_tree(void* handle) {
    if (!handle) return;
    static_cast<othello_tree::TreeSession*>(handle)->clear_tree();
}

TREE_EXPORT int tree_reused_visits(void* handle) {
    if (!handle) return 0;
    return static_cast<int>(static_cast<const othello_tree::TreeSession*>(handle)->last_reused_visits);
}

TREE_EXPORT int tree_get_root_visits(
    void* handle,
    int* out_actions_36,
    int* out_visits_36,
    float* out_q_36)
{
    if (!handle) return 0;
    return static_cast<const othello_tree::TreeSession*>(handle)->get_root_visits(
        out_actions_36, out_visits_36, out_q_36);
}

// Standalone exact-solve helper exposed from othello_tree for direct testing
TREE_EXPORT int tree_exact_best_move(void* handle, uint64_t P, uint64_t O,
                                     int* out_score, uint64_t* out_nodes) {
    if (!handle) return -1;
    uint64_t nodes = 0;
    int sc = 0;
    const int mv = static_cast<othello_tree::TreeSession*>(handle)->solver.solve_best_move(P, O, sc, nodes);
    if (out_score) *out_score = sc;
    if (out_nodes) *out_nodes = nodes;
    return mv;
}
