// ============================================================================
// MetaZero-F_BV: Hyper-Efficient Parallel C++20 Multi-Game Self-Play Pool
// ============================================================================
// Standalone zero-dependency C++20 library designed to saturate H100/A100/L4
// and RTX 4050 GPUs with lockstep super-batches (up to M=2048 leaves/wave):
//   1. Concurrent game pool (N_games = 1..256), each owning an independent
//      game trajectory + reusable flat-arena SVoI-F_BV tree (exact Negamax
//      [L, U] bounds, F_BV Free-Energy Minimax, Welford variance, Bayes-VoI).
//   2. Shared cross-game 8-way D4-canonical Zobrist Transposition Cache
//      (262,144 slots, 256 cache-line-aligned spinlock stripes, ~50 ns hit).
//   3. Native KataGo Playout-Cap Randomization:
//      - Fast mode (~75%): Gumbel-Top-k Sequential Halving + exact completed-Q
//        policy improvement pi_Gumbel-SVoI (Danihelka et al. 2022).
//      - Full mode (~25%): Full SVoI-F_BV + KataGo Forced Playouts + Policy
//        Target Pruning + root Dirichlet exploration (has_full_policy = 1).
//   4. Persistent C++20 worker thread pool (zero per-wave thread spawn cost)
//      with per-worker thread-local championship exact endgame solver
//      (unrolled 1..4 empties + dual stability cutoffs + odd-hole parity).
//   5. Go-Explore midgame divergent fork seeding (`pool_reset_game`).
//
// Build (Windows MinGW):
//   g++ -std=c++20 -O3 -march=native -Wall -Wextra -shared
//       cpp/othello_selfplay_pool.cpp -o src/othello_hopf/rl/othello_selfplay_pool.dll
//       -static -static-libgcc -static-libstdc++
// Build (Linux / Colab / H100):
//   g++ -std=c++20 -O3 -march=native -Wall -Wextra -fPIC -shared -pthread
//       cpp/othello_selfplay_pool.cpp -o src/othello_hopf/rl/libothello_selfplay_pool.so
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#if defined(_WIN32)
#define POOL_EXPORT extern "C" __declspec(dllexport)
#else
#define POOL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace metazero {

// ----------------------------------------------------------------------------
// 1. Bitboard Constants, AVX2 / Portable SWAR Primitives & D4 Symmetries
// ----------------------------------------------------------------------------

constexpr uint64_t FILE_A     = 0x0101010101010101ULL;
constexpr uint64_t FILE_H     = 0x8080808080808080ULL;
constexpr uint64_t NOT_FILE_A = ~FILE_A;
constexpr uint64_t NOT_FILE_H = ~FILE_H;
constexpr uint64_t RANK_1     = 0x00000000000000FFULL;
constexpr uint64_t RANK_8     = 0xFF00000000000000ULL;
constexpr uint64_t EDGE_MASK  = FILE_A | FILE_H | RANK_1 | RANK_8;
constexpr uint64_t CORNERS    = 0x8100000000000081ULL;
constexpr uint64_t INNER_COLS = 0x7E7E7E7E7E7E7E7EULL;
constexpr uint64_t INNER_ROWS = 0x00FFFFFFFFFFFF00ULL;

constexpr uint64_t INITIAL_BLACK = (1ULL << 28) | (1ULL << 35);
constexpr uint64_t INITIAL_WHITE = (1ULL << 27) | (1ULL << 36);

constexpr uint8_t  PASS_ACTION   = 64;
constexpr int      INF_SCORE     = 100000;
constexpr int      MAX_POOL_GAMES = 256;

constexpr uint64_t QUAD_MASKS[4] = {
    0x000000000F0F0F0FULL,
    0x00000000F0F0F0F0ULL,
    0x0F0F0F0F00000000ULL,
    0xF0F0F0F000000000ULL
};

inline int popcnt(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

inline int ctz(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
    return n;
#endif
}

inline uint64_t shift_e(uint64_t b) noexcept  { return (b & NOT_FILE_H) << 1; }
inline uint64_t shift_w(uint64_t b) noexcept  { return (b & NOT_FILE_A) >> 1; }
inline uint64_t shift_s(uint64_t b) noexcept  { return b << 8; }
inline uint64_t shift_n(uint64_t b) noexcept  { return b >> 8; }
inline uint64_t shift_se(uint64_t b) noexcept { return (b & NOT_FILE_H) << 9; }
inline uint64_t shift_nw(uint64_t b) noexcept { return (b & NOT_FILE_A) >> 9; }
inline uint64_t shift_sw(uint64_t b) noexcept { return (b & NOT_FILE_A) << 7; }
inline uint64_t shift_ne(uint64_t b) noexcept { return (b & NOT_FILE_H) >> 7; }

#if defined(__AVX2__)

inline uint64_t legal_moves(uint64_t P, uint64_t O) noexcept {
    const uint64_t empty = ~(P | O);
    if (!empty) return 0ULL;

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
    if (!empty) return 0ULL;
    const uint64_t mH = O & INNER_COLS;
    const uint64_t mV = O & INNER_ROWS;
    uint64_t m = ks_moves_pos<1>(P, mH) | ks_moves_neg<1>(P, mH)
               | ks_moves_pos<8>(P, mV) | ks_moves_neg<8>(P, mV)
               | ks_moves_pos<9>(P, mH) | ks_moves_neg<9>(P, mH)
               | ks_moves_pos<7>(P, mH) | ks_moves_neg<7>(P, mH);
    return m & empty;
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
    const uint64_t mH = O & INNER_COLS;
    const uint64_t mV = O & INNER_ROWS;
    return ks_flips_pos<1>(m, P, mH) | ks_flips_neg<1>(m, P, mH)
         | ks_flips_pos<8>(m, P, mV) | ks_flips_neg<8>(m, P, mV)
         | ks_flips_pos<9>(m, P, mH) | ks_flips_neg<9>(m, P, mH)
         | ks_flips_pos<7>(m, P, mH) | ks_flips_neg<7>(m, P, mH);
}

#endif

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

inline uint64_t splitmix64(uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t nn_hash_key(uint64_t P, uint64_t O) noexcept {
    return splitmix64(P ^ 0x9e3779b97f4a7c15ULL) ^
           splitmix64(O * 0xd6e8feb86659fd93ULL + 0x517cc1b727220a95ULL);
}

// Analytical Gaussian Expected Value of Information unit factor: phi(z) - z*(1 - Phi(z))
// Abramowitz & Stegun 7.1.26 rational erfc (<1.5e-7 max err), sharing a single exp(-0.5*z^2).
inline double gaussian_voi_unit(double z) noexcept {
    if (z <= 0.0) return 0.3989422804014327;
    if (z >= 6.0) return 0.0;
    constexpr double INV_SQRT_2PI = 0.3989422804014327;
    constexpr double INV_SQRT_2   = 0.7071067811865475;
    const double x = z * INV_SQRT_2;
    const double t = 1.0 / (1.0 + 0.3275911 * x);
    const double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
                        t * (-1.453152027 + t * 1.061405429))));
    const double ei = std::exp(-0.5 * z * z) * (INV_SQRT_2PI - 0.5 * z * poly);
    return (ei > 0.0) ? ei : 0.0;
}

// ----------------------------------------------------------------------------
// 2. Precomputed Tables (Zobrist, Stability Rays, Features, D4 Maps)
// ----------------------------------------------------------------------------

struct Tables {
    uint64_t z_p[64];
    uint64_t z_o[64];
    uint64_t rows[8];
    uint64_t cols[8];
    uint64_t d1[15];
    uint64_t d2[15];
    uint64_t nbr[64];
    int      sq_order_w[64];
    float    geom_lut[4][64];
    float    byte_to_f32[256][8];
    uint8_t  d4_map[8][65];

    Tables() {
        uint64_t s = 0x517cc1b727220a95ULL;
        auto next64 = [&]() -> uint64_t {
            s += 0x9e3779b97f4a7c15ULL;
            return splitmix64(s);
        };
        for (int i = 0; i < 64; ++i) {
            z_p[i] = next64();
            z_o[i] = next64();
        }

        for (int i = 0; i < 8; ++i) {
            rows[i] = 0xFFULL << (8 * i);
            cols[i] = FILE_A << i;
        }
        for (int i = 0; i < 15; ++i) { d1[i] = 0ULL; d2[i] = 0ULL; }
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const uint64_t bit = 1ULL << (r * 8 + c);
                d1[r - c + 7] |= bit;
                d2[r + c]     |= bit;
            }
        }
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t b = 1ULL << sq;
            nbr[sq] = shift_e(b) | shift_w(b) | shift_s(b) | shift_n(b) |
                      shift_se(b) | shift_nw(b) | shift_sw(b) | shift_ne(b);
        }

        constexpr int w8[8][8] = {
            { 120, -25,  20,   5,   5,  20, -25, 120 },
            { -25, -45,  -5,  -5,  -5,  -5, -45, -25 },
            {  20,  -5,  15,   3,   3,  15,  -5,  20 },
            {   5,  -5,   3,   3,   3,   3,  -5,   5 },
            {   5,  -5,   3,   3,   3,   3,  -5,   5 },
            {  20,  -5,  15,   3,   3,  15,  -5,  20 },
            { -25, -45,  -5,  -5,  -5,  -5, -45, -25 },
            { 120, -25,  20,   5,   5,  20, -25, 120 },
        };
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int sq = r * 8 + c;
                sq_order_w[sq] = w8[r][c];
                const int dr = std::min(r, 7 - r);
                const int dc = std::min(c, 7 - c);
                const int d_edge = std::min(dr, dc);
                geom_lut[0][sq] = (dr == 0 && dc == 0) ? 1.0f : 0.0f;
                geom_lut[1][sq] = ((dr == 0 && dc == 1) || (dr == 1 && dc == 0)) ? 1.0f : 0.0f;
                geom_lut[2][sq] = (dr == 1 && dc == 1) ? 1.0f : 0.0f;
                geom_lut[3][sq] = (d_edge == 0) ? 1.0f : 0.0f;
            }
        }
        for (int b = 0; b < 256; ++b) {
            for (int bit = 0; bit < 8; ++bit) {
                byte_to_f32[b][bit] = ((b >> bit) & 1) ? 1.0f : 0.0f;
            }
        }

        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int sq = r * 8 + c;
                d4_map[0][sq] = static_cast<uint8_t>(r * 8 + c);
                d4_map[1][sq] = static_cast<uint8_t>(c * 8 + (7 - r));
                d4_map[2][sq] = static_cast<uint8_t>((7 - r) * 8 + (7 - c));
                d4_map[3][sq] = static_cast<uint8_t>((7 - c) * 8 + r);
                d4_map[4][sq] = static_cast<uint8_t>(r * 8 + (7 - c));
                d4_map[5][sq] = static_cast<uint8_t>((7 - c) * 8 + (7 - r));
                d4_map[6][sq] = static_cast<uint8_t>((7 - r) * 8 + c);
                d4_map[7][sq] = static_cast<uint8_t>(c * 8 + r);
            }
        }
        for (int s = 0; s < 8; ++s) {
            d4_map[s][PASS_ACTION] = PASS_ACTION;
        }
    }
};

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

inline int8_t disc_to_proven(int disc_diff) noexcept {
    if (disc_diff > 0) return 1;
    if (disc_diff < 0) return -1;
    return 2;
}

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
    std::memcpy(sp_out + 11 * 64, gm[0], 64 * sizeof(float));
    std::memcpy(sp_out + 12 * 64, gm[1], 64 * sizeof(float));
    std::memcpy(sp_out + 13 * 64, gm[2], 64 * sizeof(float));
    std::memcpy(sp_out + 14 * 64, gm[3], 64 * sizeof(float));

    const int empties = popcnt(empty);
    gl_out[0] = static_cast<float>(empties) / 60.0f;
    gl_out[1] = static_cast<float>(empties & 1);
    gl_out[2] = static_cast<float>(beta0_odd) / 8.0f;
    gl_out[3] = static_cast<float>(popcnt(legal_p) - popcnt(legal_o)) / 16.0f;
    gl_out[4] = static_cast<float>(popcnt(stable_p) - popcnt(stable_o)) / 32.0f;
    gl_out[5] = static_cast<float>(popcnt(P) - popcnt(O)) / 64.0f;
}

// ----------------------------------------------------------------------------
// 3. Per-Worker-Thread Championship Exact Endgame Solver (Unrolled 1..4e + TT)
// ----------------------------------------------------------------------------

struct ExactTTEntry {
    uint64_t key = 0;
    int16_t  score = 0;
    int8_t   depth = -1;
    uint8_t  flag = 0;
    int8_t   best_move = -1;
    uint8_t  pad[3] = {0, 0, 0};
};

class ExactSolver {
public:
    explicit ExactSolver(int tt_log2 = 19) {
        const int clamped = std::clamp(tt_log2, 14, 21);
        tt_size_ = 1ULL << clamped;
        tt_mask_ = tt_size_ - 1ULL;
        tt_.resize(tt_size_);
    }

    void clear_tt() noexcept {
        std::fill(tt_.begin(), tt_.end(), ExactTTEntry{});
    }

    int solve_score(uint64_t P, uint64_t O, uint64_t& nodes_out) noexcept {
        const int empties = 64 - popcnt(P | O);
        if (empties == 0) {
            nodes_out += 1;
            return terminal_score(P, O);
        }
        return exact_solve(P, O, empties, -64, 64, false, nodes_out);
    }

    int solve_best_move(uint64_t P, uint64_t O, int& out_score, uint64_t& out_nodes) noexcept {
        const uint64_t moves = legal_moves(P, O);
        const int empties = 64 - popcnt(P | O);
        if (moves == 0ULL) {
            if (legal_moves(O, P) == 0ULL) {
                out_nodes += 1;
                out_score = terminal_score(P, O);
                return -1;
            }
            out_score = -exact_solve(O, P, empties, -64, 64, true, out_nodes);
            return -1;
        }
        if ((moves & (moves - 1ULL)) == 0ULL) {
            const int sq = ctz(moves);
            const uint64_t f = compute_flips(P, O, sq);
            out_score = -exact_solve(O ^ f, P | f | (1ULL << sq), empties - 1, -64, 64, false, out_nodes);
            return sq;
        }

        const uint64_t empty = ~(P | O);
        uint64_t odd_mask = 0ULL;
        if (empties >= 6) {
            uint64_t sing = 0ULL;
            odd_mask = (empties <= 14) ? compute_quadrant_odd_mask(empty)
                                       : compute_odd_holes_fast(empty, sing);
        }

        int8_t tt_mv = -1;
        if (empties >= 7) {
            const uint64_t key = hash_board(P, O);
            const size_t base = static_cast<size_t>(key & tt_mask_) & ~size_t(1);
            if (tt_[base].flag && tt_[base].key == key) tt_mv = tt_[base].best_move;
            else if (tt_[base + 1].flag && tt_[base + 1].key == key) tt_mv = tt_[base + 1].best_move;
        }

        int      move_list[36];
        uint64_t flip_list[36];
        int      move_scores[36];
        int      n_moves = 0;
        const auto& t = tbl();
        uint64_t m = moves;
        while (m) {
            const int sq = ctz(m);
            m &= m - 1ULL;
            const uint64_t f = compute_flips(P, O, sq);
            const uint64_t np = O ^ f;
            const uint64_t no = P | f | (1ULL << sq);
            int sc = t.sq_order_w[sq];
            if (sq == tt_mv) sc += 1000000;
            if ((1ULL << sq) & CORNERS) sc += 10000;
            if ((1ULL << sq) & odd_mask) sc += 500;
            sc -= 200 * popcnt(legal_moves(np, no));
            move_list[n_moves] = sq;
            flip_list[n_moves] = f;
            move_scores[n_moves] = sc;
            ++n_moves;
        }
        for (int i = 1; i < n_moves; ++i) {
            const int mv = move_list[i];
            const uint64_t fl = flip_list[i];
            const int sc = move_scores[i];
            int j = i - 1;
            while (j >= 0 && move_scores[j] < sc) {
                move_list[j + 1] = move_list[j];
                flip_list[j + 1] = flip_list[j];
                move_scores[j + 1] = move_scores[j];
                --j;
            }
            move_list[j + 1] = mv;
            flip_list[j + 1] = fl;
            move_scores[j + 1] = sc;
        }

        int alpha = -64;
        const int beta = 64;
        int best_sq = move_list[0];
        int best_val = -65;

        for (int i = 0; i < n_moves; ++i) {
            const int sq = move_list[i];
            const uint64_t f = flip_list[i];
            const uint64_t np = O ^ f;
            const uint64_t no = P | f | (1ULL << sq);
            int v;
            if (i == 0) {
                v = -exact_solve(np, no, empties - 1, -beta, -alpha, false, out_nodes);
            } else {
                v = -exact_solve(np, no, empties - 1, -alpha - 1, -alpha, false, out_nodes);
                if (v > alpha) {
                    v = -exact_solve(np, no, empties - 1, -beta, -alpha, false, out_nodes);
                }
            }
            if (v > best_val) {
                best_val = v;
                best_sq = sq;
                if (v > alpha) alpha = v;
            }
        }
        out_score = best_val;
        return best_sq;
    }

private:
    size_t tt_size_ = 0;
    size_t tt_mask_ = 0;
    std::vector<ExactTTEntry> tt_;

    inline uint64_t hash_board(uint64_t P, uint64_t O) const noexcept {
        return nn_hash_key(P, O);
    }

    inline void tt_store(uint64_t key, int score, int depth, uint8_t flag, int8_t best_move) noexcept {
        const size_t base = static_cast<size_t>(key & tt_mask_) & ~size_t(1);
        ExactTTEntry& e0 = tt_[base];
        ExactTTEntry& e1 = tt_[base + 1];
        if (e0.key == key && e0.flag) {
            if (depth >= e0.depth || flag == 1) {
                e0.score = static_cast<int16_t>(score);
                e0.depth = static_cast<int8_t>(depth);
                e0.flag = flag;
                if (best_move >= 0) e0.best_move = best_move;
            }
            return;
        }
        if (e1.key == key && e1.flag) {
            if (depth >= e1.depth || flag == 1) {
                e1.score = static_cast<int16_t>(score);
                e1.depth = static_cast<int8_t>(depth);
                e1.flag = flag;
                if (best_move >= 0) e1.best_move = best_move;
            }
            return;
        }
        if (e0.flag == 0 || depth >= e0.depth) {
            e1 = e0;
            e0.key = key;
            e0.score = static_cast<int16_t>(score);
            e0.depth = static_cast<int8_t>(depth);
            e0.flag = flag;
            e0.best_move = best_move;
        } else {
            e1.key = key;
            e1.score = static_cast<int16_t>(score);
            e1.depth = static_cast<int8_t>(depth);
            e1.flag = flag;
            e1.best_move = best_move;
        }
    }

    inline int solve_1_empty(uint64_t P, uint64_t O, int sq0, uint64_t& nodes) noexcept {
        nodes += 1;
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) return 2 * popcnt(P | f0 | (1ULL << sq0)) - 64;
        const uint64_t fo = compute_flips(O, P, sq0);
        if (fo) return 2 * popcnt(P ^ fo) - 64;
        return terminal_score(P, O);
    }

    inline int solve_2_empties(uint64_t P, uint64_t O, int sq0, int sq1,
                               int alpha, int beta, bool prev_passed, uint64_t& nodes) noexcept {
        nodes += 1;
        int best = -INF_SCORE;
        bool played = false;
        const auto& nb = tbl().nbr;

        if (O & nb[sq0]) {
            const uint64_t f = compute_flips(P, O, sq0);
            if (f) {
                played = true;
                const int v = -solve_1_empty(O ^ f, P | f | (1ULL << sq0), sq1, nodes);
                if (v >= beta) return v;
                best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (O & nb[sq1]) {
            const uint64_t f = compute_flips(P, O, sq1);
            if (f) {
                played = true;
                const int v = -solve_1_empty(O ^ f, P | f | (1ULL << sq1), sq0, nodes);
                if (v > best) best = v;
            }
        }
        if (played) return best;
        if (prev_passed) return terminal_score(P, O);
        return -solve_2_empties(O, P, sq0, sq1, -beta, -alpha, true, nodes);
    }

    inline int solve_3_empties(uint64_t P, uint64_t O, int sq0, int sq1, int sq2,
                               int alpha, int beta, bool prev_passed, uint64_t& nodes) noexcept {
        nodes += 1;
        int best = -INF_SCORE;
        bool played = false;
        const auto& nb = tbl().nbr;

        if (O & nb[sq0]) {
            const uint64_t f = compute_flips(P, O, sq0);
            if (f) {
                played = true;
                const int v = -solve_2_empties(O ^ f, P | f | (1ULL << sq0), sq1, sq2, -beta, -alpha, false, nodes);
                if (v >= beta) return v;
                best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (O & nb[sq1]) {
            const uint64_t f = compute_flips(P, O, sq1);
            if (f) {
                played = true;
                const int v = -solve_2_empties(O ^ f, P | f | (1ULL << sq1), sq0, sq2, -beta, -alpha, false, nodes);
                if (v >= beta) return v;
                if (v > best) { best = v; if (v > alpha) alpha = v; }
            }
        }
        if (O & nb[sq2]) {
            const uint64_t f = compute_flips(P, O, sq2);
            if (f) {
                played = true;
                const int v = -solve_2_empties(O ^ f, P | f | (1ULL << sq2), sq0, sq1, -beta, -alpha, false, nodes);
                if (v > best) best = v;
            }
        }
        if (played) return best;
        if (prev_passed) return terminal_score(P, O);
        return -solve_3_empties(O, P, sq0, sq1, sq2, -beta, -alpha, true, nodes);
    }

    inline int solve_4_empties(uint64_t P, uint64_t O, int sq0, int sq1, int sq2, int sq3,
                               int alpha, int beta, bool prev_passed, uint64_t& nodes) noexcept {
        nodes += 1;
        int best = -INF_SCORE;
        bool played = false;
        const auto& nb = tbl().nbr;

        const int sqs[4] = { sq0, sq1, sq2, sq3 };
        const int rem[4][3] = {
            { sq1, sq2, sq3 }, { sq0, sq2, sq3 },
            { sq0, sq1, sq3 }, { sq0, sq1, sq2 }
        };
        for (int i = 0; i < 4; ++i) {
            const int sq = sqs[i];
            if (!(O & nb[sq])) continue;
            const uint64_t f = compute_flips(P, O, sq);
            if (!f) continue;
            played = true;
            const int v = -solve_3_empties(
                O ^ f, P | f | (1ULL << sq),
                rem[i][0], rem[i][1], rem[i][2],
                -beta, -alpha, false, nodes);
            if (v >= beta) return v;
            if (v > best) {
                best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (played) return best;
        if (prev_passed) return terminal_score(P, O);
        return -solve_4_empties(O, P, sq0, sq1, sq2, sq3, -beta, -alpha, true, nodes);
    }

    inline int solve_5_empties(uint64_t P, uint64_t O, uint64_t empty,
                               int alpha, int beta, bool prev_passed, uint64_t& nodes) noexcept {
        nodes += 1;
        // Order the 5 empty squares: odd-parity quadrant squares first (Edax/Egaroucid parity!)
        const uint64_t odd_q = compute_quadrant_odd_mask(empty);
        int sqs[5];
        int n = 0;
        uint64_t m = empty & odd_q;
        while (m) { sqs[n++] = ctz(m); m &= m - 1ULL; }
        m = empty & ~odd_q;
        while (m) { sqs[n++] = ctz(m); m &= m - 1ULL; }

        int best = -INF_SCORE;
        bool played = false;
        const auto& nb = tbl().nbr;

        for (int i = 0; i < 5; ++i) {
            const int sq = sqs[i];
            if (!(O & nb[sq])) continue;
            const uint64_t f = compute_flips(P, O, sq);
            if (!f) continue;
            played = true;
            int r[4];
            int k = 0;
            for (int j = 0; j < 5; ++j) {
                if (j != i) r[k++] = sqs[j];
            }
            const int v = -solve_4_empties(
                O ^ f, P | f | (1ULL << sq),
                r[0], r[1], r[2], r[3],
                -beta, -alpha, false, nodes);
            if (v >= beta) return v;
            if (v > best) {
                best = v;
                if (v > alpha) alpha = v;
            }
        }
        if (played) return best;
        if (prev_passed) return terminal_score(P, O);
        return -solve_5_empties(O, P, empty, -beta, -alpha, true, nodes);
    }

    int exact_solve(uint64_t P, uint64_t O, int empties, int alpha, int beta,
                    bool prev_passed, uint64_t& nodes) noexcept {
        if (empties <= 5) {
            uint64_t e = ~(P | O);
            if (empties == 0) { nodes += 1; return terminal_score(P, O); }
            if (empties == 5) return solve_5_empties(P, O, e, alpha, beta, prev_passed, nodes);
            int sq[4] = {0, 0, 0, 0};
            for (int i = 0; i < empties; ++i) {
                sq[i] = ctz(e);
                e &= e - 1ULL;
            }
            if (empties == 1) return solve_1_empty(P, O, sq[0], nodes);
            if (empties == 2) return solve_2_empties(P, O, sq[0], sq[1], alpha, beta, prev_passed, nodes);
            if (empties == 3) return solve_3_empties(P, O, sq[0], sq[1], sq[2], alpha, beta, prev_passed, nodes);
            return solve_4_empties(P, O, sq[0], sq[1], sq[2], sq[3], alpha, beta, prev_passed, nodes);
        }

        nodes += 1;
        const int orig_alpha = alpha;

        if (empties >= 9 && ((P | O) & CORNERS)) {
            uint64_t sp = 0ULL, so = 0ULL;
            compute_stable_both(P, O, P | O, sp, so);
            const int max_p = 64 - 2 * popcnt(so);
            if (max_p <= alpha) return max_p;
            if (max_p < beta) beta = max_p;
            const int min_p = 2 * popcnt(sp) - 64;
            if (min_p >= beta) return min_p;
            if (min_p > alpha) alpha = min_p;
            if (alpha >= beta) return alpha;
        }

        const bool use_tt = (empties >= 7);
        uint64_t key = 0ULL;
        int8_t tt_mv = -1;
        if (use_tt) {
            key = hash_board(P, O);
            const size_t base = static_cast<size_t>(key & tt_mask_) & ~size_t(1);
            for (int w = 0; w < 2; ++w) {
                const ExactTTEntry& e = tt_[base + w];
                if (e.flag && e.key == key && e.depth >= empties) {
                    if (e.flag == 1) return e.score;
                    if (e.flag == 2 && e.score >= beta) return e.score;
                    if (e.flag == 3 && e.score <= alpha) return e.score;
                    if (e.flag == 2 && e.score > alpha) alpha = e.score;
                    if (e.flag == 3 && e.score < beta)  beta  = e.score;
                    if (alpha >= beta) return e.score;
                    tt_mv = e.best_move;
                    break;
                }
            }
        }

        const uint64_t moves = legal_moves(P, O);
        if (moves == 0ULL) {
            if (prev_passed) return terminal_score(P, O);
            return -exact_solve(O, P, empties, -beta, -alpha, true, nodes);
        }

        int      move_list[36];
        uint64_t flip_list[36];
        int      move_scores[36];
        int      n_moves = 0;

        const uint64_t empty = ~(P | O);
        uint64_t odd_mask = 0ULL;
        if (empties >= 6) {
            uint64_t sing = 0ULL;
            odd_mask = (empties <= 14) ? compute_quadrant_odd_mask(empty)
                                       : compute_odd_holes_fast(empty, sing);
        }

        const auto& t = tbl();
        const bool do_etc = (empties >= 11);
        uint64_t m = moves;
        while (m) {
            const int sq = ctz(m);
            m &= m - 1ULL;
            const uint64_t f = compute_flips(P, O, sq);
            const uint64_t np = O ^ f;
            const uint64_t no = P | f | (1ULL << sq);

            // Enhanced Transposition Cutoff (ETC): instant beta cutoff if child is already proven!
            if (do_etc) {
                const uint64_t ckey = hash_board(np, no);
                const size_t cbase = static_cast<size_t>(ckey & tt_mask_) & ~size_t(1);
                for (int w = 0; w < 2; ++w) {
                    const ExactTTEntry& ce = tt_[cbase + w];
                    if (ce.flag && ce.key == ckey && ce.depth >= empties - 1) {
                        // Child upper bound (flag 3 or 1) gives parent lower bound = -ce.score
                        if ((ce.flag == 1 || ce.flag == 3) && (-ce.score >= beta)) {
                            const int cut_sc = -ce.score;
                            tt_store(key, cut_sc, empties, 2, static_cast<int8_t>(sq));
                            return cut_sc;
                        }
                        break;
                    }
                }
            }

            int sc = t.sq_order_w[sq];
            if (sq == tt_mv) sc += 1000000;
            if ((1ULL << sq) & CORNERS) sc += 10000;
            if ((1ULL << sq) & odd_mask) sc += 500;
            if (empties >= 8) {
                sc -= 200 * popcnt(legal_moves(np, no));
            }
            move_list[n_moves] = sq;
            flip_list[n_moves] = f;
            move_scores[n_moves] = sc;
            ++n_moves;
        }

        int best = -INF_SCORE;
        int8_t best_mv = static_cast<int8_t>(move_list[0]);

        for (int i = 0; i < n_moves; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < n_moves; ++j) {
                if (move_scores[j] > move_scores[best_idx]) best_idx = j;
            }
            if (best_idx != i) {
                std::swap(move_list[i], move_list[best_idx]);
                std::swap(flip_list[i], flip_list[best_idx]);
                std::swap(move_scores[i], move_scores[best_idx]);
            }
            const int sq = move_list[i];
            const uint64_t f = flip_list[i];
            const uint64_t np = O ^ f;
            const uint64_t no = P | f | (1ULL << sq);
            int v;
            if (i == 0) {
                v = -exact_solve(np, no, empties - 1, -beta, -alpha, false, nodes);
            } else {
                v = -exact_solve(np, no, empties - 1, -alpha - 1, -alpha, false, nodes);
                if (v > alpha && v < beta) {
                    v = -exact_solve(np, no, empties - 1, -beta, -alpha, false, nodes);
                }
            }
            if (v > best) {
                best = v;
                best_mv = static_cast<int8_t>(sq);
                if (v > alpha) {
                    alpha = v;
                    if (alpha >= beta) break;
                }
            }
        }

        if (use_tt) {
            const uint8_t flag = (best <= orig_alpha) ? 3 : ((best >= beta) ? 2 : 1);
            tt_store(key, best, empties, flag, best_mv);
        }
        return best;
    }
};

// ----------------------------------------------------------------------------
// 4. Shared Cross-Game 8-Way D4-Canonical Zobrist Transposition Cache
// ----------------------------------------------------------------------------

constexpr size_t SHARED_TT_SIZE    = 1ULL << 18; // 262,144 slots
constexpr size_t SHARED_TT_MASK    = SHARED_TT_SIZE - 1ULL;
constexpr size_t SHARED_TT_STRIPES = 256;

struct alignas(64) StripeSpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;

    inline void lock() noexcept {
        while (flag.test_and_set(std::memory_order_acquire)) {
            while (flag.test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
    }

    inline void unlock() noexcept {
        flag.clear(std::memory_order_release);
    }
};

struct SharedNNCacheEntry {
    uint64_t P_can = 0ULL;
    uint64_t O_can = 0ULL;
    float    disc  = 0.0f;
    float    wdl_p[3] = {0.0f, 0.0f, 0.0f};
    uint16_t prob_q[65] = {};
    uint16_t valid = 0;
};

class SharedD4NNCache {
public:
    SharedD4NNCache() : entries_(SHARED_TT_SIZE) {}

    void clear() {
        for (size_t s = 0; s < SHARED_TT_STRIPES; ++s) locks_[s].lock();
        std::fill(entries_.begin(), entries_.end(), SharedNNCacheEntry{});
        for (size_t s = 0; s < SHARED_TT_STRIPES; ++s) locks_[s].unlock();
    }

    bool lookup(uint64_t P, uint64_t O, SharedNNCacheEntry& out_entry, int& out_sym) noexcept {
        uint64_t P_can = 0ULL, O_can = 0ULL;
        int sym = 0;
        canonical_d4_board(P, O, P_can, O_can, sym);
        const size_t slot = static_cast<size_t>(nn_hash_key(P_can, O_can) & SHARED_TT_MASK);
        auto& lk = locks_[slot & (SHARED_TT_STRIPES - 1)];
        lk.lock();
        const SharedNNCacheEntry& ce = entries_[slot];
        const bool hit = (ce.valid != 0 && ce.P_can == P_can && ce.O_can == O_can);
        if (hit) {
            out_entry = ce;
            out_sym = sym;
        }
        lk.unlock();
        return hit;
    }

    void store(uint64_t P, uint64_t O, float disc, const float wdl_p[3],
               const uint8_t* actions, const float* priors, int n_act) noexcept {
        uint64_t P_can = 0ULL, O_can = 0ULL;
        int sym = 0;
        canonical_d4_board(P, O, P_can, O_can, sym);
        const size_t slot = static_cast<size_t>(nn_hash_key(P_can, O_can) & SHARED_TT_MASK);
        const uint8_t* map = tbl().d4_map[sym];

        SharedNNCacheEntry ne;
        ne.P_can    = P_can;
        ne.O_can    = O_can;
        ne.disc     = disc;
        ne.wdl_p[0] = wdl_p[0];
        ne.wdl_p[1] = wdl_p[1];
        ne.wdl_p[2] = wdl_p[2];
        ne.valid    = 1;
        for (int k = 0; k < n_act; ++k) {
            const float pr = std::clamp(priors[k], 0.0f, 1.0f);
            const uint32_t qv = static_cast<uint32_t>(std::lround(pr * 65535.0f));
            ne.prob_q[map[actions[k]]] = static_cast<uint16_t>(std::min<uint32_t>(65535U, qv));
        }

        auto& lk = locks_[slot & (SHARED_TT_STRIPES - 1)];
        lk.lock();
        entries_[slot] = ne;
        lk.unlock();
    }

private:
    std::vector<SharedNNCacheEntry> entries_;
    std::array<StripeSpinLock, SHARED_TT_STRIPES> locks_;
};

// ----------------------------------------------------------------------------
// 5. Persistent C++20 Worker Thread Pool (Zero Per-Wave Thread Spawn Cost)
// ----------------------------------------------------------------------------

class PersistentWorkerPool {
public:
    explicit PersistentWorkerPool(int num_threads)
        : num_threads_(std::max(1, num_threads)) {
        solvers_.reserve(static_cast<size_t>(num_threads_));
        for (int i = 0; i < num_threads_; ++i) {
            solvers_.push_back(std::make_unique<ExactSolver>(19));
        }
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            for (int tid = 1; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~PersistentWorkerPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) th.join();
            }
        }
    }

    int num_threads() const noexcept { return num_threads_; }

    ExactSolver& solver_for(int tid) noexcept {
        return *solvers_[static_cast<size_t>(tid)];
    }

    void clear_all_exact_tts() {
        for (auto& s : solvers_) s->clear_tt();
    }

    template <typename Fn>
    void parallel_for_workers(Fn&& fn) {
        if (num_threads_ <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            current_task_ = [&fn](int tid) { fn(tid); };
            active_workers_ = num_threads_ - 1;
            ++epoch_;
        }
        cv_start_.notify_all();

        // Main caller executes worker 0 immediately!
        fn(0);

        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
        current_task_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            std::function<void(int)> task;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [&]() { return epoch_ != seen_epoch; });
                seen_epoch = epoch_;
                if (stop_) return;
                task = current_task_;
            }
            if (task) task(tid);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--active_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::unique_ptr<ExactSolver>> solvers_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int)> current_task_;
    uint64_t epoch_ = 0;
    int active_workers_ = 0;
    bool stop_ = false;
};

// ----------------------------------------------------------------------------
// 6. Exported C ABI Sample Struct (`MetaZeroSample`, Exact 312 Bytes)
// ----------------------------------------------------------------------------

struct MetaZeroSample {
    uint64_t P;
    uint64_t O;
    float    exact_final_disc;
    float    search_disc;
    float    search_std;
    float    root_prior_disc;
    float    surprise;
    float    pi_improved[65];
    int16_t  best_move;
    int16_t  opp_reply_move;
    uint8_t  has_full_policy;
    uint8_t  is_novel_fork;
    uint8_t  ply;
    uint8_t  pad0;
    int32_t  game_id;
    int32_t  pad1;
};
static_assert(sizeof(MetaZeroSample) == 312, "MetaZeroSample ABI layout must be 312 bytes");

// ----------------------------------------------------------------------------
// 7. Per-Game SVoI-F_BV Tree + Gumbel Sequential Halving + Forced Playouts
// ----------------------------------------------------------------------------

constexpr uint8_t FLAG_EXPANDED = 1 << 0;
constexpr uint8_t FLAG_EXACT    = 1 << 1;
constexpr uint8_t FLAG_TERMINAL = 1 << 2;
constexpr uint8_t FLAG_PASS     = 1 << 3;
constexpr uint8_t FLAG_QUEUED   = 1 << 4;
constexpr uint8_t FLAG_HAS_FBV  = 1 << 5;

constexpr double SVOI_PRIOR_VAR = 0.09; // sigma_0 = 0.30

struct PoolConfig {
    float full_search_prob      = 0.25f;
    int   full_sims             = 256;
    int   fast_sims             = 32;
    int   gumbel_top_k          = 16;
    int   exact_endgame_empties = 14;
    int   exact_leaf_empties    = 10;
    float c_puct                = 1.5f;
    float fpu_reduction         = 0.25f;
    float score_weight          = 0.12f;
    float virtual_loss          = 1.0f;
    float dirichlet_alpha       = 0.3f;
    float dirichlet_eps         = 0.25f;
    float f_bv_beta             = 2.5f;
    float voi_weight            = 0.30f;
    float voi_stop_thresh       = 0.0f;
    float forced_playout_k      = 2.0f;
    float temp_high             = 1.0f;
    int   temp_drop_ply         = 14;
    bool  use_shared_tt         = true;
    bool  auto_reset            = true;
};

struct TreeNode {
    uint64_t P = 0;
    uint64_t O = 0;
    double   W_u = 0.0;
    double   W_disc = 0.0;
    double   welford_mean = 0.0;
    int32_t  child_start = -1;
    int32_t  N = 0;
    int32_t  in_flight = 0;
    int32_t  total_in_flight = 0;
    float    value_u = 0.0f;
    float    value_disc = 0.0f;
    float    value_m2 = 0.0f;
    float    bound_L = -2.0f;
    float    bound_U =  2.0f;
    float    q_fbv   =  0.0f;
    uint8_t  empties = 0;
    uint8_t  num_actions = 0;
    uint8_t  flags = 0;
    int8_t   proven_outcome = 0;
};

struct TreeEdge {
    int32_t child_idx = -1;
    float   prior = 0.0f;
    uint8_t action = 0;
    uint8_t pad[3] = {0, 0, 0};
};

struct PathStep {
    int32_t parent;
    int32_t child;
};

struct PendingPath {
    int32_t path_offset;
    int32_t path_len;
    int32_t leaf_idx;
};

struct RecordedPly {
    MetaZeroSample sample;
    int8_t         side_sign = 1; // +1 if Black to move, -1 if White to move
};

enum class SlotState : uint8_t {
    IDLE = 0,
    NEED_MOVE_START,
    SEARCHING,
    FINISHED
};

struct LocalStatsDelta {
    uint64_t games_completed = 0;
    uint64_t samples_emitted = 0;
    uint64_t tt_hits         = 0;
    uint64_t tt_probes       = 0;
    uint64_t exact_solves    = 0;
    uint64_t total_sims      = 0;
    uint64_t pruned_edges    = 0;
    uint64_t reused_visits   = 0;
    uint64_t full_mode_moves = 0;
    uint64_t fast_mode_moves = 0;
    uint64_t voi_early_stops = 0;
};

struct GameSlot {
    int slot_id = 0;
    SlotState state = SlotState::IDLE;

    // Current Othello game state
    uint64_t P = INITIAL_BLACK;
    uint64_t O = INITIAL_WHITE;
    int8_t   cur_side = 1;        // +1 = initial STM (Black), -1 = White
    int32_t  game_id = 0;
    uint8_t  ply = 0;
    uint8_t  is_novel_fork = 0;
    int32_t  last_sample_idx = -1;
    bool     last_sample_needs_reply = false;
    std::vector<RecordedPly> history;

    // Current move search mode
    bool     is_full_mode = true;
    int      target_sims = 64;
    int      sims_done = 0;
    bool     wave_is_root = false;
    int      pending_wave_sims = 0;
    float    move_root_prior_disc = 0.0f;

    // Gumbel-Top-k Sequential Halving state (active when !is_full_mode)
    bool     gumbel_ready = false;
    float    gumbel_noise[36] = {};
    float    gumbel_log_prior[36] = {};
    int      gumbel_candidates[36] = {}; // indices into root edges [0..num_actions-1]
    int      gumbel_num_cand = 0;
    int      gumbel_phase_idx = 0;
    int      gumbel_num_phases = 1;
    int      gumbel_phase_budget = 0;
    int      gumbel_phase_done = 0;

    // Reusable flat-arena SVoI-F_BV tree (+ compaction scratch for zero-malloc subtree reuse!)
    std::vector<TreeNode>    nodes;
    std::vector<TreeEdge>    edges;
    std::vector<TreeNode>    nodes_tmp;
    std::vector<TreeEdge>    edges_tmp;
    std::vector<int32_t>     remap_tmp;
    std::vector<int32_t>     bfs_old;
    std::vector<PathStep>    path_steps;
    std::vector<PendingPath> pending_nn;
    std::vector<int32_t>     unique_leaves;
    std::vector<int32_t>     wave_out_indices; // indices into super-batch [0..M-1]
    bool                     has_preserved_subtree = false;

    std::mt19937_64 rng{12345ULL};

    void init(int id, uint64_t seed) {
        slot_id = id;
        rng.seed(splitmix64(seed ^ (static_cast<uint64_t>(id + 1) * 0x9e3779b97f4a7c15ULL)));
        nodes.reserve(4096);
        edges.reserve(32768);
        nodes_tmp.reserve(4096);
        edges_tmp.reserve(32768);
        remap_tmp.reserve(4096);
        bfs_old.reserve(4096);
        path_steps.reserve(1024);
        pending_nn.reserve(64);
        unique_leaves.reserve(64);
        wave_out_indices.reserve(64);
        history.reserve(64);
    }

    void reset_to_board(uint64_t p_in, uint64_t o_in, int32_t gid, uint8_t novel_fork) {
        P = p_in;
        O = o_in;
        cur_side = 1;
        game_id = gid;
        ply = 0;
        is_novel_fork = novel_fork;
        last_sample_idx = -1;
        last_sample_needs_reply = false;
        history.clear();
        clear_search_arena();
        state = SlotState::NEED_MOVE_START;
    }

    void clear_search_arena() {
        nodes.clear();
        edges.clear();
        path_steps.clear();
        pending_nn.clear();
        unique_leaves.clear();
        wave_out_indices.clear();
        sims_done = 0;
        pending_wave_sims = 0;
        wave_is_root = false;
        gumbel_ready = false;
        gumbel_num_cand = 0;
        has_preserved_subtree = false;
    }

    // Zero-malloc BFS arena compaction promoting child `child_root_idx` to new `nodes[0]`!
    // Child priors were NEVER perturbed by root Dirichlet noise, so they are 100% clean!
    bool compact_child_subtree(int32_t child_root_idx) {
        if (child_root_idx <= 0 || static_cast<size_t>(child_root_idx) >= nodes.size()) return false;
        const TreeNode& cn = nodes[static_cast<size_t>(child_root_idx)];
        if (!(cn.flags & FLAG_EXPANDED) || (cn.flags & (FLAG_EXACT | FLAG_TERMINAL))) return false;
        if (cn.child_start < 0 || cn.num_actions == 0) return false;

        nodes_tmp.clear();
        edges_tmp.clear();
        remap_tmp.assign(nodes.size(), -1);
        bfs_old.clear();

        auto copy_node = [&](int32_t old_idx) -> int32_t {
            const int32_t mapped = remap_tmp[static_cast<size_t>(old_idx)];
            if (mapped >= 0) return mapped;
            const int32_t new_idx = static_cast<int32_t>(nodes_tmp.size());
            TreeNode cp = nodes[static_cast<size_t>(old_idx)];
            cp.in_flight = 0;
            cp.total_in_flight = 0;
            cp.flags &= static_cast<uint8_t>(~FLAG_QUEUED);
            cp.child_start = -1;
            nodes_tmp.push_back(cp);
            remap_tmp[static_cast<size_t>(old_idx)] = new_idx;
            return new_idx;
        };

        (void)copy_node(child_root_idx);
        bfs_old.push_back(child_root_idx);

        for (size_t q = 0; q < bfs_old.size(); ++q) {
            const int32_t old_u = bfs_old[q];
            const int32_t new_u = remap_tmp[static_cast<size_t>(old_u)];
            const TreeNode& orig = nodes[static_cast<size_t>(old_u)];
            if ((orig.flags & FLAG_EXPANDED) && orig.child_start >= 0 && orig.num_actions > 0) {
                const int32_t new_e_start = static_cast<int32_t>(edges_tmp.size());
                nodes_tmp[static_cast<size_t>(new_u)].child_start = new_e_start;
                for (int k = 0; k < orig.num_actions; ++k) {
                    TreeEdge ed = edges[static_cast<size_t>(orig.child_start + k)];
                    if (ed.child_idx >= 0) {
                        const int32_t old_c = ed.child_idx;
                        const bool unseen = (remap_tmp[static_cast<size_t>(old_c)] < 0);
                        ed.child_idx = copy_node(old_c);
                        if (unseen) bfs_old.push_back(old_c);
                    }
                    edges_tmp.push_back(ed);
                }
            }
        }

        nodes.swap(nodes_tmp);
        edges.swap(edges_tmp);
        path_steps.clear();
        pending_nn.clear();
        unique_leaves.clear();
        wave_out_indices.clear();
        sims_done = 0;
        pending_wave_sims = 0;
        wave_is_root = false;
        gumbel_ready = false;
        gumbel_num_cand = 0;
        has_preserved_subtree = true;
        return true;
    }

    int32_t alloc_node(uint64_t p_bb, uint64_t o_bb, double score_weight) {
        const int32_t idx = static_cast<int32_t>(nodes.size());
        TreeNode nd;
        nd.P = p_bb;
        nd.O = o_bb;
        nd.empties = static_cast<uint8_t>(64 - popcnt(p_bb | o_bb));

        const uint64_t mv = legal_moves(p_bb, o_bb);
        if (mv == 0ULL) {
            if (legal_moves(o_bb, p_bb) == 0ULL) {
                const int sc = terminal_score(p_bb, o_bb);
                nd.flags = FLAG_TERMINAL | FLAG_EXPANDED;
                nd.value_disc = static_cast<float>(sc);
                nd.value_u = static_cast<float>(exact_disc_to_utility(sc, score_weight));
                nd.bound_L = nd.value_u;
                nd.bound_U = nd.value_u;
                nd.q_fbv   = nd.value_u;
                nd.proven_outcome = disc_to_proven(sc);
                nd.num_actions = 0;
            } else {
                nd.flags = FLAG_PASS;
                nd.num_actions = 1;
            }
        } else {
            nd.num_actions = static_cast<uint8_t>(popcnt(mv));
        }
        nodes.push_back(nd);
        return idx;
    }

    void apply_dirichlet_root(const PoolConfig& cfg) {
        if (cfg.dirichlet_eps <= 0.0f || nodes.empty()) return;
        const TreeNode& root = nodes[0];
        const int n_act = root.num_actions;
        if (n_act <= 1 || root.child_start < 0) return;
        std::gamma_distribution<double> gamma_dist(std::max(1e-3, static_cast<double>(cfg.dirichlet_alpha)), 1.0);
        double noise[36];
        double nsum = 0.0;
        for (int k = 0; k < n_act; ++k) {
            noise[k] = gamma_dist(rng);
            nsum += noise[k];
        }
        if (nsum <= 1e-12) return;
        const double eps = std::clamp(static_cast<double>(cfg.dirichlet_eps), 0.0, 1.0);
        for (int k = 0; k < n_act; ++k) {
            TreeEdge& ed = edges[root.child_start + k];
            ed.prior = static_cast<float>((1.0 - eps) * ed.prior + eps * (noise[k] / nsum));
        }
    }

    void init_gumbel_root(const PoolConfig& cfg) {
        const TreeNode& root = nodes[0];
        const int n_act = root.num_actions;
        const int32_t e_start = root.child_start;
        std::uniform_real_distribution<double> u01(1e-7, 1.0 - 1e-7);

        double scores[36];
        int order[36];
        for (int k = 0; k < n_act; ++k) {
            const double p = std::max(1e-8, static_cast<double>(edges[e_start + k].prior));
            const double lp = std::log(p);
            const double g = -std::log(-std::log(u01(rng)));
            gumbel_log_prior[k] = static_cast<float>(lp);
            gumbel_noise[k]     = static_cast<float>(g);
            scores[k]           = g + lp;
            order[k]            = k;
        }
        std::sort(order, order + n_act, [&](int a, int b) { return scores[a] > scores[b]; });

        const int max_m = std::max(1, std::min({n_act, cfg.gumbel_top_k, std::max(1, target_sims)}));
        gumbel_num_cand = max_m;
        for (int i = 0; i < max_m; ++i) gumbel_candidates[i] = order[i];

        int phases = 0;
        int cur_m = max_m;
        while (cur_m > 1) {
            cur_m = (cur_m + 1) / 2;
            ++phases;
        }
        gumbel_num_phases = std::max(1, phases);
        gumbel_phase_idx  = 0;
        gumbel_phase_done = 0;
        recompute_gumbel_phase_budget();
        gumbel_ready = true;
    }

    void recompute_gumbel_phase_budget() noexcept {
        const int rem_sims = std::max(0, target_sims - sims_done);
        const int rem_phases = std::max(1, gumbel_num_phases - gumbel_phase_idx);
        if (rem_phases == 1 || gumbel_num_cand <= 1) {
            gumbel_phase_budget = rem_sims;
        } else {
            const int per_cand = std::max(1, rem_sims / (rem_phases * std::max(1, gumbel_num_cand)));
            gumbel_phase_budget = std::min(rem_sims, per_cand * gumbel_num_cand);
        }
        gumbel_phase_done = 0;
    }

    inline double gumbel_sigma_transform(double q_u, int max_n, double score_weight) const noexcept {
        constexpr double C_VISIT = 50.0;
        constexpr double C_SCALE = 0.1;
        const double max_u = 1.0 + score_weight;
        const double q01 = std::clamp((q_u + max_u) / (2.0 * max_u), 0.0, 1.0);
        return (C_VISIT + static_cast<double>(max_n)) * C_SCALE * q01;
    }

    inline double child_q_for_parent(int32_t child_idx, double fpu_fallback, const PoolConfig& cfg) const noexcept {
        if (child_idx < 0) return fpu_fallback;
        const TreeNode& ch = nodes[child_idx];
        if (ch.N <= 0) return fpu_fallback;
        const double ch_q = (cfg.f_bv_beta > 0.0f && (ch.flags & FLAG_HAS_FBV))
            ? static_cast<double>(ch.q_fbv)
            : (ch.W_u / static_cast<double>(ch.N));
        return -ch_q;
    }

    void maybe_advance_gumbel_phase(const PoolConfig& cfg) noexcept {
        if (!gumbel_ready || gumbel_num_cand <= 1) return;
        if (gumbel_phase_done < gumbel_phase_budget) return;
        if (gumbel_phase_idx + 1 >= gumbel_num_phases) return;

        const TreeNode& root = nodes[0];
        const int32_t e_start = root.child_start;
        int max_n = 0;
        for (int i = 0; i < gumbel_num_cand; ++i) {
            const int k = gumbel_candidates[i];
            const int32_t cidx = edges[e_start + k].child_idx;
            if (cidx >= 0 && nodes[cidx].N > max_n) max_n = nodes[cidx].N;
        }
        const double root_q = (root.N > 0) ? (root.W_u / static_cast<double>(root.N))
                                           : static_cast<double>(root.value_u);
        double score_k[36];
        for (int i = 0; i < gumbel_num_cand; ++i) {
            const int k = gumbel_candidates[i];
            const double q = child_q_for_parent(edges[e_start + k].child_idx, root_q, cfg);
            score_k[k] = static_cast<double>(gumbel_noise[k]) +
                         static_cast<double>(gumbel_log_prior[k]) +
                         gumbel_sigma_transform(q, max_n, cfg.score_weight);
        }
        std::sort(gumbel_candidates, gumbel_candidates + gumbel_num_cand,
                  [&](int a, int b) { return score_k[a] > score_k[b]; });
        gumbel_num_cand = std::max(1, (gumbel_num_cand + 1) / 2);
        ++gumbel_phase_idx;
        recompute_gumbel_phase_budget();
    }

    void expand_from_cache(int32_t nidx, const SharedNNCacheEntry& ce, int sym,
                           bool is_root, const PoolConfig& cfg) {
        TreeNode& nd = nodes[nidx];
        if (nd.flags & FLAG_EXPANDED) return;

        const double wdl_val = static_cast<double>(ce.wdl_p[2]) - static_cast<double>(ce.wdl_p[0]);
        const double u = wdl_val + static_cast<double>(cfg.score_weight) *
                                   std::tanh(static_cast<double>(ce.disc) / 24.0);
        nd.value_disc = ce.disc;
        nd.value_u = static_cast<float>(u);
        nd.q_fbv   = nd.value_u;
        nd.flags |= FLAG_EXPANDED;

        const int32_t e_start = static_cast<int32_t>(edges.size());
        nd.child_start = e_start;
        if (nd.flags & FLAG_PASS) {
            nd.num_actions = 1;
            TreeEdge ed;
            ed.child_idx = -1;
            ed.prior = 1.0f;
            ed.action = PASS_ACTION;
            edges.push_back(ed);
            return;
        }

        const uint64_t mv = legal_moves(nd.P, nd.O);
        uint8_t actions[36];
        double  probs[36];
        int n_act = 0;
        double sum_p = 0.0;
        const uint8_t* map = tbl().d4_map[sym];
        uint64_t m = mv;
        while (m) {
            const int sq = ctz(m);
            m &= m - 1ULL;
            actions[n_act] = static_cast<uint8_t>(sq);
            const double pr = static_cast<double>(ce.prob_q[map[sq]]) / 65535.0;
            probs[n_act] = pr;
            sum_p += pr;
            ++n_act;
        }
        nd.num_actions = static_cast<uint8_t>(n_act);
        const double inv_sum = (sum_p > 1e-12) ? (1.0 / sum_p) : (1.0 / static_cast<double>(std::max(1, n_act)));
        for (int k = 0; k < n_act; ++k) {
            TreeEdge ed;
            ed.child_idx = -1;
            ed.prior = static_cast<float>((sum_p > 1e-12) ? (probs[k] * inv_sum) : inv_sum);
            ed.action = actions[k];
            edges.push_back(ed);
        }

        if (is_root) {
            move_root_prior_disc = nd.value_disc;
            nd.N = 1;
            nd.W_u = nd.value_u;
            nd.W_disc = nd.value_disc;
            nd.welford_mean = nd.value_u;
            nd.value_m2 = 0.0f;
            if (is_full_mode) {
                apply_dirichlet_root(cfg);
            } else {
                init_gumbel_root(cfg);
            }
        }
    }

    void expand_from_nn(int32_t nidx, float disc, const float wdl_p[3], const float pol_logits[65],
                        bool is_root, const PoolConfig& cfg, SharedD4NNCache* shared_tt) {
        TreeNode& nd = nodes[nidx];
        if (nd.flags & FLAG_EXPANDED) return;

        const double wdl_val = static_cast<double>(wdl_p[2]) - static_cast<double>(wdl_p[0]);
        const double u = wdl_val + static_cast<double>(cfg.score_weight) *
                                   std::tanh(static_cast<double>(disc) / 24.0);
        nd.value_disc = disc;
        nd.value_u = static_cast<float>(u);
        nd.q_fbv   = nd.value_u;
        nd.flags |= FLAG_EXPANDED;

        const int32_t e_start = static_cast<int32_t>(edges.size());
        nd.child_start = e_start;
        if (nd.flags & FLAG_PASS) {
            nd.num_actions = 1;
            TreeEdge ed;
            ed.child_idx = -1;
            ed.prior = 1.0f;
            ed.action = PASS_ACTION;
            edges.push_back(ed);
            if (shared_tt && cfg.use_shared_tt) {
                const uint8_t a = PASS_ACTION;
                const float p = 1.0f;
                shared_tt->store(nd.P, nd.O, disc, wdl_p, &a, &p, 1);
            }
            return;
        }

        const uint64_t mv = legal_moves(nd.P, nd.O);
        uint8_t actions[36];
        double  logits[36];
        float   clean_priors[36];
        int n_act = 0;
        double max_l = -1e30;
        uint64_t m = mv;
        while (m) {
            const int sq = ctz(m);
            m &= m - 1ULL;
            actions[n_act] = static_cast<uint8_t>(sq);
            const double lg = static_cast<double>(pol_logits[sq]);
            logits[n_act] = lg;
            if (lg > max_l) max_l = lg;
            ++n_act;
        }
        nd.num_actions = static_cast<uint8_t>(n_act);

        double sum_e = 0.0;
        for (int k = 0; k < n_act; ++k) {
            logits[k] = std::exp(logits[k] - max_l);
            sum_e += logits[k];
        }
        const double inv_s = (sum_e > 1e-30) ? (1.0 / sum_e) : (1.0 / static_cast<double>(std::max(1, n_act)));
        for (int k = 0; k < n_act; ++k) {
            clean_priors[k] = static_cast<float>((sum_e > 1e-30) ? (logits[k] * inv_s) : inv_s);
            TreeEdge ed;
            ed.child_idx = -1;
            ed.prior = clean_priors[k];
            ed.action = actions[k];
            edges.push_back(ed);
        }

        // Populate shared cross-game D4 cache BEFORE root Dirichlet noise!
        if (shared_tt && cfg.use_shared_tt) {
            shared_tt->store(nd.P, nd.O, disc, wdl_p, actions, clean_priors, n_act);
        }

        if (is_root) {
            move_root_prior_disc = nd.value_disc;
            nd.N = 1;
            nd.W_u = nd.value_u;
            nd.W_disc = nd.value_disc;
            nd.welford_mean = nd.value_u;
            nd.value_m2 = 0.0f;
            if (is_full_mode) {
                apply_dirichlet_root(cfg);
            } else {
                init_gumbel_root(cfg);
            }
        }
    }

    int32_t select_child_index(int32_t parent_idx, const PoolConfig& cfg, LocalStatsDelta& lstats) {
        const TreeNode& par = nodes[parent_idx];
        const int n_act = par.num_actions;
        const int32_t e_start = par.child_start;
        int best_edge_offset = 0;

        if (n_act > 1) {
            // 1. Gumbel-SVoI Sequential Halving at Root (Fast Playout-Cap mode)
            if (parent_idx == 0 && !is_full_mode && gumbel_ready && gumbel_num_cand > 0) {
                int best_k = gumbel_candidates[0];
                int min_eff_n = std::numeric_limits<int>::max();
                double best_tie = -1e30;
                int max_n = 0;
                for (int i = 0; i < gumbel_num_cand; ++i) {
                    const int k = gumbel_candidates[i];
                    const int32_t cidx = edges[e_start + k].child_idx;
                    if (cidx >= 0 && nodes[cidx].N > max_n) max_n = nodes[cidx].N;
                }
                const double root_q = (par.N > 0) ? (par.W_u / static_cast<double>(par.N))
                                                  : static_cast<double>(par.value_u);
                for (int i = 0; i < gumbel_num_cand; ++i) {
                    const int k = gumbel_candidates[i];
                    const int32_t cidx = edges[e_start + k].child_idx;
                    const int eff_n = (cidx >= 0) ? (nodes[cidx].N + nodes[cidx].in_flight) : 0;
                    const double q = child_q_for_parent(cidx, root_q, cfg);
                    const double tie = static_cast<double>(gumbel_noise[k]) +
                                       static_cast<double>(gumbel_log_prior[k]) +
                                       gumbel_sigma_transform(q, max_n, cfg.score_weight);
                    if (eff_n < min_eff_n || (eff_n == min_eff_n && tie > best_tie)) {
                        min_eff_n = eff_n;
                        best_tie = tie;
                        best_k = k;
                    }
                }
                best_edge_offset = best_k;
            } else {
                // 2. Full SVoI-F_BV Selection (+ KataGo Forced Playouts at root in Full mode)
                double visited_prior_sum = 0.0;
                bool has_non_loss_child = false;
                bool has_undominated_child = false;
                const bool check_interval = (par.bound_L > -1.5f);

                for (int k = 0; k < n_act; ++k) {
                    const int32_t cidx = edges[e_start + k].child_idx;
                    if (cidx >= 0) {
                        const TreeNode& ch = nodes[cidx];
                        if (ch.N > 0) visited_prior_sum += static_cast<double>(edges[e_start + k].prior);
                        if (ch.proven_outcome != 1) has_non_loss_child = true;
                        if (!check_interval || (-ch.bound_L >= par.bound_L - 1e-6f)) {
                            has_undominated_child = true;
                        }
                    } else {
                        has_non_loss_child = true;
                        has_undominated_child = true;
                    }
                }

                // KataGo Forced Playouts check at root (Full mode only)
                int forced_k = -1;
                double best_forced_deficit = 0.0;
                if (parent_idx == 0 && is_full_mode && cfg.forced_playout_k > 0.0f && par.N >= 2) {
                    const double n_root_d = static_cast<double>(par.N + par.total_in_flight);
                    for (int k = 0; k < n_act; ++k) {
                        const TreeEdge& ed = edges[e_start + k];
                        const int32_t cidx = ed.child_idx;
                        if (cidx >= 0) {
                            const TreeNode& ch = nodes[cidx];
                            if (has_non_loss_child && ch.proven_outcome == 1) continue;
                            if (check_interval && has_undominated_child &&
                                (-ch.bound_L < par.bound_L - 1e-6f)) continue;
                            if ((ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) && ch.N > 0) continue;
                        }
                        const double n_req = std::floor(std::sqrt(
                            static_cast<double>(cfg.forced_playout_k) *
                            static_cast<double>(ed.prior) * n_root_d));
                        const int eff_n = (cidx >= 0) ? (nodes[cidx].N + nodes[cidx].in_flight) : 0;
                        const double deficit = n_req - static_cast<double>(eff_n);
                        if (deficit > best_forced_deficit) {
                            best_forced_deficit = deficit;
                            forced_k = k;
                        }
                    }
                }

                if (forced_k >= 0) {
                    best_edge_offset = forced_k;
                } else {
                    const double max_u = 1.0 + static_cast<double>(cfg.score_weight);
                    const double eff_vl = static_cast<double>(cfg.virtual_loss) * max_u;
                    const double eff_fpu_red = (parent_idx == 0)
                        ? std::min<double>(cfg.fpu_reduction, 0.05)
                        : static_cast<double>(cfg.fpu_reduction);
                    const double parent_q = (cfg.f_bv_beta > 0.0f && (par.flags & FLAG_HAS_FBV))
                        ? static_cast<double>(par.q_fbv)
                        : ((par.N > 0) ? (par.W_u / static_cast<double>(par.N))
                                       : static_cast<double>(par.value_u));
                    const double fpu_u = parent_q - eff_fpu_red * std::sqrt(std::max(0.0, visited_prior_sum));
                    const double sqrt_par = std::sqrt(static_cast<double>(par.N + par.total_in_flight) + 1.0);

                    double child_qs[36];
                    double child_denoms[36];
                    double child_sigs[36];
                    bool   child_skip[36];
                    bool   child_exact[36];
                    double best_q_voi = -1e30;

                    for (int k = 0; k < n_act; ++k) {
                        const TreeEdge& ed = edges[e_start + k];
                        double q_par = fpu_u;
                        double denom = 1.0;
                        double sig = std::sqrt(SVOI_PRIOR_VAR);
                        bool skip = false;
                        bool exact_known = false;

                        if (ed.child_idx >= 0) {
                            const TreeNode& ch = nodes[ed.child_idx];
                            if (has_non_loss_child && ch.proven_outcome == 1) skip = true;
                            if (!skip && check_interval && has_undominated_child &&
                                (-ch.bound_L < par.bound_L - 1e-6f)) {
                                skip = true;
                                lstats.pruned_edges += 1;
                            }
                            exact_known = (((ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) != 0) && ch.N > 0)
                                       || ((ch.bound_U - ch.bound_L <= 1e-5f) && ch.N > 0);
                            const int eff_n = ch.N + ch.in_flight;
                            if (eff_n == 0) {
                                q_par = fpu_u;
                            } else if (ch.N == 0) {
                                q_par = std::min(fpu_u, -max_u);
                            } else {
                                const double base_ch_q = (cfg.f_bv_beta > 0.0f && (ch.flags & FLAG_HAS_FBV))
                                    ? static_cast<double>(ch.q_fbv)
                                    : (ch.W_u / static_cast<double>(ch.N));
                                const double eff_w = static_cast<double>(ch.N) * base_ch_q
                                                   + static_cast<double>(ch.in_flight) * eff_vl;
                                q_par = -eff_w / static_cast<double>(eff_n);
                                sig = exact_known
                                    ? 0.0
                                    : std::sqrt((static_cast<double>(ch.value_m2) + SVOI_PRIOR_VAR) /
                                                static_cast<double>(ch.N + 1));
                            }
                            denom = 1.0 + static_cast<double>(eff_n);
                        }
                        child_qs[k]     = q_par;
                        child_denoms[k] = denom;
                        child_sigs[k]   = sig;
                        child_skip[k]   = skip;
                        child_exact[k]  = exact_known;
                        if (!skip && ed.child_idx >= 0 && nodes[ed.child_idx].N > 0 && q_par > best_q_voi) {
                            best_q_voi = q_par;
                        }
                    }
                    if (best_q_voi < -1e20) best_q_voi = parent_q;

                    double best_score = -1e30;
                    for (int k = 0; k < n_act; ++k) {
                        if (child_skip[k]) continue;
                        const TreeEdge& ed = edges[e_start + k];
                        const double u_bonus = child_exact[k]
                            ? 0.0
                            : (static_cast<double>(cfg.c_puct) * static_cast<double>(ed.prior) *
                               (sqrt_par / child_denoms[k]));
                        double voi_bonus = 0.0;
                        if (cfg.voi_weight > 0.0f && !child_exact[k] && child_sigs[k] > 1e-6) {
                            const double z = std::max(0.0, best_q_voi - child_qs[k]) /
                                             std::max(1e-4, child_sigs[k]);
                            voi_bonus = static_cast<double>(cfg.voi_weight) *
                                        child_sigs[k] * gaussian_voi_unit(z);
                        }
                        const double score = child_qs[k] + u_bonus + voi_bonus;
                        if (score > best_score) {
                            best_score = score;
                            best_edge_offset = k;
                        }
                    }
                }
            }
        }

        const int32_t edge_idx = e_start + best_edge_offset;
        int32_t child_idx = edges[edge_idx].child_idx;
        if (child_idx < 0) {
            const uint8_t act = edges[edge_idx].action;
            const uint64_t p_bb = nodes[parent_idx].P;
            const uint64_t o_bb = nodes[parent_idx].O;
            uint64_t next_P, next_O;
            if (act == PASS_ACTION) {
                next_P = o_bb;
                next_O = p_bb;
            } else {
                const uint64_t f = compute_flips(p_bb, o_bb, static_cast<int>(act));
                next_O = p_bb | f | (1ULL << act);
                next_P = o_bb ^ f;
            }
            child_idx = alloc_node(next_P, next_O, cfg.score_weight);
            edges[edge_idx].child_idx = child_idx;
        }
        return child_idx;
    }

    inline void update_welford(TreeNode& nd, double u) noexcept {
        const double d1 = u - nd.welford_mean;
        nd.welford_mean += d1 / static_cast<double>(nd.N);
        const double d2 = u - nd.welford_mean;
        nd.value_m2 += static_cast<float>(d1 * d2);
    }

    inline void update_bounds(int32_t par_idx) noexcept {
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
                if (-ch.bound_U > best_L) best_L = -ch.bound_U;
                if (-ch.bound_L > best_U) best_U = -ch.bound_L;
            }
        }
        if (best_L > par.bound_L) par.bound_L = best_L;
        if (best_U < par.bound_U) par.bound_U = best_U;
        if (par.bound_L > par.bound_U) par.bound_L = par.bound_U;
        if (par.proven_outcome == 0 && (par.bound_U - par.bound_L) <= 1e-5f) {
            const double eu = 0.5 * (static_cast<double>(par.bound_L) + static_cast<double>(par.bound_U));
            if (eu > 0.5) par.proven_outcome = 1;
            else if (eu < -0.5) par.proven_outcome = -1;
            else par.proven_outcome = 2;
        }
    }

    inline void update_fbv(int32_t par_idx, const PoolConfig& cfg) noexcept {
        if (cfg.f_bv_beta <= 0.0f) return;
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
            const double val_par = -ch_q;
            v_c[cnt] = val_par;
            n_c[cnt] = ch.N;
            n_tot += ch.N;
            if (val_par > v_max) v_max = val_par;
            ++cnt;
        }
        if (cnt == 0 || n_tot <= 0) return;
        double q_val;
        if (cnt == 1) {
            q_val = v_c[0];
        } else {
            const double beta_eff = std::clamp(
                static_cast<double>(cfg.f_bv_beta) * std::sqrt(std::log(1.0 + static_cast<double>(n_tot))),
                1e-4, 60.0);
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

    inline void propagate_proven(int32_t parent_idx, int8_t child_proven) noexcept {
        if (child_proven == 0) return;
        TreeNode& par = nodes[parent_idx];
        if (par.proven_outcome != 0) return;
        if (child_proven == -1) {
            par.proven_outcome = 1;
            return;
        }
        if (par.child_start < 0 || par.num_actions == 0) return;
        bool has_draw = false;
        for (int k = 0; k < par.num_actions; ++k) {
            const int32_t cidx = edges[par.child_start + k].child_idx;
            if (cidx < 0) return;
            const int8_t cp = nodes[cidx].proven_outcome;
            if (cp == 0) return;
            if (cp == -1) { par.proven_outcome = 1; return; }
            if (cp == 2) has_draw = true;
        }
        par.proven_outcome = has_draw ? 2 : -1;
    }

    void undo_path_virtual_loss(int32_t p_off, int32_t p_len) noexcept {
        for (int i = p_len - 1; i >= 0; --i) {
            const PathStep step = path_steps[static_cast<size_t>(p_off + i)];
            if (nodes[step.child].in_flight > 0) nodes[step.child].in_flight -= 1;
            if (nodes[step.parent].total_in_flight > 0) nodes[step.parent].total_in_flight -= 1;
        }
        path_steps.resize(static_cast<size_t>(p_off));
    }

    void backup_path(int32_t p_off, int32_t p_len, double leaf_u, double leaf_disc,
                     const PoolConfig& cfg) noexcept {
        double cur_u = leaf_u;
        double cur_d = leaf_disc;
        for (int i = p_len - 1; i >= 0; --i) {
            const PathStep step = path_steps[static_cast<size_t>(p_off + i)];
            TreeNode& ch  = nodes[step.child];
            TreeNode& par = nodes[step.parent];
            if (ch.in_flight > 0) ch.in_flight -= 1;
            if (par.total_in_flight > 0) par.total_in_flight -= 1;
            ch.N += 1;
            ch.W_u += cur_u;
            ch.W_disc += cur_d;
            update_welford(ch, cur_u);
            if (ch.proven_outcome != 0) propagate_proven(step.parent, ch.proven_outcome);
            update_bounds(step.parent);
            update_fbv(step.parent, cfg);
            cur_u = -cur_u;
            cur_d = -cur_d;
        }
        TreeNode& root = nodes[0];
        root.N += 1;
        root.W_u += cur_u;
        root.W_disc += cur_d;
        update_welford(root, cur_u);
    }

    float compute_root_top2_voi(const PoolConfig& cfg) const noexcept {
        if (nodes.empty() || !(nodes[0].flags & FLAG_EXPANDED)) return 1.0f;
        const TreeNode& root = nodes[0];
        const int n_act = root.num_actions;
        if (n_act <= 1 || root.child_start < 0) return 0.0f;
        const int32_t e_start = root.child_start;

        double cand_q[36], cand_sig[36];
        bool dom[36];
        int best_k = -1;
        double best_q = -1e30;
        int active = 0;
        const double parent_q = (cfg.f_bv_beta > 0.0f && (root.flags & FLAG_HAS_FBV))
            ? static_cast<double>(root.q_fbv)
            : ((root.N > 0) ? (root.W_u / static_cast<double>(root.N))
                            : static_cast<double>(root.value_u));

        for (int k = 0; k < n_act; ++k) {
            const TreeEdge& ed = edges[e_start + k];
            dom[k] = false;
            if (ed.child_idx < 0) {
                cand_q[k] = parent_q - 0.05;
                cand_sig[k] = std::sqrt(SVOI_PRIOR_VAR);
                ++active;
            } else {
                const TreeNode& ch = nodes[ed.child_idx];
                if (root.bound_L > -1.5f && (-ch.bound_L < root.bound_L - 1e-6f)) {
                    dom[k] = true;
                    continue;
                }
                if (ch.proven_outcome == -1) return 0.0f;
                ++active;
                if (ch.N > 0) {
                    const double ch_q = (cfg.f_bv_beta > 0.0f && (ch.flags & FLAG_HAS_FBV))
                        ? static_cast<double>(ch.q_fbv)
                        : (ch.W_u / static_cast<double>(ch.N));
                    cand_q[k] = -ch_q;
                    cand_sig[k] = ((ch.flags & (FLAG_EXACT | FLAG_TERMINAL)) ||
                                   (ch.bound_U - ch.bound_L <= 1e-5f))
                        ? 0.0
                        : std::sqrt((static_cast<double>(ch.value_m2) + SVOI_PRIOR_VAR) /
                                    static_cast<double>(ch.N + 1));
                    if (cand_q[k] > best_q) { best_q = cand_q[k]; best_k = k; }
                } else {
                    cand_q[k] = parent_q - 0.05;
                    cand_sig[k] = std::sqrt(SVOI_PRIOR_VAR);
                }
            }
        }
        if (active <= 1) return 0.0f;
        if (best_k < 0) return static_cast<float>(std::sqrt(SVOI_PRIOR_VAR) * 0.3989422804);
        double max_voi = 0.0;
        for (int k = 0; k < n_act; ++k) {
            if (dom[k] || k == best_k || cand_sig[k] <= 1e-6) continue;
            const double z = std::max(0.0, best_q - cand_q[k]) / cand_sig[k];
            const double v = cand_sig[k] * gaussian_voi_unit(z);
            if (v > max_voi) max_voi = v;
        }
        return static_cast<float>(max_voi);
    }

    // Finalize current move -> record MetaZeroSample + advance board
    void finalize_searched_move(const PoolConfig& cfg) {
        const TreeNode& root = nodes[0];
        const int n_act = root.num_actions;
        const int32_t e_start = root.child_start;

        MetaZeroSample smp{};
        smp.P = P;
        smp.O = O;
        smp.root_prior_disc = move_root_prior_disc;
        smp.search_disc = (root.N > 0)
            ? static_cast<float>(root.W_disc / static_cast<double>(root.N))
            : root.value_disc;
        smp.search_std = static_cast<float>(std::sqrt(
            (static_cast<double>(root.value_m2) + SVOI_PRIOR_VAR) /
            static_cast<double>(std::max(1, root.N) + 1)));
        smp.surprise = std::fabs(smp.search_disc - smp.root_prior_disc);
        smp.opp_reply_move = -1;
        smp.has_full_policy = is_full_mode ? 1 : 0;
        smp.is_novel_fork   = is_novel_fork;
        smp.ply             = ply;
        smp.game_id         = game_id;

        int chosen_k = 0;
        double pi_act[36] = {};

        if (!is_full_mode && gumbel_ready) {
            // --- Fast Mode: Exact Gumbel-SVoI Completed-Q Policy Improvement ---
            int max_n = 0;
            double sum_n = 0.0;
            double sum_p_vis = 0.0;
            double sum_pq_vis = 0.0;
            for (int k = 0; k < n_act; ++k) {
                const int32_t cidx = edges[e_start + k].child_idx;
                if (cidx >= 0 && nodes[cidx].N > 0) {
                    const int cn = nodes[cidx].N;
                    if (cn > max_n) max_n = cn;
                    sum_n += static_cast<double>(cn);
                    const double pr = static_cast<double>(edges[e_start + k].prior);
                    const double q = child_q_for_parent(cidx, 0.0, cfg);
                    sum_p_vis += pr;
                    sum_pq_vis += pr * q;
                }
            }
            const double v_root = static_cast<double>(root.value_u);
            const double v_mix = (sum_n > 0.0 && sum_p_vis > 1e-12)
                ? ((v_root + (sum_n / sum_p_vis) * sum_pq_vis) / (1.0 + sum_n))
                : v_root;

            double imp_logits[36];
            double max_il = -1e30;
            for (int k = 0; k < n_act; ++k) {
                const int32_t cidx = edges[e_start + k].child_idx;
                const double q_comp = (cidx >= 0 && nodes[cidx].N > 0)
                    ? child_q_for_parent(cidx, v_mix, cfg)
                    : v_mix;
                const double lg = static_cast<double>(gumbel_log_prior[k]) +
                                  gumbel_sigma_transform(q_comp, max_n, cfg.score_weight);
                imp_logits[k] = lg;
                if (lg > max_il) max_il = lg;
            }
            double sum_e = 0.0;
            for (int k = 0; k < n_act; ++k) {
                pi_act[k] = std::exp(imp_logits[k] - max_il);
                sum_e += pi_act[k];
            }
            const double inv_s = (sum_e > 1e-30) ? (1.0 / sum_e) : (1.0 / static_cast<double>(n_act));
            for (int k = 0; k < n_act; ++k) {
                pi_act[k] = (sum_e > 1e-30) ? (pi_act[k] * inv_s) : inv_s;
            }

            // Pick argmax_{k in surviving candidates} (g_k + log P_k + sigma(Q_k))
            double best_gscore = -1e30;
            chosen_k = (gumbel_num_cand > 0) ? gumbel_candidates[0] : 0;
            const int cand_cnt = (gumbel_num_cand > 0) ? gumbel_num_cand : n_act;
            for (int i = 0; i < cand_cnt; ++i) {
                const int k = (gumbel_num_cand > 0) ? gumbel_candidates[i] : i;
                const int32_t cidx = edges[e_start + k].child_idx;
                if (cidx >= 0 && nodes[cidx].proven_outcome == -1) {
                    chosen_k = k;
                    break;
                }
                const double gs = static_cast<double>(gumbel_noise[k]) + imp_logits[k];
                if (gs > best_gscore) {
                    best_gscore = gs;
                    chosen_k = k;
                }
            }
        } else {
            // --- Full Mode: KataGo Forced-Playout Policy Target Pruning ---
            int visits[36] = {};
            double q_par[36] = {};
            int best_v = -1;
            int best_k = 0;
            int total_v = 0;
            int proven_win_k = -1;
            const double parent_q = (cfg.f_bv_beta > 0.0f && (root.flags & FLAG_HAS_FBV))
                ? static_cast<double>(root.q_fbv)
                : ((root.N > 0) ? (root.W_u / static_cast<double>(root.N))
                                : static_cast<double>(root.value_u));

            for (int k = 0; k < n_act; ++k) {
                const int32_t cidx = edges[e_start + k].child_idx;
                if (cidx >= 0) {
                    const TreeNode& ch = nodes[cidx];
                    visits[k] = ch.N;
                    total_v += ch.N;
                    q_par[k] = child_q_for_parent(cidx, parent_q - 0.05, cfg);
                    if (ch.proven_outcome == -1 && proven_win_k < 0) proven_win_k = k;
                    const bool dom = (root.bound_L > -1.5f) && (-ch.bound_L < root.bound_L - 1e-6f);
                    if (!dom && ch.N > best_v) {
                        best_v = ch.N;
                        best_k = k;
                    }
                } else {
                    q_par[k] = parent_q - 0.05;
                }
            }

            if (proven_win_k >= 0) {
                chosen_k = proven_win_k;
                for (int k = 0; k < n_act; ++k) pi_act[k] = (k == proven_win_k) ? 1.0 : 0.0;
            } else if (total_v <= 0) {
                chosen_k = 0;
                const double inv = 1.0 / static_cast<double>(std::max(1, n_act));
                for (int k = 0; k < n_act; ++k) pi_act[k] = inv;
            } else {
                const double sqrt_tot = std::sqrt(static_cast<double>(total_v) + 1.0);
                const double best_puct = q_par[best_k] +
                    static_cast<double>(cfg.c_puct) * static_cast<double>(edges[e_start + best_k].prior) *
                    (sqrt_tot / (1.0 + static_cast<double>(visits[best_k])));

                double pruned_v[36];
                double sum_pv = 0.0;
                for (int k = 0; k < n_act; ++k) {
                    if (k == best_k) {
                        pruned_v[k] = static_cast<double>(visits[k]);
                    } else if (visits[k] <= 0) {
                        pruned_v[k] = 0.0;
                    } else {
                        int n_forced = 0;
                        if (cfg.forced_playout_k > 0.0f) {
                            n_forced = static_cast<int>(std::floor(std::sqrt(
                                static_cast<double>(cfg.forced_playout_k) *
                                static_cast<double>(edges[e_start + k].prior) *
                                static_cast<double>(total_v))));
                        }
                        int pv = visits[k];
                        const int min_pv = std::max(0, visits[k] - n_forced);
                        // Prune forced visits while PUCT(k, pv - 1) <= best_puct
                        while (pv > min_pv) {
                            const double puct_minus = q_par[k] +
                                static_cast<double>(cfg.c_puct) * static_cast<double>(edges[e_start + k].prior) *
                                (sqrt_tot / (1.0 + static_cast<double>(pv - 1)));
                            if (puct_minus <= best_puct) {
                                --pv;
                            } else {
                                break;
                            }
                        }
                        if (pv == 1 && visits[best_k] > 4 && n_forced >= 1) pv = 0;
                        pruned_v[k] = static_cast<double>(pv);
                    }
                    sum_pv += pruned_v[k];
                }
                if (sum_pv <= 0.0) {
                    for (int k = 0; k < n_act; ++k) pruned_v[k] = static_cast<double>(visits[k]);
                    sum_pv = static_cast<double>(total_v);
                }
                for (int k = 0; k < n_act; ++k) pi_act[k] = pruned_v[k] / sum_pv;

                // Early-ply temperature sampling vs greedy argmax
                if (static_cast<int>(ply) < cfg.temp_drop_ply && cfg.temp_high > 1e-3f) {
                    const double inv_t = 1.0 / static_cast<double>(cfg.temp_high);
                    double w[36];
                    double wsum = 0.0;
                    for (int k = 0; k < n_act; ++k) {
                        w[k] = (pi_act[k] > 0.0) ? std::pow(pi_act[k], inv_t) : 0.0;
                        wsum += w[k];
                    }
                    if (wsum > 1e-12) {
                        std::uniform_real_distribution<double> u01(0.0, wsum);
                        const double r = u01(rng);
                        double acc = 0.0;
                        chosen_k = best_k;
                        for (int k = 0; k < n_act; ++k) {
                            acc += w[k];
                            if (r <= acc) { chosen_k = k; break; }
                        }
                    } else {
                        chosen_k = best_k;
                    }
                } else {
                    chosen_k = best_k;
                }
            }
        }

        // Write strictly normalized legal target policy into pi_improved[65]
        std::memset(smp.pi_improved, 0, sizeof(smp.pi_improved));
        double renorm = 0.0;
        for (int k = 0; k < n_act; ++k) {
            const uint8_t a = edges[e_start + k].action;
            const double val = std::max(0.0, pi_act[k]);
            smp.pi_improved[a] = static_cast<float>(val);
            renorm += val;
        }
        if (renorm > 1e-12) {
            const float inv = static_cast<float>(1.0 / renorm);
            for (int k = 0; k < n_act; ++k) {
                smp.pi_improved[edges[e_start + k].action] *= inv;
            }
        }

        const uint8_t act = edges[e_start + chosen_k].action;
        const int32_t chosen_child_idx = edges[e_start + chosen_k].child_idx;
        smp.best_move = static_cast<int16_t>(act);

        // Link previous ply's opp_reply_move
        if (last_sample_needs_reply && last_sample_idx >= 0 &&
            static_cast<size_t>(last_sample_idx) < history.size()) {
            history[static_cast<size_t>(last_sample_idx)].sample.opp_reply_move = static_cast<int16_t>(act);
            last_sample_needs_reply = false;
        }
        last_sample_idx = static_cast<int32_t>(history.size());
        last_sample_needs_reply = true;
        history.push_back(RecordedPly{smp, cur_side});

        // Advance board state while compacting & preserving the played child's subtree!
        apply_action_and_advance(act, chosen_child_idx);
    }

    void apply_action_and_advance(uint8_t act, int32_t chosen_child_idx = -1) noexcept {
        if (act == PASS_ACTION) {
            std::swap(P, O);
        } else {
            const uint64_t f = compute_flips(P, O, static_cast<int>(act));
            const uint64_t next_O = P | f | (1ULL << act);
            const uint64_t next_P = O ^ f;
            P = next_P;
            O = next_O;
        }
        cur_side = static_cast<int8_t>(-cur_side);
        if (ply < 250) ++ply;
        if (chosen_child_idx > 0 && compact_child_subtree(chosen_child_idx) &&
            nodes[0].P == P && nodes[0].O == O) {
            // Preserved subtree matches new (P, O) cleanly!
        } else {
            clear_search_arena();
        }
        state = SlotState::NEED_MOVE_START;
    }
};

// ----------------------------------------------------------------------------
// 8. Main Pool Orchestrator (`SelfPlayPool`)
// ----------------------------------------------------------------------------

class SelfPlayPool {
public:
    SelfPlayPool(int num_games, int num_threads, int max_leaves_per_game, uint64_t seed)
        : num_games_(std::clamp(num_games, 1, MAX_POOL_GAMES)),
          max_leaves_per_game_(std::clamp(max_leaves_per_game, 1, 64)),
          workers_(std::clamp(num_threads, 1, 32)),
          base_seed_(seed ? seed : 20261229ULL) {
        slots_.resize(static_cast<size_t>(num_games_));
        for (int i = 0; i < num_games_; ++i) {
            slots_[static_cast<size_t>(i)].init(i, base_seed_);
            slots_[static_cast<size_t>(i)].reset_to_board(
                INITIAL_BLACK, INITIAL_WHITE, next_game_id_++, 0);
        }
    }

    void configure(const PoolConfig& cfg) {
        cfg_ = cfg;
        cfg_.full_search_prob      = std::clamp(cfg_.full_search_prob, 0.0f, 1.0f);
        cfg_.full_sims             = std::max(1, cfg_.full_sims);
        cfg_.fast_sims             = std::max(1, cfg_.fast_sims);
        cfg_.gumbel_top_k          = std::clamp(cfg_.gumbel_top_k, 1, 36);
        cfg_.exact_endgame_empties = std::clamp(cfg_.exact_endgame_empties, 0, 22);
        cfg_.exact_leaf_empties    = std::clamp(cfg_.exact_leaf_empties, 0, 16);
    }

    int reset_game(int slot_idx, uint64_t P, uint64_t O, int32_t game_id, uint8_t is_novel_fork) {
        if (slot_idx < 0 || slot_idx >= num_games_) return -1;
        if ((P & O) != 0ULL) return -2;
        if (game_id < 0) game_id = next_game_id_++;
        else if (game_id >= next_game_id_) next_game_id_ = game_id + 1;
        slots_[static_cast<size_t>(slot_idx)].reset_to_board(P, O, game_id, is_novel_fork);
        return 0;
    }

    void clear_tt() {
        shared_tt_.clear();
        workers_.clear_all_exact_tts();
    }

    int step_collect(float* out_spatial, float* out_global, int max_batch) {
        if (!out_spatial || !out_global || max_batch <= 0) return 0;
        const int clamped_max = std::min(max_batch, 4096);
        const int n_thr = workers_.num_threads();

        std::atomic<int> batch_cursor{0};
        std::vector<LocalStatsDelta> thr_stats(static_cast<size_t>(n_thr));
        std::vector<std::vector<MetaZeroSample>> thr_completed(static_cast<size_t>(n_thr));

        // Up to 8 inner passes in case all active slots finish moves via TT/exact/pass without NN
        for (int pass = 0; pass < 8; ++pass) {
            workers_.parallel_for_workers([&](int tid) {
                ExactSolver& solver = workers_.solver_for(tid);
                LocalStatsDelta& ls = thr_stats[static_cast<size_t>(tid)];
                auto& completed_out = thr_completed[static_cast<size_t>(tid)];

                for (int g = tid; g < num_games_; g += n_thr) {
                    GameSlot& slot = slots_[static_cast<size_t>(g)];
                    if (slot.state == SlotState::IDLE || slot.state == SlotState::FINISHED) continue;
                    if (!slot.unique_leaves.empty()) continue; // already has queued leaves this wave

                    collect_for_slot(slot, solver, out_spatial, out_global, clamped_max,
                                     batch_cursor, ls, completed_out);
                }
            });

            if (batch_cursor.load(std::memory_order_relaxed) > 0) break;

            // Check whether any active slots remain
            bool any_active = false;
            for (const auto& s : slots_) {
                if (s.state == SlotState::NEED_MOVE_START || s.state == SlotState::SEARCHING) {
                    any_active = true;
                    break;
                }
            }
            if (!any_active) break;
        }

        // Merge thread-local stats & completed samples cleanly
        merge_worker_outputs(thr_stats, thr_completed);

        const int collected = std::min(clamped_max, batch_cursor.load(std::memory_order_relaxed));
        last_wave_M_ = collected;
        if (collected > 0) {
            stats_gpu_waves_ += 1;
        }
        return collected;
    }

    int step_apply(const float* packed_M_69, int M) {
        if (M != last_wave_M_) return -1;
        if (M > 0 && !packed_M_69) return -1;
        last_wave_M_ = 0;

        const int n_thr = workers_.num_threads();
        std::vector<LocalStatsDelta> thr_stats(static_cast<size_t>(n_thr));
        std::vector<std::vector<MetaZeroSample>> thr_completed(static_cast<size_t>(n_thr));

        workers_.parallel_for_workers([&](int tid) {
            ExactSolver& solver = workers_.solver_for(tid);
            LocalStatsDelta& ls = thr_stats[static_cast<size_t>(tid)];
            auto& completed_out = thr_completed[static_cast<size_t>(tid)];

            for (int g = tid; g < num_games_; g += n_thr) {
                GameSlot& slot = slots_[static_cast<size_t>(g)];
                if (slot.unique_leaves.empty()) continue;
                apply_for_slot(slot, packed_M_69, solver, ls, completed_out);
            }
        });

        merge_worker_outputs(thr_stats, thr_completed);

        int active = 0;
        for (const auto& s : slots_) {
            if (s.state == SlotState::NEED_MOVE_START || s.state == SlotState::SEARCHING) {
                ++active;
            }
        }
        return active;
    }

    int pop_completed_samples(MetaZeroSample* out_samples, int max_samples) {
        if (!out_samples || max_samples <= 0) return 0;
        std::lock_guard<std::mutex> lk(completed_mtx_);
        const int n = std::min<int>(max_samples, static_cast<int>(completed_queue_.size()));
        for (int i = 0; i < n; ++i) {
            out_samples[i] = completed_queue_.front();
            completed_queue_.pop_front();
        }
        return n;
    }

    int pending_samples_count() {
        std::lock_guard<std::mutex> lk(completed_mtx_);
        return static_cast<int>(completed_queue_.size());
    }

    int get_finished_slots(int* out_slots, int max_slots) const noexcept {
        if (!out_slots || max_slots <= 0) return 0;
        int n = 0;
        for (int i = 0; i < num_games_ && n < max_slots; ++i) {
            if (slots_[static_cast<size_t>(i)].state == SlotState::FINISHED) {
                out_slots[n++] = i;
            }
        }
        return n;
    }

    void get_stats(uint64_t out_8[8]) const noexcept {
        if (!out_8) return;
        out_8[0] = stats_games_completed_;
        out_8[1] = stats_samples_emitted_;
        out_8[2] = stats_tt_hits_;
        out_8[3] = stats_tt_probes_;
        out_8[4] = stats_gpu_waves_;
        out_8[5] = stats_exact_solves_;
        out_8[6] = stats_total_sims_;
        out_8[7] = stats_pruned_edges_;
    }

    void get_extra_stats(uint64_t out_4[4]) const noexcept {
        if (!out_4) return;
        out_4[0] = stats_reused_visits_;
        out_4[1] = stats_full_mode_moves_;
        out_4[2] = stats_fast_mode_moves_;
        out_4[3] = stats_voi_early_stops_;
    }

private:
    void finish_game(GameSlot& slot, int exact_diff_stm,
                     LocalStatsDelta& ls, std::vector<MetaZeroSample>& completed_out) {
        const int black_final_disc = static_cast<int>(slot.cur_side) * exact_diff_stm;
        for (auto& rec : slot.history) {
            rec.sample.exact_final_disc = static_cast<float>(static_cast<int>(rec.side_sign) * black_final_disc);
            completed_out.push_back(rec.sample);
        }
        ls.games_completed += 1;
        ls.samples_emitted += static_cast<uint64_t>(slot.history.size());
        slot.history.clear();
        slot.clear_search_arena();

        if (cfg_.auto_reset) {
            const int32_t gid = next_game_id_.fetch_add(1, std::memory_order_relaxed);
            slot.reset_to_board(INITIAL_BLACK, INITIAL_WHITE, gid, 0);
        } else {
            slot.state = SlotState::FINISHED;
        }
    }

    // Advance slot through forced passes, terminal boards, single-move plies, or exact endgame
    // until it either finishes the game (and stops if !auto_reset) or enters SEARCHING state.
    bool prepare_slot_for_search(GameSlot& slot, ExactSolver& solver,
                                 LocalStatsDelta& ls, std::vector<MetaZeroSample>& completed_out) {
        int safety = 0;
        while (slot.state == SlotState::NEED_MOVE_START && safety++ < 128) {
            const int empties = 64 - popcnt(slot.P | slot.O);
            const uint64_t mv = legal_moves(slot.P, slot.O);
            const bool is_pass = (mv == 0ULL && legal_moves(slot.O, slot.P) != 0ULL);
            const bool is_term = (mv == 0ULL && !is_pass);

            // 1. Terminal board
            if (is_term) {
                const int sc = terminal_score(slot.P, slot.O);
                finish_game(slot, sc, ls, completed_out);
                continue;
            }

            // 2. Forced pass (advance cleanly, link opp_reply_move = PASS_ACTION)
            if (is_pass) {
                if (slot.last_sample_needs_reply && slot.last_sample_idx >= 0 &&
                    static_cast<size_t>(slot.last_sample_idx) < slot.history.size()) {
                    slot.history[static_cast<size_t>(slot.last_sample_idx)].sample.opp_reply_move =
                        static_cast<int16_t>(PASS_ACTION);
                    slot.last_sample_needs_reply = false;
                }
                slot.apply_action_and_advance(PASS_ACTION);
                continue;
            }

            // 3. Exact C++20 Endgame Handoff (empties <= exact_endgame_empties)
            if (cfg_.exact_endgame_empties > 0 && empties <= cfg_.exact_endgame_empties) {
                int ex_sc = 0;
                uint64_t dummy_nodes = 0;
                const int best_sq = solver.solve_best_move(slot.P, slot.O, ex_sc, dummy_nodes);
                ls.exact_solves += 1;

                // Record exact optimal move if history is empty (e.g. seeded late-endgame fork)
                if (best_sq >= 0 && best_sq < 64) {
                    if (slot.last_sample_needs_reply && slot.last_sample_idx >= 0 &&
                        static_cast<size_t>(slot.last_sample_idx) < slot.history.size()) {
                        slot.history[static_cast<size_t>(slot.last_sample_idx)].sample.opp_reply_move =
                            static_cast<int16_t>(best_sq);
                        slot.last_sample_needs_reply = false;
                    }
                    MetaZeroSample smp{};
                    smp.P = slot.P;
                    smp.O = slot.O;
                    smp.search_disc = static_cast<float>(ex_sc);
                    smp.search_std  = 0.0f;
                    smp.root_prior_disc = static_cast<float>(ex_sc);
                    smp.surprise = 0.0f;
                    smp.pi_improved[best_sq] = 1.0f;
                    smp.best_move = static_cast<int16_t>(best_sq);
                    smp.opp_reply_move = -1;
                    smp.has_full_policy = 1;
                    smp.is_novel_fork = slot.is_novel_fork;
                    smp.ply = slot.ply;
                    smp.game_id = slot.game_id;
                    slot.history.push_back(RecordedPly{smp, slot.cur_side});
                }

                finish_game(slot, ex_sc, ls, completed_out);
                continue;
            }

            // 4. Single forced legal move (no search decision needed -> advance fast)
            if ((mv & (mv - 1ULL)) == 0ULL) {
                const uint8_t sq = static_cast<uint8_t>(ctz(mv));
                if (slot.last_sample_needs_reply && slot.last_sample_idx >= 0 &&
                    static_cast<size_t>(slot.last_sample_idx) < slot.history.size()) {
                    slot.history[static_cast<size_t>(slot.last_sample_idx)].sample.opp_reply_move =
                        static_cast<int16_t>(sq);
                    slot.last_sample_needs_reply = false;
                }
                slot.apply_action_and_advance(sq);
                continue;
            }

            // 5. Real branching move -> Playout-Cap Randomization (Full SVoI vs Fast Gumbel-SVoI)
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            slot.is_full_mode = (u01(slot.rng) < cfg_.full_search_prob);
            slot.target_sims  = slot.is_full_mode ? cfg_.full_sims : cfg_.fast_sims;
            if (slot.is_full_mode) ls.full_mode_moves += 1;
            else ls.fast_mode_moves += 1;

            if (slot.has_preserved_subtree && !slot.nodes.empty() &&
                slot.nodes[0].P == slot.P && slot.nodes[0].O == slot.O &&
                (slot.nodes[0].flags & FLAG_EXPANDED)) {
                // Zero-cost subtree reuse! Clean un-noised child priors are ready for new root mode.
                slot.has_preserved_subtree = false;
                slot.move_root_prior_disc = slot.nodes[0].value_disc;
                if (slot.nodes[0].N > 0) ls.reused_visits += static_cast<uint64_t>(slot.nodes[0].N);
                if (slot.is_full_mode) {
                    slot.apply_dirichlet_root(cfg_);
                } else {
                    slot.init_gumbel_root(cfg_);
                }
            } else {
                slot.clear_search_arena();
                (void)slot.alloc_node(slot.P, slot.O, cfg_.score_weight);
            }
            slot.state = SlotState::SEARCHING;
            return true;
        }
        return (slot.state == SlotState::SEARCHING);
    }

    void collect_for_slot(GameSlot& slot, ExactSolver& solver,
                          float* out_spatial, float* out_global, int max_batch,
                          std::atomic<int>& batch_cursor,
                          LocalStatsDelta& ls, std::vector<MetaZeroSample>& completed_out) {
        int move_guard = 0;
        while (move_guard++ < 16) {
            if (slot.state == SlotState::NEED_MOVE_START) {
                if (!prepare_slot_for_search(slot, solver, ls, completed_out)) return;
            }
            if (slot.state != SlotState::SEARCHING) return;

            // Wave 0: expand root (with instant shared cross-game D4 TT check!)
            if (!(slot.nodes[0].flags & FLAG_EXPANDED)) {
                bool root_hit = false;
                if (cfg_.use_shared_tt) {
                    ls.tt_probes += 1;
                    SharedNNCacheEntry ce;
                    int sym = 0;
                    if (shared_tt_.lookup(slot.nodes[0].P, slot.nodes[0].O, ce, sym)) {
                        ls.tt_hits += 1;
                        slot.expand_from_cache(0, ce, sym, true, cfg_);
                        root_hit = true;
                    }
                }
                if (!root_hit) {
                    const int dst_idx = batch_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (dst_idx >= max_batch) return; // super-batch full; retry next wave
                    slot.nodes[0].flags |= FLAG_QUEUED;
                    slot.unique_leaves.push_back(0);
                    slot.wave_out_indices.push_back(dst_idx);
                    slot.wave_is_root = true;
                    slot.pending_wave_sims = 0;
                    extract_features_inplace(
                        slot.nodes[0].P, slot.nodes[0].O,
                        out_spatial + static_cast<size_t>(dst_idx) * (15 * 64),
                        out_global  + static_cast<size_t>(dst_idx) * 6);
                    return;
                }
            }

            // Waves 1..N: Full-Batch Wave Packing inside slot (TT/exact/terminal back up immediately!)
            slot.path_steps.clear();
            slot.pending_nn.clear();
            slot.unique_leaves.clear();
            slot.wave_out_indices.clear();
            slot.wave_is_root = false;

            int eff_target = max_leaves_per_game_;
            if (slot.sims_done == 0 && slot.nodes[0].N <= 1) {
                eff_target = std::min(eff_target, static_cast<int>(slot.nodes[0].num_actions));
            }
            int sim_cap = slot.target_sims;
            if (!slot.is_full_mode && slot.gumbel_ready) {
                const int phase_rem = std::max(1, slot.gumbel_phase_budget - slot.gumbel_phase_done);
                eff_target = std::min(eff_target, phase_rem);
                sim_cap = std::min(slot.target_sims, slot.sims_done + phase_rem);
            }
            const int max_pending = std::max(eff_target, eff_target * 2);

            bool superbatch_full = false;
            while (slot.sims_done + static_cast<int>(slot.pending_nn.size()) < sim_cap &&
                   static_cast<int>(slot.unique_leaves.size()) < eff_target &&
                   static_cast<int>(slot.pending_nn.size()) < max_pending) {
                const int32_t p_off = static_cast<int32_t>(slot.path_steps.size());
                int32_t cur = 0;
                while ((slot.nodes[cur].flags & FLAG_EXPANDED) &&
                       !(slot.nodes[cur].flags & (FLAG_EXACT | FLAG_TERMINAL))) {
                    const int32_t ch = slot.select_child_index(cur, cfg_, ls);
                    slot.nodes[ch].in_flight += 1;
                    slot.nodes[cur].total_in_flight += 1;
                    slot.path_steps.push_back({cur, ch});
                    cur = ch;
                }
                const int32_t p_len = static_cast<int32_t>(slot.path_steps.size()) - p_off;

                TreeNode& leaf = slot.nodes[cur];
                if (leaf.flags & (FLAG_TERMINAL | FLAG_EXACT)) {
                    slot.backup_path(p_off, p_len, leaf.value_u, leaf.value_disc, cfg_);
                    slot.path_steps.resize(static_cast<size_t>(p_off));
                    slot.sims_done += 1;
                    if (!slot.is_full_mode) slot.gumbel_phase_done += 1;
                    ls.total_sims += 1;
                } else if (cfg_.exact_leaf_empties > 0 && static_cast<int>(leaf.empties) <= cfg_.exact_leaf_empties) {
                    uint64_t dummy_nodes = 0;
                    const int ex_sc = solver.solve_score(leaf.P, leaf.O, dummy_nodes);
                    ls.exact_solves += 1;
                    leaf.value_disc = static_cast<float>(ex_sc);
                    leaf.value_u = static_cast<float>(exact_disc_to_utility(ex_sc, cfg_.score_weight));
                    leaf.bound_L = leaf.value_u;
                    leaf.bound_U = leaf.value_u;
                    leaf.q_fbv   = leaf.value_u;
                    leaf.proven_outcome = disc_to_proven(ex_sc);
                    leaf.flags |= (FLAG_EXACT | FLAG_EXPANDED);
                    slot.backup_path(p_off, p_len, leaf.value_u, leaf.value_disc, cfg_);
                    slot.path_steps.resize(static_cast<size_t>(p_off));
                    slot.sims_done += 1;
                    if (!slot.is_full_mode) slot.gumbel_phase_done += 1;
                    ls.total_sims += 1;
                } else {
                    bool tc_hit = false;
                    if (cfg_.use_shared_tt && !(leaf.flags & FLAG_QUEUED)) {
                        ls.tt_probes += 1;
                        SharedNNCacheEntry ce;
                        int sym = 0;
                        if (shared_tt_.lookup(leaf.P, leaf.O, ce, sym)) {
                            ls.tt_hits += 1;
                            slot.expand_from_cache(cur, ce, sym, false, cfg_);
                            slot.backup_path(p_off, p_len, slot.nodes[cur].value_u,
                                             slot.nodes[cur].value_disc, cfg_);
                            slot.path_steps.resize(static_cast<size_t>(p_off));
                            slot.sims_done += 1;
                            if (!slot.is_full_mode) slot.gumbel_phase_done += 1;
                            ls.total_sims += 1;
                            tc_hit = true;
                        }
                    }
                    if (!tc_hit) {
                        if (!(leaf.flags & FLAG_QUEUED)) {
                            const int dst_idx = batch_cursor.fetch_add(1, std::memory_order_relaxed);
                            if (dst_idx >= max_batch) {
                                // Super-batch saturated; roll back this descent cleanly!
                                slot.undo_path_virtual_loss(p_off, p_len);
                                superbatch_full = true;
                                break;
                            }
                            leaf.flags |= FLAG_QUEUED;
                            slot.unique_leaves.push_back(cur);
                            slot.wave_out_indices.push_back(dst_idx);
                            extract_features_inplace(
                                leaf.P, leaf.O,
                                out_spatial + static_cast<size_t>(dst_idx) * (15 * 64),
                                out_global  + static_cast<size_t>(dst_idx) * 6);
                        }
                        slot.pending_nn.push_back({p_off, p_len, cur});
                    }
                }
            }

            if (!slot.unique_leaves.empty()) {
                slot.pending_wave_sims = static_cast<int>(slot.pending_nn.size());
                return;
            }
            if (superbatch_full) return;

            // Advance Gumbel halving phase if phase completed via TT/exact hits
            if (!slot.is_full_mode && slot.gumbel_ready) {
                slot.maybe_advance_gumbel_phase(cfg_);
            }

            // Check VoI early stop or move completion!
            bool done_move = (slot.sims_done >= slot.target_sims);
            if (!done_move && slot.is_full_mode && cfg_.voi_stop_thresh > 0.0f &&
                slot.sims_done >= std::min(slot.target_sims, 64)) {
                if (slot.compute_root_top2_voi(cfg_) < cfg_.voi_stop_thresh) {
                    done_move = true;
                    ls.voi_early_stops += 1;
                }
            }
            if (done_move) {
                slot.finalize_searched_move(cfg_);
                // Loop immediately to start next ply of this game!
                continue;
            }
            // Otherwise continue Gumbel next phase cleanly
        }
    }

    void apply_for_slot(GameSlot& slot, const float* packed_M_69, ExactSolver& solver,
                        LocalStatsDelta& ls, std::vector<MetaZeroSample>& completed_out) {
        const size_t n_u = slot.unique_leaves.size();
        for (size_t i = 0; i < n_u; ++i) {
            const int32_t nidx = slot.unique_leaves[i];
            const int32_t row_idx = slot.wave_out_indices[i];
            const float* row = packed_M_69 + static_cast<size_t>(row_idx) * 69;
            slot.nodes[nidx].flags &= static_cast<uint8_t>(~FLAG_QUEUED);
            const bool is_root = (slot.wave_is_root && nidx == 0);
            slot.expand_from_nn(nidx, row[0], row + 1, row + 4, is_root, cfg_,
                                cfg_.use_shared_tt ? &shared_tt_ : nullptr);
        }

        if (slot.wave_is_root) {
            slot.wave_is_root = false;
        } else {
            for (const auto& pp : slot.pending_nn) {
                const TreeNode& leaf = slot.nodes[pp.leaf_idx];
                slot.backup_path(pp.path_offset, pp.path_len, leaf.value_u, leaf.value_disc, cfg_);
            }
            slot.sims_done += slot.pending_wave_sims;
            if (!slot.is_full_mode) {
                slot.gumbel_phase_done += slot.pending_wave_sims;
                slot.maybe_advance_gumbel_phase(cfg_);
            }
            ls.total_sims += static_cast<uint64_t>(slot.pending_wave_sims);
            slot.pending_wave_sims = 0;
        }

        slot.unique_leaves.clear();
        slot.wave_out_indices.clear();
        slot.pending_nn.clear();

        bool done_move = (slot.sims_done >= slot.target_sims);
        if (!done_move && slot.is_full_mode && cfg_.voi_stop_thresh > 0.0f &&
            slot.sims_done >= std::min(slot.target_sims, 64)) {
            if (slot.compute_root_top2_voi(cfg_) < cfg_.voi_stop_thresh) {
                done_move = true;
                ls.voi_early_stops += 1;
            }
        }
        if (done_move) {
            slot.finalize_searched_move(cfg_);
            // Immediately resolve trailing forced-pass / terminal / exact-endgame
            (void)prepare_slot_for_search(slot, solver, ls, completed_out);
        }
    }

    void merge_worker_outputs(const std::vector<LocalStatsDelta>& thr_stats,
                              const std::vector<std::vector<MetaZeroSample>>& thr_completed) {
        for (const auto& ls : thr_stats) {
            stats_games_completed_ += ls.games_completed;
            stats_samples_emitted_ += ls.samples_emitted;
            stats_tt_hits_         += ls.tt_hits;
            stats_tt_probes_       += ls.tt_probes;
            stats_exact_solves_    += ls.exact_solves;
            stats_total_sims_      += ls.total_sims;
            stats_pruned_edges_    += ls.pruned_edges;
            stats_reused_visits_   += ls.reused_visits;
            stats_full_mode_moves_ += ls.full_mode_moves;
            stats_fast_mode_moves_ += ls.fast_mode_moves;
            stats_voi_early_stops_ += ls.voi_early_stops;
        }
        bool any_samples = false;
        for (const auto& v : thr_completed) {
            if (!v.empty()) { any_samples = true; break; }
        }
        if (any_samples) {
            std::lock_guard<std::mutex> lk(completed_mtx_);
            for (const auto& v : thr_completed) {
                for (const auto& s : v) completed_queue_.push_back(s);
            }
        }
    }

    int num_games_ = 32;
    int max_leaves_per_game_ = 16;
    PoolConfig cfg_;
    PersistentWorkerPool workers_;
    SharedD4NNCache shared_tt_;
    std::vector<GameSlot> slots_;

    uint64_t base_seed_ = 20261229ULL;
    std::atomic<int32_t> next_game_id_{1};
    int last_wave_M_ = 0;

    std::mutex completed_mtx_;
    std::deque<MetaZeroSample> completed_queue_;

    uint64_t stats_games_completed_ = 0;
    uint64_t stats_samples_emitted_ = 0;
    uint64_t stats_tt_hits_         = 0;
    uint64_t stats_tt_probes_       = 0;
    uint64_t stats_gpu_waves_       = 0;
    uint64_t stats_exact_solves_    = 0;
    uint64_t stats_total_sims_      = 0;
    uint64_t stats_pruned_edges_    = 0;
    uint64_t stats_reused_visits_   = 0;
    uint64_t stats_full_mode_moves_ = 0;
    uint64_t stats_fast_mode_moves_ = 0;
    uint64_t stats_voi_early_stops_ = 0;
};

} // namespace metazero

// ----------------------------------------------------------------------------
// 9. Clean C ABI Exports
// ----------------------------------------------------------------------------

POOL_EXPORT int pool_sample_struct_size() {
    return static_cast<int>(sizeof(metazero::MetaZeroSample));
}

POOL_EXPORT void* pool_create(int num_games, int num_threads, int max_leaves_per_game, uint64_t seed) {
    return static_cast<void*>(new metazero::SelfPlayPool(num_games, num_threads, max_leaves_per_game, seed));
}

POOL_EXPORT void pool_destroy(void* handle) {
    delete static_cast<metazero::SelfPlayPool*>(handle);
}

POOL_EXPORT void pool_configure(
    void* handle,
    float full_search_prob,
    int   full_sims,
    int   fast_sims,
    int   gumbel_top_k,
    int   exact_endgame_empties,
    int   exact_leaf_empties,
    float c_puct,
    float fpu_reduction,
    float score_weight,
    float virtual_loss,
    float dirichlet_alpha,
    float dirichlet_eps,
    float f_bv_beta,
    float voi_weight,
    float voi_stop_thresh,
    float forced_playout_k,
    float temp_high,
    int   temp_drop_ply,
    int   use_shared_tt,
    int   auto_reset
) {
    if (!handle) return;
    metazero::PoolConfig cfg;
    cfg.full_search_prob      = full_search_prob;
    cfg.full_sims             = full_sims;
    cfg.fast_sims             = fast_sims;
    cfg.gumbel_top_k          = gumbel_top_k;
    cfg.exact_endgame_empties = exact_endgame_empties;
    cfg.exact_leaf_empties    = exact_leaf_empties;
    cfg.c_puct                = c_puct;
    cfg.fpu_reduction         = fpu_reduction;
    cfg.score_weight          = score_weight;
    cfg.virtual_loss          = virtual_loss;
    cfg.dirichlet_alpha       = dirichlet_alpha;
    cfg.dirichlet_eps         = dirichlet_eps;
    cfg.f_bv_beta             = f_bv_beta;
    cfg.voi_weight            = voi_weight;
    cfg.voi_stop_thresh       = voi_stop_thresh;
    cfg.forced_playout_k      = forced_playout_k;
    cfg.temp_high             = temp_high;
    cfg.temp_drop_ply         = temp_drop_ply;
    cfg.use_shared_tt         = (use_shared_tt != 0);
    cfg.auto_reset            = (auto_reset != 0);
    static_cast<metazero::SelfPlayPool*>(handle)->configure(cfg);
}

POOL_EXPORT int pool_reset_game(
    void* handle, int slot, uint64_t P, uint64_t O, int32_t game_id, uint8_t is_novel_fork
) {
    if (!handle) return -1;
    return static_cast<metazero::SelfPlayPool*>(handle)->reset_game(slot, P, O, game_id, is_novel_fork);
}

POOL_EXPORT void pool_clear_tt(void* handle) {
    if (!handle) return;
    static_cast<metazero::SelfPlayPool*>(handle)->clear_tt();
}

POOL_EXPORT int pool_step_collect(
    void* handle, float* out_spatial_M_15_64, float* out_global_M_6, int max_batch
) {
    if (!handle) return 0;
    return static_cast<metazero::SelfPlayPool*>(handle)->step_collect(
        out_spatial_M_15_64, out_global_M_6, max_batch);
}

POOL_EXPORT int pool_step_apply(void* handle, const float* in_packed_M_69, int M) {
    if (!handle) return -1;
    return static_cast<metazero::SelfPlayPool*>(handle)->step_apply(in_packed_M_69, M);
}

POOL_EXPORT int pool_pop_completed_samples(
    void* handle, metazero::MetaZeroSample* out_samples, int max_samples
) {
    if (!handle) return 0;
    return static_cast<metazero::SelfPlayPool*>(handle)->pop_completed_samples(out_samples, max_samples);
}

POOL_EXPORT int pool_pending_samples_count(void* handle) {
    if (!handle) return 0;
    return static_cast<metazero::SelfPlayPool*>(handle)->pending_samples_count();
}

POOL_EXPORT int pool_get_finished_slots(void* handle, int* out_slots, int max_slots) {
    if (!handle) return 0;
    return static_cast<metazero::SelfPlayPool*>(handle)->get_finished_slots(out_slots, max_slots);
}

POOL_EXPORT int pool_collect_superbatch(
    void* handle, float* out_spatial_M_15_64, float* out_global_M_6, int max_batch
) {
    return pool_step_collect(handle, out_spatial_M_15_64, out_global_M_6, max_batch);
}

POOL_EXPORT void pool_get_stats(void* handle, uint64_t* out_stats_8) {
    if (!handle) return;
    static_cast<metazero::SelfPlayPool*>(handle)->get_stats(out_stats_8);
}

POOL_EXPORT void pool_get_extra_stats(void* handle, uint64_t* out_extra_4) {
    if (!handle) return;
    static_cast<metazero::SelfPlayPool*>(handle)->get_extra_stats(out_extra_4);
}
