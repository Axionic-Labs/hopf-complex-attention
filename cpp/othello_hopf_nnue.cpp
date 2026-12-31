// Championship Clean-Room C++20 / AVX2 / BMI2 Hopf-NNUE (`HOPFNNU1`) Engine
//
// Division 2 — Engine & GPU Systems Architect
// Bit-exact 0-integer-error implementation of `docs/HOPF_NNUE_THEORY_SPEC.md`:
//   1. Bit-exact `HOPFNNU1` binary loader with IEEE 802.3 CRC32 verification.
//   2. O(flips) AVX2 incremental `int16` spinor accumulator (`AccState`) in absolute (B, W)
//      coordinates with lazy TT-bypass evaluation and exact 0-diff vs from-scratch.
//   3. AVX2 Hopf Complex-Phase Quadrature (`_mm256_mulhi_epi16(u<<4, v<<4)` == `(u*v)>>8`)
//      + 8 exact global boundary-value observables (`chi_bc` SWAR+Kogge-Stone stability,
//      mobility, potential mobility, disc diff, beta_0 parity) + 104->32->1 stage MLP
//      + 42-instance stage antisymmetric linear residual.
//   4. Iterative Deepening PVS + Multi-ProbCut (MPC) + LMR + Lockless 4-Way Bucket TT
//      + Built-In Exact Endgame Solver (1..6e unrolled + ETC + stability + parity + YBWC)
//      + Dedicated Zero-Window WDL Endgame Solver + Lazy SMP (1..16 threads).

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define HOPF_EXPORT extern "C" __declspec(dllexport)
#else
#define HOPF_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace hopf_nnue {

// ---------------------------------------------------------------------------
// 1. Canonical HOPFNNU1 Constants & Aligned Storage
// ---------------------------------------------------------------------------

constexpr char     MAGIC[8]          = {'H', 'O', 'P', 'F', 'N', 'N', 'U', '1'};
constexpr uint32_t FORMAT_VERSION    = 1;
constexpr size_t   HEADER_SIZE       = 64;
constexpr int      NUM_STAGES        = 15;
constexpr int      NUM_FAMILIES      = 10;
constexpr int      NUM_INSTANCES     = 42;
constexpr int      MAX_PAT_LEN       = 10;
constexpr int      MAX_SQ_INC        = 8;
constexpr int      ACC_HALF_DIM      = 32;
constexpr int      ACC_DIM           = 64;
constexpr int      GLOBAL_DIM        = 8;
constexpr int      MLP_IN_DIM        = 104;
constexpr int      HIDDEN_DIM        = 32;
constexpr uint32_t TOTAL_STATES      = 114696;
constexpr int      SCORE_SCALE       = 256;
constexpr int      ACC_SCALE         = 128;
constexpr int      W1_SCALE          = 128;
constexpr int      W2_SCALE          = 256;
constexpr int32_t  SCORE_CLAMP_Q8    = 16384; // +-64.0 discs in Q8
constexpr int32_t  INF_Q8            = 30000;
constexpr int      MAX_PLY           = 64;
constexpr int      MAX_MOVES         = 36;
constexpr int      MAX_THREADS       = 16;
constexpr int      MAX_MPC_DEPTH     = 32;
constexpr int      MAX_MPC_PER_DEPTH = 4;

constexpr uint64_t FILE_A        = 0x0101010101010101ULL;
constexpr uint64_t FILE_H        = 0x8080808080808080ULL;
constexpr uint64_t NOT_A         = ~FILE_A;
constexpr uint64_t NOT_H         = ~FILE_H;
constexpr uint64_t INNER_COLS    = 0x7E7E7E7E7E7E7E7EULL;
constexpr uint64_t INNER_ROWS    = 0x00FFFFFFFFFFFF00ULL;
constexpr uint64_t RANK_1        = 0x00000000000000FFULL;
constexpr uint64_t RANK_8        = 0xFF00000000000000ULL;
constexpr uint64_t EDGE_MASK     = FILE_A | FILE_H | RANK_1 | RANK_8;
constexpr uint64_t CORNER_MASK   = 0x8100000000000081ULL;
constexpr uint64_t X_SQUARE_MASK = 0x0042000000004200ULL;
constexpr uint64_t C_SQUARE_MASK = 0x4281000000008142ULL;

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

template <typename T, size_t Align = 64>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count) { allocate(count); }
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        reset();
        if (count == 0) return;
        const size_t bytes = count * sizeof(T);
        void* p = ::operator new(bytes, std::align_val_t{Align});
        std::memset(p, 0, bytes);
        ptr_ = static_cast<T*>(p);
        size_ = count;
    }

    void reset() noexcept {
        if (ptr_) {
            ::operator delete(ptr_, std::align_val_t{Align});
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }

private:
    T* ptr_ = nullptr;
    size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// 2. Bitboard Primitives (Exact Parity with `cpp/othello_core.cpp`)
// ---------------------------------------------------------------------------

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

inline uint64_t adj8_mask(uint64_t x) noexcept {
    return shift_e(x) | shift_w(x) | shift_s(x) | shift_n(x) |
           shift_se(x) | shift_nw(x) | shift_sw(x) | shift_ne(x);
}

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
    __m256i no_cap_l = _mm256_cmpeq_epi64(cap_l, vZero);
    fl = _mm256_andnot_si256(no_cap_l, fl);

    __m256i fr = _mm256_and_si256(mO, _mm256_srlv_epi64(vM, s1));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO, _mm256_srlv_epi64(fr, s1)));
    __m256i mO2r = _mm256_and_si256(mO, _mm256_srlv_epi64(mO, s1));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO2r, _mm256_srlv_epi64(fr, s2)));
    fr = _mm256_or_si256(fr, _mm256_and_si256(mO2r, _mm256_srlv_epi64(fr, s2)));
    __m256i cap_r = _mm256_and_si256(_mm256_srlv_epi64(fr, s1), vP);
    __m256i no_cap_r = _mm256_cmpeq_epi64(cap_r, vZero);
    fr = _mm256_andnot_si256(no_cap_r, fr);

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

inline int terminal_score(uint64_t P, uint64_t O) noexcept {
    const int p = popcnt(P);
    const int o = popcnt(O);
    const int e = 64 - p - o;
    if (p > o) return p - o + e;
    if (p < o) return p - o - e;
    return 0;
}

inline int terminal_wdl(uint64_t P, uint64_t O) noexcept {
    const int p = popcnt(P);
    const int o = popcnt(O);
    return (p > o) ? 1 : ((p < o) ? -1 : 0);
}

// Branchless SWAR + 3-step Kogge-Stone + exact Dirichlet boundary stability (`chi_bc`)
inline void compute_stable_both(uint64_t P, uint64_t O, uint64_t occ,
                                uint64_t& out_sp, uint64_t& out_so) noexcept {
    if (!P && !O) { out_sp = 0ULL; out_so = 0ULL; return; }

    uint64_t full_h = occ;
    full_h &= full_h >> 4;
    full_h &= full_h >> 2;
    full_h &= full_h >> 1;
    full_h &= 0x0101010101010101ULL;
    full_h *= 0xFFULL;

    uint64_t full_v = occ;
    full_v &= full_v >> 32;
    full_v &= full_v >> 16;
    full_v &= full_v >> 8;
    full_v &= 0x00000000000000FFULL;
    full_v *= 0x0101010101010101ULL;

    const uint64_t empty = ~occ;
    uint64_t e9 = empty;
    e9 |= ((e9 & NOT_H) << 9) | ((e9 & NOT_A) >> 9);
    e9 |= ((e9 & 0x00003F3F3F3F3F3FULL) << 18) | ((e9 & 0xFCFCFCFCFCFC0000ULL) >> 18);
    e9 |= ((e9 & 0x000000000F0F0F0FULL) << 36) | ((e9 & 0xF0F0F0F000000000ULL) >> 36);
    const uint64_t full_d1 = ~e9;

    uint64_t e7 = empty;
    e7 |= ((e7 & NOT_A) << 7) | ((e7 & NOT_H) >> 7);
    e7 |= ((e7 & 0x0000FCFCFCFCFCFCULL) << 14) | ((e7 & 0x3F3F3F3F3F3F0000ULL) >> 14);
    e7 |= ((e7 & 0x00000000F0F0F0F0ULL) << 28) | ((e7 & 0x0F0F0F0F00000000ULL) >> 28);
    const uint64_t full_d2 = ~e7;

    const uint64_t base_h   = full_h  | FILE_A | FILE_H;
    const uint64_t base_v   = full_v  | RANK_1 | RANK_8;
    const uint64_t base_d1  = full_d1 | EDGE_MASK;
    const uint64_t base_d2  = full_d2 | EDGE_MASK;
    const uint64_t base_all = base_h & base_v & base_d1 & base_d2;

    auto propagate = [&](uint64_t C) noexcept -> uint64_t {
        if (!C) return 0ULL;
        uint64_t stable = C & base_all;
        if (!stable) return 0ULL;
        while (true) {
            const uint64_t safe_h  = base_h  | shift_e(stable)  | shift_w(stable);
            const uint64_t safe_v  = base_v  | shift_s(stable)  | shift_n(stable);
            const uint64_t safe_d1 = base_d1 | shift_se(stable) | shift_nw(stable);
            const uint64_t safe_d2 = base_d2 | shift_sw(stable) | shift_ne(stable);
            const uint64_t next = stable | (C & safe_h & safe_v & safe_d1 & safe_d2);
            if (next == stable) break;
            stable = next;
        }
        return stable;
    };

    out_sp = propagate(P);
    out_so = propagate(O);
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
            const uint64_t next = (comp | shift_e(comp) | shift_w(comp) | shift_s(comp) | shift_n(comp)) & rem;
            if (next == comp) break;
            comp = next;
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

// ---------------------------------------------------------------------------
// 3. Canonical 42-Instance Pattern Geometry & Square Incidence Tables
// ---------------------------------------------------------------------------

struct SqIncidence {
    uint8_t  count = 0;
    uint8_t  inst[MAX_SQ_INC]{};
    uint16_t pow3[MAX_SQ_INC]{};
};

struct StaticTables {
    std::array<uint64_t, 64> adj4{};
    std::array<uint64_t, 64> adj8{};
    std::array<uint8_t, 64>  sq_quad{};
    std::array<std::array<uint8_t, 64>, 8> d4_map{};

    std::array<uint32_t, NUM_INSTANCES> inst_offset{};
    std::array<uint8_t, NUM_INSTANCES>  inst_len{};
    std::array<std::array<uint8_t, MAX_PAT_LEN>, NUM_INSTANCES>  inst_squares{};
    std::array<std::array<uint16_t, MAX_PAT_LEN>, NUM_INSTANCES> inst_pow3{};
    std::array<SqIncidence, 64> sq_inc{};

    StaticTables() {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int sq = r * 8 + c;
                uint64_t n4 = 0ULL;
                if (c > 0) n4 |= (1ULL << (sq - 1));
                if (c < 7) n4 |= (1ULL << (sq + 1));
                if (r > 0) n4 |= (1ULL << (sq - 8));
                if (r < 7) n4 |= (1ULL << (sq + 8));
                adj4[sq] = n4;

                uint64_t n8 = n4;
                if (r > 0 && c > 0) n8 |= (1ULL << (sq - 9));
                if (r > 0 && c < 7) n8 |= (1ULL << (sq - 7));
                if (r < 7 && c > 0) n8 |= (1ULL << (sq + 7));
                if (r < 7 && c < 7) n8 |= (1ULL << (sq + 9));
                adj8[sq] = n8;
                sq_quad[sq] = static_cast<uint8_t>(((r >> 2) << 1) | (c >> 2));

                const int coords[8][2] = {
                    {r, c},
                    {c, 7 - r},
                    {7 - r, 7 - c},
                    {7 - c, r},
                    {r, 7 - c},
                    {7 - c, 7 - r},
                    {7 - r, c},
                    {c, r},
                };
                for (int s = 0; s < 8; ++s) {
                    d4_map[s][sq] = static_cast<uint8_t>(coords[s][0] * 8 + coords[s][1]);
                }
            }
        }

        struct FamDef {
            int len;
            int n_syms;
            uint8_t syms[8];
            uint8_t base_sq[10];
        };

        // Exact 10 canonical D4-orbit families F0..F9 from docs/HOPF_NNUE_THEORY_SPEC.md
        const FamDef fams[NUM_FAMILIES] = {
            // F0_edge2x (L=10, off=0)
            {10, 4, {0,1,2,3,0,0,0,0}, {0,1,2,3,4,5,6,7,9,14}},
            // F1_corner2x4 (L=8, off=59049)
            {8,  8, {0,1,2,3,4,5,6,7}, {0,1,2,3,8,9,10,11,0,0}},
            // F2_corner3x3 (L=9, off=65610)
            {9,  4, {0,1,2,3,0,0,0,0}, {0,1,2,8,9,10,16,17,18,0}},
            // F3_row2 (L=8, off=85293)
            {8,  4, {0,1,2,3,0,0,0,0}, {8,9,10,11,12,13,14,15,0,0}},
            // F4_row3 (L=8, off=91854)
            {8,  4, {0,1,2,3,0,0,0,0}, {16,17,18,19,20,21,22,23,0,0}},
            // F5_row4 (L=8, off=98415)
            {8,  4, {0,1,2,3,0,0,0,0}, {24,25,26,27,28,29,30,31,0,0}},
            // F6_diag8 (L=8, off=104976)
            {8,  2, {0,1,0,0,0,0,0,0}, {0,9,18,27,36,45,54,63,0,0}},
            // F7_diag7 (L=7, off=111537)
            {7,  4, {0,1,2,3,0,0,0,0}, {1,10,19,28,37,46,55,0,0,0}},
            // F8_diag6 (L=6, off=113724)
            {6,  4, {0,1,2,3,0,0,0,0}, {2,11,20,29,38,47,0,0,0,0}},
            // F9_diag5 (L=5, off=114453)
            {5,  4, {0,1,2,3,0,0,0,0}, {3,12,21,30,39,0,0,0,0,0}},
        };

        uint32_t pow3_tbl[11];
        pow3_tbl[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_tbl[i] = pow3_tbl[i - 1] * 3U;

        uint32_t offset = 0;
        int inst_idx = 0;
        for (int f = 0; f < NUM_FAMILIES; ++f) {
            const int L = fams[f].len;
            for (int si = 0; si < fams[f].n_syms; ++si) {
                const int sym = fams[f].syms[si];
                inst_offset[inst_idx] = offset;
                inst_len[inst_idx] = static_cast<uint8_t>(L);
                for (int k = 0; k < L; ++k) {
                    const uint8_t tsq = d4_map[sym][fams[f].base_sq[k]];
                    const uint16_t p3 = static_cast<uint16_t>(pow3_tbl[k]);
                    inst_squares[inst_idx][k] = tsq;
                    inst_pow3[inst_idx][k] = p3;
                    SqIncidence& inc = sq_inc[tsq];
                    const uint8_t pos = inc.count++;
                    inc.inst[pos] = static_cast<uint8_t>(inst_idx);
                    inc.pow3[pos] = p3;
                }
                ++inst_idx;
            }
            offset += pow3_tbl[L];
        }
    }
};

inline const StaticTables& tables() noexcept {
    static const StaticTables t;
    return t;
}

// ---------------------------------------------------------------------------
// 4. Bit-Exact HOPFNNU1 Network Weights, CRC32 & MPC Table
// ---------------------------------------------------------------------------

struct MpcEntry {
    uint8_t d_shallow = 0;
    uint8_t d_deep    = 0;
    uint8_t stage     = 0;
    uint8_t reserved  = 0;
    float   a         = 1.0f;
    float   b         = 0.0f;
    float   sigma     = 0.0f;
};
static_assert(sizeof(MpcEntry) == 16, "MpcEntry must be 16 bytes");

struct MpcBucket {
    int count = 0;
    MpcEntry entries[MAX_MPC_PER_DEPTH]{};
};

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    static const auto crc_tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc = crc_tbl[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

template <typename T>
inline T read_le(const uint8_t* p) noexcept {
    T val{};
    std::memcpy(&val, p, sizeof(T));
    return val;
}

struct HopfNNUEWeights {
    alignas(64) int16_t acc_bias[ACC_DIM]{}; // [0..31]=acc_bias, [32..63]=acc_bias (duplicated for fast init!)
    AlignedBuffer<int16_t, 64> E;            // [114696 * 64]
    AlignedBuffer<int16_t, 64> L;            // [15 * 114696]
    alignas(64) int16_t W1_pair[NUM_STAGES][MLP_IN_DIM / 2][HIDDEN_DIM * 2]{}; // Column-pair AVX2 layout (zero spills!)
    alignas(64) int16_t W1_raw[NUM_STAGES][HIDDEN_DIM][MLP_IN_DIM]{};          // Scalar fallback copy
    alignas(64) int32_t b1[NUM_STAGES][HIDDEN_DIM]{};
    alignas(64) int16_t W2[NUM_STAGES][HIDDEN_DIM]{};
    alignas(64) int16_t W2_perm[NUM_STAGES][HIDDEN_DIM]{}; // Pre-permuted for _mm256_packs_epi32 lane order!
    alignas(64) int32_t b2[NUM_STAGES]{};

    uint32_t flags = 0;
    std::vector<MpcEntry> mpc_all;
    MpcBucket mpc_lookup[NUM_STAGES][MAX_MPC_DEPTH]{};

    bool load_file(const char* path) {
        if (!path) return false;
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) return false;
        const std::streamoff sz_off = ifs.tellg();
        if (sz_off < static_cast<std::streamoff>(HEADER_SIZE)) return false;
        const size_t file_size = static_cast<size_t>(sz_off);
        ifs.seekg(0, std::ios::beg);

        std::vector<uint8_t> buf(file_size);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_size))) {
            return false;
        }

        const uint8_t* p = buf.data();
        if (std::memcmp(p, MAGIC, 8) != 0) return false;
        const uint32_t version       = read_le<uint32_t>(p + 8);
        const uint16_t num_stages    = read_le<uint16_t>(p + 12);
        const uint16_t num_families  = read_le<uint16_t>(p + 14);
        const uint16_t num_instances = read_le<uint16_t>(p + 16);
        const uint16_t acc_half_dim  = read_le<uint16_t>(p + 18);
        const uint16_t hidden_dim    = read_le<uint16_t>(p + 20);
        const uint16_t global_dim    = read_le<uint16_t>(p + 22);
        const uint16_t score_scale   = read_le<uint16_t>(p + 24);
        const uint16_t acc_scale     = read_le<uint16_t>(p + 26);
        const uint16_t w1_scale      = read_le<uint16_t>(p + 28);
        const uint16_t w2_scale      = read_le<uint16_t>(p + 30);
        const uint32_t total_states  = read_le<uint32_t>(p + 32);
        const uint32_t hdr_flags     = read_le<uint32_t>(p + 36);
        const uint32_t mpc_count     = read_le<uint32_t>(p + 40);
        const uint32_t expected_crc  = read_le<uint32_t>(p + 44);

        if (version != FORMAT_VERSION ||
            num_stages != NUM_STAGES ||
            num_families != NUM_FAMILIES ||
            num_instances != NUM_INSTANCES ||
            acc_half_dim != ACC_HALF_DIM ||
            hidden_dim != HIDDEN_DIM ||
            global_dim != GLOBAL_DIM ||
            score_scale != SCORE_SCALE ||
            acc_scale != ACC_SCALE ||
            w1_scale != W1_SCALE ||
            w2_scale != W2_SCALE ||
            total_states != TOTAL_STATES) {
            return false;
        }

        constexpr size_t FIXED_PAYLOAD_BYTES =
            static_cast<size_t>(ACC_HALF_DIM) * 2ULL +
            static_cast<size_t>(TOTAL_STATES) * ACC_DIM * 2ULL +
            static_cast<size_t>(NUM_STAGES) * TOTAL_STATES * 2ULL +
            static_cast<size_t>(NUM_STAGES) * HIDDEN_DIM * MLP_IN_DIM * 2ULL +
            static_cast<size_t>(NUM_STAGES) * HIDDEN_DIM * 4ULL +
            static_cast<size_t>(NUM_STAGES) * HIDDEN_DIM * 2ULL +
            static_cast<size_t>(NUM_STAGES) * 4ULL +
            4ULL;

        const size_t expected_size = HEADER_SIZE + FIXED_PAYLOAD_BYTES +
                                     static_cast<size_t>(mpc_count) * sizeof(MpcEntry);
        if (file_size != expected_size) return false;

        const uint32_t actual_crc = crc32_ieee(p + HEADER_SIZE, file_size - HEADER_SIZE);
        if (actual_crc != expected_crc) return false;

        flags = hdr_flags;
        size_t off = HEADER_SIZE;

        // acc_bias [32] duplicated into [0..31] and [32..63]
        std::memcpy(acc_bias, p + off, ACC_HALF_DIM * sizeof(int16_t));
        std::memcpy(acc_bias + ACC_HALF_DIM, acc_bias, ACC_HALF_DIM * sizeof(int16_t));
        off += ACC_HALF_DIM * sizeof(int16_t);

        // E [114696, 64]
        const size_t e_elems = static_cast<size_t>(TOTAL_STATES) * ACC_DIM;
        E.allocate(e_elems);
        std::memcpy(E.data(), p + off, e_elems * sizeof(int16_t));
        off += e_elems * sizeof(int16_t);

        // L [15, 114696]
        const size_t l_elems = static_cast<size_t>(NUM_STAGES) * TOTAL_STATES;
        L.allocate(l_elems);
        std::memcpy(L.data(), p + off, l_elems * sizeof(int16_t));
        off += l_elems * sizeof(int16_t);

        // W1 [15, 32, 104] -> store W1_raw + transposed column-pair W1_pair [15][52][64]
        std::memset(W1_raw, 0, sizeof(W1_raw));
        std::memset(W1_pair, 0, sizeof(W1_pair));
        for (int s = 0; s < NUM_STAGES; ++s) {
            for (int h = 0; h < HIDDEN_DIM; ++h) {
                std::memcpy(W1_raw[s][h], p + off, MLP_IN_DIM * sizeof(int16_t));
                off += MLP_IN_DIM * sizeof(int16_t);
            }
            for (int pr = 0; pr < MLP_IN_DIM / 2; ++pr) {
                for (int g = 0; g < 4; ++g) {
                    for (int lane = 0; lane < 8; ++lane) {
                        const int h = g * 8 + lane;
                        W1_pair[s][pr][g * 16 + lane * 2 + 0] = W1_raw[s][h][2 * pr + 0];
                        W1_pair[s][pr][g * 16 + lane * 2 + 1] = W1_raw[s][h][2 * pr + 1];
                    }
                }
            }
        }

        // b1 [15, 32]
        std::memcpy(b1, p + off, sizeof(b1));
        off += sizeof(b1);

        // W2 [15, 32] + lane-permuted W2_perm matching _mm256_packs_epi32(a0, a1) / (a2, a3)
        std::memcpy(W2, p + off, sizeof(W2));
        off += sizeof(W2);
        static constexpr int W2_PACK_PERM[HIDDEN_DIM] = {
             0,  1,  2,  3,  8,  9, 10, 11,  4,  5,  6,  7, 12, 13, 14, 15,
            16, 17, 18, 19, 24, 25, 26, 27, 20, 21, 22, 23, 28, 29, 30, 31
        };
        for (int s = 0; s < NUM_STAGES; ++s) {
            for (int h = 0; h < HIDDEN_DIM; ++h) {
                W2_perm[s][h] = W2[s][W2_PACK_PERM[h]];
            }
        }

        // b2 [15]
        std::memcpy(b2, p + off, sizeof(b2));
        off += sizeof(b2);

        // 4-byte alignment padding
        off += 4;

        // MPC table
        mpc_all.clear();
        mpc_all.resize(mpc_count);
        for (int s = 0; s < NUM_STAGES; ++s) {
            for (int d = 0; d < MAX_MPC_DEPTH; ++d) {
                mpc_lookup[s][d].count = 0;
            }
        }
        for (uint32_t i = 0; i < mpc_count; ++i) {
            MpcEntry e{};
            std::memcpy(&e, p + off, sizeof(MpcEntry));
            off += sizeof(MpcEntry);
            mpc_all[i] = e;
            if (e.stage < NUM_STAGES && e.d_deep < MAX_MPC_DEPTH && e.d_shallow < e.d_deep &&
                e.a > 0.1f && e.sigma > 0.0f && std::isfinite(e.a) &&
                std::isfinite(e.b) && std::isfinite(e.sigma)) {
                MpcBucket& bk = mpc_lookup[e.stage][e.d_deep];
                if (bk.count < MAX_MPC_PER_DEPTH) {
                    bk.entries[bk.count++] = e;
                }
            }
        }
        // Augment MPC table:
        //  (1) Synthesize d_deep=2 (d_shallow=0) static ProbCut from d_deep=3 (1->3)
        //  (2) Interpolate any missing d_deep in [3..MAX_MPC_DEPTH-1] (e.g. odd 15,17,19,21!)
        //  (3) Add a fast Stage-1 shallow pre-cut for d_deep >= 6 using conservative Gaussian
        //      variance composition sigma_fast = hypot(sigma_lo, sigma_hi) so deep cutoffs
        //      prune in 10-50x fewer probe nodes!
        for (int s = 0; s < NUM_STAGES; ++s) {
            auto push_unique = [&](int d_deep, MpcEntry cand) {
                if (d_deep < 2 || d_deep >= MAX_MPC_DEPTH) return;
                if (cand.d_shallow >= d_deep || cand.a <= 0.1f || cand.sigma <= 0.0f) return;
                MpcBucket& bk = mpc_lookup[s][d_deep];
                for (int k = 0; k < bk.count; ++k) {
                    if (bk.entries[k].d_shallow == cand.d_shallow) return;
                }
                if (bk.count < MAX_MPC_PER_DEPTH) {
                    bk.entries[bk.count++] = cand;
                }
            };

            // (1) Fill missing d_deep in [3..MAX_MPC_DEPTH-1] by smooth interpolation/extrapolation
            for (int d = 3; d < MAX_MPC_DEPTH; ++d) {
                if (mpc_lookup[s][d].count > 0) continue;
                int d_lo = -1, d_hi = -1;
                for (int k = d - 1; k >= 3; --k) {
                    if (mpc_lookup[s][k].count > 0) { d_lo = k; break; }
                }
                for (int k = d + 1; k < MAX_MPC_DEPTH; ++k) {
                    if (mpc_lookup[s][k].count > 0) { d_hi = k; break; }
                }
                if (d_lo >= 3 && d_hi > d) {
                    const MpcEntry& lo = mpc_lookup[s][d_lo].entries[0];
                    const MpcEntry& hi = mpc_lookup[s][d_hi].entries[0];
                    const float t = static_cast<float>(d - d_lo) / static_cast<float>(d_hi - d_lo);
                    int d_sh = static_cast<int>(std::lround(lo.d_shallow + t * (hi.d_shallow - lo.d_shallow)));
                    // Keep same parity as d when possible for minimal odd-even oscillation
                    if ((d_sh & 1) != (d & 1)) {
                        d_sh = (d_sh > 1) ? (d_sh - 1) : (d_sh + 1);
                    }
                    d_sh = std::clamp(d_sh, 1, d - 2);
                    MpcEntry e{};
                    e.d_shallow = static_cast<uint8_t>(d_sh);
                    e.d_deep    = static_cast<uint8_t>(d);
                    e.stage     = static_cast<uint8_t>(s);
                    e.a         = lo.a + t * (hi.a - lo.a);
                    e.b         = lo.b + t * (hi.b - lo.b);
                    e.sigma     = (lo.sigma + t * (hi.sigma - lo.sigma)) * 1.03f;
                    push_unique(d, e);
                } else if (d_lo >= 3) {
                    const MpcEntry& lo = mpc_lookup[s][d_lo].entries[0];
                    int d_sh = std::clamp(static_cast<int>(lo.d_shallow) + ((d - d_lo) / 2), 1, d - 4);
                    if ((d_sh & 1) != (d & 1) && d_sh > 1) --d_sh;
                    MpcEntry e{};
                    e.d_shallow = static_cast<uint8_t>(d_sh);
                    e.d_deep    = static_cast<uint8_t>(d);
                    e.stage     = static_cast<uint8_t>(s);
                    e.a         = lo.a;
                    e.b         = lo.b;
                    e.sigma     = lo.sigma + 0.22f * static_cast<float>(d - d_lo);
                    push_unique(d, e);
                }
            }

            // (2) Depth-2 static ProbCut (0 -> 2) derived conservatively from (1 -> 3)
            if (mpc_lookup[s][2].count == 0 && mpc_lookup[s][3].count > 0) {
                const MpcEntry& e3 = mpc_lookup[s][3].entries[0];
                MpcEntry e2{};
                e2.d_shallow = 0;
                e2.d_deep    = 2;
                e2.stage     = static_cast<uint8_t>(s);
                e2.a         = 1.0f;
                e2.b         = 0.0f;
                e2.sigma     = e3.sigma * 1.15f;
                push_unique(2, e2);
            }

            // (3) Multi-Stage ProbCut: add a fast shallow pre-cut stage for d_deep >= 6
            for (int d = 6; d < MAX_MPC_DEPTH; ++d) {
                if (mpc_lookup[s][d].count != 1) continue;
                const MpcEntry main_e = mpc_lookup[s][d].entries[0];
                int d_fast = -1;
                if (d == 6 || d == 7) {
                    d_fast = (d & 1) ? 1 : 0; // (0->6) or (1->7)
                } else if (main_e.d_shallow >= 4) {
                    d_fast = (d & 1) ? 1 : 2; // ultra-fast Stage-1 (1->odd, 2->even)
                } else if (main_e.d_shallow >= 3) {
                    d_fast = 1;
                }
                if (d_fast >= 0 && d_fast < static_cast<int>(main_e.d_shallow)) {
                    float sig_lo = 3.6f;
                    if (main_e.d_shallow < MAX_MPC_DEPTH && mpc_lookup[s][main_e.d_shallow].count > 0) {
                        sig_lo = mpc_lookup[s][main_e.d_shallow].entries[0].sigma;
                    }
                    MpcEntry fast_e{};
                    fast_e.d_shallow = static_cast<uint8_t>(d_fast);
                    fast_e.d_deep    = static_cast<uint8_t>(d);
                    fast_e.stage     = static_cast<uint8_t>(s);
                    fast_e.a         = main_e.a;
                    fast_e.b         = main_e.b;
                    fast_e.sigma     = std::hypot(sig_lo, main_e.sigma) * 1.05f;
                    push_unique(d, fast_e);
                }
            }

            // Sort each bucket by d_shallow ascending so cheapest probe always runs first!
            for (int d = 0; d < MAX_MPC_DEPTH; ++d) {
                MpcBucket& bk = mpc_lookup[s][d];
                for (int i = 1; i < bk.count; ++i) {
                    MpcEntry key = bk.entries[i];
                    int j = i - 1;
                    while (j >= 0 && bk.entries[j].d_shallow > key.d_shallow) {
                        bk.entries[j + 1] = bk.entries[j];
                        --j;
                    }
                    bk.entries[j + 1] = key;
                }
            }
        }

        return (off == file_size);
    }
};

// ---------------------------------------------------------------------------
// 5. Incremental Spinor Accumulator (`AccState`) & Exact AVX2 Evaluation
// ---------------------------------------------------------------------------

struct alignas(64) AccState {
    alignas(32) int16_t  acc[ACC_DIM]; // [0..31] = Black, [32..63] = White
    alignas(32) uint32_t gidx[48];     // [0..41] = fam_offset[i] + pat_idx[i] (padded to 48 = 6 YMM)
    uint64_t B = 0;
    uint64_t W = 0;
    int      discs = 0;
    int      move_sq = -1;
    uint64_t move_flips = 0;
    int      move_stm = 0;
    bool     valid = false;
};

inline void init_state(const HopfNNUEWeights& net, AccState& st, uint64_t B, uint64_t W) noexcept {
    const auto& tbl = tables();
    st.B = B;
    st.W = W;
    st.discs = popcnt(B | W);
    st.valid = true;

    // Extract ternary digits d[0..63]: 0=empty, 1=B, 2=W
    uint8_t d[64];
    for (int sq = 0; sq < 64; ++sq) {
        d[sq] = static_cast<uint8_t>(((B >> sq) & 1ULL) + (((W >> sq) & 1ULL) << 1));
    }

    const int16_t* const E_base = net.E.data();

#if defined(__AVX2__)
    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.acc_bias +  0));
    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.acc_bias + 16));
    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.acc_bias + 32));
    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.acc_bias + 48));

    for (int i = 0; i < NUM_INSTANCES; ++i) {
        uint32_t g = tbl.inst_offset[i];
        const int L = tbl.inst_len[i];
        const auto& sqs = tbl.inst_squares[i];
        const auto& p3s = tbl.inst_pow3[i];
        for (int k = 0; k < L; ++k) {
            g += static_cast<uint32_t>(d[sqs[k]]) * static_cast<uint32_t>(p3s[k]);
        }
        st.gidx[i] = g;
        const int16_t* row = E_base + (static_cast<size_t>(g) << 6);
        a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row +  0)));
        a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
        a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
        a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(st.acc +  0), a0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(st.acc + 16), a1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(st.acc + 32), a2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(st.acc + 48), a3);
#else
    std::memcpy(st.acc, net.acc_bias, ACC_DIM * sizeof(int16_t));
    for (int i = 0; i < NUM_INSTANCES; ++i) {
        uint32_t g = tbl.inst_offset[i];
        const int L = tbl.inst_len[i];
        for (int k = 0; k < L; ++k) {
            g += static_cast<uint32_t>(d[tbl.inst_squares[i][k]]) * static_cast<uint32_t>(tbl.inst_pow3[i][k]);
        }
        st.gidx[i] = g;
        const int16_t* row = E_base + (static_cast<size_t>(g) << 6);
        for (int j = 0; j < ACC_DIM; ++j) {
            st.acc[j] = static_cast<int16_t>(st.acc[j] + row[j]);
        }
    }
#endif
}

// O(flips) incremental accumulator update: collapses multiple flips on the same
// pattern instance into ONE AVX2 (E[new] - E[old]) delta kept strictly in 4 YMM registers!
inline void push_move_acc(const HopfNNUEWeights& net, const AccState& parent, AccState& child,
                          int sq, uint64_t flips, int stm) noexcept {
    const auto& tbl = tables();

    // Copy 42 global pattern indices (6 aligned YMM copies = 192 bytes)
#if defined(__AVX2__)
    const __m256i* src_g = reinterpret_cast<const __m256i*>(parent.gidx);
    __m256i*       dst_g = reinterpret_cast<__m256i*>(child.gidx);
    _mm256_store_si256(dst_g + 0, _mm256_load_si256(src_g + 0));
    _mm256_store_si256(dst_g + 1, _mm256_load_si256(src_g + 1));
    _mm256_store_si256(dst_g + 2, _mm256_load_si256(src_g + 2));
    _mm256_store_si256(dst_g + 3, _mm256_load_si256(src_g + 3));
    _mm256_store_si256(dst_g + 4, _mm256_load_si256(src_g + 4));
    _mm256_store_si256(dst_g + 5, _mm256_load_si256(src_g + 5));
#else
    std::memcpy(child.gidx, parent.gidx, NUM_INSTANCES * sizeof(uint32_t));
#endif

    uint64_t dirty_mask = 0ULL;

    // 1. Placed stone: 0 -> (stm + 1)
    {
        const SqIncidence& inc = tbl.sq_inc[sq];
        const uint32_t mult = static_cast<uint32_t>(stm + 1);
        for (int j = 0; j < inc.count; ++j) {
            const uint8_t ii = inc.inst[j];
            child.gidx[ii] += mult * static_cast<uint32_t>(inc.pow3[j]);
            dirty_mask |= (1ULL << ii);
        }
    }

    // 2. Flipped stones: stm==0 => 2->1 (-pow3); stm==1 => 1->2 (+pow3)
    if (stm == 0) {
        uint64_t f = flips;
        while (f) {
            const int fsq = ctz(f);
            f &= f - 1ULL;
            const SqIncidence& inc = tbl.sq_inc[fsq];
            for (int j = 0; j < inc.count; ++j) {
                const uint8_t ii = inc.inst[j];
                child.gidx[ii] -= static_cast<uint32_t>(inc.pow3[j]);
                dirty_mask |= (1ULL << ii);
            }
        }
    } else {
        uint64_t f = flips;
        while (f) {
            const int fsq = ctz(f);
            f &= f - 1ULL;
            const SqIncidence& inc = tbl.sq_inc[fsq];
            for (int j = 0; j < inc.count; ++j) {
                const uint8_t ii = inc.inst[j];
                child.gidx[ii] += static_cast<uint32_t>(inc.pow3[j]);
                dirty_mask |= (1ULL << ii);
            }
        }
    }

    // 3. Apply exactly ONE AVX2 delta per touched pattern instance, keeping acc[0..63] in 4 YMMs
    const int16_t* const E_base = net.E.data();
#if defined(__AVX2__)
    uint8_t dirty_list[NUM_INSTANCES];
    int n_dirty = 0;
    while (dirty_mask) {
        dirty_list[n_dirty++] = static_cast<uint8_t>(ctz(dirty_mask));
        dirty_mask &= dirty_mask - 1ULL;
    }

    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(parent.acc +  0));
    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(parent.acc + 16));
    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(parent.acc + 32));
    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(parent.acc + 48));

    for (int k = 0; k < n_dirty; ++k) {
        if (k + 2 < n_dirty) {
            const int pf_i = dirty_list[k + 2];
            const char* pf_old = reinterpret_cast<const char*>(E_base + (static_cast<size_t>(parent.gidx[pf_i]) << 6));
            const char* pf_new = reinterpret_cast<const char*>(E_base + (static_cast<size_t>(child.gidx[pf_i])  << 6));
            _mm_prefetch(pf_old,      _MM_HINT_T0);
            _mm_prefetch(pf_old + 64, _MM_HINT_T0);
            _mm_prefetch(pf_new,      _MM_HINT_T0);
            _mm_prefetch(pf_new + 64, _MM_HINT_T0);
        }
        const int ii = dirty_list[k];
        const int16_t* e_old = E_base + (static_cast<size_t>(parent.gidx[ii]) << 6);
        const int16_t* e_new = E_base + (static_cast<size_t>(child.gidx[ii])  << 6);
        // Modular 16-bit add(a, sub(e_new, e_old)) is bit-exact (Theorem 2) and halves loop latency!
        a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_new +  0)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_old +  0))));
        a1 = _mm256_add_epi16(a1, _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_new + 16)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_old + 16))));
        a2 = _mm256_add_epi16(a2, _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_new + 32)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_old + 32))));
        a3 = _mm256_add_epi16(a3, _mm256_sub_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_new + 48)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(e_old + 48))));
    }

    _mm256_store_si256(reinterpret_cast<__m256i*>(child.acc +  0), a0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(child.acc + 16), a1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(child.acc + 32), a2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(child.acc + 48), a3);
#else
    std::memcpy(child.acc, parent.acc, ACC_DIM * sizeof(int16_t));
    while (dirty_mask) {
        const int ii = ctz(dirty_mask);
        dirty_mask &= dirty_mask - 1ULL;
        const int16_t* e_old = E_base + (static_cast<size_t>(parent.gidx[ii]) << 6);
        const int16_t* e_new = E_base + (static_cast<size_t>(child.gidx[ii])  << 6);
        for (int j = 0; j < ACC_DIM; ++j) {
            child.acc[j] = static_cast<int16_t>(child.acc[j] - e_old[j] + e_new[j]);
        }
    }
#endif
    child.valid = true;
}

inline void push_move(const HopfNNUEWeights& net, const AccState& parent, AccState& child,
                      int sq, uint64_t flips, int stm) noexcept {
    const uint64_t bit = 1ULL << sq;
    if (stm == 0) {
        child.B = parent.B | bit | flips;
        child.W = parent.W ^ flips;
    } else {
        child.W = parent.W | bit | flips;
        child.B = parent.B ^ flips;
    }
    child.discs = parent.discs + 1;
    push_move_acc(net, parent, child, sq, flips, stm);
}

inline void ensure_acc_valid(const HopfNNUEWeights& net, AccState* stack, int idx) noexcept {
    if (stack[idx].valid) return;
    int base = idx - 1;
    while (base > 0 && !stack[base].valid) --base;
    for (int j = base; j < idx; ++j) {
        push_move_acc(net, stack[j], stack[j + 1],
                      stack[j + 1].move_sq, stack[j + 1].move_flips, stack[j + 1].move_stm);
    }
}

// Ultra-fast 1-ply L-only move-ordering delta (zero acc / MLP / stability overhead!)
inline int32_t fast_lin_delta_stm(const HopfNNUEWeights& net, const AccState& parent,
                                  int sq, uint64_t flips, int stm) noexcept {
    const int stage = (parent.discs <= 4) ? 0 : std::min(14, (parent.discs - 4) >> 2);
    const int16_t* const L_s = net.L.data() + static_cast<size_t>(stage) * TOTAL_STATES;
    const auto& tbl = tables();

    uint32_t new_g[NUM_INSTANCES];
    uint64_t dirty_mask = 0ULL;

    auto touch = [&](int s_sq, int32_t delta) noexcept {
        const SqIncidence& inc = tbl.sq_inc[s_sq];
        for (int j = 0; j < inc.count; ++j) {
            const uint8_t ii = inc.inst[j];
            const uint64_t b = 1ULL << ii;
            if (!(dirty_mask & b)) {
                dirty_mask |= b;
                new_g[ii] = parent.gidx[ii];
            }
            new_g[ii] = static_cast<uint32_t>(static_cast<int32_t>(new_g[ii]) + delta * static_cast<int32_t>(inc.pow3[j]));
        }
    };

    touch(sq, stm + 1);
    const int32_t f_delta = (stm == 0) ? -1 : +1;
    uint64_t f = flips;
    while (f) {
        const int fsq = ctz(f);
        f &= f - 1ULL;
        touch(fsq, f_delta);
    }

    int32_t d_lin = 0;
    while (dirty_mask) {
        const int ii = ctz(dirty_mask);
        dirty_mask &= dirty_mask - 1ULL;
        d_lin += static_cast<int32_t>(L_s[new_g[ii]]) - static_cast<int32_t>(L_s[parent.gidx[ii]]);
    }
    return (stm == 0) ? d_lin : -d_lin;
}

// Bit-exact AVX2 Hopf Phase-Quadrature evaluation (`0` integer error vs Python reference)
inline int32_t eval_state(const HopfNNUEWeights& net, const AccState& st, int stm) noexcept {
    const int stage = (st.discs <= 4) ? 0 : std::min(14, (st.discs - 4) >> 2);
    const uint64_t P = (stm == 0) ? st.B : st.W;
    const uint64_t O = (stm == 0) ? st.W : st.B;
    const int16_t* const acc_me  = (stm == 0) ? (st.acc + 0)  : (st.acc + ACC_HALF_DIM);
    const int16_t* const acc_opp = (stm == 0) ? (st.acc + ACC_HALF_DIM) : (st.acc + 0);

    // 1. Direct antisymmetric linear residual (4-way unrolled for parallel L2 loads!)
    const int16_t* const L_s = net.L.data() + static_cast<size_t>(stage) * TOTAL_STATES;
    int32_t vl0 = 0, vl1 = 0, vl2 = 0, vl3 = 0;
    for (int i = 0; i < 40; i += 4) {
        vl0 += static_cast<int32_t>(L_s[st.gidx[i + 0]]);
        vl1 += static_cast<int32_t>(L_s[st.gidx[i + 1]]);
        vl2 += static_cast<int32_t>(L_s[st.gidx[i + 2]]);
        vl3 += static_cast<int32_t>(L_s[st.gidx[i + 3]]);
    }
    int32_t v_lin = (vl0 + vl1) + (vl2 + vl3) +
                    static_cast<int32_t>(L_s[st.gidx[40]]) +
                    static_cast<int32_t>(L_s[st.gidx[41]]);
    if (stm == 1) v_lin = -v_lin;

    // 2. Exact 8 global boundary-value features
    const uint64_t occ   = P | O;
    const uint64_t empty = ~occ;
    const int my_mob  = popcnt(legal_moves(P, O));
    const int opp_mob = popcnt(legal_moves(O, P));
    const int my_pot  = popcnt(empty & adj8_mask(O));
    const int opp_pot = popcnt(empty & adj8_mask(P));
    uint64_t sp = 0ULL, so = 0ULL;
    compute_stable_both(P, O, occ, sp, so);
    const int my_st   = popcnt(sp);
    const int opp_st  = popcnt(so);
    const int ddiff   = popcnt(P) - popcnt(O);
    const int empties = 64 - st.discs;

#if defined(__AVX2__)
    // 3. Spinor clamping + Hopf complex-phase quadrature packed into 52 int32 pairs
    const __m256i v_lo   = _mm256_set1_epi16(-256);
    const __m256i v_hi   = _mm256_set1_epi16(255);
    const __m256i v_zero = _mm256_setzero_si256();

    const __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_me + 0)), v_lo), v_hi);
    const __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_me + 16)), v_lo), v_hi);
    const __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_opp + 0)), v_lo), v_hi);
    const __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_opp + 16)), v_lo), v_hi);

    alignas(32) int32_t xp[MLP_IN_DIM / 2];
    _mm256_store_si256(reinterpret_cast<__m256i*>(xp +  0), _mm256_max_epi16(u0, v_zero));
    _mm256_store_si256(reinterpret_cast<__m256i*>(xp +  8), _mm256_max_epi16(u1, v_zero));
    _mm256_store_si256(reinterpret_cast<__m256i*>(xp + 16), _mm256_max_epi16(v0, v_zero));
    _mm256_store_si256(reinterpret_cast<__m256i*>(xp + 24), _mm256_max_epi16(v1, v_zero));
    _mm256_store_si256(reinterpret_cast<__m256i*>(xp + 32),
                       _mm256_mulhi_epi16(_mm256_slli_epi16(u0, 4), _mm256_slli_epi16(v0, 4)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(xp + 40),
                       _mm256_mulhi_epi16(_mm256_slli_epi16(u1, 4), _mm256_slli_epi16(v1, 4)));
    _mm_store_si128(reinterpret_cast<__m128i*>(xp + 48), _mm_setr_epi16(
        static_cast<int16_t>(my_mob * 8),
        static_cast<int16_t>(opp_mob * 8),
        static_cast<int16_t>(my_pot * 4),
        static_cast<int16_t>(opp_pot * 4),
        static_cast<int16_t>(my_st * 4),
        static_cast<int16_t>(opp_st * 4),
        static_cast<int16_t>(ddiff * 4),
        static_cast<int16_t>((empties & 1) ? 128 : -128)));

    // 4. Zero-spill column-pair AVX2 Layer 1 (104 -> 32): 4 YMM accumulators, ZERO vphaddd!
    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.b1[stage] +  0));
    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.b1[stage] +  8));
    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.b1[stage] + 16));
    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(net.b1[stage] + 24));

    const __m256i* w = reinterpret_cast<const __m256i*>(net.W1_pair[stage]);
    for (int pr = 0; pr < MLP_IN_DIM / 2; pr += 2, w += 8) {
        const __m256i vx0 = _mm256_set1_epi32(xp[pr]);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx0, _mm256_load_si256(w + 0)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx0, _mm256_load_si256(w + 1)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx0, _mm256_load_si256(w + 2)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx0, _mm256_load_si256(w + 3)));

        const __m256i vx1 = _mm256_set1_epi32(xp[pr + 1]);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vx1, _mm256_load_si256(w + 4)));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vx1, _mm256_load_si256(w + 5)));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vx1, _mm256_load_si256(w + 6)));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(vx1, _mm256_load_si256(w + 7)));
    }

    const __m256i c255 = _mm256_set1_epi32(255);
    a0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(a0, 7), v_zero), c255);
    a1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(a1, 7), v_zero), c255);
    a2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(a2, 7), v_zero), c255);
    a3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(a3, 7), v_zero), c255);

    // 5. Stage MLP Layer 2 (32 -> 1) directly using pre-permuted W2_perm (zero vpermq!)
    const __m256i l2_sum = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_packs_epi32(a0, a1),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(net.W2_perm[stage] +  0))),
        _mm256_madd_epi16(_mm256_packs_epi32(a2, a3),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(net.W2_perm[stage] + 16))));
    __m128i l2_128 = _mm_add_epi32(_mm256_castsi256_si128(l2_sum), _mm256_extracti128_si256(l2_sum, 1));
    l2_128 = _mm_add_epi32(l2_128, _mm_shuffle_epi32(l2_128, _MM_SHUFFLE(1, 0, 3, 2)));
    l2_128 = _mm_add_epi32(l2_128, _mm_shuffle_epi32(l2_128, _MM_SHUFFLE(2, 3, 0, 1)));
    const int32_t mlp_raw = net.b2[stage] + _mm_cvtsi128_si32(l2_128);
    const int32_t v_mlp_q8 = mlp_raw >> 7;
#else
    int16_t x[MLP_IN_DIM];
    for (int j = 0; j < ACC_HALF_DIM; ++j) {
        const int32_t u = std::clamp<int32_t>(acc_me[j], -256, 255);
        const int32_t v = std::clamp<int32_t>(acc_opp[j], -256, 255);
        x[j]      = static_cast<int16_t>(u > 0 ? u : 0);
        x[32 + j] = static_cast<int16_t>(v > 0 ? v : 0);
        x[64 + j] = static_cast<int16_t>((u * v) >> 8);
    }
    x[96]  = static_cast<int16_t>(my_mob * 8);
    x[97]  = static_cast<int16_t>(opp_mob * 8);
    x[98]  = static_cast<int16_t>(my_pot * 4);
    x[99]  = static_cast<int16_t>(opp_pot * 4);
    x[100] = static_cast<int16_t>(my_st * 4);
    x[101] = static_cast<int16_t>(opp_st * 4);
    x[102] = static_cast<int16_t>(ddiff * 4);
    x[103] = static_cast<int16_t>((empties & 1) ? 128 : -128);

    int16_t h1[HIDDEN_DIM];
    for (int h = 0; h < HIDDEN_DIM; ++h) {
        int32_t sum = net.b1[stage][h];
        const int16_t* w = net.W1_raw[stage][h];
        for (int i = 0; i < MLP_IN_DIM; ++i) {
            sum += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
        }
        h1[h] = static_cast<int16_t>(std::clamp<int32_t>(sum >> 7, 0, 255));
    }
    int32_t mlp_raw = net.b2[stage];
    for (int h = 0; h < HIDDEN_DIM; ++h) {
        mlp_raw += static_cast<int32_t>(net.W2[stage][h]) * static_cast<int32_t>(h1[h]);
    }
    const int32_t v_mlp_q8 = mlp_raw >> 7;
#endif

    return std::clamp<int32_t>(v_lin + v_mlp_q8, -SCORE_CLAMP_Q8, SCORE_CLAMP_Q8);
}

// ---------------------------------------------------------------------------
// 6. Lockless 4-Way Midgame TT + Lockless 2-Way Exact/WDL TTs + StopControl
// ---------------------------------------------------------------------------

inline uint64_t mix64(uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline void board_hash_pair(uint64_t P, uint64_t O, size_t mask,
                            size_t& out_idx, uint64_t& out_lock) noexcept {
    const uint64_t h1 = mix64(P ^ 0x9e3779b97f4a7c15ULL) ^
                        mix64(O * 0xd6e8feb86659fd93ULL + 0x517cc1b727220a95ULL);
    const uint64_t h2 = mix64(P * 0xa24baed4963ee407ULL + 0x9fb21c651e98df25ULL) ^
                        mix64(O ^ 0x2545f4914f6cdd1dULL);
    out_idx = static_cast<size_t>(h1 & mask);
    out_lock = h2 | 1ULL;
}

struct AtomicTTSlot {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> data{0};
};
static_assert(sizeof(AtomicTTSlot) == 16, "AtomicTTSlot must be 16 bytes");

struct alignas(64) MidTTBucket {
    AtomicTTSlot slots[4];
};
static_assert(sizeof(MidTTBucket) == 64, "MidTTBucket must be 64 bytes");

struct alignas(32) EgTTBucket {
    AtomicTTSlot deep;
    AtomicTTSlot always;
};
static_assert(sizeof(EgTTBucket) == 32, "EgTTBucket must be 32 bytes");

struct DecodedMidTT {
    int16_t score_q8 = 0;
    int8_t  depth = -1;
    uint8_t bound = 0;      // 0=empty, 1=EXACT, 2=LOWER, 3=UPPER
    uint8_t age = 0;        // 0..63
    int8_t  best_move = -1; // -1 or 0..63
    uint8_t mpc_level = 0;  // 0=exact/no-MPC, >0=MPC confidence
};

inline uint64_t pack_mid_tt(int score_q8, int depth, uint8_t bound, uint8_t age,
                            int best_move, uint8_t mpc_level) noexcept {
    const uint64_t s = static_cast<uint16_t>(static_cast<int16_t>(score_q8));
    const uint64_t d = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(depth, -1, 127)));
    const uint64_t ba = static_cast<uint64_t>((bound & 3U) | ((age & 63U) << 2));
    const uint64_t m = static_cast<uint8_t>(static_cast<int8_t>(best_move));
    const uint64_t ml = static_cast<uint64_t>(mpc_level);
    return s | (d << 16) | (ba << 24) | (m << 32) | (ml << 40);
}

inline DecodedMidTT unpack_mid_tt(uint64_t data) noexcept {
    const uint8_t ba = static_cast<uint8_t>((data >> 24) & 0xFFULL);
    return DecodedMidTT{
        static_cast<int16_t>(data & 0xFFFFULL),
        static_cast<int8_t>((data >> 16) & 0xFFULL),
        static_cast<uint8_t>(ba & 3U),
        static_cast<uint8_t>(ba >> 2),
        static_cast<int8_t>((data >> 32) & 0xFFULL),
        static_cast<uint8_t>((data >> 40) & 0xFFULL),
    };
}

struct DecodedEgTT {
    int16_t score = 0;
    int8_t  depth = -1;
    uint8_t flag = 0;
    int8_t  best_move = -1;
};

inline uint64_t pack_eg_tt(int score, int depth, uint8_t flag, int best_move) noexcept {
    const uint64_t s = static_cast<uint16_t>(static_cast<int16_t>(score));
    const uint64_t d = static_cast<uint8_t>(static_cast<int8_t>(depth));
    const uint64_t f = static_cast<uint64_t>(flag);
    const uint64_t m = static_cast<uint8_t>(static_cast<int8_t>(best_move));
    return s | (d << 16) | (f << 24) | (m << 32);
}

inline DecodedEgTT unpack_eg_tt(uint64_t data) noexcept {
    return DecodedEgTT{
        static_cast<int16_t>(data & 0xFFFFULL),
        static_cast<int8_t>((data >> 16) & 0xFFULL),
        static_cast<uint8_t>((data >> 24) & 0xFFULL),
        static_cast<int8_t>((data >> 32) & 0xFFULL),
    };
}

inline bool atomic_eg_read(const AtomicTTSlot& s, uint64_t lock, DecodedEgTT& out) noexcept {
    const uint64_t d  = s.data.load(std::memory_order_relaxed);
    const uint64_t kx = s.key_xor.load(std::memory_order_relaxed);
    if ((kx ^ d) != lock) return false;
    out = unpack_eg_tt(d);
    return out.flag != 0;
}

inline void atomic_slot_write(AtomicTTSlot& s, uint64_t lock, uint64_t data) noexcept {
    s.key_xor.store(lock ^ data, std::memory_order_relaxed);
    s.data.store(data, std::memory_order_relaxed);
}

struct WorkerTTEntry {
    uint64_t key = 0;
    int16_t  score = 0;
    int8_t   depth = -1;
    uint8_t  flag = 0;
    int8_t   best_move = -1;
    uint8_t  pad[3] = {0, 0, 0};
};
static_assert(sizeof(WorkerTTEntry) == 16, "WorkerTTEntry must be 16 bytes");

struct WorkerTTBucket {
    WorkerTTEntry deep;
    WorkerTTEntry always;
};
static_assert(sizeof(WorkerTTBucket) == 32, "WorkerTTBucket must be 32 bytes");

struct WorkerTTView {
    WorkerTTBucket* buckets = nullptr;
    size_t          mask = 0;
};

constexpr size_t WORKER_TT_BUCKETS = 1ULL << 16; // 65,536 buckets = 131,072 entries (2 MB/worker)
constexpr size_t WORKER_TT_MASK    = WORKER_TT_BUCKETS - 1;
constexpr int    SHARED_EG_TT_MIN_EMPTIES = 11;

struct StopControl {
    std::atomic<bool> stop{false};
    std::chrono::steady_clock::time_point deadline{};
    bool has_deadline = false;
    StopControl* parent = nullptr;

    inline void arm_deadline_ms(int time_cap_ms) noexcept {
        stop.store(false, std::memory_order_relaxed);
        if (time_cap_ms > 0) {
            has_deadline = true;
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(time_cap_ms);
        } else {
            has_deadline = false;
        }
    }

    inline bool is_stopped() const noexcept {
        if (stop.load(std::memory_order_relaxed)) return true;
        if (parent && parent->stop.load(std::memory_order_relaxed)) return true;
        return false;
    }

    // Zero-contention per-thread monotonic deadline check (zero shared atomic RMW!)
    inline bool poll(uint64_t nodes) noexcept {
        (void)nodes;
        if (stop.load(std::memory_order_relaxed)) return true;
        if (parent && parent->poll(nodes)) {
            stop.store(true, std::memory_order_relaxed);
            return true;
        }
        if (has_deadline) {
            static thread_local uint32_t tls_poll_tick = 0;
            if ((++tls_poll_tick & 63U) == 0U) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    stop.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        return false;
    }
};

// Stack-scoped thread pool (never static, avoiding Windows DllMain teardown issues!)
class ScopedThreadPool {
public:
    ScopedThreadPool() = default;
    ~ScopedThreadPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                shutdown_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) th.join();
            }
        }
    }

    template <typename Fn>
    void dispatch(int n_workers, Fn&& fn) {
        const int nw = std::clamp(n_workers, 1, MAX_THREADS);
        if (nw <= 1) {
            fn(0);
            return;
        }
        ensure_workers(nw - 1);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            task_fn_ = [&fn](int wid) { fn(wid); };
            active_limit_ = nw;
            remaining_ = nw - 1;
            ++epoch_;
        }
        cv_start_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        task_fn_ = nullptr;
    }

private:
    void ensure_workers(int needed_bg) {
        while (static_cast<int>(workers_.size()) < needed_bg) {
            const int wid = static_cast<int>(workers_.size()) + 1;
            workers_.emplace_back([this, wid]() { worker_main(wid); });
        }
    }

    void worker_main(int wid) {
        uint64_t seen = 0;
        while (true) {
            std::function<void(int)> fn;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [&]() { return epoch_ != seen; });
                seen = epoch_;
                if (shutdown_) return;
                if (wid < active_limit_) {
                    fn = task_fn_;
                    run = true;
                }
            }
            if (run) {
                if (fn) fn(wid);
                std::lock_guard<std::mutex> lk(mtx_);
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int)> task_fn_;
    uint64_t epoch_ = 0;
    int active_limit_ = 1;
    int remaining_ = 0;
    bool shutdown_ = false;
};

struct EndgameKillers {
    int8_t k[36][2];
    EndgameKillers() noexcept { std::memset(k, -1, sizeof(k)); }
    inline void record(int empties, int sq) noexcept {
        if (empties >= 7 && empties < 36 && sq >= 0) {
            const int8_t s = static_cast<int8_t>(sq);
            if (k[empties][0] != s) {
                k[empties][1] = k[empties][0];
                k[empties][0] = s;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 7. Engine Instance Context (Owns Weights + Lockless TTs + Worker Scratch)
// ---------------------------------------------------------------------------

inline size_t bytes_to_pow2_buckets(size_t target_bytes, size_t bucket_size, size_t min_buckets) noexcept {
    size_t b = min_buckets;
    while ((b << 1) * bucket_size <= target_bytes) {
        b <<= 1;
    }
    return b;
}

struct HopfNNUEEngineCtx {
    HopfNNUEWeights net;

    // 4-way lockless midgame TT
    std::unique_ptr<MidTTBucket[]> mid_tt;
    size_t mid_tt_buckets = 0;
    size_t mid_tt_mask = 0;
    std::atomic<uint32_t> tt_age{1};

    // Dedicated 2-way lockless exact endgame TT
    std::unique_ptr<EgTTBucket[]> eg_tt;
    size_t eg_tt_buckets = 0;
    size_t eg_tt_mask = 0;

    // Dedicated 2-way lockless WDL endgame TT
    std::unique_ptr<EgTTBucket[]> wdl_tt;
    size_t wdl_tt_buckets = 0;
    size_t wdl_tt_mask = 0;

    // Per-worker private TTs for shallow endgame leaves (6..10e) in MT YBWC
    std::array<std::vector<WorkerTTBucket>, MAX_THREADS> eg_worker_tts;
    std::array<std::vector<WorkerTTBucket>, MAX_THREADS> wdl_worker_tts;
    std::mutex worker_tt_mtx;

    bool init(const char* path, int tt_mb) {
        if (!net.load_file(path)) return false;
        const int clamped_mb = std::clamp(tt_mb <= 0 ? 64 : tt_mb, 4, 1024);
        const size_t total_bytes = static_cast<size_t>(clamped_mb) * 1024ULL * 1024ULL;

        mid_tt_buckets = bytes_to_pow2_buckets((total_bytes * 55ULL) / 100ULL, sizeof(MidTTBucket), 1ULL << 14);
        mid_tt_mask    = mid_tt_buckets - 1;
        mid_tt         = std::make_unique<MidTTBucket[]>(mid_tt_buckets);

        eg_tt_buckets  = bytes_to_pow2_buckets((total_bytes * 35ULL) / 100ULL, sizeof(EgTTBucket), 1ULL << 14);
        eg_tt_mask     = eg_tt_buckets - 1;
        eg_tt          = std::make_unique<EgTTBucket[]>(eg_tt_buckets);

        wdl_tt_buckets = bytes_to_pow2_buckets((total_bytes * 10ULL) / 100ULL, sizeof(EgTTBucket), 1ULL << 13);
        wdl_tt_mask    = wdl_tt_buckets - 1;
        wdl_tt         = std::make_unique<EgTTBucket[]>(wdl_tt_buckets);

        clear_tt();
        return true;
    }

    void clear_tt() noexcept {
        for (size_t i = 0; i < mid_tt_buckets; ++i) {
            for (int k = 0; k < 4; ++k) {
                mid_tt[i].slots[k].key_xor.store(0ULL, std::memory_order_relaxed);
                mid_tt[i].slots[k].data.store(0ULL, std::memory_order_relaxed);
            }
        }
        for (size_t i = 0; i < eg_tt_buckets; ++i) {
            eg_tt[i].deep.key_xor.store(0ULL, std::memory_order_relaxed);
            eg_tt[i].deep.data.store(0ULL, std::memory_order_relaxed);
            eg_tt[i].always.key_xor.store(0ULL, std::memory_order_relaxed);
            eg_tt[i].always.data.store(0ULL, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < wdl_tt_buckets; ++i) {
            wdl_tt[i].deep.key_xor.store(0ULL, std::memory_order_relaxed);
            wdl_tt[i].deep.data.store(0ULL, std::memory_order_relaxed);
            wdl_tt[i].always.key_xor.store(0ULL, std::memory_order_relaxed);
            wdl_tt[i].always.data.store(0ULL, std::memory_order_relaxed);
        }
        for (auto& v : eg_worker_tts) {
            if (!v.empty()) std::fill(v.begin(), v.end(), WorkerTTBucket{});
        }
        for (auto& v : wdl_worker_tts) {
            if (!v.empty()) std::fill(v.begin(), v.end(), WorkerTTBucket{});
        }
        tt_age.store(1U, std::memory_order_relaxed);
    }

    uint8_t next_age() noexcept {
        return static_cast<uint8_t>(tt_age.fetch_add(1U, std::memory_order_relaxed) & 63U);
    }

    WorkerTTView get_eg_worker_tt(int wid) {
        const int w = std::clamp(wid, 0, MAX_THREADS - 1);
        if (eg_worker_tts[w].empty()) {
            std::lock_guard<std::mutex> lk(worker_tt_mtx);
            if (eg_worker_tts[w].empty()) {
                eg_worker_tts[w].assign(WORKER_TT_BUCKETS, WorkerTTBucket{});
            }
        }
        return WorkerTTView{eg_worker_tts[w].data(), WORKER_TT_MASK};
    }

    WorkerTTView get_wdl_worker_tt(int wid) {
        const int w = std::clamp(wid, 0, MAX_THREADS - 1);
        if (wdl_worker_tts[w].empty()) {
            std::lock_guard<std::mutex> lk(worker_tt_mtx);
            if (wdl_worker_tts[w].empty()) {
                wdl_worker_tts[w].assign(WORKER_TT_BUCKETS, WorkerTTBucket{});
            }
        }
        return WorkerTTView{wdl_worker_tts[w].data(), WORKER_TT_MASK};
    }

    // ---- Midgame 4-Way Lockless TT Probe & Store ----
    inline bool mid_tt_probe(uint64_t P, uint64_t O, DecodedMidTT& out) const noexcept {
        size_t idx = 0; uint64_t lock = 0;
        board_hash_pair(P, O, mid_tt_mask, idx, lock);
        const MidTTBucket& b = mid_tt[idx];
        for (int k = 0; k < 4; ++k) {
            const uint64_t d  = b.slots[k].data.load(std::memory_order_relaxed);
            const uint64_t kx = b.slots[k].key_xor.load(std::memory_order_relaxed);
            if ((kx ^ d) == lock) {
                DecodedMidTT dec = unpack_mid_tt(d);
                if (dec.bound != 0) {
                    out = dec;
                    return true;
                }
            }
        }
        return false;
    }

    inline void mid_tt_store(uint64_t P, uint64_t O, int score_q8, int depth,
                             uint8_t bound, uint8_t age, int best_move,
                             uint8_t mpc_level) noexcept {
        size_t idx = 0; uint64_t lock = 0;
        board_hash_pair(P, O, mid_tt_mask, idx, lock);
        MidTTBucket& b = mid_tt[idx];
        const uint64_t new_data = pack_mid_tt(score_q8, depth, bound, age, best_move, mpc_level);

        int victim = 0;
        int victim_pri = 1000000;
        for (int k = 0; k < 4; ++k) {
            const uint64_t d  = b.slots[k].data.load(std::memory_order_relaxed);
            const uint64_t kx = b.slots[k].key_xor.load(std::memory_order_relaxed);
            const DecodedMidTT cur = unpack_mid_tt(d);
            if (cur.bound == 0) {
                atomic_slot_write(b.slots[k], lock, new_data);
                return;
            }
            if ((kx ^ d) == lock) {
                const bool upgrade_mpc = (mpc_level == 0 && cur.mpc_level > 0);
                if (depth > cur.depth || cur.age != age || upgrade_mpc ||
                    (depth == cur.depth && (bound == 1 || cur.bound != 1))) {
                    atomic_slot_write(b.slots[k], lock, new_data);
                }
                return;
            }
            const int pri = ((cur.age == age) ? 1024 : 0) +
                            static_cast<int>(cur.depth) * 8 +
                            ((cur.bound == 1) ? 4 : 0) +
                            ((cur.mpc_level == 0) ? 2 : 0);
            if (pri < victim_pri) {
                victim_pri = pri;
                victim = k;
            }
        }
        atomic_slot_write(b.slots[victim], lock, new_data);
    }

    // ---- Shared 2-Way Lockless Endgame / WDL TT Helpers ----
    static inline bool eg_tt_probe(const EgTTBucket* tbl, size_t idx, uint64_t lock,
                                   int req_depth, DecodedEgTT& out) noexcept {
        const EgTTBucket& b = tbl[idx];
        if (atomic_eg_read(b.deep, lock, out) && out.depth >= req_depth) return true;
        if (atomic_eg_read(b.always, lock, out) && out.depth >= req_depth) return true;
        return false;
    }

    static inline int eg_tt_probe_move(const EgTTBucket* tbl, size_t idx, uint64_t lock) noexcept {
        const EgTTBucket& b = tbl[idx];
        DecodedEgTT tmp;
        if (atomic_eg_read(b.deep, lock, tmp)) return tmp.best_move;
        if (atomic_eg_read(b.always, lock, tmp)) return tmp.best_move;
        return -1;
    }

    static inline void eg_tt_store(EgTTBucket* tbl, size_t idx, uint64_t lock,
                                   int score, int depth, uint8_t flag, int best_move) noexcept {
        EgTTBucket& b = tbl[idx];
        const uint64_t new_data = pack_eg_tt(score, depth, flag, best_move);
        const uint64_t dd  = b.deep.data.load(std::memory_order_relaxed);
        const uint64_t dkx = b.deep.key_xor.load(std::memory_order_relaxed);
        const DecodedEgTT cur_deep = unpack_eg_tt(dd);
        const bool deep_valid = (cur_deep.flag != 0);

        if (deep_valid && (dkx ^ dd) == lock) {
            if (depth > cur_deep.depth || (depth == cur_deep.depth && (flag == 1 || cur_deep.flag != 1))) {
                atomic_slot_write(b.deep, lock, new_data);
            }
            return;
        }
        if (!deep_valid || depth >= cur_deep.depth) {
            if (deep_valid) {
                const uint64_t ad = b.always.data.load(std::memory_order_relaxed);
                const DecodedEgTT cur_alw = unpack_eg_tt(ad);
                if (cur_alw.flag == 0 || cur_deep.depth >= cur_alw.depth) {
                    atomic_slot_write(b.always, dkx ^ dd, dd);
                }
            }
            atomic_slot_write(b.deep, lock, new_data);
        } else {
            atomic_slot_write(b.always, lock, new_data);
        }
    }

    static inline bool wtt_probe(WorkerTTView tt, size_t idx, uint64_t lock,
                                 int req_depth, DecodedEgTT& out) noexcept {
        const WorkerTTBucket& b = tt.buckets[idx];
        if (b.deep.key == lock && b.deep.flag != 0 && b.deep.depth >= req_depth) {
            out = DecodedEgTT{b.deep.score, b.deep.depth, b.deep.flag, b.deep.best_move};
            return true;
        }
        if (b.always.key == lock && b.always.flag != 0 && b.always.depth >= req_depth) {
            out = DecodedEgTT{b.always.score, b.always.depth, b.always.flag, b.always.best_move};
            return true;
        }
        return false;
    }

    static inline int wtt_probe_move(WorkerTTView tt, size_t idx, uint64_t lock) noexcept {
        const WorkerTTBucket& b = tt.buckets[idx];
        if (b.deep.key == lock && b.deep.flag != 0) return b.deep.best_move;
        if (b.always.key == lock && b.always.flag != 0) return b.always.best_move;
        return -1;
    }

    static inline void wtt_store(WorkerTTView tt, size_t idx, uint64_t lock,
                                 int score, int depth, uint8_t flag, int best_move) noexcept {
        WorkerTTBucket& b = tt.buckets[idx];
        const WorkerTTEntry entry{
            lock, static_cast<int16_t>(score), static_cast<int8_t>(depth),
            flag, static_cast<int8_t>(best_move), {0, 0, 0}
        };
        if (b.deep.key == lock && b.deep.flag != 0) {
            if (depth > b.deep.depth || (depth == b.deep.depth && (flag == 1 || b.deep.flag != 1))) {
                b.deep = entry;
            }
            return;
        }
        if (b.deep.flag == 0 || depth >= b.deep.depth) {
            if (b.deep.flag != 0 && b.deep.depth >= b.always.depth) {
                b.always = b.deep;
            }
            b.deep = entry;
        } else {
            b.always = entry;
        }
    }
};

// ---------------------------------------------------------------------------
// 8. Blazing-Fast Exact Endgame Solver (Unrolled 1..6e + ETC + Stability + YBWC)
// ---------------------------------------------------------------------------

inline int solve_1_empty(uint64_t P, uint64_t O, int sq0, uint64_t& nodes) noexcept {
    ++nodes;
    const uint64_t adj = tables().adj8[sq0];
    if (adj & O) {
        const uint64_t f = compute_flips(P, O, sq0);
        if (f) {
            const int p = popcnt(P) + popcnt(f) + 1;
            return 2 * p - 64;
        }
    }
    if (adj & P) {
        const uint64_t fo = compute_flips(O, P, sq0);
        if (fo) {
            const int o = popcnt(O) + popcnt(fo) + 1;
            return 64 - 2 * o;
        }
    }
    return terminal_score(P, O);
}

inline int solve_2_empties(uint64_t P, uint64_t O, int alpha, int beta,
                           int sq0, int sq1, bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const auto& m = tables();
    int best = -65;
    bool moved = false;

    if (m.adj8[sq0] & O) {
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) {
            moved = true;
            const int v = -solve_1_empty(O ^ f0, P | f0 | (1ULL << sq0), sq1, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
    }
    if (m.adj8[sq1] & O) {
        const uint64_t f1 = compute_flips(P, O, sq1);
        if (f1) {
            moved = true;
            const int v = -solve_1_empty(O ^ f1, P | f1 | (1ULL << sq1), sq0, nodes);
            if (v > best) best = v;
        }
    }
    if (!moved) {
        if (prev_passed) return terminal_score(P, O);
        return -solve_2_empties(O, P, -beta, -alpha, sq0, sq1, true, nodes);
    }
    return best;
}

inline int solve_3_empties(uint64_t P, uint64_t O, int alpha, int beta,
                           int sq0, int sq1, int sq2, bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const auto& m = tables();
    int best = -65;
    bool moved = false;

    if (m.adj8[sq0] & O) {
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) {
            moved = true;
            const int v = -solve_2_empties(O ^ f0, P | f0 | (1ULL << sq0), -beta, -alpha, sq1, sq2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
    }
    if (m.adj8[sq1] & O) {
        const uint64_t f1 = compute_flips(P, O, sq1);
        if (f1) {
            moved = true;
            const int v = -solve_2_empties(O ^ f1, P | f1 | (1ULL << sq1), -beta, -alpha, sq0, sq2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
    }
    if (m.adj8[sq2] & O) {
        const uint64_t f2 = compute_flips(P, O, sq2);
        if (f2) {
            moved = true;
            const int v = -solve_2_empties(O ^ f2, P | f2 | (1ULL << sq2), -beta, -alpha, sq0, sq1, false, nodes);
            if (v > best) best = v;
        }
    }
    if (!moved) {
        if (prev_passed) return terminal_score(P, O);
        return -solve_3_empties(O, P, -beta, -alpha, sq0, sq1, sq2, true, nodes);
    }
    return best;
}

inline int solve_4_empties(uint64_t P, uint64_t O, int alpha, int beta,
                           int sq0, int sq1, int sq2, int sq3,
                           bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const uint64_t empty = (1ULL << sq0) | (1ULL << sq1) | (1ULL << sq2) | (1ULL << sq3);
    const auto& m = tables();
    int sqs[4] = {sq0, sq1, sq2, sq3};
    int qc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) ++qc[m.sq_quad[sqs[i]]];
    int pri[4];
    for (int i = 0; i < 4; ++i) {
        const int s = sqs[i];
        int p = (qc[m.sq_quad[s]] & 1) ? 16 : 0;
        if ((m.adj4[s] & empty) == 0ULL) p += 32;
        if ((1ULL << s) & CORNER_MASK) p += 8;
        pri[i] = p;
    }
    for (int i = 1; i < 4; ++i) {
        const int ks = sqs[i], kp = pri[i];
        int j = i - 1;
        while (j >= 0 && pri[j] < kp) { sqs[j + 1] = sqs[j]; pri[j + 1] = pri[j]; --j; }
        sqs[j + 1] = ks; pri[j + 1] = kp;
    }

    int best = -65;
    bool moved = false;
    for (int i = 0; i < 4; ++i) {
        const int s = sqs[i];
        if (!(m.adj8[s] & O)) continue;
        const uint64_t f = compute_flips(P, O, s);
        if (!f) continue;
        moved = true;
        int r0, r1, r2;
        if (i == 0)      { r0 = sqs[1]; r1 = sqs[2]; r2 = sqs[3]; }
        else if (i == 1) { r0 = sqs[0]; r1 = sqs[2]; r2 = sqs[3]; }
        else if (i == 2) { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[3]; }
        else             { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[2]; }
        const int v = -solve_3_empties(O ^ f, P | f | (1ULL << s), -beta, -alpha, r0, r1, r2, false, nodes);
        if (v >= beta) return v;
        if (v > best) { best = v; if (v > alpha) alpha = v; }
    }
    if (!moved) {
        if (prev_passed) return terminal_score(P, O);
        return -solve_4_empties(O, P, -beta, -alpha, sqs[0], sqs[1], sqs[2], sqs[3], true, nodes);
    }
    return best;
}

inline int solve_5_empties(uint64_t P, uint64_t O, int alpha, int beta,
                           int sq0, int sq1, int sq2, int sq3, int sq4,
                           bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const uint64_t empty = (1ULL << sq0) | (1ULL << sq1) | (1ULL << sq2) |
                           (1ULL << sq3) | (1ULL << sq4);
    const auto& m = tables();
    int sqs[5] = {sq0, sq1, sq2, sq3, sq4};
    int qc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) ++qc[m.sq_quad[sqs[i]]];
    int pri[5];
    for (int i = 0; i < 5; ++i) {
        const int s = sqs[i];
        int p = (qc[m.sq_quad[s]] & 1) ? 16 : 0;
        if ((m.adj4[s] & empty) == 0ULL) p += 32;
        if ((1ULL << s) & CORNER_MASK) p += 8;
        pri[i] = p;
    }
    for (int i = 1; i < 5; ++i) {
        const int ks = sqs[i], kp = pri[i];
        int j = i - 1;
        while (j >= 0 && pri[j] < kp) { sqs[j + 1] = sqs[j]; pri[j + 1] = pri[j]; --j; }
        sqs[j + 1] = ks; pri[j + 1] = kp;
    }

    int best = -65;
    bool moved = false;
    for (int i = 0; i < 5; ++i) {
        const int s = sqs[i];
        if (!(m.adj8[s] & O)) continue;
        const uint64_t f = compute_flips(P, O, s);
        if (!f) continue;
        moved = true;
        int r0, r1, r2, r3;
        if (i == 0)      { r0 = sqs[1]; r1 = sqs[2]; r2 = sqs[3]; r3 = sqs[4]; }
        else if (i == 1) { r0 = sqs[0]; r1 = sqs[2]; r2 = sqs[3]; r3 = sqs[4]; }
        else if (i == 2) { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[3]; r3 = sqs[4]; }
        else if (i == 3) { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[2]; r3 = sqs[4]; }
        else             { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[2]; r3 = sqs[3]; }
        const int v = -solve_4_empties(O ^ f, P | f | (1ULL << s), -beta, -alpha, r0, r1, r2, r3, false, nodes);
        if (v >= beta) return v;
        if (v > best) { best = v; if (v > alpha) alpha = v; }
    }
    if (!moved) {
        if (prev_passed) return terminal_score(P, O);
        return -solve_5_empties(O, P, -beta, -alpha, sqs[0], sqs[1], sqs[2], sqs[3], sqs[4], true, nodes);
    }
    return best;
}

inline int solve_6_empties(uint64_t P, uint64_t O, int alpha, int beta,
                           int sq0, int sq1, int sq2, int sq3, int sq4, int sq5,
                           bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const uint64_t empty = (1ULL << sq0) | (1ULL << sq1) | (1ULL << sq2) |
                           (1ULL << sq3) | (1ULL << sq4) | (1ULL << sq5);
    const auto& m = tables();
    int sqs[6] = {sq0, sq1, sq2, sq3, sq4, sq5};
    int qc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 6; ++i) ++qc[m.sq_quad[sqs[i]]];
    int pri[6];
    for (int i = 0; i < 6; ++i) {
        const int s = sqs[i];
        int p = (qc[m.sq_quad[s]] & 1) ? 16 : 0;
        if ((m.adj4[s] & empty) == 0ULL) p += 32;
        if ((1ULL << s) & CORNER_MASK) p += 8;
        pri[i] = p;
    }
    for (int i = 1; i < 6; ++i) {
        const int ks = sqs[i], kp = pri[i];
        int j = i - 1;
        while (j >= 0 && pri[j] < kp) { sqs[j + 1] = sqs[j]; pri[j + 1] = pri[j]; --j; }
        sqs[j + 1] = ks; pri[j + 1] = kp;
    }

    int best = -65;
    bool moved = false;
    for (int i = 0; i < 6; ++i) {
        const int s = sqs[i];
        if (!(m.adj8[s] & O)) continue;
        const uint64_t f = compute_flips(P, O, s);
        if (!f) continue;
        moved = true;
        int r[5];
        int k = 0;
        for (int j = 0; j < 6; ++j) if (j != i) r[k++] = sqs[j];
        const int v = -solve_5_empties(O ^ f, P | f | (1ULL << s), -beta, -alpha,
                                       r[0], r[1], r[2], r[3], r[4], false, nodes);
        if (v >= beta) return v;
        if (v > best) { best = v; if (v > alpha) alpha = v; }
    }
    if (!moved) {
        if (prev_passed) return terminal_score(P, O);
        return -solve_6_empties(O, P, -beta, -alpha, sqs[0], sqs[1], sqs[2], sqs[3], sqs[4], sqs[5], true, nodes);
    }
    return best;
}

inline int eg_order_score(uint64_t np, uint64_t no, int sq, uint64_t bit,
                          uint64_t parent_occ, uint64_t singletons, uint64_t odd_mask,
                          int killer0, int killer1, int etc_boost) noexcept {
    int sc = etc_boost;
    if (sq == killer0) sc += 12;
    else if (sq == killer1) sc += 6;
    if (bit & singletons) sc += 52;
    else if (bit & odd_mask) sc += 26;
    if (bit & CORNER_MASK) sc += 64;

    const uint64_t om = legal_moves(no, np);
    const int omob = popcnt(om);
    if (omob == 0) {
        sc += 160;
    } else {
        sc -= omob * 32;
        const uint64_t om_c = om & CORNER_MASK;
        if (om_c) sc -= 56 * popcnt(om_c);
    }

    if (bit & (X_SQUARE_MASK | C_SQUARE_MASK)) {
        if ((sq == 9  && !(parent_occ & (1ULL << 0)))  ||
            (sq == 14 && !(parent_occ & (1ULL << 7)))  ||
            (sq == 49 && !(parent_occ & (1ULL << 56))) ||
            (sq == 54 && !(parent_occ & (1ULL << 63)))) {
            sc -= 48;
        } else if (bit & C_SQUARE_MASK) {
            if (((sq == 1  || sq == 8)  && !(parent_occ & (1ULL << 0)))  ||
                ((sq == 6  || sq == 15) && !(parent_occ & (1ULL << 7)))  ||
                ((sq == 48 || sq == 57) && !(parent_occ & (1ULL << 56))) ||
                ((sq == 55 || sq == 62) && !(parent_occ & (1ULL << 63)))) {
                sc -= 20;
            }
        }
    }
    sc += (PSQ[sq] >> 2);
    return sc;
}

template <bool IsWorker, bool CheckStop>
int exact_solve_impl(HopfNNUEEngineCtx& ctx, uint64_t P, uint64_t O,
                     int alpha, int beta, bool prev_passed,
                     uint64_t& nodes, WorkerTTView wtt,
                     StopControl* stop_ctrl, EndgameKillers& killers) noexcept {
    const uint64_t occ = P | O;
    const uint64_t empty = ~occ;
    const int empties = popcnt(empty);

    if (empties <= 6) {
        if (empties == 0) { ++nodes; return terminal_score(P, O); }
        uint64_t e = empty;
        const int sq0 = ctz(e); e &= e - 1ULL;
        if (empties == 1) return solve_1_empty(P, O, sq0, nodes);
        const int sq1 = ctz(e); e &= e - 1ULL;
        if (empties == 2) return solve_2_empties(P, O, alpha, beta, sq0, sq1, prev_passed, nodes);
        const int sq2 = ctz(e); e &= e - 1ULL;
        if (empties == 3) return solve_3_empties(P, O, alpha, beta, sq0, sq1, sq2, prev_passed, nodes);
        const int sq3 = ctz(e); e &= e - 1ULL;
        if (empties == 4) return solve_4_empties(P, O, alpha, beta, sq0, sq1, sq2, sq3, prev_passed, nodes);
        const int sq4 = ctz(e); e &= e - 1ULL;
        if (empties == 5) return solve_5_empties(P, O, alpha, beta, sq0, sq1, sq2, sq3, sq4, prev_passed, nodes);
        const int sq5 = ctz(e);
        if (prev_passed) {
            return solve_6_empties(P, O, alpha, beta, sq0, sq1, sq2, sq3, sq4, sq5, true, nodes);
        }
        const int orig_a6 = alpha, orig_b6 = beta;
        size_t ti6 = 0; uint64_t tl6 = 0;
        DecodedEgTT hit6;
        bool found6 = false;
        if constexpr (!IsWorker) {
            board_hash_pair(P, O, ctx.eg_tt_mask, ti6, tl6);
            found6 = HopfNNUEEngineCtx::eg_tt_probe(ctx.eg_tt.get(), ti6, tl6, 6, hit6);
        } else {
            board_hash_pair(P, O, wtt.mask, ti6, tl6);
            found6 = HopfNNUEEngineCtx::wtt_probe(wtt, ti6, tl6, 6, hit6);
        }
        if (found6) {
            if (hit6.flag == 1) return hit6.score;
            if (hit6.flag == 2 && hit6.score > alpha) alpha = hit6.score;
            else if (hit6.flag == 3 && hit6.score < beta) beta = hit6.score;
            if (alpha >= beta) return hit6.score;
        }
        const int v6 = solve_6_empties(P, O, alpha, beta, sq0, sq1, sq2, sq3, sq4, sq5, false, nodes);
        const uint8_t fl6 = (v6 <= orig_a6) ? 3 : ((v6 >= orig_b6) ? 2 : 1);
        if constexpr (!IsWorker) HopfNNUEEngineCtx::eg_tt_store(ctx.eg_tt.get(), ti6, tl6, v6, 6, fl6, -1);
        else HopfNNUEEngineCtx::wtt_store(wtt, ti6, tl6, v6, 6, fl6, -1);
        return v6;
    }

    if constexpr (CheckStop) {
        if (empties >= 10 && stop_ctrl->poll(nodes)) return alpha;
    }

    ++nodes;

    const uint64_t moves = legal_moves(P, O);
    if (!moves) {
        if (prev_passed) return terminal_score(P, O);
        return -exact_solve_impl<IsWorker, CheckStop>(ctx, O, P, -beta, -alpha, true, nodes, wtt, stop_ctrl, killers);
    }

    if ((moves & (moves - 1ULL)) == 0ULL) {
        const int sq = ctz(moves);
        const uint64_t f = compute_flips(P, O, sq);
        return -exact_solve_impl<IsWorker, CheckStop>(
            ctx, O ^ f, P | f | (1ULL << sq), -beta, -alpha, false, nodes, wtt, stop_ctrl, killers);
    }

    const int orig_alpha = alpha;
    const int orig_beta  = beta;

    int stab_min = -64;
    int stab_max = 64;
    if (empties >= 8 && (occ & CORNER_MASK) != 0ULL) {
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

    const bool use_shared = !IsWorker || (empties >= SHARED_EG_TT_MIN_EMPTIES);
    size_t tt_idx = 0; uint64_t tt_lock = 0;
    int tt_move = -1;
    {
        DecodedEgTT hit;
        bool found = false;
        if (use_shared) {
            board_hash_pair(P, O, ctx.eg_tt_mask, tt_idx, tt_lock);
            found = HopfNNUEEngineCtx::eg_tt_probe(ctx.eg_tt.get(), tt_idx, tt_lock, empties, hit);
            if (!found) tt_move = HopfNNUEEngineCtx::eg_tt_probe_move(ctx.eg_tt.get(), tt_idx, tt_lock);
        } else {
            board_hash_pair(P, O, wtt.mask, tt_idx, tt_lock);
            found = HopfNNUEEngineCtx::wtt_probe(wtt, tt_idx, tt_lock, empties, hit);
            if (!found) tt_move = HopfNNUEEngineCtx::wtt_probe_move(wtt, tt_idx, tt_lock);
        }
        if (found) {
            if (hit.flag == 1) return hit.score;
            if (hit.flag == 2 && hit.score > alpha) alpha = hit.score;
            else if (hit.flag == 3 && hit.score < beta) beta = hit.score;
            if (alpha >= beta) return hit.score;
            tt_move = hit.best_move;
        }
    }

    uint64_t singletons = 0ULL;
    const uint64_t odd_mask = (empties <= 14) ? compute_odd_holes_fast(empty, singletons)
                                              : compute_quadrant_odd_mask(empty);

    int move_list[MAX_MOVES], move_scores[MAX_MOVES];
    uint64_t flip_list[MAX_MOVES];
    int n_moves = 0;
    int best_score = -65;
    int best_sq = -1;

    const bool child_shared = !IsWorker || ((empties - 1) >= SHARED_EG_TT_MIN_EMPTIES);
    const int k0 = (empties < 36) ? static_cast<int>(killers.k[empties][0]) : -1;
    const int k1 = (empties < 36) ? static_cast<int>(killers.k[empties][1]) : -1;

    uint64_t m = moves;
    while (m) {
        const int sq = ctz(m);
        const uint64_t bit = 1ULL << sq;
        const uint64_t f = compute_flips(P, O, sq);
        const uint64_t np = P | f | bit;
        const uint64_t no = O ^ f;

        int etc_boost = 0;
        if (empties >= 11) {
            size_t ci = 0; uint64_t cl = 0;
            DecodedEgTT chit;
            bool cfound = false;
            if (child_shared) {
                board_hash_pair(no, np, ctx.eg_tt_mask, ci, cl);
                cfound = HopfNNUEEngineCtx::eg_tt_probe(ctx.eg_tt.get(), ci, cl, empties - 1, chit);
            } else {
                board_hash_pair(no, np, wtt.mask, ci, cl);
                cfound = HopfNNUEEngineCtx::wtt_probe(wtt, ci, cl, empties - 1, chit);
            }
            if (cfound) {
                const int neg_sc = -static_cast<int>(chit.score);
                if ((chit.flag == 1 || chit.flag == 3) && neg_sc >= beta) {
                    const int clamped = std::clamp(neg_sc, stab_min, stab_max);
                    if (use_shared) HopfNNUEEngineCtx::eg_tt_store(ctx.eg_tt.get(), tt_idx, tt_lock, clamped, empties, 2, sq);
                    else HopfNNUEEngineCtx::wtt_store(wtt, tt_idx, tt_lock, clamped, empties, 2, sq);
                    killers.record(empties, sq);
                    return clamped;
                }
                if ((chit.flag == 1 || chit.flag == 2) && neg_sc <= alpha) {
                    if (neg_sc > best_score) { best_score = neg_sc; best_sq = sq; }
                    m &= m - 1ULL;
                    continue;
                }
                etc_boost = (chit.flag == 1 || chit.flag == 3) ? (3000 + neg_sc * 32) : (-2000 + neg_sc * 32);
            }
        }

        move_list[n_moves] = sq;
        flip_list[n_moves] = f;
        move_scores[n_moves] = (sq == tt_move)
            ? 100000
            : eg_order_score(np, no, sq, bit, occ, singletons, odd_mask, k0, k1, etc_boost);
        ++n_moves;
        m &= m - 1ULL;
    }

    if (n_moves == 0) {
        best_score = std::clamp(best_score, stab_min, stab_max);
        if (use_shared) HopfNNUEEngineCtx::eg_tt_store(ctx.eg_tt.get(), tt_idx, tt_lock, best_score, empties, 3, best_sq);
        else HopfNNUEEngineCtx::wtt_store(wtt, tt_idx, tt_lock, best_score, empties, 3, best_sq);
        return best_score;
    }
    if (best_sq < 0) best_sq = move_list[0];

    for (int i = 0; i < n_moves; ++i) {
        if constexpr (CheckStop) {
            if (empties >= 10 && stop_ctrl->poll(nodes)) return best_score;
        }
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
        const uint64_t np = P | f | (1ULL << sq);
        const uint64_t no = O ^ f;

        int val;
        if (i == 0 || (beta == alpha + 1)) {
            val = -exact_solve_impl<IsWorker, CheckStop>(ctx, no, np, -beta, -alpha, false, nodes, wtt, stop_ctrl, killers);
        } else {
            val = -exact_solve_impl<IsWorker, CheckStop>(ctx, no, np, -alpha - 1, -alpha, false, nodes, wtt, stop_ctrl, killers);
            if (val > alpha && val < beta) {
                if constexpr (CheckStop) {
                    if (stop_ctrl->is_stopped()) return best_score;
                }
                val = -exact_solve_impl<IsWorker, CheckStop>(ctx, no, np, -beta, -val, false, nodes, wtt, stop_ctrl, killers);
            }
        }
        if constexpr (CheckStop) {
            if (stop_ctrl->is_stopped()) return best_score;
        }

        if (val > best_score) {
            best_score = val;
            best_sq = sq;
            if (val > alpha) {
                alpha = val;
                if (alpha >= beta) {
                    killers.record(empties, sq);
                    break;
                }
            }
        }
    }

    if constexpr (CheckStop) {
        if (stop_ctrl->is_stopped()) return best_score;
    }

    best_score = std::clamp(best_score, stab_min, stab_max);
    const uint8_t flag = (best_score <= orig_alpha) ? 3 : ((best_score >= orig_beta) ? 2 : 1);
    if (use_shared) HopfNNUEEngineCtx::eg_tt_store(ctx.eg_tt.get(), tt_idx, tt_lock, best_score, empties, flag, best_sq);
    else HopfNNUEEngineCtx::wtt_store(wtt, tt_idx, tt_lock, best_score, empties, flag, best_sq);
    return best_score;
}

inline int exact_solve_stoppable(HopfNNUEEngineCtx& ctx, uint64_t P, uint64_t O,
                                 int alpha, int beta, bool prev_passed,
                                 uint64_t& nodes, StopControl* stop_ctrl) noexcept {
    EndgameKillers killers;
    if (stop_ctrl) {
        return exact_solve_impl<false, true>(ctx, P, O, alpha, beta, prev_passed, nodes, WorkerTTView{}, stop_ctrl, killers);
    }
    return exact_solve_impl<false, false>(ctx, P, O, alpha, beta, prev_passed, nodes, WorkerTTView{}, nullptr, killers);
}

// ---------------------------------------------------------------------------
// 9. Dedicated Zero-Window WDL Endgame Solver ([-1, 0, +1] Exact Proof)
// ---------------------------------------------------------------------------

inline int wdl_1_empty(uint64_t P, uint64_t O, int sq0, uint64_t& nodes) noexcept {
    ++nodes;
    const uint64_t adj = tables().adj8[sq0];
    if (adj & O) {
        const uint64_t f = compute_flips(P, O, sq0);
        if (f) {
            const int p = popcnt(P) + popcnt(f) + 1;
            return (p > 32) ? 1 : ((p < 32) ? -1 : 0);
        }
    }
    if (adj & P) {
        const uint64_t fo = compute_flips(O, P, sq0);
        if (fo) {
            const int o = popcnt(O) + popcnt(fo) + 1;
            return (o < 32) ? 1 : ((o > 32) ? -1 : 0);
        }
    }
    return terminal_wdl(P, O);
}

inline int wdl_2_empties(uint64_t P, uint64_t O, int alpha, int beta,
                         int sq0, int sq1, bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const auto& m = tables();
    int best = -2;
    bool moved = false;
    if (m.adj8[sq0] & O) {
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) {
            moved = true;
            const int v = -wdl_1_empty(O ^ f0, P | f0 | (1ULL << sq0), sq1, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
    }
    if (m.adj8[sq1] & O) {
        const uint64_t f1 = compute_flips(P, O, sq1);
        if (f1) {
            moved = true;
            const int v = -wdl_1_empty(O ^ f1, P | f1 | (1ULL << sq1), sq0, nodes);
            if (v > best) best = v;
        }
    }
    if (!moved) {
        if (prev_passed) return terminal_wdl(P, O);
        return -wdl_2_empties(O, P, -beta, -alpha, sq0, sq1, true, nodes);
    }
    return best;
}

inline int wdl_3_empties(uint64_t P, uint64_t O, int alpha, int beta,
                         int sq0, int sq1, int sq2, bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const auto& m = tables();
    int best = -2;
    bool moved = false;
    if (m.adj8[sq0] & O) {
        const uint64_t f0 = compute_flips(P, O, sq0);
        if (f0) {
            moved = true;
            const int v = -wdl_2_empties(O ^ f0, P | f0 | (1ULL << sq0), -beta, -alpha, sq1, sq2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
    }
    if (m.adj8[sq1] & O) {
        const uint64_t f1 = compute_flips(P, O, sq1);
        if (f1) {
            moved = true;
            const int v = -wdl_2_empties(O ^ f1, P | f1 | (1ULL << sq1), -beta, -alpha, sq0, sq2, false, nodes);
            if (v >= beta) return v;
            if (v > best) { best = v; if (v > alpha) alpha = v; }
        }
    }
    if (m.adj8[sq2] & O) {
        const uint64_t f2 = compute_flips(P, O, sq2);
        if (f2) {
            moved = true;
            const int v = -wdl_2_empties(O ^ f2, P | f2 | (1ULL << sq2), -beta, -alpha, sq0, sq1, false, nodes);
            if (v > best) best = v;
        }
    }
    if (!moved) {
        if (prev_passed) return terminal_wdl(P, O);
        return -wdl_3_empties(O, P, -beta, -alpha, sq0, sq1, sq2, true, nodes);
    }
    return best;
}

inline int wdl_4_empties(uint64_t P, uint64_t O, int alpha, int beta,
                         int sq0, int sq1, int sq2, int sq3, bool prev_passed, uint64_t& nodes) noexcept {
    ++nodes;
    const uint64_t empty = (1ULL << sq0) | (1ULL << sq1) | (1ULL << sq2) | (1ULL << sq3);
    const auto& m = tables();
    int sqs[4] = {sq0, sq1, sq2, sq3};
    int qc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) ++qc[m.sq_quad[sqs[i]]];
    int pri[4];
    for (int i = 0; i < 4; ++i) {
        const int s = sqs[i];
        int p = (qc[m.sq_quad[s]] & 1) ? 16 : 0;
        if ((m.adj4[s] & empty) == 0ULL) p += 32;
        if ((1ULL << s) & CORNER_MASK) p += 8;
        pri[i] = p;
    }
    for (int i = 1; i < 4; ++i) {
        const int ks = sqs[i], kp = pri[i];
        int j = i - 1;
        while (j >= 0 && pri[j] < kp) { sqs[j + 1] = sqs[j]; pri[j + 1] = pri[j]; --j; }
        sqs[j + 1] = ks; pri[j + 1] = kp;
    }
    int best = -2;
    bool moved = false;
    for (int i = 0; i < 4; ++i) {
        const int s = sqs[i];
        if (!(m.adj8[s] & O)) continue;
        const uint64_t f = compute_flips(P, O, s);
        if (!f) continue;
        moved = true;
        int r0, r1, r2;
        if (i == 0)      { r0 = sqs[1]; r1 = sqs[2]; r2 = sqs[3]; }
        else if (i == 1) { r0 = sqs[0]; r1 = sqs[2]; r2 = sqs[3]; }
        else if (i == 2) { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[3]; }
        else             { r0 = sqs[0]; r1 = sqs[1]; r2 = sqs[2]; }
        const int v = -wdl_3_empties(O ^ f, P | f | (1ULL << s), -beta, -alpha, r0, r1, r2, false, nodes);
        if (v >= beta) return v;
        if (v > best) { best = v; if (v > alpha) alpha = v; }
    }
    if (!moved) {
        if (prev_passed) return terminal_wdl(P, O);
        return -wdl_4_empties(O, P, -beta, -alpha, sqs[0], sqs[1], sqs[2], sqs[3], true, nodes);
    }
    return best;
}

template <bool IsWorker, bool CheckStop>
int wdl_solve_impl(HopfNNUEEngineCtx& ctx, uint64_t P, uint64_t O,
                   int alpha, int beta, bool prev_passed,
                   uint64_t& nodes, WorkerTTView wtt,
                   StopControl* stop_ctrl, EndgameKillers& killers) noexcept {
    const uint64_t occ = P | O;
    const uint64_t empty = ~occ;
    const int empties = popcnt(empty);

    if (empties <= 4) {
        if (empties == 0) { ++nodes; return terminal_wdl(P, O); }
        uint64_t e = empty;
        const int sq0 = ctz(e); e &= e - 1ULL;
        if (empties == 1) return wdl_1_empty(P, O, sq0, nodes);
        const int sq1 = ctz(e); e &= e - 1ULL;
        if (empties == 2) return wdl_2_empties(P, O, alpha, beta, sq0, sq1, prev_passed, nodes);
        const int sq2 = ctz(e); e &= e - 1ULL;
        if (empties == 3) return wdl_3_empties(P, O, alpha, beta, sq0, sq1, sq2, prev_passed, nodes);
        const int sq3 = ctz(e);
        return wdl_4_empties(P, O, alpha, beta, sq0, sq1, sq2, sq3, prev_passed, nodes);
    }

    if constexpr (CheckStop) {
        if (empties >= 10 && stop_ctrl->poll(nodes)) return alpha;
    }

    ++nodes;
    const uint64_t moves = legal_moves(P, O);
    if (!moves) {
        if (prev_passed) return terminal_wdl(P, O);
        return -wdl_solve_impl<IsWorker, CheckStop>(ctx, O, P, -beta, -alpha, true, nodes, wtt, stop_ctrl, killers);
    }
    if ((moves & (moves - 1ULL)) == 0ULL) {
        const int sq = ctz(moves);
        const uint64_t f = compute_flips(P, O, sq);
        return -wdl_solve_impl<IsWorker, CheckStop>(
            ctx, O ^ f, P | f | (1ULL << sq), -beta, -alpha, false, nodes, wtt, stop_ctrl, killers);
    }

    const int orig_alpha = alpha;
    const int orig_beta  = beta;

    int stab_min = -1;
    int stab_max = 1;
    if (empties >= 8 && (occ & CORNER_MASK) != 0ULL) {
        uint64_t sp = 0ULL, so = 0ULL;
        compute_stable_both(P, O, occ, sp, so);
        const int csp = popcnt(sp);
        const int cso = popcnt(so);
        if (csp >= 33) return 1;
        if (cso >= 33) return -1;
        if (csp == 32 && cso == 32) return 0;
        if (csp >= 32) { stab_min = 0; if (0 >= beta) return 0; if (0 > alpha) alpha = 0; }
        if (cso >= 32) { stab_max = 0; if (0 <= alpha) return 0; if (0 < beta) beta = 0; }
        if (alpha >= beta) return alpha;
    }

    const bool use_shared = !IsWorker || (empties >= SHARED_EG_TT_MIN_EMPTIES);
    size_t tt_idx = 0; uint64_t tt_lock = 0;
    int tt_move = -1;
    if (empties >= 6) {
        DecodedEgTT hit;
        bool found = false;
        if (use_shared) {
            board_hash_pair(P, O, ctx.wdl_tt_mask, tt_idx, tt_lock);
            found = HopfNNUEEngineCtx::eg_tt_probe(ctx.wdl_tt.get(), tt_idx, tt_lock, empties, hit);
            if (!found) tt_move = HopfNNUEEngineCtx::eg_tt_probe_move(ctx.wdl_tt.get(), tt_idx, tt_lock);
        } else {
            board_hash_pair(P, O, wtt.mask, tt_idx, tt_lock);
            found = HopfNNUEEngineCtx::wtt_probe(wtt, tt_idx, tt_lock, empties, hit);
            if (!found) tt_move = HopfNNUEEngineCtx::wtt_probe_move(wtt, tt_idx, tt_lock);
        }
        if (found) {
            if (hit.flag == 1) return hit.score;
            if (hit.flag == 2 && hit.score > alpha) alpha = hit.score;
            else if (hit.flag == 3 && hit.score < beta) beta = hit.score;
            if (alpha >= beta) return hit.score;
            tt_move = hit.best_move;
        }
    }

    uint64_t singletons = 0ULL;
    const uint64_t odd_mask = (empties <= 14) ? compute_odd_holes_fast(empty, singletons)
                                              : compute_quadrant_odd_mask(empty);

    int move_list[MAX_MOVES], move_scores[MAX_MOVES];
    uint64_t flip_list[MAX_MOVES];
    int n_moves = 0;
    int best_score = -2;
    int best_sq = -1;
    const bool child_shared = !IsWorker || ((empties - 1) >= SHARED_EG_TT_MIN_EMPTIES);
    const int k0 = (empties < 36) ? static_cast<int>(killers.k[empties][0]) : -1;
    const int k1 = (empties < 36) ? static_cast<int>(killers.k[empties][1]) : -1;

    uint64_t m = moves;
    while (m) {
        const int sq = ctz(m);
        const uint64_t bit = 1ULL << sq;
        const uint64_t f = compute_flips(P, O, sq);
        const uint64_t np = P | f | bit;
        const uint64_t no = O ^ f;

        int etc_boost = 0;
        if (empties >= 11) {
            size_t ci = 0; uint64_t cl = 0;
            DecodedEgTT chit;
            bool cfound = false;
            if (child_shared) {
                board_hash_pair(no, np, ctx.wdl_tt_mask, ci, cl);
                cfound = HopfNNUEEngineCtx::eg_tt_probe(ctx.wdl_tt.get(), ci, cl, empties - 1, chit);
            } else {
                board_hash_pair(no, np, wtt.mask, ci, cl);
                cfound = HopfNNUEEngineCtx::wtt_probe(wtt, ci, cl, empties - 1, chit);
            }
            if (cfound) {
                const int neg_sc = -static_cast<int>(chit.score);
                if ((chit.flag == 1 || chit.flag == 3) && neg_sc >= beta) {
                    const int clamped = std::clamp(neg_sc, stab_min, stab_max);
                    if (use_shared) HopfNNUEEngineCtx::eg_tt_store(ctx.wdl_tt.get(), tt_idx, tt_lock, clamped, empties, 2, sq);
                    else HopfNNUEEngineCtx::wtt_store(wtt, tt_idx, tt_lock, clamped, empties, 2, sq);
                    killers.record(empties, sq);
                    return clamped;
                }
                if ((chit.flag == 1 || chit.flag == 2) && neg_sc <= alpha) {
                    if (neg_sc > best_score) { best_score = neg_sc; best_sq = sq; }
                    m &= m - 1ULL;
                    continue;
                }
                etc_boost = (chit.flag == 1 || chit.flag == 3) ? 2000 : -2000;
            }
        }

        move_list[n_moves] = sq;
        flip_list[n_moves] = f;
        move_scores[n_moves] = (sq == tt_move)
            ? 100000
            : eg_order_score(np, no, sq, bit, occ, singletons, odd_mask, k0, k1, etc_boost);
        ++n_moves;
        m &= m - 1ULL;
    }

    if (n_moves == 0) {
        best_score = std::clamp(best_score, stab_min, stab_max);
        if (empties >= 6) {
            if (use_shared) HopfNNUEEngineCtx::eg_tt_store(ctx.wdl_tt.get(), tt_idx, tt_lock, best_score, empties, 3, best_sq);
            else HopfNNUEEngineCtx::wtt_store(wtt, tt_idx, tt_lock, best_score, empties, 3, best_sq);
        }
        return best_score;
    }
    if (best_sq < 0) best_sq = move_list[0];

    for (int i = 0; i < n_moves; ++i) {
        if constexpr (CheckStop) {
            if (empties >= 10 && stop_ctrl->poll(nodes)) return best_score;
        }
        int best_idx = i;
        for (int j = i + 1; j < n_moves; ++j) if (move_scores[j] > move_scores[best_idx]) best_idx = j;
        if (best_idx != i) {
            std::swap(move_list[i], move_list[best_idx]);
            std::swap(flip_list[i], flip_list[best_idx]);
            std::swap(move_scores[i], move_scores[best_idx]);
        }
        const int sq = move_list[i];
        const uint64_t f = flip_list[i];
        const int val = -wdl_solve_impl<IsWorker, CheckStop>(
            ctx, O ^ f, P | f | (1ULL << sq), -beta, -alpha, false, nodes, wtt, stop_ctrl, killers);
        if constexpr (CheckStop) {
            if (stop_ctrl->is_stopped()) return best_score;
        }
        if (val > best_score) {
            best_score = val;
            best_sq = sq;
            if (val > alpha) {
                alpha = val;
                if (alpha >= beta) {
                    killers.record(empties, sq);
                    break;
                }
            }
        }
    }

    if constexpr (CheckStop) {
        if (stop_ctrl->is_stopped()) return best_score;
    }
    best_score = std::clamp(best_score, stab_min, stab_max);
    if (empties >= 6) {
        const uint8_t flag = (best_score <= orig_alpha) ? 3 : ((best_score >= orig_beta) ? 2 : 1);
        if (use_shared) HopfNNUEEngineCtx::eg_tt_store(ctx.wdl_tt.get(), tt_idx, tt_lock, best_score, empties, flag, best_sq);
        else HopfNNUEEngineCtx::wtt_store(wtt, tt_idx, tt_lock, best_score, empties, flag, best_sq);
    }
    return best_score;
}

// Root exact endgame solver with NNUE-guided aspiration window & YBWC multi-threading
int exact_solve_root(HopfNNUEEngineCtx& ctx, uint64_t P, uint64_t O,
                     const int* ordered_moves, const uint64_t* ordered_flips, int n_moves,
                     int score_hint_discs, bool use_hint, int num_threads,
                     StopControl* stop_ctrl, int& out_best_sq, uint64_t& nodes) {
    const int empties = 64 - popcnt(P | O);
    if (n_moves <= 0) {
        out_best_sq = -1;
        return terminal_score(P, O);
    }
    if (n_moves == 1) {
        const int sq = ordered_moves[0];
        const uint64_t f = ordered_flips[0];
        out_best_sq = sq;
        return -exact_solve_stoppable(ctx, O ^ f, P | f | (1ULL << sq), -64, 64, false, nodes, stop_ctrl);
    }

    int mvs[MAX_MOVES];
    uint64_t fls[MAX_MOVES];
    for (int i = 0; i < n_moves; ++i) {
        mvs[i] = ordered_moves[i];
        fls[i] = ordered_flips[i];
    }

    const int eff_threads = std::clamp(num_threads, 1, MAX_THREADS);
    const bool use_mt = (eff_threads > 1 && empties >= 15);
    ScopedThreadPool pool;
    if (use_mt) {
        for (int w = 0; w < eff_threads; ++w) (void)ctx.get_eg_worker_tt(w);
    }

    auto search_window = [&](int wa, int wb, int& w_best_sq) -> int {
        // YBWC Step 1: search move 0 first
        const int sq0 = mvs[0];
        const uint64_t f0 = fls[0];
        const int v0 = -exact_solve_stoppable(ctx, O ^ f0, P | f0 | (1ULL << sq0), -wb, -wa, false, nodes, stop_ctrl);
        if (stop_ctrl && stop_ctrl->is_stopped()) { w_best_sq = sq0; return v0; }

        int best_sc = v0;
        int best_mv = sq0;
        int alpha = std::max(wa, v0);
        if (alpha >= wb) { w_best_sq = best_mv; return best_sc; }

        if (!use_mt) {
            for (int i = 1; i < n_moves; ++i) {
                if (stop_ctrl && stop_ctrl->poll(nodes)) break;
                const int sq = mvs[i];
                const uint64_t f = fls[i];
                const uint64_t np = P | f | (1ULL << sq);
                const uint64_t no = O ^ f;
                int val = -exact_solve_stoppable(ctx, no, np, -alpha - 1, -alpha, false, nodes, stop_ctrl);
                if (val > alpha && val < wb) {
                    if (stop_ctrl && stop_ctrl->is_stopped()) break;
                    val = -exact_solve_stoppable(ctx, no, np, -wb, -val, false, nodes, stop_ctrl);
                }
                if (stop_ctrl && stop_ctrl->is_stopped()) break;
                if (val > best_sc) {
                    best_sc = val;
                    best_mv = sq;
                    if (val > alpha) {
                        alpha = val;
                        if (alpha >= wb) break;
                    }
                }
            }
            w_best_sq = best_mv;
            return best_sc;
        }

        // Parallel YBWC over younger brothers [1..n_moves-1]
        const int n_workers = std::min(eff_threads, n_moves - 1);
        std::atomic<int> next_idx{1};
        std::atomic<int> shared_alpha{alpha};
        std::atomic<int> best_sc_atomic{best_sc};
        std::atomic<uint64_t> par_nodes{0};
        StopControl local_stop;
        local_stop.parent = stop_ctrl;
        std::mutex res_mtx;

        pool.dispatch(n_workers, [&](int w) {
            uint64_t local_nodes = 0;
            WorkerTTView wtt = ctx.get_eg_worker_tt(w);
            EndgameKillers killers;
            while (!local_stop.is_stopped()) {
                const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_moves) break;
                int cur_a = shared_alpha.load(std::memory_order_acquire);
                if (cur_a >= wb) {
                    local_stop.stop.store(true, std::memory_order_release);
                    break;
                }
                const int sq = mvs[i];
                const uint64_t f = fls[i];
                const uint64_t np = P | f | (1ULL << sq);
                const uint64_t no = O ^ f;

                int val = -exact_solve_impl<true, true>(ctx, no, np, -cur_a - 1, -cur_a, false, local_nodes, wtt, &local_stop, killers);
                if (local_stop.is_stopped()) break;
                if (val > cur_a && val < wb) {
                    cur_a = shared_alpha.load(std::memory_order_acquire);
                    if (cur_a >= wb) {
                        local_stop.stop.store(true, std::memory_order_release);
                        break;
                    }
                    if (val > cur_a) {
                        val = -exact_solve_impl<true, true>(ctx, no, np, -wb, -cur_a, false, local_nodes, wtt, &local_stop, killers);
                        if (local_stop.is_stopped()) break;
                    }
                }
                if (val > best_sc_atomic.load(std::memory_order_relaxed)) {
                    std::lock_guard<std::mutex> lk(res_mtx);
                    if (val > best_sc) {
                        best_sc = val;
                        best_mv = sq;
                        best_sc_atomic.store(val, std::memory_order_relaxed);
                        if (val > shared_alpha.load(std::memory_order_relaxed)) {
                            shared_alpha.store(val, std::memory_order_release);
                        }
                        if (val >= wb) {
                            local_stop.stop.store(true, std::memory_order_release);
                        }
                    }
                }
            }
            par_nodes.fetch_add(local_nodes, std::memory_order_relaxed);
        });
        nodes += par_nodes.load(std::memory_order_relaxed);
        w_best_sq = best_mv;
        return best_sc;
    };

    int best_sq = mvs[0];
    int score = 0;

    if (empties >= 12 && use_hint) {
        int center = std::clamp(score_hint_discs, -62, 62) & ~1;
        int delta = 3;
        while (true) {
            const int wa = std::max(-64, center - delta);
            const int wb = std::min(64, center + delta);
            score = search_window(wa, wb, best_sq);
            if (stop_ctrl && stop_ctrl->is_stopped()) { out_best_sq = best_sq; return score; }
            if ((score > wa || wa == -64) && (score < wb || wb == 64)) break;
            for (int i = 1; i < n_moves; ++i) {
                if (mvs[i] == best_sq) {
                    std::swap(mvs[0], mvs[i]);
                    std::swap(fls[0], fls[i]);
                    break;
                }
            }
            center = ((score <= wa) ? std::max(-64, score - delta) : std::min(64, score + delta)) & ~1;
            delta = (delta < 18) ? (delta * 3) : 64;
        }
    } else {
        score = search_window(-64, 64, best_sq);
    }

    if (!(stop_ctrl && stop_ctrl->is_stopped()) && empties >= 7) {
        size_t ti = 0; uint64_t tl = 0;
        board_hash_pair(P, O, ctx.eg_tt_mask, ti, tl);
        HopfNNUEEngineCtx::eg_tt_store(ctx.eg_tt.get(), ti, tl, score, empties, 1, best_sq);
    }
    out_best_sq = best_sq;
    return score;
}

// ---------------------------------------------------------------------------
// 10. Championship Midgame PVS + Multi-ProbCut + LMR + Lazy Accumulator
// ---------------------------------------------------------------------------

struct SearchWorker {
    HopfNNUEEngineCtx& ctx;
    AccState stack[MAX_PLY + 4];
    int8_t   killers[MAX_PLY + 4][2];
    int32_t  history[2][64];
    uint64_t nodes = 0;
    uint8_t  tt_age = 1;
    bool     use_mpc = true;
    double   mpc_z = 1.5;
    uint8_t  mpc_level = 0;
    int      exact_empties = 20;
    StopControl* stop_ctrl = nullptr;
    int      thread_id = 0;
    bool     allow_abort = true;

    explicit SearchWorker(HopfNNUEEngineCtx& c) noexcept : ctx(c) {
        std::memset(killers, -1, sizeof(killers));
        std::memset(history, 0, sizeof(history));
    }

    inline void record_killer(int ply, int sq) noexcept {
        if (ply >= 0 && ply < MAX_PLY && sq >= 0) {
            const int8_t s = static_cast<int8_t>(sq);
            if (killers[ply][0] != s) {
                killers[ply][1] = killers[ply][0];
                killers[ply][0] = s;
            }
        }
    }

    inline void record_history(int stm, int sq, int depth) noexcept {
        if (sq >= 0 && sq < 64) {
            int32_t& h = history[stm & 1][sq];
            h += depth * depth;
            if (h > 32768) {
                for (int s = 0; s < 64; ++s) history[stm & 1][s] >>= 1;
            }
        }
    }

    // Core PVS with lazy accumulator refresh, 4-way lockless TT, MPC, LMR, exact endgame leaf switch
    int32_t pvs(int acc_idx, int stm, int depth, int32_t alpha, int32_t beta,
                bool prev_passed, int ply, bool expected_cut) noexcept {
        if (allow_abort && stop_ctrl && depth >= 2 && stop_ctrl->poll(nodes)) {
            return alpha;
        }

        const uint64_t B = stack[acc_idx].B;
        const uint64_t W = stack[acc_idx].W;
        const uint64_t P = (stm == 0) ? B : W;
        const uint64_t O = (stm == 0) ? W : B;
        const int empties = 64 - stack[acc_idx].discs;

        // 1. Exact endgame switch inside midgame tree ONLY for fast exact leaves
        //    (empties <= 6: unrolled zero-TT ~350ns, or when search horizon reaches game end!)
        if (exact_empties > 0 && empties <= exact_empties && (empties <= 6 || depth >= empties)) {
            int a_disc = std::clamp<int>(alpha >> 8, -64, 64);
            int b_disc = std::clamp<int>((beta + 255) >> 8, -64, 64);
            if (a_disc >= b_disc) {
                if (b_disc < 64) b_disc = a_disc + 1;
                else a_disc = b_disc - 1;
            }
            const int sc = exact_solve_stoppable(
                ctx, P, O, a_disc, b_disc, prev_passed, nodes, allow_abort ? stop_ctrl : nullptr);
            return static_cast<int32_t>(sc) * SCORE_SCALE;
        }

        // 2. Leaf evaluation (depth <= 0): lazily refresh AccState and run AVX2 Hopf-NNUE!
        if (depth <= 0 || ply >= MAX_PLY) {
            ++nodes;
            if (empties == 0) return static_cast<int32_t>(terminal_score(P, O)) * SCORE_SCALE;
            ensure_acc_valid(ctx.net, stack, acc_idx);
            return eval_state(ctx.net, stack[acc_idx], stm);
        }

        const uint64_t moves = legal_moves(P, O);
        if (!moves) {
            if (prev_passed || legal_moves(O, P) == 0ULL) {
                ++nodes;
                return static_cast<int32_t>(terminal_score(P, O)) * SCORE_SCALE;
            }
            // Pass does NOT modify board or accumulator!
            return -pvs(acc_idx, stm ^ 1, depth, -beta, -alpha, true, ply + 1, !expected_cut);
        }

        ++nodes;

        const bool is_pv = (beta - alpha) > 1;
        const int32_t orig_alpha = alpha;
        const int32_t orig_beta  = beta;

        // 3. Probe lockless 4-way Midgame TT (before touching AccState!)
        int tt_move = -1;
        if (ply > 0) {
            DecodedMidTT hit;
            if (ctx.mid_tt_probe(P, O, hit)) {
                tt_move = hit.best_move;
                const bool mpc_ok = (hit.mpc_level == 0) ||
                                    (mpc_level > 0 && hit.mpc_level >= mpc_level);
                if (hit.depth >= depth && mpc_ok) {
                    const int32_t sc = static_cast<int32_t>(hit.score_q8);
                    if (!is_pv) {
                        if (hit.bound == 1) return sc;
                        if (hit.bound == 2 && sc >= beta) return sc;
                        if (hit.bound == 3 && sc <= alpha) return sc;
                    } else if (hit.bound == 1 && hit.mpc_level == 0) {
                        return sc;
                    }
                }
            }
        }

        // Internal Iterative Reduction (IIR) on deep cut nodes with no TT move
        if (!is_pv && tt_move < 0 && depth >= 6) {
            --depth;
        } else if (is_pv && tt_move < 0 && depth >= 6 && ply > 0) {
            // Quick PV Internal Iterative Deepening to put true PV move first!
            (void)pvs(acc_idx, stm, depth - 3, alpha, beta, prev_passed, ply, false);
            if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return alpha;
            DecodedMidTT iid_hit;
            if (ctx.mid_tt_probe(P, O, iid_hit)) tt_move = iid_hit.best_move;
        }

        // 4. Multi-Stage ProbCut (MPC) at non-PV nodes (depth >= 2, non-terminal/non-mate bounds)
        if (use_mpc && !is_pv && !prev_passed && ply > 0 && depth >= 2 && depth < MAX_MPC_DEPTH &&
            std::abs(beta) < 15000 && std::abs(alpha) < 15000) {
            const int stage = (stack[acc_idx].discs <= 4) ? 0 : std::min(14, (stack[acc_idx].discs - 4) >> 2);
            const MpcBucket& bk = ctx.net.mpc_lookup[stage][depth];
            for (int mi = 0; mi < bk.count; ++mi) {
                const MpcEntry& e = bk.entries[mi];
                const int d_sh = static_cast<int>(e.d_shallow);
                if (d_sh >= depth) continue;
                const double inv_a = 1.0 / static_cast<double>(e.a);
                const double b_q8  = static_cast<double>(e.b) * static_cast<double>(SCORE_SCALE);
                const double z_sig_q8 = mpc_z * static_cast<double>(e.sigma) * static_cast<double>(SCORE_SCALE);

                const int32_t beta_cut  = static_cast<int32_t>(std::llround((static_cast<double>(beta)  - b_q8 + z_sig_q8) * inv_a));
                const int32_t alpha_cut = static_cast<int32_t>(std::llround((static_cast<double>(alpha) - b_q8 - z_sig_q8) * inv_a));

                if (d_sh == 0) {
                    // Static 0-ply ProbCut: ONE eval_state tests BOTH beta_cut and alpha_cut!
                    ensure_acc_valid(ctx.net, stack, acc_idx);
                    const int32_t ev = eval_state(ctx.net, stack[acc_idx], stm);
                    if (beta_cut <= SCORE_CLAMP_Q8 && ev >= beta_cut) {
                        ctx.mid_tt_store(P, O, beta, depth, 2, tt_age, tt_move, mpc_level);
                        return beta;
                    }
                    if (alpha_cut >= -SCORE_CLAMP_Q8 && ev <= alpha_cut) {
                        ctx.mid_tt_store(P, O, alpha, depth, 3, tt_age, tt_move, mpc_level);
                        return alpha;
                    }
                    continue;
                }

                // Direction-aware single-probe MPC (avoids redundant double probes at ALL nodes!)
                if (expected_cut) {
                    if (beta_cut <= SCORE_CLAMP_Q8 && beta_cut > -SCORE_CLAMP_Q8) {
                        const int32_t v = pvs(acc_idx, stm, d_sh, beta_cut - 1, beta_cut, false, ply, true);
                        if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return alpha;
                        if (v >= beta_cut) {
                            ctx.mid_tt_store(P, O, beta, depth, 2, tt_age, tt_move, mpc_level);
                            return beta;
                        }
                        // Free opportunistic fail-low proof from fail-soft upper bound!
                        if (alpha_cut >= -SCORE_CLAMP_Q8 && v <= alpha_cut) {
                            ctx.mid_tt_store(P, O, alpha, depth, 3, tt_age, tt_move, mpc_level);
                            return alpha;
                        }
                    }
                } else {
                    if (alpha_cut >= -SCORE_CLAMP_Q8 && alpha_cut < SCORE_CLAMP_Q8) {
                        const int32_t v = pvs(acc_idx, stm, d_sh, alpha_cut, alpha_cut + 1, false, ply, false);
                        if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return alpha;
                        if (v <= alpha_cut) {
                            ctx.mid_tt_store(P, O, alpha, depth, 3, tt_age, tt_move, mpc_level);
                            return alpha;
                        }
                        // Free opportunistic fail-high proof from fail-soft lower bound!
                        if (beta_cut <= SCORE_CLAMP_Q8 && v >= beta_cut) {
                            ctx.mid_tt_store(P, O, beta, depth, 2, tt_age, tt_move, mpc_level);
                            return beta;
                        }
                    }
                }
            }
        }

        // 5. Staged Move Search: Try TT Move FIRST (before any ETC/NNUE/L-delta move ordering!)
        //    80%+ of CUT nodes fail high on tt_move and skip ALL move-ordering overhead!
        const int child_idx = acc_idx + 1;
        int32_t best_score = -INF_Q8;
        int best_sq = -1;
        uint64_t rem_moves = moves;
        int searched_count = 0;

        if (depth >= 2 && tt_move >= 0 && ((moves >> tt_move) & 1ULL)) {
            const int sq = tt_move;
            const uint64_t bit = 1ULL << sq;
            const uint64_t f = compute_flips(P, O, sq);
            AccState& child = stack[child_idx];
            if (stm == 0) {
                child.B = B | bit | f;
                child.W = W ^ f;
            } else {
                child.W = W | bit | f;
                child.B = B ^ f;
            }
            child.discs = stack[acc_idx].discs + 1;
            child.move_sq = sq;
            child.move_flips = f;
            child.move_stm = stm;
            child.valid = false;

            const int32_t val = -pvs(child_idx, stm ^ 1, depth - 1, -beta, -alpha, false, ply + 1, !expected_cut);
            if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return val;

            best_score = val;
            best_sq = sq;
            searched_count = 1;
            if (val > alpha) {
                alpha = val;
                if (alpha >= beta) {
                    record_killer(ply, sq);
                    record_history(stm, sq, depth);
                    ctx.mid_tt_store(P, O, best_score, depth, 2, tt_age, best_sq, mpc_level);
                    return best_score;
                }
            }
            rem_moves ^= bit;
        }

        if (rem_moves == 0ULL) {
            const uint8_t bound = (best_score <= orig_alpha) ? 3 : ((best_score >= orig_beta) ? 2 : 1);
            ctx.mid_tt_store(P, O, best_score, depth, bound, tt_age, best_sq, mpc_level);
            return best_score;
        }

        // 6. Enumerate Remaining Moves + Midgame ETC + Multi-Tier Move Ordering
        const bool multi_rem    = ((rem_moves & (rem_moves - 1ULL)) != 0ULL);
        const bool use_etc      = (depth >= 3 && (multi_rem || searched_count > 0));
        const bool use_l_order  = (depth >= 2 && depth < 6 && multi_rem);
        const bool use_nn_order = (depth >= 6 && multi_rem);
        if (use_l_order || use_nn_order) {
            ensure_acc_valid(ctx.net, stack, acc_idx);
        }

        int      move_list[MAX_MOVES];
        uint64_t flip_list[MAX_MOVES];
        int32_t  move_scores[MAX_MOVES];
        int      n_moves = 0;

        const int k0 = (ply < MAX_PLY) ? static_cast<int>(killers[ply][0]) : -1;
        const int k1 = (ply < MAX_PLY) ? static_cast<int>(killers[ply][1]) : -1;
        const uint64_t occ = P | O;

        uint64_t m = rem_moves;
        while (m) {
            const int sq = ctz(m);
            m &= m - 1ULL;
            const uint64_t bit = 1ULL << sq;
            const uint64_t f = compute_flips(P, O, sq);
            const uint64_t np = P | f | bit;
            const uint64_t no = O ^ f;

            // Midgame Enhanced Transposition Cutoff (ETC) + Child TT Ordering
            int32_t etc_score = 0;
            bool has_etc_hit = false;
            if (use_etc) {
                DecodedMidTT chit;
                if (ctx.mid_tt_probe(no, np, chit)) {
                    const int32_t neg_sc = -static_cast<int32_t>(chit.score_q8);
                    const bool c_mpc_ok = (chit.mpc_level == 0) ||
                                          (mpc_level > 0 && chit.mpc_level >= mpc_level);
                    if (!is_pv && chit.depth >= depth - 1 && c_mpc_ok &&
                        (chit.bound == 1 || chit.bound == 3) && neg_sc >= beta) {
                        const int32_t ret = std::clamp<int32_t>(neg_sc, -SCORE_CLAMP_Q8, SCORE_CLAMP_Q8);
                        ctx.mid_tt_store(P, O, ret, depth, 2, tt_age, sq, mpc_level);
                        record_killer(ply, sq);
                        record_history(stm, sq, depth);
                        return ret;
                    }
                    has_etc_hit = (chit.depth >= 1);
                    if (chit.bound == 1 || chit.bound == 3) {
                        etc_score = 300000 + neg_sc * 16 + static_cast<int32_t>(chit.depth) * 1024;
                    } else {
                        etc_score = 100000 + neg_sc * 16;
                    }
                }
            }

            move_list[n_moves] = sq;
            flip_list[n_moves] = f;

            int32_t sc = 0;
            if (sq == tt_move) {
                sc = 10000000;
            } else if (has_etc_hit) {
                sc = etc_score;
                if (sq == k0) sc += 4000;
                else if (sq == k1) sc += 2000;
            } else {
                if (sq == k0) sc += 8000;
                else if (sq == k1) sc += 4000;
                if (bit & CORNER_MASK) sc += 6000;
                sc += history[stm & 1][sq];

                if (use_nn_order) {
                    // Full 1-ply Hopf-NNUE ordering at deep nodes (depth >= 6): <1% cost, huge b_eff drop!
                    AccState& tmp_c = stack[child_idx];
                    if (stm == 0) { tmp_c.B = np; tmp_c.W = no; }
                    else          { tmp_c.W = np; tmp_c.B = no; }
                    tmp_c.discs = stack[acc_idx].discs + 1;
                    push_move_acc(ctx.net, stack[acc_idx], tmp_c, sq, f, stm);
                    sc += (-eval_state(ctx.net, tmp_c, stm ^ 1)) * 8;
                    ++nodes;
                } else if (use_l_order) {
                    sc += fast_lin_delta_stm(ctx.net, stack[acc_idx], sq, f, stm) * 4;
                    const uint64_t om = legal_moves(no, np);
                    sc -= popcnt(om) * 144;
                    if (om & CORNER_MASK) sc -= 2400;
                } else {
                    sc += static_cast<int32_t>(PSQ[sq]) * 16;
                    if (bit & (X_SQUARE_MASK | C_SQUARE_MASK)) {
                        if ((sq == 9  && !(occ & (1ULL << 0)))  ||
                            (sq == 14 && !(occ & (1ULL << 7)))  ||
                            (sq == 49 && !(occ & (1ULL << 56))) ||
                            (sq == 54 && !(occ & (1ULL << 63)))) {
                            sc -= 2500;
                        }
                    }
                }
            }
            move_scores[n_moves] = sc;
            ++n_moves;
        }

        // 7. Search Remaining Children (PVS + Progressive LMR)
        if (best_sq < 0) best_sq = move_list[0];

        for (int i = 0; i < n_moves; ++i) {
            // Lazy selection sort
            int bi = i;
            for (int j = i + 1; j < n_moves; ++j) {
                if (move_scores[j] > move_scores[bi]) bi = j;
            }
            if (bi != i) {
                std::swap(move_list[i], move_list[bi]);
                std::swap(flip_list[i], flip_list[bi]);
                std::swap(move_scores[i], move_scores[bi]);
            }

            const int sq = move_list[i];
            const uint64_t f = flip_list[i];
            const uint64_t bit = 1ULL << sq;
            const int move_ord = searched_count + i;

            // Lazy make_move: update bitboards + move descriptor only (~1ns!)
            AccState& child = stack[child_idx];
            if (stm == 0) {
                child.B = B | bit | f;
                child.W = W ^ f;
            } else {
                child.W = W | bit | f;
                child.B = B ^ f;
            }
            child.discs = stack[acc_idx].discs + 1;
            child.move_sq = sq;
            child.move_flips = f;
            child.move_stm = stm;
            child.valid = false;

            int32_t val;
            if (move_ord == 0 || depth <= 1) {
                val = -pvs(child_idx, stm ^ 1, depth - 1, -beta, -alpha, false, ply + 1, !expected_cut);
            } else {
                const bool do_lmr = (!is_pv && depth >= 3 && move_ord >= 2 &&
                                     !(bit & CORNER_MASK) && sq != k0 && sq != k1);
                int red = 0;
                if (do_lmr) {
                    red = 1;
                    if (depth >= 6 && move_ord >= 5) red = 2;
                    if (depth >= 9 && move_ord >= 9) red = 3;
                }
                const int d_search = std::max(1, depth - 1 - red);

                val = -pvs(child_idx, stm ^ 1, d_search, -alpha - 1, -alpha, false, ply + 1, true);
                if (red > 0 && val > alpha) {
                    if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return best_score;
                    val = -pvs(child_idx, stm ^ 1, depth - 1, -alpha - 1, -alpha, false, ply + 1, true);
                }
                if (val > alpha && val < beta) {
                    if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return best_score;
                    val = -pvs(child_idx, stm ^ 1, depth - 1, -beta, -alpha, false, ply + 1, false);
                }
            }

            if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return best_score;

            if (val > best_score) {
                best_score = val;
                best_sq = sq;
                if (val > alpha) {
                    alpha = val;
                    if (alpha >= beta) {
                        record_killer(ply, sq);
                        record_history(stm, sq, depth);
                        break;
                    }
                }
            }
        }

        if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) return best_score;

        const uint8_t bound = (best_score <= orig_alpha) ? 3 : ((best_score >= orig_beta) ? 2 : 1);
        ctx.mid_tt_store(P, O, best_score, depth, bound, tt_age, best_sq, mpc_level);
        return best_score;
    }

    // Root search for a fixed depth and aspiration window [alpha, beta]
    int32_t search_root_depth(int depth, int32_t alpha, int32_t beta,
                              int* mvs, uint64_t* fls, int n_moves,
                              int& out_best_sq) noexcept {
        int32_t best_score = -INF_Q8;
        int best_sq = mvs[0];
        const uint64_t B = stack[0].B;
        const uint64_t W = stack[0].W;

        for (int i = 0; i < n_moves; ++i) {
            if (allow_abort && stop_ctrl && i > 0 && stop_ctrl->poll(nodes)) break;
            const int sq = mvs[i];
            const uint64_t f = fls[i];
            const uint64_t bit = 1ULL << sq;

            AccState& child = stack[1];
            child.B = B | bit | f;
            child.W = W ^ f;
            child.discs = stack[0].discs + 1;
            child.move_sq = sq;
            child.move_flips = f;
            child.move_stm = 0;
            child.valid = false;

            int32_t val;
            if (i == 0 || depth <= 1) {
                val = -pvs(1, 1, depth - 1, -beta, -alpha, false, 1, false);
            } else {
                val = -pvs(1, 1, depth - 1, -alpha - 1, -alpha, false, 1, true);
                if (val > alpha && val < beta) {
                    if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) break;
                    val = -pvs(1, 1, depth - 1, -beta, -alpha, false, 1, false);
                }
            }
            if (allow_abort && stop_ctrl && stop_ctrl->is_stopped()) break;

            if (val > best_score) {
                best_score = val;
                best_sq = sq;
                if (val > alpha) {
                    alpha = val;
                    if (alpha >= beta) break;
                }
            }
        }
        out_best_sq = best_sq;
        return best_score;
    }
};

// Helper: enumerate root legal moves and pre-sort with 1-ply NNUE + TT move!
inline int prepare_root_moves(HopfNNUEEngineCtx& ctx, uint64_t P, uint64_t O,
                              int* mvs, uint64_t* fls, int32_t* nnue_scores_q8) noexcept {
    const uint64_t moves = legal_moves(P, O);
    if (!moves) return 0;

    AccState root_st;
    init_state(ctx.net, root_st, P, O);
    AccState child_st;

    int tt_move = -1;
    DecodedMidTT hit;
    if (ctx.mid_tt_probe(P, O, hit)) tt_move = hit.best_move;

    int n = 0;
    int32_t order_sc[MAX_MOVES];
    uint64_t m = moves;
    while (m) {
        const int sq = ctz(m);
        m &= m - 1ULL;
        const uint64_t f = compute_flips(P, O, sq);
        push_move(ctx.net, root_st, child_st, sq, f, 0);
        const int32_t sc = -eval_state(ctx.net, child_st, 1);
        mvs[n] = sq;
        fls[n] = f;
        nnue_scores_q8[n] = sc;
        order_sc[n] = (sq == tt_move) ? (sc + 1000000) : sc;
        ++n;
    }

    for (int i = 0; i < n; ++i) {
        int bi = i;
        for (int j = i + 1; j < n; ++j) {
            if (order_sc[j] > order_sc[bi]) bi = j;
        }
        if (bi != i) {
            std::swap(mvs[i], mvs[bi]);
            std::swap(fls[i], fls[bi]);
            std::swap(nnue_scores_q8[i], nnue_scores_q8[bi]);
            std::swap(order_sc[i], order_sc[bi]);
        }
    }
    return n;
}

inline uint8_t encode_mpc_level(int use_mpc, double mpc_z) noexcept {
    if (!use_mpc) return 0;
    const int v = static_cast<int>(std::llround(std::clamp(mpc_z, 0.25, 7.9) * 32.0));
    return static_cast<uint8_t>(std::clamp(v, 1, 255));
}

} // namespace hopf_nnue

// ---------------------------------------------------------------------------
// 11. Exported C ABI (`extern "C" __declspec(dllexport)`)
// ---------------------------------------------------------------------------

using namespace hopf_nnue;

HOPF_EXPORT void* hopf_nnue_load(const char* path, int tt_mb) {
    (void)tables(); // Ensure static geometry tables are initialized cleanly
    auto ctx = std::make_unique<HopfNNUEEngineCtx>();
    if (!ctx->init(path, tt_mb)) {
        return nullptr;
    }
    return static_cast<void*>(ctx.release());
}

HOPF_EXPORT void hopf_nnue_free(void* handle) {
    if (handle) {
        delete static_cast<HopfNNUEEngineCtx*>(handle);
    }
}

HOPF_EXPORT void hopf_nnue_clear_tt(void* handle) {
    if (!handle) return;
    static_cast<HopfNNUEEngineCtx*>(handle)->clear_tt();
}

HOPF_EXPORT int32_t hopf_nnue_eval_raw(void* handle, uint64_t P, uint64_t O) {
    if (!handle) return 0;
    const auto* ctx = static_cast<const HopfNNUEEngineCtx*>(handle);
    AccState st;
    init_state(ctx->net, st, P, O);
    return eval_state(ctx->net, st, 0);
}

HOPF_EXPORT void hopf_nnue_eval_batch(void* handle, const uint64_t* Ps, const uint64_t* Os,
                                      int32_t* out_q8, int n) {
    if (!handle || !Ps || !Os || !out_q8 || n <= 0) return;
    const auto* ctx = static_cast<const HopfNNUEEngineCtx*>(handle);
    AccState st;
    for (int i = 0; i < n; ++i) {
        init_state(ctx->net, st, Ps[i], Os[i]);
        out_q8[i] = eval_state(ctx->net, st, 0);
    }
}

HOPF_EXPORT int32_t hopf_nnue_solve_exact(void* handle, uint64_t P, uint64_t O,
                                          int alpha_discs, int beta_discs, uint64_t* out_nodes) {
    if (!handle) return -999;
    auto* ctx = static_cast<HopfNNUEEngineCtx*>(handle);
    uint64_t nodes = 0;
    const int a = std::clamp(alpha_discs, -64, 64);
    const int b = std::clamp(beta_discs, -64, 64);
    const int sc = exact_solve_stoppable(*ctx, P, O, a, b, false, nodes, nullptr);
    if (out_nodes) *out_nodes = nodes;
    return static_cast<int32_t>(sc);
}

HOPF_EXPORT int32_t hopf_nnue_search_fixed_depth(void* handle, uint64_t P, uint64_t O,
                                                 int depth, int use_mpc, double mpc_z,
                                                 int exact_empties, int* out_best_move,
                                                 uint64_t* out_nodes) {
    if (!handle) {
        if (out_best_move) *out_best_move = -1;
        if (out_nodes) *out_nodes = 0;
        return 0;
    }
    auto* ctx = static_cast<HopfNNUEEngineCtx*>(handle);
    uint64_t total_nodes = 0;
    const int empties = 64 - popcnt(P | O);

    const uint64_t moves = legal_moves(P, O);
    if (!moves) {
        if (out_best_move) *out_best_move = -1;
        if (legal_moves(O, P) == 0ULL) {
            if (out_nodes) *out_nodes = 1;
            return static_cast<int32_t>(terminal_score(P, O)) * SCORE_SCALE;
        }
        int dummy_mv = -1;
        const int32_t sc = -hopf_nnue_search_fixed_depth(
            handle, O, P, depth, use_mpc, mpc_z, exact_empties, &dummy_mv, &total_nodes);
        if (out_nodes) *out_nodes = total_nodes;
        return sc;
    }

    if (depth <= 0 && !(exact_empties > 0 && empties <= exact_empties)) {
        AccState st;
        init_state(ctx->net, st, P, O);
        if (out_best_move) *out_best_move = ctz(moves);
        if (out_nodes) *out_nodes = 1;
        return eval_state(ctx->net, st, 0);
    }

    int mvs[MAX_MOVES];
    uint64_t fls[MAX_MOVES];
    int32_t init_sc[MAX_MOVES];
    const int n_moves = prepare_root_moves(*ctx, P, O, mvs, fls, init_sc);

    if (exact_empties > 0 && empties <= exact_empties) {
        int best_sq = mvs[0];
        const int hint_discs = static_cast<int>(std::llround(static_cast<double>(init_sc[0]) / SCORE_SCALE));
        const int sc = exact_solve_root(*ctx, P, O, mvs, fls, n_moves, hint_discs, true, 1, nullptr, best_sq, total_nodes);
        if (out_best_move) *out_best_move = best_sq;
        if (out_nodes) *out_nodes = total_nodes;
        return static_cast<int32_t>(sc) * SCORE_SCALE;
    }

    SearchWorker worker(*ctx);
    init_state(ctx->net, worker.stack[0], P, O);
    worker.tt_age = ctx->next_age();
    worker.use_mpc = (use_mpc != 0);
    worker.mpc_z = mpc_z;
    worker.mpc_level = encode_mpc_level(use_mpc, mpc_z);
    worker.exact_empties = std::max(0, exact_empties);
    worker.stop_ctrl = nullptr;
    worker.allow_abort = false;

    int best_sq = mvs[0];
    int32_t score = init_sc[0];

    // Internal iterative deepening up to `depth` for strong move ordering & TT fill
    const int start_d = (depth >= 4) ? 2 : depth;
    for (int d = start_d; d <= depth; ++d) {
        int d_best = mvs[0];
        score = worker.search_root_depth(d, -SCORE_CLAMP_Q8 - 1, SCORE_CLAMP_Q8 + 1, mvs, fls, n_moves, d_best);
        best_sq = d_best;
        for (int i = 1; i < n_moves; ++i) {
            if (mvs[i] == best_sq) {
                std::swap(mvs[0], mvs[i]);
                std::swap(fls[0], fls[i]);
                break;
            }
        }
    }

    if (out_best_move) *out_best_move = best_sq;
    if (out_nodes) *out_nodes = worker.nodes;
    return std::clamp<int32_t>(score, -SCORE_CLAMP_Q8, SCORE_CLAMP_Q8);
}

HOPF_EXPORT int32_t hopf_nnue_search_time(void* handle, uint64_t P, uint64_t O,
                                          int time_limit_ms, int max_depth, int num_threads,
                                          int use_mpc, double mpc_z, int exact_empties,
                                          int wdl_empties, int* out_best_move,
                                          int* out_depth_reached, uint64_t* out_nodes,
                                          int* out_is_exact) {
    if (out_best_move) *out_best_move = -1;
    if (out_depth_reached) *out_depth_reached = 0;
    if (out_nodes) *out_nodes = 0;
    if (out_is_exact) *out_is_exact = 0;
    if (!handle) return 0;

    auto* ctx = static_cast<HopfNNUEEngineCtx*>(handle);
    const int empties = 64 - popcnt(P | O);
    const uint64_t moves = legal_moves(P, O);

    if (!moves) {
        if (legal_moves(O, P) == 0ULL) {
            if (out_nodes) *out_nodes = 1;
            if (out_is_exact) *out_is_exact = 1;
            return static_cast<int32_t>(terminal_score(P, O)) * SCORE_SCALE;
        }
        if (out_nodes) *out_nodes = 1;
        return 0;
    }

    // Safety-margined wall-clock deadline (~92% of budget) so we NEVER overrun time_limit_ms
    const int safe_ms = (time_limit_ms > 0)
        ? std::max(1, time_limit_ms - std::max(1, time_limit_ms / 12))
        : 0;
    StopControl stop_ctrl;
    stop_ctrl.arm_deadline_ms(safe_ms);

    const int eff_threads = std::clamp(num_threads <= 0 ? 1 : num_threads, 1, MAX_THREADS);
    const int eff_max_d   = std::clamp(max_depth <= 0 ? 32 : max_depth, 1, 60);

    // Single forced move fast path
    if ((moves & (moves - 1ULL)) == 0ULL) {
        const int sq = ctz(moves);
        const uint64_t f = compute_flips(P, O, sq);
        if (out_best_move) *out_best_move = sq;
        if (exact_empties > 0 && empties <= exact_empties && empties <= 14) {
            uint64_t nodes = 0;
            const int sc = -exact_solve_stoppable(*ctx, O ^ f, P | f | (1ULL << sq), -64, 64, false, nodes, &stop_ctrl);
            if (out_nodes) *out_nodes = nodes;
            if (!stop_ctrl.is_stopped()) {
                if (out_depth_reached) *out_depth_reached = empties;
                if (out_is_exact) *out_is_exact = 1;
                return static_cast<int32_t>(sc) * SCORE_SCALE;
            }
        }
        AccState st, child;
        init_state(ctx->net, st, P, O);
        push_move(ctx->net, st, child, sq, f, 0);
        if (out_depth_reached) *out_depth_reached = 1;
        if (out_nodes) *out_nodes = 1;
        return -eval_state(ctx->net, child, 1);
    }

    int mvs[MAX_MOVES];
    uint64_t fls[MAX_MOVES];
    int32_t init_sc[MAX_MOVES];
    const int n_moves = prepare_root_moves(*ctx, P, O, mvs, fls, init_sc);

    uint64_t total_nodes = static_cast<uint64_t>(n_moves);
    int best_sq = mvs[0];
    int32_t best_score = init_sc[0];
    int depth_reached = 1;

    // 1. Exact Endgame Authority (empties <= exact_empties)
    if (exact_empties > 0 && empties <= exact_empties) {
        // Always run a fast iterative-deepening NNUE pre-search for empties >= 13 (~1-3ms)
        // BEFORE exact_solve_root so (a) exact timeout NEVER falls back to static depth-1,
        // and (b) exact_solve_root gets a razor-accurate aspiration hint & root ordering!
        if (empties >= 13 && safe_ms > 0) {
            StopControl pre_stop;
            pre_stop.parent = &stop_ctrl;
            const int pre_ms = std::clamp(safe_ms / 6, 2, 15);
            pre_stop.arm_deadline_ms(pre_ms);

            SearchWorker pre(*ctx);
            init_state(ctx->net, pre.stack[0], P, O);
            pre.tt_age = ctx->next_age();
            pre.use_mpc = (use_mpc != 0);
            pre.mpc_z = mpc_z;
            pre.mpc_level = encode_mpc_level(use_mpc, mpc_z);
            pre.exact_empties = 0;
            pre.stop_ctrl = &pre_stop;

            const int max_pre_d = std::min(6, std::max(2, empties - 1));
            for (int pd = 2; pd <= max_pre_d; ++pd) {
                pre.allow_abort = (pd >= 3);
                if (pre.allow_abort && pre_stop.is_stopped()) break;
                int pre_sq = mvs[0];
                const int32_t pre_sc = pre.search_root_depth(
                    pd, -SCORE_CLAMP_Q8 - 1, SCORE_CLAMP_Q8 + 1, mvs, fls, n_moves, pre_sq);
                if (pre.allow_abort && pre_stop.is_stopped()) break;
                best_sq = pre_sq;
                best_score = pre_sc;
                depth_reached = pd;
                for (int i = 1; i < n_moves; ++i) {
                    if (mvs[i] == best_sq) {
                        std::swap(mvs[0], mvs[i]);
                        std::swap(fls[0], fls[i]);
                        break;
                    }
                }
            }
            total_nodes += pre.nodes;
        }

        int eg_sq = best_sq;
        const int hint_discs = static_cast<int>(std::llround(static_cast<double>(best_score) / SCORE_SCALE));
        uint64_t eg_nodes = 0;
        const int eg_sc = exact_solve_root(
            *ctx, P, O, mvs, fls, n_moves, hint_discs, true, eff_threads,
            safe_ms > 0 ? &stop_ctrl : nullptr, eg_sq, eg_nodes);
        total_nodes += eg_nodes;

        if (!stop_ctrl.is_stopped()) {
            if (out_best_move) *out_best_move = eg_sq;
            if (out_depth_reached) *out_depth_reached = empties;
            if (out_nodes) *out_nodes = total_nodes;
            if (out_is_exact) *out_is_exact = 1;
            return static_cast<int32_t>(eg_sc) * SCORE_SCALE;
        }
        // Timed out on deep exact solve -> return best incremental exact or depth-5/6 NNUE fallback!
        if (eg_sq >= 0 && ((moves >> eg_sq) & 1ULL)) best_sq = eg_sq;
        if (out_best_move) *out_best_move = best_sq;
        if (out_depth_reached) *out_depth_reached = depth_reached;
        if (out_nodes) *out_nodes = total_nodes;
        if (out_is_exact) *out_is_exact = 0;
        return std::clamp<int32_t>(best_score, -SCORE_CLAMP_Q8, SCORE_CLAMP_Q8);
    }

    // 2. Iterative Deepening PVS + Multi-Stage ProbCut + Frontier-Synced Lazy SMP (1..16 threads)
    const uint8_t age = ctx->next_age();
    const uint8_t mpc_lvl = encode_mpc_level(use_mpc, mpc_z);
    const int eff_exact_in_tree = std::max(0, exact_empties);

    // Reserve a slice for WDL proof if in the WDL zone (exact_empties < empties <= wdl_empties)
    const bool in_wdl_zone = (wdl_empties > exact_empties && empties <= wdl_empties);
    StopControl mid_stop;
    if (safe_ms > 0) {
        const int mid_ms = in_wdl_zone ? std::max(1, (safe_ms * 60) / 100) : safe_ms;
        mid_stop.arm_deadline_ms(mid_ms);
    }

    std::atomic<int> shared_depth{1};
    std::atomic<int> shared_best_sq{best_sq};
    std::atomic<int32_t> shared_score{best_score};
    std::atomic<uint64_t> helper_nodes{0};
    std::vector<std::thread> helpers;

    if (eff_threads > 1 && eff_max_d >= 3) {
        helpers.reserve(static_cast<size_t>(eff_threads - 1));
        for (int t = 1; t < eff_threads; ++t) {
            helpers.emplace_back([&, t]() {
                SearchWorker hw(*ctx);
                init_state(ctx->net, hw.stack[0], P, O);
                hw.tt_age = age;
                hw.use_mpc = (use_mpc != 0);
                hw.mpc_z = mpc_z;
                hw.mpc_level = mpc_lvl;
                hw.exact_empties = eff_exact_in_tree;
                hw.stop_ctrl = &mid_stop;
                hw.thread_id = t;
                hw.allow_abort = true;

                int hmvs[MAX_MOVES];
                uint64_t hfls[MAX_MOVES];
                for (int i = 0; i < n_moves; ++i) { hmvs[i] = mvs[i]; hfls[i] = fls[i]; }
                if (n_moves > 2) {
                    const int rot = t % (n_moves - 1);
                    std::rotate(hmvs + 1, hmvs + 1 + rot, hmvs + n_moves);
                    std::rotate(hfls + 1, hfls + 1 + rot, hfls + n_moves);
                }

                int d = 2 + (t & 1);
                while (d <= eff_max_d && !mid_stop.is_stopped()) {
                    // Always jump to active frontier depth + staggered lookahead!
                    const int cur_front = shared_depth.load(std::memory_order_relaxed);
                    const int target_d = cur_front + ((t % 3 == 0) ? 2 : ((t & 1) ? 1 : 0));
                    if (d < target_d) d = std::min(eff_max_d, target_d);

                    // Sync root PV move from Thread 0 while keeping diversified secondary order
                    const int sb = shared_best_sq.load(std::memory_order_relaxed);
                    for (int i = 1; i < n_moves; ++i) {
                        if (hmvs[i] == sb) {
                            std::swap(hmvs[0], hmvs[i]);
                            std::swap(hfls[0], hfls[i]);
                            break;
                        }
                    }

                    const int32_t sc_hint = shared_score.load(std::memory_order_relaxed);
                    int32_t wa = -SCORE_CLAMP_Q8 - 1;
                    int32_t wb =  SCORE_CLAMP_Q8 + 1;
                    if (d >= 5 && std::abs(sc_hint) < 14000) {
                        const int32_t hdelta = 256 + (t % 3) * 256;
                        wa = std::max(-SCORE_CLAMP_Q8 - 1, sc_hint - hdelta);
                        wb = std::min( SCORE_CLAMP_Q8 + 1, sc_hint + hdelta);
                    }
                    int h_best = hmvs[0];
                    const int32_t hs = hw.search_root_depth(d, wa, wb, hmvs, hfls, n_moves, h_best);
                    if (mid_stop.is_stopped()) break;
                    if ((hs <= wa && wa > -SCORE_CLAMP_Q8 - 1) || (hs >= wb && wb < SCORE_CLAMP_Q8 + 1)) {
                        (void)hw.search_root_depth(d, -SCORE_CLAMP_Q8 - 1, SCORE_CLAMP_Q8 + 1, hmvs, hfls, n_moves, h_best);
                        if (mid_stop.is_stopped()) break;
                    }
                    for (int i = 1; i < n_moves; ++i) {
                        if (hmvs[i] == h_best) {
                            std::swap(hmvs[0], hmvs[i]);
                            std::swap(hfls[0], hfls[i]);
                            break;
                        }
                    }
                    ++d;
                }
                helper_nodes.fetch_add(hw.nodes, std::memory_order_relaxed);
            });
        }
    }

    // Thread 0: Main Iterative Deepening with Progressive Aspiration Windows & Instant PV Promotion
    SearchWorker main_w(*ctx);
    init_state(ctx->net, main_w.stack[0], P, O);
    main_w.tt_age = age;
    main_w.use_mpc = (use_mpc != 0);
    main_w.mpc_z = mpc_z;
    main_w.mpc_level = mpc_lvl;
    main_w.exact_empties = eff_exact_in_tree;
    main_w.stop_ctrl = (safe_ms > 0) ? &mid_stop : nullptr;
    main_w.thread_id = 0;

    for (int d = 1; d <= eff_max_d; ++d) {
        main_w.allow_abort = (d >= 2 && safe_ms > 0);
        if (d >= 2 && safe_ms > 0 && mid_stop.is_stopped()) break;
        shared_depth.store(d, std::memory_order_relaxed);

        int d_best = mvs[0];
        int32_t d_score = best_score;

        if (d >= 4 && std::abs(best_score) < 14000) {
            int32_t delta = 256; // +-1.0 disc -> +-3.0 -> +-8.0 -> full
            int32_t wa = std::max(-SCORE_CLAMP_Q8 - 1, best_score - delta);
            int32_t wb = std::min( SCORE_CLAMP_Q8 + 1, best_score + delta);
            while (true) {
                d_score = main_w.search_root_depth(d, wa, wb, mvs, fls, n_moves, d_best);
                if (main_w.allow_abort && mid_stop.is_stopped()) break;
                if (d_score <= wa && wa > -SCORE_CLAMP_Q8 - 1) {
                    delta = (delta < 768) ? 768 : ((delta < 2048) ? 2048 : SCORE_CLAMP_Q8 * 2);
                    wa = std::max(-SCORE_CLAMP_Q8 - 1, d_score - delta);
                } else if (d_score >= wb && wb < SCORE_CLAMP_Q8 + 1) {
                    // Promote fail-high move immediately to mvs[0] before widening!
                    for (int i = 1; i < n_moves; ++i) {
                        if (mvs[i] == d_best) {
                            std::swap(mvs[0], mvs[i]);
                            std::swap(fls[0], fls[i]);
                            break;
                        }
                    }
                    shared_best_sq.store(d_best, std::memory_order_relaxed);
                    delta = (delta < 768) ? 768 : ((delta < 2048) ? 2048 : SCORE_CLAMP_Q8 * 2);
                    wb = std::min(SCORE_CLAMP_Q8 + 1, d_score + delta);
                } else {
                    break;
                }
            }
        } else {
            d_score = main_w.search_root_depth(d, -SCORE_CLAMP_Q8 - 1, SCORE_CLAMP_Q8 + 1, mvs, fls, n_moves, d_best);
        }

        if (main_w.allow_abort && mid_stop.is_stopped()) {
            break;
        }

        best_sq = d_best;
        best_score = d_score;
        depth_reached = d;
        shared_best_sq.store(best_sq, std::memory_order_relaxed);
        shared_score.store(best_score, std::memory_order_relaxed);

        for (int i = 1; i < n_moves; ++i) {
            if (mvs[i] == best_sq) {
                std::swap(mvs[0], mvs[i]);
                std::swap(fls[0], fls[i]);
                break;
            }
        }

        if (d >= empties) break;
    }

    // Signal and cleanly join all Lazy SMP helper threads
    mid_stop.stop.store(true, std::memory_order_release);
    for (auto& th : helpers) {
        if (th.joinable()) th.join();
    }
    total_nodes += main_w.nodes + helper_nodes.load(std::memory_order_relaxed);

    // 3. Optional WDL Zero-Window Verification in WDL Zone (`exact_empties < empties <= wdl_empties`)
    int is_exact = (depth_reached >= empties && !use_mpc) ? 1 : 0;
    if (in_wdl_zone && !is_exact && !stop_ctrl.is_stopped()) {
        // Test deep NNUE-ordered root moves for a mathematically proven Win (+1) or Draw (0).
        // Endgame ProbCut guard: if deep NNUE says we're crushing (+4 discs), try Win [0,+1] first;
        // if deep NNUE says we're losing hard (<-6 discs), test Draw [-1,0] directly to save time!
        EndgameKillers wdl_killers;
        uint64_t wdl_nodes = 0;
        int proven_win_sq = -1;
        int proven_draw_sq = -1;
        bool all_checked = true;

        const bool try_win_first = (best_score > -6 * SCORE_SCALE);
        if (try_win_first) {
            for (int i = 0; i < n_moves; ++i) {
                if (stop_ctrl.poll(wdl_nodes)) { all_checked = false; break; }
                const int sq = mvs[i];
                const uint64_t f = fls[i];
                const int v = -wdl_solve_impl<false, true>(
                    *ctx, O ^ f, P | f | (1ULL << sq), -1, 0, false, wdl_nodes, WorkerTTView{}, &stop_ctrl, wdl_killers);
                if (stop_ctrl.is_stopped()) { all_checked = false; break; }
                if (v >= 1) {
                    proven_win_sq = sq;
                    break;
                }
            }
        }
        if (proven_win_sq < 0 && all_checked && !stop_ctrl.is_stopped()) {
            for (int i = 0; i < n_moves; ++i) {
                if (stop_ctrl.poll(wdl_nodes)) break;
                const int sq = mvs[i];
                const uint64_t f = fls[i];
                const int v = -wdl_solve_impl<false, true>(
                    *ctx, O ^ f, P | f | (1ULL << sq), 0, 1, false, wdl_nodes, WorkerTTView{}, &stop_ctrl, wdl_killers);
                if (stop_ctrl.is_stopped()) break;
                if (v >= 0) {
                    proven_draw_sq = sq;
                    break;
                }
            }
        }
        total_nodes += wdl_nodes;
        if (proven_win_sq >= 0) {
            best_sq = proven_win_sq;
            best_score = std::max<int32_t>(best_score, SCORE_SCALE);
            is_exact = 1;
        } else if (proven_draw_sq >= 0) {
            best_sq = proven_draw_sq;
            best_score = 0;
            is_exact = 1;
        }
    }

    if (out_best_move) *out_best_move = best_sq;
    if (out_depth_reached) *out_depth_reached = depth_reached;
    if (out_nodes) *out_nodes = total_nodes;
    if (out_is_exact) *out_is_exact = is_exact;
    return std::clamp<int32_t>(best_score, -SCORE_CLAMP_Q8, SCORE_CLAMP_Q8);
}

HOPF_EXPORT void hopf_nnue_search_root_scores(void* handle, uint64_t P, uint64_t O,
                                              int time_limit_ms, int max_depth, int num_threads,
                                              int use_mpc, double mpc_z, int exact_empties,
                                              int32_t* out_moves_64, int32_t* out_scores_q8_64,
                                              int* out_num_moves, uint64_t* out_nodes) {
    if (out_num_moves) *out_num_moves = 0;
    if (out_nodes) *out_nodes = 0;
    if (!handle || !out_moves_64 || !out_scores_q8_64) return;

    auto* ctx = static_cast<HopfNNUEEngineCtx*>(handle);
    const int empties = 64 - popcnt(P | O);
    int mvs[MAX_MOVES];
    uint64_t fls[MAX_MOVES];
    int32_t scores[MAX_MOVES];
    const int n_moves = prepare_root_moves(*ctx, P, O, mvs, fls, scores);

    if (n_moves == 0) {
        if (out_num_moves) *out_num_moves = 0;
        if (out_nodes) *out_nodes = 1;
        return;
    }

    const int safe_ms = (time_limit_ms > 0)
        ? std::max(1, time_limit_ms - std::max(1, time_limit_ms / 12))
        : 0;
    StopControl stop_ctrl;
    stop_ctrl.arm_deadline_ms(safe_ms);

    const int eff_threads = std::clamp(num_threads <= 0 ? 1 : num_threads, 1, MAX_THREADS);
    const int eff_max_d   = std::clamp(max_depth <= 0 ? 32 : max_depth, 1, 60);
    uint64_t total_nodes  = static_cast<uint64_t>(n_moves);

    // Exact endgame root multi-move scoring (band-exact within 3 discs of best!)
    if (exact_empties > 0 && empties <= exact_empties) {
        int best_disc = -65;
        for (int i = 0; i < n_moves; ++i) {
            if (safe_ms > 0 && i > 0 && stop_ctrl.poll(total_nodes)) break;
            const int sq = mvs[i];
            const uint64_t f = fls[i];
            const int wa = (i == 0) ? -64 : std::max(-64, best_disc - 3);
            const int sc = -exact_solve_stoppable(
                *ctx, O ^ f, P | f | (1ULL << sq), -64, -wa, false, total_nodes,
                (safe_ms > 0 && i > 0) ? &stop_ctrl : nullptr);
            if (safe_ms > 0 && i > 0 && stop_ctrl.is_stopped()) break;
            scores[i] = static_cast<int32_t>(sc) * SCORE_SCALE;
            if (sc > best_disc) best_disc = sc;
        }
        // Sort descending by score
        for (int i = 0; i < n_moves; ++i) {
            int bi = i;
            for (int j = i + 1; j < n_moves; ++j) if (scores[j] > scores[bi]) bi = j;
            if (bi != i) {
                std::swap(mvs[i], mvs[bi]);
                std::swap(scores[i], scores[bi]);
            }
        }
        for (int i = 0; i < n_moves; ++i) {
            out_moves_64[i] = mvs[i];
            out_scores_q8_64[i] = scores[i];
        }
        if (out_num_moves) *out_num_moves = n_moves;
        if (out_nodes) *out_nodes = total_nodes;
        return;
    }

    // Midgame Band-Exact Multi-PV Iterative Deepening + Lazy SMP TT warmers
    const uint8_t age = ctx->next_age();
    const uint8_t mpc_lvl = encode_mpc_level(use_mpc, mpc_z);
    const int eff_exact = std::max(0, exact_empties);

    std::atomic<uint64_t> helper_nodes{0};
    std::vector<std::thread> helpers;
    if (eff_threads > 1 && eff_max_d >= 3) {
        helpers.reserve(static_cast<size_t>(eff_threads - 1));
        for (int t = 1; t < eff_threads; ++t) {
            helpers.emplace_back([&, t]() {
                SearchWorker hw(*ctx);
                init_state(ctx->net, hw.stack[0], P, O);
                hw.tt_age = age;
                hw.use_mpc = (use_mpc != 0);
                hw.mpc_z = mpc_z;
                hw.mpc_level = mpc_lvl;
                hw.exact_empties = eff_exact;
                hw.stop_ctrl = &stop_ctrl;
                hw.thread_id = t;
                hw.allow_abort = true;

                int hmvs[MAX_MOVES];
                uint64_t hfls[MAX_MOVES];
                for (int i = 0; i < n_moves; ++i) { hmvs[i] = mvs[i]; hfls[i] = fls[i]; }
                if (n_moves > 2) {
                    const int rot = t % (n_moves - 1);
                    std::rotate(hmvs + 1, hmvs + 1 + rot, hmvs + n_moves);
                    std::rotate(hfls + 1, hfls + 1 + rot, hfls + n_moves);
                }
                for (int d = 1 + (t & 1); d <= eff_max_d && !stop_ctrl.is_stopped(); ++d) {
                    int hb = hmvs[0];
                    (void)hw.search_root_depth(d, -SCORE_CLAMP_Q8 - 1, SCORE_CLAMP_Q8 + 1, hmvs, hfls, n_moves, hb);
                }
                helper_nodes.fetch_add(hw.nodes, std::memory_order_relaxed);
            });
        }
    }

    SearchWorker main_w(*ctx);
    init_state(ctx->net, main_w.stack[0], P, O);
    main_w.tt_age = age;
    main_w.use_mpc = (use_mpc != 0);
    main_w.mpc_z = mpc_z;
    main_w.mpc_level = mpc_lvl;
    main_w.exact_empties = eff_exact;
    main_w.stop_ctrl = (safe_ms > 0) ? &stop_ctrl : nullptr;

    // Band width = 2.5 discs (640 Q8): every move within 2.5 discs of best gets its EXACT score!
    constexpr int32_t BAND_Q8 = 640;

    for (int d = 1; d <= eff_max_d; ++d) {
        main_w.allow_abort = (d >= 2 && safe_ms > 0);
        if (main_w.allow_abort && stop_ctrl.is_stopped()) break;

        int32_t d_scores[MAX_MOVES];
        int32_t d_best = -INF_Q8;
        bool completed = true;

        for (int i = 0; i < n_moves; ++i) {
            if (main_w.allow_abort && stop_ctrl.poll(main_w.nodes)) {
                completed = false;
                break;
            }
            const int sq = mvs[i];
            const uint64_t f = fls[i];
            const uint64_t bit = 1ULL << sq;

            AccState& child = main_w.stack[1];
            child.B = P | bit | f;
            child.W = O ^ f;
            child.discs = main_w.stack[0].discs + 1;
            child.move_sq = sq;
            child.move_flips = f;
            child.move_stm = 0;
            child.valid = false;

            int32_t val;
            if (i == 0) {
                val = -main_w.pvs(1, 1, d - 1, -SCORE_CLAMP_Q8 - 1, SCORE_CLAMP_Q8 + 1, false, 1, false);
            } else {
                const int32_t band_a = std::max(-SCORE_CLAMP_Q8 - 1, d_best - BAND_Q8);
                // Zero-window scout at band lower edge; full band re-search if candidate is competitive!
                val = -main_w.pvs(1, 1, d - 1, -band_a - 1, -band_a, false, 1, true);
                if (val > band_a && !(main_w.allow_abort && stop_ctrl.is_stopped())) {
                    val = -main_w.pvs(1, 1, d - 1, -SCORE_CLAMP_Q8 - 1, -band_a, false, 1, false);
                }
            }
            if (main_w.allow_abort && stop_ctrl.is_stopped()) {
                completed = false;
                break;
            }
            d_scores[i] = std::clamp<int32_t>(val, -SCORE_CLAMP_Q8, SCORE_CLAMP_Q8);
            if (d_scores[i] > d_best) d_best = d_scores[i];
        }

        if (!completed) break;

        for (int i = 0; i < n_moves; ++i) scores[i] = d_scores[i];
        // Sort descending by score for next depth and final output
        for (int i = 0; i < n_moves; ++i) {
            int bi = i;
            for (int j = i + 1; j < n_moves; ++j) if (scores[j] > scores[bi]) bi = j;
            if (bi != i) {
                std::swap(mvs[i], mvs[bi]);
                std::swap(fls[i], fls[bi]);
                std::swap(scores[i], scores[bi]);
            }
        }
        if (d >= empties) break;
    }

    stop_ctrl.stop.store(true, std::memory_order_release);
    for (auto& th : helpers) {
        if (th.joinable()) th.join();
    }
    total_nodes += main_w.nodes + helper_nodes.load(std::memory_order_relaxed);

    for (int i = 0; i < n_moves; ++i) {
        out_moves_64[i] = mvs[i];
        out_scores_q8_64[i] = scores[i];
    }
    if (out_num_moves) *out_num_moves = n_moves;
    if (out_nodes) *out_nodes = total_nodes;
}

HOPF_EXPORT double hopf_nnue_bench_eval_nps(void* handle, int num_evals) {
    if (!handle || num_evals <= 0) return 0.0;
    const auto* ctx = static_cast<const HopfNNUEEngineCtx*>(handle);

    // Build realistic sequence of 16 diverse midgame games (~600 real legal transitions)
    // so the benchmark exercises real O(flips) push_move + AVX2 eval_state + L3 cache footprint!
    struct BenchStep {
        AccState parent;
        int      sq;
        uint64_t flips;
        int      stm;
    };
    std::vector<BenchStep> steps;
    steps.reserve(700);

    uint64_t rng = 0x20260711CAFEBABEULL;
    auto next_rng = [&]() noexcept -> uint64_t {
        rng = mix64(rng + 0x9e3779b97f4a7c15ULL);
        return rng;
    };

    for (int g = 0; g < 16; ++g) {
        uint64_t B = (1ULL << 28) | (1ULL << 35);
        uint64_t W = (1ULL << 27) | (1ULL << 36);
        int stm = 0;
        AccState cur;
        init_state(ctx->net, cur, B, W);
        for (int ply = 0; ply < 48; ++ply) {
            const uint64_t P = (stm == 0) ? cur.B : cur.W;
            const uint64_t O = (stm == 0) ? cur.W : cur.B;
            const uint64_t moves = legal_moves(P, O);
            if (!moves) {
                if (!legal_moves(O, P)) break;
                stm ^= 1;
                continue;
            }
            const int cnt = popcnt(moves);
            int pick = static_cast<int>(next_rng() % static_cast<uint64_t>(cnt));
            uint64_t m = moves;
            int sq = 0;
            while (pick-- > 0) m &= m - 1ULL;
            sq = ctz(m);
            const uint64_t f = compute_flips(P, O, sq);
            steps.push_back(BenchStep{cur, sq, f, stm});
            AccState nxt;
            push_move(ctx->net, cur, nxt, sq, f, stm);
            cur = nxt;
            stm ^= 1;
        }
    }

    if (steps.empty()) return 0.0;
    const size_t n_steps = steps.size();

    AccState child;
    volatile int64_t sink = 0;
    int64_t local_sum = 0;

    // Warmup
    for (size_t i = 0; i < std::min<size_t>(n_steps, 256); ++i) {
        const auto& s = steps[i];
        push_move(ctx->net, s.parent, child, s.sq, s.flips, s.stm);
        local_sum += eval_state(ctx->net, child, s.stm ^ 1);
    }

    const auto t0 = std::chrono::steady_clock::now();
    size_t idx = 0;
    for (int i = 0; i < num_evals; ++i) {
        const auto& s = steps[idx];
        push_move(ctx->net, s.parent, child, s.sq, s.flips, s.stm);
        local_sum += eval_state(ctx->net, child, s.stm ^ 1);
        if (++idx == n_steps) idx = 0;
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink = local_sum;
    (void)sink;

    const double sec = std::chrono::duration<double>(t1 - t0).count();
    return (sec > 1e-9) ? (static_cast<double>(num_evals) / sec) : 0.0;
}

// Diagnostic verification export: exact 0-diff incremental vs from-scratch across a move sequence
HOPF_EXPORT int32_t hopf_nnue_verify_incremental_game(void* handle, uint64_t B0, uint64_t W0,
                                                      int stm0, const int32_t* moves, int num_moves,
                                                      int32_t* out_max_acc_diff,
                                                      int32_t* out_max_eval_diff) {
    if (out_max_acc_diff) *out_max_acc_diff = -1;
    if (out_max_eval_diff) *out_max_eval_diff = -1;
    if (!handle || (!moves && num_moves > 0)) return -1;

    const auto* ctx = static_cast<const HopfNNUEEngineCtx*>(handle);
    AccState inc_st, nxt_st, scratch_st;
    init_state(ctx->net, inc_st, B0, W0);

    int stm = stm0 & 1;
    int32_t max_acc_diff = 0;
    int32_t max_eval_diff = 0;

    for (int i = 0; i < num_moves; ++i) {
        const int sq = moves[i];
        if (sq >= 0) {
            const uint64_t P = (stm == 0) ? inc_st.B : inc_st.W;
            const uint64_t O = (stm == 0) ? inc_st.W : inc_st.B;
            const uint64_t f = compute_flips(P, O, sq);
            if (!f) return -2; // Illegal move in sequence
            push_move(ctx->net, inc_st, nxt_st, sq, f, stm);
            inc_st = nxt_st;
        }
        stm ^= 1;

        init_state(ctx->net, scratch_st, inc_st.B, inc_st.W);
        for (int j = 0; j < ACC_DIM; ++j) {
            const int32_t d = std::abs(static_cast<int32_t>(inc_st.acc[j]) - static_cast<int32_t>(scratch_st.acc[j]));
            if (d > max_acc_diff) max_acc_diff = d;
        }
        const int32_t e_inc = eval_state(ctx->net, inc_st, stm);
        const int32_t e_scr = eval_state(ctx->net, scratch_st, stm);
        const int32_t ed = std::abs(e_inc - e_scr);
        if (ed > max_eval_diff) max_eval_diff = ed;
    }

    if (out_max_acc_diff) *out_max_acc_diff = max_acc_diff;
    if (out_max_eval_diff) *out_max_eval_diff = max_eval_diff;
    return 0;
}
