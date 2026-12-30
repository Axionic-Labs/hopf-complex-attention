// ============================================================================
// Exact CPU 2-Warp (64-Thread) Fused Stage Simulator vs Double-Precision Reference
// ============================================================================
// Simulates the EXACT 2-warp (warp 0 = rows 0..3, warp 1 = rows 4..7) warp-shuffle
// + 4.0 KB overlaid shared-memory `hopf_fused_stage_kernel` from
// `cuda/hopf_fused_stage.cu` on CPU and verifies < 1e-5 max abs error against an
// independent double-precision reference matching `KeldyshGaugeStage` in
// `src/othello_hopf/models/hopf_net.py` and `src/othello_hopf/physics/operators.py`:
//   - RayHolonomy (8 rays, 3-step Kogge-Stone associative scan)
//   - ChiralPerimeterInflow (28-ring CW/CCW 4-step cyclic scan + 3x3 inflow)
//   - PlaquetteTwist (curved antisymmetric links, 49 Wilson loops, dual-triangulated
//     Berg-Luscher Skyrmions, D4 vertex scatter)
//   - KeldyshMix (1x1 -> SiLU -> IsotropicConv3x3 -> SiLU -> 1x1) + fused SU(2)
//     rotor update `q_mul(q_exp(stiffness * d_omega), psi)`.
//
// Compile & Run (MinGW g++ 15 / GCC / Clang C++20):
//   g++ -std=c++20 -O3 -Wall -Wextra cuda/verify_fused_stage_cpu.cpp -o verify_fused_stage_cpu
//   ./verify_fused_stage_cpu
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr float  PI_F = 3.14159265358979323846f;
constexpr double PI_D = 3.14159265358979323846;

constexpr int PERIM_FLAT_IDX[28] = {
     0,  1,  2,  3,  4,  5,  6,  7,
    15, 23, 31, 39, 47, 55, 63,
    62, 61, 60, 59, 58, 57, 56,
    48, 40, 32, 24, 16,  8
};

constexpr int8_t SQ_TO_RING[64] = {
     0,  1,  2,  3,  4,  5,  6,  7,
    27, -1, -1, -1, -1, -1, -1,  8,
    26, -1, -1, -1, -1, -1, -1,  9,
    25, -1, -1, -1, -1, -1, -1, 10,
    24, -1, -1, -1, -1, -1, -1, 11,
    23, -1, -1, -1, -1, -1, -1, 12,
    22, -1, -1, -1, -1, -1, -1, 13,
    21, 20, 19, 18, 17, 16, 15, 14
};

// ----------------------------------------------------------------------------
// Generic Quaternion Algebra (instantiated for float & double)
// ----------------------------------------------------------------------------

template <typename T>
struct Quat {
    T w, x, y, z;
    static Quat identity() { return {T(1), T(0), T(0), T(0)}; }
    static Quat zero()     { return {T(0), T(0), T(0), T(0)}; }
};

template <typename T>
struct Vec3 { T x, y, z; };

template <typename T>
inline Quat<T> q_mul(const Quat<T>& a, const Quat<T>& b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

template <typename T>
inline Quat<T> q_conj(const Quat<T>& q) { return {q.w, -q.x, -q.y, -q.z}; }

template <typename T>
inline Quat<T> q_add(const Quat<T>& a, const Quat<T>& b) {
    return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}

template <typename T>
inline Quat<T> q_scale(const Quat<T>& q, T s) {
    return {q.w * s, q.x * s, q.y * s, q.z * s};
}

template <typename T>
inline Quat<T> q_hadamard(const Quat<T>& a, const Quat<T>& b) {
    return {a.w * b.w, a.x * b.x, a.y * b.y, a.z * b.z};
}

template <typename T>
inline Quat<T> q_rel_holonomy(const Quat<T>& loc, const Quat<T>& tr) {
    return q_mul(q_conj(loc), tr);
}

template <typename T>
inline Quat<T> q_exp(Vec3<T> o) {
    const T t2 = o.x * o.x + o.y * o.y + o.z * o.z;
    T c, s;
    if (t2 < T(1e-4)) {
        const T t4 = t2 * t2;
        c = T(1) - T(0.5) * t2 + t4 / T(24);
        s = T(1) - t2 / T(6) + t4 / T(120);
    } else {
        const T t = std::sqrt(t2 + T(1e-16));
        c = std::cos(t);
        s = std::sin(t) / t;
    }
    return {c, s * o.x, s * o.y, s * o.z};
}

template <typename T>
inline Vec3<T> hopf_project(const Quat<T>& q) {
    return {
        q.w * q.w + q.x * q.x - q.y * q.y - q.z * q.z,
        T(2) * (q.x * q.y + q.w * q.z),
        T(2) * (q.x * q.z - q.w * q.y)
    };
}

template <typename T>
inline T sigmoid_t(T x) { return T(1) / (T(1) + std::exp(-x)); }

template <typename T>
inline T silu_t(T x) { return x * sigmoid_t(x); }

template <typename T>
inline T sph_tri_area(Vec3<T> n1, Vec3<T> n2, Vec3<T> n3) {
    const T cx = n2.y * n3.z - n2.z * n3.y;
    const T cy = n2.z * n3.x - n2.x * n3.z;
    const T cz = n2.x * n3.y - n2.y * n3.x;
    const T num = n1.x * cx + n1.y * cy + n1.z * cz;
    const T den = T(1)
        + (n1.x * n2.x + n1.y * n2.y + n1.z * n2.z)
        + (n2.x * n3.x + n2.y * n3.y + n2.z * n3.z)
        + (n3.x * n1.x + n3.y * n1.y + n3.z * n1.z);
    if (num * num + den * den < T(1e-10)) return T(0);
    return T(2) * std::atan2(num, den);
}

using Quat4f = Quat<float>;
using Quat4d = Quat<double>;

struct StageWeights {
    int C, F_in, H_stage, H_link;
    std::vector<float> ray_card_w, ray_card_b, ray_diag_w, ray_diag_b;
    std::vector<float> ring_w, ring_b, inflow_wc, inflow_wk, inflow_wd;
    std::vector<float> link_w1, link_b1, link_w2;
    std::vector<float> mix_w1, mix_b1, mix_wc, mix_wk, mix_wd, mix_w2, mix_b2;
};

struct StageOutputsF {
    std::vector<float> psi_out;     // [B, C, 64, 4]
    std::vector<float> vertex_curv; // [B, 3*C, 64]
    std::vector<float> wilson;      // [B, C, 49]
    std::vector<float> skyrmion;    // [B, C, 49]
};

struct StageOutputsD {
    std::vector<double> psi_out;
    std::vector<double> vertex_curv;
    std::vector<double> wilson;
    std::vector<double> skyrmion;
};

// ----------------------------------------------------------------------------
// 1. Exact 2-Warp (64-Thread) Fused Kernel Simulator (Mirrors hopf_fused_stage.cu)
// ----------------------------------------------------------------------------

union alignas(16) SimBoardWorkspace {
    Quat4f ray_seam[2][2][8];
    struct {
        Quat4f ring_a[2][28];
        Quat4f ring_b[2][28];
        float  grid[64][8];
    } perim;
    struct {
        float pq_seam[8][2][8];
    } plaq_a;
    struct {
        Quat4f u_h[64];
        Quat4f u_v[64];
        float  n_s2[64][3];
        float  plaq_feat[7][7][3];
    } plaq_b;
    float mix_tile[64][16];
};
static_assert(sizeof(SimBoardWorkspace) == 4096, "Workspace must match CUDA 4,096 B exact");

// Exact warp-shuffle simulation for horizontal Kogge-Stone (0 SMEM, 0 barriers)
template <int DC>
void sim_scan_horizontal_2warp(const Quat4f a[64], const Quat4f b[64], Quat4f out_in[64]) {
    for (int w = 0; w < 2; ++w) {
        Quat4f A[32], B[32], An[32], Bn[32];
        for (int l = 0; l < 32; ++l) { A[l] = a[w * 32 + l]; B[l] = b[w * 32 + l]; }
        for (int stride : {1, 2}) {
            for (int l = 0; l < 32; ++l) {
                const int col = l & 7;
                const int sc = col - DC * stride;
                const bool ok = (sc >= 0 && sc < 8);
                const int sl = ok ? (l - DC * stride) : l;
                if (sl < 0 || sl >= 32) std::abort();
                Bn[l] = ok ? q_add(B[l], q_mul(A[l], B[sl])) : B[l];
                An[l] = ok ? q_mul(A[l], A[sl]) : A[l];
            }
            for (int l = 0; l < 32; ++l) { A[l] = An[l]; B[l] = Bn[l]; }
        }
        for (int l = 0; l < 32; ++l) {
            const int col = l & 7;
            const int sc = col - DC * 4;
            const bool ok = (sc >= 0 && sc < 8);
            const int sl = ok ? (l - DC * 4) : l;
            if (sl < 0 || sl >= 32) std::abort();
            Bn[l] = ok ? q_add(B[l], q_mul(A[l], B[sl])) : B[l];
        }
        for (int l = 0; l < 32; ++l) B[l] = Bn[l];
        for (int l = 0; l < 32; ++l) {
            const int col = l & 7;
            const int sc = col - DC;
            const bool ok = (sc >= 0 && sc < 8);
            const int sl = ok ? (l - DC) : l;
            out_in[w * 32 + l] = ok ? B[sl] : Quat4f::zero();
        }
    }
}

// Exact decoupled 2-warp inter-warp pair scan using `ws.ray_seam`
template <int DC_SOUTH>
void sim_scan_interwarp_pair(
    const Quat4f a[64], const Quat4f b[64], int buf_idx,
    Quat4f (&ray_seam)[2][2][8], Quat4f out_p[64], Quat4f out_m[64])
{
    constexpr int DELTA = 8 + DC_SOUTH;
    Quat4f A_p[64], B_p[64], A_m[64], B_m[64];
    for (int i = 0; i < 64; ++i) { A_p[i] = A_m[i] = a[i]; B_p[i] = B_m[i] = b[i]; }

    for (int w = 0; w < 2; ++w) {
        for (int s : {1, 2}) {
            Quat4f An[32], Bn[32];
            for (int l = 0; l < 32; ++l) {
                const int rl = l >> 3, col = l & 7;
                const int sc = col - s * DC_SOUTH;
                const bool ok = (rl >= s && sc >= 0 && sc < 8);
                const int sl = ok ? (l - s * DELTA) : l;
                if (sl < 0 || sl >= 32) std::abort();
                Bn[l] = ok ? q_add(B_p[w * 32 + l], q_mul(A_p[w * 32 + l], B_p[w * 32 + sl])) : B_p[w * 32 + l];
                An[l] = ok ? q_mul(A_p[w * 32 + l], A_p[w * 32 + sl]) : A_p[w * 32 + l];
            }
            for (int l = 0; l < 32; ++l) { A_p[w * 32 + l] = An[l]; B_p[w * 32 + l] = Bn[l]; }
        }
        for (int s : {1, 2}) {
            Quat4f An[32], Bn[32];
            for (int l = 0; l < 32; ++l) {
                const int rl = l >> 3, col = l & 7;
                const int sc = col + s * DC_SOUTH;
                const bool ok = (rl <= 3 - s && sc >= 0 && sc < 8);
                const int sl = ok ? (l + s * DELTA) : l;
                if (sl < 0 || sl >= 32) std::abort();
                Bn[l] = ok ? q_add(B_m[w * 32 + l], q_mul(A_m[w * 32 + l], B_m[w * 32 + sl])) : B_m[w * 32 + l];
                An[l] = ok ? q_mul(A_m[w * 32 + l], A_m[w * 32 + sl]) : A_m[w * 32 + l];
            }
            for (int l = 0; l < 32; ++l) { A_m[w * 32 + l] = An[l]; B_m[w * 32 + l] = Bn[l]; }
        }
    }

    for (int col = 0; col < 8; ++col) {
        ray_seam[buf_idx][0][col] = B_p[0 * 32 + 3 * 8 + col];
        ray_seam[buf_idx][1][col] = B_m[1 * 32 + 0 * 8 + col];
    }

    Quat4f seam_in_p[64], seam_in_m[64];
    for (int sq = 0; sq < 64; ++sq) {
        const int w = sq >> 5, l = sq & 31, rl = l >> 3, col = l & 7;
        seam_in_p[sq] = Quat4f::zero();
        if (w == 1) {
            const int cs = col - (rl + 1) * DC_SOUTH;
            if (cs >= 0 && cs < 8) {
                seam_in_p[sq] = ray_seam[buf_idx][0][cs];
                B_p[sq] = q_add(B_p[sq], q_mul(A_p[sq], seam_in_p[sq]));
            }
        }
        seam_in_m[sq] = Quat4f::zero();
        if (w == 0) {
            const int cs = col + (4 - rl) * DC_SOUTH;
            if (cs >= 0 && cs < 8) {
                seam_in_m[sq] = ray_seam[buf_idx][1][cs];
                B_m[sq] = q_add(B_m[sq], q_mul(A_m[sq], seam_in_m[sq]));
            }
        }
    }

    for (int sq = 0; sq < 64; ++sq) {
        const int w = sq >> 5, l = sq & 31, rl = l >> 3, col = l & 7;
        {
            const int sc = col - DC_SOUTH;
            const bool c_ok = (sc >= 0 && sc < 8);
            const int sl = (rl >= 1 && c_ok) ? (l - DELTA) : l;
            if (!c_ok) out_p[sq] = Quat4f::zero();
            else if (rl >= 1) out_p[sq] = B_p[w * 32 + sl];
            else if (w == 1) out_p[sq] = seam_in_p[sq];
            else out_p[sq] = Quat4f::zero();
        }
        {
            const int sc = col + DC_SOUTH;
            const bool c_ok = (sc >= 0 && sc < 8);
            const int sl = (rl <= 2 && c_ok) ? (l + DELTA) : l;
            if (!c_ok) out_m[sq] = Quat4f::zero();
            else if (rl <= 2) out_m[sq] = B_m[w * 32 + sl];
            else if (w == 0) out_m[sq] = seam_in_m[sq];
            else out_m[sq] = Quat4f::zero();
        }
    }
}

template <int STRIDE>
inline float sim_iso_3x3(const float (&tile)[64][STRIDE], int r, int c, int ch,
                         float wc, float wk, float wd) {
    float acc = wc * tile[r * 8 + c][ch];
    float sc = 0.0f, sd = 0.0f;
    if (r > 0) {
        sc += tile[(r - 1) * 8 + c][ch];
        if (c > 0) sd += tile[(r - 1) * 8 + (c - 1)][ch];
        if (c < 7) sd += tile[(r - 1) * 8 + (c + 1)][ch];
    }
    if (r < 7) {
        sc += tile[(r + 1) * 8 + c][ch];
        if (c > 0) sd += tile[(r + 1) * 8 + (c - 1)][ch];
        if (c < 7) sd += tile[(r + 1) * 8 + (c + 1)][ch];
    }
    if (c > 0) sc += tile[r * 8 + (c - 1)][ch];
    if (c < 7) sc += tile[r * 8 + (c + 1)][ch];
    return std::fmaf(wd, sd, std::fmaf(wk, sc, acc));
}

StageOutputsF run_fused_2warp_simulator(
    const std::vector<float>& psi_in,
    const std::vector<float>& xb_in,
    const std::vector<float>& stiff_in,
    const StageWeights& W,
    int B)
{
    const int C = W.C, F_in = W.F_in, H_stage = W.H_stage, H_link = W.H_link;
    const int node_dim = 3 * C + F_in;
    const int mix_in_dim = 30 * C + F_in;

    StageOutputsF out;
    out.psi_out.resize(static_cast<size_t>(B) * C * 64 * 4);
    out.vertex_curv.resize(static_cast<size_t>(B) * 3 * C * 64);
    out.wilson.resize(static_cast<size_t>(B) * C * 49);
    out.skyrmion.resize(static_cast<size_t>(B) * C * 49);

    SimBoardWorkspace ws{};

    for (int b = 0; b < B; ++b) {
        // Per-thread registers for all 64 threads of board b
        std::vector<std::vector<Quat4f>> psi(64, std::vector<Quat4f>(C));
        std::vector<std::vector<float>> node(64, std::vector<float>(node_dim));
        std::vector<std::vector<float>> h_mix(64, std::vector<float>(H_stage));
        float stiffness[64];

        for (int sq = 0; sq < 64; ++sq) {
            stiffness[sq] = stiff_in[static_cast<size_t>(b) * 64 + sq];
            for (int c = 0; c < C; ++c) {
                const size_t idx = ((static_cast<size_t>(b) * C + c) * 64 + sq) * 4;
                psi[sq][c] = {psi_in[idx], psi_in[idx + 1], psi_in[idx + 2], psi_in[idx + 3]};
                const Vec3<float> s2 = hopf_project(psi[sq][c]);
                node[sq][c * 3 + 0] = s2.x;
                node[sq][c * 3 + 1] = s2.y;
                node[sq][c * 3 + 2] = s2.z;
            }
            for (int f = 0; f < F_in; ++f) {
                node[sq][3 * C + f] = xb_in[(static_cast<size_t>(b) * F_in + f) * 64 + sq];
            }
            for (int h = 0; h < H_stage; ++h) {
                float acc = W.mix_b1[h];
                const float* wr = W.mix_w1.data() + static_cast<size_t>(h) * mix_in_dim;
                for (int k = 0; k < node_dim; ++k) acc = std::fmaf(wr[k], node[sq][k], acc);
                h_mix[sq][h] = acc;
            }
        }

        auto stream_hmix = [&](int sq, int in_ch, float val) {
            for (int h = 0; h < H_stage; ++h) {
                h_mix[sq][h] = std::fmaf(W.mix_w1[static_cast<size_t>(h) * mix_in_dim + in_ch], val, h_mix[sq][h]);
            }
        };

        // --- Step 1: RayHolonomy (2-warp shuffles + ping-pong dual-seam SMEM) ---
        int ray_pair_slot = 0;
        for (int c = 0; c < C; ++c) {
            Quat4f a_c[64], b_c[64], a_d[64], b_d[64];
            for (int sq = 0; sq < 64; ++sq) {
                float rc[4], rd[4];
                for (int j = 0; j < 4; ++j) {
                    const int r_ch = c * 4 + j;
                    float ac = W.ray_card_b[r_ch], ad = W.ray_diag_b[r_ch];
                    const float* wc = W.ray_card_w.data() + static_cast<size_t>(r_ch) * node_dim;
                    const float* wd = W.ray_diag_w.data() + static_cast<size_t>(r_ch) * node_dim;
                    for (int k = 0; k < node_dim; ++k) {
                        ac = std::fmaf(wc[k], node[sq][k], ac);
                        ad = std::fmaf(wd[k], node[sq][k], ad);
                    }
                    rc[j] = ac; rd[j] = ad;
                }
                const float ac_v = sigmoid_t(rc[3]) * 0.92f;
                a_c[sq] = q_scale(q_exp<float>({rc[0] * 0.5f, rc[1] * 0.5f, rc[2] * 0.5f}), ac_v);
                b_c[sq] = q_scale(psi[sq][c], 1.0f - ac_v);
                const float ad_v = sigmoid_t(rd[3]) * 0.92f;
                a_d[sq] = q_scale(q_exp<float>({rd[0] * 0.5f, rd[1] * 0.5f, rd[2] * 0.5f}), ad_v);
                b_d[sq] = q_scale(psi[sq][c], 1.0f - ad_v);
            }

            Quat4f in_e[64], in_w[64], in_s[64], in_n[64], in_se[64], in_nw[64], in_sw[64], in_ne[64];
            sim_scan_horizontal_2warp<+1>(a_c, b_c, in_e);
            sim_scan_horizontal_2warp<-1>(a_c, b_c, in_w);
            sim_scan_interwarp_pair<0>(a_c, b_c, ray_pair_slot++ & 1, ws.ray_seam, in_s, in_n);
            sim_scan_interwarp_pair<+1>(a_d, b_d, ray_pair_slot++ & 1, ws.ray_seam, in_se, in_nw);
            sim_scan_interwarp_pair<-1>(a_d, b_d, ray_pair_slot++ & 1, ws.ray_seam, in_sw, in_ne);

            for (int sq = 0; sq < 64; ++sq) {
                const Quat4f h_e  = q_rel_holonomy(psi[sq][c], in_e[sq]);
                const Quat4f h_w  = q_rel_holonomy(psi[sq][c], in_w[sq]);
                const Quat4f h_s  = q_rel_holonomy(psi[sq][c], in_s[sq]);
                const Quat4f h_n  = q_rel_holonomy(psi[sq][c], in_n[sq]);
                const Quat4f h_se = q_rel_holonomy(psi[sq][c], in_se[sq]);
                const Quat4f h_nw = q_rel_holonomy(psi[sq][c], in_nw[sq]);
                const Quat4f h_sw = q_rel_holonomy(psi[sq][c], in_sw[sq]);
                const Quat4f h_ne = q_rel_holonomy(psi[sq][c], in_ne[sq]);

                const Quat4f cs = q_scale(q_add(q_add(h_e, h_w), q_add(h_s, h_n)), 0.25f);
                const Quat4f cb = q_scale(q_add(q_hadamard(h_e, h_w), q_hadamard(h_s, h_n)), 0.5f);
                const Quat4f ds = q_scale(q_add(q_add(h_se, h_nw), q_add(h_sw, h_ne)), 0.25f);
                const Quat4f db = q_scale(q_add(q_hadamard(h_se, h_nw), q_hadamard(h_sw, h_ne)), 0.5f);

                const float r16[16] = {
                    cs.w, cs.x, cs.y, cs.z, cb.w, cb.x, cb.y, cb.z,
                    ds.w, ds.x, ds.y, ds.z, db.w, db.x, db.y, db.z
                };
                for (int j = 0; j < 16; ++j) stream_hmix(sq, node_dim + c * 16 + j, r16[j]);
            }
        }

        // --- Step 2: ChiralPerimeterInflow (28-ring SMEM + 3x3 inflow) ---
        const int perim_col_base = node_dim + 16 * C;
        for (int c = 0; c < C; ++c) {
            Quat4f a_ring[28], b_ring[28];
            for (int sq = 0; sq < 64; ++sq) {
                const int rp = SQ_TO_RING[sq];
                if (rp < 0) continue;
                float rr[4];
                for (int j = 0; j < 4; ++j) {
                    const int r_ch = c * 4 + j;
                    float acc = W.ring_b[r_ch];
                    const float* wr = W.ring_w.data() + static_cast<size_t>(r_ch) * node_dim;
                    for (int k = 0; k < node_dim; ++k) acc = std::fmaf(wr[k], node[sq][k], acc);
                    rr[j] = acc;
                }
                const float ar = sigmoid_t(rr[3]) * 0.90f;
                a_ring[rp] = q_scale(q_exp<float>({rr[0] * 0.5f, rr[1] * 0.5f, rr[2] * 0.5f}), ar);
                b_ring[rp] = q_scale(psi[sq][c], 1.0f - ar);
            }

            Quat4f h_dir[2][28];
            for (int d_i = 0; d_i < 2; ++d_i) {
                const int dir = (d_i == 0) ? +1 : -1;
                for (int rp = 0; rp < 28; ++rp) {
                    ws.perim.ring_a[0][rp] = a_ring[rp];
                    ws.perim.ring_b[0][rp] = b_ring[rp];
                }
                for (int s_i = 0; s_i < 4; ++s_i) {
                    const int cur = s_i & 1, nxt = cur ^ 1, stride = 1 << s_i;
                    for (int rp = 0; rp < 28; ++rp) {
                        const int src = (rp - dir * stride + 28) % 28;
                        ws.perim.ring_b[nxt][rp] = q_add(ws.perim.ring_b[cur][rp],
                            q_mul(ws.perim.ring_a[cur][rp], ws.perim.ring_b[cur][src]));
                        ws.perim.ring_a[nxt][rp] = q_mul(ws.perim.ring_a[cur][rp], ws.perim.ring_a[cur][src]);
                    }
                }
                for (int rp = 0; rp < 28; ++rp) {
                    const int src_in = (rp - dir + 28) % 28;
                    const int sq = PERIM_FLAT_IDX[rp];
                    h_dir[d_i][rp] = q_rel_holonomy(psi[sq][c], ws.perim.ring_b[0][src_in]);
                }
            }

            for (int sq = 0; sq < 64; ++sq) {
                const int rp = SQ_TO_RING[sq];
                if (rp >= 0) {
                    const Quat4f& cw = h_dir[0][rp];
                    const Quat4f& ccw = h_dir[1][rp];
                    ws.perim.grid[sq][0] = 0.5f * (cw.w + ccw.w);
                    ws.perim.grid[sq][1] = 0.5f * (cw.x + ccw.x);
                    ws.perim.grid[sq][2] = 0.5f * (cw.y + ccw.y);
                    ws.perim.grid[sq][3] = 0.5f * (cw.z + ccw.z);
                    ws.perim.grid[sq][4] = std::sqrt((cw.w - ccw.w) * (cw.w - ccw.w) + 1e-6f);
                    ws.perim.grid[sq][5] = std::sqrt((cw.x - ccw.x) * (cw.x - ccw.x) + 1e-6f);
                    ws.perim.grid[sq][6] = std::sqrt((cw.y - ccw.y) * (cw.y - ccw.y) + 1e-6f);
                    ws.perim.grid[sq][7] = std::sqrt((cw.z - ccw.z) * (cw.z - ccw.z) + 1e-6f);
                } else {
                    for (int j = 0; j < 8; ++j) ws.perim.grid[sq][j] = 0.0f;
                }
            }

            for (int sq = 0; sq < 64; ++sq) {
                const int r = sq >> 3, col = sq & 7;
                for (int j = 0; j < 8; ++j) {
                    const int ch = c * 8 + j;
                    const float iv = sim_iso_3x3<8>(
                        ws.perim.grid, r, col, j,
                        W.inflow_wc[ch], W.inflow_wk[ch], W.inflow_wd[ch]);
                    stream_hmix(sq, perim_col_base + ch, iv);
                }
            }
        }

        // --- Step 3: PlaquetteTwist (Factorized warp-shuffle + row-4 seam) ---
        std::vector<std::vector<float>> omega_h(64, std::vector<float>(3 * C, 0.0f));
        std::vector<std::vector<float>> omega_v(64, std::vector<float>(3 * C, 0.0f));

        for (int ht = 0; ht < H_link; ht += 8) {
            const int h_cnt = std::min(8, H_link - ht);
            float p_loc[64][8], q_loc[64][8];
            for (int sq = 0; sq < 64; ++sq) {
                const int w = sq >> 5, l = sq & 31, rl = l >> 3, col = l & 7;
                for (int k = 0; k < h_cnt; ++k) {
                    const int h = ht + k;
                    const float* wu = W.link_w1.data() + static_cast<size_t>(h) * (2 * node_dim);
                    const float* wv = wu + node_dim;
                    float pv = 0.0f, qv = 0.0f;
                    for (int d = 0; d < node_dim; ++d) {
                        pv = std::fmaf(wu[d], node[sq][d], pv);
                        qv = std::fmaf(wv[d], node[sq][d], qv);
                    }
                    p_loc[sq][k] = pv;
                    q_loc[sq][k] = qv;
                    if (w == 1 && rl == 0) {
                        ws.plaq_a.pq_seam[k][0][col] = pv;
                        ws.plaq_a.pq_seam[k][1][col] = qv;
                    }
                }
            }
            for (int sq = 0; sq < 64; ++sq) {
                const int w = sq >> 5, l = sq & 31, rl = l >> 3, col = l & 7;
                const int row = (w << 2) | rl;
                for (int k = 0; k < h_cnt; ++k) {
                    const int h = ht + k;
                    const float b1 = W.link_b1[h];
                    const float pc = p_loc[sq][k], qc = q_loc[sq][k];
                    const int sl_r = (l + 1 < 32) ? (w * 32 + l + 1) : sq;
                    const float dh = (col < 7)
                        ? 0.5f * (silu_t(pc + q_loc[sl_r][k] + b1) - silu_t(p_loc[sl_r][k] + qc + b1))
                        : 0.0f;
                    float dv = 0.0f;
                    if (row < 7) {
                        const int sl_d = (l + 8 < 32) ? (w * 32 + l + 8) : sq;
                        const float pd = (w == 0 && rl == 3) ? ws.plaq_a.pq_seam[k][0][col] : p_loc[sl_d][k];
                        const float qd = (w == 0 && rl == 3) ? ws.plaq_a.pq_seam[k][1][col] : q_loc[sl_d][k];
                        dv = 0.5f * (silu_t(pc + qd + b1) - silu_t(pd + qc + b1));
                    }
                    for (int oc = 0; oc < 3 * C; ++oc) {
                        const float w2 = W.link_w2[static_cast<size_t>(oc) * H_link + h];
                        omega_h[sq][oc] = std::fmaf(w2, dh, omega_h[sq][oc]);
                        omega_v[sq][oc] = std::fmaf(w2, dv, omega_v[sq][oc]);
                    }
                }
            }
        }

        const int plaq_col_base = node_dim + 24 * C;
        for (int c = 0; c < C; ++c) {
            for (int sq = 0; sq < 64; ++sq) {
                const int row = sq >> 3, col = sq & 7;
                ws.plaq_b.u_h[sq] = (col < 7)
                    ? q_exp<float>({omega_h[sq][c * 3 + 0], omega_h[sq][c * 3 + 1], omega_h[sq][c * 3 + 2]})
                    : Quat4f::identity();
                ws.plaq_b.u_v[sq] = (row < 7)
                    ? q_exp<float>({omega_v[sq][c * 3 + 0], omega_v[sq][c * 3 + 1], omega_v[sq][c * 3 + 2]})
                    : Quat4f::identity();
                ws.plaq_b.n_s2[sq][0] = node[sq][c * 3 + 0];
                ws.plaq_b.n_s2[sq][1] = node[sq][c * 3 + 1];
                ws.plaq_b.n_s2[sq][2] = node[sq][c * 3 + 2];
            }
            for (int r = 0; r < 7; ++r) {
                for (int col = 0; col < 7; ++col) {
                    const Quat4f W_sq = q_mul(
                        q_mul(ws.plaq_b.u_h[r * 8 + col], ws.plaq_b.u_v[r * 8 + col + 1]),
                        q_mul(q_conj(ws.plaq_b.u_h[(r + 1) * 8 + col]), q_conj(ws.plaq_b.u_v[r * 8 + col])));
                    const float wilson = 1.0f - W_sq.w;
                    const float curvim = std::sqrt(W_sq.x * W_sq.x + W_sq.y * W_sq.y + W_sq.z * W_sq.z + 1e-6f);
                    auto ln = [&](int rr, int cc) -> Vec3<float> {
                        const int i = rr * 8 + cc;
                        return {ws.plaq_b.n_s2[i][0], ws.plaq_b.n_s2[i][1], ws.plaq_b.n_s2[i][2]};
                    };
                    const Vec3<float> n1 = ln(r, col), n2 = ln(r, col + 1), n3 = ln(r + 1, col + 1), n4 = ln(r + 1, col);
                    const float q1 = sph_tri_area(n1, n2, n3) + sph_tri_area(n1, n3, n4);
                    const float q2 = sph_tri_area(n2, n3, n4) + sph_tri_area(n2, n4, n1);
                    const float sq_val = (q1 + q2) / (8.0f * PI_F);
                    const float skyrm = std::sqrt(sq_val * sq_val + 1e-8f);
                    ws.plaq_b.plaq_feat[r][col][0] = wilson;
                    ws.plaq_b.plaq_feat[r][col][1] = curvim;
                    ws.plaq_b.plaq_feat[r][col][2] = skyrm;
                    const size_t pi = (static_cast<size_t>(b) * C + c) * 49 + r * 7 + col;
                    out.wilson[pi] = wilson;
                    out.skyrmion[pi] = skyrm;
                }
            }
            for (int sq = 0; sq < 64; ++sq) {
                const int r = sq >> 3, col = sq & 7;
                float vs[3] = {0.f, 0.f, 0.f};
                int cnt = 0;
                for (int dr = -1; dr <= 0; ++dr) {
                    const int pr = r + dr;
                    if (pr < 0 || pr >= 7) continue;
                    for (int dc = -1; dc <= 0; ++dc) {
                        const int pc = col + dc;
                        if (pc < 0 || pc >= 7) continue;
                        vs[0] += ws.plaq_b.plaq_feat[pr][pc][0];
                        vs[1] += ws.plaq_b.plaq_feat[pr][pc][1];
                        vs[2] += ws.plaq_b.plaq_feat[pr][pc][2];
                        ++cnt;
                    }
                }
                const float inv = 1.0f / static_cast<float>(cnt);
                const size_t vb = static_cast<size_t>(b) * (3 * C) * 64 + sq;
                out.vertex_curv[vb + static_cast<size_t>(c) * 64] = vs[0] * inv;
                out.vertex_curv[vb + static_cast<size_t>(C + c) * 64] = vs[1] * inv;
                out.vertex_curv[vb + static_cast<size_t>(2 * C + c) * 64] = vs[2] * inv;
                stream_hmix(sq, plaq_col_base + c, vs[0] * inv);
                stream_hmix(sq, plaq_col_base + C + c, vs[1] * inv);
                stream_hmix(sq, plaq_col_base + 2 * C + c, vs[2] * inv);
            }
        }

        // --- Step 4: KeldyshMix + Fused SU(2) Rotor Update ---
        std::vector<std::vector<float>> d_omega(64, std::vector<float>(3 * C));
        for (int sq = 0; sq < 64; ++sq)
            for (int oc = 0; oc < 3 * C; ++oc) d_omega[sq][oc] = W.mix_b2[oc];

        for (int ht = 0; ht < H_stage; ht += 16) {
            const int h_cnt = std::min(16, H_stage - ht);
            for (int sq = 0; sq < 64; ++sq)
                for (int k = 0; k < h_cnt; ++k) ws.mix_tile[sq][k] = silu_t(h_mix[sq][ht + k]);
            for (int sq = 0; sq < 64; ++sq) {
                const int r = sq >> 3, col = sq & 7;
                for (int k = 0; k < h_cnt; ++k) {
                    const int h = ht + k;
                    const float act = silu_t(sim_iso_3x3<16>(
                        ws.mix_tile, r, col, k, W.mix_wc[h], W.mix_wk[h], W.mix_wd[h]));
                    for (int oc = 0; oc < 3 * C; ++oc) {
                        d_omega[sq][oc] = std::fmaf(W.mix_w2[static_cast<size_t>(oc) * H_stage + h], act, d_omega[sq][oc]);
                    }
                }
            }
        }

        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < C; ++c) {
                const Quat4f pn = q_mul(
                    q_exp<float>({d_omega[sq][c * 3 + 0] * stiffness[sq],
                                  d_omega[sq][c * 3 + 1] * stiffness[sq],
                                  d_omega[sq][c * 3 + 2] * stiffness[sq]}),
                    psi[sq][c]);
                const size_t idx = ((static_cast<size_t>(b) * C + c) * 64 + sq) * 4;
                out.psi_out[idx + 0] = pn.w;
                out.psi_out[idx + 1] = pn.x;
                out.psi_out[idx + 2] = pn.y;
                out.psi_out[idx + 3] = pn.z;
            }
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// 2. Independent Double-Precision Unfused Reference (Direct Mathematical Spec)
// ----------------------------------------------------------------------------

void ref_ray_2d_d(const Quat4d a[64], const Quat4d b[64], int dr, int dc, Quat4d out_in[64]) {
    // Direct sequential recurrence m[x] = b[x] + a[x] * m[x - d] (NOT Kogge-Stone!)
    // Proves associativity & exact equivalence of 3-step Kogge-Stone to exact ray transport!
    Quat4d m[64];
    const int r_start = (dr > 0) ? 0 : 7;
    const int r_step  = (dr > 0) ? 1 : -1;
    const int c_start = (dc > 0) ? 0 : 7;
    const int c_step  = (dc > 0) ? 1 : -1;
    for (int ri = 0; ri < 8; ++ri) {
        const int r = r_start + ri * r_step;
        for (int ci = 0; ci < 8; ++ci) {
            const int c = c_start + ci * c_step;
            const int pr = r - dr, pc = c - dc;
            const Quat4d prev = (pr >= 0 && pr < 8 && pc >= 0 && pc < 8)
                ? m[pr * 8 + pc] : Quat4d::zero();
            m[r * 8 + c] = q_add(b[r * 8 + c], q_mul(a[r * 8 + c], prev));
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            const int pr = r - dr, pc = c - dc;
            out_in[r * 8 + c] = (pr >= 0 && pr < 8 && pc >= 0 && pc < 8)
                ? m[pr * 8 + pc] : Quat4d::zero();
        }
    }
}

void ref_ring_4step_d(const Quat4d a[28], const Quat4d b[28], int dir, Quat4d out_in[28]) {
    // Direct 4-step cyclic roll matching `_kogge_stone_ring_scan_1d` in operators.py
    Quat4d A[28], B[28], An[28], Bn[28];
    for (int i = 0; i < 28; ++i) { A[i] = a[i]; B[i] = b[i]; }
    for (int stride : {1, 2, 4, 8}) {
        for (int p = 0; p < 28; ++p) {
            const int src = (p - dir * stride + 28) % 28;
            Bn[p] = q_add(B[p], q_mul(A[p], B[src]));
            An[p] = q_mul(A[p], A[src]);
        }
        for (int i = 0; i < 28; ++i) { A[i] = An[i]; B[i] = Bn[i]; }
    }
    for (int p = 0; p < 28; ++p) out_in[p] = B[(p - dir + 28) % 28];
}

StageOutputsD run_double_precision_reference(
    const std::vector<float>& psi_in,
    const std::vector<float>& xb_in,
    const std::vector<float>& stiff_in,
    const StageWeights& W,
    int B)
{
    const int C = W.C, F_in = W.F_in, H_stage = W.H_stage, H_link = W.H_link;
    const int node_dim = 3 * C + F_in;
    const int mix_in_dim = 30 * C + F_in;

    StageOutputsD out;
    out.psi_out.resize(static_cast<size_t>(B) * C * 64 * 4);
    out.vertex_curv.resize(static_cast<size_t>(B) * 3 * C * 64);
    out.wilson.resize(static_cast<size_t>(B) * C * 49);
    out.skyrmion.resize(static_cast<size_t>(B) * C * 49);

    for (int b = 0; b < B; ++b) {
        std::vector<std::vector<Quat4d>> psi(C, std::vector<Quat4d>(64));
        std::vector<std::vector<double>> node(64, std::vector<double>(node_dim));
        std::vector<std::vector<double>> parts(64, std::vector<double>(mix_in_dim, 0.0));

        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < C; ++c) {
                const size_t idx = ((static_cast<size_t>(b) * C + c) * 64 + sq) * 4;
                psi[c][sq] = {psi_in[idx], psi_in[idx + 1], psi_in[idx + 2], psi_in[idx + 3]};
                const Vec3<double> s2 = hopf_project(psi[c][sq]);
                node[sq][c * 3 + 0] = parts[sq][c * 3 + 0] = s2.x;
                node[sq][c * 3 + 1] = parts[sq][c * 3 + 1] = s2.y;
                node[sq][c * 3 + 2] = parts[sq][c * 3 + 2] = s2.z;
            }
            for (int f = 0; f < F_in; ++f) {
                const double xv = xb_in[(static_cast<size_t>(b) * F_in + f) * 64 + sq];
                node[sq][3 * C + f] = parts[sq][3 * C + f] = xv;
            }
        }

        // 1. RayHolonomy (direct sequential recurrence in FP64)
        for (int c = 0; c < C; ++c) {
            Quat4d a_c[64], b_c[64], a_d[64], b_d[64];
            for (int sq = 0; sq < 64; ++sq) {
                double rc[4], rd[4];
                for (int j = 0; j < 4; ++j) {
                    const int r_ch = c * 4 + j;
                    double ac = W.ray_card_b[r_ch], ad = W.ray_diag_b[r_ch];
                    for (int k = 0; k < node_dim; ++k) {
                        ac += static_cast<double>(W.ray_card_w[r_ch * node_dim + k]) * node[sq][k];
                        ad += static_cast<double>(W.ray_diag_w[r_ch * node_dim + k]) * node[sq][k];
                    }
                    rc[j] = ac; rd[j] = ad;
                }
                const double ac_v = sigmoid_t(rc[3]) * 0.92;
                a_c[sq] = q_scale(q_exp<double>({rc[0] * 0.5, rc[1] * 0.5, rc[2] * 0.5}), ac_v);
                b_c[sq] = q_scale(psi[c][sq], 1.0 - ac_v);
                const double ad_v = sigmoid_t(rd[3]) * 0.92;
                a_d[sq] = q_scale(q_exp<double>({rd[0] * 0.5, rd[1] * 0.5, rd[2] * 0.5}), ad_v);
                b_d[sq] = q_scale(psi[c][sq], 1.0 - ad_v);
            }
            Quat4d ie[64], iw[64], is[64], in[64], ise[64], inw[64], isw[64], ine[64];
            ref_ray_2d_d(a_c, b_c,  0,  1, ie);  ref_ray_2d_d(a_c, b_c,  0, -1, iw);
            ref_ray_2d_d(a_c, b_c,  1,  0, is);  ref_ray_2d_d(a_c, b_c, -1,  0, in);
            ref_ray_2d_d(a_d, b_d,  1,  1, ise); ref_ray_2d_d(a_d, b_d, -1, -1, inw);
            ref_ray_2d_d(a_d, b_d,  1, -1, isw); ref_ray_2d_d(a_d, b_d, -1,  1, ine);
            for (int sq = 0; sq < 64; ++sq) {
                const Quat4d he = q_rel_holonomy(psi[c][sq], ie[sq]);
                const Quat4d hw = q_rel_holonomy(psi[c][sq], iw[sq]);
                const Quat4d hs = q_rel_holonomy(psi[c][sq], is[sq]);
                const Quat4d hn = q_rel_holonomy(psi[c][sq], in[sq]);
                const Quat4d hse = q_rel_holonomy(psi[c][sq], ise[sq]);
                const Quat4d hnw = q_rel_holonomy(psi[c][sq], inw[sq]);
                const Quat4d hsw = q_rel_holonomy(psi[c][sq], isw[sq]);
                const Quat4d hne = q_rel_holonomy(psi[c][sq], ine[sq]);
                const Quat4d cs = q_scale(q_add(q_add(he, hw), q_add(hs, hn)), 0.25);
                const Quat4d cb = q_scale(q_add(q_hadamard(he, hw), q_hadamard(hs, hn)), 0.5);
                const Quat4d ds = q_scale(q_add(q_add(hse, hnw), q_add(hsw, hne)), 0.25);
                const Quat4d db = q_scale(q_add(q_hadamard(hse, hnw), q_hadamard(hsw, hne)), 0.5);
                const double vals[16] = {
                    cs.w, cs.x, cs.y, cs.z, cb.w, cb.x, cb.y, cb.z,
                    ds.w, ds.x, ds.y, ds.z, db.w, db.x, db.y, db.z
                };
                for (int j = 0; j < 16; ++j) parts[sq][node_dim + c * 16 + j] = vals[j];
            }
        }

        // 2. ChiralPerimeterInflow (FP64)
        std::vector<std::vector<double>> pgrid(8 * C, std::vector<double>(64, 0.0));
        for (int c = 0; c < C; ++c) {
            Quat4d ar[28], br[28], icw[28], iccw[28];
            for (int rp = 0; rp < 28; ++rp) {
                const int sq = PERIM_FLAT_IDX[rp];
                double rr[4];
                for (int j = 0; j < 4; ++j) {
                    const int r_ch = c * 4 + j;
                    double acc = W.ring_b[r_ch];
                    for (int k = 0; k < node_dim; ++k)
                        acc += static_cast<double>(W.ring_w[r_ch * node_dim + k]) * node[sq][k];
                    rr[j] = acc;
                }
                const double av = sigmoid_t(rr[3]) * 0.90;
                ar[rp] = q_scale(q_exp<double>({rr[0] * 0.5, rr[1] * 0.5, rr[2] * 0.5}), av);
                br[rp] = q_scale(psi[c][sq], 1.0 - av);
            }
            ref_ring_4step_d(ar, br, +1, icw);
            ref_ring_4step_d(ar, br, -1, iccw);
            for (int rp = 0; rp < 28; ++rp) {
                const int sq = PERIM_FLAT_IDX[rp];
                const Quat4d hcw = q_rel_holonomy(psi[c][sq], icw[rp]);
                const Quat4d hccw = q_rel_holonomy(psi[c][sq], iccw[rp]);
                pgrid[c * 8 + 0][sq] = 0.5 * (hcw.w + hccw.w);
                pgrid[c * 8 + 1][sq] = 0.5 * (hcw.x + hccw.x);
                pgrid[c * 8 + 2][sq] = 0.5 * (hcw.y + hccw.y);
                pgrid[c * 8 + 3][sq] = 0.5 * (hcw.z + hccw.z);
                pgrid[c * 8 + 4][sq] = std::sqrt((hcw.w - hccw.w) * (hcw.w - hccw.w) + 1e-6);
                pgrid[c * 8 + 5][sq] = std::sqrt((hcw.x - hccw.x) * (hcw.x - hccw.x) + 1e-6);
                pgrid[c * 8 + 6][sq] = std::sqrt((hcw.y - hccw.y) * (hcw.y - hccw.y) + 1e-6);
                pgrid[c * 8 + 7][sq] = std::sqrt((hcw.z - hccw.z) * (hcw.z - hccw.z) + 1e-6);
            }
        }
        for (int ch = 0; ch < 8 * C; ++ch) {
            for (int r = 0; r < 8; ++r) {
                for (int col = 0; col < 8; ++col) {
                    double acc = static_cast<double>(W.inflow_wc[ch]) * pgrid[ch][r * 8 + col];
                    double sc = 0.0, sd = 0.0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            const int nr = r + dr, nc = col + dc;
                            if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) continue;
                            if (dr == 0 || dc == 0) sc += pgrid[ch][nr * 8 + nc];
                            else sd += pgrid[ch][nr * 8 + nc];
                        }
                    }
                    parts[r * 8 + col][node_dim + 16 * C + ch] =
                        acc + static_cast<double>(W.inflow_wk[ch]) * sc + static_cast<double>(W.inflow_wd[ch]) * sd;
                }
            }
        }

        // 3. PlaquetteTwist (unfactorized direct concat(u, v) vs concat(v, u) in FP64!)
        auto eval_edge = [&](int sq_u, int sq_v, std::vector<Quat4d>& out_q) {
            std::vector<double> h_uv(H_link), h_vu(H_link);
            for (int h = 0; h < H_link; ++h) {
                double suv = W.link_b1[h], svu = W.link_b1[h];
                for (int d = 0; d < node_dim; ++d) {
                    const double wu = W.link_w1[h * 2 * node_dim + d];
                    const double wv = W.link_w1[h * 2 * node_dim + node_dim + d];
                    suv += wu * node[sq_u][d] + wv * node[sq_v][d];
                    svu += wu * node[sq_v][d] + wv * node[sq_u][d];
                }
                h_uv[h] = silu_t(suv);
                h_vu[h] = silu_t(svu);
            }
            out_q.resize(C);
            for (int c = 0; c < C; ++c) {
                double om[3] = {0.0, 0.0, 0.0};
                for (int j = 0; j < 3; ++j) {
                    double duv = 0.0, dvu = 0.0;
                    for (int h = 0; h < H_link; ++h) {
                        const double w2 = W.link_w2[(c * 3 + j) * H_link + h];
                        duv += w2 * h_uv[h];
                        dvu += w2 * h_vu[h];
                    }
                    om[j] = 0.5 * (duv - dvu);
                }
                out_q[c] = q_exp<double>({om[0], om[1], om[2]});
            }
        };

        std::vector<std::vector<Quat4d>> u_h(64), u_v(64);
        for (int r = 0; r < 8; ++r)
            for (int col = 0; col < 7; ++col) eval_edge(r * 8 + col, r * 8 + col + 1, u_h[r * 8 + col]);
        for (int r = 0; r < 7; ++r)
            for (int col = 0; col < 8; ++col) eval_edge(r * 8 + col, (r + 1) * 8 + col, u_v[r * 8 + col]);

        for (int c = 0; c < C; ++c) {
            double pf[7][7][3];
            for (int r = 0; r < 7; ++r) {
                for (int col = 0; col < 7; ++col) {
                    const Quat4d W_sq = q_mul(
                        q_mul(u_h[r * 8 + col][c], u_v[r * 8 + col + 1][c]),
                        q_mul(q_conj(u_h[(r + 1) * 8 + col][c]), q_conj(u_v[r * 8 + col][c])));
                    const double wilson = 1.0 - W_sq.w;
                    const double curvim = std::sqrt(W_sq.x * W_sq.x + W_sq.y * W_sq.y + W_sq.z * W_sq.z + 1e-6);
                    auto ln = [&](int rr, int cc) -> Vec3<double> {
                        const int s = rr * 8 + cc;
                        return {node[s][c * 3 + 0], node[s][c * 3 + 1], node[s][c * 3 + 2]};
                    };
                    const Vec3<double> n1 = ln(r, col), n2 = ln(r, col + 1), n3 = ln(r + 1, col + 1), n4 = ln(r + 1, col);
                    const double q1 = sph_tri_area(n1, n2, n3) + sph_tri_area(n1, n3, n4);
                    const double q2 = sph_tri_area(n2, n3, n4) + sph_tri_area(n2, n4, n1);
                    const double sq_val = (q1 + q2) / (8.0 * PI_D);
                    const double skyrm = std::sqrt(sq_val * sq_val + 1e-8);
                    pf[r][col][0] = wilson; pf[r][col][1] = curvim; pf[r][col][2] = skyrm;
                    const size_t pi = (static_cast<size_t>(b) * C + c) * 49 + r * 7 + col;
                    out.wilson[pi] = wilson;
                    out.skyrmion[pi] = skyrm;
                }
            }
            for (int r = 0; r < 8; ++r) {
                for (int col = 0; col < 8; ++col) {
                    double vs[3] = {0.0, 0.0, 0.0};
                    int cnt = 0;
                    for (int dr = -1; dr <= 0; ++dr) {
                        const int pr = r + dr;
                        if (pr < 0 || pr >= 7) continue;
                        for (int dc = -1; dc <= 0; ++dc) {
                            const int pc = col + dc;
                            if (pc < 0 || pc >= 7) continue;
                            vs[0] += pf[pr][pc][0]; vs[1] += pf[pr][pc][1]; vs[2] += pf[pr][pc][2];
                            ++cnt;
                        }
                    }
                    const int sq = r * 8 + col;
                    const size_t vb = static_cast<size_t>(b) * (3 * C) * 64 + sq;
                    out.vertex_curv[vb + static_cast<size_t>(c) * 64] = vs[0] / cnt;
                    out.vertex_curv[vb + static_cast<size_t>(C + c) * 64] = vs[1] / cnt;
                    out.vertex_curv[vb + static_cast<size_t>(2 * C + c) * 64] = vs[2] / cnt;
                    parts[sq][node_dim + 24 * C + c] = vs[0] / cnt;
                    parts[sq][node_dim + 24 * C + C + c] = vs[1] / cnt;
                    parts[sq][node_dim + 24 * C + 2 * C + c] = vs[2] / cnt;
                }
            }
        }

        // 4. KeldyshMix + SU(2) rotor update (FP64)
        std::vector<std::vector<double>> h1(H_stage, std::vector<double>(64));
        for (int h = 0; h < H_stage; ++h) {
            for (int sq = 0; sq < 64; ++sq) {
                double acc = W.mix_b1[h];
                for (int k = 0; k < mix_in_dim; ++k)
                    acc += static_cast<double>(W.mix_w1[h * mix_in_dim + k]) * parts[sq][k];
                h1[h][sq] = silu_t(acc);
            }
        }
        std::vector<std::vector<double>> h2(H_stage, std::vector<double>(64));
        for (int h = 0; h < H_stage; ++h) {
            for (int r = 0; r < 8; ++r) {
                for (int col = 0; col < 8; ++col) {
                    double acc = static_cast<double>(W.mix_wc[h]) * h1[h][r * 8 + col];
                    double sc = 0.0, sd = 0.0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            const int nr = r + dr, nc = col + dc;
                            if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) continue;
                            if (dr == 0 || dc == 0) sc += h1[h][nr * 8 + nc];
                            else sd += h1[h][nr * 8 + nc];
                        }
                    }
                    h2[h][r * 8 + col] = silu_t(
                        acc + static_cast<double>(W.mix_wk[h]) * sc + static_cast<double>(W.mix_wd[h]) * sd);
                }
            }
        }
        for (int sq = 0; sq < 64; ++sq) {
            const double st = stiff_in[static_cast<size_t>(b) * 64 + sq];
            for (int c = 0; c < C; ++c) {
                double dw[3];
                for (int j = 0; j < 3; ++j) {
                    const int oc = c * 3 + j;
                    double acc = W.mix_b2[oc];
                    for (int h = 0; h < H_stage; ++h)
                        acc += static_cast<double>(W.mix_w2[oc * H_stage + h]) * h2[h][sq];
                    dw[j] = acc * st;
                }
                const Quat4d pn = q_mul(q_exp<double>({dw[0], dw[1], dw[2]}), psi[c][sq]);
                const size_t idx = ((static_cast<size_t>(b) * C + c) * 64 + sq) * 4;
                out.psi_out[idx + 0] = pn.w;
                out.psi_out[idx + 1] = pn.x;
                out.psi_out[idx + 2] = pn.y;
                out.psi_out[idx + 3] = pn.z;
            }
        }
    }
    return out;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

} // namespace

int main() {
    constexpr int B = 16;
    constexpr int C = 8;
    constexpr int F_IN = 15;
    constexpr int H_STAGE = 48;
    constexpr int H_LINK = 24;
    constexpr int NODE_DIM = 3 * C + F_IN;   // 39
    constexpr int MIX_IN   = 30 * C + F_IN;  // 255

    std::mt19937 rng(20261224);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ud(0.15f, 1.0f);

    auto rand_vec = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        return v;
    };

    StageWeights W;
    W.C = C; W.F_in = F_IN; W.H_stage = H_STAGE; W.H_link = H_LINK;
    W.ray_card_w = rand_vec(4 * C * NODE_DIM, 0.4f);
    W.ray_card_b = rand_vec(4 * C, 0.5f);
    W.ray_diag_w = rand_vec(4 * C * NODE_DIM, 0.4f);
    W.ray_diag_b = rand_vec(4 * C, 0.5f);
    W.ring_w     = rand_vec(4 * C * NODE_DIM, 0.4f);
    W.ring_b     = rand_vec(4 * C, 0.5f);
    W.inflow_wc  = rand_vec(8 * C, 1.0f);
    W.inflow_wk  = rand_vec(8 * C, 0.5f);
    W.inflow_wd  = rand_vec(8 * C, 0.25f);
    W.link_w1    = rand_vec(H_LINK * 2 * NODE_DIM, 0.4f);
    W.link_b1    = rand_vec(H_LINK, 0.3f);
    W.link_w2    = rand_vec(3 * C * H_LINK, 0.4f);
    W.mix_w1     = rand_vec(H_STAGE * MIX_IN, 0.25f);
    W.mix_b1     = rand_vec(H_STAGE, 0.2f);
    W.mix_wc     = rand_vec(H_STAGE, 1.0f);
    W.mix_wk     = rand_vec(H_STAGE, 0.5f);
    W.mix_wd     = rand_vec(H_STAGE, 0.25f);
    W.mix_w2     = rand_vec(3 * C * H_STAGE, 0.25f);
    W.mix_b2     = rand_vec(3 * C, 0.2f);

    // Random unit SU(2)^C spinors, board features, and Dirichlet stiffness
    std::vector<float> psi_in(static_cast<size_t>(B) * C * 64 * 4);
    for (int i = 0; i < B * C * 64; ++i) {
        const Quat4f q = q_exp<float>({nd(rng) * 3.0f, nd(rng) * 3.0f, nd(rng) * 3.0f});
        psi_in[i * 4 + 0] = q.w;
        psi_in[i * 4 + 1] = q.x;
        psi_in[i * 4 + 2] = q.y;
        psi_in[i * 4 + 3] = q.z;
    }
    std::vector<float> xb_in = rand_vec(static_cast<size_t>(B) * F_IN * 64, 1.0f);
    std::vector<float> stiff_in(static_cast<size_t>(B) * 64);
    for (auto& s : stiff_in) s = ud(rng);

    const StageOutputsF sim = run_fused_2warp_simulator(psi_in, xb_in, stiff_in, W, B);
    const StageOutputsD ref = run_double_precision_reference(psi_in, xb_in, stiff_in, W, B);

    const double err_psi    = max_abs_diff(sim.psi_out, ref.psi_out);
    const double err_vcurv  = max_abs_diff(sim.vertex_curv, ref.vertex_curv);
    const double err_wilson = max_abs_diff(sim.wilson, ref.wilson);
    const double err_skyrm  = max_abs_diff(sim.skyrmion, ref.skyrmion);
    const double max_all    = std::max({err_psi, err_vcurv, err_wilson, err_skyrm});

    // Also verify SU(2) unit-norm conservation on all output spinors
    double max_norm_err = 0.0;
    for (size_t i = 0; i < sim.psi_out.size(); i += 4) {
        const double n2 =
            double(sim.psi_out[i]) * sim.psi_out[i] +
            double(sim.psi_out[i + 1]) * sim.psi_out[i + 1] +
            double(sim.psi_out[i + 2]) * sim.psi_out[i + 2] +
            double(sim.psi_out[i + 3]) * sim.psi_out[i + 3];
        max_norm_err = std::max(max_norm_err, std::fabs(std::sqrt(n2) - 1.0));
    }

    std::printf("Fused 2-Warp (64-Thread) Stage Verification (B=%d, C=%d, F=%d, H=%d, H_link=%d)\n",
                B, C, F_IN, H_STAGE, H_LINK);
    std::printf("  psi_next    max_abs_err = %.3e (SU(2) unit_norm_err = %.3e)\n", err_psi, max_norm_err);
    std::printf("  vertex_curv max_abs_err = %.3e\n", err_vcurv);
    std::printf("  wilson_act  max_abs_err = %.3e\n", err_wilson);
    std::printf("  skyrmion_q  max_abs_err = %.3e\n", err_skyrm);
    std::printf("  OVERALL MAX ABS ERROR   = %.3e (threshold < 1.0e-05) [%s]\n",
                max_all, (max_all < 1e-5 && max_norm_err < 1e-5) ? "PASS" : "FAIL");

    return (max_all < 1e-5 && max_norm_err < 1e-5) ? EXIT_SUCCESS : EXIT_FAILURE;
}
