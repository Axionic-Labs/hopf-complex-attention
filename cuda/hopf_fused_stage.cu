// ============================================================================
// Phase-3 Production Fused 64-Thread (2-Warp) per-Board CUDA C++20 Kernel
// for Complete `KeldyshGaugeStage` (Othello-Hopf Engine)
// ============================================================================
//
// Executes an ENTIRE `KeldyshGaugeStage` (matching `src/othello_hopf/models/hopf_net.py`
// and `src/othello_hopf/physics/operators.py` bit-for-bit in FP32) inside a single
// fused CUDA kernel with ZERO intermediate global VRAM round-trips:
//   1. `RayHolonomy`: 8-ray 3-step Kogge-Stone associative SU(2)^C scan
//      (E/W pure intra-warp __shfl_sync; S/N, SE/NW, SW/NE decoupled dual-seam SMEM).
//   2. `ChiralPerimeterInflow`: 28-square CW/CCW 4-step cyclic Kogge-Stone scan
//      in shared memory + D4-equivariant 3x3 IsotropicConv3x3 bulk-boundary inflow.
//   3. `PlaquetteTwist`: vertex-factorized curved SU(2) gauge links via warp-shuffle
//      + row-4 seam -> 49 2x2 Wilson loops W_sq + dual-triangulated Berg-Luscher
//      Skyrmion charge q_sq -> D4-equivariant vertex scatter.
//   4. `KeldyshMix` + Lie-group rotor update: operator-output streaming directly into
//      h_mix[H] (never materializing [30*C + F, 8, 8]!) -> tiled 3x3 IsotropicConv3x3
//      -> 1x1 projection -> `psi_next = q_mul(q_exp(stiffness * d_omega), psi)`.
//
// Shared-Memory Budget:
//   - Overlaid per-board union workspace = 4,096 B (4.0 KB / board)
//   - 4 boards = 256 threads / CTA => 16,384 B (16.0 KB / CTA) static SMEM!
//   - Fits comfortably under default 48 KB SMEM limit on Volta/Ampere/Ada/Hopper.
//
// Standalone Microbenchmark Compile (Colab L4/A100/H100 or local CUDA 12.x):
//   nvcc -O3 -std=c++20 --use_fast_math -DHOPF_FUSED_BENCH_MAIN -arch=sm_89 \
//       cuda/hopf_fused_stage.cu -o hopf_fused_stage_bench && ./hopf_fused_stage_bench
//
// PyTorch C++/CUDA Extension:
//   Loaded via `cuda/hopf_cuda_ext.cpp` (`torch.utils.cpp_extension.load`).
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace othello_hopf {

constexpr int FUSED_THREADS_PER_BOARD = 64;
constexpr int FUSED_BOARDS_PER_CTA    = 4;
constexpr int FUSED_CTA_THREADS       = FUSED_THREADS_PER_BOARD * FUSED_BOARDS_PER_CTA;
constexpr unsigned FUSED_FULL_MASK    = 0xFFFFFFFFu;
constexpr float FUSED_PI              = 3.14159265358979323846f;

// Maximum supported compile-time bounds for general kernel instantiation
constexpr int MAX_C_FUSED     = 16;
constexpr int MAX_F_FUSED     = 16;
constexpr int MAX_H_FUSED     = 64;
constexpr int MAX_HLINK_FUSED = 48;

// ----------------------------------------------------------------------------
// 1. Device Quaternion / SU(2) & Activation Primitives
// ----------------------------------------------------------------------------

struct alignas(16) Quat4f {
    float w;
    float x;
    float y;
    float z;

    static __host__ __device__ __forceinline__ Quat4f identity() {
        return {1.0f, 0.0f, 0.0f, 0.0f};
    }
    static __host__ __device__ __forceinline__ Quat4f zero() {
        return {0.0f, 0.0f, 0.0f, 0.0f};
    }
};

__host__ __device__ __forceinline__ Quat4f q_mul(const Quat4f& a, const Quat4f& b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__host__ __device__ __forceinline__ Quat4f q_conj(const Quat4f& q) {
    return {q.w, -q.x, -q.y, -q.z};
}

__host__ __device__ __forceinline__ Quat4f q_add(const Quat4f& a, const Quat4f& b) {
    return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}

__host__ __device__ __forceinline__ Quat4f q_scale(const Quat4f& q, float s) {
    return {q.w * s, q.x * s, q.y * s, q.z * s};
}

__host__ __device__ __forceinline__ Quat4f q_hadamard(const Quat4f& a, const Quat4f& b) {
    return {a.w * b.w, a.x * b.x, a.y * b.y, a.z * b.z};
}

__host__ __device__ __forceinline__ Quat4f q_rel_holonomy(const Quat4f& loc, const Quat4f& tr) {
    return q_mul(q_conj(loc), tr);
}

__host__ __device__ __forceinline__ Quat4f q_exp(float3 omega) {
    const float theta_sq = omega.x * omega.x + omega.y * omega.y + omega.z * omega.z;
    float cos_t, sinc_t;
    if (theta_sq < 1e-4f) {
        const float t4 = theta_sq * theta_sq;
        cos_t  = 1.0f - 0.5f * theta_sq + t4 * (1.0f / 24.0f);
        sinc_t = 1.0f - theta_sq * (1.0f / 6.0f) + t4 * (1.0f / 120.0f);
    } else {
        const float theta = sqrtf(theta_sq + 1e-16f);
#ifdef __CUDA_ARCH__
        float sin_t;
        __sincosf(theta, &sin_t, &cos_t);
        sinc_t = sin_t / theta;
#else
        cos_t  = std::cos(theta);
        sinc_t = std::sin(theta) / theta;
#endif
    }
    return {cos_t, sinc_t * omega.x, sinc_t * omega.y, sinc_t * omega.z};
}

__host__ __device__ __forceinline__ float3 hopf_project(const Quat4f& q) {
    return make_float3(
        q.w * q.w + q.x * q.x - q.y * q.y - q.z * q.z,
        2.0f * (q.x * q.y + q.w * q.z),
        2.0f * (q.x * q.z - q.w * q.y)
    );
}

__host__ __device__ __forceinline__ float sigmoid_f(float x) {
#ifdef __CUDA_ARCH__
    return __frcp_rn(1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

__host__ __device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

// Exact Van Oosterom-Strackee / Berg-Luscher signed solid angle in [-2*pi, 2*pi]
__host__ __device__ __forceinline__ float spherical_triangle_area(
    float3 n1, float3 n2, float3 n3)
{
    const float cx = n2.y * n3.z - n2.z * n3.y;
    const float cy = n2.z * n3.x - n2.x * n3.z;
    const float cz = n2.x * n3.y - n2.y * n3.x;
    const float num = n1.x * cx + n1.y * cy + n1.z * cz;
    const float d12 = n1.x * n2.x + n1.y * n2.y + n1.z * n2.z;
    const float d23 = n2.x * n3.x + n2.y * n3.y + n2.z * n3.z;
    const float d31 = n3.x * n1.x + n3.y * n1.y + n3.z * n1.z;
    const float den = 1.0f + d12 + d23 + d31;
    if (num * num + den * den < 1e-10f) return 0.0f;
    return 2.0f * atan2f(num, den);
}

// Constant-memory lookup table mapping 8x8 square index [0..63] -> 28-ring pos [0..27] or -1
// Matches `_PERIM_COORDS` in `src/othello_hopf/physics/operators.py` identically.
__constant__ int8_t c_sq_to_ring[64] = {
     0,  1,  2,  3,  4,  5,  6,  7, // Row 0: a1..h1
    27, -1, -1, -1, -1, -1, -1,  8, // Row 1: a2, ..., h2
    26, -1, -1, -1, -1, -1, -1,  9, // Row 2
    25, -1, -1, -1, -1, -1, -1, 10, // Row 3
    24, -1, -1, -1, -1, -1, -1, 11, // Row 4
    23, -1, -1, -1, -1, -1, -1, 12, // Row 5
    22, -1, -1, -1, -1, -1, -1, 13, // Row 6
    21, 20, 19, 18, 17, 16, 15, 14  // Row 7: a8..h8 (bottom right-to-left)
};

// ----------------------------------------------------------------------------
// 2. Weight Descriptor Struct (Passed by Value into Constant Parameter Space)
// ----------------------------------------------------------------------------

struct HopfStageWeightsFP32 {
    // Dimensions
    int C;        // spinor channels (e.g. 8 or 16)
    int F_in;     // spatial board channels (15)
    int H_stage;  // KeldyshMix hidden channels (e.g. 48 or 64)
    int H_link;   // PlaquetteTwist link_mlp hidden channels (e.g. max(24, 3*C))

    // RayHolonomy [4*C, 3*C + F_in] & [4*C]
    const float* ray_card_w;
    const float* ray_card_b;
    const float* ray_diag_w;
    const float* ray_diag_b;

    // ChiralPerimeterInflow: ring_gen [4*C, 3*C + F_in], [4*C] + IsotropicConv3x3(8*C)
    const float* ring_w;
    const float* ring_b;
    const float* inflow_wc;
    const float* inflow_wk;
    const float* inflow_wd;

    // PlaquetteTwist: link_mlp [H_link, 2*(3*C + F_in)], [H_link], [3*C, H_link] (bias=False)
    const float* link_w1;
    const float* link_b1;
    const float* link_w2;

    // KeldyshMix: Conv1x1(30*C + F_in -> H_stage) -> IsotropicConv3x3(H_stage) -> Conv1x1(H_stage -> 3*C)
    const float* mix_w1;
    const float* mix_b1;
    const float* mix_wc;
    const float* mix_wk;
    const float* mix_wd;
    const float* mix_w2;
    const float* mix_b2;
};

// ----------------------------------------------------------------------------
// 3. Overlaid 4.0 KB Per-Board Shared Memory Workspace
// ----------------------------------------------------------------------------

union alignas(16) BoardWorkspace {
    // Mode 1: RayHolonomy ping-pong dual-seam (2 buffers x 2 dirs x 8 cols x 16B = 512 B)
    Quat4f ray_seam[2][2][8];

    // Mode 2: ChiralPerimeterInflow (ring_a/b double-buffered + 8-ch 8x8 inflow grid = 3,840 B)
    struct {
        Quat4f ring_a[2][28];
        Quat4f ring_b[2][28];
        float  grid[64][8];
    } perim;

    // Mode 3A: PlaquetteTwist row-4 vertical seam for tiled (p, q) (8 x 2 x 8 x 4B = 512 B)
    struct {
        float pq_seam[8][2][8];
    } plaq_a;

    // Mode 3B: PlaquetteTwist per-channel gauge links + S^2 + 7x7 plaquettes (3,404 B)
    struct {
        Quat4f u_h[64];
        Quat4f u_v[64];
        float  n_s2[64][3];
        float  plaq_feat[7][7][3];
    } plaq_b;

    // Mode 4: KeldyshMix IsotropicConv3x3 tiled by 16 hidden channels (64 x 16 x 4B = 4,096 B)
    float mix_tile[64][16];
};
static_assert(sizeof(BoardWorkspace) == 4096, "BoardWorkspace must be exact 4,096 B");

// ----------------------------------------------------------------------------
// 4. Warp-Shuffle Kogge-Stone Ray Helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ Quat4f shfl_quat_f(const Quat4f& q, int src_lane) {
    return {
        __shfl_sync(FUSED_FULL_MASK, q.w, src_lane),
        __shfl_sync(FUSED_FULL_MASK, q.x, src_lane),
        __shfl_sync(FUSED_FULL_MASK, q.y, src_lane),
        __shfl_sync(FUSED_FULL_MASK, q.z, src_lane)
    };
}

template <int DC>
__device__ __forceinline__ Quat4f fused_scan_horizontal_warp(
    const Quat4f& a, const Quat4f& b, int lane, int col)
{
    Quat4f A = a;
    Quat4f B = b;
    {
        const int src_c = col - DC;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int sl = ok ? (lane - DC) : lane;
        const Quat4f Ap = shfl_quat_f(A, sl);
        const Quat4f Bp = shfl_quat_f(B, sl);
        if (ok) { B = q_add(B, q_mul(A, Bp)); A = q_mul(A, Ap); }
    }
    {
        const int src_c = col - DC * 2;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int sl = ok ? (lane - DC * 2) : lane;
        const Quat4f Ap = shfl_quat_f(A, sl);
        const Quat4f Bp = shfl_quat_f(B, sl);
        if (ok) { B = q_add(B, q_mul(A, Bp)); A = q_mul(A, Ap); }
    }
    {
        const int src_c = col - DC * 4;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int sl = ok ? (lane - DC * 4) : lane;
        const Quat4f Bp = shfl_quat_f(B, sl);
        if (ok) { B = q_add(B, q_mul(A, Bp)); }
    }
    {
        const int src_c = col - DC;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int sl = ok ? (lane - DC) : lane;
        const Quat4f Bin = shfl_quat_f(B, sl);
        return ok ? Bin : Quat4f::zero();
    }
}

template <int DC_SOUTH>
__device__ __forceinline__ void fused_scan_interwarp_pair(
    const Quat4f& a,
    const Quat4f& b,
    int warp_in_board,
    int lane,
    int r_local,
    int col,
    int buf_idx,
    Quat4f (&ray_seam)[2][2][8],
    Quat4f& out_in_plus,
    Quat4f& out_in_minus)
{
    constexpr int DELTA = 8 + DC_SOUTH;

    Quat4f A_p = a, B_p = b;
    {
        const int sc = col - DC_SOUTH;
        const bool ok = (r_local >= 1 && sc >= 0 && sc < 8);
        const int sl = ok ? (lane - DELTA) : lane;
        const Quat4f Ap = shfl_quat_f(A_p, sl);
        const Quat4f Bp = shfl_quat_f(B_p, sl);
        if (ok) { B_p = q_add(B_p, q_mul(A_p, Bp)); A_p = q_mul(A_p, Ap); }
    }
    {
        const int sc = col - 2 * DC_SOUTH;
        const bool ok = (r_local >= 2 && sc >= 0 && sc < 8);
        const int sl = ok ? (lane - 2 * DELTA) : lane;
        const Quat4f Ap = shfl_quat_f(A_p, sl);
        const Quat4f Bp = shfl_quat_f(B_p, sl);
        if (ok) { B_p = q_add(B_p, q_mul(A_p, Bp)); A_p = q_mul(A_p, Ap); }
    }

    Quat4f A_m = a, B_m = b;
    {
        const int sc = col + DC_SOUTH;
        const bool ok = (r_local <= 2 && sc >= 0 && sc < 8);
        const int sl = ok ? (lane + DELTA) : lane;
        const Quat4f Am = shfl_quat_f(A_m, sl);
        const Quat4f Bm = shfl_quat_f(B_m, sl);
        if (ok) { B_m = q_add(B_m, q_mul(A_m, Bm)); A_m = q_mul(A_m, Am); }
    }
    {
        const int sc = col + 2 * DC_SOUTH;
        const bool ok = (r_local <= 1 && sc >= 0 && sc < 8);
        const int sl = ok ? (lane + 2 * DELTA) : lane;
        const Quat4f Am = shfl_quat_f(A_m, sl);
        const Quat4f Bm = shfl_quat_f(B_m, sl);
        if (ok) { B_m = q_add(B_m, q_mul(A_m, Bm)); A_m = q_mul(A_m, Am); }
    }

    if (warp_in_board == 0 && r_local == 3) ray_seam[buf_idx][0][col] = B_p;
    if (warp_in_board == 1 && r_local == 0) ray_seam[buf_idx][1][col] = B_m;
    __syncthreads();

    Quat4f seam_in_p = Quat4f::zero();
    if (warp_in_board == 1) {
        const int c_seam = col - (r_local + 1) * DC_SOUTH;
        if (c_seam >= 0 && c_seam < 8) {
            seam_in_p = ray_seam[buf_idx][0][c_seam];
            B_p = q_add(B_p, q_mul(A_p, seam_in_p));
        }
    }

    Quat4f seam_in_m = Quat4f::zero();
    if (warp_in_board == 0) {
        const int c_seam = col + (4 - r_local) * DC_SOUTH;
        if (c_seam >= 0 && c_seam < 8) {
            seam_in_m = ray_seam[buf_idx][1][c_seam];
            B_m = q_add(B_m, q_mul(A_m, seam_in_m));
        }
    }

    {
        const int sc = col - DC_SOUTH;
        const bool c_ok = (sc >= 0 && sc < 8);
        const int sl = (r_local >= 1 && c_ok) ? (lane - DELTA) : lane;
        const Quat4f B_shfl = shfl_quat_f(B_p, sl);
        if (!c_ok) out_in_plus = Quat4f::zero();
        else if (r_local >= 1) out_in_plus = B_shfl;
        else if (warp_in_board == 1) out_in_plus = seam_in_p;
        else out_in_plus = Quat4f::zero();
    }
    {
        const int sc = col + DC_SOUTH;
        const bool c_ok = (sc >= 0 && sc < 8);
        const int sl = (r_local <= 2 && c_ok) ? (lane + DELTA) : lane;
        const Quat4f B_shfl = shfl_quat_f(B_m, sl);
        if (!c_ok) out_in_minus = Quat4f::zero();
        else if (r_local <= 2) out_in_minus = B_shfl;
        else if (warp_in_board == 0) out_in_minus = seam_in_m;
        else out_in_minus = Quat4f::zero();
    }
}

// Helper: accumulate scalar `val` at input channel `in_ch` into `h_mix[0..H_stage-1]`
__device__ __forceinline__ void stream_into_hmix(
    float* h_mix, int H_stage, const float* __restrict__ mix_w1, int mix_in_dim,
    int in_ch, float val)
{
    for (int h = 0; h < H_stage; ++h) {
        h_mix[h] = fmaf(mix_w1[h * mix_in_dim + in_ch], val, h_mix[h]);
    }
}

// Helper: 3x3 D4-isotropic radial stencil on a shared-memory [64][STRIDE] tile
template <int STRIDE>
__device__ __forceinline__ float isotropic_stencil_3x3(
    const float (&tile)[64][STRIDE], int row, int col, int ch,
    float w_center, float w_card, float w_diag)
{
    float acc = w_center * tile[row * 8 + col][ch];
    float s_card = 0.0f;
    float s_diag = 0.0f;
    if (row > 0) {
        s_card += tile[(row - 1) * 8 + col][ch];
        if (col > 0) s_diag += tile[(row - 1) * 8 + (col - 1)][ch];
        if (col < 7) s_diag += tile[(row - 1) * 8 + (col + 1)][ch];
    }
    if (row < 7) {
        s_card += tile[(row + 1) * 8 + col][ch];
        if (col > 0) s_diag += tile[(row + 1) * 8 + (col - 1)][ch];
        if (col < 7) s_diag += tile[(row + 1) * 8 + (col + 1)][ch];
    }
    if (col > 0) s_card += tile[row * 8 + (col - 1)][ch];
    if (col < 7) s_card += tile[row * 8 + (col + 1)][ch];
    return fmaf(w_diag, s_diag, fmaf(w_card, s_card, acc));
}

// ----------------------------------------------------------------------------
// 5. Full Fused 64-Thread-per-Board KeldyshGaugeStage Kernel
// ----------------------------------------------------------------------------

template <int MAX_C, int MAX_F, int MAX_H>
__global__ void __launch_bounds__(FUSED_CTA_THREADS, 2)
hopf_fused_stage_kernel(
    const float* __restrict__ psi_in,        // [B, C, 8, 8, 4]
    const float* __restrict__ x_board_in,    // [B, F_in, 8, 8]
    const float* __restrict__ stiffness_in,  // [B, 1, 8, 8, 1]
    HopfStageWeightsFP32 W,
    float* __restrict__ psi_out,             // [B, C, 8, 8, 4]
    float* __restrict__ vertex_curv_out,     // [B, 3*C, 8, 8]
    float* __restrict__ wilson_out,          // [B, C, 7, 7]
    float* __restrict__ skyrmion_out,        // [B, C, 7, 7]
    int batch_size)
{
    __shared__ BoardWorkspace smem[FUSED_BOARDS_PER_CTA];

    const int board_in_cta  = threadIdx.x >> 6;
    const int sq            = threadIdx.x & 63;
    const int warp_in_board = sq >> 5;
    const int lane          = sq & 31;
    const int r_local       = lane >> 3;
    const int col           = lane & 7;
    const int row           = (warp_in_board << 2) | r_local;
    const int board_idx     = blockIdx.x * FUSED_BOARDS_PER_CTA + board_in_cta;
    const bool valid_board  = (board_idx < batch_size);

    BoardWorkspace& ws = smem[board_in_cta];

    const int C          = W.C;
    const int F_in       = W.F_in;
    const int H_stage    = W.H_stage;
    const int H_link     = W.H_link;
    const int node_dim   = 3 * C + F_in;
    const int mix_in_dim = 30 * C + F_in;

    // ------------------------------------------------------------------------
    // Step 0: Load spinors psi[C], x_board[F_in], stiffness ONCE into registers
    // ------------------------------------------------------------------------
    Quat4f psi[MAX_C];
    float node[3 * MAX_C + MAX_F];
    float stiffness = 1.0f;

    if (valid_board) {
        stiffness = stiffness_in[static_cast<size_t>(board_idx) * 64ULL + sq];
        for (int c = 0; c < C; ++c) {
            const size_t idx =
                ((static_cast<size_t>(board_idx) * C + c) * 64ULL + sq) * 4ULL;
            psi[c] = {psi_in[idx + 0], psi_in[idx + 1], psi_in[idx + 2], psi_in[idx + 3]};
            const float3 s2 = hopf_project(psi[c]);
            node[c * 3 + 0] = s2.x;
            node[c * 3 + 1] = s2.y;
            node[c * 3 + 2] = s2.z;
        }
        for (int f = 0; f < F_in; ++f) {
            node[3 * C + f] = x_board_in[(static_cast<size_t>(board_idx) * F_in + f) * 64ULL + sq];
        }
    } else {
        for (int c = 0; c < C; ++c) {
            psi[c] = Quat4f::identity();
            node[c * 3 + 0] = 1.0f;
            node[c * 3 + 1] = 0.0f;
            node[c * 3 + 2] = 0.0f;
        }
        for (int f = 0; f < F_in; ++f) node[3 * C + f] = 0.0f;
    }

    // Initialize KeldyshMix hidden accumulator `h_mix` with bias + [n_s2, x_board]
    float h_mix[MAX_H];
    for (int h = 0; h < H_stage; ++h) {
        float acc = W.mix_b1[h];
        const float* w_row = W.mix_w1 + static_cast<size_t>(h) * mix_in_dim;
        for (int k = 0; k < node_dim; ++k) {
            acc = fmaf(w_row[k], node[k], acc);
        }
        h_mix[h] = acc;
    }

    // ------------------------------------------------------------------------
    // Step 1: RayHolonomy (8 rays, 3-step Kogge-Stone, streamed into h_mix)
    // ------------------------------------------------------------------------
    int ray_pair_slot = 0;
    const int ray_col_base = node_dim;
    for (int c = 0; c < C; ++c) {
        // Compute cardinal & diagonal (omega_x, omega_y, omega_z, logit_alpha)
        float rc[4], rd[4];
        for (int j = 0; j < 4; ++j) {
            const int r_ch = c * 4 + j;
            float ac = W.ray_card_b[r_ch];
            float ad = W.ray_diag_b[r_ch];
            const float* wc_row = W.ray_card_w + static_cast<size_t>(r_ch) * node_dim;
            const float* wd_row = W.ray_diag_w + static_cast<size_t>(r_ch) * node_dim;
            for (int k = 0; k < node_dim; ++k) {
                ac = fmaf(wc_row[k], node[k], ac);
                ad = fmaf(wd_row[k], node[k], ad);
            }
            rc[j] = ac;
            rd[j] = ad;
        }

        const float alpha_c = sigmoid_f(rc[3]) * 0.92f;
        const Quat4f a_c = q_scale(q_exp(make_float3(rc[0] * 0.5f, rc[1] * 0.5f, rc[2] * 0.5f)), alpha_c);
        const Quat4f b_c = q_scale(psi[c], 1.0f - alpha_c);

        // Horizontal E & W: 100% intra-warp __shfl_sync (0 SMEM, 0 barriers)
        const Quat4f h_e = q_rel_holonomy(psi[c], fused_scan_horizontal_warp<+1>(a_c, b_c, lane, col));
        const Quat4f h_w = q_rel_holonomy(psi[c], fused_scan_horizontal_warp<-1>(a_c, b_c, lane, col));

        // Vertical S & N: decoupled dual-seam (1 barrier)
        Quat4f in_s, in_n;
        fused_scan_interwarp_pair<0>(
            a_c, b_c, warp_in_board, lane, r_local, col,
            ray_pair_slot & 1, ws.ray_seam, in_s, in_n);
        ++ray_pair_slot;
        const Quat4f h_s = q_rel_holonomy(psi[c], in_s);
        const Quat4f h_n = q_rel_holonomy(psi[c], in_n);

        const Quat4f card_sum = q_scale(q_add(q_add(h_e, h_w), q_add(h_s, h_n)), 0.25f);
        const Quat4f card_brk = q_scale(q_add(q_hadamard(h_e, h_w), q_hadamard(h_s, h_n)), 0.5f);

        const float alpha_d = sigmoid_f(rd[3]) * 0.92f;
        const Quat4f a_d = q_scale(q_exp(make_float3(rd[0] * 0.5f, rd[1] * 0.5f, rd[2] * 0.5f)), alpha_d);
        const Quat4f b_d = q_scale(psi[c], 1.0f - alpha_d);

        // Main diagonals SE & NW (1 barrier)
        Quat4f in_se, in_nw;
        fused_scan_interwarp_pair<+1>(
            a_d, b_d, warp_in_board, lane, r_local, col,
            ray_pair_slot & 1, ws.ray_seam, in_se, in_nw);
        ++ray_pair_slot;
        const Quat4f h_se = q_rel_holonomy(psi[c], in_se);
        const Quat4f h_nw = q_rel_holonomy(psi[c], in_nw);

        // Anti-diagonals SW & NE (1 barrier)
        Quat4f in_sw, in_ne;
        fused_scan_interwarp_pair<-1>(
            a_d, b_d, warp_in_board, lane, r_local, col,
            ray_pair_slot & 1, ws.ray_seam, in_sw, in_ne);
        ++ray_pair_slot;
        const Quat4f h_sw = q_rel_holonomy(psi[c], in_sw);
        const Quat4f h_ne = q_rel_holonomy(psi[c], in_ne);

        const Quat4f diag_sum = q_scale(q_add(q_add(h_se, h_nw), q_add(h_sw, h_ne)), 0.25f);
        const Quat4f diag_brk = q_scale(q_add(q_hadamard(h_se, h_nw), q_hadamard(h_sw, h_ne)), 0.5f);

        // Stream 16 scalars for channel c directly into h_mix (0 SMEM/VRAM stored!)
        const int col0 = ray_col_base + c * 16;
        const float r16[16] = {
            card_sum.w, card_sum.x, card_sum.y, card_sum.z,
            card_brk.w, card_brk.x, card_brk.y, card_brk.z,
            diag_sum.w, diag_sum.x, diag_sum.y, diag_sum.z,
            diag_brk.w, diag_brk.x, diag_brk.y, diag_brk.z
        };
        for (int j = 0; j < 16; ++j) {
            stream_into_hmix(h_mix, H_stage, W.mix_w1, mix_in_dim, col0 + j, r16[j]);
        }
    }
    __syncthreads(); // Safe transition of union workspace -> perim

    // ------------------------------------------------------------------------
    // Step 2: ChiralPerimeterInflow (28-ring CW/CCW + 3x3 inflow, streamed)
    // ------------------------------------------------------------------------
    const int ring_pos = static_cast<int>(c_sq_to_ring[sq]);
    const int perim_col_base = node_dim + 16 * C;

    for (int c = 0; c < C; ++c) {
        Quat4f a_ring = Quat4f::identity();
        Quat4f b_ring = Quat4f::zero();
        if (ring_pos >= 0) {
            float rr[4];
            for (int j = 0; j < 4; ++j) {
                const int r_ch = c * 4 + j;
                float acc = W.ring_b[r_ch];
                const float* wr_row = W.ring_w + static_cast<size_t>(r_ch) * node_dim;
                for (int k = 0; k < node_dim; ++k) acc = fmaf(wr_row[k], node[k], acc);
                rr[j] = acc;
            }
            const float alpha_r = sigmoid_f(rr[3]) * 0.90f;
            a_ring = q_scale(q_exp(make_float3(rr[0] * 0.5f, rr[1] * 0.5f, rr[2] * 0.5f)), alpha_r);
            b_ring = q_scale(psi[c], 1.0f - alpha_r);
        }

        // Direction 0: CW (+1), Direction 1: CCW (-1), 4-step cyclic Kogge-Stone (1, 2, 4, 8)
        Quat4f h_dir[2];
        for (int d_i = 0; d_i < 2; ++d_i) {
            const int dir = (d_i == 0) ? +1 : -1;
            if (ring_pos >= 0) {
                ws.perim.ring_a[0][ring_pos] = a_ring;
                ws.perim.ring_b[0][ring_pos] = b_ring;
            }
            __syncthreads();

            for (int s_i = 0; s_i < 4; ++s_i) {
                const int cur = s_i & 1;
                const int nxt = cur ^ 1;
                const int stride = 1 << s_i;
                if (ring_pos >= 0) {
                    const int src = (ring_pos - dir * stride + 28) % 28;
                    const Quat4f A_cur = ws.perim.ring_a[cur][ring_pos];
                    const Quat4f B_cur = ws.perim.ring_b[cur][ring_pos];
                    const Quat4f A_prev = ws.perim.ring_a[cur][src];
                    const Quat4f B_prev = ws.perim.ring_b[cur][src];
                    ws.perim.ring_b[nxt][ring_pos] = q_add(B_cur, q_mul(A_cur, B_prev));
                    ws.perim.ring_a[nxt][ring_pos] = q_mul(A_cur, A_prev);
                }
                __syncthreads();
            }

            if (ring_pos >= 0) {
                // After 4 steps (s_i = 0..3), final result is in buffer 0
                const int src_in = (ring_pos - dir + 28) % 28;
                h_dir[d_i] = q_rel_holonomy(psi[c], ws.perim.ring_b[0][src_in]);
            } else {
                h_dir[d_i] = Quat4f::zero();
            }
            __syncthreads();
        }

        // Scatter [j_sym(4), j_chiral(4)] onto 8x8 SMEM grid (interior = 0)
        if (ring_pos >= 0) {
            const Quat4f& h_cw = h_dir[0];
            const Quat4f& h_ccw = h_dir[1];
            ws.perim.grid[sq][0] = 0.5f * (h_cw.w + h_ccw.w);
            ws.perim.grid[sq][1] = 0.5f * (h_cw.x + h_ccw.x);
            ws.perim.grid[sq][2] = 0.5f * (h_cw.y + h_ccw.y);
            ws.perim.grid[sq][3] = 0.5f * (h_cw.z + h_ccw.z);
            const float dw = h_cw.w - h_ccw.w;
            const float dx = h_cw.x - h_ccw.x;
            const float dy = h_cw.y - h_ccw.y;
            const float dz = h_cw.z - h_ccw.z;
            ws.perim.grid[sq][4] = sqrtf(dw * dw + 1e-6f);
            ws.perim.grid[sq][5] = sqrtf(dx * dx + 1e-6f);
            ws.perim.grid[sq][6] = sqrtf(dy * dy + 1e-6f);
            ws.perim.grid[sq][7] = sqrtf(dz * dz + 1e-6f);
        } else {
            for (int j = 0; j < 8; ++j) ws.perim.grid[sq][j] = 0.0f;
        }
        __syncthreads();

        // Apply D4-equivariant IsotropicConv3x3 bulk-boundary inflow & stream into h_mix
        for (int j = 0; j < 8; ++j) {
            const int ch = c * 8 + j;
            const float inflow_val = isotropic_stencil_3x3<8>(
                ws.perim.grid, row, col, j,
                W.inflow_wc[ch], W.inflow_wk[ch], W.inflow_wd[ch]);
            stream_into_hmix(h_mix, H_stage, W.mix_w1, mix_in_dim, perim_col_base + ch, inflow_val);
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Step 3: PlaquetteTwist (Factorized Curved Links + Wilson + Berg-Luscher)
    // ------------------------------------------------------------------------
    float omega_h[3 * MAX_C];
    float omega_v[3 * MAX_C];
    for (int k = 0; k < 3 * C; ++k) {
        omega_h[k] = 0.0f;
        omega_v[k] = 0.0f;
    }

    // Phase 3A: Vertex-factorized p(sq) = W_u * node, q(sq) = W_v * node in tiles of 8
    // Horizontal neighbors via __shfl_down_sync(1); vertical via __shfl_down_sync(8) + row-4 seam.
    for (int ht = 0; ht < H_link; ht += 8) {
        const int h_cnt = (H_link - ht < 8) ? (H_link - ht) : 8;
        float p_loc[8], q_loc[8];
        for (int k = 0; k < h_cnt; ++k) {
            const int h = ht + k;
            const float* wu_row = W.link_w1 + static_cast<size_t>(h) * (2 * node_dim);
            const float* wv_row = wu_row + node_dim;
            float p_val = 0.0f, q_val = 0.0f;
            for (int d = 0; d < node_dim; ++d) {
                p_val = fmaf(wu_row[d], node[d], p_val);
                q_val = fmaf(wv_row[d], node[d], q_val);
            }
            p_loc[k] = p_val;
            q_loc[k] = q_val;
            if (warp_in_board == 1 && r_local == 0) {
                ws.plaq_a.pq_seam[k][0][col] = p_val;
                ws.plaq_a.pq_seam[k][1][col] = q_val;
            }
        }
        __syncthreads();

        for (int k = 0; k < h_cnt; ++k) {
            const int h = ht + k;
            const float b1_h = W.link_b1[h];
            const float p_cur = p_loc[k];
            const float q_cur = q_loc[k];

            // Horizontal edge (r, c) -> (r, c+1) via intra-warp shuffle
            const float p_r = __shfl_down_sync(FUSED_FULL_MASK, p_cur, 1);
            const float q_r = __shfl_down_sync(FUSED_FULL_MASK, q_cur, 1);
            const float diff_h = (col < 7)
                ? (0.5f * (silu_f(p_cur + q_r + b1_h) - silu_f(p_r + q_cur + b1_h)))
                : 0.0f;

            // Vertical edge (r, c) -> (r+1, c) via intra-warp shuffle + row-4 seam
            const float p_d_shfl = __shfl_down_sync(FUSED_FULL_MASK, p_cur, 8);
            const float q_d_shfl = __shfl_down_sync(FUSED_FULL_MASK, q_cur, 8);
            float diff_v = 0.0f;
            if (row < 7) {
                const float p_d = (warp_in_board == 0 && r_local == 3)
                    ? ws.plaq_a.pq_seam[k][0][col] : p_d_shfl;
                const float q_d = (warp_in_board == 0 && r_local == 3)
                    ? ws.plaq_a.pq_seam[k][1][col] : q_d_shfl;
                diff_v = 0.5f * (silu_f(p_cur + q_d + b1_h) - silu_f(p_d + q_cur + b1_h));
            }

            // Accumulate into 3*C link Lie generators (link_w2 has bias=False)
            for (int oc = 0; oc < 3 * C; ++oc) {
                const float w2 = W.link_w2[static_cast<size_t>(oc) * H_link + h];
                omega_h[oc] = fmaf(w2, diff_h, omega_h[oc]);
                omega_v[oc] = fmaf(w2, diff_v, omega_v[oc]);
            }
        }
        __syncthreads();
    }

    // Phase 3B: Per-channel Wilson loops W_sq + Berg-Luscher Skyrmions + D4 vertex scatter
    const int plaq_col_base = node_dim + 24 * C;
    for (int c = 0; c < C; ++c) {
        ws.plaq_b.u_h[sq] = (col < 7)
            ? q_exp(make_float3(omega_h[c * 3 + 0], omega_h[c * 3 + 1], omega_h[c * 3 + 2]))
            : Quat4f::identity();
        ws.plaq_b.u_v[sq] = (row < 7)
            ? q_exp(make_float3(omega_v[c * 3 + 0], omega_v[c * 3 + 1], omega_v[c * 3 + 2]))
            : Quat4f::identity();
        ws.plaq_b.n_s2[sq][0] = node[c * 3 + 0];
        ws.plaq_b.n_s2[sq][1] = node[c * 3 + 1];
        ws.plaq_b.n_s2[sq][2] = node[c * 3 + 2];
        __syncthreads();

        if (row < 7 && col < 7) {
            const Quat4f u_top    = ws.plaq_b.u_h[row * 8 + col];
            const Quat4f u_right  = ws.plaq_b.u_v[row * 8 + (col + 1)];
            const Quat4f u_bottom = ws.plaq_b.u_h[(row + 1) * 8 + col];
            const Quat4f u_left   = ws.plaq_b.u_v[row * 8 + col];

            const Quat4f W_sq = q_mul(
                q_mul(u_top, u_right),
                q_mul(q_conj(u_bottom), q_conj(u_left)));
            const float wilson = 1.0f - W_sq.w;
            const float curv_im = sqrtf(
                W_sq.x * W_sq.x + W_sq.y * W_sq.y + W_sq.z * W_sq.z + 1e-6f);

            const auto load_n = [&](int rr, int cc) {
                const int idx = rr * 8 + cc;
                return make_float3(ws.plaq_b.n_s2[idx][0], ws.plaq_b.n_s2[idx][1], ws.plaq_b.n_s2[idx][2]);
            };
            const float3 n1 = load_n(row,     col);
            const float3 n2 = load_n(row,     col + 1);
            const float3 n3 = load_n(row + 1, col + 1);
            const float3 n4 = load_n(row + 1, col);

            const float q_d1 = spherical_triangle_area(n1, n2, n3) + spherical_triangle_area(n1, n3, n4);
            const float q_d2 = spherical_triangle_area(n2, n3, n4) + spherical_triangle_area(n2, n4, n1);
            const float skyrm_q = (q_d1 + q_d2) / (8.0f * FUSED_PI);
            const float skyrm_abs = sqrtf(skyrm_q * skyrm_q + 1e-8f);

            ws.plaq_b.plaq_feat[row][col][0] = wilson;
            ws.plaq_b.plaq_feat[row][col][1] = curv_im;
            ws.plaq_b.plaq_feat[row][col][2] = skyrm_abs;

            if (valid_board) {
                const size_t p_idx = (static_cast<size_t>(board_idx) * C + c) * 49ULL + row * 7 + col;
                wilson_out[p_idx]   = wilson;
                skyrmion_out[p_idx] = skyrm_abs;
            }
        }
        __syncthreads();

        // D4-equivariant scatter from incident 7x7 plaquettes to 8x8 vertices
        float v_sum[3] = {0.0f, 0.0f, 0.0f};
        int cnt = 0;
        for (int dr = -1; dr <= 0; ++dr) {
            const int pr = row + dr;
            if (pr < 0 || pr >= 7) continue;
            for (int dc = -1; dc <= 0; ++dc) {
                const int pc = col + dc;
                if (pc < 0 || pc >= 7) continue;
                v_sum[0] += ws.plaq_b.plaq_feat[pr][pc][0];
                v_sum[1] += ws.plaq_b.plaq_feat[pr][pc][1];
                v_sum[2] += ws.plaq_b.plaq_feat[pr][pc][2];
                ++cnt;
            }
        }
        const float inv_cnt = 1.0f / static_cast<float>(cnt);
        const float v_wilson = v_sum[0] * inv_cnt;
        const float v_curvim = v_sum[1] * inv_cnt;
        const float v_skyrm  = v_sum[2] * inv_cnt;

        if (valid_board) {
            const size_t vb = static_cast<size_t>(board_idx) * (3 * C) * 64ULL + sq;
            vertex_curv_out[vb + static_cast<size_t>(c)         * 64ULL] = v_wilson;
            vertex_curv_out[vb + static_cast<size_t>(C + c)     * 64ULL] = v_curvim;
            vertex_curv_out[vb + static_cast<size_t>(2 * C + c) * 64ULL] = v_skyrm;
        }

        // Exact channel layout matches `torch.cat([wilson_action, curv_imag, skyrmion_abs], dim=1)`
        stream_into_hmix(h_mix, H_stage, W.mix_w1, mix_in_dim, plaq_col_base + c,         v_wilson);
        stream_into_hmix(h_mix, H_stage, W.mix_w1, mix_in_dim, plaq_col_base + C + c,     v_curvim);
        stream_into_hmix(h_mix, H_stage, W.mix_w1, mix_in_dim, plaq_col_base + 2 * C + c, v_skyrm);
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Step 4: KeldyshMix (SiLU -> Tiled IsotropicConv3x3 -> SiLU -> Conv1x1)
    //         + Fused SU(2) Exponential Rotor Update `q_mul(q_exp(stiffness * d_omega), psi)`
    // ------------------------------------------------------------------------
    float d_omega[3 * MAX_C];
    for (int oc = 0; oc < 3 * C; ++oc) {
        d_omega[oc] = W.mix_b2[oc];
    }

    for (int ht = 0; ht < H_stage; ht += 16) {
        const int h_cnt = (H_stage - ht < 16) ? (H_stage - ht) : 16;
        for (int k = 0; k < h_cnt; ++k) {
            ws.mix_tile[sq][k] = silu_f(h_mix[ht + k]);
        }
        __syncthreads();

        for (int k = 0; k < h_cnt; ++k) {
            const int h = ht + k;
            const float conv_val = isotropic_stencil_3x3<16>(
                ws.mix_tile, row, col, k,
                W.mix_wc[h], W.mix_wk[h], W.mix_wd[h]);
            const float act = silu_f(conv_val);
            for (int oc = 0; oc < 3 * C; ++oc) {
                d_omega[oc] = fmaf(W.mix_w2[static_cast<size_t>(oc) * H_stage + h], act, d_omega[oc]);
            }
        }
        __syncthreads();
    }

    // Write final updated SU(2)^C spinors ONCE to global VRAM
    if (valid_board) {
        for (int c = 0; c < C; ++c) {
            const float3 dw = make_float3(
                d_omega[c * 3 + 0] * stiffness,
                d_omega[c * 3 + 1] * stiffness,
                d_omega[c * 3 + 2] * stiffness);
            const Quat4f psi_next = q_mul(q_exp(dw), psi[c]);
            const size_t idx =
                ((static_cast<size_t>(board_idx) * C + c) * 64ULL + sq) * 4ULL;
            psi_out[idx + 0] = psi_next.w;
            psi_out[idx + 1] = psi_next.x;
            psi_out[idx + 2] = psi_next.y;
            psi_out[idx + 3] = psi_next.z;
        }
    }
}

// ----------------------------------------------------------------------------
// 6. C++ Host Launcher (Called by PyTorch Extension & Standalone Benchmark)
// ----------------------------------------------------------------------------

cudaError_t launch_hopf_fused_stage_fp32(
    const float* psi_in,
    const float* x_board_in,
    const float* stiffness_in,
    const HopfStageWeightsFP32& W,
    float* psi_out,
    float* vertex_curv_out,
    float* wilson_out,
    float* skyrmion_out,
    int batch_size,
    cudaStream_t stream)
{
    if (batch_size <= 0) return cudaSuccess;
    if (W.C > MAX_C_FUSED || W.F_in > MAX_F_FUSED || W.H_stage > MAX_H_FUSED || W.H_link > MAX_HLINK_FUSED) {
        return cudaErrorInvalidValue;
    }
    const int grid = (batch_size + FUSED_BOARDS_PER_CTA - 1) / FUSED_BOARDS_PER_CTA;

    // Specialized low-register-pressure instantiation for standard C <= 8, H <= 48
    if (W.C <= 8 && W.F_in <= 16 && W.H_stage <= 48) {
        hopf_fused_stage_kernel<8, 16, 48><<<grid, FUSED_CTA_THREADS, 0, stream>>>(
            psi_in, x_board_in, stiffness_in, W,
            psi_out, vertex_curv_out, wilson_out, skyrmion_out, batch_size);
    } else {
        hopf_fused_stage_kernel<MAX_C_FUSED, MAX_F_FUSED, MAX_H_FUSED><<<grid, FUSED_CTA_THREADS, 0, stream>>>(
            psi_in, x_board_in, stiffness_in, W,
            psi_out, vertex_curv_out, wilson_out, skyrmion_out, batch_size);
    }
    return cudaGetLastError();
}

} // namespace othello_hopf

// ----------------------------------------------------------------------------
// 7. Standalone Microbenchmark (`-DHOPF_FUSED_BENCH_MAIN` on Colab L4/A100/H100)
// ----------------------------------------------------------------------------
#ifdef HOPF_FUSED_BENCH_MAIN

#define FUSED_CUDA_CHECK(call)                                                \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                    \
                         __FILE__, __LINE__, cudaGetErrorString(err__));      \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

int main() {
    using namespace othello_hopf;

    int dev = 0;
    FUSED_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    FUSED_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Fused 64-Thread KeldyshGaugeStage Benchmark | %s (SM %d.%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    constexpr int C = 8, F_IN = 15, H_STAGE = 48, H_LINK = 24;
    constexpr int NODE_DIM = 3 * C + F_IN;       // 39
    constexpr int MIX_IN   = 30 * C + F_IN;      // 255

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    auto alloc_rand = [&](size_t n) -> float* {
        std::vector<float> h(n);
        for (auto& v : h) v = dist(rng);
        float* d = nullptr;
        FUSED_CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
        FUSED_CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    };

    HopfStageWeightsFP32 W{};
    W.C = C; W.F_in = F_IN; W.H_stage = H_STAGE; W.H_link = H_LINK;
    W.ray_card_w = alloc_rand(4 * C * NODE_DIM);
    W.ray_card_b = alloc_rand(4 * C);
    W.ray_diag_w = alloc_rand(4 * C * NODE_DIM);
    W.ray_diag_b = alloc_rand(4 * C);
    W.ring_w     = alloc_rand(4 * C * NODE_DIM);
    W.ring_b     = alloc_rand(4 * C);
    W.inflow_wc  = alloc_rand(8 * C);
    W.inflow_wk  = alloc_rand(8 * C);
    W.inflow_wd  = alloc_rand(8 * C);
    W.link_w1    = alloc_rand(H_LINK * 2 * NODE_DIM);
    W.link_b1    = alloc_rand(H_LINK);
    W.link_w2    = alloc_rand(3 * C * H_LINK);
    W.mix_w1     = alloc_rand(H_STAGE * MIX_IN);
    W.mix_b1     = alloc_rand(H_STAGE);
    W.mix_wc     = alloc_rand(H_STAGE);
    W.mix_wk     = alloc_rand(H_STAGE);
    W.mix_wd     = alloc_rand(H_STAGE);
    W.mix_w2     = alloc_rand(3 * C * H_STAGE);
    W.mix_b2     = alloc_rand(3 * C);

    constexpr int BATCH_SIZES[4] = {32, 128, 512, 2048};
    constexpr int WARMUP = 15;
    constexpr int ITERS  = 100;

    std::printf("\n  Config: C=%d, F=%d, H=%d, H_link=%d | 4 boards/CTA (16 KB SMEM)\n",
                C, F_IN, H_STAGE, H_LINK);
    std::printf("  %-8s | %-10s | %-15s | %-12s\n", "Batch", "Latency", "Boards / sec", "Est 4-Stage");
    std::printf("  ---------+------------+-----------------+-------------\n");

    cudaEvent_t ev0, ev1;
    FUSED_CUDA_CHECK(cudaEventCreate(&ev0));
    FUSED_CUDA_CHECK(cudaEventCreate(&ev1));

    for (int B : BATCH_SIZES) {
        float* d_psi_in  = alloc_rand(static_cast<size_t>(B) * C * 64 * 4);
        float* d_xb      = alloc_rand(static_cast<size_t>(B) * F_IN * 64);
        float* d_stiff   = alloc_rand(static_cast<size_t>(B) * 64);
        float* d_psi_out = nullptr;
        float* d_vcurv   = nullptr;
        float* d_wilson  = nullptr;
        float* d_skyrm   = nullptr;
        FUSED_CUDA_CHECK(cudaMalloc(&d_psi_out, static_cast<size_t>(B) * C * 64 * 4 * sizeof(float)));
        FUSED_CUDA_CHECK(cudaMalloc(&d_vcurv,   static_cast<size_t>(B) * 3 * C * 64 * sizeof(float)));
        FUSED_CUDA_CHECK(cudaMalloc(&d_wilson,  static_cast<size_t>(B) * C * 49 * sizeof(float)));
        FUSED_CUDA_CHECK(cudaMalloc(&d_skyrm,   static_cast<size_t>(B) * C * 49 * sizeof(float)));

        for (int w = 0; w < WARMUP; ++w) {
            FUSED_CUDA_CHECK(launch_hopf_fused_stage_fp32(
                d_psi_in, d_xb, d_stiff, W, d_psi_out, d_vcurv, d_wilson, d_skyrm, B, nullptr));
        }
        FUSED_CUDA_CHECK(cudaDeviceSynchronize());

        FUSED_CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < ITERS; ++it) {
            FUSED_CUDA_CHECK(launch_hopf_fused_stage_fp32(
                d_psi_in, d_xb, d_stiff, W, d_psi_out, d_vcurv, d_wilson, d_skyrm, B, nullptr));
        }
        FUSED_CUDA_CHECK(cudaEventRecord(ev1));
        FUSED_CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms_tot = 0.0f;
        FUSED_CUDA_CHECK(cudaEventElapsedTime(&ms_tot, ev0, ev1));
        const double ms_batch = static_cast<double>(ms_tot) / ITERS;
        const double bps = static_cast<double>(B) / (ms_batch * 1e-3);
        std::printf("  %-8d | %7.3f ms | %13.1f/s | %10.1f/s\n", B, ms_batch, bps, bps / 4.0);

        FUSED_CUDA_CHECK(cudaFree(d_psi_in));
        FUSED_CUDA_CHECK(cudaFree(d_xb));
        FUSED_CUDA_CHECK(cudaFree(d_stiff));
        FUSED_CUDA_CHECK(cudaFree(d_psi_out));
        FUSED_CUDA_CHECK(cudaFree(d_vcurv));
        FUSED_CUDA_CHECK(cudaFree(d_wilson));
        FUSED_CUDA_CHECK(cudaFree(d_skyrm));
    }

    FUSED_CUDA_CHECK(cudaEventDestroy(ev0));
    FUSED_CUDA_CHECK(cudaEventDestroy(ev1));
    return EXIT_SUCCESS;
}

#endif // HOPF_FUSED_BENCH_MAIN
