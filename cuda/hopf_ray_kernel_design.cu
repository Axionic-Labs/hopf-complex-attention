// ============================================================================
// Phase-3 Fused 64-Thread (2-Warp) per-Board CUDA C++20 Reference Kernel
// for SU(2)^C 8-Ray Non-Abelian Kogge-Stone Holonomy (Othello-Hopf Engine)
// ============================================================================
//
// Matches `src/othello_hopf/physics/quaternion.py` and `RayHolonomy` in
// `src/othello_hopf/physics/operators.py` bit-for-bit (up to FP associativity):
//   - Thread-to-square mapping: 64 threads (2 warps) per 8x8 board,
//     4 boards = 256 threads per CTA (__launch_bounds__(256, 4)).
//       warp 0 = rows 0..3 (sq  0..31, lane = sq % 32)
//       warp 1 = rows 4..7 (sq 32..63, lane = sq % 32)
//   - Horizontal rays (E, W): pure intra-warp 3-step Kogge-Stone via __shfl_sync
//     (0 SMEM, 0 CTA barriers).
//   - Vertical & diagonal ray pairs (S/N, SE/NW, SW/NE): 2-step intra-warp
//     __shfl_sync + symmetric dual-seam ping-pong SMEM exchange (ONLY 1 barrier
//     per opposite-ray pair, 512 B SMEM/board, provably 0 bank conflicts).
//   - Zero intermediate global VRAM writes: `q_exp`, `sigmoid`, 8-ray scans,
//     `q_rel_holonomy`, and D4-equivariant aggregates (`card_sum`, `card_brk`,
//     `diag_sum`, `diag_brk`) all stay strictly on-chip.
//
// Compile Commands (CUDA 12.x, C++20):
//   # Local RTX 4050 / Colab L4 (Ada Lovelace SM 8.9):
//   nvcc -O3 -std=c++20 --use_fast_math -arch=sm_89 \
//       cuda/hopf_ray_kernel_design.cu -o hopf_ray_bench
//
//   # Colab A100 (Ampere SM 8.0):
//   nvcc -O3 -std=c++20 --use_fast_math -arch=sm_80 \
//       cuda/hopf_ray_kernel_design.cu -o hopf_ray_bench
//
//   # H100 SXM5 / PCIe (Hopper SM 9.0):
//   nvcc -O3 -std=c++20 --use_fast_math -arch=sm_90 \
//       cuda/hopf_ray_kernel_design.cu -o hopf_ray_bench
//
//   # Multi-architecture fatbin (A100 + RTX 4050/L4 + H100):
//   nvcc -O3 -std=c++20 --use_fast_math \
//       -gencode arch=compute_80,code=sm_80 \
//       -gencode arch=compute_89,code=sm_89 \
//       -gencode arch=compute_90,code=sm_90 \
//       cuda/hopf_ray_kernel_design.cu -o hopf_ray_bench
//
// Run:
//   ./hopf_ray_bench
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

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                 \
                         __FILE__, __LINE__, cudaGetErrorString(err__));      \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

namespace othello_hopf {

// ----------------------------------------------------------------------------
// 1. Quaternion / SU(2) Device & Host Primitives (Quat4f & Quat4h)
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
    __host__ __device__ __forceinline__ Quat4f to_float() const {
        return *this;
    }
    static __host__ __device__ __forceinline__ Quat4f from_float(const Quat4f& q) {
        return q;
    }
};

struct alignas(8) Quat4h {
    __half2 wx;
    __half2 yz;

    static __host__ __device__ __forceinline__ Quat4h from_float(const Quat4f& q) {
#ifdef __CUDA_ARCH__
        return {__floats2half2_rn(q.w, q.x), __floats2half2_rn(q.y, q.z)};
#else
        return {__half2(__float2half(q.w), __float2half(q.x)),
                __half2(__float2half(q.y), __float2half(q.z))};
#endif
    }

    __host__ __device__ __forceinline__ Quat4f to_float() const {
#ifdef __CUDA_ARCH__
        const float2 a = __half22float2(wx);
        const float2 b = __half22float2(yz);
        return {a.x, a.y, b.x, b.y};
#else
        return {__half2float(wx.x), __half2float(wx.y),
                __half2float(yz.x), __half2float(yz.y)};
#endif
    }

    static __host__ __device__ __forceinline__ Quat4h identity() {
        return from_float(Quat4f::identity());
    }
    static __host__ __device__ __forceinline__ Quat4h zero() {
        return from_float(Quat4f::zero());
    }
};

// Exact Hamilton product a * b in H (16 MACs)
__host__ __device__ __forceinline__ Quat4f q_mul(const Quat4f& a, const Quat4f& b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__host__ __device__ __forceinline__ Quat4h q_mul(const Quat4h& a, const Quat4h& b) {
    // Mixed-precision FP32 accumulate preserves SU(2) unit norm under chained products
    return Quat4h::from_float(q_mul(a.to_float(), b.to_float()));
}

// Quaternion conjugate (exact inverse on SU(2))
__host__ __device__ __forceinline__ Quat4f q_conj(const Quat4f& q) {
    return {q.w, -q.x, -q.y, -q.z};
}

__host__ __device__ __forceinline__ Quat4h q_conj(const Quat4h& q) {
#ifdef __CUDA_ARCH__
    return {__hmul2(q.wx, __floats2half2_rn(1.0f, -1.0f)), __hneg2(q.yz)};
#else
    return Quat4h::from_float(q_conj(q.to_float()));
#endif
}

__host__ __device__ __forceinline__ Quat4f q_add(const Quat4f& a, const Quat4f& b) {
    return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}

__host__ __device__ __forceinline__ Quat4f q_scale(const Quat4f& q, float s) {
    return {q.w * s, q.x * s, q.y * s, q.z * s};
}

// Componentwise Hadamard product (commutative => strictly D4 reflection-equivariant
// for opposite-ray bracketing `h_e * h_w + h_s * h_n` in operators.py).
__host__ __device__ __forceinline__ Quat4f q_hadamard(const Quat4f& a, const Quat4f& b) {
    return {a.w * b.w, a.x * b.x, a.y * b.y, a.z * b.z};
}

// Exact Lie-group exponential map exp: su(2) -> SU(2), matching quaternion.py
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

__host__ __device__ __forceinline__ Quat4h q_exp_half(float3 omega) {
    return Quat4h::from_float(q_exp(omega));
}

__host__ __device__ __forceinline__ Quat4h q_exp(const __half2& ox_oy, __half oz) {
#ifdef __CUDA_ARCH__
    const float2 xy = __half22float2(ox_oy);
    return Quat4h::from_float(q_exp(make_float3(xy.x, xy.y, __half2float(oz))));
#else
    return Quat4h::from_float(q_exp(make_float3(
        __half2float(ox_oy.x), __half2float(ox_oy.y), __half2float(oz))));
#endif
}

// Exact Hopf fibration projection pi: S^3 -> S^2, pi(q) = q i q_bar
__host__ __device__ __forceinline__ float3 hopf_project(const Quat4f& q) {
    return make_float3(
        q.w * q.w + q.x * q.x - q.y * q.y - q.z * q.z,
        2.0f * (q.x * q.y + q.w * q.z),
        2.0f * (q.x * q.z - q.w * q.y)
    );
}

__host__ __device__ __forceinline__ float3 hopf_project(const Quat4h& q) {
    return hopf_project(q.to_float());
}

// Gauge-covariant relative holonomy psi_local_bar * psi_transported
__host__ __device__ __forceinline__ Quat4f q_rel_holonomy(
    const Quat4f& psi_local, const Quat4f& psi_transported)
{
    return q_mul(q_conj(psi_local), psi_transported);
}

__host__ __device__ __forceinline__ Quat4h q_rel_holonomy(
    const Quat4h& psi_local, const Quat4h& psi_transported)
{
    return Quat4h::from_float(q_rel_holonomy(psi_local.to_float(), psi_transported.to_float()));
}

__host__ __device__ __forceinline__ float fast_sigmoid(float x) {
#ifdef __CUDA_ARCH__
    return __frcp_rn(1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

// ----------------------------------------------------------------------------
// 2. Warp-Shuffle & Decoupled Dual-Seam Kogge-Stone Ray Primitives
// ----------------------------------------------------------------------------

constexpr int THREADS_PER_BOARD = 64;  // 2 warps per 8x8 Othello board
constexpr int BOARDS_PER_CTA    = 4;   // 4 boards = 256 threads per CTA
constexpr int CTA_THREADS       = THREADS_PER_BOARD * BOARDS_PER_CTA;
constexpr unsigned FULL_MASK    = 0xFFFFFFFFu;

__device__ __forceinline__ Quat4f shfl_quat(unsigned mask, const Quat4f& q, int src_lane) {
    return {
        __shfl_sync(mask, q.w, src_lane),
        __shfl_sync(mask, q.x, src_lane),
        __shfl_sync(mask, q.y, src_lane),
        __shfl_sync(mask, q.z, src_lane)
    };
}

// Exact 3-step Kogge-Stone along horizontal ray (dr = 0, dc = +1 East or -1 West).
// Executes 100% inside warp registers via __shfl_sync: ZERO SMEM, ZERO barriers.
template <int DC>
__device__ __forceinline__ Quat4f scan_horizontal_warp(
    const Quat4f& a, const Quat4f& b, int lane, int col)
{
    Quat4f A = a;
    Quat4f B = b;

    // Stride 1
    {
        const int src_c = col - DC * 1;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane - DC * 1) : lane;
        const Quat4f A_prev = shfl_quat(FULL_MASK, A, src_lane);
        const Quat4f B_prev = shfl_quat(FULL_MASK, B, src_lane);
        if (ok) {
            B = q_add(B, q_mul(A, B_prev));
            A = q_mul(A, A_prev);
        }
    }
    // Stride 2
    {
        const int src_c = col - DC * 2;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane - DC * 2) : lane;
        const Quat4f A_prev = shfl_quat(FULL_MASK, A, src_lane);
        const Quat4f B_prev = shfl_quat(FULL_MASK, B, src_lane);
        if (ok) {
            B = q_add(B, q_mul(A, B_prev));
            A = q_mul(A, A_prev);
        }
    }
    // Stride 4 (A is no longer needed after updating B)
    {
        const int src_c = col - DC * 4;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane - DC * 4) : lane;
        const Quat4f B_prev = shfl_quat(FULL_MASK, B, src_lane);
        if (ok) {
            B = q_add(B, q_mul(A, B_prev));
        }
    }
    // Final 1-step incoming shift: out[r, c] = B[r, c - DC]
    {
        const int src_c = col - DC;
        const bool ok = (src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane - DC) : lane;
        const Quat4f B_in = shfl_quat(FULL_MASK, B, src_lane);
        return ok ? B_in : Quat4f::zero();
    }
}

// Exact decoupled warp-block Kogge-Stone scan for an opposite inter-warp ray pair:
//   Ray (+) : (dr = +1, dc =  DC_SOUTH)  -> S (0), SE (+1), SW (-1)
//   Ray (-) : (dr = -1, dc = -DC_SOUTH)  -> N (0), NW (-1), NE (+1)
//
// Schedule:
//   1. 2-step intra-warp __shfl_sync scan (strides 1 & 2) resolves each 4-row warp tile.
//   2. Warp 0 row 3 writes Ray (+) seam; Warp 1 row 4 writes Ray (-) seam -> 1 barrier.
//   3. Warp 1 combines Ray (+) seam; Warp 0 combines Ray (-) seam (100% dual-warp balanced).
//   4. 1-step incoming shift reuses the seam register on row 4 / row 3 (0 extra barriers!).
//
// Double-buffered `seam_buf[2][BOARDS_PER_CTA][2][8]` (2,048 B/CTA = 512 B/board)
// eliminates anti-dependency barriers between consecutive ray pairs and channels.
template <int DC_SOUTH>
__device__ __forceinline__ void scan_interwarp_pair(
    const Quat4f& a,
    const Quat4f& b,
    int board_in_cta,
    int warp_in_board,
    int lane,
    int r_local,
    int col,
    int buf_idx,
    Quat4f (&seam_buf)[2][BOARDS_PER_CTA][2][8],
    Quat4f& out_in_plus,
    Quat4f& out_in_minus)
{
    constexpr int DELTA = 8 + DC_SOUTH; // S/N: 8, SE/NW: 9, SW/NE: 7

    // --- Step 1-2: Intra-warp 4-row Kogge-Stone for Ray (+) ---
    Quat4f A_p = a;
    Quat4f B_p = b;
    {
        const int src_c = col - DC_SOUTH;
        const bool ok = (r_local >= 1 && src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane - DELTA) : lane;
        const Quat4f Ap = shfl_quat(FULL_MASK, A_p, src_lane);
        const Quat4f Bp = shfl_quat(FULL_MASK, B_p, src_lane);
        if (ok) {
            B_p = q_add(B_p, q_mul(A_p, Bp));
            A_p = q_mul(A_p, Ap);
        }
    }
    {
        const int src_c = col - 2 * DC_SOUTH;
        const bool ok = (r_local >= 2 && src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane - 2 * DELTA) : lane;
        const Quat4f Ap = shfl_quat(FULL_MASK, A_p, src_lane);
        const Quat4f Bp = shfl_quat(FULL_MASK, B_p, src_lane);
        if (ok) {
            B_p = q_add(B_p, q_mul(A_p, Bp));
            A_p = q_mul(A_p, Ap);
        }
    }

    // --- Step 1-2: Intra-warp 4-row Kogge-Stone for Ray (-) ---
    Quat4f A_m = a;
    Quat4f B_m = b;
    {
        const int src_c = col + DC_SOUTH;
        const bool ok = (r_local <= 2 && src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane + DELTA) : lane;
        const Quat4f Am = shfl_quat(FULL_MASK, A_m, src_lane);
        const Quat4f Bm = shfl_quat(FULL_MASK, B_m, src_lane);
        if (ok) {
            B_m = q_add(B_m, q_mul(A_m, Bm));
            A_m = q_mul(A_m, Am);
        }
    }
    {
        const int src_c = col + 2 * DC_SOUTH;
        const bool ok = (r_local <= 1 && src_c >= 0 && src_c < 8);
        const int src_lane = ok ? (lane + 2 * DELTA) : lane;
        const Quat4f Am = shfl_quat(FULL_MASK, A_m, src_lane);
        const Quat4f Bm = shfl_quat(FULL_MASK, B_m, src_lane);
        if (ok) {
            B_m = q_add(B_m, q_mul(A_m, Bm));
            A_m = q_mul(A_m, Am);
        }
    }

    // --- Step 3: Symmetric Dual-Seam Exchange (ONLY 1 barrier for both rays!) ---
    if (warp_in_board == 0 && r_local == 3) {
        seam_buf[buf_idx][board_in_cta][0][col] = B_p; // Row 3 exiting Warp 0 -> Warp 1
    }
    if (warp_in_board == 1 && r_local == 0) {
        seam_buf[buf_idx][board_in_cta][1][col] = B_m; // Row 4 exiting Warp 1 -> Warp 0
    }
    __syncthreads();

    Quat4f seam_in_p = Quat4f::zero();
    if (warp_in_board == 1) {
        const int d_seam = r_local + 1; // 1..4 rows below row 3
        const int c_seam = col - d_seam * DC_SOUTH;
        if (c_seam >= 0 && c_seam < 8) {
            seam_in_p = seam_buf[buf_idx][board_in_cta][0][c_seam];
            B_p = q_add(B_p, q_mul(A_p, seam_in_p));
        }
    }

    Quat4f seam_in_m = Quat4f::zero();
    if (warp_in_board == 0) {
        const int d_seam = 4 - r_local; // 4..1 rows above row 4
        const int c_seam = col + d_seam * DC_SOUTH;
        if (c_seam >= 0 && c_seam < 8) {
            seam_in_m = seam_buf[buf_idx][board_in_cta][1][c_seam];
            B_m = q_add(B_m, q_mul(A_m, seam_in_m));
        }
    }

    // --- Step 4: Final 1-Step Incoming Shift (0 extra barriers, 0 extra SMEM reads) ---
    {
        const int src_c = col - DC_SOUTH;
        const bool c_ok = (src_c >= 0 && src_c < 8);
        const int shfl_lane = (r_local >= 1 && c_ok) ? (lane - DELTA) : lane;
        const Quat4f B_shfl = shfl_quat(FULL_MASK, B_p, shfl_lane);
        if (!c_ok) {
            out_in_plus = Quat4f::zero();
        } else if (r_local >= 1) {
            out_in_plus = B_shfl;
        } else if (warp_in_board == 1) {
            // Row 4: c_seam for d_seam=1 is col - DC_SOUTH == src_c (already in register!)
            out_in_plus = seam_in_p;
        } else {
            out_in_plus = Quat4f::zero();
        }
    }
    {
        const int src_c = col + DC_SOUTH;
        const bool c_ok = (src_c >= 0 && src_c < 8);
        const int shfl_lane = (r_local <= 2 && c_ok) ? (lane + DELTA) : lane;
        const Quat4f B_shfl = shfl_quat(FULL_MASK, B_m, shfl_lane);
        if (!c_ok) {
            out_in_minus = Quat4f::zero();
        } else if (r_local <= 2) {
            out_in_minus = B_shfl;
        } else if (warp_in_board == 0) {
            // Row 3: c_seam for d_seam=1 is col + DC_SOUTH == src_c (already in register!)
            out_in_minus = seam_in_m;
        } else {
            out_in_minus = Quat4f::zero();
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Fused 64-Thread-per-Board 8-Ray Holonomy Kernel
// ----------------------------------------------------------------------------
// Layouts (all 64-thread coalesced along innermost square dimension `sq`):
//   psi      : [B, C, 64]       of StorageT (Quat4f or Quat4h)
//   raw_card : [B, C, 64]       of StorageT holding (omega_x, omega_y, omega_z, logit_alpha)
//   raw_diag : [B, C, 64]       of StorageT holding (omega_x, omega_y, omega_z, logit_alpha)
//   out_agg  : [B, C, 4, 64]    of StorageT holding [card_sum, card_brk, diag_sum, diag_brk]
//
// Zero intermediate global memory traffic: all 8 ray scans and relative holonomies
// stay strictly in registers + 2,048 B CTA ping-pong seam shared memory.

template <typename StorageT>
__global__ void __launch_bounds__(CTA_THREADS, 4)
hopf_ray_holonomy_kernel(
    const StorageT* __restrict__ psi,
    const StorageT* __restrict__ raw_card,
    const StorageT* __restrict__ raw_diag,
    StorageT* __restrict__ out_agg,
    int batch_size,
    int num_channels)
{
    // Ping-pong dual-seam staging buffer: 2 buffers x 4 boards x 2 dirs x 8 cols x 16 B = 2,048 B
    __shared__ Quat4f seam_buf[2][BOARDS_PER_CTA][2][8];

    const int board_in_cta  = threadIdx.x >> 6;     // 0..3
    const int sq            = threadIdx.x & 63;     // 0..63
    const int warp_in_board = sq >> 5;              // 0 (rows 0..3) or 1 (rows 4..7)
    const int lane          = sq & 31;              // sq % 32
    const int r_local       = lane >> 3;            // 0..3 within warp
    const int col           = lane & 7;             // 0..7
    const int board_idx     = blockIdx.x * BOARDS_PER_CTA + board_in_cta;
    const bool valid_board  = (board_idx < batch_size);

    int pair_slot = 0;

    // Never early-return before __syncthreads(); predicate only global loads/stores.
    for (int c = 0; c < num_channels; ++c) {
        const size_t base_idx =
            (static_cast<size_t>(board_idx) * static_cast<size_t>(num_channels) +
             static_cast<size_t>(c)) * 64ULL + static_cast<size_t>(sq);

        Quat4f psi_q = Quat4f::identity();
        Quat4f rc    = Quat4f::zero();
        Quat4f rd    = Quat4f::zero();

        if (valid_board) {
            psi_q = psi[base_idx].to_float();
            rc    = raw_card[base_idx].to_float();
            rd    = raw_diag[base_idx].to_float();
        }

        // ---- Cardinal generator split (matches RayHolonomy._split_gen) ----
        const float alpha_c = fast_sigmoid(rc.z) * 0.92f;
        const Quat4f link_c = q_exp(make_float3(rc.w * 0.5f, rc.x * 0.5f, rc.y * 0.5f));
        const Quat4f a_c    = q_scale(link_c, alpha_c);
        const Quat4f b_c    = q_scale(psi_q, 1.0f - alpha_c);

        // 1. Horizontal rays E & W: 100% intra-warp __shfl_sync (0 SMEM, 0 barriers)
        const Quat4f h_e = q_rel_holonomy(psi_q, scan_horizontal_warp<+1>(a_c, b_c, lane, col));
        const Quat4f h_w = q_rel_holonomy(psi_q, scan_horizontal_warp<-1>(a_c, b_c, lane, col));

        // 2. Vertical rays S & N: decoupled dual-seam scan (1 barrier)
        Quat4f in_s, in_n;
        scan_interwarp_pair<0>(
            a_c, b_c, board_in_cta, warp_in_board, lane, r_local, col,
            pair_slot & 1, seam_buf, in_s, in_n);
        ++pair_slot;

        const Quat4f h_s = q_rel_holonomy(psi_q, in_s);
        const Quat4f h_n = q_rel_holonomy(psi_q, in_n);

        const Quat4f card_sum = q_scale(q_add(q_add(h_e, h_w), q_add(h_s, h_n)), 0.25f);
        const Quat4f card_brk = q_scale(q_add(q_hadamard(h_e, h_w), q_hadamard(h_s, h_n)), 0.5f);

        // ---- Diagonal generator split ----
        const float alpha_d = fast_sigmoid(rd.z) * 0.92f;
        const Quat4f link_d = q_exp(make_float3(rd.w * 0.5f, rd.x * 0.5f, rd.y * 0.5f));
        const Quat4f a_d    = q_scale(link_d, alpha_d);
        const Quat4f b_d    = q_scale(psi_q, 1.0f - alpha_d);

        // 3. Main diagonal rays SE & NW (1 barrier)
        Quat4f in_se, in_nw;
        scan_interwarp_pair<+1>(
            a_d, b_d, board_in_cta, warp_in_board, lane, r_local, col,
            pair_slot & 1, seam_buf, in_se, in_nw);
        ++pair_slot;

        const Quat4f h_se = q_rel_holonomy(psi_q, in_se);
        const Quat4f h_nw = q_rel_holonomy(psi_q, in_nw);

        // 4. Anti-diagonal rays SW & NE (1 barrier)
        Quat4f in_sw, in_ne;
        scan_interwarp_pair<-1>(
            a_d, b_d, board_in_cta, warp_in_board, lane, r_local, col,
            pair_slot & 1, seam_buf, in_sw, in_ne);
        ++pair_slot;

        const Quat4f h_sw = q_rel_holonomy(psi_q, in_sw);
        const Quat4f h_ne = q_rel_holonomy(psi_q, in_ne);

        const Quat4f diag_sum = q_scale(q_add(q_add(h_se, h_nw), q_add(h_sw, h_ne)), 0.25f);
        const Quat4f diag_brk = q_scale(q_add(q_hadamard(h_se, h_nw), q_hadamard(h_sw, h_ne)), 0.5f);

        // Coalesced final output writes: [B, C, 4, 64]
        if (valid_board) {
            const size_t out_base =
                (static_cast<size_t>(board_idx) * static_cast<size_t>(num_channels) +
                 static_cast<size_t>(c)) * 256ULL + static_cast<size_t>(sq);
            out_agg[out_base +   0ULL] = StorageT::from_float(card_sum);
            out_agg[out_base +  64ULL] = StorageT::from_float(card_brk);
            out_agg[out_base + 128ULL] = StorageT::from_float(diag_sum);
            out_agg[out_base + 192ULL] = StorageT::from_float(diag_brk);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Exact CPU Golden Reference (Matches PyTorch `_kogge_stone_ray_scan_2d`)
// ----------------------------------------------------------------------------

static void cpu_kogge_stone_ray_2d(
    const Quat4f a[64], const Quat4f b[64], int dr, int dc, Quat4f out_in[64])
{
    Quat4f A[64], B[64], A_next[64], B_next[64];
    for (int i = 0; i < 64; ++i) {
        A[i] = a[i];
        B[i] = b[i];
    }
    for (int stride : {1, 2, 4}) {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int sq = r * 8 + c;
                const int sr = r - dr * stride;
                const int sc = c - dc * stride;
                const bool ok = (sr >= 0 && sr < 8 && sc >= 0 && sc < 8);
                const Quat4f A_prev = ok ? A[sr * 8 + sc] : Quat4f::identity();
                const Quat4f B_prev = ok ? B[sr * 8 + sc] : Quat4f::zero();
                B_next[sq] = q_add(B[sq], q_mul(A[sq], B_prev));
                A_next[sq] = q_mul(A[sq], A_prev);
            }
        }
        for (int i = 0; i < 64; ++i) {
            A[i] = A_next[i];
            B[i] = B_next[i];
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            const int sr = r - dr;
            const int sc = c - dc;
            out_in[r * 8 + c] =
                (sr >= 0 && sr < 8 && sc >= 0 && sc < 8) ? B[sr * 8 + sc] : Quat4f::zero();
        }
    }
}

static void cpu_ray_holonomy_reference(
    const std::vector<Quat4f>& psi,
    const std::vector<Quat4f>& raw_card,
    const std::vector<Quat4f>& raw_diag,
    std::vector<Quat4f>& out_agg,
    int batch_size,
    int num_channels)
{
    out_agg.resize(static_cast<size_t>(batch_size) * num_channels * 4 * 64);
    Quat4f a_c[64], b_c[64], a_d[64], b_d[64];
    Quat4f in_e[64], in_w[64], in_s[64], in_n[64];
    Quat4f in_se[64], in_nw[64], in_sw[64], in_ne[64];

    for (int b = 0; b < batch_size; ++b) {
        for (int c = 0; c < num_channels; ++c) {
            const size_t base = (static_cast<size_t>(b) * num_channels + c) * 64ULL;
            for (int sq = 0; sq < 64; ++sq) {
                const Quat4f p  = psi[base + sq];
                const Quat4f rc = raw_card[base + sq];
                const Quat4f rd = raw_diag[base + sq];

                const float ac = fast_sigmoid(rc.z) * 0.92f;
                const Quat4f lc = q_exp(make_float3(rc.w * 0.5f, rc.x * 0.5f, rc.y * 0.5f));
                a_c[sq] = q_scale(lc, ac);
                b_c[sq] = q_scale(p, 1.0f - ac);

                const float ad = fast_sigmoid(rd.z) * 0.92f;
                const Quat4f ld = q_exp(make_float3(rd.w * 0.5f, rd.x * 0.5f, rd.y * 0.5f));
                a_d[sq] = q_scale(ld, ad);
                b_d[sq] = q_scale(p, 1.0f - ad);
            }

            cpu_kogge_stone_ray_2d(a_c, b_c,  0,  1, in_e);
            cpu_kogge_stone_ray_2d(a_c, b_c,  0, -1, in_w);
            cpu_kogge_stone_ray_2d(a_c, b_c,  1,  0, in_s);
            cpu_kogge_stone_ray_2d(a_c, b_c, -1,  0, in_n);

            cpu_kogge_stone_ray_2d(a_d, b_d,  1,  1, in_se);
            cpu_kogge_stone_ray_2d(a_d, b_d, -1, -1, in_nw);
            cpu_kogge_stone_ray_2d(a_d, b_d,  1, -1, in_sw);
            cpu_kogge_stone_ray_2d(a_d, b_d, -1,  1, in_ne);

            const size_t obase = (static_cast<size_t>(b) * num_channels + c) * 256ULL;
            for (int sq = 0; sq < 64; ++sq) {
                const Quat4f p = psi[base + sq];
                const Quat4f h_e  = q_rel_holonomy(p, in_e[sq]);
                const Quat4f h_w  = q_rel_holonomy(p, in_w[sq]);
                const Quat4f h_s  = q_rel_holonomy(p, in_s[sq]);
                const Quat4f h_n  = q_rel_holonomy(p, in_n[sq]);
                const Quat4f h_se = q_rel_holonomy(p, in_se[sq]);
                const Quat4f h_nw = q_rel_holonomy(p, in_nw[sq]);
                const Quat4f h_sw = q_rel_holonomy(p, in_sw[sq]);
                const Quat4f h_ne = q_rel_holonomy(p, in_ne[sq]);

                out_agg[obase +   0ULL + sq] = q_scale(q_add(q_add(h_e, h_w), q_add(h_s, h_n)), 0.25f);
                out_agg[obase +  64ULL + sq] = q_scale(q_add(q_hadamard(h_e, h_w), q_hadamard(h_s, h_n)), 0.5f);
                out_agg[obase + 128ULL + sq] = q_scale(q_add(q_add(h_se, h_nw), q_add(h_sw, h_ne)), 0.25f);
                out_agg[obase + 192ULL + sq] = q_scale(q_add(q_hadamard(h_se, h_nw), q_hadamard(h_sw, h_ne)), 0.5f);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Verification & Batched GPU Benchmark Harness
// ----------------------------------------------------------------------------

template <typename StorageT>
static void verify_and_benchmark(const char* label, int num_channels, float tol) {
    // --- A. Correctness Verification (including non-multiple-of-4 batch tail B = 37) ---
    constexpr int VERIFY_B = 37;
    const size_t n_in  = static_cast<size_t>(VERIFY_B) * num_channels * 64ULL;
    const size_t n_out = n_in * 4ULL;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.8f);

    std::vector<Quat4f> h_psi_f(n_in), h_rc_f(n_in), h_rd_f(n_in), h_ref(n_out);
    std::vector<StorageT> h_psi(n_in), h_rc(n_in), h_rd(n_in), h_gpu_out(n_out);

    for (size_t i = 0; i < n_in; ++i) {
        h_psi_f[i] = q_exp(make_float3(dist(rng), dist(rng), dist(rng)));
        h_rc_f[i]  = {dist(rng), dist(rng), dist(rng), dist(rng) + 0.6f};
        h_rd_f[i]  = {dist(rng), dist(rng), dist(rng), dist(rng) + 0.5f};

        h_psi[i] = StorageT::from_float(h_psi_f[i]);
        h_rc[i]  = StorageT::from_float(h_rc_f[i]);
        h_rd[i]  = StorageT::from_float(h_rd_f[i]);

        // Feed quantized inputs to CPU reference so comparison isolates kernel accuracy
        h_psi_f[i] = h_psi[i].to_float();
        h_rc_f[i]  = h_rc[i].to_float();
        h_rd_f[i]  = h_rd[i].to_float();
    }

    cpu_ray_holonomy_reference(h_psi_f, h_rc_f, h_rd_f, h_ref, VERIFY_B, num_channels);

    StorageT *d_psi = nullptr, *d_rc = nullptr, *d_rd = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_psi, n_in * sizeof(StorageT)));
    CUDA_CHECK(cudaMalloc(&d_rc,  n_in * sizeof(StorageT)));
    CUDA_CHECK(cudaMalloc(&d_rd,  n_in * sizeof(StorageT)));
    CUDA_CHECK(cudaMalloc(&d_out, n_out * sizeof(StorageT)));

    CUDA_CHECK(cudaMemcpy(d_psi, h_psi.data(), n_in * sizeof(StorageT), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rc,  h_rc.data(),  n_in * sizeof(StorageT), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rd,  h_rd.data(),  n_in * sizeof(StorageT), cudaMemcpyHostToDevice));

    const int grid_v = (VERIFY_B + BOARDS_PER_CTA - 1) / BOARDS_PER_CTA;
    hopf_ray_holonomy_kernel<StorageT><<<grid_v, CTA_THREADS>>>(
        d_psi, d_rc, d_rd, d_out, VERIFY_B, num_channels);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_gpu_out.data(), d_out, n_out * sizeof(StorageT), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < n_out; ++i) {
        const Quat4f g = h_gpu_out[i].to_float();
        const Quat4f r = h_ref[i];
        max_err = std::max(max_err, std::fabs(g.w - r.w));
        max_err = std::max(max_err, std::fabs(g.x - r.x));
        max_err = std::max(max_err, std::fabs(g.y - r.y));
        max_err = std::max(max_err, std::fabs(g.z - r.z));
    }

    CUDA_CHECK(cudaFree(d_psi));
    CUDA_CHECK(cudaFree(d_rc));
    CUDA_CHECK(cudaFree(d_rd));
    CUDA_CHECK(cudaFree(d_out));

    std::printf("\n=== %s (C=%d) | Verify B=%d: max_abs_err = %.3e [%s] ===\n",
                label, num_channels, VERIFY_B, max_err,
                (max_err <= tol) ? "PASS" : "FAIL");
    if (max_err > tol) {
        std::fprintf(stderr, "Verification failed: max_err %.3e > tol %.3e\n", max_err, tol);
        std::exit(EXIT_FAILURE);
    }

    // --- B. Batched Latency & Throughput Benchmark ---
    constexpr int BATCH_SIZES[4] = {32, 128, 512, 2048};
    constexpr int MAX_BENCH_B    = 2048;
    constexpr int WARMUP_ITERS   = 25;
    constexpr int BENCH_ITERS    = 250;

    // Populate realistic nonzero unit spinors & connection logits once so benchmark
    // exercises the real __sincosf path and avoids zero-compression artifacts.
    const size_t max_in = static_cast<size_t>(MAX_BENCH_B) * num_channels * 64ULL;
    std::vector<StorageT> h_bench_psi(max_in), h_bench_rc(max_in), h_bench_rd(max_in);
    for (size_t i = 0; i < max_in; ++i) {
        const size_t src = i % n_in;
        h_bench_psi[i] = h_psi[src];
        h_bench_rc[i]  = h_rc[src];
        h_bench_rd[i]  = h_rd[src];
    }

    // Decoupled warp-block scan: ~764 MACs (1,528 FLOPs) per spinor across 8 rays + q_exp + rel
    const double flops_per_board = 64.0 * static_cast<double>(num_channels) * 1528.0;
    const double bytes_per_board =
        static_cast<double>(num_channels) * 64.0 * 7.0 * static_cast<double>(sizeof(StorageT));

    std::printf("  %-8s | %-10s | %-14s | %-10s | %-10s\n",
                "Batch", "Latency", "Boards / sec", "Eff. BW", "Eff. Compute");
    std::printf("  ---------+------------+----------------+------------+-------------\n");

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    for (int B : BATCH_SIZES) {
        const size_t ni = static_cast<size_t>(B) * num_channels * 64ULL;
        const size_t no = ni * 4ULL;

        CUDA_CHECK(cudaMalloc(&d_psi, ni * sizeof(StorageT)));
        CUDA_CHECK(cudaMalloc(&d_rc,  ni * sizeof(StorageT)));
        CUDA_CHECK(cudaMalloc(&d_rd,  ni * sizeof(StorageT)));
        CUDA_CHECK(cudaMalloc(&d_out, no * sizeof(StorageT)));

        CUDA_CHECK(cudaMemcpy(d_psi, h_bench_psi.data(), ni * sizeof(StorageT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rc,  h_bench_rc.data(),  ni * sizeof(StorageT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rd,  h_bench_rd.data(),  ni * sizeof(StorageT), cudaMemcpyHostToDevice));

        const int grid = (B + BOARDS_PER_CTA - 1) / BOARDS_PER_CTA;

        for (int w = 0; w < WARMUP_ITERS; ++w) {
            hopf_ray_holonomy_kernel<StorageT><<<grid, CTA_THREADS>>>(
                d_psi, d_rc, d_rd, d_out, B, num_channels);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(ev_start));
        for (int it = 0; it < BENCH_ITERS; ++it) {
            hopf_ray_holonomy_kernel<StorageT><<<grid, CTA_THREADS>>>(
                d_psi, d_rc, d_rd, d_out, B, num_channels);
        }
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
        const double ms_per_batch = static_cast<double>(total_ms) / BENCH_ITERS;
        const double sec_per_batch = ms_per_batch * 1e-3;
        const double boards_per_sec = static_cast<double>(B) / sec_per_batch;
        const double gb_per_sec = (bytes_per_board * boards_per_sec) / 1e9;
        const double gflops = (flops_per_board * boards_per_sec) / 1e9;

        std::printf("  %-8d | %7.4f ms | %12.1f/s | %7.1f GB/s | %7.1f GF/s\n",
                    B, ms_per_batch, boards_per_sec, gb_per_sec, gflops);

        CUDA_CHECK(cudaFree(d_psi));
        CUDA_CHECK(cudaFree(d_rc));
        CUDA_CHECK(cudaFree(d_rd));
        CUDA_CHECK(cudaFree(d_out));
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
}

} // namespace othello_hopf

int main() {
    using namespace othello_hopf;

    // 1. Sanity-check Hopf fibration U(1) fiber invariance & SU(2) inverse on host
    {
        const Quat4f q = q_exp(make_float3(0.45f, -0.72f, 0.31f));
        const Quat4f id = q_mul(q, q_conj(q));
        const float inv_err = std::fabs(id.w - 1.0f) + std::fabs(id.x) +
                              std::fabs(id.y) + std::fabs(id.z);
        const Quat4f fiber = q_exp(make_float3(1.23f, 0.0f, 0.0f)); // exp(i * phi / 2)
        const float3 p1 = hopf_project(q);
        const float3 p2 = hopf_project(q_mul(q, fiber));
        const float hopf_err = std::fabs(p1.x - p2.x) + std::fabs(p1.y - p2.y) +
                               std::fabs(p1.z - p2.z);
        const Quat4h qh = q_exp(__half2(__float2half(0.45f), __float2half(-0.72f)), __float2half(0.31f));
        const Quat4f idh = q_rel_holonomy(qh, qh).to_float();
        const float half_err = std::fabs(idh.w - 1.0f) + std::fabs(idh.x) +
                               std::fabs(idh.y) + std::fabs(idh.z);
        std::printf("SU(2) / Hopf Algebra Check: inv_err=%.2e, U(1)_fiber_err=%.2e, fp16_rel_err=%.2e [%s]\n",
                    inv_err, hopf_err, half_err,
                    (inv_err < 1e-6f && hopf_err < 1e-6f && half_err < 5e-3f) ? "PASS" : "FAIL");
        if (inv_err >= 1e-6f || hopf_err >= 1e-6f || half_err >= 5e-3f) return EXIT_FAILURE;
    }

    // 2. Query active CUDA device
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (SM %d.%d, %d SMs, L2 %.1f MB, Shared/SM %zu KB)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                prop.sharedMemPerMultiprocessor / 1024ULL);

    // 3. Verify against CPU golden 3-step Kogge-Stone & benchmark FP32 / FP16 for C=8, C=16
    verify_and_benchmark<Quat4f>("HopfRayHolonomy FP32 (Quat4f)", 8,  1e-5f);
    verify_and_benchmark<Quat4h>("HopfRayHolonomy FP16 (Quat4h)", 8,  5e-3f);
    verify_and_benchmark<Quat4f>("HopfRayHolonomy FP32 (Quat4f)", 16, 1e-5f);
    verify_and_benchmark<Quat4h>("HopfRayHolonomy FP16 (Quat4h)", 16, 5e-3f);

    return EXIT_SUCCESS;
}
