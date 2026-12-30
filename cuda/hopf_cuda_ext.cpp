// ============================================================================
// PyTorch C++/CUDA Extension (`PYBIND11_MODULE`) for Fused 64-Thread Stage
// ============================================================================
//
// JIT usage on Linux / Google Colab (L4 / A100 / H100):
//   from torch.utils.cpp_extension import load
//   ext = load(
//       name="hopf_cuda_ext",
//       sources=["cuda/hopf_cuda_ext.cpp", "cuda/hopf_fused_stage.cu"],
//       extra_cflags=["-O3", "-std=c++20"],
//       extra_cuda_cflags=["-O3", "-std=c++20", "--use_fast_math"],
//       verbose=True,
//   )
//   psi_next, v_curv, wilson, skyrm = ext.fused_keldysh_stage_forward(...)
// ============================================================================

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <tuple>

namespace othello_hopf {

struct HopfStageWeightsFP32 {
    int C;
    int F_in;
    int H_stage;
    int H_link;

    const float* ray_card_w;
    const float* ray_card_b;
    const float* ray_diag_w;
    const float* ray_diag_b;

    const float* ring_w;
    const float* ring_b;
    const float* inflow_wc;
    const float* inflow_wk;
    const float* inflow_wd;

    const float* link_w1;
    const float* link_b1;
    const float* link_w2;

    const float* mix_w1;
    const float* mix_b1;
    const float* mix_wc;
    const float* mix_wk;
    const float* mix_wd;
    const float* mix_w2;
    const float* mix_b2;
};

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
    cudaStream_t stream);

} // namespace othello_hopf

static inline torch::Tensor ensure_cuda_fp32_contig(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor.");
    return t.to(torch::kFloat32).contiguous();
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_keldysh_stage_forward(
    torch::Tensor psi,
    torch::Tensor x_board,
    torch::Tensor stiffness_mask,
    torch::Tensor ray_card_w,
    torch::Tensor ray_card_b,
    torch::Tensor ray_diag_w,
    torch::Tensor ray_diag_b,
    torch::Tensor ring_w,
    torch::Tensor ring_b,
    torch::Tensor inflow_wc,
    torch::Tensor inflow_wk,
    torch::Tensor inflow_wd,
    torch::Tensor link_w1,
    torch::Tensor link_b1,
    torch::Tensor link_w2,
    torch::Tensor mix_w1,
    torch::Tensor mix_b1,
    torch::Tensor mix_wc,
    torch::Tensor mix_wk,
    torch::Tensor mix_wd,
    torch::Tensor mix_w2,
    torch::Tensor mix_b2)
{
    const auto orig_dtype = psi.scalar_type();
    const c10::cuda::CUDAGuard device_guard(psi.device());

    TORCH_CHECK(psi.dim() == 5 && psi.size(2) == 8 && psi.size(3) == 8 && psi.size(4) == 4,
                "psi must have shape [B, C, 8, 8, 4], got ", psi.sizes());
    TORCH_CHECK(x_board.dim() == 4 && x_board.size(2) == 8 && x_board.size(3) == 8,
                "x_board must have shape [B, F, 8, 8], got ", x_board.sizes());

    const int64_t B       = psi.size(0);
    const int64_t C       = psi.size(1);
    const int64_t F_in    = x_board.size(1);
    const int64_t H_stage = mix_w1.size(0);
    const int64_t H_link  = link_w1.size(0);

    TORCH_CHECK(x_board.size(0) == B, "Batch size mismatch between psi and x_board.");
    TORCH_CHECK(stiffness_mask.numel() == B * 64,
                "stiffness_mask must have B*64 elements ([B, 1, 8, 8, 1]), got ", stiffness_mask.sizes());
    TORCH_CHECK(C >= 1 && C <= 16 && F_in >= 1 && F_in <= 16 &&
                H_stage >= 1 && H_stage <= 64 && H_link >= 1 && H_link <= 48,
                "Unsupported dimensions (C=", C, ", F=", F_in, ", H=", H_stage, ", H_link=", H_link,
                "); max supported: C<=16, F<=16, H<=64, H_link<=48.");

    auto psi_f   = ensure_cuda_fp32_contig(psi, "psi");
    auto xb_f    = ensure_cuda_fp32_contig(x_board, "x_board");
    auto stiff_f = ensure_cuda_fp32_contig(stiffness_mask, "stiffness_mask");

    auto rc_w = ensure_cuda_fp32_contig(ray_card_w, "ray_card_w");
    auto rc_b = ensure_cuda_fp32_contig(ray_card_b, "ray_card_b");
    auto rd_w = ensure_cuda_fp32_contig(ray_diag_w, "ray_diag_w");
    auto rd_b = ensure_cuda_fp32_contig(ray_diag_b, "ray_diag_b");

    auto rg_w = ensure_cuda_fp32_contig(ring_w, "ring_w");
    auto rg_b = ensure_cuda_fp32_contig(ring_b, "ring_b");
    auto iw_c = ensure_cuda_fp32_contig(inflow_wc, "inflow_wc");
    auto iw_k = ensure_cuda_fp32_contig(inflow_wk, "inflow_wk");
    auto iw_d = ensure_cuda_fp32_contig(inflow_wd, "inflow_wd");

    auto lk_w1 = ensure_cuda_fp32_contig(link_w1, "link_w1");
    auto lk_b1 = ensure_cuda_fp32_contig(link_b1, "link_b1");
    auto lk_w2 = ensure_cuda_fp32_contig(link_w2, "link_w2");

    auto mx_w1 = ensure_cuda_fp32_contig(mix_w1, "mix_w1");
    auto mx_b1 = ensure_cuda_fp32_contig(mix_b1, "mix_b1");
    auto mx_wc = ensure_cuda_fp32_contig(mix_wc, "mix_wc");
    auto mx_wk = ensure_cuda_fp32_contig(mix_wk, "mix_wk");
    auto mx_wd = ensure_cuda_fp32_contig(mix_wd, "mix_wd");
    auto mx_w2 = ensure_cuda_fp32_contig(mix_w2, "mix_w2");
    auto mx_b2 = ensure_cuda_fp32_contig(mix_b2, "mix_b2");

    const auto opts_f32 = psi_f.options();
    auto psi_out     = torch::empty({B, C, 8, 8, 4}, opts_f32);
    auto vertex_curv = torch::empty({B, 3 * C, 8, 8}, opts_f32);
    auto wilson      = torch::empty({B, C, 7, 7}, opts_f32);
    auto skyrmion    = torch::empty({B, C, 7, 7}, opts_f32);

    othello_hopf::HopfStageWeightsFP32 W{};
    W.C          = static_cast<int>(C);
    W.F_in       = static_cast<int>(F_in);
    W.H_stage    = static_cast<int>(H_stage);
    W.H_link     = static_cast<int>(H_link);
    W.ray_card_w = rc_w.data_ptr<float>();
    W.ray_card_b = rc_b.data_ptr<float>();
    W.ray_diag_w = rd_w.data_ptr<float>();
    W.ray_diag_b = rd_b.data_ptr<float>();
    W.ring_w     = rg_w.data_ptr<float>();
    W.ring_b     = rg_b.data_ptr<float>();
    W.inflow_wc  = iw_c.data_ptr<float>();
    W.inflow_wk  = iw_k.data_ptr<float>();
    W.inflow_wd  = iw_d.data_ptr<float>();
    W.link_w1    = lk_w1.data_ptr<float>();
    W.link_b1    = lk_b1.data_ptr<float>();
    W.link_w2    = lk_w2.data_ptr<float>();
    W.mix_w1     = mx_w1.data_ptr<float>();
    W.mix_b1     = mx_b1.data_ptr<float>();
    W.mix_wc     = mx_wc.data_ptr<float>();
    W.mix_wk     = mx_wk.data_ptr<float>();
    W.mix_wd     = mx_wd.data_ptr<float>();
    W.mix_w2     = mx_w2.data_ptr<float>();
    W.mix_b2     = mx_b2.data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const cudaError_t err = othello_hopf::launch_hopf_fused_stage_fp32(
        psi_f.data_ptr<float>(),
        xb_f.data_ptr<float>(),
        stiff_f.data_ptr<float>(),
        W,
        psi_out.data_ptr<float>(),
        vertex_curv.data_ptr<float>(),
        wilson.data_ptr<float>(),
        skyrmion.data_ptr<float>(),
        static_cast<int>(B),
        stream);
    TORCH_CHECK(err == cudaSuccess, "hopf_fused_stage_kernel failed: ", cudaGetErrorString(err));

    if (orig_dtype != torch::kFloat32) {
        return std::make_tuple(
            psi_out.to(orig_dtype),
            vertex_curv.to(orig_dtype),
            wilson.to(orig_dtype),
            skyrmion.to(orig_dtype));
    }
    return std::make_tuple(psi_out, vertex_curv, wilson, skyrmion);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fused 64-thread (2-warp) per-board CUDA kernel for Othello-Hopf KeldyshGaugeStage";
    m.def(
        "fused_keldysh_stage_forward",
        &fused_keldysh_stage_forward,
        "Run fused RayHolonomy + ChiralPerimeterInflow + PlaquetteTwist + KeldyshMix + SU(2) rotor update");
}
