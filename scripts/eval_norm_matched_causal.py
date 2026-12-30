"""Rebuttal Exp R4: Norm-Preserving Quadrature Knock-Out Control on Zero-Leakage Val Sets.

Directly answers OpenReview Reviewer #2 [W4]:
When zeroing quadrature coupling Im(W)=0 (which carries ~49-55% of complex attention energy),
does the +0.27 to +0.50 disc MAE collapse come from genuine symplectic phase information loss,
or merely from activation-norm / LayerNorm shock?

Tests TWO exact norm-preserving controls with ZERO retraining:
  1. `knockout_quadrature_im_weight_norm_matched`: zeros Im(W)=0 and rescales each row of Re(W)
     so row-wise L2 energy ||W_i||_2 matches the intact complex row sqrt(||Re(W_i)||_2^2 + ||Im(W_i)||_2^2).
  2. `knockout_quadrature_im_act_norm_matched`: hooks every HermitianCTCAttention block to zero
     the quadrature value transport (wi @ [-vi, vr]) and rescale the remaining real-only output
     m_real = wr @ [vr, vi] per (batch, head, token) so ||m_out||_2 == ||m_intact||_2 to 1e-6!
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import othello_hopf.models.hopf_v5 as hopf_v5_mod
from othello_hopf.data.mmap_dataset import MmapOthelloCollator, MmapOthelloDataset
from othello_hopf.search.fast_hybrid_search import load_model_checkpoint
from eval_stage2_causal_and_bootstrap import (
    collect_per_board_predictions,
    paired_bootstrap_compare,
    patch_ctc_intervention,
    summarize_predictions,
)


@contextlib.contextmanager
def patch_weight_norm_matched_im_knockout() -> Iterator[None]:
    """Zero Im(W) while preserving exact per-row complex L2 energy ||W_row||_2."""
    orig_fn = hopf_v5_mod._fused_hermitian_ctc_weights

    def _wrapped(sr, si, cos_p, sin_p, bias_b, r_mat, d_gamma, lam, eta):
        wr, wi = orig_fn(sr, si, cos_p, sin_p, bias_b, r_mat, d_gamma, lam, eta)
        wr_f, wi_f = wr.float(), wi.float()
        intact_norm = torch.sqrt((wr_f * wr_f + wi_f * wi_f).sum(dim=-1, keepdim=True) + 1e-12)
        real_norm = torch.sqrt((wr_f * wr_f).sum(dim=-1, keepdim=True) + 1e-12)
        wr_scaled = (wr_f * (intact_norm / real_norm)).to(wr.dtype)
        return wr_scaled, torch.zeros_like(wi)

    hopf_v5_mod._fused_hermitian_ctc_weights = _wrapped  # type: ignore[assignment]
    try:
        yield
    finally:
        hopf_v5_mod._fused_hermitian_ctc_weights = orig_fn  # type: ignore[assignment]


@contextlib.contextmanager
def patch_act_norm_matched_im_knockout(model: nn.Module) -> Iterator[None]:
    """Zero quadrature output (wi @ [-vi, vr]) and rescale real output per (B,H,N) to exact ||m_intact||_2."""
    orig_forwards = []
    attn_mods = [m for m in model.modules() if isinstance(m, hopf_v5_mod.HermitianCTCAttention)]

    def _make_fwd(mod: hopf_v5_mod.HermitianCTCAttention):
        def _fwd(z, geom, ring_norm, delta_omega=None, delta_gamma=None):
            B, N, _ = z.shape
            H, d_h, D_c = mod.H, mod.d_h, mod.D_c
            orig_dtype = z.dtype
            work_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype

            w_qkv = torch.cat(
                [torch.cat([mod.qkv_re, -mod.qkv_im], dim=1), torch.cat([mod.qkv_im, mod.qkv_re], dim=1)],
                dim=0,
            )
            qkv = F.linear(z, w_qkv)
            qkv_r, qkv_i = qkv.chunk(2, dim=-1)
            qr, kr, vr = qkv_r.chunk(3, dim=-1)
            qi, ki, vi = qkv_i.chunk(3, dim=-1)

            def _h(t):
                return t.view(B, N, H, d_h).transpose(1, 2)

            qr, qi, kr, ki, vr, vi = _h(qr), _h(qi), _h(kr), _h(ki), _h(vr), _h(vi)
            if delta_omega is not None:
                ang = delta_omega.to(work_dtype).view(B, H, 1, 1) * ring_norm.to(work_dtype)
                c_om = (torch.cos(ang) * mod.scale).to(orig_dtype)
                s_om = (torch.sin(ang) * mod.scale).to(orig_dtype)
                qr, qi = qr * c_om - qi * s_om, qr * s_om + qi * c_om
            else:
                qr, qi = qr * mod.scale, qi * mod.scale

            sr = torch.matmul(torch.cat([qr, qi], dim=-1), torch.cat([kr, ki], dim=-1).transpose(-2, -1)).to(work_dtype)
            si = torch.matmul(torch.cat([qr, -qi], dim=-1), torch.cat([ki, kr], dim=-1).transpose(-2, -1)).to(work_dtype)

            r_mat = geom[0].to(work_dtype).view(1, 1, N, N)
            geo_b = torch.einsum("hk,kij->hij", mod.geo_bias_w.float(), geom).unsqueeze(0)
            gamma_0 = F.softplus(mod.gamma_raw.float()).view(1, H, 1, 1)
            bias_b = (geo_b - gamma_0 * geom[0].view(1, 1, N, N)).to(work_dtype)
            phi = torch.einsum("hk,kij->hij", mod.geo_phase_w.float(), geom[:4]).unsqueeze(0)
            cos_p, sin_p = torch.cos(phi).to(work_dtype), torch.sin(phi).to(work_dtype)
            d_gamma = (
                (0.5 * torch.tanh(delta_gamma.to(work_dtype))).view(B, H, 1, 1)
                if delta_gamma is not None
                else torch.zeros((1, 1, 1, 1), device=z.device, dtype=work_dtype)
            )
            lam = F.softplus(mod.ctc_lambda_raw.to(work_dtype)).unsqueeze(0)
            eta = torch.sigmoid(mod.ctc_eta_logit.to(work_dtype)).unsqueeze(0)
            wr, wi = hopf_v5_mod._fused_hermitian_ctc_weights(sr, si, cos_p, sin_p, bias_b, r_mat, d_gamma, lam, eta)
            wr, wi = wr.to(orig_dtype), wi.to(orig_dtype)

            v_ri = torch.cat([vr, vi], dim=-1)
            v_nivr = torch.cat([-vi, vr], dim=-1)
            m_real = torch.matmul(wr, v_ri)
            m_intact = m_real + torch.matmul(wi, v_nivr)

            # Exact per-(B, H, N) L2 activation-norm preservation!
            n_intact = torch.linalg.vector_norm(m_intact.float(), dim=-1, keepdim=True)
            n_real = torch.linalg.vector_norm(m_real.float(), dim=-1, keepdim=True).clamp_min(1e-6)
            m_ri = (m_real.float() * (n_intact / n_real)).to(orig_dtype)

            mr, mi = m_ri.chunk(2, dim=-1)
            out_r = mr.transpose(1, 2).contiguous().view(B, N, D_c)
            out_i = mi.transpose(1, 2).contiguous().view(B, N, D_c)
            return mod.o_proj(torch.cat([out_r, out_i], dim=-1))

        return _fwd

    for m in attn_mods:
        orig_forwards.append((m, m.forward))
        m.forward = _make_fwd(m)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for m, f in orig_forwards:
            m.forward = f  # type: ignore[method-assign]


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mmap_dir = Path("/workspace/othello/dev/shm/othello_data/tier3_mmap")
    out_p = Path("/workspace/othello/runs/tier3_4xh100_6hr/closing_sweep/rebuttal_norm_matched_causal.json")
    collator = MmapOthelloCollator(augment_d4=False)

    xl_model, _ = load_model_checkpoint("/workspace/othello/runs/tier3_4xh100_6hr/phase3_rl_flywheel/champion_best.pt", device=device)
    hv_model, _ = load_model_checkpoint("/workspace/othello/runs/stage2_egaroucid_scale/checkpoints/hopf_v5_heavy_ema_best.pt", device=device)

    all_out = {}
    for tag, bin_name in [("val_l17_59k", "val_l17.bin"), ("val_l11_50k", "val_l11.bin")]:
        ds = MmapOthelloDataset(mmap_dir / bin_name)
        loader = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=0, collate_fn=collator)
        all_out[tag] = {}
        print(f"\n=== NORM-MATCHED QUADRATURE CONTROL ON {tag} (N={len(ds)}) ===", flush=True)
        for mlabel, mdl in [("hopf_v5_xl_rl", xl_model), ("hopf_v5_heavy", hv_model)]:
            res = {}
            pr_intact = collect_per_board_predictions(mdl, loader, device=device, use_amp=True)
            res["intact"] = summarize_predictions(pr_intact)

            with patch_ctc_intervention(mdl, mode="knockout_quadrature_im"):
                pr_raw = collect_per_board_predictions(mdl, loader, device=device, use_amp=True)
            res["raw_im_zero"] = {
                **summarize_predictions(pr_raw),
                "boot_mae": paired_bootstrap_compare(pr_raw["abs_err"], pr_intact["abs_err"], num_resamples=4000, seed=11, lower_is_better=True),
            }

            with patch_weight_norm_matched_im_knockout():
                pr_wn = collect_per_board_predictions(mdl, loader, device=device, use_amp=True)
            res["weight_norm_matched_im_zero"] = {
                **summarize_predictions(pr_wn),
                "boot_mae": paired_bootstrap_compare(pr_wn["abs_err"], pr_intact["abs_err"], num_resamples=4000, seed=12, lower_is_better=True),
            }

            with patch_act_norm_matched_im_knockout(mdl):
                pr_an = collect_per_board_predictions(mdl, loader, device=device, use_amp=True)
            res["act_norm_matched_im_zero"] = {
                **summarize_predictions(pr_an),
                "boot_mae": paired_bootstrap_compare(pr_an["abs_err"], pr_intact["abs_err"], num_resamples=4000, seed=13, lower_is_better=True),
            }
            if pr_intact["pol_valid"].any():
                pv = pr_intact["pol_valid"]
                for k, pr_k in [("raw_im_zero", pr_raw), ("weight_norm_matched_im_zero", pr_wn), ("act_norm_matched_im_zero", pr_an)]:
                    res[k]["boot_pol"] = paired_bootstrap_compare(
                        pr_k["pol_ok"][pv] * 100.0, pr_intact["pol_ok"][pv] * 100.0, num_resamples=4000, seed=14, lower_is_better=False
                    )

            all_out[tag][mlabel] = res
            for k in ("intact", "raw_im_zero", "weight_norm_matched_im_zero", "act_norm_matched_im_zero"):
                s = res[k]
                print(
                    f"  [{mlabel:14s} {k:28s}] MAE={s['mae_overall']:.4f} | WDL={s['wdl_acc_pct']:.2f}% | Pol1={s['policy_top1_pct']:.2f}%",
                    flush=True,
                )

    out_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"[Norm-Matched Causal Audit DONE in {time.perf_counter()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
