"""Task-A inductive adapter and native Masked MSE loss for `E0: Natterer-2025` (`05` §4.3).

Wraps the official PyTorch Geometric `PointNetTransfGAT` architecture from
`scripts/gnn/models/point_net_transf_gat.py` (commit `51ad125acd6f4c18d0193a2191c60f1b8a489d03`)
with zero modification to its layer widths or initialization:
- `PointNetConv #1` (`pos1` start coordinates): `local=[in_channels+2 -> 256]`, `global=[256 -> 512 -> 512]`
- `PointNetConv #2` (`pos2` end coordinates): `local=[512+2 -> 256]`, `global=[256 -> 512 -> 128]`
- `TransformerConv(128, 64, heads=4)` (`256`-d) -> `ReLU` -> `Dropout(0.3)`
- `TransformerConv(256, 128, heads=4)` (`512`-d) -> `ReLU` -> `Dropout(0.3)`
- `GATConv(512, 64, heads=1)` -> **`64`-dim** dual line-graph road representation `h_i^(s)`
- Target-day `64`-dim conditioning `dow_emb(7, 64) + horizon_emb(max_K, 64) + stage_age_emb(max_K, 64) + shock_emb(2, 64)`
- Minimal readout head `Linear(64, 128) -> ReLU -> Linear(128, 192)` producing `(96, 2)` curves with
  §1.1 Defense A physical zeroing (`(-norm_mean) / norm_std`) on full-closure link-days (`V_closed`).
- Native training objective (`run_models.py` `--loss_fct mse --use_weighted_loss False`):
  single-branch **Masked MSE** over `post_mask`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.ml_surrogates_for_agent_based_transport_models.scripts.gnn.models.point_net_transf_gat import (
    PointNetTransfGAT,
)

AM_PEAK_SLOTS_E0: Tuple[int, int] = (28, 38)
PM_PEAK_SLOTS_E0: Tuple[int, int] = (68, 78)
STATIC_FEAT_DIM_E0: int = 21
MAX_HORIZON_E0_DEFAULT: int = 64
E0_NATIVE_EMBED_DIM: int = 64


def _compute_stage_age_e0(stage_for_day: torch.Tensor) -> torch.Tensor:
    """Derive runtime per-day stage age `tau_{b, d}` (`0` on `d = 0` and on genuine stage changes)."""
    bsz, k_days = int(stage_for_day.shape[0]), int(stage_for_day.shape[1])
    dev = stage_for_day.device
    tau = torch.zeros((bsz, k_days), device=dev, dtype=torch.long)
    if k_days <= 1:
        return tau
    changed = stage_for_day[:, 1:] != stage_for_day[:, :-1]
    for d in range(1, k_days):
        tau[:, d] = torch.where(changed[:, d - 1], torch.zeros_like(tau[:, d - 1]), tau[:, d - 1] + 1)
    return tau


def _estimate_spatial_sigma_m(g0: Mapping[str, torch.Tensor]) -> float:
    """Recover `G^(0)` isotropic coordinate scale `sigma_xy` (meters) from `p_tilde` and turn geometry."""
    xs = g0["x_static"].detach().float()
    ei = g0["forward_edge_index"].detach().long()
    if xs.shape[0] == 0 or ei.numel() == 0:
        return 1000.0
    src = ei[0]
    dst = ei[1]
    valid = (src >= 0) & (src < xs.shape[0]) & (dst >= 0) & (dst < xs.shape[0]) & (src != dst)
    if not bool(valid.any()):
        return 1000.0
    src = src[valid]
    dst = dst[valid]

    len_m = torch.expm1(xs[:, 0] * 10.0).clamp(min=0.0)
    dir_xy = torch.stack([xs[:, 6], xs[:, 5]], dim=-1)  # [cos(theta), sin(theta)]
    p_mid = xs[:, 7:9]

    dp_tilde = torch.linalg.vector_norm(p_mid[dst] - p_mid[src], ord=2, dim=-1)
    dp_phys = torch.linalg.vector_norm(
        0.5 * (len_m[src].unsqueeze(-1) * dir_xy[src] + len_m[dst].unsqueeze(-1) * dir_xy[dst]),
        ord=2,
        dim=-1,
    )
    good = (dp_tilde > 1e-4) & (dp_phys > 1.0)
    if not bool(good.any()):
        return 1000.0
    ratios = dp_phys[good] / dp_tilde[good]
    sigma = float(torch.median(ratios).item())
    if not math.isfinite(sigma) or sigma < 100.0:
        return 1000.0
    return sigma


def reconstruct_segment_endpoints_pos1_pos2(
    xs: torch.Tensor,
    *,
    sigma_xy_m: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct normalized road start `pos1: (N, 2)` and end `pos2: (N, 2)` from `x_static` (`05` §4.3.1)."""
    p_mid = xs[:, 7:9]
    dir_xy = torch.stack([xs[:, 6], xs[:, 5]], dim=-1)  # [cos(theta), sin(theta)]
    len_m = torch.expm1(xs[:, 0].float() * 10.0).clamp(min=0.0).to(dtype=xs.dtype)
    half_norm = (0.5 * len_m / max(float(sigma_xy_m), 100.0)).unsqueeze(-1)
    offset = half_norm * dir_xy
    return p_mid - offset, p_mid + offset


class E0MaskedMSELoss(nn.Module):
    """Official native single-branch Masked MSE training loss for `E0: Natterer-2025` (`05` §4.3.1(4))."""

    def forward(
        self,
        model_out: Mapping[str, Any],
        batch: Mapping[str, Any],
    ) -> Dict[str, torch.Tensor]:
        y_hat: torch.Tensor = model_out["y_hat_norm"]
        target: torch.Tensor = batch["post_target_norm"]
        mask: torch.Tensor = batch["post_mask"]

        m_bool = mask > 0.5
        m_eff = torch.where(m_bool, mask, torch.zeros_like(mask))
        sq_err = torch.where(m_bool, (y_hat - target) ** 2, torch.zeros_like(y_hat))
        denom = m_eff.sum()
        zero = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
        mse = (sq_err * m_eff).sum() / denom if float(denom.detach().item()) > 0.0 else zero
        return {
            "loss": mse,
            "l_mse": mse.detach(),
            "l_traj": mse.detach(),
        }


class Natterer2025TaskAModel(nn.Module):
    """Official PyG `PointNetTransfGAT` (`E0: Natterer-2025`) adapted minimally to Task-A (`05` §4.3)."""

    PRE_STAT_DIM: int = 24  # 2 day-types x (5 stats x 2 channels + 2 dual-channel valid_fracs, `I-02`)
    STATIC_PARITY_DIM: int = 2 * STATIC_FEAT_DIM_E0 + 2  # 44: [x_static(21), dx_base(21), has_hist(1), has_sensor(1)]

    def __init__(
        self,
        *,
        static_in_dim: int = STATIC_FEAT_DIM_E0,
        max_horizon: int = MAX_HORIZON_E0_DEFAULT,
        slots_per_day: int = 96,
        num_channels: int = 2,
        dropout: float = 0.3,
        # Ignored legacy kwargs accepted for seamless drop-in compatibility with existing tests:
        d_model: int = E0_NATIVE_EMBED_DIM,
        edge_dim: int = 4,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        del d_model, edge_dim, num_heads  # Native official widths `[256]->[512]->[128,256,512]->64` are strictly locked!
        self.static_in_dim = int(static_in_dim)
        self.d_model = E0_NATIVE_EMBED_DIM  # 64 (official PointNetTransfGAT GATConv output dim)
        self.max_horizon = int(max_horizon)
        self.slots_per_day = int(slots_per_day)
        self.num_channels = int(num_channels)
        self.dropout_p = float(dropout)

        self.in_channels = self.PRE_STAT_DIM + (2 * self.static_in_dim + 2)  # 24 + 44 = 68

        # 100% unmodified official PyG `PointNetTransfGAT` architecture (`point_net_transf_gat.py`).
        self.backbone = PointNetTransfGAT(
            in_channels=self.in_channels,
            out_channels=0,
            point_net_conv_layer_structure_local_mlp=[256],
            point_net_conv_layer_structure_global_mlp=[512],
            gat_conv_layer_structure=[128, 256, 512],
            dropout=self.dropout_p,
            use_dropout=(self.dropout_p > 0.0),
            predict_mode_stats=False,
            log_to_wandb=False,
        )

        # `64`-dim target-day conditioners + minimal `Linear(64, 128) -> ReLU -> Linear(128, 192)` readout (`05` §4.3.1(5)).
        self.dow_emb = nn.Embedding(7, E0_NATIVE_EMBED_DIM)
        self.horizon_emb = nn.Embedding(self.max_horizon, E0_NATIVE_EMBED_DIM)
        self.stage_age_emb = nn.Embedding(self.max_horizon, E0_NATIVE_EMBED_DIM)
        self.shock_emb = nn.Embedding(2, E0_NATIVE_EMBED_DIM)
        for emb in (self.dow_emb, self.horizon_emb, self.stage_age_emb, self.shock_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)

        self.readout_head = nn.Sequential(
            nn.Linear(E0_NATIVE_EMBED_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, self.slots_per_day * self.num_channels),
        )
        nn.init.xavier_normal_(self.readout_head[0].weight)
        nn.init.zeros_(self.readout_head[0].bias)
        nn.init.xavier_normal_(self.readout_head[2].weight)
        nn.init.zeros_(self.readout_head[2].bias)

        # Zero-init 1D diurnal waveform adapter + 4 locked city scalars unlocked strictly during `Adapt-Pre` (`01` 1-C).
        self.time_smooth = nn.Conv1d(
            in_channels=self.num_channels,
            out_channels=self.num_channels,
            kernel_size=3,
            padding=1,
        )
        nn.init.zeros_(self.time_smooth.weight)
        nn.init.zeros_(self.time_smooth.bias)

        init_raw_gain = math.log(math.expm1(1.0))
        self.city_scale_raw_gain = nn.Parameter(
            torch.full((self.num_channels,), init_raw_gain, dtype=torch.float32),
            requires_grad=False,
        )
        self.city_scale_bias = nn.Parameter(
            torch.zeros((self.num_channels,), dtype=torch.float32),
            requires_grad=False,
        )

    def configure_train_freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
        self.city_scale_raw_gain.requires_grad = False
        self.city_scale_bias.requires_grad = False

    def configure_adapt_pre_freeze(self, scope: str = "standard") -> Dict[str, int]:
        """Symmetric `Adapt-Pre` freeze boundary for `E0`: locks GNN & readout, adapts waveform + 4 city scalars."""
        del scope
        for p in self.parameters():
            p.requires_grad = False

        for _, p in self.named_adapt_pre_trainable_parameters():
            p.requires_grad = True

        for mod in (
            self.backbone,
            self.horizon_emb,
            self.stage_age_emb,
            self.shock_emb,
            self.readout_head,
        ):
            for p in mod.parameters():
                assert not p.requires_grad

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "frozen": total - trainable, "total": total}

    def named_adapt_pre_trainable_parameters(
        self, scope: str = "standard"
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        del scope
        for name, p in self.dow_emb.named_parameters():
            yield f"dow_emb.{name}", p
        for name, p in self.time_smooth.named_parameters():
            yield f"time_smooth.{name}", p
        yield "city_scale_raw_gain", self.city_scale_raw_gain
        yield "city_scale_bias", self.city_scale_bias

    @staticmethod
    def _summarize_pre_profile(prof: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute masked `(N0, 12)` summary stats `(mean, std, max, am_mean, pm_mean, valid_frac) x 2`."""
        m_bool = mask > 0.5
        m_f = torch.where(m_bool, mask, torch.zeros_like(mask))
        safe_prof = torch.where(m_bool, prof, torch.zeros_like(prof))
        cnt = m_f.sum(dim=0)
        has_v = cnt > 0.0
        mean = torch.where(has_v, safe_prof.sum(dim=0) / cnt.clamp(min=1.0), torch.zeros_like(cnt))
        var = torch.where(
            has_v,
            (((safe_prof - mean.unsqueeze(0)) ** 2) * m_f).sum(dim=0) / cnt.clamp(min=1.0),
            torch.zeros_like(cnt),
        )
        std = torch.sqrt(var.clamp(min=0.0) + 1e-6) * has_v.to(dtype=prof.dtype)

        masked_for_max = torch.where(m_bool, safe_prof, torch.full_like(safe_prof, -1e4))
        mx = torch.where(has_v, masked_for_max.max(dim=0).values, torch.zeros_like(cnt))

        am_s, am_e = AM_PEAK_SLOTS_E0
        pm_s, pm_e = PM_PEAK_SLOTS_E0
        am_cnt = m_f[am_s:am_e].sum(dim=0)
        am_mean = torch.where(
            am_cnt > 0.0,
            (safe_prof[am_s:am_e] * m_f[am_s:am_e]).sum(dim=0) / am_cnt.clamp(min=1.0),
            mean,
        )
        pm_cnt = m_f[pm_s:pm_e].sum(dim=0)
        pm_mean = torch.where(
            pm_cnt > 0.0,
            (safe_prof[pm_s:pm_e] * m_f[pm_s:pm_e]).sum(dim=0) / pm_cnt.clamp(min=1.0),
            mean,
        )
        valid_frac = m_f.mean(dim=0)
        return torch.cat([mean, std, mx, am_mean, pm_mean, valid_frac], dim=-1)

    def _encode_stage_graphs(
        self,
        graphs_d: Sequence[Mapping[str, torch.Tensor]],
        g0_list: Sequence[Mapping[str, torch.Tensor]],
        pre_stats_list: Sequence[torch.Tensor],
        g0_has_sensor: torch.Tensor,
        sigma_list: Sequence[float],
        nk_pad: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = pre_stats_list[0].device
        dt = pre_stats_list[0].dtype
        bsz = len(graphs_d)

        node_counts: List[int] = []
        edge_chunks: List[torch.Tensor] = []
        feat_chunks: List[torch.Tensor] = []
        pos1_chunks: List[torch.Tensor] = []
        pos2_chunks: List[torch.Tensor] = []
        offset = 0

        for b, gk in enumerate(graphs_d):
            xs = gk["x_static"].to(device=dev, dtype=torch.float32)
            n_b = int(xs.shape[0])
            node_counts.append(n_b)

            xs_0 = g0_list[b]["x_static"].to(device=dev, dtype=torch.float32)
            n0_b = int(xs_0.shape[0])
            has_hist = gk["has_pre_history"].to(device=dev, dtype=torch.float32)
            pre_idx = gk["pre_road_idx"].to(device=dev, dtype=torch.long)

            exist_bool = (has_hist > 0.5) & (pre_idx >= 0) & (pre_idx < n0_b)
            safe_g0 = pre_idx.clamp(min=0, max=max(n0_b - 1, 0))
            sens_bool = exist_bool & g0_has_sensor[b, safe_g0]
            has_sens_f = sens_bool.to(dtype=torch.float32)

            dx_base = torch.where(
                exist_bool.unsqueeze(-1),
                xs - xs_0[safe_g0],
                torch.zeros_like(xs),
            )
            mapped_stats = torch.zeros((n_b, self.PRE_STAT_DIM), device=dev, dtype=torch.float32)
            if bool(sens_bool.any()):
                mapped_stats[sens_bool] = pre_stats_list[b][safe_g0[sens_bool]].float()

            feat_b = torch.cat(
                [
                    mapped_stats,
                    xs,
                    dx_base,
                    has_hist.unsqueeze(-1),
                    has_sens_f.unsqueeze(-1),
                ],
                dim=-1,
            )  # (N_k, 68)
            p1_b, p2_b = reconstruct_segment_endpoints_pos1_pos2(xs, sigma_xy_m=sigma_list[b])
            feat_chunks.append(feat_b)
            pos1_chunks.append(p1_b)
            pos2_chunks.append(p2_b)

            ei = gk["bidir_edge_index"].to(device=dev, dtype=torch.long)
            if ei.numel() > 0:
                edge_chunks.append(ei + offset)
            offset += n_b

        cat_x = torch.cat(feat_chunks, dim=0)
        cat_p1 = torch.cat(pos1_chunks, dim=0)
        cat_p2 = torch.cat(pos2_chunks, dim=0)
        if edge_chunks:
            cat_ei = torch.cat(edge_chunks, dim=1)
        else:
            cat_ei = torch.zeros((2, 0), device=dev, dtype=torch.long)

        # PyG PointNetConv / TransformerConv / GATConv operate in float32 cleanly under AMP.
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_cat = self.backbone.encode_nodes(cat_x, cat_p1, cat_p2, cat_ei)  # (sum N_k, 64)

        h_pad = torch.zeros((bsz, nk_pad, E0_NATIVE_EMBED_DIM), device=dev, dtype=dt)
        valid_mask = torch.zeros((bsz, nk_pad), device=dev, dtype=torch.bool)
        for b, chunk in enumerate(torch.split(h_cat.to(dtype=dt), node_counts, dim=0)):
            n_b = node_counts[b]
            h_pad[b, :n_b, :] = chunk
            valid_mask[b, :n_b] = True
        return h_pad, valid_mask

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        cache_stage_graphs: bool = True,
    ) -> Dict[str, torch.Tensor]:
        pre_wd_norm = batch["pre_wd_norm"]
        pre_wd_mask = batch["pre_wd_mask"]
        pre_we_norm = batch["pre_we_norm"]
        pre_we_mask = batch["pre_we_mask"]
        m_full = batch["m_full"]
        g0_list = batch["g0_list"]
        stage_graphs_list = batch["stage_graphs_list"]
        stage_for_day = batch["stage_for_day"]
        is_step_shock = batch["is_step_shock"]
        post_dow = batch["post_dow"]

        bsz, k_days = int(stage_for_day.shape[0]), int(stage_for_day.shape[1])
        n0_pad = int(batch["x_full_norm"].shape[2])
        nmax_pad = int(batch["num_roads_max"].max().item())
        dev = pre_wd_norm.device
        dt = pre_wd_norm.dtype

        raw_g0_mask = batch.get("g0_node_mask")
        if raw_g0_mask is not None:
            g0_node_mask = raw_g0_mask.to(device=dev, dtype=torch.bool)
        else:
            g0_node_mask = torch.zeros((bsz, n0_pad), device=dev, dtype=torch.bool)
            for b, g0_b in enumerate(g0_list):
                g0_node_mask[b, : int(g0_b["x_static"].shape[0])] = True
        g0_has_sensor = g0_node_mask & (m_full.sum(dim=(1, 3)) > 0.0)

        pre_stats_list: List[torch.Tensor] = []
        sigma_list: List[float] = []
        for b in range(bsz):
            n0 = int(g0_list[b]["x_static"].shape[0])
            s_wd = self._summarize_pre_profile(pre_wd_norm[b, :, :n0, :], pre_wd_mask[b, :, :n0, :])
            s_we = self._summarize_pre_profile(pre_we_norm[b, :, :n0, :], pre_we_mask[b, :, :n0, :])
            sens_b = g0_has_sensor[b, :n0].unsqueeze(-1).to(dtype=s_wd.dtype)
            pre_stats_list.append(torch.cat([s_wd, s_we], dim=-1) * sens_b)
            sigma_list.append(_estimate_spatial_sigma_m(g0_list[b]))

        stage_age = _compute_stage_age_e0(stage_for_day)
        stage_cpu = stage_for_day.detach().cpu().tolist()
        stage_cache: Dict[Tuple[int, ...], Tuple[torch.Tensor, torch.Tensor]] = {}
        y_steps: List[torch.Tensor] = []

        g_city = F.softplus(self.city_scale_raw_gain).view(1, 1, 1, self.num_channels).to(
            device=dev, dtype=dt
        )
        b_city = self.city_scale_bias.view(1, 1, 1, self.num_channels).to(device=dev, dtype=dt)
        norm_mean_f = batch["norm_mean"].to(device=dev, dtype=torch.float32)
        norm_std_f = batch["norm_std"].to(device=dev, dtype=torch.float32).clamp(min=1e-6)
        zero_norm = ((-norm_mean_f) / norm_std_f).to(dtype=dt).view(bsz, 1, 1, self.num_channels)

        for d in range(k_days):
            stage_key = tuple(int(stage_cpu[b][d]) for b in range(bsz))
            if cache_stage_graphs and stage_key in stage_cache:
                h_graph, valid_mask = stage_cache[stage_key]
            else:
                graphs_d = [stage_graphs_list[b][stage_key[b]] for b in range(bsz)]
                h_graph, valid_mask = self._encode_stage_graphs(
                    graphs_d,
                    g0_list,
                    pre_stats_list,
                    g0_has_sensor,
                    sigma_list,
                    nk_pad=nmax_pad,
                )
                if cache_stage_graphs:
                    stage_cache[stage_key] = (h_graph, valid_mask)

            dow_d = post_dow[:, d].to(device=dev, dtype=torch.long) % 7
            h_idx = torch.full((bsz,), min(d, self.max_horizon - 1), device=dev, dtype=torch.long)
            tau_d = stage_age[:, d].clamp(min=0, max=self.max_horizon - 1)
            sh_d = is_step_shock[:, d].to(device=dev, dtype=torch.long).clamp(0, 1)

            e_day = (
                self.dow_emb(dow_d)
                + self.horizon_emb(h_idx)
                + self.stage_age_emb(tau_d)
                + self.shock_emb(sh_d)
            ).to(dtype=dt).unsqueeze(1)
            h_d = h_graph + e_day

            raw_curve = self.readout_head(h_d).view(
                bsz, nmax_pad, self.slots_per_day, self.num_channels
            )
            flat = raw_curve.reshape(
                bsz * nmax_pad, self.slots_per_day, self.num_channels
            ).transpose(1, 2)
            smooth = (flat + self.time_smooth(flat)).transpose(1, 2).view(
                bsz, nmax_pad, self.slots_per_day, self.num_channels
            )
            y_d = smooth.permute(0, 2, 1, 3).contiguous()
            # Apply city affine calibration strictly BEFORE `valid_mask` so padded slots stay exact 0.0 (`I-12A`).
            y_d = (g_city * y_d + b_city) * valid_mask.unsqueeze(1).unsqueeze(-1).to(dtype=dt)

            # `05` §1.1 Defense A: enforce physical 0.0 (`(-norm_mean) / norm_std`) on `V_closed`.
            if "post_closed_road_mask" in batch:
                closed_d = batch["post_closed_road_mask"][:, d].to(device=dev, dtype=torch.bool)
            else:
                closed_d = torch.zeros((bsz, nmax_pad), device=dev, dtype=torch.bool)
                for b_i in range(bsz):
                    gk_bi = stage_graphs_list[b_i][stage_key[b_i]]
                    n_bi = int(gk_bi["x_static"].shape[0])
                    if "is_closed_road" in gk_bi:
                        closed_d[b_i, :n_bi] = gk_bi["is_closed_road"].to(device=dev) >= 0.5
                    else:
                        closed_d[b_i, :n_bi] = gk_bi["x_static"][:, 1].to(device=dev) <= 1e-6
            if bool(closed_d.any()):
                y_d = torch.where(closed_d.unsqueeze(1).unsqueeze(-1), zero_norm.expand_as(y_d), y_d)
            y_steps.append(y_d)

        y_hat = torch.stack(y_steps, dim=1)
        return {
            "y_hat_norm": y_hat,
            "y_basis_norm": y_hat,
            "gated_res": torch.zeros_like(y_hat),
            "s_k": torch.ones((bsz, k_days, nmax_pad), device=dev, dtype=dt),
        }


AdaptedNattererSurrogate = Natterer2025TaskAModel
