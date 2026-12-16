"""Experiment #5 Extension: Sequential Unidirectional & Bidirectional LSTM Sweep.

Tests 12 models sequentially (2 directions x 2 retained losses x 3 param configs)
under the exact same leak-free prompt_id-grouped split of aggregated_train.csv and
Experiment #4 survivor defaults:

  Architecture:
    nn.Embedding(151665, 768)
      -> ResidualLSTMBlock: x + out_proj( (Bi)LSTM( in_proj(x) ) )   [masked to 0 on pad]
      -> Masked Mean Pooling
      -> L2 Normalization

  Directions (2):
    - lstm   : Unidirectional LSTM (bidirectional=False)
    - bilstm : Bidirectional LSTM  (bidirectional=True)

  Parameter Configs per Direction (3):
    1. small_bn128_1L : Linear(768->128) -> 1L (Bi)LSTM(128, 128) -> Linear(128*D->768)
                        dropout=0.0, emb_lr=1e-2, lstm_lr=1e-3
    2. med_bn256_1L   : Linear(768->256) -> 1L (Bi)LSTM(256, 256) -> Linear(256*D->768)
                        dropout=0.1, emb_lr=1e-2, lstm_lr=1e-3
    3. deep_bn128_2L  : Linear(768->128) -> 2L (Bi)LSTM(128, 128) -> Linear(128*D->768)
                        dropout=0.1, emb_lr=1e-2, lstm_lr=5e-4

  Retained Losses (2):
    - cosface        : learnable (18 x 768) prototype head W (discarded at eval), s=20.0, m=0.2
    - etf_dr_cosface : frozen QR Simplex ETF M (768 x 18), s=20.0, m=0.2, dr=5.0

Speed Optimizations:
  1. Exact 11x faster BiLSTM on Apple MPS: instead of pack_padded_sequence (which breaks
     MPSGraph fused LSTM kernels: ~521 ms/mb), reverses ONLY real tokens [0..L_i-1] via an
     involution gather index so both forward and backward passes run fused unidirectional
     MPS LSTM kernels (~47 ms/mb) with exact 100% batch-padding invariance (<3e-7 diff).
  2. Fixed-shape bucketing on MPS (8 fixed (B, L) buckets) prevents MPSGraph shape-cache
     memory leaks while keeping padded tokens <= max_tokens_per_microbatch.
  3. Zero-copy padding (index 0 + immediate mask zeroing) + automatic MPS allocator flush.
  4. Passage cache loaded once across all 12 sequential runs; --skip-existing enabled by default.

Outputs:
  - models/experiment_5/<run_stem>_embedder.pt
  - models/experiment_5/extension/<run_stem>_linear_probe.pt
  - plots/experiment_5/<run_stem>_{heatmaps,curves}.png
  - plots/experiment_5/experiment_5_lstm_{summary.json,summary.csv,report.md}

Examples:
    # Preview all 12 runs, param counts, and checkpoint status
    conda run -n ml python experiments/experiment_5/extension_lstm_experiment.py --dry-run

    # Run all 12 models sequentially (2 directions x 2 losses x 3 param configs)
    conda run -n ml python -u experiments/experiment_5/extension_lstm_experiment.py

    # Run a subset (e.g., cosface only, or bilstm only)
    conda run -n ml python -u experiments/experiment_5/extension_lstm_experiment.py --losses cosface
    conda run -n ml python -u experiments/experiment_5/extension_lstm_experiment.py --directions bilstm --param-configs small_bn128_1L med_bn256_1L
"""

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_5 import (  # noqa: E402
    DATA_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_COSFACE_MARGIN,
    DEFAULT_COSFACE_SCALE,
    DEFAULT_EPOCHS,
    DEFAULT_ETF_DR_WEIGHT,
    DEFAULT_EVAL_BATCH_SIZE_CONV,
    DEFAULT_EVAL_MAX_TOKENS,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MAX_TOKENS_PER_MICROBATCH,
    DEFAULT_MICRO_BATCH_SIZE,
    DEFAULT_MIN_DELTA,
    DEFAULT_MPS_CACHE_LIMIT_GB,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    EMBED_DIM,
    EXP4_MEAN_REFERENCE,
    KAGGLE_SUBMISSION_RESULTS,
    LOSS_CHOICES,
    LOSS_SPECS,
    MODELS_DIR,
    PLOTS_DIR,
    SEED,
    SPLIT_SEED,
    TOKENIZER_NAME,
    VAL_FRAC,
    DeviceCSR,
    LossSpec,
    _fmt_delta_pp,
    _fmt_float_tag,
    _fmt_pct,
    _safe_cross_entropy,
    balanced_accuracy_from_cm,
    build_pair_masks_np,
    build_simplex_etf,
    compute_centroids_from_encoded,
    compute_cross_alignment,
    cuda_autocast,
    dr_loss,
    empty_device_cache,
    evaluate_scores_4axis,
    family_of,
    iter_fixed_shape_batches,
    load_or_build_passage_cache,
    load_pt,
    macro_f1_from_cm,
    make_cuda_grad_scaler,
    resolve_compute_dtype,
    resolve_device,
    slice_csr_padded_batch,
    summarize_sim_np,
    train_linear_probe,
)

DIRECTION_CHOICES = ("lstm", "bilstm")
PARAM_CONFIG_CHOICES = ("small_bn128_1L", "med_bn256_1L", "deep_bn128_2L")


@dataclass(frozen=True)
class LSTMParamSpec:
    name: str
    in_proj_dim: int
    hidden_size: int
    num_layers: int
    dropout: float
    emb_lr: float
    lstm_lr: float
    weight_decay: float = DEFAULT_WEIGHT_DECAY


PARAM_SPECS: Dict[str, LSTMParamSpec] = {
    "small_bn128_1L": LSTMParamSpec(
        name="small_bn128_1L",
        in_proj_dim=128,
        hidden_size=128,
        num_layers=1,
        dropout=0.0,
        emb_lr=1e-2,
        lstm_lr=1e-3,
    ),
    "med_bn256_1L": LSTMParamSpec(
        name="med_bn256_1L",
        in_proj_dim=256,
        hidden_size=256,
        num_layers=1,
        dropout=0.1,
        emb_lr=1e-2,
        lstm_lr=1e-3,
    ),
    "deep_bn128_2L": LSTMParamSpec(
        name="deep_bn128_2L",
        in_proj_dim=128,
        hidden_size=128,
        num_layers=2,
        dropout=0.1,
        emb_lr=1e-2,
        lstm_lr=5e-4,
    ),
}


@dataclass(frozen=True)
class LSTMRunConfig:
    direction: str  # "lstm" or "bilstm"
    param_name: str  # key in PARAM_SPECS
    loss_key: str  # "cosface" or "etf_dr_cosface"
    cosface_scale: float = DEFAULT_COSFACE_SCALE
    cosface_margin: float = DEFAULT_COSFACE_MARGIN
    etf_dr_weight: float = DEFAULT_ETF_DR_WEIGHT

    @property
    def bidirectional(self) -> bool:
        return self.direction == "bilstm"

    @property
    def param_spec(self) -> LSTMParamSpec:
        return PARAM_SPECS[self.param_name]

    @property
    def loss_spec(self) -> LossSpec:
        return LOSS_SPECS[self.loss_key]


def build_rev_idx(lengths_1d: torch.Tensor, L_max: int) -> torch.Tensor:
    """Build per-row involution index reversing ONLY real tokens [0..L_i-1].

    For position t < L_i -> L_i - 1 - t; for padding t >= L_i -> t.
    Applying gather(1, rev_idx) before a fused unidirectional backward LSTM and again
    after its output is bit-for-bit identical to pack_padded_sequence BiLSTM while
    running 11x faster on Apple MPS.
    """
    ar = torch.arange(L_max, device=lengths_1d.device, dtype=torch.long).unsqueeze(0)
    ln = lengths_1d.to(dtype=torch.long).unsqueeze(1)
    return torch.where(ar < ln, (ln - 1 - ar).clamp(min=0), ar)


class ResidualLSTMBlock(nn.Module):
    """Fast, exact padding-invariant Residual (Bi)LSTM block over token sequences.

    Forward:
      x_masked = x_bld * mask_bl1                     # (B, L, D)
      h        = in_proj(x_masked) * mask_bl1         # (B, L, in_proj_dim)
      For each layer l in range(num_layers):
        - Unidirectional: h_f, _ = fwd_layers[l](h); h = h_f * mask_bl1
        - Bidirectional : h_f, _ = fwd_layers[l](h)
                          h_b_rev, _ = bwd_layers[l](h.gather(1, rev_idx))
                          h_b = h_b_rev.gather(1, rev_idx)
                          h = cat(h_f, h_b) * mask_bl1
        - Apply dropout between stacked layers when num_layers > 1
      y = (x_masked + out_proj(dropout(h))) * mask_bl1
    """

    def __init__(
        self,
        embed_dim: int,
        in_proj_dim: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.in_proj_dim = int(in_proj_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.dropout_p = float(dropout)
        self.num_dirs = 2 if self.bidirectional else 1

        self.in_proj = nn.Linear(self.embed_dim, self.in_proj_dim)
        self.fwd_layers = nn.ModuleList()
        self.bwd_layers = nn.ModuleList() if self.bidirectional else None

        curr_dim = self.in_proj_dim
        for _ in range(self.num_layers):
            self.fwd_layers.append(
                nn.LSTM(curr_dim, self.hidden_size, num_layers=1, batch_first=True)
            )
            if self.bwd_layers is not None:
                self.bwd_layers.append(
                    nn.LSTM(curr_dim, self.hidden_size, num_layers=1, batch_first=True)
                )
            curr_dim = self.hidden_size * self.num_dirs

        self.drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        self.out_proj = nn.Linear(curr_dim, self.embed_dim)
        # Small residual init so Epoch 0 starts near clean token embeddings without blocking LSTM grads
        with torch.no_grad():
            self.out_proj.weight.mul_(0.1)
            self.out_proj.bias.zero_()

    def forward(
        self,
        x_bld: torch.Tensor,
        mask_bl1: torch.Tensor,
        lengths_1d: torch.Tensor,
    ) -> torch.Tensor:
        x = x_bld * mask_bl1
        h = self.in_proj(x) * mask_bl1
        rev_idx = build_rev_idx(lengths_1d, x.size(1)) if self.bidirectional else None

        for layer_i in range(self.num_layers):
            h_f, _ = self.fwd_layers[layer_i](h)
            if self.bwd_layers is not None:
                assert rev_idx is not None
                rev_in = rev_idx.unsqueeze(2).expand(-1, -1, h.size(2))
                h_rev = h.gather(1, rev_in)
                h_b_rev, _ = self.bwd_layers[layer_i](h_rev)
                rev_out = rev_idx.unsqueeze(2).expand(-1, -1, h_b_rev.size(2))
                h_b = h_b_rev.gather(1, rev_out)
                h = torch.cat((h_f, h_b), dim=2) * mask_bl1
            else:
                h = h_f * mask_bl1

            if layer_i + 1 < self.num_layers:
                h = self.drop(h) * mask_bl1

        delta = self.out_proj(self.drop(h))
        return (x + delta) * mask_bl1

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict[str, Any]:
        return {
            "arch": "bilstm" if self.bidirectional else "lstm",
            "embed_dim": self.embed_dim,
            "in_proj_dim": self.in_proj_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
            "dropout": self.dropout_p,
            "residual": True,
            "num_parameters": self.num_parameters(),
        }


def build_lstm_block(cfg: LSTMRunConfig, embed_dim: int = EMBED_DIM) -> ResidualLSTMBlock:
    ps = cfg.param_spec
    return ResidualLSTMBlock(
        embed_dim=embed_dim,
        in_proj_dim=ps.in_proj_dim,
        hidden_size=ps.hidden_size,
        num_layers=ps.num_layers,
        bidirectional=cfg.bidirectional,
        dropout=ps.dropout,
    )


def build_lstm_run_stem(cfg: LSTMRunConfig, args: argparse.Namespace) -> str:
    ps = cfg.param_spec
    es_tag = f"_es{args.patience}" if args.patience > 0 else ""
    parts = [
        cfg.loss_key,
        "mean",
        cfg.direction,
        ps.name,
        f"adamw_e{args.epochs}{es_tag}",
        f"llr{_fmt_float_tag(ps.lstm_lr)}",
    ]
    if args.dtype != "fp32":
        parts.append(args.dtype)
    parts.append(args.val_mode)
    return "_".join(parts)


def forward_passages_lstm(
    active_weight: torch.Tensor,
    lstm_block: ResidualLSTMBlock,
    ids_padded: torch.Tensor,
    mask: torch.Tensor,
    lengths: torch.Tensor,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode padded (B, L) passages via nn.Embedding -> Residual(Bi)LSTM -> Mean Pool -> L2 Norm."""
    mask_bl1 = mask.transpose(1, 2)  # (B, L, 1)
    lengths_1d = lengths.squeeze(1)  # (B,)
    if compute_dtype != active_weight.dtype and active_weight.device.type == "cuda":
        with cuda_autocast(compute_dtype):
            x_bld = F.embedding(ids_padded, active_weight)
            y_bld = lstm_block(x_bld, mask_bl1, lengths_1d)
    elif compute_dtype != active_weight.dtype:
        x_bld = F.embedding(ids_padded, active_weight.to(compute_dtype))
        y_bld = lstm_block(x_bld, mask_bl1.to(compute_dtype), lengths_1d)
    else:
        x_bld = F.embedding(ids_padded, active_weight)
        y_bld = lstm_block(x_bld, mask_bl1, lengths_1d)

    y_f = y_bld.float()
    mask_f = mask_bl1.float()
    h = (y_f * mask_f).sum(dim=1) / lengths.clamp(min=1.0)
    return F.normalize(h, p=2, dim=1)


def compute_lstm_loss(
    cfg: LSTMRunConfig,
    z: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    etf_M: Optional[torch.Tensor],
    cosface_W: Optional[nn.Parameter],
) -> torch.Tensor:
    if cfg.loss_key == "cosface":
        assert cosface_W is not None
        w_norm = F.normalize(cosface_W, p=2, dim=1)
        cos = z @ w_norm.T
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = cfg.cosface_scale * (cos - cfg.cosface_margin * one_hot)
        return _safe_cross_entropy(logits, y)

    if cfg.loss_key == "etf_dr_cosface":
        assert etf_M is not None
        cos = z @ etf_M
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = cfg.cosface_scale * (cos - cfg.cosface_margin * one_hot)
        loss = _safe_cross_entropy(logits, y)
        if cfg.etf_dr_weight > 0.0:
            loss = loss + cfg.etf_dr_weight * dr_loss(cos, y)
        return loss

    raise ValueError(f"Unsupported loss_key: {cfg.loss_key}")


@torch.no_grad()
def encode_split_lstm(
    active_weight: torch.Tensor,
    lstm_block: ResidualLSTMBlock,
    csr: Dict[str, torch.Tensor],
    batch_size: int,
    compute_dtype: torch.dtype = torch.float32,
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    mps_cache_limit_gb: float = DEFAULT_MPS_CACHE_LIMIT_GB,
    dev_csr: Optional[DeviceCSR] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    flat = None if dev_csr is not None else csr["flat_ids"].numpy()
    off = None if dev_csr is not None else csr["offsets"].numpy()
    labels = csr["labels"].clone()
    n = len(labels)
    D = active_weight.size(1)
    out = torch.empty((n, D), dtype=torch.float32)

    dev = active_weight.device
    was_training = lstm_block.training
    lstm_block.eval()
    lengths_all = dev_csr.lengths_np if dev_csr is not None else (off[1:] - off[:-1])
    use_fixed = dev.type == "mps"
    all_idx = np.arange(n, dtype=np.int64)

    for idx, b_fixed, l_fixed in iter_fixed_shape_batches(
        all_idx, lengths_all, batch_size, eval_max_tokens
    ):
        b_real = len(idx)
        if dev_csr is not None:
            ids_pad, mask_t, lens_t, _ = dev_csr.slice_padded_batch(
                idx,
                fixed_b=b_fixed if use_fixed else None,
                fixed_l=l_fixed if use_fixed else None,
                include_labels=False,
            )
        else:
            ids_pad, mask_t, lens_t, _ = slice_csr_padded_batch(
                flat,
                off,
                None,
                idx,
                0,
                dev,
                fixed_b=b_fixed if use_fixed else None,
                fixed_l=l_fixed if use_fixed else None,
            )
        z_b = forward_passages_lstm(
            active_weight=active_weight,
            lstm_block=lstm_block,
            ids_padded=ids_pad,
            mask=mask_t,
            lengths=lens_t,
            compute_dtype=compute_dtype,
        )[:b_real].cpu()
        out[torch.from_numpy(idx)] = z_b
        del ids_pad, mask_t, lens_t, z_b
        if mps_cache_limit_gb > 0.0:
            empty_device_cache(dev, mps_cache_limit_gb)

    empty_device_cache(dev)
    if was_training:
        lstm_block.train()
    return out, labels


@torch.no_grad()
def compute_split_centroids_lstm(
    active_weight: torch.Tensor,
    lstm_block: ResidualLSTMBlock,
    csr: Dict[str, torch.Tensor],
    n_classes: int,
    batch_size: int,
    compute_dtype: torch.dtype = torch.float32,
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    mps_cache_limit_gb: float = DEFAULT_MPS_CACHE_LIMIT_GB,
    dev_csr: Optional[DeviceCSR] = None,
) -> torch.Tensor:
    flat = None if dev_csr is not None else csr["flat_ids"].numpy()
    off = None if dev_csr is not None else csr["offsets"].numpy()
    labels_np = csr["labels"].numpy()
    n = len(labels_np)
    D = active_weight.size(1)

    dev = active_weight.device
    was_training = lstm_block.training
    lstm_block.eval()
    lengths_all = dev_csr.lengths_np if dev_csr is not None else (off[1:] - off[:-1])
    use_fixed = dev.type == "mps"
    all_idx = np.arange(n, dtype=np.int64)

    accum_on_dev = dev_csr is not None and dev.type == "cuda"
    accum_dev = dev if accum_on_dev else torch.device("cpu")
    sums = torch.zeros((n_classes, D), device=accum_dev, dtype=torch.float32)
    counts = torch.zeros(n_classes, device=accum_dev, dtype=torch.float32)
    for idx, b_fixed, l_fixed in iter_fixed_shape_batches(
        all_idx, lengths_all, batch_size, eval_max_tokens
    ):
        b_real = len(idx)
        if dev_csr is not None:
            ids_pad, mask_t, lens_t, y_b_dev = dev_csr.slice_padded_batch(
                idx,
                fixed_b=b_fixed if use_fixed else None,
                fixed_l=l_fixed if use_fixed else None,
                include_labels=accum_on_dev,
            )
        else:
            ids_pad, mask_t, lens_t, _ = slice_csr_padded_batch(
                flat,
                off,
                None,
                idx,
                0,
                dev,
                fixed_b=b_fixed if use_fixed else None,
                fixed_l=l_fixed if use_fixed else None,
            )
            y_b_dev = None
        z_b = forward_passages_lstm(
            active_weight=active_weight,
            lstm_block=lstm_block,
            ids_padded=ids_pad,
            mask=mask_t,
            lengths=lens_t,
            compute_dtype=compute_dtype,
        )[:b_real]
        if accum_on_dev:
            assert y_b_dev is not None
            sums.index_add_(0, y_b_dev, z_b)
            counts.index_add_(0, y_b_dev, torch.ones_like(y_b_dev, dtype=torch.float32))
        else:
            y_b = torch.from_numpy(labels_np[idx].astype(np.int64))
            sums.index_add_(0, y_b, z_b.cpu())
            counts.index_add_(0, y_b, torch.ones_like(y_b, dtype=torch.float32))
        del ids_pad, mask_t, lens_t, z_b, y_b_dev
        if mps_cache_limit_gb > 0.0:
            empty_device_cache(dev, mps_cache_limit_gb)

    empty_device_cache(dev)
    if was_training:
        lstm_block.train()
    return F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1).cpu()


def save_lstm_plots(
    train_sim: np.ndarray,
    val_sim: np.ndarray,
    models: List[str],
    history: List[Dict[str, Any]],
    cfg: LSTMRunConfig,
    max_epochs: int,
    split_stats: Dict[str, Any],
    out_plots_dir: Path,
    show: bool,
    run_stem: str,
    best_epoch: Optional[int],
) -> Tuple[Path, Path]:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_plots_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = out_plots_dir / f"{run_stem}_heatmaps.png"
    curves_path = out_plots_dir / f"{run_stem}_curves.png"

    ps = cfg.param_spec
    arch_label = f"{cfg.direction.upper()}({ps.name}) + mean"

    model_ids = list(range(len(models)))
    off_mask = ~np.eye(len(models), dtype=bool)
    vmin = float(min(train_sim[off_mask].min(), val_sim[off_mask].min()))
    vmax = 1.0
    mid = (vmin + vmax) / 2.0

    fig, (ax_tr, ax_va, ax_leg) = plt.subplots(
        1, 3, figsize=(23, 9.5), gridspec_kw={"width_ratios": [3.0, 3.0, 1.15]}
    )
    for ax, mat, split_title in [
        (ax_tr, train_sim, f"TRAIN ({split_stats['train_rows']:,d} rows, {arch_label})"),
        (ax_va, val_sim, f"VAL ({split_stats['val_rows']:,d} rows, unseen prompts, {arch_label})"),
    ]:
        im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")
        ticks = np.arange(len(models))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(model_ids, fontsize=8.5)
        ax.set_yticklabels(model_ids, fontsize=8.5)
        ax.set_xlabel("Model ID", fontsize=9.5)
        ax.set_ylabel("Model ID", fontsize=9.5)
        ax.set_xticks(np.arange(-0.5, len(models), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.5, alpha=0.35)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(len(models)):
            for j in range(len(models)):
                val = mat[i, j]
                color = "black" if val > mid else "white"
                ax.text(
                    j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7
                )
        ax.set_title(split_title, fontsize=11, pad=8)

    cbar = fig.colorbar(im, ax=[ax_tr, ax_va], fraction=0.025, pad=0.02)
    cbar.set_label("Cosine Similarity", fontsize=10)

    ax_leg.axis("off")
    legend_lines = ["Model ID Legend", "-" * 26] + [
        f"{idx:2d}: {name}" for idx, name in enumerate(models)
    ]
    ax_leg.text(
        0.0,
        0.95,
        "\n".join(legend_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
        transform=ax_leg.transAxes,
    )

    ep_desc = (
        f"best ep {best_epoch}/{history[-1]['epoch']} (max {max_epochs})"
        if best_epoch is not None
        else f"{max_epochs} epochs"
    )
    fig.suptitle(
        f"Experiment #5 [{arch_label} | {cfg.loss_key}] — "
        f"ADAMW(emb_lr={ps.emb_lr}, lstm_lr={ps.lstm_lr}, wd={ps.weight_decay}) | {ep_desc}",
        fontsize=12.5,
        y=0.98,
    )
    fig.subplots_adjust(top=0.92, wspace=0.18)
    fig.savefig(heatmap_path, dpi=160, bbox_inches="tight")
    if not show:
        plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig2, axes = plt.subplots(2, 3, figsize=(19, 10))
    ax_loss, ax_fam, ax_norm, ax_align, ax_bar, ax_etf = axes.flat

    ax_loss.plot(ep, [h["train_obj_loss"] for h in history], label="Train Objective", linewidth=2)
    ax_loss.plot(ep, [h["val_etf_rms"] for h in history], label="Val ETF RMS", linewidth=2, linestyle="--")
    if best_epoch is not None:
        ax_loss.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch})")
    ax_loss.set_title(f"Objective ({cfg.loss_key}) & Val ETF RMS")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Value")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8.5)

    ax_fam.plot(ep, [h["train_sib_mean"] for h in history], label="Train Siblings", linewidth=2)
    ax_fam.plot(ep, [h["val_sib_mean"] for h in history], label="Val Siblings", linewidth=2, linestyle="--")
    ax_fam.plot(ep, [h["train_nonsib_mean"] for h in history], label="Train Non-Siblings", linewidth=2)
    ax_fam.plot(ep, [h["val_nonsib_mean"] for h in history], label="Val Non-Siblings", linewidth=2, linestyle="--")
    ax_fam.set_title("Sibling vs Non-Sibling Centroid Cosine")
    ax_fam.set_xlabel("Epoch")
    ax_fam.set_ylabel("Cosine Similarity")
    ax_fam.grid(True, alpha=0.3)
    ax_fam.legend(fontsize=8)

    ax_norm.plot(ep, [h["lstm_weight_norm"] for h in history], color="#0284c7", linewidth=2.0, label="LSTM Block L2 Norm")
    ax_norm.plot(ep, [h["emb_shift_mean"] for h in history], color="#d97706", linewidth=1.8, linestyle="--", label="Mean Centroid Shift")
    if best_epoch is not None:
        ax_norm.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch})")
    ax_norm.set_title("LSTM Weight Norm & Centroid Shift")
    ax_norm.set_xlabel("Epoch")
    ax_norm.set_ylabel("Norm")
    ax_norm.grid(True, alpha=0.3)
    ax_norm.legend(fontsize=8.5)

    ax_align.plot(ep, [h["train_val_self_mean"] for h in history], label="Mean cos(u_train, u_val)", linewidth=2)
    ax_align.plot(ep, [h["train_val_self_min"] for h in history], label="Min cos(u_train, u_val)", linewidth=1.5, linestyle="--")
    ax_align.plot(ep, [h["val_passage_top1_acc"] for h in history], label="Val Top-1 (Cent)", linewidth=2, linestyle=":")
    ax_align.plot(ep, [h["val_passage_macro_f1"] for h in history], label="Val Macro-F1 (Cent)", linewidth=2, linestyle="-.")
    ax_align.plot(ep, [h["val_passage_balanced_acc"] for h in history], label="Val Bal-Acc (Cent)", linewidth=1.8)
    if best_epoch is not None:
        ax_align.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch})")
    ax_align.set_title("Generalization: Alignment & Full-Val Metrics")
    ax_align.set_xlabel("Epoch")
    ax_align.set_ylabel("Score")
    ax_align.set_ylim(-0.05, 1.05)
    ax_align.grid(True, alpha=0.3)
    ax_align.legend(fontsize=7.5)

    bar_rec = (
        next((h for h in history if h["epoch"] == best_epoch), history[-1])
        if best_epoch is not None
        else history[-1]
    )
    final_self = bar_rec["train_val_self_sim"]
    sorted_items = sorted(final_self.items(), key=lambda kv: kv[1])
    bar_names = [k for k, _ in sorted_items]
    bar_vals = [v for _, v in sorted_items]
    fam_colors = {
        "claude": "#d97706",
        "gemini": "#2563eb",
        "glm": "#7c3aed",
        "gpt": "#10b981",
        "kimi": "#ec4899",
        "qwen": "#ef4444",
    }
    colors = [fam_colors.get(family_of(m), "#6b7280") for m in bar_names]
    ax_bar.barh(bar_names, bar_vals, color=colors)
    ax_bar.set_title(f"Per-Model cos(u_train, u_val) @ Epoch {bar_rec['epoch']}")
    ax_bar.set_xlabel("Cosine Similarity")
    ax_bar.set_xlim(min(0.0, min(bar_vals) - 0.05), 1.05)
    ax_bar.grid(True, axis="x", alpha=0.3)
    ax_bar.tick_params(axis="y", labelsize=8)

    if cfg.loss_spec.uses_frozen_etf:
        ax_etf.plot(ep, [h["val_etf_m_macro_f1"] for h in history], label="Val Macro-F1 (z @ M)", linewidth=2)
        ax_etf.plot(ep, [h["val_etf_m_balanced_acc"] for h in history], label="Val Bal-Acc (z @ M)", linewidth=2, linestyle="--")
        ax_etf.plot(ep, [h["train_etf_m_align"] for h in history], label="Train Centroid cos(u, M)", linewidth=1.8, linestyle=":")
        if best_epoch is not None:
            ax_etf.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2)
        ax_etf.set_title("Frozen Simplex ETF M Alignment & Scoring")
        ax_etf.set_xlabel("Epoch")
        ax_etf.set_ylabel("Score")
        ax_etf.set_ylim(-0.05, 1.05)
        ax_etf.grid(True, alpha=0.3)
        ax_etf.legend(fontsize=8)
    else:
        ax_etf.plot(ep, [h["val_passage_compactness"] for h in history], label="Val Passage Compactness", linewidth=2, color="#10b981")
        if best_epoch is not None:
            ax_etf.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2)
        ax_etf.set_title("Val Passage Compactness (cos to True Centroid)")
        ax_etf.set_xlabel("Epoch")
        ax_etf.set_ylabel("Cosine Similarity")
        ax_etf.grid(True, alpha=0.3)
        ax_etf.legend(fontsize=8.5)

    fig2.suptitle(
        f"Experiment #5 Diagnostics [{arch_label} | {cfg.loss_key}] — "
        f"ADAMW(emb_lr={ps.emb_lr}, lstm_lr={ps.lstm_lr}, wd={ps.weight_decay}) | {ep_desc}",
        fontsize=12.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(curves_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig2)

    return heatmap_path, curves_path


def run_lstm_experiment(
    cfg: LSTMRunConfig,
    args: argparse.Namespace,
    cache: Dict[str, Any],
    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None,
) -> Dict[str, Any]:
    spec = cfg.loss_spec
    ps = cfg.param_spec
    use_es = args.patience > 0
    run_stem = build_lstm_run_stem(cfg, args)
    out_ckpt = args.out_dir / f"{run_stem}_embedder.pt"

    if args.skip_existing and out_ckpt.exists():
        print(f"\n[SKIP] {out_ckpt.name} already exists — loading saved evaluation summary.")
        existing = load_pt(out_ckpt)
        if "summary_record" in existing:
            return existing["summary_record"]

    models: List[str] = cache["models"]
    n_classes = len(models)
    vocab_size = int(cache["vocab_size"])
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    split_stats: Dict[str, Any] = cache["split_stats"]
    model_to_idx = {name: idx for idx, name in enumerate(models)}
    pair_masks_np = build_pair_masks_np(models)

    train_csr = cache["train_csr"]
    val_csr = cache["val_csr"]
    official_val_csr = cache.get("official_val_csr")

    tr_counts = split_stats["per_model_train_rows"]
    sorted_by_cnt = sorted(range(n_classes), key=lambda i: tr_counts[models[i]])
    minority_idxs = sorted_by_cnt[:6]
    majority_idxs = sorted_by_cnt[-6:]

    device = resolve_device(args.device, uses_conv=True)
    compute_dtype = resolve_compute_dtype(args.dtype, device)
    eval_bs = args.eval_batch_size if args.eval_batch_size > 0 else DEFAULT_EVAL_BATCH_SIZE_CONV

    torch.manual_seed(args.seed)
    embedder = nn.Embedding(vocab_size, EMBED_DIM)
    active_weight = nn.Parameter(
        embedder.weight.data[active_token_ids].clone().to(device)
    )
    lstm_block = build_lstm_block(cfg, EMBED_DIM).to(device)

    etf_M: Optional[torch.Tensor] = None
    cosface_W: Optional[nn.Parameter] = None
    emb_head_params: List[nn.Parameter] = [active_weight]
    if spec.uses_frozen_etf:
        etf_M = build_simplex_etf(EMBED_DIM, n_classes, args.seed).to(device)
    elif spec.has_train_head:
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 2000)
        w_init = F.normalize(
            torch.randn(n_classes, EMBED_DIM, generator=gen), p=2, dim=1
        )
        cosface_W = nn.Parameter(w_init.to(device))
        emb_head_params.append(cosface_W)

    lstm_decay = [p for n, p in lstm_block.named_parameters() if "bias" not in n]
    lstm_no_decay = [p for n, p in lstm_block.named_parameters() if "bias" in n]
    param_groups: List[Dict[str, Any]] = [
        {"params": emb_head_params, "lr": ps.emb_lr, "weight_decay": ps.weight_decay},
        {"params": lstm_decay, "lr": ps.lstm_lr, "weight_decay": ps.weight_decay},
        {"params": lstm_no_decay, "lr": ps.lstm_lr, "weight_decay": 0.0},
    ]
    all_opt_params = emb_head_params + lstm_decay + lstm_no_decay

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    optimizer_params: Dict[str, Any] = {
        "emb_lr": ps.emb_lr,
        "lstm_lr": ps.lstm_lr,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": ps.weight_decay,
    }
    loss_params: Dict[str, Any] = {
        "paradigm": "per_text",
        "pooling": "mean",
        "lstm_config": lstm_block.config_dict(),
        "cosface_scale": cfg.cosface_scale,
        "cosface_margin": cfg.cosface_margin,
        "batch_size": args.batch_size,
        "micro_batch_size": args.micro_batch_size,
        "max_tokens_per_microbatch": args.max_tokens_per_microbatch,
        "dtype": args.dtype,
    }
    if spec.uses_frozen_etf:
        loss_params["etf_dr_weight"] = cfg.etf_dr_weight

    print("\n" + "=" * 104)
    es_info = (
        f" | early_stop({args.es_metric}, patience={args.patience}, min_delta={args.min_delta})"
        if use_es
        else ""
    )
    print(
        f"Experiment #5 LSTM | loss={cfg.loss_key} | arch={cfg.direction.upper()}({ps.name}, "
        f"{lstm_block.num_parameters():,d} params) | max_epochs={args.epochs} | device={device} ({args.dtype}){es_info}"
    )
    print(f"  run_stem         = {run_stem}")
    print(f"  optimizer_params = {optimizer_params}")
    print(f"  lstm_config      = {lstm_block.config_dict()}")
    print("=" * 104)

    w_ep = max(2, len(str(args.epochs)))
    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []

    etf_M_cpu = etf_M.detach().cpu() if etf_M is not None else None

    def _lstm_norm() -> float:
        return float(
            math.sqrt(
                sum(float(p.detach().float().pow(2).sum().item()) for p in lstm_block.parameters())
            )
        )

    train_dev_csr = dev_csrs.get("train") if dev_csrs is not None else None
    val_dev_csr = dev_csrs.get("val") if dev_csrs is not None else None
    off_dev_csr = dev_csrs.get("official_val") if dev_csrs is not None else None

    def evaluate_epoch(
        epoch_idx: int,
        train_obj_loss: float,
        grad_norm: Optional[float],
        update_norm: Optional[float],
        step_time: float,
        prev_train_centroids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            tr_cent = compute_split_centroids_lstm(
                active_weight=active_weight,
                lstm_block=lstm_block,
                csr=train_csr,
                n_classes=n_classes,
                batch_size=eval_bs,
                compute_dtype=compute_dtype,
                eval_max_tokens=args.eval_max_tokens,
                mps_cache_limit_gb=args.mps_cache_limit_gb,
                dev_csr=train_dev_csr,
            )
            z_va, y_va = encode_split_lstm(
                active_weight=active_weight,
                lstm_block=lstm_block,
                csr=val_csr,
                batch_size=eval_bs,
                compute_dtype=compute_dtype,
                eval_max_tokens=args.eval_max_tokens,
                mps_cache_limit_gb=args.mps_cache_limit_gb,
                dev_csr=val_dev_csr,
            )
            y_va_np = y_va.numpy()
            va_cent = compute_centroids_from_encoded(z_va, y_va, n_classes)

            tr_sim = tr_cent @ tr_cent.T
            va_sim = va_cent @ va_cent.T
            tr_s = summarize_sim_np(tr_sim.numpy(), pair_masks_np, model_to_idx)
            va_s = summarize_sim_np(va_sim.numpy(), pair_masks_np, model_to_idx)

            off_s: Optional[Dict[str, Any]] = None
            if official_val_csr is not None:
                off_cent = compute_split_centroids_lstm(
                    active_weight=active_weight,
                    lstm_block=lstm_block,
                    csr=official_val_csr,
                    n_classes=n_classes,
                    batch_size=eval_bs,
                    compute_dtype=compute_dtype,
                    eval_max_tokens=args.eval_max_tokens,
                    mps_cache_limit_gb=args.mps_cache_limit_gb,
                    dev_csr=off_dev_csr,
                )
                off_sim = off_cent @ off_cent.T
                off_s = summarize_sim_np(off_sim.numpy(), pair_masks_np, model_to_idx)
                official_val_sim_per_epoch.append(off_sim.clone())

            cross_sim, align = compute_cross_alignment(tr_cent, va_cent, models)

            sims_cent = (z_va @ tr_cent.T).numpy()
            preds_cent = sims_cent.argmax(axis=1)
            cm_cent = np.zeros((n_classes, n_classes), dtype=np.int64)
            np.add.at(cm_cent, (y_va_np, preds_cent), 1)
            va_top1 = float(np.trace(cm_cent) / len(y_va_np))
            va_macro_f1 = macro_f1_from_cm(cm_cent)
            va_bal_acc = balanced_accuracy_from_cm(cm_cent)
            va_compact = float(sims_cent[np.arange(len(y_va_np)), y_va_np].mean())

            va_m_top1: Optional[float] = None
            va_m_f1: Optional[float] = None
            va_m_bal: Optional[float] = None
            tr_m_align: Optional[float] = None
            if etf_M_cpu is not None:
                preds_m = (z_va @ etf_M_cpu).argmax(dim=1).numpy()
                cm_m = np.zeros((n_classes, n_classes), dtype=np.int64)
                np.add.at(cm_m, (y_va_np, preds_m), 1)
                va_m_top1 = float(np.trace(cm_m) / len(y_va_np))
                va_m_f1 = macro_f1_from_cm(cm_m)
                va_m_bal = balanced_accuracy_from_cm(cm_m)
                tr_m_align = float((tr_cent * etf_M_cpu.T).sum(dim=1).mean().item())

            del z_va, sims_cent

            if prev_train_centroids is not None:
                emb_shifts = (tr_cent - prev_train_centroids).norm(dim=1)
                emb_shift_mean = float(emb_shifts.mean().item())
                emb_shift_max = float(emb_shifts.max().item())
            else:
                emb_shift_mean = 0.0
                emb_shift_max = 0.0

            train_sim_per_epoch.append(tr_sim.clone())
            val_sim_per_epoch.append(va_sim.clone())
            cross_sim_per_epoch.append(cross_sim.clone())

            rec: Dict[str, Any] = {
                "epoch": epoch_idx,
                "lstm_weight_norm": _lstm_norm(),
                "train_obj_loss": float(train_obj_loss),
                "train_centroid_sum": tr_s["centroid_sum"],
                "train_etf_rms": tr_s["etf_rms"],
                "train_off_diag_mean": tr_s["off_diag_mean"],
                "train_off_diag_max": tr_s["off_diag_max"],
                "train_sib_mean": tr_s["sib_mean"],
                "train_nonsib_mean": tr_s["nonsib_mean"],
                "train_gap": tr_s["gap"],
                "train_probes": tr_s["probes"],
                "val_centroid_sum": va_s["centroid_sum"],
                "val_etf_rms": va_s["etf_rms"],
                "val_off_diag_mean": va_s["off_diag_mean"],
                "val_off_diag_min": va_s["off_diag_min"],
                "val_off_diag_max": va_s["off_diag_max"],
                "val_off_diag_rms": va_s["off_diag_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "val_nonsib_mean": va_s["nonsib_mean"],
                "val_gap": va_s["gap"],
                "val_probes": va_s["probes"],
                "official_val_etf_rms": off_s["etf_rms"] if off_s else None,
                "official_val_sib_mean": off_s["sib_mean"] if off_s else None,
                "official_val_nonsib_mean": off_s["nonsib_mean"] if off_s else None,
                "train_val_self_sim": align["self_sim_by_model"],
                "train_val_self_mean": align["self_sim_mean"],
                "train_val_self_min": align["self_sim_min"],
                "train_val_top1_hits": align["top1_hits"],
                "train_val_top1_acc": align["top1_acc"],
                "val_passage_top1_acc": va_top1,
                "val_passage_macro_f1": va_macro_f1,
                "val_passage_balanced_acc": va_bal_acc,
                "val_passage_compactness": va_compact,
                "val_etf_m_top1_acc": va_m_top1,
                "val_etf_m_macro_f1": va_m_f1,
                "val_etf_m_balanced_acc": va_m_bal,
                "train_etf_m_align": tr_m_align,
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "weight_norm": float(active_weight.detach().norm().item()),
                "emb_shift_mean": emb_shift_mean,
                "emb_shift_max": emb_shift_max,
                "step_time_sec": step_time,
                "loss": float(train_obj_loss),
                "delta_loss": (
                    0.0
                    if not history
                    else float(train_obj_loss) - history[-1]["train_obj_loss"]
                ),
                "off_diag_mean": va_s["off_diag_mean"],
                "off_diag_min": va_s["off_diag_min"],
                "off_diag_max": va_s["off_diag_max"],
                "probes": va_s["probes"],
            }
            history.append(rec)

            etf_str = (
                f" | M_f1={va_m_f1*100:5.2f}% M_bal={va_m_bal*100:5.2f}% cosM={tr_m_align:+.3f}"
                if va_m_f1 is not None and va_m_bal is not None and tr_m_align is not None
                else ""
            )
            print(
                f"  Ep {epoch_idx:{w_ep}d}/{args.epochs:{w_ep}d} | "
                f"obj={train_obj_loss:8.4f} | va_etf={va_s['etf_rms']:.4f} | "
                f"align={align['self_sim_mean']:+.3f} ({align['top1_hits']:2d}/18) | "
                f"f1={va_macro_f1*100:5.2f}% bal={va_bal_acc*100:5.2f}% top1={va_top1*100:5.2f}%"
                f"{etf_str} | {step_time:.1f}s"
            )
            return tr_cent, tr_sim, va_sim

    prev_tr_cent, last_tr_sim, last_va_sim = evaluate_epoch(
        epoch_idx=0,
        train_obj_loss=0.0,
        grad_norm=None,
        update_norm=None,
        step_time=0.0,
        prev_train_centroids=None,
    )

    tr_flat = train_csr["flat_ids"].numpy()
    tr_off = train_csr["offsets"].numpy()
    tr_y = train_csr["labels"].numpy()
    tr_lens = tr_off[1:] - tr_off[:-1]
    n_train = len(tr_y)
    rng_batch = np.random.default_rng(args.seed + 17)

    total_train_t0 = time.perf_counter()
    total_steps = 0
    best_epoch = 0
    best_score = float(history[-1][args.es_metric])
    best_active_weight_cpu = active_weight.detach().cpu().clone()
    best_lstm_state_cpu = {
        k: v.detach().cpu().clone() for k, v in lstm_block.state_dict().items()
    }
    best_tr_sim = last_tr_sim.clone()
    best_va_sim = last_va_sim.clone()
    no_improve = 0
    stopped_early = False
    epochs_ran = 0
    use_fixed = device.type == "mps"
    use_grad_scaler = device.type == "cuda" and compute_dtype == torch.float16
    scaler = make_cuda_grad_scaler(enabled=use_grad_scaler)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        lstm_block.train()
        perm = rng_batch.permutation(n_train)
        prev_w = active_weight.detach().clone()
        loss_sum = 0.0
        grad_norm_sum = 0.0
        n_batches = 0

        for start in range(0, n_train, args.batch_size):
            end = min(start + args.batch_size, n_train)
            macro_n = end - start
            if macro_n < 32:
                continue
            idx = perm[start:end]
            optimizer.zero_grad(set_to_none=True)

            micro_bs = min(args.micro_batch_size, macro_n)
            macro_loss_val = 0.0
            for m_idx, b_fixed, l_fixed in iter_fixed_shape_batches(
                idx, tr_lens, micro_bs, args.max_tokens_per_microbatch
            ):
                b_real = len(m_idx)
                scale_w = b_real / float(macro_n)
                if train_dev_csr is not None:
                    ids_pad, mask_t, lens_t, b_y = train_dev_csr.slice_padded_batch(
                        m_idx,
                        fixed_b=b_fixed if use_fixed else None,
                        fixed_l=l_fixed if use_fixed else None,
                        include_labels=True,
                    )
                else:
                    ids_pad, mask_t, lens_t, b_y = slice_csr_padded_batch(
                        tr_flat,
                        tr_off,
                        tr_y,
                        m_idx,
                        0,
                        device,
                        fixed_b=b_fixed if use_fixed else None,
                        fixed_l=l_fixed if use_fixed else None,
                    )
                assert b_y is not None
                z = forward_passages_lstm(
                    active_weight=active_weight,
                    lstm_block=lstm_block,
                    ids_padded=ids_pad,
                    mask=mask_t,
                    lengths=lens_t,
                    compute_dtype=compute_dtype,
                )[:b_real]
                m_loss = compute_lstm_loss(cfg, z, b_y, n_classes, etf_M, cosface_W)
                scaled_loss = m_loss * scale_w
                if use_grad_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                macro_loss_val += float(m_loss.item()) * scale_w
                del ids_pad, mask_t, lens_t, b_y, z, m_loss, scaled_loss
                if args.mps_cache_limit_gb > 0.0:
                    empty_device_cache(device, args.mps_cache_limit_gb)

            if use_grad_scaler:
                scaler.unscale_(optimizer)

            if args.grad_clip > 0.0:
                gn = float(
                    torch.nn.utils.clip_grad_norm_(
                        all_opt_params, args.grad_clip
                    ).item()
                )
            else:
                gn = float(active_weight.grad.detach().norm().item())

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            loss_sum += macro_loss_val
            grad_norm_sum += gn
            n_batches += 1
            total_steps += 1

        epochs_ran = epoch
        step_time = time.perf_counter() - t0
        with torch.no_grad():
            upd_norm = float((active_weight.detach() - prev_w).norm().item())
            del prev_w

        prev_tr_cent, last_tr_sim, last_va_sim = evaluate_epoch(
            epoch_idx=epoch,
            train_obj_loss=loss_sum / max(1, n_batches),
            grad_norm=grad_norm_sum / max(1, n_batches),
            update_norm=upd_norm,
            step_time=step_time,
            prev_train_centroids=prev_tr_cent,
        )

        curr_score = float(history[-1][args.es_metric])
        if curr_score > best_score + args.min_delta:
            best_score = curr_score
            best_epoch = epoch
            best_active_weight_cpu = active_weight.detach().cpu().clone()
            best_lstm_state_cpu = {
                k: v.detach().cpu().clone() for k, v in lstm_block.state_dict().items()
            }
            best_tr_sim = last_tr_sim.clone()
            best_va_sim = last_va_sim.clone()
            no_improve = 0
            print(
                f"    -> [BEST] {args.es_metric}={best_score*100:.2f}% @ epoch {best_epoch}"
            )
        elif use_es:
            no_improve += 1
            print(
                f"    -> [no_improve {no_improve}/{args.patience}] "
                f"curr={curr_score*100:.2f}% vs best={best_score*100:.2f}% (ep {best_epoch})"
            )
            if no_improve >= args.patience:
                stopped_early = True
                print(
                    f"  Early stopping at epoch {epoch} — restoring best weights from epoch {best_epoch} "
                    f"({args.es_metric}={best_score*100:.2f}%)"
                )
                break

    total_train_time = time.perf_counter() - total_train_t0

    final_active_cpu = (
        best_active_weight_cpu if use_es else active_weight.detach().cpu().clone()
    )
    final_lstm_block = build_lstm_block(cfg, EMBED_DIM)
    if use_es:
        final_lstm_block.load_state_dict(best_lstm_state_cpu)
    else:
        final_lstm_block.load_state_dict(
            {k: v.detach().cpu().clone() for k, v in lstm_block.state_dict().items()}
        )
    final_lstm_block.eval()

    del active_weight, lstm_block, optimizer, cosface_W
    empty_device_cache(device)

    # =========================================================================
    # Comprehensive Full-Split Evaluation (Centroid, Frozen ETF M, Linear Probe)
    # =========================================================================
    print(f"\n  Running full-split evaluation for {run_stem} (best ep={best_epoch})...")
    eval_dev = resolve_device(args.device, uses_conv=True)
    final_active_eval = final_active_cpu.to(eval_dev)
    final_lstm_eval = final_lstm_block.to(eval_dev)

    z_va, y_va = encode_split_lstm(
        final_active_eval, final_lstm_eval, val_csr, eval_bs,
        compute_dtype=compute_dtype, eval_max_tokens=args.eval_max_tokens,
        mps_cache_limit_gb=args.mps_cache_limit_gb, dev_csr=val_dev_csr,
    )
    y_va_np = y_va.numpy()

    z_off: Optional[torch.Tensor] = None
    y_off_np: Optional[np.ndarray] = None
    if official_val_csr is not None:
        z_off, y_off = encode_split_lstm(
            final_active_eval, final_lstm_eval, official_val_csr, eval_bs,
            compute_dtype=compute_dtype, eval_max_tokens=args.eval_max_tokens,
            mps_cache_limit_gb=args.mps_cache_limit_gb, dev_csr=off_dev_csr,
        )
        y_off_np = y_off.numpy()

    z_tr, y_tr = encode_split_lstm(
        final_active_eval, final_lstm_eval, train_csr, eval_bs,
        compute_dtype=compute_dtype, eval_max_tokens=args.eval_max_tokens,
        mps_cache_limit_gb=args.mps_cache_limit_gb, dev_csr=train_dev_csr,
    )
    final_tr_cent = compute_centroids_from_encoded(z_tr, y_tr, n_classes)
    final_va_cent = compute_centroids_from_encoded(z_va, y_va, n_classes)

    final_tr_sim = final_tr_cent @ final_tr_cent.T
    final_va_sim = final_va_cent @ final_va_cent.T
    final_va_sim_summary = summarize_sim_np(
        final_va_sim.numpy(), pair_masks_np, model_to_idx
    )
    _, final_align = compute_cross_alignment(final_tr_cent, final_va_cent, models)
    minority6_align = float(
        np.mean([final_align["self_sim_by_model"][models[i]] for i in minority_idxs])
    )

    val_cent_metrics = evaluate_scores_4axis(
        (z_va @ final_tr_cent.T).numpy(), y_va_np, models, minority_idxs, majority_idxs
    )
    off_cent_metrics = (
        evaluate_scores_4axis(
            (z_off @ final_tr_cent.T).numpy(),
            y_off_np,
            models,
            minority_idxs,
            majority_idxs,
        )
        if z_off is not None and y_off_np is not None
        else None
    )

    val_etf_metrics: Optional[Dict[str, Any]] = None
    off_etf_metrics: Optional[Dict[str, Any]] = None
    if etf_M_cpu is not None:
        val_etf_metrics = evaluate_scores_4axis(
            (z_va @ etf_M_cpu).numpy(), y_va_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None:
            off_etf_metrics = evaluate_scores_4axis(
                (z_off @ etf_M_cpu).numpy(),
                y_off_np,
                models,
                minority_idxs,
                majority_idxs,
            )

    val_probe_metrics: Optional[Dict[str, Any]] = None
    off_probe_metrics: Optional[Dict[str, Any]] = None
    probe_best_epoch: Optional[int] = None
    probe_path: Optional[Path] = None
    if not args.skip_linear_probe:
        probe_head, probe_best_epoch, _ = train_linear_probe(
            z_train=z_tr,
            y_train=y_tr,
            z_val=z_va,
            y_val=y_va,
            n_classes=n_classes,
            epochs=args.probe_epochs,
            batch_size=args.batch_size,
            lr=args.probe_lr,
            weight_decay=args.probe_weight_decay,
            patience=args.probe_patience,
            seed=args.seed,
        )
        with torch.no_grad():
            va_probe_logits = probe_head(z_va).numpy()
            off_probe_logits = (
                probe_head(z_off).numpy() if z_off is not None else None
            )
        val_probe_metrics = evaluate_scores_4axis(
            va_probe_logits, y_va_np, models, minority_idxs, majority_idxs
        )
        if off_probe_logits is not None and y_off_np is not None:
            off_probe_metrics = evaluate_scores_4axis(
                off_probe_logits, y_off_np, models, minority_idxs, majority_idxs
            )

        ext_dir = args.out_dir / "extension"
        ext_dir.mkdir(parents=True, exist_ok=True)
        probe_path = ext_dir / f"{run_stem}_linear_probe.pt"
        torch.save(
            {
                "source_embedder": out_ckpt.name,
                "loss_key": cfg.loss_key,
                "direction": cfg.direction,
                "param_name": ps.name,
                "pooling": "mean",
                "best_epoch": probe_best_epoch,
                "val_balanced_acc": val_probe_metrics["balanced_acc"],
                "val_macro_f1": val_probe_metrics["macro_f1"],
                "val_top1_acc": val_probe_metrics["top1_acc"],
                "official_val_balanced_acc": (
                    off_probe_metrics["balanced_acc"] if off_probe_metrics else None
                ),
                "official_val_macro_f1": (
                    off_probe_metrics["macro_f1"] if off_probe_metrics else None
                ),
                "linear_state_dict": probe_head.state_dict(),
            },
            probe_path,
        )

    del z_tr, y_tr, z_va, y_va, z_off, final_active_eval, final_lstm_eval
    empty_device_cache(eval_dev)
    gc.collect()

    print(f"  --- Evaluation Summary: {run_stem} (best ep={best_epoch}) ---")
    print(
        f"    Nearest Centroid (z @ U_tr.T) : "
        f"Val Top-1={val_cent_metrics['top1_acc']*100:.2f}% | "
        f"Val F1={val_cent_metrics['macro_f1']*100:.2f}% | "
        f"Val Bal={val_cent_metrics['balanced_acc']*100:.2f}%"
        + (
            f" | Off-Val F1={off_cent_metrics['macro_f1']*100:.2f}% "
            f"Bal={off_cent_metrics['balanced_acc']*100:.2f}%"
            if off_cent_metrics
            else ""
        )
    )
    if val_etf_metrics is not None:
        print(
            f"    Frozen ETF M     (z @ M)      : "
            f"Val Top-1={val_etf_metrics['top1_acc']*100:.2f}% | "
            f"Val F1={val_etf_metrics['macro_f1']*100:.2f}% | "
            f"Val Bal={val_etf_metrics['balanced_acc']*100:.2f}%"
            + (
                f" | Off-Val F1={off_etf_metrics['macro_f1']*100:.2f}% "
                f"Bal={off_etf_metrics['balanced_acc']*100:.2f}%"
                if off_etf_metrics
                else ""
            )
        )
    if val_probe_metrics is not None:
        print(
            f"    Linear Probe     (ep {probe_best_epoch:2d})      : "
            f"Val Top-1={val_probe_metrics['top1_acc']*100:.2f}% | "
            f"Val F1={val_probe_metrics['macro_f1']*100:.2f}% | "
            f"Val Bal={val_probe_metrics['balanced_acc']*100:.2f}%"
            + (
                f" | Off-Val F1={off_probe_metrics['macro_f1']*100:.2f}% "
                f"Bal={off_probe_metrics['balanced_acc']*100:.2f}%"
                if off_probe_metrics
                else ""
            )
        )

    embedder.weight.data[active_token_ids] = final_active_cpu
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_stack = torch.stack(train_sim_per_epoch, dim=0)
    val_stack = torch.stack(val_sim_per_epoch, dim=0)
    cross_stack = torch.stack(cross_sim_per_epoch, dim=0)
    official_val_stack = (
        torch.stack(official_val_sim_per_epoch, dim=0)
        if official_val_sim_per_epoch
        else None
    )

    def _rel_str(p: Path) -> str:
        try:
            return str(p.relative_to(ROOT_DIR))
        except ValueError:
            return str(p)

    lstm_cfg_dict = final_lstm_block.config_dict()
    summary_record: Dict[str, Any] = {
        "run_stem": run_stem,
        "loss_key": cfg.loss_key,
        "direction": cfg.direction,
        "bidirectional": cfg.bidirectional,
        "param_name": ps.name,
        "in_proj_dim": ps.in_proj_dim,
        "hidden_size": ps.hidden_size,
        "num_layers": ps.num_layers,
        "dropout": ps.dropout,
        "lstm_num_params": lstm_cfg_dict["num_parameters"],
        "pooling": "mean",
        "emb_lr": ps.emb_lr,
        "lstm_lr": ps.lstm_lr,
        "weight_decay": ps.weight_decay,
        "cosface_scale": cfg.cosface_scale,
        "cosface_margin": cfg.cosface_margin,
        "etf_dr_weight": cfg.etf_dr_weight if spec.uses_frozen_etf else None,
        "uses_frozen_etf": spec.uses_frozen_etf,
        "checkpoint": _rel_str(out_ckpt),
        "linear_probe_checkpoint": (
            _rel_str(probe_path) if probe_path is not None else None
        ),
        "best_epoch": best_epoch if use_es else epochs_ran,
        "epochs_ran": epochs_ran,
        "max_epochs": args.epochs,
        "stopped_early": stopped_early,
        "total_steps": total_steps,
        "train_time_sec": total_train_time,
        "val_sim_summary": final_va_sim_summary,
        "train_val_align": final_align,
        "minority6_align": minority6_align,
        "minority6_models": [models[i] for i in minority_idxs],
        "majority6_models": [models[i] for i in majority_idxs],
        "eval_centroid_val": val_cent_metrics,
        "eval_centroid_official_val": off_cent_metrics,
        "eval_etf_val": val_etf_metrics,
        "eval_etf_official_val": off_etf_metrics,
        "eval_linear_probe_val": val_probe_metrics,
        "eval_linear_probe_official_val": off_probe_metrics,
        "linear_probe_best_epoch": probe_best_epoch,
        "history": history,
    }

    checkpoint: Dict[str, Any] = {
        "state_dict": embedder.state_dict(),
        "lstm_state_dict": final_lstm_block.cpu().state_dict(),
        "lstm_config": lstm_cfg_dict,
        "train_centroids": final_tr_cent,
        "experiment": "experiment_5_lstm",
        "pooling": "mean",
        "direction": cfg.direction,
        "param_name": ps.name,
        "candidate": cfg.loss_key,
        "loss_key": cfg.loss_key,
        "loss_name": cfg.loss_key,
        "paradigm": "per_text",
        "loss_params": loss_params,
        "has_train_head": spec.has_train_head,
        "uses_frozen_etf": spec.uses_frozen_etf,
        "dataset": str(DATA_PATH.name),
        "val_mode": args.val_mode,
        "val_frac": args.val_frac,
        "split_seed": args.split_seed,
        "split_stats": split_stats,
        "tokenizer_name": TOKENIZER_NAME,
        "vocab_size": vocab_size,
        "embed_dim": EMBED_DIM,
        "active_token_count": int(len(active_token_ids)),
        "seed": args.seed,
        "device": str(device),
        "epochs": best_epoch if use_es else epochs_ran,
        "max_epochs": args.epochs,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch if use_es else epochs_ran,
        "stopped_early": stopped_early,
        "early_stopping": {
            "enabled": use_es,
            "metric": args.es_metric if use_es else None,
            "patience": args.patience if use_es else 0,
            "min_delta": args.min_delta if use_es else 0.0,
            "best_score": best_score if use_es else None,
        },
        "total_optimizer_steps": total_steps,
        "train_time_sec": total_train_time,
        "optimizer": "adamw",
        "optimizer_params": optimizer_params,
        "models": models,
        "history": history,
        "train_sim_matrices_per_epoch": train_stack,
        "val_sim_matrices_per_epoch": val_stack,
        "official_val_sim_matrices_per_epoch": official_val_stack,
        "train_val_cross_sim_per_epoch": cross_stack,
        "sim_matrices_per_epoch": val_stack,
        "etf_matrix": etf_M_cpu,
        "summary_record": summary_record,
        "cli_args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    torch.save(checkpoint, out_ckpt)

    heatmap_path, curves_path = save_lstm_plots(
        train_sim=final_tr_sim.numpy(),
        val_sim=final_va_sim.numpy(),
        models=models,
        history=history,
        cfg=cfg,
        max_epochs=args.epochs,
        split_stats=split_stats,
        out_plots_dir=args.out_plots_dir,
        show=args.show,
        run_stem=run_stem,
        best_epoch=best_epoch if use_es else None,
    )

    print(
        f"Finished {run_stem} in {total_train_time:.1f}s ({total_steps} steps) "
        f"-> {out_ckpt.name}"
    )
    print(f"  Plots: {heatmap_path.name}, {curves_path.name}")
    return summary_record


def write_lstm_reports(
    records: List[Dict[str, Any]],
    out_plots_dir: Path,
    report_prefix: str,
) -> Tuple[Path, Path, Path]:
    out_plots_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_plots_dir / f"{report_prefix}_summary.json"
    csv_path = out_plots_dir / f"{report_prefix}_summary.csv"
    md_path = out_plots_dir / f"{report_prefix}_report.md"

    sorted_recs = sorted(
        records, key=lambda r: r["eval_centroid_val"]["balanced_acc"], reverse=True
    )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sorted_recs, f, indent=2)

    rows: List[Dict[str, Any]] = []
    for r in sorted_recs:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        e_va = r["eval_etf_val"] or {}
        e_off = r["eval_etf_official_val"] or {}
        p_va = r["eval_linear_probe_val"] or {}
        p_off = r["eval_linear_probe_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        rows.append(
            {
                "run_stem": r["run_stem"],
                "direction": r["direction"],
                "param_name": r["param_name"],
                "loss_key": r["loss_key"],
                "in_proj_dim": r["in_proj_dim"],
                "hidden_size": r["hidden_size"],
                "num_layers": r["num_layers"],
                "dropout": r["dropout"],
                "lstm_num_params": r["lstm_num_params"],
                "emb_lr": r["emb_lr"],
                "lstm_lr": r["lstm_lr"],
                "best_epoch": r["best_epoch"],
                "epochs_ran": r["epochs_ran"],
                "train_time_sec": r["train_time_sec"],
                "val_top1_cent": c_va["top1_acc"],
                "val_macro_f1_cent": c_va["macro_f1"],
                "val_bal_acc_cent": c_va["balanced_acc"],
                "off_macro_f1_cent": c_off.get("macro_f1"),
                "off_bal_acc_cent": c_off.get("balanced_acc"),
                "val_macro_f1_etf": e_va.get("macro_f1"),
                "val_bal_acc_etf": e_va.get("balanced_acc"),
                "off_bal_acc_etf": e_off.get("balanced_acc"),
                "val_macro_f1_probe": p_va.get("macro_f1"),
                "val_bal_acc_probe": p_va.get("balanced_acc"),
                "off_bal_acc_probe": p_off.get("balanced_acc"),
                "lab6_acc": c_va["lab6_acc"],
                "within_fam_acc": c_va["within_fam_acc"],
                "high_sim_pair_acc": c_va["high_sim_pair_acc"],
                "minority6_f1": c_va["minority6_f1"],
                "compactness": c_va["compactness"],
                "passage_margin": c_va["passage_margin"],
                "val_etf_rms": va_s["etf_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "align_mean": al["self_sim_mean"],
                "align_min": al["self_sim_min"],
                "align_top1_hits": al["top1_hits"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    lines: List[str] = [
        "# Experiment #5 Extension Report — Normal LSTM vs Bidirectional LSTM (12 Models)",
        "",
        "- **Architecture**: `nn.Embedding(151665, 768)` -> `ResidualLSTMBlock (in_proj -> (Bi)LSTM -> out_proj + residual)` -> `Masked Mean Pool` -> `L2 Norm`",
        "- **Grid**: `2 directions (lstm, bilstm)` × `3 param configs (small_bn128_1L, med_bn256_1L, deep_bn128_2L)` × `2 losses (cosface, etf_dr_cosface)`",
        "- **Reference Baselines**: Exp #4 `cosface` mean (`47.74%` Val Bal, `48.24%` Off-Val Bal, `0.454` LB); Exp #5 `cosface + Conv1d(dw_k3)` (`47.79%` Val Bal, `48.23%` Off-Val Bal, `0.458` LB).",
        "",
        "## 1. Leaderboard (Ranked by Nearest-Centroid Val Balanced Accuracy)",
        "",
        "| Rank | Dir | Param Config | Loss | Params | Ep | Val Top-1 | Val F1 (Δ Exp4) | Val Bal-Acc | Off-Val F1 | Off-Val Bal | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Margin | Align (Min) |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(sorted_recs, 1):
        ref = EXP4_MEAN_REFERENCE.get(r["loss_key"], {})
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        al = r["train_val_align"]
        d_f1 = _fmt_delta_pp(c_va["macro_f1"], ref.get("val_f1_cent"))
        lines.append(
            f"| {rank} | `{r['direction']}` | `{r['param_name']}` | `{r['loss_key']}` | "
            f"{r['lstm_num_params']:,d} | {r['best_epoch']}/{r['epochs_ran']} | "
            f"{_fmt_pct(c_va['top1_acc'])} | {_fmt_pct(c_va['macro_f1'])} ({d_f1}) | "
            f"**{_fmt_pct(c_va['balanced_acc'])}** | {_fmt_pct(c_off.get('macro_f1'))} | "
            f"{_fmt_pct(c_off.get('balanced_acc'))} | {_fmt_pct(c_va['lab6_acc'])} | "
            f"{_fmt_pct(c_va['high_sim_pair_acc'])} | {_fmt_pct(c_va['within_fam_acc'])} | "
            f"{_fmt_pct(c_va['minority6_f1'])} | {c_va['passage_margin']:+.4f} | "
            f"{al['self_sim_mean']:+.3f} ({al['self_sim_min']:+.3f}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Scoring Head Comparison (Centroid vs Frozen ETF M vs Linear Probe)",
            "",
            "| Run Stem | Centroid Val Bal | Centroid Off Bal | ETF M Val Bal | ETF M Off Bal | Linear Probe Val Bal | Linear Probe Off Bal |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sorted_recs:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        e_va = r["eval_etf_val"] or {}
        e_off = r["eval_etf_official_val"] or {}
        p_va = r["eval_linear_probe_val"] or {}
        p_off = r["eval_linear_probe_official_val"] or {}
        lines.append(
            f"| `{r['run_stem']}` | {_fmt_pct(c_va['balanced_acc'])} | "
            f"{_fmt_pct(c_off.get('balanced_acc'))} | {_fmt_pct(e_va.get('balanced_acc'))} | "
            f"{_fmt_pct(e_off.get('balanced_acc'))} | {_fmt_pct(p_va.get('balanced_acc'))} | "
            f"{_fmt_pct(p_off.get('balanced_acc'))} |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, csv_path, md_path


def print_lstm_table(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 136)
    print("EXPERIMENT #5 LSTM EXTENSION SUMMARY (2 Directions x 3 Param Configs x 2 Losses)")
    print("=" * 136)
    header = (
        f"{'Run Stem':54s} | {'Ep':>5s} | {'Val F1(C)':>9s} | {'Val Bal(C)':>10s} | "
        f"{'Off F1(C)':>9s} | {'Off Bal(C)':>10s} | {'Val Bal(M)':>10s} | {'Val Bal(L)':>10s}"
    )
    print(header)
    print("-" * len(header))
    for r in sorted(records, key=lambda x: x["eval_centroid_val"]["balanced_acc"], reverse=True):
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        e_va = r["eval_etf_val"] or {}
        p_va = r["eval_linear_probe_val"] or {}
        ep_s = f"{r['best_epoch']}/{r['epochs_ran']}"
        print(
            f"{r['run_stem'][:54]:54s} | {ep_s:>5s} | "
            f"{_fmt_pct(c_va['macro_f1']):>9s} | {_fmt_pct(c_va['balanced_acc']):>10s} | "
            f"{_fmt_pct(c_off.get('macro_f1')):>9s} | {_fmt_pct(c_off.get('balanced_acc')):>10s} | "
            f"{_fmt_pct(e_va.get('balanced_acc')):>10s} | {_fmt_pct(p_va.get('balanced_acc')):>10s}"
        )
    print("=" * 136)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #5 LSTM Extension: Sequentially train & score 12 models "
            "(2 directions [lstm, bilstm] x 3 param configs x 2 losses [cosface, etf_dr_cosface])."
        )
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=list(DIRECTION_CHOICES) + ["all"],
        default=["all"],
        help="LSTM directions to run (default: all -> lstm, bilstm).",
    )
    parser.add_argument(
        "--param-configs",
        nargs="+",
        choices=list(PARAM_CONFIG_CHOICES) + ["all"],
        default=["all"],
        help="Param configs per direction (default: all -> small_bn128_1L, med_bn256_1L, deep_bn128_2L).",
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=list(LOSS_CHOICES) + ["all"],
        default=["all"],
        help="Losses to run (default: all -> cosface, etf_dr_cosface).",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument(
        "--es-metric",
        type=str.lower,
        choices=["val_passage_macro_f1", "val_passage_balanced_acc", "val_passage_top1_acc"],
        default="val_passage_macro_f1",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--micro-batch-size", type=int, default=DEFAULT_MICRO_BATCH_SIZE)
    parser.add_argument(
        "--max-tokens-per-microbatch",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_MICROBATCH,
    )
    parser.add_argument("--eval-max-tokens", type=int, default=DEFAULT_EVAL_MAX_TOKENS)
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--mps-cache-limit-gb", type=float, default=DEFAULT_MPS_CACHE_LIMIT_GB)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--cosface-scale", type=float, default=DEFAULT_COSFACE_SCALE)
    parser.add_argument("--cosface-margin", type=float, default=DEFAULT_COSFACE_MARGIN)
    parser.add_argument("--etf-dr-weight", type=float, default=DEFAULT_ETF_DR_WEIGHT)
    parser.add_argument("--dtype", type=str.lower, choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--device", type=str.lower, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--probe-patience", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-linear-probe", action="store_true")
    parser.add_argument("--val-mode", choices=["prompt_group", "official"], default="prompt_group")
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--no-device-csr",
        action="store_true",
        help="Keep CSR tensors on CPU instead of preloading (~215 MB) onto GPU/MPS.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional explicit path to pre-tokenized passages_*.pt cache (ideal for Colab/Drive).",
    )
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--report-prefix", type=str, default="experiment_5_lstm")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if checkpoint already exists (default reuses existing checkpoints).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def resolve_lstm_plan(args: argparse.Namespace) -> List[LSTMRunConfig]:
    dirs: List[str] = []
    for d in args.directions:
        if d == "all":
            for x in DIRECTION_CHOICES:
                if x not in dirs:
                    dirs.append(x)
        elif d not in dirs:
            dirs.append(d)

    pconfigs: List[str] = []
    for p in args.param_configs:
        if p == "all":
            for x in PARAM_CONFIG_CHOICES:
                if x not in pconfigs:
                    pconfigs.append(x)
        elif p not in pconfigs:
            pconfigs.append(p)

    losses: List[str] = []
    for l in args.losses:
        if l == "all":
            for x in LOSS_CHOICES:
                if x not in losses:
                    losses.append(x)
        elif l not in losses:
            losses.append(l)

    # Order fastest-first: by param config (small -> med -> deep), then direction (lstm -> bilstm), then loss
    plan: List[LSTMRunConfig] = []
    for pname in pconfigs:
        for d in dirs:
            for lk in losses:
                plan.append(
                    LSTMRunConfig(
                        direction=d,
                        param_name=pname,
                        loss_key=lk,
                        cosface_scale=args.cosface_scale,
                        cosface_margin=args.cosface_margin,
                        etf_dr_weight=args.etf_dr_weight,
                    )
                )
    return plan


def print_lstm_plan(plan: List[LSTMRunConfig], args: argparse.Namespace) -> None:
    print(f"\nExperiment #5 LSTM Sequential Plan ({len(plan)} run(s)):")
    header = (
        f"  {'#':>2s} | {'Status':7s} | {'Dir':6s} | {'Param Config':14s} | {'Loss':14s} | "
        f"{'In->H (L)':13s} | {'Drop':>4s} | {'EmbLR':>5s} | {'LstmLR':>6s} | {'Params':>9s} | Run Stem"
    )
    print(header)
    print("  " + "-" * (len(header) + 28))
    for i, cfg in enumerate(plan, 1):
        ps = cfg.param_spec
        stem = build_lstm_run_stem(cfg, args)
        ckpt = args.out_dir / f"{stem}_embedder.pt"
        status = "REUSE" if (ckpt.exists() and not args.force) else ("RETRAIN" if ckpt.exists() else "TRAIN")
        n_params = build_lstm_block(cfg, EMBED_DIM).num_parameters()
        shape_s = f"{ps.in_proj_dim}->{ps.hidden_size} ({ps.num_layers}L)"
        print(
            f"  {i:2d} | {status:7s} | {cfg.direction:6s} | {ps.name:14s} | {cfg.loss_key:14s} | "
            f"{shape_s:13s} | {ps.dropout:4.1f} | {ps.emb_lr:5.0e} | {ps.lstm_lr:6.0e} | {n_params:9,d} | {stem}"
        )


def main() -> None:
    args = parse_args()
    args.skip_existing = not args.force

    plan = resolve_lstm_plan(args)
    print_lstm_plan(plan, args)

    if args.dry_run:
        print("\n[DRY RUN] Exiting without training.")
        return

    if args.cache_path is not None:
        print(f"Loading cached tokenized passages from explicit --cache-path: {args.cache_path}")
        cache = load_pt(args.cache_path)
    else:
        cache = load_or_build_passage_cache(
            val_mode=args.val_mode,
            val_frac=args.val_frac,
            split_seed=args.split_seed,
            use_cache=not args.no_cache,
        )

    device = resolve_device(args.device, uses_conv=True)
    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None
    if not args.no_device_csr and device.type in ("cuda", "mps"):
        t_dev = time.perf_counter()
        dev_csrs = {
            "train": DeviceCSR(cache["train_csr"], device),
            "val": DeviceCSR(cache["val_csr"], device),
            "official_val": (
                DeviceCSR(cache["official_val_csr"], device)
                if cache.get("official_val_csr") is not None
                else None
            ),
        }
        total_mb = (
            sum(
                c.flat_ids.nbytes + c.offsets.nbytes + c.labels.nbytes
                for c in dev_csrs.values()
                if c is not None
            )
            / (1024 ** 2)
        )
        print(
            f"Preloaded train/val/official_val CSR directly onto {device} "
            f"({total_mb:.1f} MB in {time.perf_counter() - t_dev:.2f}s)"
        )

    records: List[Dict[str, Any]] = []
    for i, cfg in enumerate(plan, 1):
        print(f"\n>>> Starting LSTM Run {i}/{len(plan)}: {build_lstm_run_stem(cfg, args)}")
        records.append(run_lstm_experiment(cfg, args, cache, dev_csrs=dev_csrs))

    json_path, csv_path, md_path = write_lstm_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print_lstm_table(records)
    print("\nSaved Experiment #5 LSTM outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
