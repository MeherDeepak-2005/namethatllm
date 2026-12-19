"""Experiment #6 (Optimized Baseline Precision): RoPE after Embedding + Residual DWConv1D (+ optional ECA).

Architecture:
  token_ids (B, L)
    -> nn.Embedding(151665, 768) in FP32 (baseline precision)
    -> RotaryPositionalEmbedding1D(base=10000, layout=interleaved)
    -> Mask padding to 0
    -> Residual DWConv1D (dw_k3, k=3, groups=768) [+ ECA(inside_residual, k=5)]
    -> Masked Mean Pooling -> L2 Normalization -> CosFace (s=20, m=0.2)

Runtime optimizations retained: GPU CSR preload, token-budget length-sorted
microbatches, fused AdamW, prewarmed RoPE caches, optional weight-delta logging,
and skipped epoch-zero evaluation. CUDA convolution retains mixed precision.

Defaults restore FP32 embeddings/masks/RoPE and exact epoch centroids. Native
reduced precision and running centroids are opt-in and may change results.
Compilation remains opt-in because fusion can change floating-point rounding.

All checkpoints/reports default to separate experiment_6_optimized directories.
The original 0.467 checkpoint and export scripts are not modified. Retraining
has no guaranteed leaderboard score.

Run:
    python experiments/experiment_6/experiment_6_optimized.py \
      --variants dw_k3_eca_in --dtype bf16 --skip-linear-probe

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
EXP5_DIR = SCRIPT_DIR.parent / "experiment_5"
for _p in (str(SCRIPT_DIR), str(EXP5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiment_5 import (  # noqa: E402
    DATA_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_COSFACE_MARGIN,
    DEFAULT_COSFACE_SCALE,
    DEFAULT_CUDA_EVAL_BATCH_SIZE,
    DEFAULT_CUDA_EVAL_MAX_TOKENS,
    DEFAULT_CUDA_MAX_TOKENS_PER_MICROBATCH,
    DEFAULT_CUDA_MICRO_BATCH_SIZE,
    DEFAULT_EPOCHS,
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
    ROOT_DIR,
    SEED,
    SPLIT_SEED,
    TOKENIZER_NAME,
    VAL_FRAC,
    DeviceCSR,
    ECABlock1D,
    _conv1d_bld_mps,
    _fmt_delta_pp,
    _fmt_float_tag,
    _fmt_pct,
    build_pair_masks_np,
    compute_centroids_from_encoded,
    compute_cross_alignment,
    compute_eca_kernel_size,
    cuda_autocast,
    empty_device_cache,
    evaluate_scores_4axis,
    family_of,
    iter_cuda_sorted_microbatches,
    iter_fixed_shape_batches,
    load_or_build_passage_cache,
    load_pt,
    make_cuda_grad_scaler,
    preload_device_csrs,
    resolve_compute_dtype,
    resolve_device,
    slice_csr_padded_batch,
    summarize_sim_np,
    train_linear_probe,
)

MODELS_DIR = ROOT_DIR / "models" / "experiment_6_optimized"
PLOTS_DIR = ROOT_DIR / "plots" / "experiment_6_optimized"

DEFAULT_ROPE_BASE = 10000.0
ROPE_LAYOUT_CHOICES = ("interleaved", "half")
DEFAULT_ROPE_LAYOUT = "interleaved"

# Experiment #5 matched baselines (no RoPE) for direct delta reporting
EXP5_BASELINE_REFERENCE: Dict[str, Dict[str, Optional[float]]] = {
    "dw_k3_no_eca": {
        "label": "Exp #5 cosface + dw_k3 (no RoPE, no ECA)",
        "val_top1_cent": None,
        "val_f1_cent": None,
        "val_bal_cent": 0.4779,
        "off_f1_cent": None,
        "off_bal_cent": 0.4823,
        "public_lb": 0.458,
    },
    "dw_k3_eca_in": {
        "label": "Exp #5 cosface + dw_k3 + ECA(in, k=5) (no RoPE)",
        "val_top1_cent": 0.49611544348079584,
        "val_f1_cent": 0.4605484005265211,
        "val_bal_cent": 0.4784813437573053,
        "off_f1_cent": 0.46965208706103784,
        "off_bal_cent": 0.48607918263090677,
        "public_lb": 0.456,
    },
}


# ==============================================================================
# TERMINAL DECORATORS (Clean Unicode framing, zero ANSI escape pollution)
# ==============================================================================


class TermUI:
    """Compact terminal formatting helpers for readable local & Colab logs."""

    WIDTH = 114

    @classmethod
    def banner(cls, title: str) -> None:
        inner = f" {title} "
        side = max(4, (cls.WIDTH - len(inner) - 2) // 2)
        rem = max(0, cls.WIDTH - len(inner) - 2 - 2 * side)
        print(f"\n◈{'━' * side}{inner}{'━' * (side + rem)}◈", flush=True)

    @classmethod
    def card_open(cls, title: str) -> None:
        head = f"╭─ ✦ {title} "
        fill = max(2, cls.WIDTH - len(head) - 1)
        print(f"\n{head}{'─' * fill}╮", flush=True)

    @classmethod
    def card_row(cls, label: str, value: str) -> None:
        content = f"  {label:<15s}: {value}"
        if len(content) <= cls.WIDTH - 2:
            pad = cls.WIDTH - 2 - len(content)
            print(f"│{content}{' ' * pad}│", flush=True)
        else:
            print(f"│{content}", flush=True)

    @classmethod
    def card_close(cls) -> None:
        print(f"╰{'─' * (cls.WIDTH - 2)}╯", flush=True)

    @classmethod
    def step(cls, msg: str) -> None:
        print(f"  ▸ {msg}", flush=True)

    @classmethod
    def ok(cls, msg: str) -> None:
        print(f"  ✓ {msg}", flush=True)

    @classmethod
    def warn(cls, msg: str) -> None:
        print(f"  ▲ {msg}", flush=True)

    @classmethod
    def epoch_table_header(cls) -> None:
        hdr = (
            f"  {'Ep':>5s} │ {'Loss':>7s} │ {'Top-1':>6s} │ {'F1':>6s} │ "
            f"{'Bal':>6s} │ {'Lab-6':>6s} │ {'HiSim':>6s} │ {'WinFam':>6s} │ "
            f"{'Margin':>7s} │ {'Align':>6s} │ {'Time (tr/ev)':>13s} │ Note"
        )
        sep = (
            f"  {'─'*5}─┼─{'─'*7}─┼─{'─'*6}─┼─{'─'*6}─┼─"
            f"{'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─"
            f"{'─'*7}─┼─{'─'*6}─┼─{'─'*13}─┼─{'─'*10}"
        )
        print(hdr, flush=True)
        print(sep, flush=True)


# ==============================================================================
# MODEL COMPONENTS: OPTIMIZED BF16 RoPE + RESIDUAL DWCONV1D (+ ECA)
# ==============================================================================


class RotaryPositionalEmbedding1D(nn.Module):
    """Optimized Rotary Positional Embeddings (RoPE, Su et al. 2021).

    Backward-compatible with Experiment #6 export scripts while keeping the
    native compute-dtype cos/sin cache (avoids FP32 casts & extra HBM traffic under bf16/fp16).
    """

    def __init__(
        self,
        dim: int = EMBED_DIM,
        base: float = DEFAULT_ROPE_BASE,
        layout: str = DEFAULT_ROPE_LAYOUT,
        init_max_seq_len: int = 2048,
        fp32_math: bool = True,
    ) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"RoPE requires a positive even dim, got {dim}")
        if layout not in ROPE_LAYOUT_CHOICES:
            raise ValueError(
                f"Unsupported RoPE layout '{layout}' (expected {ROPE_LAYOUT_CHOICES})"
            )

        self.dim = int(dim)
        self.base = float(base)
        self.layout = str(layout)
        self.fp32_math = bool(fp32_math)

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / float(self.dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos_cached", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0, dtype=torch.float32), persistent=False)
        self._cached_len = 0
        self._cached_dtype: torch.dtype = torch.float32
        self._build_cache(init_max_seq_len, device=inv_freq.device, target_dtype=torch.float32)

    def _build_cache(
        self,
        seq_len: int,
        device: torch.device,
        target_dtype: torch.dtype = torch.float32,
    ) -> None:
        alloc_len = max(int(seq_len), 2048)
        alloc_len = ((alloc_len + 255) // 256) * 256
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        t = torch.arange(alloc_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (alloc_len, dim // 2)
        self._cos_cached = torch.cos(freqs).unsqueeze(0).to(dtype=target_dtype)
        self._sin_cached = torch.sin(freqs).unsqueeze(0).to(dtype=target_dtype)
        self._cached_len = alloc_len
        self._cached_dtype = target_dtype

    def prewarm_cache(
        self, max_seq_len: int, device: torch.device, compute_dtype: torch.dtype
    ) -> None:
        """Pre-allocate cos/sin cache on target device & dtype before training."""
        target_dtype = torch.float32 if self.fp32_math else compute_dtype
        self._build_cache(max_seq_len, device=device, target_dtype=target_dtype)

    def _get_cos_sin(
        self,
        seq_len: int,
        device: torch.device,
        target_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
            if (
                seq_len > self._cached_len
                or self._cos_cached.device != device
                or self._cached_dtype != target_dtype
                or self._cos_cached.numel() == 0
            ):
                self._build_cache(seq_len, device=device, target_dtype=target_dtype)
        return self._cos_cached[:, :seq_len, :], self._sin_cached[:, :seq_len, :]

    def forward(self, x_bld: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to token embeddings of shape (B, L, D)."""
        _, L, D = x_bld.shape
        if D != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {D}")
        orig_dtype = x_bld.dtype
        math_dtype = torch.float32 if self.fp32_math else orig_dtype
        cos, sin = self._get_cos_sin(L, device=x_bld.device, target_dtype=math_dtype)
        xr = x_bld.float() if (self.fp32_math and orig_dtype != torch.float32) else x_bld

        if self.layout == "interleaved":
            x_even = xr[..., 0::2]
            x_odd = xr[..., 1::2]
            out_even = x_even * cos - x_odd * sin
            out_odd = x_even * sin + x_odd * cos
            out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
        else:
            half = D // 2
            x1 = xr[..., :half]
            x2 = xr[..., half:]
            out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

        return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "base": self.base,
            "layout": self.layout,
            "fp32_math": self.fp32_math,
            "position": "after_embedding",
            "num_parameters": self.num_parameters(),
        }


class RoPEResidualConv1DBlock(nn.Module):
    """Residual Depthwise Conv1D (`dw_k3`) block with optional ECA.

    State-dict keys (`conv.weight`, `conv.bias`, `eca.conv.weight`) match Experiment #5's
    `ResidualConv1DBlock` and Kaggle export scripts exactly.
    """

    def __init__(
        self,
        embed_dim: int,
        eca_mode: str = "none",
        eca_kernel_size: int = 0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.conv_type = "dw_k3"
        self.eca_mode = str(eca_mode)
        self.eca_kernel_size = int(eca_kernel_size)

        self.conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim
        )
        self.eca: Optional[ECABlock1D] = (
            ECABlock1D(channels=embed_dim, kernel_size=self.eca_kernel_size)
            if self.eca_mode != "none"
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x * mask
        h = F.gelu(self.conv(x))
        if self.eca is None:
            return (x + h) * mask
        if self.eca_mode == "inside_residual":
            return x + self.eca(h * mask, mask, lengths)
        if self.eca_mode == "post_residual":
            return self.eca((x + h) * mask, mask, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")

    def forward_bld(
        self,
        x_bld: torch.Tensor,
        mask_bl1: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_bld = x_bld * mask_bl1
        h = F.gelu(_conv1d_bld_mps(x_bld, self.conv, 1, 1))
        if self.eca is None:
            return (x_bld + h) * mask_bl1
        if self.eca_mode == "inside_residual":
            return x_bld + self.eca.forward_bld(h * mask_bl1, mask_bl1, lengths)
        if self.eca_mode == "post_residual":
            return self.eca.forward_bld((x_bld + h) * mask_bl1, mask_bl1, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict[str, Any]:
        return {
            "conv_type": self.conv_type,
            "embed_dim": self.embed_dim,
            "residual": True,
            "activation": "gelu",
            "eca_mode": self.eca_mode,
            "eca_kernel_size": self.eca.kernel_size if self.eca is not None else 0,
            "eca_num_parameters": self.eca.num_parameters() if self.eca is not None else 0,
            "num_parameters": self.num_parameters(),
        }


class RoPEConvSequenceEncoder(nn.Module):
    """Post-embedding sequence encoder: RoPE -> Residual DWConv1D (+ECA) -> Masked MeanPool -> L2Norm."""

    def __init__(
        self,
        rope: RotaryPositionalEmbedding1D,
        conv_block: RoPEResidualConv1DBlock,
    ) -> None:
        super().__init__()
        self.rope = rope
        self.conv_block = conv_block

    def forward(
        self,
        x_bld: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        if x_bld.device.type == "mps":
            mask_bl1 = mask.transpose(1, 2)
            x_rot = self.rope(x_bld)
            y_bld = self.conv_block.forward_bld(x_rot, mask_bl1, lengths)
            h = y_bld.sum(dim=1, dtype=torch.float32) / lengths.clamp(min=1.0)
            return F.normalize(h, p=2, dim=1)

        x_rot = self.rope(x_bld).permute(0, 2, 1)
        y = self.conv_block(x_rot, mask, lengths)
        h = y.sum(dim=2, dtype=torch.float32) / lengths.clamp(min=1.0)
        return F.normalize(h, p=2, dim=1)


# ==============================================================================
# COSFACE HEAD & LOSS (PURE ORIGINAL EXP #6 OBJECTIVE)
# ==============================================================================


class CosineClassificationHead(nn.Module):
    """Normalized cosine head for CosFace (discarded at eval; nearest train centroid used)."""

    def __init__(
        self,
        n_classes: int,
        embed_dim: int,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        self.n_classes = int(n_classes)
        self.embed_dim = int(embed_dim)
        gen = torch.Generator(device="cpu").manual_seed(seed + 2000)
        w_init = F.normalize(
            torch.randn(self.n_classes, self.embed_dim, generator=gen),
            p=2,
            dim=1,
        )
        self.weight = nn.Parameter(w_init)

    def cosine_scores(self, z: torch.Tensor) -> torch.Tensor:
        w_norm = F.normalize(self.weight.float(), p=2, dim=1)
        return z.float() @ w_norm.T


def compute_cosface_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    head: CosineClassificationHead,
    scale: float,
    margin: float,
) -> torch.Tensor:
    """Standard unweighted CosFace loss (exact match to 0.467 LB baseline)."""
    cos_sim = head.cosine_scores(z)
    target_mask = F.one_hot(y, num_classes=cos_sim.size(1)).to(cos_sim.dtype)
    logits = scale * (cos_sim - target_mask * margin)
    return F.cross_entropy(logits, y)


# ==============================================================================
# RUN CONFIG & RUN STEM
# ==============================================================================


@dataclass(frozen=True)
class RoPERunConfig:
    variant_id: str
    layer_desc: str
    conv_config: str = "dw_k3"
    eca_mode: str = "none"
    eca_kernel_size: int = 0
    rope_base: float = DEFAULT_ROPE_BASE
    rope_layout: str = DEFAULT_ROPE_LAYOUT
    rope_fp32: bool = True
    pooling: str = "mean"
    lr: float = DEFAULT_LR
    conv_lr: float = DEFAULT_LR
    eca_lr: float = DEFAULT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    cosface_scale: float = DEFAULT_COSFACE_SCALE
    cosface_margin: float = DEFAULT_COSFACE_MARGIN

    @property
    def effective_eca_lr(self) -> float:
        return float(self.eca_lr)


VARIANT_SPECS: Dict[str, Tuple[str, str]] = {
    "dw_k3_no_eca": (
        "none",
        "Embedding -> RoPE -> ResidualConv1D(dw_k3) -> MeanPool",
    ),
    "dw_k3_eca_in": (
        "inside_residual",
        "Embedding -> RoPE -> ResidualConv1D(dw_k3) + ECA(inside_residual) -> MeanPool",
    ),
}
DEFAULT_VARIANTS: Tuple[str, ...] = ("dw_k3_no_eca", "dw_k3_eca_in")


def build_rope_run_stem(cfg: RoPERunConfig, args: argparse.Namespace) -> str:
    use_es = args.patience > 0
    es_tag = f"_es{args.patience}" if use_es else ""
    base_tag = (
        f"b{int(cfg.rope_base)}"
        if float(cfg.rope_base).is_integer()
        else f"b{_fmt_float_tag(cfg.rope_base)}"
    )
    rope_tag = (
        f"rope_{base_tag}"
        if cfg.rope_layout == "interleaved"
        else f"rope_{cfg.rope_layout}_{base_tag}"
    )

    parts = ["cosface", cfg.pooling, rope_tag, f"conv_{cfg.conv_config}"]
    if cfg.eca_mode != "none":
        k_eff = (
            cfg.eca_kernel_size
            if cfg.eca_kernel_size > 0
            else compute_eca_kernel_size(EMBED_DIM)
        )
        eca_short = "eca_in" if cfg.eca_mode == "inside_residual" else "eca_post"
        parts.append(f"{eca_short}_k{k_eff}")
    parts.append(f"adamw_e{args.epochs}{es_tag}")

    if not math.isclose(cfg.lr, DEFAULT_LR, rel_tol=1e-9):
        parts.append(f"lr{_fmt_float_tag(cfg.lr)}")
    if not math.isclose(cfg.conv_lr, cfg.lr, rel_tol=1e-9):
        parts.append(f"clr{_fmt_float_tag(cfg.conv_lr)}")
    if cfg.eca_mode != "none" and not math.isclose(
        cfg.effective_eca_lr, cfg.conv_lr, rel_tol=1e-9
    ):
        parts.append(f"elr{_fmt_float_tag(cfg.effective_eca_lr)}")
    if not math.isclose(cfg.weight_decay, DEFAULT_WEIGHT_DECAY, rel_tol=1e-9):
        parts.append(f"wd{_fmt_float_tag(cfg.weight_decay)}")
    if not math.isclose(cfg.cosface_scale, DEFAULT_COSFACE_SCALE, rel_tol=1e-9):
        parts.append(f"s{_fmt_float_tag(cfg.cosface_scale)}")
    if not math.isclose(cfg.cosface_margin, DEFAULT_COSFACE_MARGIN, rel_tol=1e-9):
        parts.append(f"m{_fmt_float_tag(cfg.cosface_margin)}")

    eff_dtype = args.dtype
    if eff_dtype == "auto":
        dev_tmp = resolve_device(args.device, uses_conv=True)
        dt_tmp = resolve_compute_dtype("auto", dev_tmp)
        eff_dtype = {
            torch.float32: "fp32",
            torch.float16: "fp16",
            torch.bfloat16: "bf16",
        }.get(dt_tmp, "fp32")
    if eff_dtype != "fp32":
        parts.append(eff_dtype)
    parts.append("baselineprec" if cfg.rope_fp32 else "nativeprec")
    parts.append("exactcent" if args.exact_epoch_centroids else "runningcent")
    parts.append(args.val_mode)
    return "_".join(parts)


# ==============================================================================
# FORWARD & ENCODING ENGINE (NATIVE BF16/FP16 + OPTIONAL TORCH.COMPILE)
# ==============================================================================


def forward_passages_rope_conv(
    active_weight: torch.Tensor,
    seq_encoder: nn.Module,
    ids_padded: torch.Tensor,
    mask: torch.Tensor,
    lengths: torch.Tensor,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Preserve FP32 embeddings/RoPE; AMP still accelerates CUDA convolution."""
    raw_encoder = getattr(seq_encoder, "_orig_mod", seq_encoder)
    preserve_fp32 = raw_encoder.rope.fp32_math

    def encode() -> torch.Tensor:
        x_bld = F.embedding(ids_padded, active_weight)
        if preserve_fp32:
            # A cast to BF16 before FP32 RoPE would already discard precision.
            return seq_encoder(x_bld.float(), mask.float(), lengths)
        return seq_encoder(x_bld.to(dtype=compute_dtype), mask.to(dtype=compute_dtype), lengths)

    if active_weight.device.type == "cuda":
        with cuda_autocast(compute_dtype):
            return encode()
    return encode()


@torch.no_grad()
def encode_split_rope(
    active_weight: torch.Tensor,
    seq_encoder: nn.Module,
    csr: Dict[str, torch.Tensor],
    batch_size: int,
    compute_dtype: torch.dtype = torch.float32,
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    mps_cache_limit_gb: float = DEFAULT_MPS_CACHE_LIMIT_GB,
    dev_csr: Optional[DeviceCSR] = None,
    return_on_device: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = active_weight.device
    D = active_weight.size(1)
    was_training = seq_encoder.training
    seq_encoder.eval()

    if dev_csr is not None and dev.type == "cuda":
        n = dev_csr.n_passages
        order_gpu, slices = dev_csr.get_sorted_eval_plan(
            max_batch_size=batch_size,
            max_tokens=eval_max_tokens,
            align_l=8,
        )
        out_dev = torch.empty((n, D), device=dev, dtype=torch.float32)
        for s, e, l_max in slices:
            idx_t = order_gpu[s:e]
            ids_pad, mask_t, lens_t, _ = dev_csr.slice_padded_batch_gpu(
                idx_t=idx_t,
                l_max=l_max,
                include_labels=False,
            )
            z_b = forward_passages_rope_conv(
                active_weight=active_weight,
                seq_encoder=seq_encoder,
                ids_padded=ids_pad,
                mask=mask_t,
                lengths=lens_t,
                compute_dtype=compute_dtype,
            )
            out_dev.index_copy_(0, idx_t, z_b)
        if was_training:
            seq_encoder.train()
        if return_on_device:
            return out_dev, dev_csr.labels
        return out_dev.cpu(), csr["labels"].clone()

    flat = csr["flat_ids"].numpy()
    off = csr["offsets"].numpy()
    labels = csr["labels"].clone()
    n = len(labels)
    out = torch.empty((n, D), dtype=torch.float32)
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
        z_b = forward_passages_rope_conv(
            active_weight=active_weight,
            seq_encoder=seq_encoder,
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
        seq_encoder.train()
    if return_on_device:
        return out.to(dev), labels.to(dev)
    return out, labels


@torch.no_grad()
def compute_split_centroids_rope(
    active_weight: torch.Tensor,
    seq_encoder: nn.Module,
    csr: Dict[str, torch.Tensor],
    n_classes: int,
    batch_size: int,
    compute_dtype: torch.dtype = torch.float32,
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    mps_cache_limit_gb: float = DEFAULT_MPS_CACHE_LIMIT_GB,
    dev_csr: Optional[DeviceCSR] = None,
    return_on_device: bool = False,
) -> torch.Tensor:
    dev = active_weight.device
    D = active_weight.size(1)
    was_training = seq_encoder.training
    seq_encoder.eval()

    if dev_csr is not None and dev.type == "cuda":
        order_gpu, slices = dev_csr.get_sorted_eval_plan(
            max_batch_size=batch_size,
            max_tokens=eval_max_tokens,
            align_l=8,
        )
        sums = torch.zeros((n_classes, D), device=dev, dtype=torch.float32)
        counts = torch.zeros(n_classes, device=dev, dtype=torch.float32)
        for s, e, l_max in slices:
            idx_t = order_gpu[s:e]
            ids_pad, mask_t, lens_t, y_b_dev = dev_csr.slice_padded_batch_gpu(
                idx_t=idx_t,
                l_max=l_max,
                include_labels=True,
            )
            assert y_b_dev is not None
            z_b = forward_passages_rope_conv(
                active_weight=active_weight,
                seq_encoder=seq_encoder,
                ids_padded=ids_pad,
                mask=mask_t,
                lengths=lens_t,
                compute_dtype=compute_dtype,
            )
            sums.index_add_(0, y_b_dev, z_b)
            counts.index_add_(0, y_b_dev, torch.ones_like(y_b_dev, dtype=torch.float32))
        if was_training:
            seq_encoder.train()
        cent = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)
        return cent if return_on_device else cent.cpu()

    flat = csr["flat_ids"].numpy()
    off = csr["offsets"].numpy()
    labels_np = csr["labels"].numpy()
    n = len(labels_np)
    lengths_all = dev_csr.lengths_np if dev_csr is not None else (off[1:] - off[:-1])
    use_fixed = dev.type == "mps"
    all_idx = np.arange(n, dtype=np.int64)

    sums = torch.zeros((n_classes, D), dtype=torch.float32)
    counts = torch.zeros(n_classes, dtype=torch.float32)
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
        z_b = forward_passages_rope_conv(
            active_weight=active_weight,
            seq_encoder=seq_encoder,
            ids_padded=ids_pad,
            mask=mask_t,
            lengths=lens_t,
            compute_dtype=compute_dtype,
        )[:b_real].cpu()
        y_b = torch.from_numpy(labels_np[idx].astype(np.int64))
        sums.index_add_(0, y_b, z_b)
        counts.index_add_(0, y_b, torch.ones_like(y_b, dtype=torch.float32))
        del ids_pad, mask_t, lens_t, z_b
        if mps_cache_limit_gb > 0.0:
            empty_device_cache(dev, mps_cache_limit_gb)

    empty_device_cache(dev)
    if was_training:
        seq_encoder.train()
    cent = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)
    return cent.to(dev) if return_on_device else cent


# ==============================================================================
# PLOTTING
# ==============================================================================


def save_exp6_plots(
    train_sim: np.ndarray,
    val_sim: np.ndarray,
    models: List[str],
    history: List[Dict[str, Any]],
    cfg: RoPERunConfig,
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

    eca_label = ""
    if cfg.eca_mode != "none":
        k_eff = (
            cfg.eca_kernel_size
            if cfg.eca_kernel_size > 0
            else compute_eca_kernel_size(EMBED_DIM)
        )
        eca_label = f"+ECA({cfg.eca_mode},k={k_eff})"
    arch_label = f"RoPE(b={int(cfg.rope_base)}) + Conv1D({cfg.conv_config}{eca_label}) + mean"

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
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7)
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
        if best_epoch is not None and history
        else f"{max_epochs} epochs"
    )
    fig.suptitle(
        f"Experiment #6 [{arch_label} | cosface] — "
        f"ADAMW(lr={cfg.lr}, conv_lr={cfg.conv_lr}, wd={cfg.weight_decay}) | {ep_desc}",
        fontsize=12.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(heatmap_path, dpi=160, bbox_inches="tight")
    if not show:
        plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig2, axes = plt.subplots(2, 3, figsize=(19, 10))
    ax_loss, ax_fam, ax_third, ax_align, ax_bar, ax_comp = axes.flat

    ax_loss.plot(ep, [h["train_obj_loss"] for h in history], label="Train CosFace Loss", linewidth=2)
    ax_loss.plot(ep, [h["val_etf_rms"] for h in history], label="Val ETF RMS", linewidth=2, linestyle="--")
    if best_epoch is not None:
        ax_loss.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch})")
    ax_loss.set_title("Objective & Val ETF RMS")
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

    conv_norms = [h.get("conv_weight_norm") or 0.0 for h in history]
    ax_third.plot(ep, conv_norms, color="#0284c7", linewidth=2.0, label="Conv1D+ECA Weight L2 Norm")
    ax_third.plot(ep, [h["emb_shift_mean"] for h in history], color="#d97706", linewidth=1.8, linestyle="--", label="Mean Centroid Shift")
    if cfg.eca_mode != "none":
        eca_norms = [h.get("eca_weight_norm") or 0.0 for h in history]
        ax_third.plot(ep, eca_norms, color="#7c3aed", linewidth=1.8, linestyle=":", label="ECA Weight L2 Norm")
    if best_epoch is not None:
        ax_third.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch})")
    ax_third.set_title("Conv1D/ECA Weight Norm & Centroid Shift")
    ax_third.set_xlabel("Epoch")
    ax_third.set_ylabel("Norm")
    ax_third.grid(True, alpha=0.3)
    ax_third.legend(fontsize=8.5)

    ax_align.plot(ep, [h["train_val_self_mean"] for h in history], label="Mean cos(u_tr, u_va)", linewidth=2)
    ax_align.plot(ep, [h["val_passage_top1_acc"] for h in history], label="Val Top-1", linewidth=2, linestyle=":")
    ax_align.plot(ep, [h["val_passage_macro_f1"] for h in history], label="Val Macro-F1", linewidth=2, linestyle="-.")
    ax_align.plot(ep, [h["val_passage_balanced_acc"] for h in history], label="Val Bal-Acc", linewidth=1.8)
    ax_align.plot(ep, [h["val_within_fam_acc"] for h in history], label="Within-Fam", linewidth=1.5, linestyle="--")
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
    ax_bar.set_title(f"Per-Model cos(u_tr, u_va) @ Epoch {bar_rec['epoch']}")
    ax_bar.set_xlabel("Cosine Similarity")
    ax_bar.set_xlim(min(0.0, min(bar_vals) - 0.05), 1.05)
    ax_bar.grid(True, axis="x", alpha=0.3)
    ax_bar.tick_params(axis="y", labelsize=8)

    ax_comp.plot(ep, [h["val_passage_compactness"] for h in history], label="Compactness", linewidth=2, color="#10b981")
    ax_comp.plot(ep, [h["val_passage_margin"] * 10.0 for h in history], label="Passage Margin x10", linewidth=1.8, linestyle="--", color="#2563eb")
    if best_epoch is not None:
        ax_comp.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2)
    ax_comp.set_title("Val Compactness & Passage Margin")
    ax_comp.set_xlabel("Epoch")
    ax_comp.set_ylabel("Value")
    ax_comp.grid(True, alpha=0.3)
    ax_comp.legend(fontsize=8.5)

    fig2.suptitle(
        f"Experiment #6 Diagnostics [{arch_label} | cosface] — "
        f"ADAMW(lr={cfg.lr}, conv_lr={cfg.conv_lr}, wd={cfg.weight_decay}) | {ep_desc}",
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


# ==============================================================================
# TRAINING & EVALUATION PIPELINE
# ==============================================================================


def run_rope_experiment(
    cfg: RoPERunConfig,
    args: argparse.Namespace,
    cache: Dict[str, Any],
    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None,
    run_idx: int = 1,
    total_runs: int = 1,
    samples_per_epoch: Optional[int] = None,
    block_factory=RoPEResidualConv1DBlock,
    freeze_embedding=False,
    initial_embedding=None,
    save_each_epoch=False,
    benchmark=None,
    loss_fn=compute_cosface_loss,
    experiment="experiment_6",
) -> Dict[str, Any]:
    use_es = args.patience > 0
    run_stem = build_rope_run_stem(cfg, args)
    out_ckpt = args.out_dir / f"{run_stem}_embedder.pt"

    if args.skip_existing and out_ckpt.exists():
        TermUI.ok(f"Reusing existing checkpoint: {out_ckpt.name}")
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
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    compute_dtype = resolve_compute_dtype(args.dtype, device)
    is_cuda = device.type == "cuda"
    eff_micro_bs = (
        args.micro_batch_size
        if args.micro_batch_size > 0
        else (DEFAULT_CUDA_MICRO_BATCH_SIZE if is_cuda else DEFAULT_MICRO_BATCH_SIZE)
    )
    eff_max_tokens = (
        args.max_tokens_per_microbatch
        if args.max_tokens_per_microbatch > 0
        else (DEFAULT_CUDA_MAX_TOKENS_PER_MICROBATCH if is_cuda else DEFAULT_MAX_TOKENS_PER_MICROBATCH)
    )
    eff_eval_max_tokens = (
        args.eval_max_tokens
        if args.eval_max_tokens > 0
        else (DEFAULT_CUDA_EVAL_MAX_TOKENS if is_cuda else DEFAULT_EVAL_MAX_TOKENS)
    )
    eval_bs = (
        args.eval_batch_size
        if args.eval_batch_size > 0
        else (DEFAULT_CUDA_EVAL_BATCH_SIZE if is_cuda else DEFAULT_EVAL_BATCH_SIZE_CONV)
    )

    preload_gpu = is_cuda and not args.no_preload_gpu
    owns_dev_csrs = False
    if dev_csrs is None and preload_gpu:
        dev_csrs = preload_device_csrs(cache, device)
        owns_dev_csrs = True
    train_dev_csr = dev_csrs.get("train") if dev_csrs is not None else None
    val_dev_csr = dev_csrs.get("val") if dev_csrs is not None else None
    off_dev_csr = dev_csrs.get("official_val") if dev_csrs is not None else None

    torch.manual_seed(args.seed)
    embedder = nn.Embedding(vocab_size, EMBED_DIM)
    if initial_embedding is not None:
        if initial_embedding.shape != embedder.weight.shape or initial_embedding.dtype != torch.float32:
            raise ValueError("Unexpected embedding dimensions or dtype")
        with torch.no_grad():
            embedder.weight.copy_(initial_embedding)
    active_weight = nn.Parameter(
        embedder.weight.data[active_token_ids].clone().to(device)
    )
    if freeze_embedding:
        active_weight.requires_grad_(False)
    max_seq_len = int(
        max(
            (train_csr["offsets"][1:] - train_csr["offsets"][:-1]).max().item(),
            (val_csr["offsets"][1:] - val_csr["offsets"][:-1]).max().item(),
            2048,
        )
    ) + 64
    rope = RotaryPositionalEmbedding1D(
        dim=EMBED_DIM,
        base=cfg.rope_base,
        layout=cfg.rope_layout,
        init_max_seq_len=max_seq_len,
        fp32_math=cfg.rope_fp32,
    ).to(device)
    rope.prewarm_cache(max_seq_len=max_seq_len, device=device, compute_dtype=compute_dtype)
    conv_block = block_factory(
        embed_dim=EMBED_DIM,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
    ).to(device)
    seq_encoder_raw = RoPEConvSequenceEncoder(rope=rope, conv_block=conv_block).to(device)

    use_compile = is_cuda and args.compile and hasattr(torch, "compile")
    compiled_ok = False
    seq_encoder: nn.Module = seq_encoder_raw
    if use_compile:
        try:
            seq_encoder = torch.compile(seq_encoder_raw, dynamic=True)
            compiled_ok = True
        except Exception as exc:
            TermUI.warn(f"torch.compile unavailable ({exc}); continuing in eager mode.")
            seq_encoder = seq_encoder_raw

    head = CosineClassificationHead(
        n_classes=n_classes,
        embed_dim=EMBED_DIM,
        seed=args.seed,
    ).to(device)

    emb_head_decay: List[nn.Parameter] = [head.weight] if freeze_embedding else [active_weight, head.weight]
    param_groups: List[Dict[str, Any]] = [
        {"params": emb_head_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay}
    ]
    all_opt_params: List[nn.Parameter] = list(emb_head_decay)

    eca_params = [p for n, p in conv_block.named_parameters() if n.startswith("eca.")]
    conv_decay = [
        p
        for n, p in conv_block.named_parameters()
        if not n.startswith("eca.") and not n.endswith("bias")
    ]
    conv_no_decay = [
        p
        for n, p in conv_block.named_parameters()
        if not n.startswith("eca.") and n.endswith("bias")
    ]
    if conv_decay:
        param_groups.append(
            {"params": conv_decay, "lr": cfg.conv_lr, "weight_decay": cfg.weight_decay}
        )
        all_opt_params.extend(conv_decay)
    if conv_no_decay:
        param_groups.append(
            {"params": conv_no_decay, "lr": cfg.conv_lr, "weight_decay": 0.0}
        )
        all_opt_params.extend(conv_no_decay)
    if eca_params:
        param_groups.append(
            {"params": eca_params, "lr": cfg.effective_eca_lr, "weight_decay": 0.0}
        )
        all_opt_params.extend(eca_params)

    used_fused_adamw = False
    if is_cuda:
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                betas=(0.9, 0.999),
                eps=1e-8,
                fused=True,
            )
            used_fused_adamw = True
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    dtype_name = {
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
    }.get(compute_dtype, str(compute_dtype))

    optimizer_params: Dict[str, Any] = {
        "lr": cfg.lr,
        "conv_lr": cfg.conv_lr,
        "eca_lr": cfg.effective_eca_lr if conv_block.eca is not None else None,
        "eca_weight_decay": 0.0 if conv_block.eca is not None else None,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": cfg.weight_decay,
        "fused": used_fused_adamw,
    }
    rope_cfg_dict = rope.config_dict()
    loss_params: Dict[str, Any] = {
        "paradigm": "per_text",
        "loss_key": "cosface",
        "pooling": cfg.pooling,
        "rope_config": rope_cfg_dict,
        "conv1d_config": conv_block.config_dict(),
        "cosface_scale": cfg.cosface_scale,
        "cosface_margin": cfg.cosface_margin,
        "batch_size": args.batch_size,
        "micro_batch_size": eff_micro_bs,
        "max_tokens_per_microbatch": eff_max_tokens,
        "eval_max_tokens": eff_eval_max_tokens,
        "dtype": dtype_name,
        "compiled": compiled_ok,
        "fast_train_centroids": not args.exact_epoch_centroids,
        "gpu_preloaded_csr": train_dev_csr is not None,
    }

    eca_desc = (
        f"+ECA({conv_block.eca_mode},k={conv_block.eca.kernel_size})"
        if conv_block.eca is not None
        else "no_eca"
    )
    TermUI.card_open(f"RUN {run_idx}/{total_runs} · {cfg.variant_id}")
    TermUI.card_row("Run Stem", run_stem)
    TermUI.card_row(
        "Architecture",
        f"RoPE(b={cfg.rope_base:g},{cfg.rope_layout},fp32={cfg.rope_fp32}) "
        f"-> {cfg.conv_config} ({eca_desc}, {conv_block.num_parameters():,d}p)",
    )
    TermUI.card_row(
        "Loss & Optim",
        f"cosface(s={cfg.cosface_scale:g}, m={cfg.cosface_margin:g}) | "
        f"AdamW(lr={cfg.lr:g}, clr={cfg.conv_lr:g}, elr={cfg.effective_eca_lr:g}, wd={cfg.weight_decay:g})",
    )
    TermUI.card_row(
        "Runtime",
        f"{device} ({dtype_name}) | compile={compiled_ok} | fused_adamw={used_fused_adamw} | "
        f"fast_cent={not args.exact_epoch_centroids} | es={args.es_metric}(p={args.patience})",
    )
    TermUI.card_close()

    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []

    def _conv_norm(blk: nn.Module) -> float:
        return float(
            math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in blk.parameters()))
        )

    def _eca_norm(blk: RoPEResidualConv1DBlock) -> Optional[float]:
        if blk.eca is None:
            return None
        return float(blk.eca.conv.weight.detach().float().norm().item())

    def evaluate_epoch(
        epoch_val: int,
        train_obj_loss: float,
        grad_norm: Optional[float],
        update_norm: Optional[float],
        step_time: float,
        prev_train_centroids: Optional[torch.Tensor],
        running_tr_cent_dev: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        eval_t0 = time.perf_counter()
        with torch.no_grad():
            gpu_eval = is_cuda and train_dev_csr is not None and val_dev_csr is not None
            if running_tr_cent_dev is not None and (not args.exact_epoch_centroids):
                tr_cent_dev = running_tr_cent_dev if gpu_eval else running_tr_cent_dev.cpu()
            else:
                tr_cent_dev = compute_split_centroids_rope(
                    active_weight=active_weight,
                    seq_encoder=seq_encoder,
                    csr=train_csr,
                    n_classes=n_classes,
                    batch_size=eval_bs,
                    compute_dtype=compute_dtype,
                    eval_max_tokens=eff_eval_max_tokens,
                    mps_cache_limit_gb=args.mps_cache_limit_gb,
                    dev_csr=train_dev_csr,
                    return_on_device=gpu_eval,
                )

            z_va_t, y_va_t = encode_split_rope(
                active_weight=active_weight,
                seq_encoder=seq_encoder,
                csr=val_csr,
                batch_size=eval_bs,
                compute_dtype=compute_dtype,
                eval_max_tokens=eff_eval_max_tokens,
                mps_cache_limit_gb=args.mps_cache_limit_gb,
                dev_csr=val_dev_csr,
                return_on_device=gpu_eval,
            )
            va_cent_dev = compute_centroids_from_encoded(z_va_t, y_va_t, n_classes)

            if gpu_eval:
                sims_cent_np = (z_va_t @ tr_cent_dev.T).cpu().numpy()
                y_va_np = y_va_t.cpu().numpy()
                tr_cent = tr_cent_dev.cpu()
                va_cent = va_cent_dev.cpu()
                del z_va_t, tr_cent_dev, va_cent_dev
            else:
                tr_cent = tr_cent_dev
                va_cent = va_cent_dev
                y_va_np = y_va_t.numpy()
                sims_cent_np = (z_va_t @ tr_cent.T).numpy()
                del z_va_t

            va_m = evaluate_scores_4axis(
                sims_cent_np, y_va_np, models, minority_idxs, majority_idxs
            )
            del sims_cent_np

            tr_sim = tr_cent @ tr_cent.T
            va_sim = va_cent @ va_cent.T
            tr_s = summarize_sim_np(tr_sim.numpy(), pair_masks_np, model_to_idx)
            va_s = summarize_sim_np(va_sim.numpy(), pair_masks_np, model_to_idx)

            off_s: Optional[Dict[str, Any]] = None
            if official_val_csr is not None and args.exact_epoch_centroids and split_stats.get("val_mode") != "outer_fold":
                off_cent = compute_split_centroids_rope(
                    active_weight=active_weight,
                    seq_encoder=seq_encoder,
                    csr=official_val_csr,
                    n_classes=n_classes,
                    batch_size=eval_bs,
                    compute_dtype=compute_dtype,
                    eval_max_tokens=eff_eval_max_tokens,
                    mps_cache_limit_gb=args.mps_cache_limit_gb,
                    dev_csr=off_dev_csr,
                    return_on_device=False,
                )
                off_sim = off_cent @ off_cent.T
                off_s = summarize_sim_np(off_sim.numpy(), pair_masks_np, model_to_idx)
                official_val_sim_per_epoch.append(off_sim.clone())

            cross_sim, align = compute_cross_alignment(tr_cent, va_cent, models)
            if prev_train_centroids is not None:
                emb_shifts = (tr_cent - prev_train_centroids).norm(dim=1)
                emb_shift_mean = float(emb_shifts.mean().item())
                emb_shift_max = float(emb_shifts.max().item())
            else:
                emb_shift_mean = 0.0
                emb_shift_max = 0.0

            c_norm = _conv_norm(conv_block)
            e_norm = _eca_norm(conv_block)
            eval_time = time.perf_counter() - eval_t0
            train_sim_per_epoch.append(tr_sim.clone())
            val_sim_per_epoch.append(va_sim.clone())
            cross_sim_per_epoch.append(cross_sim.clone())

            rec: Dict[str, Any] = {
                "epoch": int(epoch_val),
                "conv_weight_norm": c_norm,
                "eca_weight_norm": e_norm,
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
                "val_passage_top1_acc": va_m["top1_acc"],
                "val_passage_macro_f1": va_m["macro_f1"],
                "val_passage_balanced_acc": va_m["balanced_acc"],
                "val_lab6_acc": va_m["lab6_acc"],
                "val_high_sim_pair_acc": va_m["high_sim_pair_acc"],
                "val_within_fam_acc": va_m["within_fam_acc"],
                "val_minority6_acc": va_m["minority6_acc"],
                "val_passage_compactness": va_m["compactness"],
                "val_passage_margin": va_m["passage_margin"],
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "weight_norm": float(active_weight.detach().norm().item()),
                "emb_shift_mean": emb_shift_mean,
                "emb_shift_max": emb_shift_max,
                "step_time_sec": step_time,
                "eval_time_sec": eval_time,
                "loss": float(train_obj_loss),
                "delta_loss": (
                    0.0 if not history else float(train_obj_loss) - history[-1]["train_obj_loss"]
                ),
                "off_diag_mean": va_s["off_diag_mean"],
                "off_diag_min": va_s["off_diag_min"],
                "off_diag_max": va_s["off_diag_max"],
                "probes": va_s["probes"],
            }
            history.append(rec)
            return tr_cent, tr_sim, va_sim, rec

    def _print_epoch_row(rec: Dict[str, Any], note: str) -> None:
        print(
            f"  {rec['epoch']:5d} │ {rec['train_obj_loss']:7.4f} │ "
            f"{rec['val_passage_top1_acc']*100:5.2f}% │ {rec['val_passage_macro_f1']*100:5.2f}% │ "
            f"{rec['val_passage_balanced_acc']*100:5.2f}% │ {rec['val_lab6_acc']*100:5.2f}% │ "
            f"{rec['val_high_sim_pair_acc']*100:5.2f}% │ {rec['val_within_fam_acc']*100:5.2f}% │ "
            f"{rec['val_passage_margin']:+7.4f} │ {rec['train_val_self_mean']:6.4f} │ "
            f"{rec['step_time_sec']:5.1f}s/{rec['eval_time_sec']:4.1f}s │ {note}",
            flush=True,
        )

    tr_flat = train_csr["flat_ids"].numpy()
    tr_off = train_csr["offsets"].numpy()
    tr_y = train_csr["labels"].numpy()
    tr_lens = tr_off[1:] - tr_off[:-1]
    n_train = len(tr_y)
    rng_batch = np.random.default_rng(args.seed + 17)

    use_grad_scaler = is_cuda and compute_dtype == torch.float16
    scaler = make_cuda_grad_scaler(enabled=use_grad_scaler)

    TermUI.epoch_table_header()

    prev_tr_cent: Optional[torch.Tensor] = None
    best_epoch = 0
    best_score = -1.0
    best_active_weight_cpu = active_weight.detach().cpu().clone()
    best_conv_state_cpu: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()
    }
    best_head_state_cpu: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in head.state_dict().items()
    }

    if args.eval_epoch0:
        prev_tr_cent, _, _, rec0 = evaluate_epoch(
            epoch_val=0,
            train_obj_loss=0.0,
            grad_norm=None,
            update_norm=None,
            step_time=0.0,
            prev_train_centroids=None,
            running_tr_cent_dev=None,
        )
        best_score = float(rec0[args.es_metric])
        _print_epoch_row(rec0, "init")

    total_train_t0 = time.perf_counter()
    total_steps = 0
    no_improve = 0
    stopped_early = False
    epochs_ran = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        seq_encoder.train()
        head.train()
        # Experiment 7 compares subsets at a fixed number of sampled passages.
        if samples_per_epoch is None:
            perm = rng_batch.permutation(n_train)
        else:
            perm = np.concatenate([
                rng_batch.permutation(n_train)
                for _ in range(math.ceil(samples_per_epoch / n_train))
            ])[:samples_per_epoch]
        prev_w = active_weight.detach().clone() if args.log_update_norm else None
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        grad_norm_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        running_tr_sums = torch.zeros((n_classes, EMBED_DIM), device=device, dtype=torch.float32)
        running_tr_cnts = torch.zeros(n_classes, device=device, dtype=torch.float32)
        n_batches = 0

        for start in range(0, len(perm), args.batch_size):
            end = min(start + args.batch_size, len(perm))
            macro_n = end - start
            if macro_n < 32:
                continue

            idx = perm[start:end]
            optimizer.zero_grad(set_to_none=True)

            if is_cuda and train_dev_csr is not None:
                micro_bs = min(eff_micro_bs, macro_n)
                inv_macro = 1.0 / float(macro_n)
                for idx_t, b_real, l_max in iter_cuda_sorted_microbatches(
                    idx, tr_lens, micro_bs, eff_max_tokens, device, align_l=8
                ):
                    scale_w = b_real * inv_macro
                    ids_pad, mask_t, lens_t, b_y = train_dev_csr.slice_padded_batch_gpu(
                        idx_t=idx_t,
                        l_max=l_max,
                        include_labels=True,
                    )
                    assert b_y is not None
                    z = forward_passages_rope_conv(
                        active_weight=active_weight,
                        seq_encoder=seq_encoder,
                        ids_padded=ids_pad,
                        mask=mask_t,
                        lengths=lens_t,
                        compute_dtype=compute_dtype,
                    )
                    m_loss = loss_fn(
                        z=z,
                        y=b_y,
                        head=head,
                        scale=cfg.cosface_scale,
                        margin=cfg.cosface_margin,
                    )
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
                    if not args.exact_epoch_centroids:
                        z_det = z.detach().float()
                        running_tr_sums.index_add_(0, b_y, z_det)
                        running_tr_cnts.index_add_(
                            0, b_y, torch.ones_like(b_y, dtype=torch.float32)
                        )
            else:
                micro_bs = min(eff_micro_bs, macro_n)
                use_fixed = device.type == "mps"
                for m_idx, b_fixed, l_fixed in iter_fixed_shape_batches(
                    idx, tr_lens, micro_bs, eff_max_tokens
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
                    z = forward_passages_rope_conv(
                        active_weight=active_weight,
                        seq_encoder=seq_encoder,
                        ids_padded=ids_pad,
                        mask=mask_t,
                        lengths=lens_t,
                        compute_dtype=compute_dtype,
                    )[:b_real]
                    m_loss = loss_fn(
                        z=z,
                        y=b_y,
                        head=head,
                        scale=cfg.cosface_scale,
                        margin=cfg.cosface_margin,
                    )
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
                    if not args.exact_epoch_centroids:
                        z_det = z.detach().float()
                        running_tr_sums.index_add_(0, b_y, z_det)
                        running_tr_cnts.index_add_(
                            0, b_y, torch.ones_like(b_y, dtype=torch.float32)
                        )
                    del ids_pad, mask_t, lens_t, b_y, z, m_loss, scaled_loss
                    if args.mps_cache_limit_gb > 0.0:
                        empty_device_cache(device, args.mps_cache_limit_gb)

            if use_grad_scaler:
                scaler.unscale_(optimizer)

            if args.grad_clip > 0.0:
                gn_t = torch.nn.utils.clip_grad_norm_(all_opt_params, args.grad_clip)
                grad_norm_sum_t.add_(gn_t.detach().float())
            else:
                grad_norm_sum_t.add_((head.weight if freeze_embedding else active_weight).grad.detach().float().norm())

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            n_batches += 1
            total_steps += 1

        if is_cuda:
            torch.cuda.synchronize()
        step_time = time.perf_counter() - t0
        ep_loss = float(loss_sum_t.item()) / max(1, n_batches)
        ep_gn = float(grad_norm_sum_t.item()) / max(1, n_batches)
        upd_norm: Optional[float] = None
        if prev_w is not None:
            with torch.no_grad():
                upd_norm = float((active_weight.detach() - prev_w).norm().item())
            del prev_w

        running_cent_dev: Optional[torch.Tensor] = None
        if (not args.exact_epoch_centroids) and (running_tr_cnts.min().item() > 0):
            running_cent_dev = F.normalize(
                running_tr_sums / running_tr_cnts.clamp(min=1.0).unsqueeze(1), p=2, dim=1
            )

        prev_tr_cent, _, _, rec = evaluate_epoch(
            epoch_val=epoch,
            train_obj_loss=ep_loss,
            grad_norm=ep_gn,
            update_norm=upd_norm,
            step_time=step_time,
            prev_train_centroids=prev_tr_cent,
            running_tr_cent_dev=running_cent_dev,
        )

        curr_score = float(rec[args.es_metric])
        if curr_score > best_score + args.min_delta:
            best_score = curr_score
            best_epoch = epoch
            best_active_weight_cpu = active_weight.detach().cpu().clone()
            best_conv_state_cpu = {
                k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()
            }
            best_head_state_cpu = {
                k: v.detach().cpu().clone() for k, v in head.state_dict().items()
            }
            no_improve = 0
            note = f"★ best ({args.es_metric.split('_')[-1]})"
        elif use_es:
            no_improve += 1
            note = f"· {no_improve}/{args.patience}"
        else:
            note = ""

        if save_each_epoch:
            folder = args.out_dir / "epochs"
            folder.mkdir(exist_ok=True)
            path = folder / f"epoch_{epoch:02d}.pt"
            tmp = path.with_suffix(".partial")
            torch.save(dict(epoch=epoch, best_epoch=best_epoch, metrics=rec,
                            models=models, vocab_size=vocab_size, seed=args.seed,
                            active_token_ids=active_token_ids.cpu(),
                            active_weight=active_weight.detach().cpu(),
                            encoder=seq_encoder_raw.state_dict(),
                            config=conv_block.config_dict(), rope_base=cfg.rope_base,
                            rope_layout=cfg.rope_layout, head=head.state_dict(),
                            train_centroids=prev_tr_cent, optimizer=optimizer.state_dict(),
                            rng_batch=rng_batch.bit_generator.state,
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if is_cuda else None), tmp)
            tmp.replace(path)
            print(f"Saved {path} ({path.stat().st_size / 2**20:.1f} MiB)", flush=True)
        _print_epoch_row(rec, note)
        epochs_ran = epoch

        if use_es and no_improve >= args.patience:
            stopped_early = True
            TermUI.step(
                f"Early stopping at ep {epoch} — restoring best weights from ep {best_epoch} "
                f"({args.es_metric}={best_score*100:.2f}%)"
            )
            break

    total_train_time = time.perf_counter() - total_train_t0

    if use_es:
        final_active_cpu = best_active_weight_cpu
        final_conv_state = best_conv_state_cpu
        final_head_state = best_head_state_cpu
    else:
        final_active_cpu = active_weight.detach().cpu().clone()
        final_conv_state = {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
        final_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    final_conv_block = block_factory(
        embed_dim=EMBED_DIM,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
    )
    final_conv_block.load_state_dict(final_conv_state)
    final_conv_block.eval()

    final_head = CosineClassificationHead(
        n_classes=n_classes,
        embed_dim=EMBED_DIM,
        seed=args.seed,
    )
    final_head.load_state_dict(final_head_state)
    final_head.eval()

    if freeze_embedding:
        initial = embedder.weight.detach()[active_token_ids]
        assert torch.equal(initial, final_active_cpu) and torch.equal(initial, active_weight.detach().cpu())
    del active_weight, conv_block, seq_encoder, seq_encoder_raw, optimizer, head
    empty_device_cache(device)

    # Exact full-split evaluation on restored best checkpoint
    TermUI.step(f"Running exact full-split evaluation on best ep={best_epoch}...")
    eval_dev = resolve_device(args.device, uses_conv=True)
    final_active_eval = final_active_cpu.to(eval_dev)
    final_rope_eval = RotaryPositionalEmbedding1D(
        dim=EMBED_DIM,
        base=cfg.rope_base,
        layout=cfg.rope_layout,
        fp32_math=cfg.rope_fp32,
    ).to(eval_dev)
    final_conv_eval = final_conv_block.to(eval_dev).eval()
    final_enc_eval = RoPEConvSequenceEncoder(
        rope=final_rope_eval,
        conv_block=final_conv_eval,
    ).to(eval_dev).eval()

    z_va, y_va = encode_split_rope(
        final_active_eval,
        final_enc_eval,
        val_csr,
        batch_size=eval_bs,
        compute_dtype=compute_dtype,
        eval_max_tokens=eff_eval_max_tokens,
        mps_cache_limit_gb=args.mps_cache_limit_gb,
        dev_csr=val_dev_csr if eval_dev == device else None,
    )
    y_va_np = y_va.numpy()

    z_off: Optional[torch.Tensor] = None
    y_off_np: Optional[np.ndarray] = None
    if official_val_csr is not None:
        z_off, y_off = encode_split_rope(
            final_active_eval,
            final_enc_eval,
            official_val_csr,
            batch_size=eval_bs,
            compute_dtype=compute_dtype,
            eval_max_tokens=eff_eval_max_tokens,
            mps_cache_limit_gb=args.mps_cache_limit_gb,
            dev_csr=off_dev_csr if eval_dev == device else None,
        )
        y_off_np = y_off.numpy()

    if args.skip_linear_probe:
        final_tr_cent = compute_split_centroids_rope(
            final_active_eval,
            final_enc_eval,
            train_csr,
            n_classes=n_classes,
            batch_size=eval_bs,
            compute_dtype=compute_dtype,
            eval_max_tokens=eff_eval_max_tokens,
            mps_cache_limit_gb=args.mps_cache_limit_gb,
            dev_csr=train_dev_csr if eval_dev == device else None,
            return_on_device=False,
        )
        z_tr, y_tr = None, None
    else:
        z_tr, y_tr = encode_split_rope(
            final_active_eval,
            final_enc_eval,
            train_csr,
            batch_size=eval_bs,
            compute_dtype=compute_dtype,
            eval_max_tokens=eff_eval_max_tokens,
            mps_cache_limit_gb=args.mps_cache_limit_gb,
            dev_csr=train_dev_csr if eval_dev == device else None,
        )
        final_tr_cent = compute_centroids_from_encoded(z_tr, y_tr, n_classes)

    measurements = {}
    if benchmark is not None:
        measurements = benchmark(
            final_active_eval, final_enc_eval, val_csr, eval_bs, compute_dtype,
            eff_eval_max_tokens, val_dev_csr, final_tr_cent, final_head_state["weight"], z_va, y_va,
        )
    final_va_cent = compute_centroids_from_encoded(z_va, y_va, n_classes)
    final_tr_sim = final_tr_cent @ final_tr_cent.T
    final_va_sim = final_va_cent @ final_va_cent.T
    final_va_sim_summary = summarize_sim_np(final_va_sim.numpy(), pair_masks_np, model_to_idx)
    _, final_align = compute_cross_alignment(final_tr_cent, final_va_cent, models)
    minority6_align = float(
        np.mean([final_align["self_sim_by_model"][models[i]] for i in minority_idxs])
    )

    # 1. Nearest Train Centroid scoring
    val_cent_metrics = evaluate_scores_4axis(
        (z_va @ final_tr_cent.T).numpy(), y_va_np, models, minority_idxs, majority_idxs
    )
    off_cent_metrics = (
        evaluate_scores_4axis(
            (z_off @ final_tr_cent.T).numpy(), y_off_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None
        else None
    )

    if split_stats.get("val_mode") == "outer_fold":
        np.savez_compressed(args.out_dir / f"{run_stem}_oof.npz",
                            scores=(z_off @ final_tr_cent.T).numpy(),
                            labels=y_off_np, models=np.asarray(models))

    # 2. Trained Head scoring
    with torch.no_grad():
        va_head_scores = final_head.cosine_scores(z_va).numpy()
        off_head_scores = final_head.cosine_scores(z_off).numpy() if z_off is not None else None
    val_head_metrics = evaluate_scores_4axis(
        va_head_scores, y_va_np, models, minority_idxs, majority_idxs
    )
    off_head_metrics = (
        evaluate_scores_4axis(off_head_scores, y_off_np, models, minority_idxs, majority_idxs)
        if off_head_scores is not None and y_off_np is not None
        else None
    )

    # 3. Optional Post-Hoc Linear Probe
    val_probe_metrics: Optional[Dict[str, Any]] = None
    off_probe_metrics: Optional[Dict[str, Any]] = None
    probe_best_epoch: Optional[int] = None
    probe_path: Optional[Path] = None
    if (not args.skip_linear_probe) and z_tr is not None and y_tr is not None:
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
            off_probe_logits = probe_head(z_off).numpy() if z_off is not None else None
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
                "experiment": experiment,
                "variant_id": cfg.variant_id,
                "loss_key": "cosface",
                "conv_config": cfg.conv_config,
                "eca_mode": cfg.eca_mode,
                "rope_config": rope_cfg_dict,
                "pooling": cfg.pooling,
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

    del (
        z_tr,
        y_tr,
        z_va,
        y_va,
        z_off,
        final_active_eval,
        final_rope_eval,
        final_conv_eval,
        final_enc_eval,
    )
    if owns_dev_csrs:
        del train_dev_csr, val_dev_csr, off_dev_csr, dev_csrs
    empty_device_cache(eval_dev)
    gc.collect()

    TermUI.ok(
        f"Centroid  : Top1={val_cent_metrics['top1_acc']*100:.2f}% | F1={val_cent_metrics['macro_f1']*100:.2f}% | "
        f"Bal={val_cent_metrics['balanced_acc']*100:.2f}% | Lab6={val_cent_metrics['lab6_acc']*100:.2f}% | "
        f"WinFam={val_cent_metrics['within_fam_acc']*100:.2f}% | Compact={val_cent_metrics['compactness']:.4f} | "
        f"Margin={val_cent_metrics['passage_margin']:+.4f}"
        + (
            f" | OffBal={off_cent_metrics['balanced_acc']*100:.2f}% (F1={off_cent_metrics['macro_f1']*100:.2f}%)"
            if off_cent_metrics
            else ""
        )
    )
    TermUI.ok(
        f"Head      : Top1={val_head_metrics['top1_acc']*100:.2f}% | F1={val_head_metrics['macro_f1']*100:.2f}% | "
        f"Bal={val_head_metrics['balanced_acc']*100:.2f}%"
        + (f" | OffBal={off_head_metrics['balanced_acc']*100:.2f}%" if off_head_metrics else "")
    )
    if val_probe_metrics is not None:
        TermUI.ok(
            f"Probe(e{probe_best_epoch:2d}): Top1={val_probe_metrics['top1_acc']*100:.2f}% | F1={val_probe_metrics['macro_f1']*100:.2f}% | "
            f"Bal={val_probe_metrics['balanced_acc']*100:.2f}%"
            + (f" | OffBal={off_probe_metrics['balanced_acc']*100:.2f}%" if off_probe_metrics else "")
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

    conv_cfg_dict = final_conv_block.config_dict()
    eca_k_eff = conv_cfg_dict["eca_kernel_size"]
    summary_record: Dict[str, Any] = {
        **measurements,
        "split_stats": split_stats,
        "experiment": experiment,
        "variant_id": cfg.variant_id,
        "run_stem": run_stem,
        "loss_key": "cosface",
        "display_name": (
            f"cosface (mean, RoPE, {cfg.conv_config}, eca={cfg.eca_mode})"
            if cfg.eca_mode != "none"
            else f"cosface (mean, RoPE, {cfg.conv_config}, no_eca)"
        ),
        "rope_config": rope_cfg_dict,
        "conv_config": cfg.conv_config,
        "eca_mode": cfg.eca_mode,
        "eca_kernel_size": eca_k_eff,
        "eca_num_params": conv_cfg_dict["eca_num_parameters"],
        "conv_num_params": conv_cfg_dict["num_parameters"],
        "pooling": cfg.pooling,
        "lr": cfg.lr,
        "conv_lr": cfg.conv_lr,
        "eca_lr": cfg.effective_eca_lr if cfg.eca_mode != "none" else None,
        "weight_decay": cfg.weight_decay,
        "cosface_scale": cfg.cosface_scale,
        "cosface_margin": cfg.cosface_margin,
        "checkpoint": _rel_str(out_ckpt),
        "linear_probe_checkpoint": _rel_str(probe_path) if probe_path is not None else None,
        "best_epoch": int(best_epoch if use_es else epochs_ran),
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
        "eval_head_val": val_head_metrics,
        "eval_head_official_val": off_head_metrics,
        "eval_linear_probe_val": val_probe_metrics,
        "eval_linear_probe_official_val": off_probe_metrics,
        "linear_probe_best_epoch": probe_best_epoch,
        "history": history,
    }

    checkpoint: Dict[str, Any] = {
        "state_dict": embedder.state_dict(),
        "rope_config": rope_cfg_dict,
        "conv1d_state_dict": final_conv_block.cpu().state_dict(),
        "conv1d_config": conv_cfg_dict,
        "head_state_dict": final_head.cpu().state_dict(),
        "train_centroids": final_tr_cent,
        "experiment": experiment,
        "variant_id": cfg.variant_id,
        "pooling": cfg.pooling,
        "conv_config": cfg.conv_config,
        "eca_mode": cfg.eca_mode,
        "eca_kernel_size": eca_k_eff,
        "candidate": "cosface",
        "loss_key": "cosface",
        "loss_name": "cosface",
        "paradigm": "per_text",
        "loss_params": loss_params,
        "has_train_head": True,
        "uses_frozen_etf": False,
        "dataset": str(DATA_PATH.name),
        "val_mode": split_stats.get("val_mode", args.val_mode),
        "val_frac": args.val_frac,
        "split_seed": args.split_seed,
        "split_stats": split_stats,
        "tokenizer_name": TOKENIZER_NAME,
        "vocab_size": vocab_size,
        "embed_dim": EMBED_DIM,
        "active_token_count": int(len(active_token_ids)),
        "seed": args.seed,
        "device": str(device),
        "epochs": int(best_epoch if use_es else epochs_ran),
        "max_epochs": args.epochs,
        "epochs_ran": epochs_ran,
        "best_epoch": int(best_epoch if use_es else epochs_ran),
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
        "summary_record": summary_record,
        "cli_args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    torch.save(checkpoint, out_ckpt)

    heatmap_path, curves_path = save_exp6_plots(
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

    TermUI.ok(
        f"Saved {out_ckpt.name} ({total_train_time:.1f}s, {total_steps} steps) · "
        f"plots: {heatmap_path.name}, {curves_path.name}"
    )
    return summary_record


# ==============================================================================
# REPORTS & FINAL SUMMARY
# ==============================================================================


def write_experiment_6_reports(
    records: List[Dict[str, Any]],
    out_plots_dir: Path,
    report_prefix: str,
) -> Tuple[Path, Path, Path]:
    out_plots_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_plots_dir / f"{report_prefix}_summary.json"
    csv_path = out_plots_dir / f"{report_prefix}_summary.csv"
    md_path = out_plots_dir / f"{report_prefix}_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    rows: List[Dict[str, Any]] = []
    for r in records:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        h_va = r.get("eval_head_val") or {}
        h_off = r.get("eval_head_official_val") or {}
        p_va = r["eval_linear_probe_val"] or {}
        p_off = r["eval_linear_probe_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        rope_c = r["rope_config"]
        rows.append(
            {
                "variant_id": r["variant_id"],
                "run_stem": r["run_stem"],
                "loss_key": r["loss_key"],
                "rope_base": rope_c["base"],
                "rope_layout": rope_c["layout"],
                "conv_config": r["conv_config"],
                "eca_mode": r["eca_mode"],
                "eca_kernel_size": r["eca_kernel_size"],
                "conv_num_params": r["conv_num_params"],
                "best_epoch": r["best_epoch"],
                "epochs_ran": r["epochs_ran"],
                "train_time_sec": r["train_time_sec"],
                "val_top1_cent": c_va["top1_acc"],
                "val_macro_f1_cent": c_va["macro_f1"],
                "val_bal_acc_cent": c_va["balanced_acc"],
                "off_macro_f1_cent": c_off.get("macro_f1"),
                "off_bal_acc_cent": c_off.get("balanced_acc"),
                "val_top1_head": h_va.get("top1_acc"),
                "val_macro_f1_head": h_va.get("macro_f1"),
                "val_bal_acc_head": h_va.get("balanced_acc"),
                "off_bal_acc_head": h_off.get("balanced_acc"),
                "val_top1_probe": p_va.get("top1_acc"),
                "val_macro_f1_probe": p_va.get("macro_f1"),
                "val_bal_acc_probe": p_va.get("balanced_acc"),
                "off_macro_f1_probe": p_off.get("macro_f1"),
                "off_bal_acc_probe": p_off.get("balanced_acc"),
                "probe_best_epoch": r["linear_probe_best_epoch"],
                "lab6_acc": c_va["lab6_acc"],
                "gemini_bin_acc": c_va["gemini_bin_acc"],
                "within_fam_acc": c_va["within_fam_acc"],
                "high_sim_pair_acc": c_va["high_sim_pair_acc"],
                "minority6_acc": c_va["minority6_acc"],
                "minority6_f1": c_va["minority6_f1"],
                "majority6_f1": c_va["majority6_f1"],
                "minority6_align": r["minority6_align"],
                "compactness": c_va["compactness"],
                "passage_margin": c_va["passage_margin"],
                "val_etf_rms": va_s["etf_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "val_nonsib_mean": va_s["nonsib_mean"],
                "align_mean": al["self_sim_mean"],
                "align_min": al["self_sim_min"],
                "align_top1_hits": al["top1_hits"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    lines: List[str] = [
        "# Experiment #6 Evaluation Report — RoPE + Residual DWConv1D (+ECA, BF16-Optimized)",
        "",
        f"Validation passages {records[0].get('split_stats', {}).get('val_rows', 'unknown')} · "
        f"Official passages {records[0].get('split_stats', {}).get('official_val_rows', 'unknown')}",
        "",
        "## 1. Results vs Matched Experiment #5 Baselines (Nearest Train Centroid)",
        "",
        "| Run Stem | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc (Δ Exp5) | Off-Val Bal (Δ Exp5) | Lab-6 | High-Sim | Within-Fam | Compact | Margin | Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sorted_records = sorted(
        records, key=lambda x: x["eval_centroid_val"]["balanced_acc"], reverse=True
    )
    for r in sorted_records:
        ref = ({} if r.get("split_stats", {}).get("val_mode") == "outer_fold"
               else EXP5_BASELINE_REFERENCE.get(r["variant_id"], {}))
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        d_bal = _fmt_delta_pp(c_va["balanced_acc"], ref.get("val_bal_cent"))
        d_off_bal = _fmt_delta_pp(c_off.get("balanced_acc"), ref.get("off_bal_cent"))
        lines.append(
            f"| `{r['run_stem']}` | {r['best_epoch']}/{r['epochs_ran']} | "
            f"{_fmt_pct(c_va['top1_acc'])} | {_fmt_pct(c_va['macro_f1'])} | "
            f"**{_fmt_pct(c_va['balanced_acc'])}** ({d_bal}) | **{_fmt_pct(c_off.get('balanced_acc'))}** ({d_off_bal}) | "
            f"{_fmt_pct(c_va['lab6_acc'])} | {_fmt_pct(c_va['high_sim_pair_acc'])} | "
            f"{_fmt_pct(c_va['within_fam_acc'])} | {c_va['compactness']:.4f} | "
            f"{c_va['passage_margin']:+.4f} | {r['train_time_sec']:.0f}s |"
        )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, csv_path, md_path


def print_exp6_final_table(records: List[Dict[str, Any]]) -> None:
    TermUI.banner("EXPERIMENT #6 · FINAL SUMMARY")
    hdr = (
        f"  {'Variant':14s} │ {'Ep':>5s} │ {'Top-1':>6s} │ {'F1':>6s} │ "
        f"{'Bal':>6s} │ {'OffBal':>6s} │ {'Lab-6':>6s} │ {'HiSim':>6s} │ "
        f"{'WinFam':>6s} │ {'Compact':>7s} │ {'Margin':>7s} │ {'Time':>6s}"
    )
    print(hdr, flush=True)
    print("  " + "─" * (len(hdr) - 2), flush=True)
    for r in records:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        ep_s = f"{r['best_epoch']}/{r['epochs_ran']}"
        print(
            f"  {r['variant_id']:14s} │ {ep_s:>5s} │ "
            f"{_fmt_pct(c_va['top1_acc']):>6s} │ {_fmt_pct(c_va['macro_f1']):>6s} │ "
            f"{_fmt_pct(c_va['balanced_acc']):>6s} │ {_fmt_pct(c_off.get('balanced_acc')):>6s} │ "
            f"{_fmt_pct(c_va['lab6_acc']):>6s} │ {_fmt_pct(c_va['high_sim_pair_acc']):>6s} │ "
            f"{_fmt_pct(c_va['within_fam_acc']):>6s} │ {c_va['compactness']:7.4f} │ "
            f"{c_va['passage_margin']:+7.4f} │ {r['train_time_sec']:5.0f}s",
            flush=True,
        )


# ==============================================================================
# SELF-TEST SUITE
# ==============================================================================


def run_self_test() -> None:
    """Verify RoPE math, native bf16 path, padding invariance, BDL==BLD parity, and CosFace."""
    TermUI.banner("EXPERIMENT #6 · SELF-TEST SUITE")
    torch.manual_seed(0)
    B, L, D = 3, 24, 64

    for layout in ROPE_LAYOUT_CHOICES:
        rope_fp32 = RotaryPositionalEmbedding1D(dim=D, base=10000.0, layout=layout, fp32_math=True)
        rope_fast = RotaryPositionalEmbedding1D(dim=D, base=10000.0, layout=layout, fp32_math=False)
        x = torch.randn(B, L, D)
        y = rope_fast(x)
        assert (x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item() < 1e-5

        x_bf = x.bfloat16()
        y_bf = rope_fast(x_bf)
        y_ref = rope_fp32(x_bf)
        assert y_bf.dtype == torch.bfloat16
        assert (y_bf.float() - y_ref.float()).abs().max().item() < 0.03

        q = torch.randn(1, 1, D).expand(1, L, D).clone()
        k = torch.randn(1, 1, D).expand(1, L, D).clone()
        rq, rk = rope_fast(q)[0], rope_fast(k)[0]
        assert abs((rq[3] * rk[10]).sum().item() - (rq[9] * rk[16]).sum().item()) < 1e-5
    TermUI.ok("RoPE norm preservation, relative-position invariance, and native bf16 cache")

    V = 100
    emb = nn.Parameter(torch.randn(V, D))
    ids_short = torch.tensor([[1, 2, 3, 4, 5, 0], [6, 7, 8, 0, 0, 0]], dtype=torch.long)
    mask_short = torch.tensor([[[1, 1, 1, 1, 1, 0]], [[1, 1, 1, 0, 0, 0]]], dtype=torch.float32)
    lens = torch.tensor([[5.0], [3.0]], dtype=torch.float32)
    ids_long = torch.cat([ids_short, torch.zeros((2, 10), dtype=torch.long)], dim=1)
    mask_long = torch.cat([mask_short, torch.zeros((2, 1, 10), dtype=torch.float32)], dim=2)

    for eca_mode in ("none", "inside_residual"):
        rope = RotaryPositionalEmbedding1D(dim=D, base=10000.0, layout="interleaved")
        blk = RoPEResidualConv1DBlock(D, eca_mode=eca_mode, eca_kernel_size=3)
        if blk.eca is not None:
            with torch.no_grad():
                blk.eca.conv.weight.fill_(0.25)
        enc = RoPEConvSequenceEncoder(rope, blk).eval()

        # BF16 requested on CPU must not quantize the default FP32 embedding path.
        z_policy = forward_passages_rope_conv(
            emb, enc, ids_short, mask_short, lens, compute_dtype=torch.bfloat16
        )
        z_reference = enc(F.embedding(ids_short, emb), mask_short, lens)
        torch.testing.assert_close(z_policy, z_reference, rtol=0, atol=0)
        z_s = forward_passages_rope_conv(emb, enc, ids_short, mask_short, lens)
        z_l = forward_passages_rope_conv(emb, enc, ids_long, mask_long, lens)
        assert (z_s - z_l).abs().max().item() < 1e-5, f"Pad mismatch: {eca_mode}"

        x_e = F.embedding(ids_short, emb)
        x_r = rope(x_e)
        y_bdl = blk(x_r.permute(0, 2, 1), mask_short, lens).permute(0, 2, 1)
        y_bld = blk.forward_bld(x_r, mask_short.transpose(1, 2), lens)
        assert (y_bdl - y_bld).abs().max().item() < 1e-5, f"BDL!=BLD: {eca_mode}"

        emb.grad = None
        blk.zero_grad()
        z_l.pow(2).sum().backward()
        assert emb.grad is not None and emb.grad[0].abs().max().item() == 0.0
        assert emb.grad[1:9].abs().sum().item() > 0.0
        assert blk.conv.weight.grad is not None and blk.conv.weight.grad.abs().sum().item() > 0.0
    TermUI.ok("Padding invariance, BDL==BLD parity, and zero pad-row gradient")

    z_dum = F.normalize(torch.randn(8, D), p=2, dim=1).requires_grad_(True)
    y_dum = torch.tensor([0, 1, 2, 5, 10, 12, 15, 17], dtype=torch.long)
    hd = CosineClassificationHead(18, D)
    loss = compute_cosface_loss(z_dum, y_dum, hd, scale=20.0, margin=0.2)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert hd.weight.grad is not None and hd.weight.grad.abs().sum().item() > 0.0
    assert z_dum.grad is not None and z_dum.grad.abs().sum().item() > 0.0
    TermUI.ok("CosFace forward & backward")
    TermUI.ok("All Experiment #6 self-tests PASSED.")


# ==============================================================================
# CLI & PLAN
# ==============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #6 (Optimized Baseline Precision): RoPE after Embedding + Residual DWConv1D (+ECA) "
            "with pure CosFace and GPU runtime optimizations."
        )
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(DEFAULT_VARIANTS) + ["all"],
        default=["all"],
        help="Variants to run: dw_k3_no_eca, dw_k3_eca_in, or 'all' (default: all).",
    )
    parser.add_argument("--rope-base", type=float, default=DEFAULT_ROPE_BASE)
    parser.add_argument(
        "--rope-layout",
        type=str.lower,
        choices=list(ROPE_LAYOUT_CHOICES),
        default=DEFAULT_ROPE_LAYOUT,
    )
    parser.add_argument(
        "--rope-fp32",
        dest="rope_fp32", action="store_true", default=True,
        help="Preserve FP32 embeddings, masks and RoPE with AMP convolution (default).",
    )
    parser.add_argument(
        "--no-rope-fp32", dest="rope_fp32", action="store_false",
        help="Opt into reduced-precision embeddings/RoPE; may change predictions.",
    )
    parser.add_argument("--eca-kernel-size", type=int, default=0)

    # Optimizer & CosFace hyperparameters (exact 0.467 LB baseline defaults)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--conv-lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--eca-lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--cosface-scale", type=float, default=DEFAULT_COSFACE_SCALE)
    parser.add_argument("--cosface-margin", type=float, default=DEFAULT_COSFACE_MARGIN)

    # Training loop, eval & GPU runtime controls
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
    parser.add_argument("--micro-batch-size", type=int, default=0)
    parser.add_argument("--max-tokens-per-microbatch", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--eval-max-tokens", type=int, default=0)
    parser.add_argument("--mps-cache-limit-gb", type=float, default=DEFAULT_MPS_CACHE_LIMIT_GB)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument(
        "--dtype",
        type=str.lower,
        choices=["auto", "fp32", "fp16", "bf16"],
        default="auto",
    )
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable experimental torch.compile on CUDA.",
    )
    parser.add_argument(
        "--exact-epoch-centroids",
        dest="exact_epoch_centroids", action="store_true", default=True,
        help="Evaluate exact current-checkpoint train centroids every epoch (default).",
    )
    parser.add_argument(
        "--fast-epoch-centroids", dest="exact_epoch_centroids", action="store_false",
        help="Use approximate running centroids; can change selected checkpoints.",
    )
    parser.add_argument("--eval-epoch0", action="store_true", help="Run full eval before epoch 1.")
    parser.add_argument(
        "--log-update-norm",
        action="store_true",
        help="Track per-epoch 157 MB weight delta norm.",
    )
    parser.add_argument("--no-preload-gpu", action="store_true")

    # Probe & data/IO
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--probe-patience", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-linear-probe", action="store_true")
    parser.add_argument("--val-mode", choices=["prompt_group", "official"], default="prompt_group")
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--report-prefix", type=str, default="experiment_6_optimized")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def resolve_plan(args: argparse.Namespace) -> List[RoPERunConfig]:
    selected: List[str] = []
    for v in args.variants:
        if v == "all":
            for dv in DEFAULT_VARIANTS:
                if dv not in selected:
                    selected.append(dv)
        elif v not in selected:
            selected.append(v)

    plan: List[RoPERunConfig] = []
    for vid in selected:
        eca_mode, desc = VARIANT_SPECS[vid]
        plan.append(
            RoPERunConfig(
                variant_id=vid,
                layer_desc=desc,
                conv_config="dw_k3",
                eca_mode=eca_mode,
                eca_kernel_size=args.eca_kernel_size if eca_mode != "none" else 0,
                rope_base=args.rope_base,
                rope_layout=args.rope_layout,
                rope_fp32=args.rope_fp32,
                pooling="mean",
                lr=args.lr,
                conv_lr=args.conv_lr,
                eca_lr=args.eca_lr,
                weight_decay=args.weight_decay,
                cosface_scale=args.cosface_scale,
                cosface_margin=args.cosface_margin,
            )
        )
    return plan


def print_plan(plan: List[RoPERunConfig], args: argparse.Namespace) -> None:
    dev = resolve_device(args.device, uses_conv=True)
    dt = resolve_compute_dtype(args.dtype, dev)
    k_auto = compute_eca_kernel_size(EMBED_DIM)
    TermUI.banner(f"EXPERIMENT #6 · EXECUTION PLAN ({len(plan)} RUN{'S' if len(plan) != 1 else ''})")
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        TermUI.step(
            f"Hardware : CUDA ({gpu_name}, {vram_gb:.1f} GB) · dtype={dt} · "
            f"compile={args.compile} · fast_cent={not args.exact_epoch_centroids}"
        )
    else:
        TermUI.step(
            f"Hardware : {dev} · dtype={dt} · fast_cent={not args.exact_epoch_centroids}"
        )

    hdr = (
        f"  {'#':>2s} │ {'Status':7s} │ {'Variant':13s} │ {'Conv':6s} │ "
        f"{'RoPE':14s} │ {'ECA':20s} │ {'Params':>7s}"
    )
    print("\n" + hdr, flush=True)
    print("  " + "─" * (len(hdr) - 2), flush=True)
    for i, cfg in enumerate(plan, 1):
        stem = build_rope_run_stem(cfg, args)
        ckpt_path = args.out_dir / f"{stem}_embedder.pt"
        exists = ckpt_path.exists()
        status = "REUSE" if (exists and not args.force) else ("RETRAIN" if exists else "TRAIN")
        blk = RoPEResidualConv1DBlock(
            EMBED_DIM,
            eca_mode=cfg.eca_mode,
            eca_kernel_size=cfg.eca_kernel_size,
        )
        k_eff = (
            (cfg.eca_kernel_size if cfg.eca_kernel_size > 0 else k_auto)
            if cfg.eca_mode != "none"
            else 0
        )
        eca_s = f"{cfg.eca_mode}(k={k_eff})" if cfg.eca_mode != "none" else "none"
        rope_s = f"{cfg.rope_layout[:5]}/b{int(cfg.rope_base)}"
        print(
            f"  {i:2d} │ {status:7s} │ {cfg.variant_id:13s} │ {cfg.conv_config:6s} │ "
            f"{rope_s:14s} │ {eca_s:20s} │ {blk.num_parameters():7,d}",
            flush=True,
        )
        print(f"     └─ stem: {stem}", flush=True)


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    args.skip_existing = not args.force
    plan = resolve_plan(args)
    print_plan(plan, args)

    if args.dry_run:
        TermUI.ok("Dry run complete — exiting without training.")
        return

    t_load = time.perf_counter()
    if args.cache_path is not None and args.cache_path.exists():
        TermUI.step(f"Loading passage cache: {args.cache_path}")
        cache = load_pt(args.cache_path)
    else:
        cache = load_or_build_passage_cache(
            val_mode=args.val_mode,
            val_frac=args.val_frac,
            split_seed=args.split_seed,
            use_cache=not args.no_cache,
        )
    TermUI.ok(f"Passage cache ready in {time.perf_counter() - t_load:.2f}s")

    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None
    primary_dev = resolve_device(args.device, uses_conv=True)
    if primary_dev.type == "cuda" and not args.no_preload_gpu:
        dev_csrs = preload_device_csrs(cache, primary_dev)

    records: List[Dict[str, Any]] = []
    for i, cfg in enumerate(plan, 1):
        records.append(
            run_rope_experiment(
                cfg, args, cache, dev_csrs=dev_csrs, run_idx=i, total_runs=len(plan)
            )
        )

    json_path, csv_path, md_path = write_experiment_6_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print_exp6_final_table(records)
    TermUI.ok(f"Report : {md_path}")
    TermUI.ok(f"CSV    : {csv_path}")
    TermUI.ok(f"JSON   : {json_path}")


if __name__ == "__main__":
    main()
