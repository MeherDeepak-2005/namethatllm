"""Experiment #5: Residual Conv1D + Mean Pooling Sweep on Retained Losses (cosface, etf_dr_cosface).

Architecture:
  nn.Embedding(151665, 768) -> ResidualConv1D (x + GELU(Conv1D(x))) -> Mean Pool -> L2 Norm

  (Optional --poolings signed_gem retains SignedGeMPooling for apples-to-apples ablation;
   default --poolings mean matches the higher-LB Experiment #4 pooling.)

================================================================================
EMPIRICAL BASIS FOR RETAINING ONLY `cosface` AND `etf_dr_cosface` (NO OPINIONS)
================================================================================

1. Experiment #4 Optimizer & Loss Validation Results
   Dataset: aggregated_train.csv (296,947 train / 68,605 unseen-prompt val / 539 official-val)
   Evaluation: Single nn.Embedding(151665, 768), mean pooling, nearest train centroid.

   Optimizer Comparison (7 base losses, AdamW lr=1e-2 wd=1e-2 vs Muon):
     - AdamW mean Val Macro-F1: 30.67% (max 45.96%)
     - Muon  mean Val Macro-F1: 23.52% (max 38.05%)

   Per-Loss Validation Metrics (AdamW):
     Loss                           Paradigm  Val Top-1  Val F1  Val Bal  Off-Val F1  Off-Val Bal  Lab-6   Within-Fam  High-Sim  Min-6 F1  Align (Top1)
     cosface (e5)                   per_text  49.61%     45.96%  47.74%   46.45%      48.24%       82.29%  58.39%      88.16%    35.17%    +0.988 (18/18)
     etf_cosface (e7)               per_text  49.20%     45.71%  —        45.27%      —            82.29%  58.12%      88.19%    34.70%    +0.986 (18/18)
     etf_dr_cosface (e7)            per_text  49.02%     45.66%  —        45.55%      —            82.16%  57.96%      88.07%    34.65%    +0.988 (18/18)
     etf_cosface (e6, cb=lw)        per_text  48.49%     45.32%  —        45.64%      —            81.73%  57.54%      87.67%    34.75%    +0.984 (17/18)
     etf_dr_cosface (e6, cb=lw)     per_text  48.26%     45.24%  —        45.13%      —            81.79%  57.28%      87.71%    34.90%    +0.987 (17/18)
     etf_dr (e11)                   per_text  47.91%     44.92%  —        45.16%      —            81.86%  56.99%      88.00%    34.24%    +0.986 (17/18)
     etf_dr (e12, cb=lw)            per_text  46.94%     44.47%  —        45.24%      —            81.04%  56.11%      87.35%    34.54%    +0.985 (17/18)
     supcon (e5)                    per_text  —          38.72%  40.73%   41.05%      42.25%       77.70%  50.84%      82.55%    —         —
     fisher (e5)                    per_text  —          30.12%  32.85%   33.71%      36.92%       72.11%  44.28%      85.28%    —         —
     centroid_logsumexp (e100)      centroid  —          20.60%  22.84%   21.44%      23.52%       53.78%  38.34%      76.47%    —         —
     centroid_etf_sq (e100)         centroid  —          19.15%  —        20.09%      —            56.93%  35.17%      70.49%    —         —
     centroid_sum (e100)            centroid  —          17.33%  —        20.24%      —            58.24%  32.13%      75.86%    —         —

2. Experiment #5 Prior Signed GeM Pooling Results (p init=3.0)
     Candidate                         Best Ep  GeM p  Val Top-1  Val F1  Val Bal  Off-Val F1  Off-Val Bal  Lab-6   Within-Fam  Align (Min)
     cosface (unweighted)              6/11     2.514  50.04%     46.53%  47.90%   46.70%      48.61%       82.65%  58.80%      +0.980 (+0.937)
     etf_dr_cosface (unweighted)       6/11     2.201  49.69%     46.43%  47.63%   44.41%      45.83%       82.36%  58.53%      +0.985 (+0.945)
     etf_dr_cosface (cb=loss_weight)   6/11     2.192  48.96%     45.99%  47.49%   44.65%      46.57%       82.20%  57.79%      +0.982 (+0.911)

3. Kaggle Public Leaderboard Submissions & CV-LB Correlation (name-that-llm)
     Submission Kernel                 Loss                Pooling             Val Bal-Acc  Off-Val Bal-Acc  Public LB
     namethatllm-corr-exp4-logsumexp   centroid_logsumexp  Mean                22.84%       23.52%           0.252
     namethatllm-corr-exp4-fisher      fisher              Mean                32.85%       36.92%           0.334
     namethatllm-corr-exp4-supcon      supcon              Mean                40.73%       42.25%           0.397
     namethatllm-exp5-cosface-gem      cosface             Signed GeM (p=2.51) 47.90%       48.61%           0.445
     namethatllm-corr-exp4-cosface     cosface             Mean                47.74%       48.24%           0.454

   Correlation across all 5 submissions (plots/cv_lb_correlation.png):
     - Full Val Bal-Acc (68,605) vs Public LB : Pearson r = 0.9989 (R^2 = 0.9977), Spearman rho = 0.90, Fit: LB = 0.79*CV + 0.073
     - Official-Val Bal-Acc (539) vs Public LB: Pearson r = 0.9910 (R^2 = 0.9821), Spearman rho = 0.90, Fit: LB = 0.81*CV + 0.054

4. Observed Metric Outcomes Determining Retained vs Dropped Losses
   - Dropped: centroid_sum (17.33% Val F1), centroid_etf_sq (19.15% Val F1), centroid_logsumexp
     (20.60% Val F1, 0.252 LB), fisher (30.12% Val F1, 0.334 LB), supcon (38.72% Val F1, 0.397 LB),
     etf_dr (44.92% Val F1, 17/18 align), etf_cosface (45.71% Val F1, 45.27% Off-Val F1),
     etf_dr_cosface cb=loss_weight (45.24% Exp4 / 45.99% Exp5 Val F1, 17/18 Exp4 align).
   - Retained (2 losses only):
     1. cosface (unweighted): highest Val F1 (45.96% mean / 46.53% GeM), highest Off-Val F1
        (46.45% mean / 46.70% GeM), highest Public LB (0.454 mean vs 0.445 GeM).
     2. etf_dr_cosface (unweighted): highest frozen-ETF Off-Val F1 (45.55% Exp4) and alignment
        (+0.988, 18/18 Exp4; +0.985 Exp5), 0 learnable classifier parameters.
================================================================================

Examples:
    # Preview the full multi-param sweep (all 4 Conv1D configs x both losses = 8 runs)
    python experiments/experiment_5/experiment_5.py --dry-run

    # Run all 4 Conv1D configs x both losses (cosface + etf_dr_cosface) with mean pooling
    python experiments/experiment_5/experiment_5.py --conv-configs std_k3 dw_k3 std_k5 multiscale_k235 --losses all

    # Run a single Conv1D config across both losses
    python experiments/experiment_5/experiment_5.py --conv-configs std_k3 --losses all

    # Sweep multiple Conv1D configs, conv LRs, and margins across both losses
    python experiments/experiment_5/experiment_5.py --conv-configs std_k3 dw_k3 --conv-lrs 1e-3 1e-2 --cosface-margins 0.2 0.3 --skip-existing
"""

import argparse
import gc
import itertools
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "aggregated_train.csv"
EXP4_CACHE_DIR = ROOT_DIR / "models" / "experiment_4" / ".cache"
MODELS_DIR = ROOT_DIR / "models" / "experiment_5"
EXT_MODELS_DIR = MODELS_DIR / "extension"
PLOTS_DIR = ROOT_DIR / "plots" / "experiment_5"
CACHE_DIR = MODELS_DIR / ".cache"

TOKENIZER_NAME = "Qwen/Qwen2.5-7B"
EMBED_DIM = 768
SEED = 42
SPLIT_SEED = 42
VAL_FRAC = 0.2
TOKENIZE_CHUNK_SIZE = 4096

# Shared Experiment #4 survivor hyperparameters
DEFAULT_LR = 1e-2
DEFAULT_WEIGHT_DECAY = 1e-2
DEFAULT_GEM_P_LR = 1e-2
DEFAULT_EPOCHS = 40
DEFAULT_PATIENCE = 5
DEFAULT_MIN_DELTA = 1e-4
DEFAULT_BATCH_SIZE = 2048
DEFAULT_MICRO_BATCH_SIZE = 256
DEFAULT_MAX_TOKENS_PER_MICROBATCH = 16384
DEFAULT_EVAL_MAX_TOKENS = 32768
DEFAULT_CUDA_MICRO_BATCH_SIZE = 1024
DEFAULT_CUDA_MAX_TOKENS_PER_MICROBATCH = 131072
DEFAULT_CUDA_EVAL_BATCH_SIZE = 2048
DEFAULT_CUDA_EVAL_MAX_TOKENS = 262144
DEFAULT_MPS_CACHE_LIMIT_GB = 6.0
DEFAULT_EVAL_BATCH_SIZE_CONV = 512
DEFAULT_EVAL_BATCH_SIZE_BAG = 8192
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_COSFACE_SCALE = 20.0
DEFAULT_COSFACE_MARGIN = 0.2
DEFAULT_ETF_DR_WEIGHT = 5.0
ECA_MODE_CHOICES = ("none", "inside_residual", "post_residual")
DEFAULT_ECA_MODE = "none"
DEFAULT_ECA_KERNEL_SIZE = 0  # 0 => adaptive ECA-Net formula (k=5 for D=768)

# Optional Signed GeM defaults (when --poolings signed_gem is explicitly selected)
DEFAULT_INIT_P = 3.0
DEFAULT_P_MIN = 1.0
DEFAULT_P_MAX = 10.0
DEFAULT_EPS_POW = 1e-6
DEFAULT_EPS_ROOT = 1e-3

CONV_CONFIG_CHOICES = (
    "std_k3",
    "dw_k3",
    "std_k5",
    "dw_k5",
    "multiscale_k235",
    "bn_k3_r128",
    "none",
)
DEFAULT_CONV_SWEEP = ("std_k3", "dw_k3", "std_k5", "multiscale_k235")
LOSS_CHOICES = ("cosface", "etf_dr_cosface")
POOLING_CHOICES = ("mean", "signed_gem")

MULTI_MODEL_FAMILIES = ("claude", "gemini", "glm", "gpt")
GEMINI_FLASH_TRIO = {"gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"}
GPT56_TRIO = {"gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"}
GPT_CORE = {"gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"}

PROBE_PAIRS: List[Tuple[str, str]] = [
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "gemini-3.1-pro-preview"),
    ("gpt-5.5", "kimi-k3"),
    ("gpt-5.5", "qwen3.8-max"),
]

# Factual reference benchmarks (Exp #4 Mean Pooling & Exp #5 GeM Pooling)
EXP4_MEAN_REFERENCE: Dict[str, Dict[str, Optional[float]]] = {
    "cosface": {
        "val_top1_cent": 0.4961,
        "val_f1_cent": 0.4596,
        "val_bal_cent": 0.4774,
        "off_f1_cent": 0.4645,
        "off_bal_cent": 0.4824,
        "public_lb": 0.454,
        "lab6_acc": 0.8229,
        "high_sim_pair_acc": 0.8816,
        "within_fam_acc": 0.5839,
        "minority6_f1": 0.3517,
        "val_etf_rms": 0.5226,
    },
    "etf_dr_cosface": {
        "val_top1_cent": 0.4902,
        "val_f1_cent": 0.4566,
        "val_bal_cent": None,
        "off_f1_cent": 0.4555,
        "off_bal_cent": None,
        "public_lb": None,
        "lab6_acc": 0.8216,
        "high_sim_pair_acc": 0.8807,
        "within_fam_acc": 0.5796,
        "minority6_f1": 0.3465,
        "val_etf_rms": 0.5637,
    },
}

KAGGLE_SUBMISSION_RESULTS: List[Dict[str, Any]] = [
    {
        "kernel": "namethatllm-corr-exp4-logsumexp",
        "experiment": "Exp #4",
        "loss": "centroid_logsumexp",
        "pooling": "mean",
        "val_bal_acc": 0.2284,
        "off_val_bal_acc": 0.2352,
        "public_lb": 0.252,
    },
    {
        "kernel": "namethatllm-corr-exp4-fisher",
        "experiment": "Exp #4",
        "loss": "fisher",
        "pooling": "mean",
        "val_bal_acc": 0.3285,
        "off_val_bal_acc": 0.3692,
        "public_lb": 0.334,
    },
    {
        "kernel": "namethatllm-corr-exp4-supcon",
        "experiment": "Exp #4",
        "loss": "supcon",
        "pooling": "mean",
        "val_bal_acc": 0.4073,
        "off_val_bal_acc": 0.4225,
        "public_lb": 0.397,
    },
    {
        "kernel": "namethatllm-exp5-cosface-gem",
        "experiment": "Exp #5",
        "loss": "cosface",
        "pooling": "signed_gem (p=2.514)",
        "val_bal_acc": 0.4790,
        "off_val_bal_acc": 0.4861,
        "public_lb": 0.445,
    },
    {
        "kernel": "namethatllm-corr-exp4-cosface",
        "experiment": "Exp #4",
        "loss": "cosface",
        "pooling": "mean",
        "val_bal_acc": 0.4774,
        "off_val_bal_acc": 0.4824,
        "public_lb": 0.454,
    },
]


@dataclass(frozen=True)
class LossSpec:
    name: str
    display_name: str
    loss_key: str
    uses_frozen_etf: bool
    has_train_head: bool


LOSS_SPECS: Dict[str, LossSpec] = {
    "cosface": LossSpec(
        name="cosface",
        display_name="cosface",
        loss_key="cosface",
        uses_frozen_etf=False,
        has_train_head=True,
    ),
    "etf_dr_cosface": LossSpec(
        name="etf_dr_cosface",
        display_name="etf_dr_cosface",
        loss_key="etf_dr_cosface",
        uses_frozen_etf=True,
        has_train_head=False,
    ),
}


@dataclass(frozen=True)
class RunConfig:
    loss_key: str
    conv_config: str
    pooling: str
    lr: float
    conv_lr: float
    weight_decay: float
    cosface_scale: float
    cosface_margin: float
    etf_dr_weight: float
    eca_mode: str = DEFAULT_ECA_MODE
    eca_kernel_size: int = DEFAULT_ECA_KERNEL_SIZE
    eca_lr: Optional[float] = None

    @property
    def spec(self) -> LossSpec:
        return LOSS_SPECS[self.loss_key]

    @property
    def effective_eca_lr(self) -> float:
        return float(self.conv_lr if self.eca_lr is None else self.eca_lr)


def family_of(model_name: str) -> str:
    if model_name.startswith("claude"):
        return "claude"
    if model_name.startswith("gemini"):
        return "gemini"
    if model_name.startswith("glm"):
        return "glm"
    if model_name.startswith("gpt"):
        return "gpt"
    if model_name.startswith("kimi"):
        return "kimi"
    if model_name.startswith("qwen"):
        return "qwen"
    return "other"


def _fmt_float_tag(v: float) -> str:
    if v == 0.0:
        return "0"
    if abs(v) < 1e-2 or abs(v) >= 1e4:
        s = f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e")
        return s.replace(".", "p")
    s = f"{v:g}"
    return s.replace(".", "p")


def build_run_stem(cfg: RunConfig, args: argparse.Namespace) -> str:
    use_es = args.patience > 0
    es_tag = f"_es{args.patience}" if use_es else ""
    parts = [cfg.loss_key, cfg.pooling]
    if cfg.conv_config != "none":
        parts.append(f"conv_{cfg.conv_config}")
        if cfg.eca_mode != "none":
            k_eff = (
                cfg.eca_kernel_size
                if cfg.eca_kernel_size > 0
                else compute_eca_kernel_size(EMBED_DIM)
            )
            eca_short = "eca_in" if cfg.eca_mode == "inside_residual" else "eca_post"
            parts.append(f"{eca_short}_k{k_eff}")
    else:
        parts.append("noconv")
    parts.append(f"adamw_e{args.epochs}{es_tag}")

    if not math.isclose(cfg.lr, DEFAULT_LR, rel_tol=1e-9):
        parts.append(f"lr{_fmt_float_tag(cfg.lr)}")
    if not math.isclose(cfg.conv_lr, cfg.lr, rel_tol=1e-9) and cfg.conv_config != "none":
        parts.append(f"clr{_fmt_float_tag(cfg.conv_lr)}")
    if (
        cfg.conv_config != "none"
        and cfg.eca_mode != "none"
        and not math.isclose(cfg.effective_eca_lr, cfg.conv_lr, rel_tol=1e-9)
    ):
        parts.append(f"elr{_fmt_float_tag(cfg.effective_eca_lr)}")
    if not math.isclose(cfg.weight_decay, DEFAULT_WEIGHT_DECAY, rel_tol=1e-9):
        parts.append(f"wd{_fmt_float_tag(cfg.weight_decay)}")
    if not math.isclose(cfg.cosface_scale, DEFAULT_COSFACE_SCALE, rel_tol=1e-9):
        parts.append(f"s{_fmt_float_tag(cfg.cosface_scale)}")
    if not math.isclose(cfg.cosface_margin, DEFAULT_COSFACE_MARGIN, rel_tol=1e-9):
        parts.append(f"m{_fmt_float_tag(cfg.cosface_margin)}")
    if cfg.spec.uses_frozen_etf and not math.isclose(
        cfg.etf_dr_weight, DEFAULT_ETF_DR_WEIGHT, rel_tol=1e-9
    ):
        parts.append(f"dr{_fmt_float_tag(cfg.etf_dr_weight)}")
    eff_dtype = args.dtype
    if eff_dtype == "auto":
        dev_tmp = resolve_device(getattr(args, "device", "auto"), uses_conv=(cfg.conv_config != "none"))
        dt_tmp = resolve_compute_dtype("auto", dev_tmp)
        eff_dtype = {
            torch.float32: "fp32",
            torch.float16: "fp16",
            torch.bfloat16: "bf16",
        }.get(dt_tmp, "fp32")
    if eff_dtype != "fp32":
        parts.append(eff_dtype)
    parts.append(args.val_mode)
    return "_".join(parts)


def _conv1d_bld_mps(
    x_bld: torch.Tensor,
    conv: nn.Conv1d,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    """Exact Conv1d on (B, L, C_in) via shift-and-F.linear/mul (1.5x-2.5x faster on Apple MPS)."""
    L = x_bld.size(1)
    w = conv.weight  # (C_out, C_in_per_group, K)
    K = w.size(2)
    xp = F.pad(x_bld, (0, 0, pad_left, pad_right)) if (pad_left or pad_right) else x_bld
    if conv.groups == x_bld.size(2) and w.size(1) == 1:
        out = xp[:, 0:L, :] * w[:, 0, 0]
        for k in range(1, K):
            out = out + xp[:, k : k + L, :] * w[:, 0, k]
        if conv.bias is not None:
            out = out + conv.bias
        return out
    out = F.linear(xp[:, 0:L, :], w[:, :, 0], conv.bias)
    for k in range(1, K):
        out = out + F.linear(xp[:, k : k + L, :], w[:, :, k])
    return out


def compute_eca_kernel_size(channels: int, gamma: int = 2, b: int = 1) -> int:
    """Adaptive odd 1D kernel size from ECA-Net (Wang et al., CVPR 2020).

    For C = 768 with gamma = 2, b = 1:
        |(log2(768) + 1) / 2|_odd = |5.29|_odd = 5.
    """
    t = int(abs((math.log2(max(2, int(channels))) + b) / gamma))
    return t if (t % 2 == 1) else (t + 1)


class ECABlock1D(nn.Module):
    """Efficient Channel Attention (ECA-Net) adapted for variable-length 1D sequences.

    Uses Masked Global Average Pooling (exact batch-padding invariance) followed by
    a lightweight Conv1d(1, 1, k_eca, padding=k_eca//2, bias=False) across the channel
    axis and sigmoid channel recalibration.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 0,
        gamma: int = 2,
        b: int = 1,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        k = (
            int(kernel_size)
            if int(kernel_size) > 0
            else compute_eca_kernel_size(self.channels, gamma=gamma, b=b)
        )
        if k < 1 or k % 2 == 0:
            raise ValueError(f"ECA kernel_size must be a positive odd integer, got {k}")
        self.kernel_size = k
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        if zero_init:
            nn.init.zeros_(self.conv.weight)

    def channel_weights(self, pooled_bd: torch.Tensor) -> torch.Tensor:
        """Compute sigmoid channel attention weights (B, D) from masked GAP (B, D)."""
        # Run tiny 5-param 1D conv in fp32 for numerical stability under fp16/bf16 autocast
        a = F.conv1d(
            pooled_bd.float().unsqueeze(1),
            self.conv.weight.float(),
            bias=None,
            padding=self.kernel_size // 2,
        )
        return torch.sigmoid(a).squeeze(1)

    def forward(
        self,
        u: torch.Tensor,
        mask: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply ECA on (B, D, L) tensor `u` (assumed 0 on padding where mask == 0)."""
        denom = (
            lengths.clamp(min=1.0).float()
            if lengths is not None
            else mask.sum(dim=2, dtype=torch.float32).clamp(min=1.0)
        )
        g = u.sum(dim=2, dtype=torch.float32) / denom  # (B, D)
        w = self.channel_weights(g).to(dtype=u.dtype).unsqueeze(2)  # (B, D, 1)
        return u * w

    def forward_bld(
        self,
        u_bld: torch.Tensor,
        mask_bl1: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact equivalent of forward() on native (B, L, D) MPS layout."""
        denom = (
            lengths.clamp(min=1.0).float()
            if lengths is not None
            else mask_bl1.sum(dim=1, dtype=torch.float32).clamp(min=1.0)
        )
        g = u_bld.sum(dim=1, dtype=torch.float32) / denom  # (B, D)
        w = self.channel_weights(g).to(dtype=u_bld.dtype).unsqueeze(1)  # (B, 1, D)
        return u_bld * w

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict[str, Any]:
        return {
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "bias": False,
            "num_parameters": self.num_parameters(),
        }


class ResidualConv1DBlock(nn.Module):
    """Residual 1D convolution block with optional additive ECA applied over token sequences.

    Forward (eca_mode='none'):
        x_masked = x * mask                     # (B, D, L), 0 on padding
        out      = x_masked + GELU(conv(x_masked))
        return out * mask                       # 0 on padding (exact batch-padding invariance)

    Forward (eca_mode='inside_residual' — canonical ECA-ResNet additive block):
        x_masked = x * mask
        h        = GELU(conv(x_masked)) * mask
        out      = x_masked + ECA(h, mask, lengths)   # already 0 on padding

    Forward (eca_mode='post_residual' — additive Conv1D followed by ECA channel gating):
        u        = (x_masked + GELU(conv(x_masked))) * mask
        out      = ECA(u, mask, lengths)              # already 0 on padding

    Supported conv_type values:
      - std_k3         : Conv1d(D, D, kernel_size=3, padding=1)
      - dw_k3          : Conv1d(D, D, kernel_size=3, padding=1, groups=D)
      - std_k5         : Conv1d(D, D, kernel_size=5, padding=2)
      - dw_k5          : Conv1d(D, D, kernel_size=5, padding=2, groups=D)
      - multiscale_k235: parallel k=2 (pad (0,1)), k=3 (pad 1), k=5 (pad 2) each -> D//3,
                         concatenated to D, mixed with 1x1 Conv1d(D, D, kernel_size=1)
      - bn_k3_r128     : bottleneck Conv1d(D, 128, k=3, pad=1) -> GELU -> mask -> Conv1d(128, D, k=1)
    """

    def __init__(
        self,
        embed_dim: int,
        conv_type: str,
        eca_mode: str = DEFAULT_ECA_MODE,
        eca_kernel_size: int = DEFAULT_ECA_KERNEL_SIZE,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.conv_type = str(conv_type)
        if eca_mode not in ECA_MODE_CHOICES:
            raise ValueError(f"Unsupported eca_mode: {eca_mode} (expected {ECA_MODE_CHOICES})")
        self.eca_mode = str(eca_mode)
        self.eca_kernel_size = int(eca_kernel_size)

        if conv_type == "std_k3":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        elif conv_type == "dw_k3":
            self.conv = nn.Conv1d(
                embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim
            )
        elif conv_type == "std_k5":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)
        elif conv_type == "dw_k5":
            self.conv = nn.Conv1d(
                embed_dim, embed_dim, kernel_size=5, padding=2, groups=embed_dim
            )
        elif conv_type == "multiscale_k235":
            assert embed_dim % 3 == 0, f"multiscale_k235 requires embed_dim % 3 == 0, got {embed_dim}"
            branch_dim = embed_dim // 3
            self.conv_k2 = nn.Conv1d(embed_dim, branch_dim, kernel_size=2, padding=0)
            self.conv_k3 = nn.Conv1d(embed_dim, branch_dim, kernel_size=3, padding=1)
            self.conv_k5 = nn.Conv1d(embed_dim, branch_dim, kernel_size=5, padding=2)
            self.proj = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        elif conv_type == "bn_k3_r128":
            self.bottleneck_rank = 128
            self.conv_down = nn.Conv1d(
                embed_dim, self.bottleneck_rank, kernel_size=3, padding=1
            )
            self.conv_up = nn.Conv1d(self.bottleneck_rank, embed_dim, kernel_size=1)
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")

        self.eca: Optional[ECABlock1D] = (
            ECABlock1D(channels=embed_dim, kernel_size=self.eca_kernel_size)
            if self.eca_mode != "none"
            else None
        )

    def _conv_residual(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.conv_type in ("std_k3", "dw_k3", "std_k5", "dw_k5"):
            return F.gelu(self.conv(x))
        if self.conv_type == "multiscale_k235":
            h2 = self.conv_k2(F.pad(x, (0, 1)))
            h3 = self.conv_k3(x)
            h5 = self.conv_k5(x)
            h_cat = torch.cat((h2, h3, h5), dim=1) * mask
            return F.gelu(self.proj(h_cat))
        if self.conv_type == "bn_k3_r128":
            h_mid = F.gelu(self.conv_down(x)) * mask
            return F.gelu(self.conv_up(h_mid))
        raise ValueError(f"Unsupported conv_type: {self.conv_type}")

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, D, L), mask: (B, 1, L) with 1.0 for real tokens, 0.0 for pad
        x = x * mask
        h = self._conv_residual(x, mask)
        if self.eca is None:
            return (x + h) * mask
        if self.eca_mode == "inside_residual":
            h_masked = h * mask
            return x + self.eca(h_masked, mask, lengths)
        if self.eca_mode == "post_residual":
            u = (x + h) * mask
            return self.eca(u, mask, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")

    def _conv_residual_bld(self, x: torch.Tensor, mask_bl1: torch.Tensor) -> torch.Tensor:
        if self.conv_type in ("std_k3", "dw_k3"):
            return F.gelu(_conv1d_bld_mps(x, self.conv, 1, 1))
        if self.conv_type in ("std_k5", "dw_k5"):
            return F.gelu(_conv1d_bld_mps(x, self.conv, 2, 2))
        if self.conv_type == "multiscale_k235":
            h2 = _conv1d_bld_mps(x, self.conv_k2, 0, 1)
            h3 = _conv1d_bld_mps(x, self.conv_k3, 1, 1)
            h5 = _conv1d_bld_mps(x, self.conv_k5, 2, 2)
            h_cat = torch.cat((h2, h3, h5), dim=2) * mask_bl1
            return F.gelu(_conv1d_bld_mps(h_cat, self.proj, 0, 0))
        if self.conv_type == "bn_k3_r128":
            h_mid = F.gelu(_conv1d_bld_mps(x, self.conv_down, 1, 1)) * mask_bl1
            return F.gelu(_conv1d_bld_mps(h_mid, self.conv_up, 0, 0))
        raise ValueError(f"Unsupported conv_type: {self.conv_type}")

    def forward_bld(
        self,
        x_bld: torch.Tensor,
        mask_bl1: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact equivalent of forward() on native (B, L, D) layout (avoids permutes & slow MPS Conv1d)."""
        x = x_bld * mask_bl1
        h = self._conv_residual_bld(x, mask_bl1)
        if self.eca is None:
            return (x + h) * mask_bl1
        if self.eca_mode == "inside_residual":
            h_masked = h * mask_bl1
            return x + self.eca.forward_bld(h_masked, mask_bl1, lengths)
        if self.eca_mode == "post_residual":
            u = (x + h) * mask_bl1
            return self.eca.forward_bld(u, mask_bl1, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "conv_type": self.conv_type,
            "embed_dim": self.embed_dim,
            "residual": True,
            "activation": "gelu",
            "eca_mode": self.eca_mode,
            "eca_kernel_size": self.eca.kernel_size if self.eca is not None else 0,
            "eca_num_parameters": self.eca.num_parameters() if self.eca is not None else 0,
            "num_parameters": self.num_parameters(),
        }
        return cfg


def build_conv_block(
    conv_config: str,
    embed_dim: int = EMBED_DIM,
    eca_mode: str = DEFAULT_ECA_MODE,
    eca_kernel_size: int = DEFAULT_ECA_KERNEL_SIZE,
) -> Optional[ResidualConv1DBlock]:
    if conv_config == "none":
        return None
    return ResidualConv1DBlock(
        embed_dim=embed_dim,
        conv_type=conv_config,
        eca_mode=eca_mode,
        eca_kernel_size=eca_kernel_size,
    )


class SignedGeMPooling(nn.Module):
    """Smooth Sign-Preserving Generalized Mean (GeM) pooling over token sequences.

    Retained as an optional ablation (--poolings signed_gem) and for checkpoint compatibility.
    """

    def __init__(
        self,
        init_p: float = DEFAULT_INIT_P,
        p_min: float = DEFAULT_P_MIN,
        p_max: float = DEFAULT_P_MAX,
        eps_pow: float = DEFAULT_EPS_POW,
        eps_root: float = DEFAULT_EPS_ROOT,
    ) -> None:
        super().__init__()
        if not (p_min >= 1.0 and p_max > p_min):
            raise ValueError(f"Expected 1.0 <= p_min < p_max, got [{p_min}, {p_max}]")
        self.init_p = float(init_p)
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.eps_pow = float(eps_pow)
        self.eps_root = float(eps_root)

        clamped = min(max(self.init_p, self.p_min + 1e-4), self.p_max - 1e-4)
        frac = (clamped - self.p_min) / (self.p_max - self.p_min)
        raw_init = math.log(frac / (1.0 - frac))
        self.raw_p = nn.Parameter(torch.tensor(raw_init, dtype=torch.float32))

    def get_p(self) -> torch.Tensor:
        return self.p_min + (self.p_max - self.p_min) * torch.sigmoid(self.raw_p)

    def p_value(self) -> float:
        return float(self.get_p().detach().item())

    def transform_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        p = self.get_p().to(dtype=x.dtype, device=x.device)
        exp = 0.5 * (p - 1.0)
        return x * (x * x + (self.eps_pow * self.eps_pow)).pow(exp)

    def finalize_pool(self, m: torch.Tensor) -> torch.Tensor:
        p = self.get_p().to(dtype=m.dtype, device=m.device)
        exp = 0.5 * (1.0 / p - 1.0)
        return m * (m * m + (self.eps_root * self.eps_root)).pow(exp)

    def config_dict(self) -> Dict[str, Any]:
        return {
            "mode": "signed_smooth",
            "init_p": self.init_p,
            "p_min": self.p_min,
            "p_max": self.p_max,
            "eps_pow": self.eps_pow,
            "eps_root": self.eps_root,
            "per_dim": False,
        }


def build_simplex_etf(embed_dim: int, n_classes: int, seed: int) -> torch.Tensor:
    """Construct frozen Simplex ETF prototype matrix M of shape (embed_dim, n_classes)."""
    assert embed_dim >= n_classes - 1, (
        f"ETF requires embed_dim >= n_classes - 1; got {embed_dim} < {n_classes - 1}"
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    U, _ = torch.linalg.qr(torch.randn(embed_dim, n_classes, generator=gen))
    I_k = torch.eye(n_classes, dtype=torch.float32)
    ones = torch.ones((n_classes, n_classes), dtype=torch.float32)
    scale = (n_classes / (n_classes - 1)) ** 0.5
    M = scale * (U @ (I_k - ones / n_classes))
    return M


def dr_loss(sim_scores: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
    """Dot-Regression loss (Yang et al. 2022), matching Experiment #4."""
    target_sim = sim_scores.gather(1, target_idx.unsqueeze(1)).squeeze(1)
    return (0.5 * (target_sim - 1.0).pow(2)).mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #5: Multi-parameter Residual Conv1D + Mean Pooling sweep over "
            "retained losses only (cosface, etf_dr_cosface) with Experiment #4 survivor defaults."
        )
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=list(LOSS_CHOICES) + ["all"],
        default=["all"],
        help="Retained losses to run for every parameter config (default: all -> cosface, etf_dr_cosface).",
    )
    parser.add_argument(
        "--conv-configs",
        nargs="+",
        choices=list(CONV_CONFIG_CHOICES) + ["all"],
        default=list(DEFAULT_CONV_SWEEP),
        help=(
            "Conv1D architectures to sweep (default: std_k3 dw_k3 std_k5 multiscale_k235; "
            "'all' expands to those 4; also supports dw_k5, bn_k3_r128, none)."
        ),
    )
    parser.add_argument(
        "--poolings",
        nargs="+",
        choices=list(POOLING_CHOICES),
        default=["mean"],
        help="Token pooling modes to sweep (default: mean).",
    )
    parser.add_argument(
        "--lrs",
        nargs="+",
        type=float,
        default=[DEFAULT_LR],
        help=f"AdamW learning rate(s) for nn.Embedding & CosFace head (default: [{DEFAULT_LR}]).",
    )
    parser.add_argument(
        "--conv-lrs",
        nargs="+",
        type=float,
        default=None,
        help="Optional separate AdamW learning rate(s) for Conv1D params (default: same as --lrs).",
    )
    parser.add_argument(
        "--eca-modes",
        nargs="+",
        choices=list(ECA_MODE_CHOICES),
        default=[DEFAULT_ECA_MODE],
        help=(
            "Additive ECA placement mode(s): 'none', 'inside_residual' (x + ECA(GELU(Conv(x)))), "
            "or 'post_residual' (ECA((x + GELU(Conv(x))) * mask)). Default: [none]."
        ),
    )
    parser.add_argument(
        "--eca-kernel-sizes",
        nargs="+",
        type=int,
        default=[DEFAULT_ECA_KERNEL_SIZE],
        help="ECA 1D channel conv kernel size(s) (0 = adaptive ECA-Net formula -> 5 for D=768; default: [0]).",
    )
    parser.add_argument(
        "--eca-lrs",
        nargs="+",
        type=float,
        default=None,
        help="Optional separate AdamW learning rate(s) for ECA params (default: same as --conv-lrs).",
    )
    parser.add_argument(
        "--weight-decays",
        nargs="+",
        type=float,
        default=[DEFAULT_WEIGHT_DECAY],
        help=f"AdamW weight decay(s) (default: [{DEFAULT_WEIGHT_DECAY}]).",
    )
    parser.add_argument(
        "--cosface-scales",
        nargs="+",
        type=float,
        default=[DEFAULT_COSFACE_SCALE],
        help=f"CosFace logit scale(s) s (default: [{DEFAULT_COSFACE_SCALE}]).",
    )
    parser.add_argument(
        "--cosface-margins",
        nargs="+",
        type=float,
        default=[DEFAULT_COSFACE_MARGIN],
        help=f"CosFace cosine margin(s) m (default: [{DEFAULT_COSFACE_MARGIN}]).",
    )
    parser.add_argument(
        "--etf-dr-weights",
        nargs="+",
        type=float,
        default=[DEFAULT_ETF_DR_WEIGHT],
        help=f"DR loss weight(s) for etf_dr_cosface (default: [{DEFAULT_ETF_DR_WEIGHT}]).",
    )
    # Training & early stopping defaults (matching Exp #4 survivors)
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Max training epochs per run (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=f"Early stopping patience in epochs (0 disables; default: {DEFAULT_PATIENCE}).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=DEFAULT_MIN_DELTA,
        help=f"Minimum val metric improvement to reset patience (default: {DEFAULT_MIN_DELTA}).",
    )
    parser.add_argument(
        "--es-metric",
        type=str.lower,
        choices=["val_passage_macro_f1", "val_passage_balanced_acc", "val_passage_top1_acc"],
        default="val_passage_macro_f1",
        help="Validation metric monitored for early stopping (default: val_passage_macro_f1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Effective mini-batch size per optimizer step (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=DEFAULT_MICRO_BATCH_SIZE,
        help=(
            f"Max passages per length-sorted micro-batch for Conv1D gradient accumulation "
            f"(default: {DEFAULT_MICRO_BATCH_SIZE}; exact mathematical equivalence to --batch-size)."
        ),
    )
    parser.add_argument(
        "--max-tokens-per-microbatch",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_MICROBATCH,
        help=(
            f"Max padded tokens (B_micro * L_max) per Conv1D training micro-batch "
            f"(default: {DEFAULT_MAX_TOKENS_PER_MICROBATCH}; keeps peak MPS/GPU VRAM bounded even for 1200+ token passages)."
        ),
    )
    parser.add_argument(
        "--eval-max-tokens",
        type=int,
        default=DEFAULT_EVAL_MAX_TOKENS,
        help=(
            f"Max padded tokens (B_eval * L_max) per Conv1D eval batch "
            f"(default: {DEFAULT_EVAL_MAX_TOKENS})."
        ),
    )
    parser.add_argument(
        "--mps-cache-limit-gb",
        type=float,
        default=DEFAULT_MPS_CACHE_LIMIT_GB,
        help=(
            f"Flush PyTorch MPS private allocator cache when driver memory exceeds this GiB threshold "
            f"(default: {DEFAULT_MPS_CACHE_LIMIT_GB}; 0 disables)."
        ),
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help=(
            f"Evaluation batch size (0=auto: {DEFAULT_EVAL_BATCH_SIZE_CONV} for Conv1D, "
            f"{DEFAULT_EVAL_BATCH_SIZE_BAG} for no-Conv1D)."
        ),
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=DEFAULT_GRAD_CLIP,
        help=f"Max gradient norm clipping (<=0 disables; default: {DEFAULT_GRAD_CLIP}).",
    )
    parser.add_argument(
        "--dtype",
        type=str.lower,
        choices=["auto", "fp32", "fp16", "bf16"],
        default="fp32",
        help=(
            "Compute precision for Conv1D forward/backward "
            "('auto' picks bf16 on CUDA if supported else fp16 on CUDA, fp32 on MPS/CPU; default: fp32)."
        ),
    )
    parser.add_argument(
        "--no-preload-gpu",
        action="store_true",
        help="Disable preloading CSR passage tensors onto GPU VRAM (enabled by default on CUDA).",
    )
    # Optional Signed GeM args (only active when --poolings includes signed_gem)
    parser.add_argument("--gem-p-lr", type=float, default=DEFAULT_GEM_P_LR)
    parser.add_argument("--init-p", type=float, default=DEFAULT_INIT_P)
    parser.add_argument("--p-min", type=float, default=DEFAULT_P_MIN)
    parser.add_argument("--p-max", type=float, default=DEFAULT_P_MAX)
    # Post-hoc Linear(768 -> 18) probe
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--probe-patience", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--skip-linear-probe",
        action="store_true",
        help="Skip post-hoc frozen-embedding Linear(768->18) probe training.",
    )
    # Split & runtime options
    parser.add_argument(
        "--val-mode",
        type=str.lower,
        choices=["prompt_group", "official"],
        default="prompt_group",
        help="Validation split strategy (default: prompt_group).",
    )
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help=(
            "Compute device ('auto' uses CUDA if available, else MPS for Conv1D runs "
            "and multi-core CPU for no-Conv1D embedding_bag runs)."
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Rebuild tokenized passage cache from aggregated_train.csv instead of reusing cache.",
    )
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument(
        "--report-prefix",
        type=str,
        default="experiment_5_conv1d",
        help="Filename prefix for combined JSON/CSV/MD reports (default: experiment_5_conv1d).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip training any run whose output checkpoint already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved multi-param sweep plan (all runs, params, stems) and exit.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show matplotlib windows interactively after saving PNGs.",
    )
    return parser.parse_args()


def expand_sweep_configs(args: argparse.Namespace) -> List[RunConfig]:
    """Expand CLI sweep flags into an ordered, deduplicated list of RunConfigs.

    For each architectural/hyperparameter setting, pairs both selected losses
    (default: cosface and etf_dr_cosface) sequentially.
    """
    losses: List[str] = []
    for item in args.losses:
        if item == "all":
            for l in LOSS_CHOICES:
                if l not in losses:
                    losses.append(l)
        elif item not in losses:
            losses.append(item)

    conv_configs: List[str] = []
    for item in args.conv_configs:
        if item == "all":
            for c in DEFAULT_CONV_SWEEP:
                if c not in conv_configs:
                    conv_configs.append(c)
        elif item not in conv_configs:
            conv_configs.append(item)

    poolings: List[str] = []
    for p in args.poolings:
        if p not in poolings:
            poolings.append(p)

    eca_modes: List[str] = []
    for em in getattr(args, "eca_modes", [DEFAULT_ECA_MODE]):
        if em not in eca_modes:
            eca_modes.append(em)

    eca_ks: List[int] = []
    for ek in getattr(args, "eca_kernel_sizes", [DEFAULT_ECA_KERNEL_SIZE]):
        if int(ek) not in eca_ks:
            eca_ks.append(int(ek))

    seen = set()
    runs: List[RunConfig] = []

    for conv_cfg, pooling, lr, wd, scale, margin in itertools.product(
        conv_configs,
        poolings,
        args.lrs,
        args.weight_decays,
        args.cosface_scales,
        args.cosface_margins,
    ):
        conv_lr_list = [lr] if (args.conv_lrs is None or conv_cfg == "none") else args.conv_lrs
        eff_eca_modes = ["none"] if conv_cfg == "none" else eca_modes
        for conv_lr in conv_lr_list:
            for eca_mode in eff_eca_modes:
                eff_ks = [0] if eca_mode == "none" else eca_ks
                eca_lr_list = (
                    [None]
                    if (getattr(args, "eca_lrs", None) is None or eca_mode == "none")
                    else [float(v) for v in args.eca_lrs]
                )
                for ek in eff_ks:
                    for eca_lr in eca_lr_list:
                        for loss_key in losses:
                            dr_list = (
                                args.etf_dr_weights
                                if LOSS_SPECS[loss_key].uses_frozen_etf
                                else [DEFAULT_ETF_DR_WEIGHT]
                            )
                            for dr_w in dr_list:
                                cfg = RunConfig(
                                    loss_key=loss_key,
                                    conv_config=conv_cfg,
                                    pooling=pooling,
                                    lr=float(lr),
                                    conv_lr=float(conv_lr),
                                    weight_decay=float(wd),
                                    cosface_scale=float(scale),
                                    cosface_margin=float(margin),
                                    etf_dr_weight=float(dr_w),
                                    eca_mode=eca_mode,
                                    eca_kernel_size=int(ek),
                                    eca_lr=eca_lr,
                                )
                                if cfg not in seen:
                                    seen.add(cfg)
                                    runs.append(cfg)
    return runs


def resolve_device(device_arg: str, uses_conv: bool) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if uses_conv and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_compute_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "auto":
        if device.type == "cuda":
            bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            return torch.bfloat16 if bf16_ok else torch.float16
        return torch.float32
    if dtype_arg == "fp16":
        if device.type == "cpu":
            print("  [WARN] --dtype fp16 requested on CPU; falling back to fp32.")
            return torch.float32
        return torch.float16
    if dtype_arg == "bf16":
        if device.type == "mps":
            print("  [WARN] --dtype bf16 not supported on PyTorch 2.0 MPS; falling back to fp32.")
            return torch.float32
        if device.type == "cuda" and not getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            print("  [WARN] --dtype bf16 not natively supported on this CUDA GPU; falling back to fp16.")
            return torch.float16
        return torch.bfloat16
    return torch.float32


def load_pt(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_prompt_grouped_split(
    df: pd.DataFrame,
    val_mode: str,
    val_frac: float,
    split_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact same leak-free prompt_id-grouped split as Experiment #3 & #4."""
    is_official = df["is_official"].astype(bool).to_numpy()
    near_train = df["flag_near_train_prompt"].fillna(False).astype(bool).to_numpy()
    prompts = df["prompt_id"].astype(str).to_numpy()

    if val_mode == "official":
        val_mask = is_official
        train_mask = (~is_official) & (~near_train)
        official_val_mask = val_mask.copy()
        return train_mask, val_mask, official_val_mask

    if val_mode == "prompt_group":
        if not (0.0 < val_frac < 1.0):
            raise ValueError(f"--val-frac must be in (0, 1), got {val_frac}")

        rng = np.random.default_rng(split_seed)
        off_prompts = np.array(sorted(set(prompts[is_official])))
        rng.shuffle(off_prompts)
        n_off_val = max(1, int(round(len(off_prompts) * val_frac)))
        val_off_set = set(off_prompts[:n_off_val].tolist())

        near_prompt_set = set(prompts[near_train].tolist())
        ext_prompts = np.array(
            sorted(set(prompts[~is_official]) - near_prompt_set)
        )
        rng.shuffle(ext_prompts)
        n_ext_val = max(1, int(round(len(ext_prompts) * val_frac)))
        val_ext_set = set(ext_prompts[:n_ext_val].tolist())

        val_prompt_set = val_off_set | val_ext_set
        val_mask = np.fromiter(
            (p in val_prompt_set for p in prompts), dtype=bool, count=len(prompts)
        )
        train_mask = ~val_mask
        official_val_mask = val_mask & is_official
        return train_mask, val_mask, official_val_mask

    raise ValueError(f"Unsupported val_mode: {val_mode}")


def tokenize_split_passages(
    df: pd.DataFrame,
    mask: np.ndarray,
    models: List[str],
    tokenizer: Tokenizer,
    split_label: str,
) -> Tuple[List[List[int]], List[int], List[int], List[Dict[int, float]], Dict[str, int]]:
    sub_df = df.loc[mask, ["prompt_id", "model", "text"]]
    model_to_idx = {m: i for i, m in enumerate(models)}

    texts_all = sub_df["text"].astype(str).tolist()
    model_indices = [model_to_idx[m] for m in sub_df["model"].tolist()]
    prompt_strs = sub_df["prompt_id"].astype(str).tolist()
    prompt_to_gid: Dict[str, int] = {}

    passages: List[List[int]] = []
    labels: List[int] = []
    prompt_gids: List[int] = []

    raw_sums: List[Dict[int, float]] = [defaultdict(float) for _ in models]
    non_empty_counts = [0] * len(models)

    total = len(texts_all)
    t0 = time.perf_counter()
    for start in range(0, total, TOKENIZE_CHUNK_SIZE):
        end = min(start + TOKENIZE_CHUNK_SIZE, total)
        encodings = tokenizer.encode_batch(texts_all[start:end])
        for enc, m_idx, p_str in zip(
            encodings, model_indices[start:end], prompt_strs[start:end]
        ):
            ids = enc.ids
            L = len(ids)
            if L == 0:
                continue
            gid = prompt_to_gid.get(p_str)
            if gid is None:
                gid = len(prompt_to_gid)
                prompt_to_gid[p_str] = gid

            passages.append(ids)
            labels.append(m_idx)
            prompt_gids.append(gid)

            non_empty_counts[m_idx] += 1
            inv_L = 1.0 / L
            target = raw_sums[m_idx]
            for tid in ids:
                target[tid] += inv_L

        if end == total or (start // TOKENIZE_CHUNK_SIZE) % 20 == 19:
            elapsed = time.perf_counter() - t0
            print(
                f"  Tokenized {split_label:12s}: {end:7,d}/{total:7,d} rows ({elapsed:.1f}s)"
            )

    weight_maps: List[Dict[int, float]] = []
    per_model_counts: Dict[str, int] = {}
    for m_idx, m_name in enumerate(models):
        cnt = non_empty_counts[m_idx]
        per_model_counts[m_name] = cnt
        if cnt > 0:
            inv_cnt = 1.0 / cnt
            weight_maps.append(
                {tid: val * inv_cnt for tid, val in raw_sums[m_idx].items()}
            )
        else:
            weight_maps.append({})

    return passages, labels, prompt_gids, weight_maps, per_model_counts


def pack_passages_csr(
    passages: List[List[int]],
    labels: List[int],
    prompt_gids: List[int],
    tid_to_col: Dict[int, int],
) -> Dict[str, torch.Tensor]:
    total_tokens = sum(len(p) for p in passages)
    flat_ids = np.empty(total_tokens, dtype=np.int32)
    offsets = np.empty(len(passages) + 1, dtype=np.int64)
    pos = 0
    for i, p in enumerate(passages):
        offsets[i] = pos
        for tid in p:
            flat_ids[pos] = tid_to_col[tid]
            pos += 1
    offsets[len(passages)] = pos

    return {
        "flat_ids": torch.from_numpy(flat_ids),
        "offsets": torch.from_numpy(offsets),
        "labels": torch.tensor(labels, dtype=torch.long),
        "prompt_gids": torch.tensor(prompt_gids, dtype=torch.int32),
    }


def load_or_build_passage_cache(
    val_mode: str,
    val_frac: float,
    split_seed: int,
    use_cache: bool,
) -> Dict[str, Any]:
    vf_tag = f"{val_frac:.3f}".replace(".", "p")
    fname = f"passages_{val_mode}_vf{vf_tag}_s{split_seed}.pt"

    if use_cache:
        for candidate_path in (EXP4_CACHE_DIR / fname, CACHE_DIR / fname):
            if candidate_path.exists():
                print(f"Loading cached tokenized passages from {candidate_path}")
                return load_pt(candidate_path)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / fname
    print(f"Reading {DATA_PATH} and building leak-free '{val_mode}' passage cache...")
    df = pd.read_csv(
        DATA_PATH,
        usecols=["prompt_id", "text", "model", "is_official", "flag_near_train_prompt"],
    )
    models = sorted(df["model"].unique().tolist())
    assert len(models) == 18, f"Expected 18 models, found {len(models)}"

    train_mask, val_mask, official_val_mask = build_prompt_grouped_split(
        df, val_mode=val_mode, val_frac=val_frac, split_seed=split_seed
    )

    train_prompts = set(df.loc[train_mask, "prompt_id"].astype(str))
    val_prompts = set(df.loc[val_mask, "prompt_id"].astype(str))
    overlap = len(train_prompts & val_prompts)
    assert overlap == 0, f"Prompt leakage detected: {overlap} shared prompt_ids!"

    tokenizer = Tokenizer.from_pretrained(TOKENIZER_NAME)
    vocab_size = tokenizer.get_vocab_size()

    tr_p, tr_y, tr_g, tr_maps, tr_counts = tokenize_split_passages(
        df, train_mask, models, tokenizer, "train"
    )
    va_p, va_y, va_g, va_maps, va_counts = tokenize_split_passages(
        df, val_mask, models, tokenizer, "val"
    )

    for m in models:
        assert tr_counts[m] > 0, f"Model {m} has 0 train rows!"
        assert va_counts[m] > 0, f"Model {m} has 0 val rows!"

    has_official_val = int(official_val_mask.sum()) > 0
    off_p: Optional[List[List[int]]] = None
    off_y: List[int] = []
    off_g: List[int] = []
    off_maps: Optional[List[Dict[int, float]]] = None
    off_counts: Dict[str, int] = {}
    if has_official_val:
        if val_mode == "official":
            off_p, off_y, off_g = va_p, va_y, va_g
            off_maps, off_counts = va_maps, dict(va_counts)
        else:
            off_p, off_y, off_g, off_maps, off_counts = tokenize_split_passages(
                df, official_val_mask, models, tokenizer, "official_val"
            )
            if any(off_counts[m] == 0 for m in models):
                off_maps = None

    active_ids_set = set()
    for w_map in tr_maps + va_maps:
        active_ids_set.update(w_map.keys())
    if off_maps is not None:
        for w_map in off_maps:
            active_ids_set.update(w_map.keys())

    active_token_ids = sorted(active_ids_set)
    tid_to_col = {tid: col for col, tid in enumerate(active_token_ids)}

    print("  Packing CSR passage tensors...")
    train_csr = pack_passages_csr(tr_p, tr_y, tr_g, tid_to_col)
    val_csr = pack_passages_csr(va_p, va_y, va_g, tid_to_col)
    official_val_csr = (
        pack_passages_csr(off_p, off_y, off_g, tid_to_col)
        if off_p is not None and len(off_p) > 0
        else None
    )

    train_active_tokens = set()
    for w_map in tr_maps:
        train_active_tokens.update(w_map.keys())
    val_active_tokens = set()
    for w_map in va_maps:
        val_active_tokens.update(w_map.keys())

    split_stats: Dict[str, Any] = {
        "val_mode": val_mode,
        "val_frac": val_frac,
        "split_seed": split_seed,
        "total_rows_csv": int(len(df)),
        "train_rows": int(sum(tr_counts.values())),
        "val_rows": int(sum(va_counts.values())),
        "official_val_rows": int(sum(off_counts.values())),
        "train_unique_prompts": int(len(train_prompts)),
        "val_unique_prompts": int(len(val_prompts)),
        "prompt_overlap": overlap,
        "train_unique_tokens": int(len(train_active_tokens)),
        "val_unique_tokens": int(len(val_active_tokens)),
        "val_unseen_tokens": int(len(val_active_tokens - train_active_tokens)),
        "per_model_train_rows": tr_counts,
        "per_model_val_rows": va_counts,
        "per_model_official_val_rows": off_counts,
    }

    payload = {
        "models": models,
        "vocab_size": vocab_size,
        "active_token_ids": torch.tensor(active_token_ids, dtype=torch.long),
        "train_csr": train_csr,
        "val_csr": val_csr,
        "official_val_csr": official_val_csr,
        "split_stats": split_stats,
    }
    torch.save(payload, cache_path)
    print(f"Saved passage cache to {cache_path}")
    return payload


def slice_csr_batch(
    flat_ids: np.ndarray,
    offsets: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather variable-length token ID lists for F.embedding_bag (no-Conv1D path)."""
    starts = offsets[indices]
    ends = offsets[indices + 1]
    lengths = ends - starts
    total = int(lengths.sum())

    batch_ids = np.empty(total, dtype=np.int64)
    batch_offsets = np.empty(len(indices), dtype=np.int64)
    pos = 0
    for i in range(len(indices)):
        s = int(starts[i])
        e = int(ends[i])
        ln = e - s
        batch_offsets[i] = pos
        batch_ids[pos : pos + ln] = flat_ids[s:e]
        pos += ln

    nb = device.type == "cuda"
    return (
        torch.from_numpy(batch_ids).to(device, non_blocking=nb),
        torch.from_numpy(batch_offsets).to(device, non_blocking=nb),
        torch.from_numpy(labels[indices].astype(np.int64)).to(device, non_blocking=nb),
    )


FIXED_L_BUCKETS: Tuple[int, ...] = (64, 128, 192, 256, 320, 384, 512, 1280)


def _bucket_for_len(L: int) -> int:
    for lb in FIXED_L_BUCKETS:
        if L <= lb:
            return lb
    return ((L + 63) // 64) * 64


def iter_fixed_shape_batches(
    indices: np.ndarray,
    lengths_all: np.ndarray,
    max_batch_size: int,
    max_tokens: int,
):
    """Group passages into fixed (b_fixed, l_fixed) buckets.

    Prevents Apple Metal / MPSGraph from compiling & leaking thousands of distinct
    (B, L) execution graphs while keeping padded token count <= max_tokens.
    Yields (slice_indices, b_fixed, l_fixed).
    """
    buckets: Dict[int, List[int]] = {}
    for idx in indices:
        lb = _bucket_for_len(int(lengths_all[idx]))
        buckets.setdefault(lb, []).append(int(idx))
    for lb in sorted(buckets.keys()):
        arr = np.array(buckets[lb], dtype=np.int64)
        b_fixed = (
            max(1, min(max_batch_size, max_tokens // lb))
            if max_tokens > 0
            else max_batch_size
        )
        for s in range(0, len(arr), b_fixed):
            yield arr[s : s + b_fixed], b_fixed, lb


def cuda_autocast(dtype: torch.dtype):
    """Non-deprecated torch.amp.autocast('cuda', ...) with fallback for older PyTorch."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=dtype)
    return torch.cuda.amp.autocast(dtype=dtype)


def make_cuda_grad_scaler(enabled: bool):
    """Non-deprecated torch.amp.GradScaler('cuda', ...) with fallback for older PyTorch."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class DeviceCSR:
    """GPU/MPS-resident CSR passage split (~172 MB train, ~40 MB val) for zero-copy vectorized slicing.

    Caches pre-sorted GPU eval index plans so evaluation runs with zero Python sorting,
    zero H2D index transfers, zero .item() GPU syncs, and <1% padding waste.
    """

    def __init__(self, csr: Dict[str, torch.Tensor], device: torch.device) -> None:
        self.device = device
        self.flat_ids = csr["flat_ids"].to(device=device, dtype=torch.int32)
        self.offsets = csr["offsets"].to(device=device, dtype=torch.int64)
        self.labels = csr["labels"].to(device=device, dtype=torch.int64)
        self.lengths_np = (csr["offsets"].numpy()[1:] - csr["offsets"].numpy()[:-1]).astype(
            np.int64
        )
        self.lengths_t = torch.from_numpy(self.lengths_np).to(device=device, dtype=torch.int64)
        self.n_passages = int(len(self.lengths_np))
        self.total_tokens = int(self.flat_ids.numel())
        self._max_pos_len = 0
        self._pos_arange: Optional[torch.Tensor] = None
        self._eval_plan_cache: Dict[
            Tuple[int, int, int], Tuple[torch.Tensor, List[Tuple[int, int, int]]]
        ] = {}

    def vram_bytes(self) -> int:
        return int(
            self.flat_ids.numel() * self.flat_ids.element_size()
            + self.offsets.numel() * self.offsets.element_size()
            + self.labels.numel() * self.labels.element_size()
            + self.lengths_t.numel() * self.lengths_t.element_size()
        )

    def _get_pos(self, l_max: int) -> torch.Tensor:
        if self._pos_arange is None or l_max > self._max_pos_len:
            alloc_l = max(l_max, 1280)
            self._pos_arange = torch.arange(alloc_l, device=self.device, dtype=torch.int64).unsqueeze(0)
            self._max_pos_len = alloc_l
        return self._pos_arange[:, :l_max]

    def get_sorted_eval_plan(
        self,
        max_batch_size: int,
        max_tokens: int,
        align_l: int = 8,
    ) -> Tuple[torch.Tensor, List[Tuple[int, int, int]]]:
        """Precompute length-sorted GPU index tensor + tight (start, end, l_max) slices once."""
        key = (int(max_batch_size), int(max_tokens), int(align_l))
        cached = self._eval_plan_cache.get(key)
        if cached is not None:
            return cached

        order = np.argsort(self.lengths_np, kind="mergesort").astype(np.int64)
        sorted_lens = self.lengths_np[order]
        slices: List[Tuple[int, int, int]] = []
        n = len(order)
        s = 0
        while s < n:
            e = s + 1
            while e < n and (e - s) < max_batch_size:
                if max_tokens > 0 and (e - s + 1) * int(sorted_lens[e]) > max_tokens:
                    break
                e += 1
            l_max = max(1, int(sorted_lens[e - 1]))
            if align_l > 1:
                l_max = ((l_max + align_l - 1) // align_l) * align_l
            slices.append((s, e, l_max))
            s = e

        order_gpu = torch.from_numpy(order).to(self.device)
        plan = (order_gpu, slices)
        self._eval_plan_cache[key] = plan
        return plan

    def slice_padded_batch_gpu(
        self,
        idx_t: torch.Tensor,
        l_max: int,
        fixed_b: Optional[int] = None,
        include_labels: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Zero-sync, zero-H2D-copy gather from an on-device index tensor `idx_t` and known `l_max`."""
        B_real = int(idx_t.numel())
        L_max = max(1, int(l_max))
        starts = self.offsets.index_select(0, idx_t)
        lens_real = self.lengths_t.index_select(0, idx_t)

        pos = self._get_pos(L_max)  # (1, L_max)
        valid = pos < lens_real.unsqueeze(1)  # (B_real, L_max)
        gather_idx = (starts.unsqueeze(1) + pos).clamp(max=max(0, self.total_tokens - 1))
        ids_real = self.flat_ids.index_select(0, gather_idx.reshape(-1)).view(B_real, L_max).long()
        ids_real = ids_real * valid  # zero out padding indices without allocating scalar tensor
        mask_real = valid.to(dtype=torch.float32).unsqueeze(1)  # (B_real, 1, L_max)
        lens_real_f = lens_real.to(dtype=torch.float32).unsqueeze(1)  # (B_real, 1)

        B_target = fixed_b if (fixed_b is not None and fixed_b > B_real) else B_real
        if B_target > B_real:
            pad_rows = B_target - B_real
            ids_t = F.pad(ids_real, (0, 0, 0, pad_rows), value=0)
            mask_t = F.pad(mask_real, (0, 0, 0, 0, 0, pad_rows), value=0.0)
            lengths_t = F.pad(lens_real_f, (0, 0, 0, pad_rows), value=1.0)
        else:
            ids_t = ids_real
            mask_t = mask_real
            lengths_t = lens_real_f

        y_t = self.labels.index_select(0, idx_t) if include_labels else None
        return ids_t, mask_t, lengths_t, y_t

    def slice_padded_batch(
        self,
        indices: np.ndarray,
        fixed_b: Optional[int] = None,
        fixed_l: Optional[int] = None,
        include_labels: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Vectorized on-device CSR -> padded (B, L) gather (zero Python loops, zero PCIe data copy)."""
        idx_np = np.asarray(indices, dtype=np.int64)
        l_max = (
            int(fixed_l)
            if fixed_l is not None
            else (int(self.lengths_np[idx_np].max()) if len(idx_np) > 0 else 1)
        )
        idx_t = torch.from_numpy(idx_np).to(self.device, non_blocking=(self.device.type == "cuda"))
        return self.slice_padded_batch_gpu(
            idx_t=idx_t,
            l_max=l_max,
            fixed_b=fixed_b,
            include_labels=include_labels,
        )


def preload_device_csrs(
    cache: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Optional[DeviceCSR]]:
    """Preload all CSR splits once onto GPU VRAM (~215 MB total) for zero-copy training & eval."""
    t0 = time.perf_counter()
    train_dev = DeviceCSR(cache["train_csr"], device)
    val_dev = DeviceCSR(cache["val_csr"], device)
    off_csr = cache.get("official_val_csr")
    off_dev = DeviceCSR(off_csr, device) if off_csr is not None else None
    total_mb = (
        train_dev.vram_bytes()
        + val_dev.vram_bytes()
        + (off_dev.vram_bytes() if off_dev is not None else 0)
    ) / (1024 ** 2)
    print(
        f"Preloaded all CSR splits onto {device} ({total_mb:.1f} MB VRAM) "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    return {"train": train_dev, "val": val_dev, "official_val": off_dev}


def iter_cuda_sorted_microbatches(
    macro_indices: np.ndarray,
    lengths_all: np.ndarray,
    max_batch_size: int,
    max_tokens: int,
    device: torch.device,
    align_l: int = 8,
):
    """Sort one i.i.d. macro-batch by length, upload indices once, and yield tight GPU micro-batch views.

    Eliminates per-microbatch H2D copies, Python bucket dicts, and `.item()` GPU syncs while
    preserving exact mathematical equivalence to uniform macro-batch gradient accumulation.
    """
    macro_lens = lengths_all[macro_indices]
    order = np.argsort(macro_lens, kind="mergesort")
    sorted_idx_np = macro_indices[order].astype(np.int64, copy=False)
    sorted_lens = macro_lens[order]
    sorted_idx_gpu = torch.from_numpy(sorted_idx_np).to(device, non_blocking=(device.type == "cuda"))

    n = len(sorted_idx_np)
    s = 0
    while s < n:
        e = s + 1
        while e < n and (e - s) < max_batch_size:
            if max_tokens > 0 and (e - s + 1) * int(sorted_lens[e]) > max_tokens:
                break
            e += 1
        l_max = max(1, int(sorted_lens[e - 1]))
        if align_l > 1:
            l_max = ((l_max + align_l - 1) // align_l) * align_l
        yield sorted_idx_gpu[s:e], e - s, l_max
        s = e


def slice_csr_padded_batch(
    flat_ids: np.ndarray,
    offsets: np.ndarray,
    labels: Optional[np.ndarray],
    indices: np.ndarray,
    pad_idx: int,
    device: torch.device,
    fixed_b: Optional[int] = None,
    fixed_l: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Gather passages into a padded (B, L) token-ID matrix + (B, 1, L) float mask.

    When fixed_b/fixed_l are provided (on MPS), pads trailing dummy rows with mask=0.0
    and lengths=1.0 so MPSGraph sees a tiny constant set of (B, L) shapes; caller slices
    encoded outputs to `[:len(indices)]`.
    """
    starts = offsets[indices]
    ends = offsets[indices + 1]
    lengths_np = (ends - starts).astype(np.int64)
    B_real = len(indices)
    B = fixed_b if (fixed_b is not None and fixed_b >= B_real) else B_real
    L_max = fixed_l if (fixed_l is not None) else (int(lengths_np.max()) if B_real > 0 else 1)

    padded = np.full((B, L_max), pad_idx, dtype=np.int64)
    mask_np = np.zeros((B, 1, L_max), dtype=np.float32)
    lens_out = np.ones((B, 1), dtype=np.float32)
    for i in range(B_real):
        s = int(starts[i])
        e = int(ends[i])
        ln = e - s
        padded[i, :ln] = flat_ids[s:e]
        mask_np[i, 0, :ln] = 1.0
        lens_out[i, 0] = float(ln)

    nb = device.type == "cuda"
    ids_t = torch.from_numpy(padded).to(device, non_blocking=nb)
    mask_t = torch.from_numpy(mask_np).to(device, non_blocking=nb)
    lengths_t = torch.from_numpy(lens_out).to(device, non_blocking=nb)
    y_t = (
        torch.from_numpy(labels[indices].astype(np.int64)).to(device, non_blocking=nb)
        if labels is not None
        else None
    )
    return ids_t, mask_t, lengths_t, y_t


def _mean_bag(
    weight: torch.Tensor,
    batch_ids: torch.Tensor,
    batch_offsets: torch.Tensor,
) -> torch.Tensor:
    if weight.device.type == "mps":
        B = batch_offsets.size(0)
        total = batch_ids.size(0)
        ends = torch.empty_like(batch_offsets)
        ends[:-1] = batch_offsets[1:]
        ends[-1] = total
        lengths = (ends - batch_offsets).to(torch.int32)
        row_idx = torch.arange(
            B, device=weight.device, dtype=torch.int32
        ).repeat_interleave(lengths)
        embs = weight[batch_ids]
        out = torch.zeros((B, weight.size(1)), device=weight.device, dtype=weight.dtype)
        out.index_add_(0, row_idx.long(), embs)
        return out / lengths.clamp(min=1).float().unsqueeze(1)

    return F.embedding_bag(batch_ids, weight, batch_offsets, mode="mean")


def empty_device_cache(device: torch.device, mps_limit_gb: float = 0.0) -> None:
    """Release cached allocator pools on MPS/CUDA to prevent variable-length fragmentation OOM."""
    if device.type == "mps":
        empty_fn = getattr(getattr(torch, "mps", None), "empty_cache", None) or getattr(
            torch._C, "_mps_emptyCache", None
        )
        drv_fn = getattr(
            getattr(torch, "mps", None), "driver_allocated_memory", None
        ) or getattr(torch._C, "_mps_driverAllocatedMemory", None)
        if empty_fn is not None:
            if mps_limit_gb <= 0.0:
                empty_fn()
            elif drv_fn is not None and drv_fn() > mps_limit_gb * (1024 ** 3):
                empty_fn()
    elif device.type == "cuda":
        if mps_limit_gb <= 0.0:
            torch.cuda.empty_cache()


def iter_length_sorted_token_batches(
    sorted_indices: np.ndarray,
    lengths_all: np.ndarray,
    max_batch_size: int,
    max_tokens: int,
):
    """Yield slices of length-ascending indices keeping (B_micro * L_max) <= max_tokens.

    Always yields at least 1 passage per micro-batch so even the longest passage succeeds
    with a bounded, constant activation memory footprint.
    """
    n = len(sorted_indices)
    s = 0
    while s < n:
        e = s + 1
        while e < n and (e - s) < max_batch_size:
            if max_tokens > 0 and (e - s + 1) * int(lengths_all[sorted_indices[e]]) > max_tokens:
                break
            e += 1
        yield sorted_indices[s:e]
        s = e


def forward_passages_conv(
    active_weight: torch.Tensor,
    conv_block: ResidualConv1DBlock,
    pooling: str,
    gem_pool: Optional[SignedGeMPooling],
    ids_padded: torch.Tensor,
    mask: torch.Tensor,
    lengths: torch.Tensor,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode padded (B, L) passages via nn.Embedding -> ResidualConv1D(+ECA) -> Pool -> L2 Norm.

    Padding positions hold index 0 in `ids_padded` and are immediately zeroed by `mask`
    inside `conv_block` (so zero gradient flows into row 0 from padding and no 157 MB
    embedding-table F.pad copy is allocated per micro-batch).
    """
    if active_weight.device.type == "mps":
        # Native (B, L, D) zero-permute path via GEMM/depthwise shift-add (1.5x-2.5x faster on MPS)
        mask_bl1 = mask.transpose(1, 2)  # (B, L, 1)
        if compute_dtype != active_weight.dtype:
            x_bld = F.embedding(ids_padded, active_weight.to(compute_dtype))
            y_bld = conv_block.forward_bld(x_bld, mask_bl1.to(compute_dtype), lengths)
        else:
            x_bld = F.embedding(ids_padded, active_weight)
            y_bld = conv_block.forward_bld(x_bld, mask_bl1, lengths)
        if pooling == "mean":
            # y_bld is already strictly 0 on padding -> reduce directly into fp32
            h = y_bld.sum(dim=1, dtype=torch.float32) / lengths.clamp(min=1.0)
        elif pooling == "signed_gem":
            assert gem_pool is not None
            y_f = y_bld.float()
            mask_f = mask_bl1.float()
            y_pow = gem_pool.transform_embeddings(y_f) * mask_f
            m = y_pow.sum(dim=1) / lengths.clamp(min=1.0)
            h = gem_pool.finalize_pool(m)
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")
        return F.normalize(h, p=2, dim=1)

    if compute_dtype != active_weight.dtype and active_weight.device.type == "cuda":
        with cuda_autocast(compute_dtype):
            x = F.embedding(ids_padded, active_weight).permute(0, 2, 1)  # (B, D, L)
            y = conv_block(x, mask, lengths)
    elif compute_dtype != active_weight.dtype:
        x = F.embedding(ids_padded, active_weight.to(compute_dtype)).permute(0, 2, 1)
        y = conv_block(x, mask.to(compute_dtype), lengths)
    else:
        x = F.embedding(ids_padded, active_weight).permute(0, 2, 1)  # (B, D, L)
        y = conv_block(x, mask, lengths)

    if pooling == "mean":
        # y is already strictly 0 on padding -> direct fp32 reduction avoids full (B, D, L) fp32 copy
        h = y.sum(dim=2, dtype=torch.float32) / lengths.clamp(min=1.0)
    elif pooling == "signed_gem":
        assert gem_pool is not None
        y_f = y.float()
        mask_f = mask.float()
        y_pow = gem_pool.transform_embeddings(y_f) * mask_f
        m = y_pow.sum(dim=2) / lengths.clamp(min=1.0)
        h = gem_pool.finalize_pool(m)
    else:
        raise ValueError(f"Unsupported pooling: {pooling}")
    return F.normalize(h, p=2, dim=1)


def forward_passages_bag(
    active_weight: torch.Tensor,
    pooling: str,
    gem_pool: Optional[SignedGeMPooling],
    batch_ids: torch.Tensor,
    batch_offsets: torch.Tensor,
) -> torch.Tensor:
    """Fast bag-of-tokens path when conv_config == 'none'."""
    if pooling == "mean":
        h = _mean_bag(active_weight, batch_ids, batch_offsets)
    elif pooling == "signed_gem":
        assert gem_pool is not None
        if active_weight.device.type == "cuda":
            w_pow = gem_pool.transform_embeddings(active_weight)
            m = _mean_bag(w_pow, batch_ids, batch_offsets)
        else:
            uniq_ids, inv_ids = torch.unique(batch_ids, return_inverse=True)
            sub_w = active_weight.index_select(0, uniq_ids)
            w_pow = gem_pool.transform_embeddings(sub_w)
            m = _mean_bag(w_pow, inv_ids, batch_offsets)
        h = gem_pool.finalize_pool(m)
    else:
        raise ValueError(f"Unsupported pooling: {pooling}")
    return F.normalize(h, p=2, dim=1)


@torch.no_grad()
def encode_split(
    active_weight: torch.Tensor,
    conv_block: Optional[ResidualConv1DBlock],
    pooling: str,
    gem_pool: Optional[SignedGeMPooling],
    csr: Dict[str, torch.Tensor],
    batch_size: int,
    compute_dtype: torch.dtype = torch.float32,
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    mps_cache_limit_gb: float = DEFAULT_MPS_CACHE_LIMIT_GB,
    dev_csr: Optional[DeviceCSR] = None,
    return_on_device: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode all passages in a CSR split into L2-normalized float32 embeddings.

    On CUDA with GPU-resident `dev_csr`, uses cached length-sorted GPU eval plans
    (<1% padding waste, zero CPU loops, zero per-batch GPU->CPU syncs) and can
    return `(z, labels)` directly on GPU when `return_on_device=True`.
    """
    dev = active_weight.device
    D = active_weight.size(1)

    if conv_block is None:
        flat = csr["flat_ids"].numpy()
        off = csr["offsets"].numpy()
        labels = csr["labels"].clone()
        n = len(labels)
        out = torch.empty((n, D), dtype=torch.float32)
        eval_dev = torch.device("cpu") if dev.type == "mps" else dev
        w_eval = active_weight.detach().to(eval_dev)
        if pooling == "signed_gem":
            assert gem_pool is not None
            gem_eval = gem_pool.to(eval_dev)
            w_bag = gem_eval.transform_embeddings(w_eval)
        else:
            gem_eval = None
            w_bag = w_eval

        nb = eval_dev.type == "cuda"
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            s0, e1 = int(off[s]), int(off[e])
            b_ids = torch.from_numpy(flat[s0:e1].astype(np.int64)).to(
                eval_dev, non_blocking=nb
            )
            b_off = torch.from_numpy((off[s:e] - s0).astype(np.int64)).to(
                eval_dev, non_blocking=nb
            )
            m = F.embedding_bag(b_ids, w_bag, b_off, mode="mean")
            h = gem_eval.finalize_pool(m) if gem_eval is not None else m
            out[s:e] = F.normalize(h, p=2, dim=1).cpu()
        if return_on_device:
            return out.to(dev), labels.to(dev)
        return out, labels

    conv_was_training = conv_block.training
    conv_block.eval()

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
            z_b = forward_passages_conv(
                active_weight=active_weight,
                conv_block=conv_block,
                pooling=pooling,
                gem_pool=gem_pool,
                ids_padded=ids_pad,
                mask=mask_t,
                lengths=lens_t,
                compute_dtype=compute_dtype,
            )
            out_dev.index_copy_(0, idx_t, z_b)
        if conv_was_training:
            conv_block.train()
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
        z_b = forward_passages_conv(
            active_weight=active_weight,
            conv_block=conv_block,
            pooling=pooling,
            gem_pool=gem_pool,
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
    if conv_was_training:
        conv_block.train()
    if return_on_device:
        return out.to(dev), labels.to(dev)
    return out, labels


@torch.no_grad()
def compute_centroids_from_encoded(
    z: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
) -> torch.Tensor:
    sums = torch.zeros((n_classes, z.size(1)), device=z.device, dtype=torch.float32)
    cnts = torch.zeros(n_classes, device=z.device, dtype=torch.float32)
    sums.index_add_(0, y, z)
    cnts.index_add_(0, y, torch.ones_like(y, dtype=torch.float32))
    return F.normalize(sums / cnts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)


@torch.no_grad()
def compute_split_centroids(
    active_weight: torch.Tensor,
    conv_block: Optional[ResidualConv1DBlock],
    pooling: str,
    gem_pool: Optional[SignedGeMPooling],
    csr: Dict[str, torch.Tensor],
    n_classes: int,
    batch_size: int,
    compute_dtype: torch.dtype = torch.float32,
    eval_max_tokens: int = DEFAULT_EVAL_MAX_TOKENS,
    mps_cache_limit_gb: float = DEFAULT_MPS_CACHE_LIMIT_GB,
    dev_csr: Optional[DeviceCSR] = None,
    return_on_device: bool = False,
) -> torch.Tensor:
    """Stream a CSR split to compute exact L2-normalized spherical class centroids without storing full (N, D)."""
    dev = active_weight.device
    D = active_weight.size(1)

    if conv_block is None:
        flat = csr["flat_ids"].numpy()
        off = csr["offsets"].numpy()
        labels_np = csr["labels"].numpy()
        n = len(labels_np)
        eval_dev = torch.device("cpu") if dev.type == "mps" else dev
        w_eval = active_weight.detach().to(eval_dev)
        if pooling == "signed_gem":
            assert gem_pool is not None
            gem_eval = gem_pool.to(eval_dev)
            w_bag = gem_eval.transform_embeddings(w_eval)
        else:
            gem_eval = None
            w_bag = w_eval

        sums = torch.zeros((n_classes, D), device=eval_dev, dtype=torch.float32)
        counts = torch.zeros(n_classes, device=eval_dev, dtype=torch.float32)
        nb = eval_dev.type == "cuda"
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            s0, e1 = int(off[s]), int(off[e])
            b_ids = torch.from_numpy(flat[s0:e1].astype(np.int64)).to(
                eval_dev, non_blocking=nb
            )
            b_off = torch.from_numpy((off[s:e] - s0).astype(np.int64)).to(
                eval_dev, non_blocking=nb
            )
            b_y = torch.from_numpy(labels_np[s:e].astype(np.int64)).to(
                eval_dev, non_blocking=nb
            )
            m = F.embedding_bag(b_ids, w_bag, b_off, mode="mean")
            h = gem_eval.finalize_pool(m) if gem_eval is not None else m
            z = F.normalize(h, p=2, dim=1)
            sums.index_add_(0, b_y, z)
            counts.index_add_(0, b_y, torch.ones_like(b_y, dtype=torch.float32))
        cent = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)
        return cent.to(dev) if return_on_device else cent.cpu()

    conv_was_training = conv_block.training
    conv_block.eval()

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
            z_b = forward_passages_conv(
                active_weight=active_weight,
                conv_block=conv_block,
                pooling=pooling,
                gem_pool=gem_pool,
                ids_padded=ids_pad,
                mask=mask_t,
                lengths=lens_t,
                compute_dtype=compute_dtype,
            )
            sums.index_add_(0, y_b_dev, z_b)
            counts.index_add_(0, y_b_dev, torch.ones_like(y_b_dev, dtype=torch.float32))
        if conv_was_training:
            conv_block.train()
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
        z_b = forward_passages_conv(
            active_weight=active_weight,
            conv_block=conv_block,
            pooling=pooling,
            gem_pool=gem_pool,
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
    if conv_was_training:
        conv_block.train()
    cent = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)
    return cent.to(dev) if return_on_device else cent


def build_pair_masks_np(models: List[str]) -> Dict[str, np.ndarray]:
    """Exact same detailed pair masks as eval_experiment_4.py."""
    n = len(models)
    fams = [family_of(m) for m in models]

    def mask_fn(cond) -> np.ndarray:
        m = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and cond(i, j, models[i], models[j], fams[i], fams[j]):
                    m[i, j] = True
        return m

    off_diag = mask_fn(lambda i, j, a, b, fa, fb: True)
    all_sib = mask_fn(lambda i, j, a, b, fa, fb: fa == fb)
    all_cross = mask_fn(lambda i, j, a, b, fa, fb: fa != fb)

    claude_vs_glm = mask_fn(lambda i, j, a, b, fa, fb: {fa, fb} == {"claude", "glm"})
    gpt_vs_kimi = mask_fn(
        lambda i, j, a, b, fa, fb: (a in GPT_CORE and fb == "kimi")
        or (b in GPT_CORE and fa == "kimi")
    )
    gpt_vs_qwen = mask_fn(
        lambda i, j, a, b, fa, fb: (a in GPT_CORE and fb == "qwen")
        or (b in GPT_CORE and fa == "qwen")
    )
    kimi_vs_qwen = mask_fn(lambda i, j, a, b, fa, fb: {fa, fb} == {"kimi", "qwen"})
    high_sim_cross = claude_vs_glm | gpt_vs_kimi | gpt_vs_qwen | kimi_vs_qwen

    gemini_vs_other = mask_fn(
        lambda i, j, a, b, fa, fb: (fa == "gemini") != (fb == "gemini")
    )
    claude_vs_gpt = mask_fn(lambda i, j, a, b, fa, fb: {fa, fb} == {"claude", "gpt"})
    easy_cross = all_cross & (~high_sim_cross)

    gemini_flash_sib = mask_fn(
        lambda i, j, a, b, fa, fb: a in GEMINI_FLASH_TRIO and b in GEMINI_FLASH_TRIO
    )
    glm_sib = mask_fn(lambda i, j, a, b, fa, fb: fa == "glm" and fb == "glm")
    gpt56_sib = mask_fn(
        lambda i, j, a, b, fa, fb: a in GPT56_TRIO and b in GPT56_TRIO
    )

    return {
        "off_diag": off_diag,
        "all_sib": all_sib,
        "all_cross": all_cross,
        "easy_cross": easy_cross,
        "gemini_vs_other": gemini_vs_other,
        "claude_vs_gpt": claude_vs_gpt,
        "high_sim_cross": high_sim_cross,
        "claude_vs_glm": claude_vs_glm,
        "gpt_vs_kimi": gpt_vs_kimi,
        "gpt_vs_qwen": gpt_vs_qwen,
        "kimi_vs_qwen": kimi_vs_qwen,
        "gemini_flash_sib": gemini_flash_sib,
        "glm_sib": glm_sib,
        "gpt56_sib": gpt56_sib,
    }


def summarize_sim_np(
    sim_np: np.ndarray,
    masks: Dict[str, np.ndarray],
    model_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    K = sim_np.shape[0]
    etf_target = -1.0 / (K - 1)
    off = sim_np[masks["off_diag"]]
    sib = sim_np[masks["all_sib"]]
    nonsib = sim_np[masks["all_cross"]]
    sib_mean = float(sib.mean())
    nonsib_mean = float(nonsib.mean())

    probes: Dict[str, float] = {}
    for a, b in PROBE_PAIRS:
        if a in model_to_idx and b in model_to_idx:
            probes[f"{a} vs {b}"] = float(sim_np[model_to_idx[a], model_to_idx[b]])

    return {
        "centroid_sum": float(sim_np.mean(axis=1).sum()),
        "etf_rms": float(np.sqrt(((off - etf_target) ** 2).mean())),
        "easy_cross_etf_rms": float(
            np.sqrt(((sim_np[masks["easy_cross"]] - etf_target) ** 2).mean())
        ),
        "off_diag_mean": float(off.mean()),
        "off_diag_std": float(off.std()),
        "off_diag_min": float(off.min()),
        "off_diag_max": float(off.max()),
        "off_diag_rms": float(np.sqrt((off * off).mean())),
        "sib_mean": sib_mean,
        "sib_max": float(sib.max()),
        "nonsib_mean": nonsib_mean,
        "gap": sib_mean - nonsib_mean,
        "easy_cross_cos": float(sim_np[masks["easy_cross"]].mean()),
        "gemini_vs_other_cos": float(sim_np[masks["gemini_vs_other"]].mean()),
        "claude_vs_gpt_cos": float(sim_np[masks["claude_vs_gpt"]].mean()),
        "high_sim_cross_cos": float(sim_np[masks["high_sim_cross"]].mean()),
        "claude_vs_glm_cos": float(sim_np[masks["claude_vs_glm"]].mean()),
        "gpt_vs_kimi_cos": float(sim_np[masks["gpt_vs_kimi"]].mean()),
        "gpt_vs_qwen_cos": float(sim_np[masks["gpt_vs_qwen"]].mean()),
        "gemini_flash_sib_cos": float(sim_np[masks["gemini_flash_sib"]].mean()),
        "gpt56_sib_cos": float(sim_np[masks["gpt56_sib"]].mean()),
        "glm_sib_cos": float(sim_np[masks["glm_sib"]].mean()),
        "probes": probes,
    }


def compute_cross_alignment(
    train_centroids: torch.Tensor,
    val_centroids: torch.Tensor,
    models: List[str],
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    cross = val_centroids @ train_centroids.T
    diag = torch.diag(cross)
    preds = cross.argmax(dim=1)
    targets = torch.arange(len(models))
    top1_hits = int((preds == targets).sum().item())
    self_sim_by_model = {models[i]: float(diag[i].item()) for i in range(len(models))}
    return cross, {
        "self_sim_by_model": self_sim_by_model,
        "self_sim_mean": float(diag.mean().item()),
        "self_sim_min": float(diag.min().item()),
        "top1_hits": top1_hits,
        "top1_acc": top1_hits / len(models),
    }


def macro_f1_from_cm(cm: np.ndarray, class_indices: Optional[List[int]] = None) -> float:
    idxs = range(cm.shape[0]) if class_indices is None else class_indices
    f1s: List[float] = []
    for c in idxs:
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def balanced_accuracy_from_cm(
    cm: np.ndarray, class_indices: Optional[List[int]] = None
) -> float:
    idxs = range(cm.shape[0]) if class_indices is None else class_indices
    recalls = [float(cm[c, c] / cm[c, :].sum()) for c in idxs if cm[c, :].sum() > 0]
    return float(np.mean(recalls)) if recalls else 0.0


def evaluate_scores_4axis(
    scores_np: np.ndarray,
    labels_np: np.ndarray,
    models: List[str],
    minority_idxs: List[int],
    majority_idxs: List[int],
) -> Dict[str, Any]:
    """Compute exact Experiment #4/#5 4-axis metrics + Balanced Accuracy + per-class breakdown."""
    K = len(models)
    n = len(labels_np)
    fams = [family_of(m) for m in models]
    unique_fams = sorted(set(fams))
    fam_to_id = {f: i for i, f in enumerate(unique_fams)}
    model_fam_ids = np.array([fam_to_id[f] for f in fams], dtype=np.int64)

    fam_member_idxs: Dict[str, np.ndarray] = {
        fam: np.array([i for i, f in enumerate(fams) if f == fam], dtype=np.int64)
        for fam in MULTI_MODEL_FAMILIES
    }
    gemini_idx_set = set(fam_member_idxs["gemini"].tolist())
    claude_idx_set = set(fam_member_idxs["claude"].tolist())
    glm_idx_set = set(fam_member_idxs["glm"].tolist())
    gpt_core_set = {i for i, m in enumerate(models) if m in GPT_CORE}
    kimi_idx = models.index("kimi-k3")
    qwen_idx = models.index("qwen3.8-max")

    preds = scores_np.argmax(axis=1)
    cm = np.zeros((K, K), dtype=np.int64)
    np.add.at(cm, (labels_np, preds), 1)

    row_ar = np.arange(n)
    true_scores = scores_np[row_ar, labels_np]
    compactness = float(true_scores.mean())

    masked = scores_np.copy()
    masked[row_ar, labels_np] = -1e9
    hardest_neg = masked.max(axis=1)
    passage_margin = float((true_scores - hardest_neg).mean())

    within_hits: Dict[str, int] = {}
    within_totals: Dict[str, int] = {}
    for fam, members in fam_member_idxs.items():
        in_fam = np.isin(labels_np, members)
        if np.any(in_fam):
            sub_y = labels_np[in_fam]
            sub_preds = members[scores_np[in_fam][:, members].argmax(axis=1)]
            within_hits[fam] = int((sub_preds == sub_y).sum())
            within_totals[fam] = int(len(sub_y))
        else:
            within_hits[fam] = 0
            within_totals[fam] = 0

    pair_correct: Dict[str, int] = {}
    pair_total: Dict[str, int] = {}
    for key, member_set in [
        ("claude_glm", claude_idx_set | glm_idx_set),
        ("gpt_kimi", gpt_core_set | {kimi_idx}),
        ("gpt_qwen", gpt_core_set | {qwen_idx}),
    ]:
        members = np.array(sorted(member_set), dtype=np.int64)
        in_pair = np.isin(labels_np, members)
        if np.any(in_pair):
            sub_y = labels_np[in_pair]
            sub_pred = members[scores_np[in_pair][:, members].argmax(axis=1)]
            pair_correct[key] = int(
                (model_fam_ids[sub_pred] == model_fam_ids[sub_y]).sum()
            )
            pair_total[key] = int(len(sub_y))
        else:
            pair_correct[key] = 0
            pair_total[key] = 0

    total = float(cm.sum())
    top1_acc = float(np.trace(cm) / max(1.0, total))
    macro_f1 = macro_f1_from_cm(cm)
    balanced_acc = balanced_accuracy_from_cm(cm)

    per_class_f1: Dict[str, float] = {}
    per_class_recall: Dict[str, float] = {}
    for c, m_name in enumerate(models):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        per_class_f1[m_name] = (2.0 * tp / denom) if denom > 0 else 0.0
        per_class_recall[m_name] = float(tp / max(1, cm[c, :].sum()))

    minority6_f1 = macro_f1_from_cm(cm, minority_idxs)
    majority6_f1 = macro_f1_from_cm(cm, majority_idxs)
    minority6_acc = balanced_accuracy_from_cm(cm, minority_idxs)
    majority6_acc = balanced_accuracy_from_cm(cm, majority_idxs)

    lab_correct = 0
    gemini_bin_correct = 0
    for i in range(K):
        for j in range(K):
            cnt = int(cm[i, j])
            if cnt == 0:
                continue
            if model_fam_ids[i] == model_fam_ids[j]:
                lab_correct += cnt
            if (i in gemini_idx_set) == (j in gemini_idx_set):
                gemini_bin_correct += cnt

    cg_err_num = sum(
        int(cm[i, j]) for i in claude_idx_set for j in glm_idx_set
    ) + sum(int(cm[i, j]) for i in glm_idx_set for j in claude_idx_set)
    cg_den = sum(int(cm[i, :].sum()) for i in (claude_idx_set | glm_idx_set))

    gk_err_num = sum(
        int(cm[i, kimi_idx]) + int(cm[kimi_idx, i]) for i in gpt_core_set
    )
    gk_den = sum(int(cm[i, :].sum()) for i in (gpt_core_set | {kimi_idx}))

    gq_err_num = sum(
        int(cm[i, qwen_idx]) + int(cm[qwen_idx, i]) for i in gpt_core_set
    )
    gq_den = sum(int(cm[i, :].sum()) for i in (gpt_core_set | {qwen_idx}))

    within_tot_hits = sum(within_hits.values())
    within_tot_n = sum(within_totals.values())
    high_sim_pair_acc = float(
        np.mean(
            [
                pair_correct[k] / max(1, pair_total[k])
                for k in ("claude_glm", "gpt_kimi", "gpt_qwen")
            ]
        )
    )

    return {
        "top1_acc": top1_acc,
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "lab6_acc": lab_correct / max(1.0, total),
        "gemini_bin_acc": gemini_bin_correct / max(1.0, total),
        "within_fam_acc": within_tot_hits / max(1, within_tot_n),
        "within_claude_acc": within_hits["claude"] / max(1, within_totals["claude"]),
        "within_gemini_acc": within_hits["gemini"] / max(1, within_totals["gemini"]),
        "within_glm_acc": within_hits["glm"] / max(1, within_totals["glm"]),
        "within_gpt_acc": within_hits["gpt"] / max(1, within_totals["gpt"]),
        "high_sim_pair_acc": high_sim_pair_acc,
        "claude_glm_pair_acc": pair_correct["claude_glm"]
        / max(1, pair_total["claude_glm"]),
        "gpt_kimi_pair_acc": pair_correct["gpt_kimi"] / max(1, pair_total["gpt_kimi"]),
        "gpt_qwen_pair_acc": pair_correct["gpt_qwen"] / max(1, pair_total["gpt_qwen"]),
        "claude_glm_18way_err": cg_err_num / max(1, cg_den),
        "gpt_kimi_18way_err": gk_err_num / max(1, gk_den),
        "gpt_qwen_18way_err": gq_err_num / max(1, gq_den),
        "minority6_f1": minority6_f1,
        "majority6_f1": majority6_f1,
        "maj_min_f1_gap": majority6_f1 - minority6_f1,
        "minority6_acc": minority6_acc,
        "majority6_acc": majority6_acc,
        "compactness": compactness,
        "passage_margin": passage_margin,
        "per_class_f1": per_class_f1,
        "per_class_recall": per_class_recall,
    }


def _safe_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Numerically identical cross-entropy avoiding PyTorch 2.0 MPS nll_loss_backward SIGBUS."""
    if logits.device.type == "mps":
        log_probs = F.log_softmax(logits, dim=1)
        return -log_probs.gather(1, target.unsqueeze(1)).squeeze(1).mean()
    return F.cross_entropy(logits, target)


def compute_loss(
    cfg: RunConfig,
    z: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    etf_M: Optional[torch.Tensor],
    cosface_W: Optional[nn.Parameter],
) -> torch.Tensor:
    """Compute one of the two retained Experiment #5 losses (cosface or etf_dr_cosface)."""
    if cfg.loss_key == "cosface":
        assert cosface_W is not None
        w_norm = F.normalize(cosface_W, p=2, dim=1)
        cos = z @ w_norm.T  # (B, 18)
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = cfg.cosface_scale * (cos - cfg.cosface_margin * one_hot)
        return _safe_cross_entropy(logits, y)

    if cfg.loss_key == "etf_dr_cosface":
        assert etf_M is not None
        cos = z @ etf_M  # (B, 18), frozen Simplex ETF vertices
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = cfg.cosface_scale * (cos - cfg.cosface_margin * one_hot)
        loss = _safe_cross_entropy(logits, y)
        if cfg.etf_dr_weight > 0.0:
            loss = loss + cfg.etf_dr_weight * dr_loss(cos, y)
        return loss

    raise ValueError(f"Unsupported loss_key (only cosface and etf_dr_cosface are retained): {cfg.loss_key}")


def train_linear_probe(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_val: torch.Tensor,
    y_val: torch.Tensor,
    n_classes: int,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    patience: int = 5,
    seed: int = 42,
) -> Tuple[nn.Linear, int, float]:
    """Train post-hoc nn.Linear(768, 18) on frozen normalized embeddings."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    head = nn.Linear(z_train.size(1), n_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    y_va_np = y_val.numpy()
    z_val_dev = z_val.to(device)
    best_bal_acc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    n_train = len(y_train)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_train, generator=gen)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            xb = z_train[idx].to(device, non_blocking=True)
            yb = y_train[idx].to(device, non_blocking=True)
            logits = head(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            preds = head(z_val_dev).argmax(dim=1).cpu().numpy()
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        np.add.at(cm, (y_va_np, preds), 1)
        bal_acc = balanced_accuracy_from_cm(cm)
        if bal_acc > best_bal_acc + 1e-4:
            best_bal_acc = bal_acc
            best_epoch = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in head.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        head.load_state_dict(best_state)
    head.cpu().eval()
    return head, best_epoch, best_bal_acc


def save_run_plots(
    train_sim: np.ndarray,
    val_sim: np.ndarray,
    models: List[str],
    history: List[Dict[str, Any]],
    cfg: RunConfig,
    max_epochs: int,
    split_stats: Dict[str, Any],
    out_plots_dir: Path,
    show: bool,
    run_stem: str,
    best_epoch: Optional[int],
    best_p: Optional[float],
) -> Tuple[Path, Path]:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_plots_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = out_plots_dir / f"{run_stem}_heatmaps.png"
    curves_path = out_plots_dir / f"{run_stem}_curves.png"

    eca_label = ""
    if cfg.conv_config != "none" and cfg.eca_mode != "none":
        k_eff = (
            cfg.eca_kernel_size
            if cfg.eca_kernel_size > 0
            else compute_eca_kernel_size(EMBED_DIM)
        )
        eca_label = f"+ECA({cfg.eca_mode},k={k_eff})"
    arch_label = (
        f"Conv1D({cfg.conv_config}{eca_label}) + {cfg.pooling}"
        if cfg.conv_config != "none"
        else f"NoConv + {cfg.pooling}"
    )
    if best_p is not None:
        arch_label += f"(p={best_p:.3f})"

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
    ax_loss, ax_fam, ax_third, ax_align, ax_bar, ax_etf = axes.flat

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

    if best_p is not None:
        ax_third.plot(ep, [h["gem_p"] for h in history], color="#7c3aed", linewidth=2.2, marker="o", markersize=3.5, label="Learned GeM p")
        ax_third.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.0, label="Mean Pool (p=1.0)")
        if best_epoch is not None:
            ax_third.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch}, p={best_p:.3f})")
        ax_third.set_title("Signed GeM Exponent p Trajectory")
        ax_third.set_ylabel("p")
    else:
        conv_norms = [h.get("conv_weight_norm") or 0.0 for h in history]
        ax_third.plot(ep, conv_norms, color="#0284c7", linewidth=2.0, label="Conv1D Weight L2 Norm")
        ax_third.plot(ep, [h["emb_shift_mean"] for h in history], color="#d97706", linewidth=1.8, linestyle="--", label="Mean Centroid Shift")
        if best_epoch is not None:
            ax_third.axvline(best_epoch, color="red", linestyle=":", linewidth=1.2, label=f"Best Ep ({best_epoch})")
        ax_third.set_title("Conv1D Weight Norm & Centroid Shift")
        ax_third.set_ylabel("Norm")
    ax_third.set_xlabel("Epoch")
    ax_third.grid(True, alpha=0.3)
    ax_third.legend(fontsize=8.5)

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

    if cfg.spec.uses_frozen_etf:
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


def run_experiment(
    cfg: RunConfig,
    args: argparse.Namespace,
    cache: Dict[str, Any],
    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None,
) -> Dict[str, Any]:
    spec = cfg.spec
    use_es = args.patience > 0
    uses_conv = cfg.conv_config != "none"
    run_stem = build_run_stem(cfg, args)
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

    device = resolve_device(args.device, uses_conv=uses_conv)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Variable sequence lengths per micro-batch: keep benchmark=False to avoid autotune stalls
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
    if args.eval_batch_size > 0:
        eval_bs = args.eval_batch_size
    elif uses_conv:
        eval_bs = DEFAULT_CUDA_EVAL_BATCH_SIZE if is_cuda else DEFAULT_EVAL_BATCH_SIZE_CONV
    else:
        eval_bs = DEFAULT_EVAL_BATCH_SIZE_BAG

    preload_gpu = is_cuda and uses_conv and not getattr(args, "no_preload_gpu", False)
    owns_dev_csrs = False
    if dev_csrs is None and preload_gpu:
        dev_csrs = preload_device_csrs(cache, device)
        owns_dev_csrs = True
    train_dev_csr = dev_csrs.get("train") if dev_csrs is not None else None
    val_dev_csr = dev_csrs.get("val") if dev_csrs is not None else None
    off_dev_csr = dev_csrs.get("official_val") if dev_csrs is not None else None

    torch.manual_seed(args.seed)
    embedder = nn.Embedding(vocab_size, EMBED_DIM)
    active_weight = nn.Parameter(
        embedder.weight.data[active_token_ids].clone().to(device)
    )
    conv_block: Optional[ResidualConv1DBlock] = build_conv_block(
        cfg.conv_config,
        EMBED_DIM,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
    )
    if conv_block is not None:
        conv_block = conv_block.to(device)

    gem_pool: Optional[SignedGeMPooling] = None
    if cfg.pooling == "signed_gem":
        gem_pool = SignedGeMPooling(
            init_p=args.init_p,
            p_min=args.p_min,
            p_max=args.p_max,
            eps_pow=DEFAULT_EPS_POW,
            eps_root=DEFAULT_EPS_ROOT,
        ).to(device)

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

    param_groups: List[Dict[str, Any]] = [
        {"params": emb_head_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}
    ]
    all_opt_params: List[nn.Parameter] = list(emb_head_params)

    if conv_block is not None:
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
            # Zero weight decay on 5-param ECA channel gate so L2 decay does not pull gates back to 0.5
            param_groups.append(
                {"params": eca_params, "lr": cfg.effective_eca_lr, "weight_decay": 0.0}
            )
            all_opt_params.extend(eca_params)

    if gem_pool is not None:
        param_groups.append(
            {"params": [gem_pool.raw_p], "lr": args.gem_p_lr, "weight_decay": 0.0}
        )
        all_opt_params.append(gem_pool.raw_p)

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
            optimizer = torch.optim.AdamW(
                param_groups,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
    else:
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

    optimizer_params: Dict[str, Any] = {
        "lr": cfg.lr,
        "conv_lr": cfg.conv_lr if conv_block is not None else None,
        "eca_lr": cfg.effective_eca_lr if (conv_block is not None and conv_block.eca is not None) else None,
        "eca_weight_decay": 0.0 if (conv_block is not None and conv_block.eca is not None) else None,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": cfg.weight_decay,
        "fused": used_fused_adamw,
    }
    if gem_pool is not None:
        optimizer_params["gem_p_lr"] = args.gem_p_lr
        optimizer_params["gem_p_weight_decay"] = 0.0

    dtype_name = {
        torch.float32: "fp32",
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
    }.get(compute_dtype, str(compute_dtype))
    loss_params: Dict[str, Any] = {
        "paradigm": "per_text",
        "pooling": cfg.pooling,
        "conv1d_config": conv_block.config_dict() if conv_block is not None else None,
        "gem_config": gem_pool.config_dict() if gem_pool is not None else None,
        "cosface_scale": cfg.cosface_scale,
        "cosface_margin": cfg.cosface_margin,
        "batch_size": args.batch_size,
        "micro_batch_size": eff_micro_bs if uses_conv else args.batch_size,
        "max_tokens_per_microbatch": eff_max_tokens if uses_conv else None,
        "eval_max_tokens": eff_eval_max_tokens if uses_conv else None,
        "dtype": dtype_name,
        "gpu_preloaded_csr": train_dev_csr is not None,
    }
    if spec.uses_frozen_etf:
        loss_params["etf_dr_weight"] = cfg.etf_dr_weight

    if conv_block is not None:
        eca_desc = (
            f" + ECA({conv_block.eca_mode}, k={conv_block.eca.kernel_size}, {conv_block.eca.num_parameters()}p)"
            if conv_block.eca is not None
            else ""
        )
        conv_desc = f"ResidualConv1D({cfg.conv_config}{eca_desc}, {conv_block.num_parameters():,d} params)"
    else:
        conv_desc = "None"
    print("\n" + "=" * 100)
    es_info = (
        f" | early_stop({args.es_metric}, patience={args.patience}, min_delta={args.min_delta})"
        if use_es
        else ""
    )
    print(
        f"Experiment #5 | loss={cfg.loss_key} | conv={conv_desc} | pooling={cfg.pooling} | "
        f"max_epochs={args.epochs} | device={device} ({dtype_name}, fused_adamw={used_fused_adamw}, "
        f"gpu_csr={train_dev_csr is not None}){es_info}"
    )
    print(f"  run_stem         = {run_stem}")
    print(f"  optimizer_params = {optimizer_params}")
    print(f"  loss_params      = {loss_params}")
    print("=" * 100)

    w_ep = max(2, len(str(args.epochs)))
    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []

    etf_M_cpu = etf_M.detach().cpu() if etf_M is not None else None

    def _conv_norm() -> Optional[float]:
        if conv_block is None:
            return None
        return float(
            math.sqrt(
                sum(float(p.detach().float().pow(2).sum().item()) for p in conv_block.parameters())
            )
        )

    def _eca_norm() -> Optional[float]:
        if conv_block is None or conv_block.eca is None:
            return None
        return float(conv_block.eca.conv.weight.detach().float().norm().item())

    def evaluate_epoch(
        epoch_idx: int,
        train_obj_loss: float,
        grad_norm: Optional[float],
        update_norm: Optional[float],
        step_time: float,
        prev_train_centroids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eval_t0 = time.perf_counter()
        with torch.no_grad():
            gpu_eval = is_cuda and train_dev_csr is not None and val_dev_csr is not None
            tr_cent_dev = compute_split_centroids(
                active_weight=active_weight,
                conv_block=conv_block,
                pooling=cfg.pooling,
                gem_pool=gem_pool,
                csr=train_csr,
                n_classes=n_classes,
                batch_size=eval_bs,
                compute_dtype=compute_dtype,
                eval_max_tokens=eff_eval_max_tokens,
                mps_cache_limit_gb=args.mps_cache_limit_gb,
                dev_csr=train_dev_csr,
                return_on_device=gpu_eval,
            )
            z_va_t, y_va_t = encode_split(
                active_weight=active_weight,
                conv_block=conv_block,
                pooling=cfg.pooling,
                gem_pool=gem_pool,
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
                sims_cent_gpu = z_va_t @ tr_cent_dev.T  # (N_val, 18) on GPU
                preds_cent_gpu = sims_cent_gpu.argmax(dim=1)
                cm_cent = (
                    torch.bincount(
                        y_va_t * n_classes + preds_cent_gpu,
                        minlength=n_classes * n_classes,
                    )
                    .view(n_classes, n_classes)
                    .cpu()
                    .numpy()
                )
                va_top1 = float(np.trace(cm_cent) / len(y_va_t))
                va_macro_f1 = macro_f1_from_cm(cm_cent)
                va_bal_acc = balanced_accuracy_from_cm(cm_cent)
                va_compact = float(
                    sims_cent_gpu.gather(1, y_va_t.unsqueeze(1)).mean().item()
                )
                del sims_cent_gpu, preds_cent_gpu

                va_m_top1: Optional[float] = None
                va_m_f1: Optional[float] = None
                va_m_bal: Optional[float] = None
                tr_m_align: Optional[float] = None
                if etf_M is not None:
                    preds_m_gpu = (z_va_t @ etf_M).argmax(dim=1)
                    cm_m = (
                        torch.bincount(
                            y_va_t * n_classes + preds_m_gpu,
                            minlength=n_classes * n_classes,
                        )
                        .view(n_classes, n_classes)
                        .cpu()
                        .numpy()
                    )
                    va_m_top1 = float(np.trace(cm_m) / len(y_va_t))
                    va_m_f1 = macro_f1_from_cm(cm_m)
                    va_m_bal = balanced_accuracy_from_cm(cm_m)
                    tr_m_align = float((tr_cent_dev * etf_M.T).sum(dim=1).mean().item())
                    del preds_m_gpu

                tr_cent = tr_cent_dev.cpu()
                va_cent = va_cent_dev.cpu()
                del z_va_t, tr_cent_dev, va_cent_dev
            else:
                tr_cent = tr_cent_dev
                va_cent = va_cent_dev
                y_va_np = y_va_t.numpy()
                sims_cent = (z_va_t @ tr_cent.T).numpy()
                preds_cent = sims_cent.argmax(axis=1)
                cm_cent = np.zeros((n_classes, n_classes), dtype=np.int64)
                np.add.at(cm_cent, (y_va_np, preds_cent), 1)
                va_top1 = float(np.trace(cm_cent) / len(y_va_np))
                va_macro_f1 = macro_f1_from_cm(cm_cent)
                va_bal_acc = balanced_accuracy_from_cm(cm_cent)
                va_compact = float(sims_cent[np.arange(len(y_va_np)), y_va_np].mean())

                va_m_top1 = None
                va_m_f1 = None
                va_m_bal = None
                tr_m_align = None
                if etf_M_cpu is not None:
                    preds_m = (z_va_t @ etf_M_cpu).argmax(dim=1).numpy()
                    cm_m = np.zeros((n_classes, n_classes), dtype=np.int64)
                    np.add.at(cm_m, (y_va_np, preds_m), 1)
                    va_m_top1 = float(np.trace(cm_m) / len(y_va_np))
                    va_m_f1 = macro_f1_from_cm(cm_m)
                    va_m_bal = balanced_accuracy_from_cm(cm_m)
                    tr_m_align = float((tr_cent * etf_M_cpu.T).sum(dim=1).mean().item())

                del z_va_t, sims_cent

            tr_sim = tr_cent @ tr_cent.T
            va_sim = va_cent @ va_cent.T
            tr_s = summarize_sim_np(tr_sim.numpy(), pair_masks_np, model_to_idx)
            va_s = summarize_sim_np(va_sim.numpy(), pair_masks_np, model_to_idx)

            off_s: Optional[Dict[str, Any]] = None
            if official_val_csr is not None:
                off_cent = compute_split_centroids(
                    active_weight=active_weight,
                    conv_block=conv_block,
                    pooling=cfg.pooling,
                    gem_pool=gem_pool,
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

            curr_p = gem_pool.p_value() if gem_pool is not None else None
            c_norm = _conv_norm()
            e_norm = _eca_norm()
            eval_time = time.perf_counter() - eval_t0
            train_sim_per_epoch.append(tr_sim.clone())
            val_sim_per_epoch.append(va_sim.clone())
            cross_sim_per_epoch.append(cross_sim.clone())

            rec: Dict[str, Any] = {
                "epoch": epoch_idx,
                "gem_p": curr_p,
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
                "eval_time_sec": eval_time,
                # Compatibility aliases for visualize.py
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

            p_str = f" | p={curr_p:5.3f}" if curr_p is not None else ""
            eca_str = f" | eca||={e_norm:.3f}" if e_norm is not None else ""
            etf_str = (
                f" | M_f1={va_m_f1*100:5.2f}% M_bal={va_m_bal*100:5.2f}% cosM={tr_m_align:+.3f}"
                if va_m_f1 is not None and va_m_bal is not None and tr_m_align is not None
                else ""
            )
            print(
                f"  Ep {epoch_idx:{w_ep}d}/{args.epochs:{w_ep}d}{p_str}{eca_str} | "
                f"obj={train_obj_loss:8.4f} | va_etf={va_s['etf_rms']:.4f} | "
                f"align={align['self_sim_mean']:+.3f} ({align['top1_hits']:2d}/18) | "
                f"f1={va_macro_f1*100:5.2f}% bal={va_bal_acc*100:5.2f}% top1={va_top1*100:5.2f}%"
                f"{etf_str} | tr={step_time:.1f}s ev={eval_time:.1f}s"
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

    use_grad_scaler = is_cuda and compute_dtype == torch.float16
    scaler = make_cuda_grad_scaler(enabled=use_grad_scaler)

    total_train_t0 = time.perf_counter()
    total_steps = 0
    best_epoch = 0
    best_score = float(history[-1][args.es_metric])
    best_active_weight_cpu = active_weight.detach().cpu().clone()
    best_conv_state_cpu: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
        if conv_block is not None
        else None
    )
    best_gem_state_cpu: Optional[Dict[str, torch.Tensor]] = (
        {k: v.detach().cpu().clone() for k, v in gem_pool.state_dict().items()}
        if gem_pool is not None
        else None
    )
    best_p: Optional[float] = gem_pool.p_value() if gem_pool is not None else None
    best_tr_sim = last_tr_sim.clone()
    best_va_sim = last_va_sim.clone()
    no_improve = 0
    stopped_early = False
    epochs_ran = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        if conv_block is not None:
            conv_block.train()
        perm = rng_batch.permutation(n_train)
        prev_w = active_weight.detach().clone()
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        grad_norm_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        n_batches = 0

        for start in range(0, n_train, args.batch_size):
            end = min(start + args.batch_size, n_train)
            macro_n = end - start
            if macro_n < 32:
                continue
            idx = perm[start:end]
            optimizer.zero_grad(set_to_none=True)

            if conv_block is None:
                b_ids, b_off, b_y = slice_csr_batch(tr_flat, tr_off, tr_y, idx, device)
                z = forward_passages_bag(active_weight, cfg.pooling, gem_pool, b_ids, b_off)
                loss = compute_loss(cfg, z, b_y, n_classes, etf_M, cosface_W)
                loss.backward()
                loss_sum_t.add_(loss.detach().float())
            elif is_cuda and train_dev_csr is not None:
                # Zero-sync GPU-resident path: 1 async index copy per macro-batch,
                # tight length-sorted micro-batches (~2-4/step), zero .item() stalls.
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
                    z = forward_passages_conv(
                        active_weight=active_weight,
                        conv_block=conv_block,
                        pooling=cfg.pooling,
                        gem_pool=gem_pool,
                        ids_padded=ids_pad,
                        mask=mask_t,
                        lengths=lens_t,
                        compute_dtype=compute_dtype,
                    )
                    m_loss = compute_loss(cfg, z, b_y, n_classes, etf_M, cosface_W)
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
            else:
                # MPS / CPU fallback path with fixed-shape bucketing for MPSGraph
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
                    z = forward_passages_conv(
                        active_weight=active_weight,
                        conv_block=conv_block,
                        pooling=cfg.pooling,
                        gem_pool=gem_pool,
                        ids_padded=ids_pad,
                        mask=mask_t,
                        lengths=lens_t,
                        compute_dtype=compute_dtype,
                    )[:b_real]
                    m_loss = compute_loss(cfg, z, b_y, n_classes, etf_M, cosface_W)
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
                    del ids_pad, mask_t, lens_t, b_y, z, m_loss, scaled_loss
                    if args.mps_cache_limit_gb > 0.0:
                        empty_device_cache(device, args.mps_cache_limit_gb)

            if use_grad_scaler:
                scaler.unscale_(optimizer)

            if args.grad_clip > 0.0:
                gn_t = torch.nn.utils.clip_grad_norm_(all_opt_params, args.grad_clip)
                grad_norm_sum_t.add_(gn_t.detach().float())
            else:
                grad_norm_sum_t.add_(active_weight.grad.detach().float().norm())

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            n_batches += 1
            total_steps += 1

        if is_cuda:
            torch.cuda.synchronize()
        epochs_ran = epoch
        step_time = time.perf_counter() - t0
        loss_sum = float(loss_sum_t.item())
        grad_norm_sum = float(grad_norm_sum_t.item())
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
            if conv_block is not None:
                best_conv_state_cpu = {
                    k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()
                }
            if gem_pool is not None:
                best_gem_state_cpu = {
                    k: v.detach().cpu().clone() for k, v in gem_pool.state_dict().items()
                }
                best_p = gem_pool.p_value()
            best_tr_sim = last_tr_sim.clone()
            best_va_sim = last_va_sim.clone()
            no_improve = 0
            p_note = f", p={best_p:.3f}" if best_p is not None else ""
            print(
                f"    -> [BEST] {args.es_metric}={best_score*100:.2f}% "
                f"@ epoch {best_epoch}{p_note}"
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

    # Restore best (if early stopping enabled) or final weights
    final_active_cpu = (
        best_active_weight_cpu if use_es else active_weight.detach().cpu().clone()
    )
    final_conv_block: Optional[ResidualConv1DBlock] = build_conv_block(
        cfg.conv_config,
        EMBED_DIM,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
    )
    if final_conv_block is not None:
        if use_es and best_conv_state_cpu is not None:
            final_conv_block.load_state_dict(best_conv_state_cpu)
        elif conv_block is not None:
            final_conv_block.load_state_dict(
                {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
            )
        final_conv_block.eval()

    final_gem_pool: Optional[SignedGeMPooling] = None
    final_p: Optional[float] = None
    if cfg.pooling == "signed_gem":
        final_gem_pool = SignedGeMPooling(
            init_p=args.init_p,
            p_min=args.p_min,
            p_max=args.p_max,
            eps_pow=DEFAULT_EPS_POW,
            eps_root=DEFAULT_EPS_ROOT,
        )
        if use_es and best_gem_state_cpu is not None:
            final_gem_pool.load_state_dict(best_gem_state_cpu)
        elif gem_pool is not None:
            final_gem_pool.load_state_dict(
                {k: v.detach().cpu().clone() for k, v in gem_pool.state_dict().items()}
            )
        final_p = final_gem_pool.p_value()

    final_tr_sim = best_tr_sim if use_es else last_tr_sim
    final_va_sim = best_va_sim if use_es else last_va_sim

    del active_weight, conv_block, gem_pool, optimizer, cosface_W
    empty_device_cache(device)

    # =========================================================================
    # Comprehensive Full-Split Evaluation (Centroid, Frozen ETF M, Linear Probe)
    # =========================================================================
    print(f"\n  Running full-split evaluation for {run_stem} (best ep={best_epoch})...")
    eval_dev = resolve_device(args.device, uses_conv=uses_conv)
    final_active_eval = final_active_cpu.to(eval_dev)
    final_conv_eval = final_conv_block.to(eval_dev) if final_conv_block is not None else None
    final_gem_eval = final_gem_pool.to(eval_dev) if final_gem_pool is not None else None

    z_va, y_va = encode_split(
        final_active_eval, final_conv_eval, cfg.pooling, final_gem_eval,
        val_csr, batch_size=eval_bs, compute_dtype=compute_dtype,
        eval_max_tokens=eff_eval_max_tokens, mps_cache_limit_gb=args.mps_cache_limit_gb,
        dev_csr=val_dev_csr if eval_dev == device else None,
    )
    y_va_np = y_va.numpy()

    z_off: Optional[torch.Tensor] = None
    y_off_np: Optional[np.ndarray] = None
    if official_val_csr is not None:
        z_off, y_off = encode_split(
            final_active_eval, final_conv_eval, cfg.pooling, final_gem_eval,
            official_val_csr, batch_size=eval_bs, compute_dtype=compute_dtype,
            eval_max_tokens=eff_eval_max_tokens, mps_cache_limit_gb=args.mps_cache_limit_gb,
            dev_csr=off_dev_csr if eval_dev == device else None,
        )
        y_off_np = y_off.numpy()

    z_tr, y_tr = encode_split(
        final_active_eval, final_conv_eval, cfg.pooling, final_gem_eval,
        train_csr, batch_size=eval_bs, compute_dtype=compute_dtype,
        eval_max_tokens=eff_eval_max_tokens, mps_cache_limit_gb=args.mps_cache_limit_gb,
        dev_csr=train_dev_csr if eval_dev == device else None,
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

    # 1. Nearest Train Centroid (z @ U_train.T)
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

    # 2. Direct Frozen Simplex ETF M logits (z @ M)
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

    # 3. Post-hoc Frozen Embedding + Linear(768 -> 18) probe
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
                "conv_config": cfg.conv_config,
                "pooling": cfg.pooling,
                "gem_p": final_p,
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

    del z_tr, y_tr, z_va, y_va, z_off, final_active_eval, final_conv_eval, final_gem_eval
    if owns_dev_csrs:
        del train_dev_csr, val_dev_csr, off_dev_csr, dev_csrs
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

    conv_cfg_dict = final_conv_block.config_dict() if final_conv_block is not None else None
    eca_k_eff = conv_cfg_dict["eca_kernel_size"] if conv_cfg_dict else 0
    summary_record: Dict[str, Any] = {
        "run_stem": run_stem,
        "loss_key": cfg.loss_key,
        "display_name": (
            f"{cfg.loss_key} ({cfg.pooling}, {cfg.conv_config}, eca={cfg.eca_mode})"
            if cfg.eca_mode != "none"
            else f"{cfg.loss_key} ({cfg.pooling}, {cfg.conv_config})"
        ),
        "conv_config": cfg.conv_config,
        "eca_mode": cfg.eca_mode,
        "eca_kernel_size": eca_k_eff,
        "eca_num_params": conv_cfg_dict["eca_num_parameters"] if conv_cfg_dict else 0,
        "conv_num_params": conv_cfg_dict["num_parameters"] if conv_cfg_dict else 0,
        "pooling": cfg.pooling,
        "lr": cfg.lr,
        "conv_lr": cfg.conv_lr if uses_conv else None,
        "eca_lr": cfg.effective_eca_lr if (uses_conv and cfg.eca_mode != "none") else None,
        "weight_decay": cfg.weight_decay,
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
        "gem_best_p": final_p,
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
        "conv1d_state_dict": (
            final_conv_block.cpu().state_dict() if final_conv_block is not None else None
        ),
        "conv1d_config": conv_cfg_dict,
        "gem_state_dict": (
            final_gem_pool.cpu().state_dict() if final_gem_pool is not None else None
        ),
        "gem_p": final_p,
        "gem_config": final_gem_pool.config_dict() if final_gem_pool is not None else None,
        "train_centroids": final_tr_cent,
        "experiment": "experiment_5",
        "pooling": cfg.pooling,
        "conv_config": cfg.conv_config,
        "eca_mode": cfg.eca_mode,
        "eca_kernel_size": eca_k_eff,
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

    heatmap_path, curves_path = save_run_plots(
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
        best_p=final_p,
    )

    print(
        f"Finished {run_stem} in {total_train_time:.1f}s ({total_steps} steps) "
        f"-> {out_ckpt.name}"
    )
    print(f"  Plots: {heatmap_path.name}, {curves_path.name}")
    return summary_record


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "—"


def _fmt_delta_pp(val: Optional[float], ref: Optional[float]) -> str:
    if val is None or ref is None:
        return "—"
    d = (val - ref) * 100.0
    return f"{d:+.2f}pp"


def write_experiment_reports(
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
        e_va = r["eval_etf_val"] or {}
        e_off = r["eval_etf_official_val"] or {}
        p_va = r["eval_linear_probe_val"] or {}
        p_off = r["eval_linear_probe_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        rows.append(
            {
                "run_stem": r["run_stem"],
                "loss_key": r["loss_key"],
                "conv_config": r["conv_config"],
                "eca_mode": r.get("eca_mode", "none"),
                "eca_kernel_size": r.get("eca_kernel_size", 0),
                "conv_num_params": r["conv_num_params"],
                "pooling": r["pooling"],
                "lr": r["lr"],
                "conv_lr": r["conv_lr"],
                "weight_decay": r["weight_decay"],
                "cosface_scale": r["cosface_scale"],
                "cosface_margin": r["cosface_margin"],
                "etf_dr_weight": r["etf_dr_weight"],
                "best_epoch": r["best_epoch"],
                "epochs_ran": r["epochs_ran"],
                "gem_best_p": r["gem_best_p"],
                "train_time_sec": r["train_time_sec"],
                "val_top1_cent": c_va["top1_acc"],
                "val_macro_f1_cent": c_va["macro_f1"],
                "val_bal_acc_cent": c_va["balanced_acc"],
                "off_macro_f1_cent": c_off.get("macro_f1"),
                "off_bal_acc_cent": c_off.get("balanced_acc"),
                "val_top1_etf": e_va.get("top1_acc"),
                "val_macro_f1_etf": e_va.get("macro_f1"),
                "val_bal_acc_etf": e_va.get("balanced_acc"),
                "off_macro_f1_etf": e_off.get("macro_f1"),
                "off_bal_acc_etf": e_off.get("balanced_acc"),
                "val_top1_probe": p_va.get("top1_acc"),
                "val_macro_f1_probe": p_va.get("macro_f1"),
                "val_bal_acc_probe": p_va.get("balanced_acc"),
                "off_macro_f1_probe": p_off.get("macro_f1"),
                "off_bal_acc_probe": p_off.get("balanced_acc"),
                "probe_best_epoch": r["linear_probe_best_epoch"],
                "lab6_acc": c_va["lab6_acc"],
                "gemini_bin_acc": c_va["gemini_bin_acc"],
                "within_fam_acc": c_va["within_fam_acc"],
                "within_claude_acc": c_va["within_claude_acc"],
                "within_gemini_acc": c_va["within_gemini_acc"],
                "within_glm_acc": c_va["within_glm_acc"],
                "within_gpt_acc": c_va["within_gpt_acc"],
                "high_sim_pair_acc": c_va["high_sim_pair_acc"],
                "claude_glm_pair_acc": c_va["claude_glm_pair_acc"],
                "gpt_kimi_pair_acc": c_va["gpt_kimi_pair_acc"],
                "gpt_qwen_pair_acc": c_va["gpt_qwen_pair_acc"],
                "claude_glm_18way_err": c_va["claude_glm_18way_err"],
                "gpt_kimi_18way_err": c_va["gpt_kimi_18way_err"],
                "gpt_qwen_18way_err": c_va["gpt_qwen_18way_err"],
                "minority6_f1": c_va["minority6_f1"],
                "majority6_f1": c_va["majority6_f1"],
                "maj_min_f1_gap": c_va["maj_min_f1_gap"],
                "minority6_align": r["minority6_align"],
                "compactness": c_va["compactness"],
                "passage_margin": c_va["passage_margin"],
                "val_etf_rms": va_s["etf_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "val_sib_max": va_s["sib_max"],
                "val_nonsib_mean": va_s["nonsib_mean"],
                "val_easy_cross_cos": va_s["easy_cross_cos"],
                "val_claude_glm_cos": va_s["claude_vs_glm_cos"],
                "val_gpt_kimi_cos": va_s["gpt_vs_kimi_cos"],
                "val_gpt_qwen_cos": va_s["gpt_vs_qwen_cos"],
                "align_mean": al["self_sim_mean"],
                "align_min": al["self_sim_min"],
                "align_top1_hits": al["top1_hits"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    lines: List[str] = [
        "# Experiment #5 Evaluation Report — Residual Conv1D Sweep (`cosface` & `etf_dr_cosface`)",
        "",
        "- **Architecture**: `nn.Embedding(151665, 768)` -> `ResidualConv1D (x + GELU(Conv1D(x)))` -> `Mean Pool` -> `L2 Norm`",
        "- **Retained Losses**: `cosface` (unweighted), `etf_dr_cosface` (unweighted)",
        "- **Evaluation**: All 68,605 unseen-prompt val passages + 539 official-val passages",
        "",
        "## 1. Overall Leaderboard (Nearest Train Centroid vs Exp #4 Mean Pooling Baseline)",
        "",
        "| Run | Loss | Conv1D | Pool | Ep | Val Top-1 | Val Macro-F1 (Δ Exp4) | Val Bal-Acc | Off-Val F1 (Δ Exp4) | Off-Val Bal | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Align (Min) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sorted_records = sorted(
        records, key=lambda x: x["eval_centroid_val"]["balanced_acc"], reverse=True
    )
    for r in sorted_records:
        ref = EXP4_MEAN_REFERENCE.get(r["loss_key"], {})
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        al = r["train_val_align"]
        d_f1 = _fmt_delta_pp(c_va["macro_f1"], ref.get("val_f1_cent"))
        d_off = _fmt_delta_pp(c_off.get("macro_f1"), ref.get("off_f1_cent"))
        lines.append(
            f"| `{r['run_stem']}` | `{r['loss_key']}` | `{r['conv_config']}` | `{r['pooling']}` | "
            f"{r['best_epoch']}/{r['epochs_ran']} | {_fmt_pct(c_va['top1_acc'])} | "
            f"**{_fmt_pct(c_va['macro_f1'])}** ({d_f1}) | **{_fmt_pct(c_va['balanced_acc'])}** | "
            f"{_fmt_pct(c_off.get('macro_f1'))} ({d_off}) | {_fmt_pct(c_off.get('balanced_acc'))} | "
            f"{_fmt_pct(c_va['lab6_acc'])} | {_fmt_pct(c_va['high_sim_pair_acc'])} | "
            f"{_fmt_pct(c_va['within_fam_acc'])} | {_fmt_pct(c_va['minority6_f1'])} | "
            f"{al['self_sim_mean']:+.3f} ({al['self_sim_min']:+.3f}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Scoring Head Comparison (Centroid vs Frozen ETF M vs Post-Hoc Linear Probe)",
            "",
            "| Run | Scoring Method | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val F1 | Off-Val Bal-Acc |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sorted_records:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        lines.append(
            f"| `{r['run_stem']}` | Nearest Centroid (`z @ U_train.T`) | — | "
            f"{_fmt_pct(c_va['top1_acc'])} | {_fmt_pct(c_va['macro_f1'])} | "
            f"{_fmt_pct(c_va['balanced_acc'])} | {_fmt_pct(c_off.get('macro_f1'))} | "
            f"{_fmt_pct(c_off.get('balanced_acc'))} |"
        )
        if r["eval_etf_val"] is not None:
            e_va = r["eval_etf_val"]
            e_off = r["eval_etf_official_val"] or {}
            lines.append(
                f"| `{r['run_stem']}` | Frozen ETF (`z @ M`) | — | "
                f"{_fmt_pct(e_va['top1_acc'])} | {_fmt_pct(e_va['macro_f1'])} | "
                f"{_fmt_pct(e_va['balanced_acc'])} | {_fmt_pct(e_off.get('macro_f1'))} | "
                f"{_fmt_pct(e_off.get('balanced_acc'))} |"
            )
        if r["eval_linear_probe_val"] is not None:
            p_va = r["eval_linear_probe_val"]
            p_off = r["eval_linear_probe_official_val"] or {}
            lines.append(
                f"| `{r['run_stem']}` | Frozen Emb + `Linear(768->18)` | {r['linear_probe_best_epoch']} | "
                f"{_fmt_pct(p_va['top1_acc'])} | {_fmt_pct(p_va['macro_f1'])} | "
                f"{_fmt_pct(p_va['balanced_acc'])} | {_fmt_pct(p_off.get('macro_f1'))} | "
                f"{_fmt_pct(p_off.get('balanced_acc'))} |"
            )

    lines.extend(
        [
            "",
            "## 3. Kaggle Public Leaderboard Reference & Loss Retention Record",
            "",
            "| Submission Kernel | Exp | Loss | Pooling | Val Bal-Acc (68,605) | Off-Val Bal-Acc (539) | Kaggle Public LB |",
            "|---|---|---|---|---:|---:|---:|",
        ]
    )
    for k in KAGGLE_SUBMISSION_RESULTS:
        lines.append(
            f"| `{k['kernel']}` | {k['experiment']} | `{k['loss']}` | {k['pooling']} | "
            f"{_fmt_pct(k['val_bal_acc'])} | {_fmt_pct(k['off_val_bal_acc'])} | {k['public_lb']:.3f} |"
        )
    lines.extend(
        [
            "",
            "- **CV-LB Correlation (5 submissions)**: Full Val Bal-Acc Pearson `r = 0.9989` (`R² = 0.9977`), Spearman `ρ = 0.90`, `LB = 0.79 * CV + 0.073`; Official-Val Bal-Acc Pearson `r = 0.9910` (`R² = 0.9821`), Spearman `ρ = 0.90`, `LB = 0.81 * CV + 0.054`.",
            "- **Retained Losses**: `cosface` (unweighted) and `etf_dr_cosface` (unweighted).",
            "- **Dropped Losses (observed metrics)**: `centroid_sum` (17.33% Val F1), `centroid_etf_sq` (19.15% Val F1), `centroid_logsumexp` (20.60% Val F1, 0.252 LB), `fisher` (30.12% Val F1, 0.334 LB), `supcon` (38.72% Val F1, 0.397 LB), `etf_dr` (44.92% Val F1, 17/18 align), `etf_cosface` (45.71% Val F1, 45.27% Off-Val F1), `etf_dr_cosface (cb=loss_weight)` (45.24% Exp4 / 45.99% Exp5 Val F1, 17/18 Exp4 align).",
        ]
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, csv_path, md_path


def print_final_table(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 132)
    print("EXPERIMENT #5 FINAL SUMMARY — RESIDUAL CONV1D SWEEP (cosface & etf_dr_cosface)")
    print("=" * 132)
    header = (
        f"{'Run Stem':48s} | {'Ep':>5s} | {'Val F1(C)':>9s} | {'Val Bal(C)':>10s} | "
        f"{'Off F1(C)':>9s} | {'Off Bal(C)':>10s} | {'Val Bal(M)':>10s} | {'Val Bal(L)':>10s}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        e_va = r["eval_etf_val"] or {}
        p_va = r["eval_linear_probe_val"] or {}
        ep_s = f"{r['best_epoch']}/{r['epochs_ran']}"
        print(
            f"{r['run_stem'][:48]:48s} | {ep_s:>5s} | "
            f"{_fmt_pct(c_va['macro_f1']):>9s} | {_fmt_pct(c_va['balanced_acc']):>10s} | "
            f"{_fmt_pct(c_off.get('macro_f1')):>9s} | {_fmt_pct(c_off.get('balanced_acc')):>10s} | "
            f"{_fmt_pct(e_va.get('balanced_acc')):>10s} | {_fmt_pct(p_va.get('balanced_acc')):>10s}"
        )
    print("=" * 132)


def print_sweep_plan(runs: List[RunConfig], args: argparse.Namespace) -> None:
    print(f"\nExperiment #5 Sweep Plan ({len(runs)} run(s)):")
    header = (
        f"  {'#':>2s} | {'Loss':14s} | {'Conv1D':15s} | {'ConvParams':>10s} | "
        f"{'Pool':10s} | {'LR':>6s} | {'ConvLR':>6s} | {'WD':>6s} | {'s':>4s} | {'m':>4s} | {'dr':>4s} | Run Stem"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, cfg in enumerate(runs, 1):
        blk = build_conv_block(
            cfg.conv_config,
            EMBED_DIM,
            eca_mode=cfg.eca_mode,
            eca_kernel_size=cfg.eca_kernel_size,
        )
        n_params = blk.num_parameters() if blk is not None else 0
        stem = build_run_stem(cfg, args)
        dr_s = f"{cfg.etf_dr_weight:4.1f}" if cfg.spec.uses_frozen_etf else "   —"
        clr_s = f"{cfg.conv_lr:6.0e}" if cfg.conv_config != "none" else "     —"
        print(
            f"  {i:2d} | {cfg.loss_key:14s} | {cfg.conv_config:15s} | {n_params:10,d} | "
            f"{cfg.pooling:10s} | {cfg.lr:6.0e} | {clr_s} | {cfg.weight_decay:6.0e} | "
            f"{cfg.cosface_scale:4.1f} | {cfg.cosface_margin:4.2f} | {dr_s} | {stem}"
        )


def main() -> None:
    args = parse_args()
    runs = expand_sweep_configs(args)
    print_sweep_plan(runs, args)

    if args.dry_run:
        print("\n[DRY RUN] Exiting without training.")
        return

    cache = load_or_build_passage_cache(
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
    )

    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None
    has_conv_runs = any(cfg.conv_config != "none" for cfg in runs)
    if has_conv_runs and not getattr(args, "no_preload_gpu", False):
        primary_dev = resolve_device(args.device, uses_conv=True)
        if primary_dev.type == "cuda":
            dev_csrs = preload_device_csrs(cache, primary_dev)

    records: List[Dict[str, Any]] = []
    for i, cfg in enumerate(runs, 1):
        print(f"\n>>> Starting Sweep Run {i}/{len(runs)}: {build_run_stem(cfg, args)}")
        records.append(run_experiment(cfg, args, cache, dev_csrs=dev_csrs))

    json_path, csv_path, md_path = write_experiment_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print_final_table(records)
    print("\nSaved Experiment #5 outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
