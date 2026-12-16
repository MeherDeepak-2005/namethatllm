"""Experiment #5 Extension: Frozen Pretrained Qwen4-35B-A3B Tokenizer + Embedding Layer
with Trainable Residual Conv1D + Additive ECA.

This experiment isolates the capacity of the Residual Conv1D + Additive ECA architecture
(plus optional CosFace prototype head) on top of a **strictly frozen** pretrained
`Qwen/Qwen4-35B-A3B` tokenizer and token embedding table:

  1. Strictly Frozen Tokenizer & Embedding Layer:
     - Reuses the exact pretrained `Qwen/Qwen4-35B-A3B` tokenizer and cached active token
       embedding table from `extension_qwen4_eca_experiment.py` (`load_or_build_pretrained_cache`).
     - `active_weight` is stored as a non-parameter tensor with `requires_grad=False` and is
       **excluded from the optimizer** (zero embedding gradients, zero AdamW embedding state,
       zero `embedding_dense_backward` overhead, ~1.8 GB less VRAM, bit-for-bit verified
       unchanged after training).

  2. Trainable Residual Conv1D + Additive ECA (D = 2048, adaptive ECA k = 7):
     - Reuses `PretrainedResidualConvECABlock` (`dw_k3`, `dw_k5`, `bn_k3_r256`, `std_k3`)
       with zero-initialized Conv1D biases and `ScaledECABlock1D` (`inside_residual` or
       `post_residual`, default `gate_scale=2.0`).
     - Decoupled 3-group fused AdamW over trainable parameters only:
         * CosFace Head (`cosface_W`, if `loss == cosface`) : `--head-lr` (default `1e-2`), WD `1e-2`
         * Conv1D weights / biases                          : `--conv-lr` (group-specific), bias WD `0.0`
         * ECA weights (`k=7` params)                       : `--eca-lr` (default `1e-2`), WD `0.0`

  3. Full GPU-Resident Fast Engine & 4-Axis Evaluation:
     - Same `DeviceCSR` GPU-resident training/eval loop, auto `bf16`/`fp16`, early stopping,
       Nearest Train Centroid + Frozen ETF + Linear Probe 4-axis evaluation, and checkpoint
       format compatible with Kaggle submission export scripts.

Examples:
    # Preview plan locally
    python experiments/experiment_5/extension_qwen4_frozen_eca_experiment.py --dry-run

    # Run core frozen-embedding Qwen4 + Conv1D + ECA sweep on Colab (L4 / A100 / T4)
    python -u experiments/experiment_5/extension_qwen4_frozen_eca_experiment.py \
      --data-path /content/aggregated_train.csv \
      --groups dw_k3_eca_in dw_k3_eca_post \
      --losses cosface \
      --save-fp16-ckpt

    # Run higher-capacity channel-mixing Conv1D blocks (bottleneck / full std_k3) on frozen embeddings
    python -u experiments/experiment_5/extension_qwen4_frozen_eca_experiment.py \
      --data-path /content/aggregated_train.csv \
      --groups all \
      --losses cosface \
      --save-fp16-ckpt
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_5 import (  # noqa: E402
    DATA_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_COSFACE_MARGIN,
    DEFAULT_COSFACE_SCALE,
    DEFAULT_EPOCHS,
    DEFAULT_ETF_DR_WEIGHT,
    DEFAULT_GRAD_CLIP,
    DEFAULT_MIN_DELTA,
    DEFAULT_MPS_CACHE_LIMIT_GB,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    LOSS_CHOICES,
    LOSS_SPECS,
    MODELS_DIR,
    PLOTS_DIR,
    SEED,
    SPLIT_SEED,
    VAL_FRAC,
    DeviceCSR,
    LossSpec,
    _fmt_float_tag,
    _fmt_pct,
    balanced_accuracy_from_cm,
    build_pair_masks_np,
    build_simplex_etf,
    compute_centroids_from_encoded,
    compute_cross_alignment,
    compute_eca_kernel_size,
    empty_device_cache,
    evaluate_scores_4axis,
    iter_cuda_sorted_microbatches,
    iter_fixed_shape_batches,
    load_pt,
    macro_f1_from_cm,
    make_cuda_grad_scaler,
    preload_device_csrs,
    resolve_compute_dtype,
    resolve_device,
    slice_csr_padded_batch,
    summarize_sim_np,
    train_linear_probe,
)
from extension_qwen4_eca_experiment import (  # noqa: E402
    DEFAULT_ECA_LR,
    DEFAULT_ECA_SCALE,
    DEFAULT_HEAD_LR,
    DEFAULT_MODEL_ID,
    GROUP_MAP,
    QWEN_ECA_GROUPS,
    PretrainedResidualConvECABlock,
    QwenECAGroup,
    _slugify_model_id,
    compute_loss_qwen,
    compute_split_centroids_qwen,
    encode_split_qwen,
    forward_passages_qwen,
    load_or_build_pretrained_cache,
)


@dataclass(frozen=True)
class FrozenQwenRunConfig:
    model_id: str
    loss_key: str
    conv_config: str
    eca_mode: str
    eca_kernel_size: int
    eca_scale: float
    head_lr: float
    conv_lr: float
    eca_lr: float
    weight_decay: float
    cosface_scale: float
    cosface_margin: float
    etf_dr_weight: float
    lr_scheduler: str = "none"

    @property
    def spec(self) -> LossSpec:
        return LOSS_SPECS[self.loss_key]


def build_frozen_qwen_run_stem(
    cfg: FrozenQwenRunConfig,
    args: argparse.Namespace,
    embed_dim: int,
) -> str:
    slug = _slugify_model_id(cfg.model_id.split("/")[-1])
    k_eff = cfg.eca_kernel_size if cfg.eca_kernel_size > 0 else compute_eca_kernel_size(embed_dim)
    eca_short = (
        "noeca"
        if cfg.eca_mode == "none"
        else ("eca_in" if cfg.eca_mode == "inside_residual" else "eca_post")
    )
    es_tag = f"_es{args.patience}" if args.patience > 0 else ""
    parts = [
        slug,
        "frozen_emb",
        cfg.loss_key,
        f"conv_{cfg.conv_config}",
        f"{eca_short}_k{k_eff}" if cfg.eca_mode != "none" else "noeca",
        f"clr{_fmt_float_tag(cfg.conv_lr)}",
    ]
    if not math.isclose(cfg.eca_lr, DEFAULT_ECA_LR, rel_tol=1e-9):
        parts.append(f"ecalr{_fmt_float_tag(cfg.eca_lr)}")
    if cfg.eca_mode != "none" and not math.isclose(cfg.eca_scale, DEFAULT_ECA_SCALE, rel_tol=1e-9):
        parts.append(f"escl{_fmt_float_tag(cfg.eca_scale)}")
    if cfg.lr_scheduler != "none":
        parts.append(f"sched_{cfg.lr_scheduler}")
    parts.append(f"e{args.epochs}{es_tag}")
    dev_tmp = resolve_device(args.device, uses_conv=True)
    dt_tmp = resolve_compute_dtype(args.dtype, dev_tmp)
    dt_tag = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}.get(dt_tmp, "fp32")
    if dt_tag != "fp32":
        parts.append(dt_tag)
    parts.append(args.val_mode)
    return "_".join(parts)


def build_frozen_optimizer_param_groups(
    cfg: FrozenQwenRunConfig,
    conv_block: PretrainedResidualConvECABlock,
    cosface_W: Optional[nn.Parameter],
) -> Tuple[List[Dict[str, Any]], List[nn.Parameter]]:
    """Build decoupled AdamW parameter groups for trainable layers ONLY (embedding is excluded).

    Groups:
      1. CosFace head (`cosface_W`, when loss == cosface) : `cfg.head_lr`, WD `cfg.weight_decay`
      2. Conv1D weights (non-ECA, non-bias)               : `cfg.conv_lr`, WD `cfg.weight_decay`
      3. Conv1D biases (non-ECA)                          : `cfg.conv_lr`, WD `0.0`
      4. ECA weights (`eca.*`)                            : `cfg.eca_lr`,  WD `0.0`
    """
    groups: List[Dict[str, Any]] = []
    all_params: List[nn.Parameter] = []

    if cosface_W is not None:
        groups.append(
            {"name": "head", "params": [cosface_W], "lr": cfg.head_lr, "weight_decay": cfg.weight_decay}
        )
        all_params.append(cosface_W)

    eca_params = [p for n, p in conv_block.named_parameters() if n.startswith("eca.")]
    conv_decay = [
        p for n, p in conv_block.named_parameters()
        if not n.startswith("eca.") and not n.endswith("bias")
    ]
    conv_no_decay = [
        p for n, p in conv_block.named_parameters()
        if not n.startswith("eca.") and n.endswith("bias")
    ]
    if conv_decay:
        groups.append(
            {"name": "conv_weight", "params": conv_decay, "lr": cfg.conv_lr, "weight_decay": cfg.weight_decay}
        )
        all_params.extend(conv_decay)
    if conv_no_decay:
        groups.append(
            {"name": "conv_bias", "params": conv_no_decay, "lr": cfg.conv_lr, "weight_decay": 0.0}
        )
        all_params.extend(conv_no_decay)
    if eca_params:
        groups.append(
            {"name": "eca", "params": eca_params, "lr": cfg.eca_lr, "weight_decay": 0.0}
        )
        all_params.extend(eca_params)

    if not all_params:
        raise RuntimeError("No trainable parameters found for frozen-embedding Conv1D + ECA run.")
    return groups, all_params


def run_frozen_qwen_experiment(
    cfg: FrozenQwenRunConfig,
    args: argparse.Namespace,
    cache: Dict[str, Any],
    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None,
) -> Dict[str, Any]:
    spec = cfg.spec
    use_es = args.patience > 0
    models: List[str] = cache["models"]
    n_classes = len(models)
    vocab_size = int(cache["vocab_size"])
    embed_dim = int(cache["embed_dim"])
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    pretrained_active_w: torch.Tensor = cache["pretrained_active_weight"]
    split_stats: Dict[str, Any] = cache["split_stats"]

    run_stem = build_frozen_qwen_run_stem(cfg, args, embed_dim)
    out_ckpt = args.out_dir / f"{run_stem}_embedder.pt"
    if args.skip_existing and out_ckpt.exists():
        print(f"\n[SKIP] {out_ckpt.name} already exists — loading saved summary.")
        existing = load_pt(out_ckpt)
        if "summary_record" in existing:
            return existing["summary_record"]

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
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    compute_dtype = resolve_compute_dtype(args.dtype, device)
    dim_scale = max(1.0, embed_dim / 768.0)
    auto_tr_tokens = max(16384, int((131072 / dim_scale) // 4096) * 4096) if is_cuda else 8192
    auto_ev_tokens = max(32768, int((262144 / dim_scale) // 4096) * 4096) if is_cuda else 16384
    eff_micro_bs = args.micro_batch_size if args.micro_batch_size > 0 else (512 if is_cuda else 128)
    eff_max_tokens = args.max_tokens_per_microbatch if args.max_tokens_per_microbatch > 0 else auto_tr_tokens
    eff_eval_bs = args.eval_batch_size if args.eval_batch_size > 0 else (1024 if is_cuda else 256)
    eff_eval_max_tokens = args.eval_max_tokens if args.eval_max_tokens > 0 else auto_ev_tokens

    owns_dev_csrs = False
    if dev_csrs is None and is_cuda and not args.no_preload_gpu:
        dev_csrs = preload_device_csrs(cache, device)
        owns_dev_csrs = True
    train_dev_csr = dev_csrs.get("train") if dev_csrs is not None else None
    val_dev_csr = dev_csrs.get("val") if dev_csrs is not None else None
    off_dev_csr = dev_csrs.get("official_val") if dev_csrs is not None else None

    torch.manual_seed(args.seed)

    # Strictly frozen pretrained embedding table (plain tensor, requires_grad=False, excluded from optimizer)
    frozen_active_cpu = pretrained_active_w.clone().float().contiguous()
    active_weight = frozen_active_cpu.to(device)
    active_weight.requires_grad_(False)

    conv_block = PretrainedResidualConvECABlock(
        embed_dim=embed_dim,
        conv_type=cfg.conv_config,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
        eca_scale=cfg.eca_scale,
        zero_init_bias=True,
    ).to(device)

    etf_M: Optional[torch.Tensor] = None
    cosface_W: Optional[nn.Parameter] = None
    if spec.uses_frozen_etf:
        etf_M = build_simplex_etf(embed_dim, n_classes, args.seed).to(device)
    elif spec.has_train_head:
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 2000)
        w_init = F.normalize(torch.randn(n_classes, embed_dim, generator=gen), p=2, dim=1)
        cosface_W = nn.Parameter(w_init.to(device))

    param_groups, all_opt_params = build_frozen_optimizer_param_groups(
        cfg, conv_block, cosface_W
    )
    assert not active_weight.requires_grad, "Pretrained Qwen4 embedding must remain frozen."
    assert all(p is not active_weight for p in all_opt_params), "Frozen embedding must not be in optimizer."

    used_fused = False
    if is_cuda:
        try:
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8, fused=True)
            used_fused = True
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
    if cfg.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=1e-6
        )

    conv_eca_params = conv_block.num_parameters()
    head_params = int(cosface_W.numel()) if cosface_W is not None else 0
    total_trainable_params = sum(p.numel() for p in all_opt_params)
    frozen_emb_params = int(active_weight.numel())

    dtype_name = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}.get(
        compute_dtype, str(compute_dtype)
    )
    print("\n" + "=" * 104)
    print(
        f"Exp #5 Qwen4 FROZEN Embedding | model={cfg.model_id} (D={embed_dim}, active={len(active_token_ids):,d}) "
        f"| loss={cfg.loss_key} | conv={cfg.conv_config} + ECA({cfg.eca_mode}, "
        f"k={conv_block.eca.kernel_size if conv_block.eca else 0}, scale={cfg.eca_scale})"
    )
    print(
        f"  Frozen   : tokenizer + embed_tokens ({frozen_emb_params:,d} active params, requires_grad=False, excluded from AdamW)"
    )
    print(
        f"  Trainable: Conv1D+ECA={conv_eca_params:,d} | Head={head_params:,d} | Total={total_trainable_params:,d} "
        f"| conv_lr={cfg.conv_lr} | eca_lr={cfg.eca_lr} (wd=0) | head_lr={cfg.head_lr} | sched={cfg.lr_scheduler}"
    )
    print(
        f"  Runtime  : device={device} ({dtype_name}, fused={used_fused}, gpu_csr={train_dev_csr is not None}) "
        f"| micro_bs={eff_micro_bs} max_tok={eff_max_tokens:,d} eval_max_tok={eff_eval_max_tokens:,d}"
    )
    print(f"  run_stem = {run_stem}")
    print("=" * 104)

    w_ep = max(2, len(str(args.epochs)))
    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []
    etf_M_cpu = etf_M.detach().cpu() if etf_M is not None else None

    def _conv_norm() -> float:
        return float(
            math.sqrt(
                sum(float(p.detach().float().pow(2).sum().item()) for p in conv_block.parameters())
            )
        )

    def _eca_norm() -> Optional[float]:
        if conv_block.eca is None:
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
            tr_cent_dev = compute_split_centroids_qwen(
                active_weight, conv_block, train_csr, n_classes, eff_eval_bs,
                compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb,
                dev_csr=train_dev_csr, return_on_device=gpu_eval,
            )
            z_va_t, y_va_t = encode_split_qwen(
                active_weight, conv_block, val_csr, eff_eval_bs,
                compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb,
                dev_csr=val_dev_csr, return_on_device=gpu_eval,
            )
            va_cent_dev = compute_centroids_from_encoded(z_va_t, y_va_t, n_classes)

            if gpu_eval:
                sims_cent_gpu = z_va_t @ tr_cent_dev.T
                preds_cent_gpu = sims_cent_gpu.argmax(dim=1)
                cm_cent = (
                    torch.bincount(y_va_t * n_classes + preds_cent_gpu, minlength=n_classes * n_classes)
                    .view(n_classes, n_classes)
                    .cpu()
                    .numpy()
                )
                va_top1 = float(np.trace(cm_cent) / len(y_va_t))
                va_macro_f1 = macro_f1_from_cm(cm_cent)
                va_bal_acc = balanced_accuracy_from_cm(cm_cent)
                va_compact = float(sims_cent_gpu.gather(1, y_va_t.unsqueeze(1)).mean().item())
                del sims_cent_gpu, preds_cent_gpu

                va_m_top1 = va_m_f1 = va_m_bal = tr_m_align = None
                if etf_M is not None:
                    preds_m_gpu = (z_va_t @ etf_M).argmax(dim=1)
                    cm_m = (
                        torch.bincount(y_va_t * n_classes + preds_m_gpu, minlength=n_classes * n_classes)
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
                tr_cent, va_cent = tr_cent_dev, va_cent_dev
                y_va_np = y_va_t.numpy()
                sims_cent = (z_va_t @ tr_cent.T).numpy()
                preds_cent = sims_cent.argmax(axis=1)
                cm_cent = np.zeros((n_classes, n_classes), dtype=np.int64)
                np.add.at(cm_cent, (y_va_np, preds_cent), 1)
                va_top1 = float(np.trace(cm_cent) / len(y_va_np))
                va_macro_f1 = macro_f1_from_cm(cm_cent)
                va_bal_acc = balanced_accuracy_from_cm(cm_cent)
                va_compact = float(sims_cent[np.arange(len(y_va_np)), y_va_np].mean())
                va_m_top1 = va_m_f1 = va_m_bal = tr_m_align = None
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
                off_cent = compute_split_centroids_qwen(
                    active_weight, conv_block, official_val_csr, n_classes, eff_eval_bs,
                    compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb,
                    dev_csr=off_dev_csr, return_on_device=False,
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
                emb_shift_mean = emb_shift_max = 0.0

            e_norm = _eca_norm()
            eval_time = time.perf_counter() - eval_t0
            train_sim_per_epoch.append(tr_sim.clone())
            val_sim_per_epoch.append(va_sim.clone())
            cross_sim_per_epoch.append(cross_sim.clone())

            rec: Dict[str, Any] = {
                "epoch": epoch_idx,
                "conv_weight_norm": _conv_norm(),
                "eca_weight_norm": e_norm,
                "train_obj_loss": float(train_obj_loss),
                "train_etf_rms": tr_s["etf_rms"],
                "train_sib_mean": tr_s["sib_mean"],
                "train_nonsib_mean": tr_s["nonsib_mean"],
                "val_etf_rms": va_s["etf_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "val_nonsib_mean": va_s["nonsib_mean"],
                "official_val_etf_rms": off_s["etf_rms"] if off_s else None,
                "train_val_self_sim": align["self_sim_by_model"],
                "train_val_self_mean": align["self_sim_mean"],
                "train_val_self_min": align["self_sim_min"],
                "train_val_top1_hits": align["top1_hits"],
                "val_passage_top1_acc": va_top1,
                "val_passage_macro_f1": va_macro_f1,
                "val_passage_balanced_acc": va_bal_acc,
                "val_passage_compactness": va_compact,
                "val_etf_m_macro_f1": va_m_f1,
                "val_etf_m_balanced_acc": va_m_bal,
                "train_etf_m_align": tr_m_align,
                "grad_norm": grad_norm,
                "conv_eca_update_norm": update_norm,
                "emb_shift_mean": emb_shift_mean,
                "emb_shift_max": emb_shift_max,
                "step_time_sec": step_time,
                "eval_time_sec": eval_time,
            }
            history.append(rec)

            eca_str = f" | eca||={e_norm:.3f}" if e_norm is not None else ""
            print(
                f"  Ep {epoch_idx:{w_ep}d}/{args.epochs:{w_ep}d}{eca_str} | "
                f"obj={train_obj_loss:8.4f} | va_etf={va_s['etf_rms']:.4f} sib={va_s['sib_mean']:.3f} | "
                f"align={align['self_sim_mean']:+.3f} ({align['top1_hits']:2d}/18) | "
                f"f1={va_macro_f1*100:5.2f}% bal={va_bal_acc*100:5.2f}% top1={va_top1*100:5.2f}% | "
                f"tr={step_time:.1f}s ev={eval_time:.1f}s"
            )
            return tr_cent, tr_sim, va_sim

    prev_tr_cent, last_tr_sim, last_va_sim = evaluate_epoch(
        epoch_idx=0, train_obj_loss=0.0, grad_norm=None, update_norm=None,
        step_time=0.0, prev_train_centroids=None,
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
    best_conv_state_cpu = {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
    best_tr_sim = last_tr_sim.clone()
    best_va_sim = last_va_sim.clone()
    no_improve = 0
    epochs_ran = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        conv_block.train()

        perm = rng_batch.permutation(n_train)
        prev_conv_params = [p.detach().clone() for p in conv_block.parameters()]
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

            if is_cuda and train_dev_csr is not None:
                micro_bs = min(eff_micro_bs, macro_n)
                inv_macro = 1.0 / float(macro_n)
                for idx_t, b_real, l_max in iter_cuda_sorted_microbatches(
                    idx, tr_lens, micro_bs, eff_max_tokens, device, align_l=8
                ):
                    scale_w = b_real * inv_macro
                    ids_pad, mask_t, lens_t, b_y = train_dev_csr.slice_padded_batch_gpu(
                        idx_t=idx_t, l_max=l_max, include_labels=True
                    )
                    assert b_y is not None
                    z = forward_passages_qwen(
                        active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
                    )
                    m_loss = compute_loss_qwen(cfg, z, b_y, n_classes, etf_M, cosface_W)
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
            else:
                micro_bs = min(eff_micro_bs, macro_n)
                use_fixed = device.type == "mps"
                for m_idx, b_fixed, l_fixed in iter_fixed_shape_batches(
                    idx, tr_lens, micro_bs, eff_max_tokens
                ):
                    b_real = len(m_idx)
                    scale_w = b_real / float(macro_n)
                    ids_pad, mask_t, lens_t, b_y = slice_csr_padded_batch(
                        tr_flat, tr_off, tr_y, m_idx, 0, device,
                        fixed_b=b_fixed if use_fixed else None,
                        fixed_l=l_fixed if use_fixed else None,
                    )
                    assert b_y is not None
                    z = forward_passages_qwen(
                        active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
                    )[:b_real]
                    m_loss = compute_loss_qwen(cfg, z, b_y, n_classes, etf_M, cosface_W)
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

            active_grad_params = [p for p in all_opt_params if p.grad is not None]
            if args.grad_clip > 0.0 and active_grad_params:
                gn_t = torch.nn.utils.clip_grad_norm_(active_grad_params, args.grad_clip)
                grad_norm_sum_t.add_(gn_t.detach().float())

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            n_batches += 1
            total_steps += 1

        if scheduler is not None:
            scheduler.step()
        if is_cuda:
            torch.cuda.synchronize()
        epochs_ran = epoch
        step_time = time.perf_counter() - t0
        loss_sum = float(loss_sum_t.item())
        grad_norm_sum = float(grad_norm_sum_t.item())
        with torch.no_grad():
            upd_sq = sum(
                float((p.detach() - p0).float().pow(2).sum().item())
                for p, p0 in zip(conv_block.parameters(), prev_conv_params)
            )
            upd_norm = math.sqrt(upd_sq)
            del prev_conv_params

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
            best_conv_state_cpu = {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
            best_tr_sim = last_tr_sim.clone()
            best_va_sim = last_va_sim.clone()
            no_improve = 0
            print(f"    -> [BEST] {args.es_metric}={best_score*100:.2f}% @ epoch {best_epoch}")
        elif use_es:
            no_improve += 1
            print(
                f"    -> [no_improve {no_improve}/{args.patience}] "
                f"curr={curr_score*100:.2f}% vs best={best_score*100:.2f}% (ep {best_epoch})"
            )
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch} — restoring best Conv1D+ECA weights from epoch {best_epoch}")
                break

    total_train_time = time.perf_counter() - total_train_t0

    # Verify embedding stayed 100% frozen (bit-for-bit identical)
    assert torch.equal(active_weight.detach().cpu(), frozen_active_cpu), (
        "Invariant violated: frozen pretrained Qwen4 embedding tensor changed during training!"
    )

    final_conv = PretrainedResidualConvECABlock(
        embed_dim=embed_dim,
        conv_type=cfg.conv_config,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
        eca_scale=cfg.eca_scale,
        zero_init_bias=True,
    )
    final_conv.load_state_dict(
        best_conv_state_cpu
        if use_es
        else {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
    )
    final_conv.eval()

    del conv_block, optimizer, cosface_W
    empty_device_cache(device)

    # Full 4-axis evaluation on best Conv1D + ECA checkpoint with frozen Qwen4 embeddings
    print(f"\n  Running full-split evaluation for {run_stem} (best ep={best_epoch})...")
    final_conv_eval = final_conv.to(device)

    z_va, y_va = encode_split_qwen(
        active_weight, final_conv_eval, val_csr, eff_eval_bs,
        compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb, dev_csr=val_dev_csr,
    )
    y_va_np = y_va.numpy()
    z_off, y_off_np = None, None
    if official_val_csr is not None:
        z_off, y_off = encode_split_qwen(
            active_weight, final_conv_eval, official_val_csr, eff_eval_bs,
            compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb, dev_csr=off_dev_csr,
        )
        y_off_np = y_off.numpy()
    z_tr, y_tr = encode_split_qwen(
        active_weight, final_conv_eval, train_csr, eff_eval_bs,
        compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb, dev_csr=train_dev_csr,
    )

    final_tr_cent = compute_centroids_from_encoded(z_tr, y_tr, n_classes)
    final_va_cent = compute_centroids_from_encoded(z_va, y_va, n_classes)
    final_va_sim = final_va_cent @ final_va_cent.T
    final_va_sim_summary = summarize_sim_np(final_va_sim.numpy(), pair_masks_np, model_to_idx)
    _, final_align = compute_cross_alignment(final_tr_cent, final_va_cent, models)
    minority6_align = float(np.mean([final_align["self_sim_by_model"][models[i]] for i in minority_idxs]))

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

    val_etf_metrics = off_etf_metrics = None
    if etf_M_cpu is not None:
        val_etf_metrics = evaluate_scores_4axis(
            (z_va @ etf_M_cpu).numpy(), y_va_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None:
            off_etf_metrics = evaluate_scores_4axis(
                (z_off @ etf_M_cpu).numpy(), y_off_np, models, minority_idxs, majority_idxs
            )

    val_probe_metrics = off_probe_metrics = None
    probe_best_epoch = None
    if not args.skip_linear_probe:
        probe_head, probe_best_epoch, _ = train_linear_probe(
            z_train=z_tr, y_train=y_tr, z_val=z_va, y_val=y_va, n_classes=n_classes,
            epochs=args.probe_epochs, batch_size=args.batch_size, lr=args.probe_lr,
            weight_decay=args.probe_weight_decay, patience=args.probe_patience, seed=args.seed,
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
        torch.save(
            {
                "source_embedder": out_ckpt.name,
                "model_id": cfg.model_id,
                "freeze_embedding": True,
                "freeze_tokenizer": True,
                "loss_key": cfg.loss_key,
                "best_epoch": probe_best_epoch,
                "val_balanced_acc": val_probe_metrics["balanced_acc"],
                "val_macro_f1": val_probe_metrics["macro_f1"],
                "official_val_balanced_acc": off_probe_metrics["balanced_acc"] if off_probe_metrics else None,
                "linear_state_dict": probe_head.state_dict(),
            },
            ext_dir / f"{run_stem}_linear_probe.pt",
        )

    del z_tr, y_tr, z_va, y_va, z_off, active_weight, final_conv_eval
    if owns_dev_csrs:
        del train_dev_csr, val_dev_csr, off_dev_csr, dev_csrs
    empty_device_cache(device)
    gc.collect()

    print(f"  --- Evaluation Summary: {run_stem} (best ep={best_epoch}) ---")
    print(
        f"    Nearest Centroid: Val Top-1={val_cent_metrics['top1_acc']*100:.2f}% | "
        f"Val F1={val_cent_metrics['macro_f1']*100:.2f}% | "
        f"Val Bal={val_cent_metrics['balanced_acc']*100:.2f}% | "
        f"Val ETF RMS={final_va_sim_summary['etf_rms']:.4f} | SibCos={final_va_sim_summary['sib_mean']:.4f}"
        + (
            f" | Off-Val F1={off_cent_metrics['macro_f1']*100:.2f}% "
            f"Bal={off_cent_metrics['balanced_acc']*100:.2f}%"
            if off_cent_metrics else ""
        )
    )
    if val_probe_metrics is not None:
        print(
            f"    Linear Probe    : Val F1={val_probe_metrics['macro_f1']*100:.2f}% | "
            f"Val Bal={val_probe_metrics['balanced_acc']*100:.2f}%"
            + (
                f" | Off-Val Bal={off_probe_metrics['balanced_acc']*100:.2f}%"
                if off_probe_metrics else ""
            )
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    conv_cfg_dict = final_conv.config_dict()
    summary_record: Dict[str, Any] = {
        "run_stem": run_stem,
        "model_id": cfg.model_id,
        "freeze_embedding": True,
        "freeze_tokenizer": True,
        "loss_key": cfg.loss_key,
        "conv_config": cfg.conv_config,
        "eca_mode": cfg.eca_mode,
        "eca_kernel_size": conv_cfg_dict["eca_kernel_size"],
        "eca_scale": cfg.eca_scale,
        "conv_num_params": conv_cfg_dict["num_parameters"],
        "head_num_params": head_params,
        "trainable_num_params": total_trainable_params,
        "frozen_emb_num_params": frozen_emb_params,
        "embed_dim": embed_dim,
        "vocab_size": vocab_size,
        "active_token_count": int(len(active_token_ids)),
        "emb_lr": 0.0,
        "head_lr": cfg.head_lr,
        "conv_lr": cfg.conv_lr,
        "eca_lr": cfg.eca_lr,
        "lr_scheduler": cfg.lr_scheduler,
        "best_epoch": best_epoch if use_es else epochs_ran,
        "epochs_ran": epochs_ran,
        "train_time_sec": total_train_time,
        "val_sim_summary": final_va_sim_summary,
        "train_val_align": final_align,
        "minority6_align": minority6_align,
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
        "experiment": "experiment_5_qwen4_frozen_eca",
        "freeze_embedding": True,
        "freeze_tokenizer": True,
        "model_id": cfg.model_id,
        "tokenizer_name": cfg.model_id,
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "active_token_ids": active_token_ids,
        "active_weight": frozen_active_cpu.half() if args.save_fp16_ckpt else frozen_active_cpu,
        "active_weight_dtype": "fp16" if args.save_fp16_ckpt else "fp32",
        "conv1d_state_dict": final_conv.cpu().state_dict(),
        "conv1d_config": conv_cfg_dict,
        "train_centroids": final_tr_cent,
        "etf_matrix": etf_M_cpu,
        "models": models,
        "loss_key": cfg.loss_key,
        "best_epoch": best_epoch if use_es else epochs_ran,
        "epochs_ran": epochs_ran,
        "seed": args.seed,
        "split_stats": split_stats,
        "history": history,
        "summary_record": summary_record,
    }
    torch.save(checkpoint, out_ckpt)
    print(f"Saved checkpoint to {out_ckpt} ({out_ckpt.stat().st_size / 1e6:.1f} MB)")
    return summary_record


def write_frozen_qwen_reports(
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

    rows = []
    for r in records:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        rows.append({
            "run_stem": r["run_stem"],
            "model_id": r["model_id"],
            "freeze_embedding": r["freeze_embedding"],
            "freeze_tokenizer": r["freeze_tokenizer"],
            "loss_key": r["loss_key"],
            "conv_config": r["conv_config"],
            "eca_mode": r["eca_mode"],
            "eca_kernel_size": r["eca_kernel_size"],
            "eca_scale": r["eca_scale"],
            "conv_num_params": r["conv_num_params"],
            "trainable_num_params": r["trainable_num_params"],
            "conv_lr": r["conv_lr"],
            "eca_lr": r["eca_lr"],
            "head_lr": r["head_lr"],
            "best_epoch": r["best_epoch"],
            "epochs_ran": r["epochs_ran"],
            "train_time_sec": r["train_time_sec"],
            "val_top1_cent": c_va["top1_acc"],
            "val_macro_f1_cent": c_va["macro_f1"],
            "val_bal_acc_cent": c_va["balanced_acc"],
            "off_macro_f1_cent": c_off.get("macro_f1"),
            "off_bal_acc_cent": c_off.get("balanced_acc"),
            "val_etf_rms": va_s["etf_rms"],
            "val_sib_mean": va_s["sib_mean"],
            "lab6_acc": c_va["lab6_acc"],
            "within_fam_acc": c_va["within_fam_acc"],
            "high_sim_pair_acc": c_va["high_sim_pair_acc"],
            "minority6_acc": c_va["minority6_acc"],
            "minority6_f1": c_va["minority6_f1"],
            "align_mean": al["self_sim_mean"],
            "align_min": al["self_sim_min"],
            "align_top1_hits": al["top1_hits"],
        })
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    sorted_recs = sorted(records, key=lambda x: x["eval_centroid_val"]["balanced_acc"], reverse=True)
    lines = [
        "# Experiment #5 Extension — Frozen Qwen4-35B-A3B Tokenizer & Embedding + Trainable Residual Conv1D + ECA",
        "",
        "| Run | Loss | Conv + ECA | Trainable Params | ConvLR / EcaLR | Ep | Val Top-1 | Val F1 | Val Bal-Acc | Off-Val Bal | Val ETF RMS | Sib Cos | Min-6 Acc | Align (Min) |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted_recs:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        lines.append(
            f"| `{r['run_stem']}` | `{r['loss_key']}` | `{r['conv_config']}` + `{r['eca_mode']}`(k={r['eca_kernel_size']}) | "
            f"{r['trainable_num_params']:,d} | `{r['conv_lr']:.0e}` / `{r['eca_lr']:.0e}` | "
            f"{r['best_epoch']}/{r['epochs_ran']} | {_fmt_pct(c_va['top1_acc'])} | "
            f"{_fmt_pct(c_va['macro_f1'])} | **{_fmt_pct(c_va['balanced_acc'])}** | "
            f"{_fmt_pct(c_off.get('balanced_acc'))} | {va_s['etf_rms']:.4f} | {va_s['sib_mean']:.4f} | "
            f"{_fmt_pct(c_va['minority6_acc'])} | {al['self_sim_mean']:+.3f} ({al['self_sim_min']:+.3f}, {al['top1_hits']}/18) |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Frozen pretrained Qwen4-35B-A3B tokenizer + embedding layer with "
            "trainable Residual Conv1D + Additive ECA."
        )
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID for frozen tokenizer + embed_tokens (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face token (defaults to HF_TOKEN env var).",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=[g.group_id for g in QWEN_ECA_GROUPS] + ["core", "all"],
        default=["core"],
        help="Conv1D+ECA groups to train on frozen Qwen4 embeddings (default: core = dw_k3_eca_in + dw_k3_eca_post).",
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=list(LOSS_CHOICES) + ["all"],
        default=["cosface"],
        help="Losses to train (default: cosface; use 'all' for cosface + etf_dr_cosface).",
    )
    parser.add_argument("--head-lr", type=float, default=DEFAULT_HEAD_LR, help="LR for CosFace prototype head W (default: 1e-2).")
    parser.add_argument("--conv-lr", type=float, default=None, help="Optional override for Conv1D LR (default: group-specific).")
    parser.add_argument("--eca-lr", type=float, default=None, help="Optional override for ECA LR (default: 1e-2).")
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--lr-scheduler",
        type=str.lower,
        choices=["none", "cosine"],
        default="none",
        help="Optional LR scheduler for Conv1D+ECA+Head (default: none).",
    )
    parser.add_argument("--eca-kernel-size", type=int, default=0, help="0 = adaptive odd formula (k=7 for D=2048).")
    parser.add_argument(
        "--eca-scale",
        type=float,
        default=DEFAULT_ECA_SCALE,
        help="Sigmoid gate scale (default: 2.0 -> starts at 1.0 identity; 1.0 = canonical (0,1)).",
    )
    parser.add_argument("--cosface-scale", type=float, default=DEFAULT_COSFACE_SCALE)
    parser.add_argument("--cosface-margin", type=float, default=DEFAULT_COSFACE_MARGIN)
    parser.add_argument("--etf-dr-weight", type=float, default=DEFAULT_ETF_DR_WEIGHT)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument(
        "--es-metric",
        type=str.lower,
        choices=["val_passage_macro_f1", "val_passage_balanced_acc", "val_passage_top1_acc"],
        default="val_passage_balanced_acc",
        help="Early stopping metric (default: val_passage_balanced_acc to match competition metric).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--micro-batch-size", type=int, default=0, help="0 = auto (512 on CUDA).")
    parser.add_argument("--max-tokens-per-microbatch", type=int, default=0, help="0 = auto scaled to embed_dim (~48K for D=2048).")
    parser.add_argument("--eval-batch-size", type=int, default=0, help="0 = auto (1024 on CUDA).")
    parser.add_argument("--eval-max-tokens", type=int, default=0, help="0 = auto (~96K for D=2048).")
    parser.add_argument("--mps-cache-limit-gb", type=float, default=DEFAULT_MPS_CACHE_LIMIT_GB)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--dtype", type=str.lower, choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", type=str.lower, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--no-preload-gpu", action="store_true")
    parser.add_argument("--keep-hf-shard", action="store_true", help="Keep downloaded ~3-4 GB HF shard on disk after extracting embeddings.")
    parser.add_argument("--save-fp16-ckpt", action="store_true", help="Save active_weight in fp16 inside checkpoint (~250 MB vs ~500 MB).")
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--probe-patience", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-linear-probe", action="store_true")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--val-mode", choices=["prompt_group", "official"], default="prompt_group")
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--report-prefix", type=str, default="experiment_5_qwen4_frozen_eca")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_plan(args: argparse.Namespace) -> List[Tuple[QwenECAGroup, FrozenQwenRunConfig]]:
    selected_groups: List[QwenECAGroup] = []
    for g_name in args.groups:
        if g_name == "all":
            for g in QWEN_ECA_GROUPS:
                if g not in selected_groups:
                    selected_groups.append(g)
        elif g_name == "core":
            for g in QWEN_ECA_GROUPS:
                if g.tier == "core" and g not in selected_groups:
                    selected_groups.append(g)
        else:
            g = GROUP_MAP[g_name]
            if g not in selected_groups:
                selected_groups.append(g)

    selected_losses: List[str] = []
    for l_name in args.losses:
        if l_name == "all":
            for l in LOSS_CHOICES:
                if l not in selected_losses:
                    selected_losses.append(l)
        elif l_name not in selected_losses:
            selected_losses.append(l_name)

    plan: List[Tuple[QwenECAGroup, FrozenQwenRunConfig]] = []
    for g in selected_groups:
        for loss_key in selected_losses:
            cfg = FrozenQwenRunConfig(
                model_id=args.model_id,
                loss_key=loss_key,
                conv_config=g.conv_config,
                eca_mode=g.eca_mode,
                eca_kernel_size=args.eca_kernel_size,
                eca_scale=args.eca_scale,
                head_lr=args.head_lr,
                conv_lr=float(args.conv_lr if args.conv_lr is not None else g.conv_lr),
                eca_lr=float(args.eca_lr if args.eca_lr is not None else g.eca_lr),
                weight_decay=args.weight_decay,
                cosface_scale=args.cosface_scale,
                cosface_margin=args.cosface_margin,
                etf_dr_weight=args.etf_dr_weight,
                lr_scheduler=args.lr_scheduler,
            )
            plan.append((g, cfg))
    return plan


def main() -> None:
    args = parse_args()
    args.skip_existing = not args.force
    plan = resolve_plan(args)

    preview_dim = 2048
    k_preview = args.eca_kernel_size if args.eca_kernel_size > 0 else compute_eca_kernel_size(preview_dim)
    print(f"\nExperiment #5 FROZEN Qwen4 Embedding + Trainable Conv1D + ECA Plan ({len(plan)} run(s)):")
    print(f"  Model ID : {args.model_id} (expected D=2048, adaptive ECA k={k_preview}, gate_scale={args.eca_scale})")
    print(f"  Frozen   : tokenizer + embed_tokens (requires_grad=False, excluded from optimizer)")
    print(f"  LRs      : head_lr={args.head_lr} | lr_scheduler={args.lr_scheduler}")
    for i, (g, cfg) in enumerate(plan, 1):
        blk = PretrainedResidualConvECABlock(
            preview_dim, cfg.conv_config, cfg.eca_mode, cfg.eca_kernel_size, cfg.eca_scale
        )
        stem = build_frozen_qwen_run_stem(cfg, args, preview_dim)
        print(
            f"  {i:2d} | {g.group_id:18s} | {cfg.loss_key:14s} | {blk.num_parameters():10,d} conv+eca params | "
            f"conv_lr={cfg.conv_lr:.0e} eca_lr={cfg.eca_lr:.0e} | {stem}"
        )

    if args.dry_run:
        print("\n[DRY RUN] Exiting without downloading weights or training.")
        return

    cache = load_or_build_pretrained_cache(
        model_id=args.model_id,
        data_path=args.data_path,
        cache_dir=args.out_dir / ".cache",
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
        hf_token=args.hf_token,
        cleanup_shard=not args.keep_hf_shard,
        explicit_cache_path=args.cache_path,
    )

    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None
    primary_dev = resolve_device(args.device, uses_conv=True)
    if primary_dev.type == "cuda" and not args.no_preload_gpu:
        dev_csrs = preload_device_csrs(cache, primary_dev)

    records = []
    for i, (g, cfg) in enumerate(plan, 1):
        print(f"\n>>> Frozen Qwen4 Run {i}/{len(plan)} [{g.group_id} | {cfg.loss_key}]: {g.layer_desc}")
        records.append(run_frozen_qwen_experiment(cfg, args, cache, dev_csrs=dev_csrs))

    json_path, csv_path, md_path = write_frozen_qwen_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print("\nSaved Frozen Qwen4 ECA outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
