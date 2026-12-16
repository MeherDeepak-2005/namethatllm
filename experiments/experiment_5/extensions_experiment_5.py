"""Experiment #5 Extension: Fast GPU-Resident Additive ECA + Residual Conv1D Sweep.

Adds Efficient Channel Attention (ECA-Net, Wang et al. CVPR 2020) with exact
Masked Global Average Pooling into Experiment #5's Residual Conv1D + Embedding
architecture, engineered for high-throughput Google Colab / CUDA execution:

  Architecture (Additive Residual + ECA):
    1. inside_residual (canonical ECA-ResNet additive block):
         x_m = Embedding(ids) * mask                              (B, 768, L)
         h   = GELU(Conv1D(x_m)) * mask                           (B, 768, L)
         g   = sum_t(h) / lengths                                 (B, 768)
         w   = sigmoid(Conv1d(1->1, k=5, pad=2, bias=False)(g))   (B, 768, 1)
         y   = x_m + (h * w)                                      (B, 768, L)
         z   = L2Norm(sum_t(y) / lengths)                         (B, 768)

    2. post_residual (additive Conv1D followed by ECA channel gate):
         u   = (x_m + GELU(Conv1D(x_m))) * mask                   (B, 768, L)
         w   = sigmoid(Conv1d(1->1, k=5, pad=2, bias=False)(GAP(u)))
         y   = u * w                                              (B, 768, L)
         z   = L2Norm(sum_t(y) / lengths)                         (B, 768)

  GPU Speed Optimizations (vs original MPS-tuned experiment_5.py):
    - Preloads entire train/val/official_val CSR dataset once onto GPU VRAM (~215 MB).
    - Zero CPU-side NumPy padding loops and zero per-microbatch H2D copies.
    - Eliminates per-microbatch `.item()` and `.cpu()` CUDA stream synchronization stalls.
    - Uses CUDA-sized tight length-sorted micro-batches (128K train / 256K eval tokens,
      ~2-4 micro-batches/step instead of ~25-35 MPS-bucketed micro-batches).
    - Precomputes static length-sorted GPU eval plans once (<1% padding waste) and keeps
      per-epoch centroid accumulation + val scoring + confusion matrix 100% on GPU.
    - Auto mixed precision (bf16 on L4/A100, fp16 + GradScaler on T4) + fused AdamW + TF32.

Examples (Colab / CUDA):
    # Preview all additive ECA runs, param counts, and checkpoint status
    python experiments/experiment_5/extensions_experiment_5.py --dry-run

    # Fast core sweep on dw_k3 (inside_residual + post_residual x cosface & etf_dr_cosface)
    python -u experiments/experiment_5/extensions_experiment_5.py --groups core

    # Full additive ECA sweep across dw_k3, dw_k5, bn_k3_r128, std_k3
    python -u experiments/experiment_5/extensions_experiment_5.py --groups all

    # Colab with pre-tokenized cache stored on Google Drive
    python -u experiments/experiment_5/extensions_experiment_5.py \
      --cache-path /content/drive/MyDrive/namethatllm/passages_prompt_group_vf0p200_s42.pt \
      --out-dir /content/drive/MyDrive/namethatllm/models/experiment_5 \
      --out-plots-dir /content/drive/MyDrive/namethatllm/plots/experiment_5
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_5 import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_COSFACE_MARGIN,
    DEFAULT_COSFACE_SCALE,
    DEFAULT_EPOCHS,
    DEFAULT_ETF_DR_WEIGHT,
    DEFAULT_GEM_P_LR,
    DEFAULT_GRAD_CLIP,
    DEFAULT_INIT_P,
    DEFAULT_LR,
    DEFAULT_MIN_DELTA,
    DEFAULT_MPS_CACHE_LIMIT_GB,
    DEFAULT_PATIENCE,
    DEFAULT_P_MAX,
    DEFAULT_P_MIN,
    DEFAULT_WEIGHT_DECAY,
    EMBED_DIM,
    LOSS_CHOICES,
    MODELS_DIR,
    PLOTS_DIR,
    SEED,
    SPLIT_SEED,
    VAL_FRAC,
    DeviceCSR,
    RunConfig,
    build_conv_block,
    build_run_stem,
    compute_eca_kernel_size,
    load_or_build_passage_cache,
    load_pt,
    preload_device_csrs,
    print_final_table,
    resolve_compute_dtype,
    resolve_device,
    run_experiment,
    write_experiment_reports,
)


@dataclass(frozen=True)
class ECAGroup:
    group_id: str
    tier: str  # "core" or "extended"
    conv_config: str
    eca_mode: str
    eca_kernel_size: int
    layer_desc: str
    lr: float
    conv_lr: float
    eca_lr: float
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    cosface_scale: float = DEFAULT_COSFACE_SCALE
    cosface_margin: float = DEFAULT_COSFACE_MARGIN
    etf_dr_weight: float = DEFAULT_ETF_DR_WEIGHT
    pooling: str = "mean"


ECA_GROUPS: List[ECAGroup] = [
    ECAGroup(
        group_id="dw_k3_eca_in",
        tier="core",
        conv_config="dw_k3",
        eca_mode="inside_residual",
        eca_kernel_size=0,  # auto -> k=5 for D=768
        layer_desc="x + ECA(k=5)(GELU(DWConv1d(768, k=3)))",
        lr=1e-2,
        conv_lr=1e-2,
        eca_lr=1e-2,
    ),
    ECAGroup(
        group_id="dw_k3_eca_post",
        tier="core",
        conv_config="dw_k3",
        eca_mode="post_residual",
        eca_kernel_size=0,
        layer_desc="ECA(k=5)(x + GELU(DWConv1d(768, k=3)))",
        lr=1e-2,
        conv_lr=1e-2,
        eca_lr=1e-2,
    ),
    ECAGroup(
        group_id="dw_k5_eca_in",
        tier="extended",
        conv_config="dw_k5",
        eca_mode="inside_residual",
        eca_kernel_size=0,
        layer_desc="x + ECA(k=5)(GELU(DWConv1d(768, k=5)))",
        lr=1e-2,
        conv_lr=1e-2,
        eca_lr=1e-2,
    ),
    ECAGroup(
        group_id="dw_k5_eca_post",
        tier="extended",
        conv_config="dw_k5",
        eca_mode="post_residual",
        eca_kernel_size=0,
        layer_desc="ECA(k=5)(x + GELU(DWConv1d(768, k=5)))",
        lr=1e-2,
        conv_lr=1e-2,
        eca_lr=1e-2,
    ),
    ECAGroup(
        group_id="bn_k3_r128_eca_in",
        tier="extended",
        conv_config="bn_k3_r128",
        eca_mode="inside_residual",
        eca_kernel_size=0,
        layer_desc="x + ECA(k=5)(GELU(BottleneckConv1d(768->128->768, k=3)))",
        lr=1e-2,
        conv_lr=1e-3,
        eca_lr=1e-2,
    ),
    ECAGroup(
        group_id="std_k3_eca_in",
        tier="extended",
        conv_config="std_k3",
        eca_mode="inside_residual",
        eca_kernel_size=0,
        layer_desc="x + ECA(k=5)(GELU(Conv1d(768, 768, k=3)))",
        lr=1e-2,
        conv_lr=5e-4,
        eca_lr=1e-2,
    ),
]

GROUP_MAP: Dict[str, ECAGroup] = {g.group_id: g for g in ECA_GROUPS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #5 Extension: Fast GPU-resident Additive ECA + Residual Conv1D "
            "sweep across retained losses (cosface, etf_dr_cosface)."
        )
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=[g.group_id for g in ECA_GROUPS] + ["core", "all"],
        default=["core"],
        help=(
            "Which additive ECA groups to run sequentially "
            "(default: core = dw_k3_eca_in + dw_k3_eca_post; 'all' runs all 6 groups)."
        ),
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=list(LOSS_CHOICES) + ["all"],
        default=["all"],
        help="Losses to run per group (default: all -> cosface, etf_dr_cosface).",
    )
    parser.add_argument(
        "--eca-kernel-size",
        type=int,
        default=0,
        help="Override ECA 1D channel conv kernel size (0 = adaptive formula -> 5 for D=768).",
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
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=0,
        help="Max passages per micro-batch (0 = auto: 1024 on CUDA, 256 on MPS/CPU).",
    )
    parser.add_argument(
        "--max-tokens-per-microbatch",
        type=int,
        default=0,
        help="Max padded tokens per training micro-batch (0 = auto: 131072 on CUDA, 16384 on MPS/CPU).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Eval batch size (0 = auto: 2048 on CUDA, 512 on MPS/CPU).",
    )
    parser.add_argument(
        "--eval-max-tokens",
        type=int,
        default=0,
        help="Max padded tokens per eval batch (0 = auto: 262144 on CUDA, 32768 on MPS/CPU).",
    )
    parser.add_argument("--mps-cache-limit-gb", type=float, default=DEFAULT_MPS_CACHE_LIMIT_GB)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument(
        "--dtype",
        type=str.lower,
        choices=["auto", "fp32", "fp16", "bf16"],
        default="auto",
        help="Compute precision (default: auto -> bf16 on L4/A100, fp16+GradScaler on T4, fp32 on MPS/CPU).",
    )
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--no-preload-gpu",
        action="store_true",
        help="Disable preloading CSR dataset tensors into GPU VRAM (preloading is ON by default on CUDA).",
    )
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--probe-patience", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-linear-probe", action="store_true")
    parser.add_argument("--val-mode", choices=["prompt_group", "official"], default="prompt_group")
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional explicit path to pre-tokenized passages_*.pt cache (handy on Google Colab / Drive).",
    )
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument(
        "--report-prefix",
        type=str,
        default="experiment_5_eca",
        help="Prefix for combined JSON/CSV/MD reports (default: experiment_5_eca).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if a checkpoint already exists (default reuses existing checkpoints).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved additive ECA run plan and exit without training.",
    )
    parser.add_argument("--show", action="store_true")
    parser.set_defaults(
        gem_p_lr=DEFAULT_GEM_P_LR,
        init_p=DEFAULT_INIT_P,
        p_min=DEFAULT_P_MIN,
        p_max=DEFAULT_P_MAX,
    )
    return parser.parse_args()


def resolve_plan(args: argparse.Namespace) -> List[Tuple[ECAGroup, RunConfig]]:
    selected_groups: List[ECAGroup] = []
    for g_name in args.groups:
        if g_name == "all":
            for g in ECA_GROUPS:
                if g not in selected_groups:
                    selected_groups.append(g)
        elif g_name == "core":
            for g in ECA_GROUPS:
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

    plan: List[Tuple[ECAGroup, RunConfig]] = []
    for g in selected_groups:
        k_override = args.eca_kernel_size if args.eca_kernel_size > 0 else g.eca_kernel_size
        for loss_key in selected_losses:
            cfg = RunConfig(
                loss_key=loss_key,
                conv_config=g.conv_config,
                pooling=g.pooling,
                lr=g.lr,
                conv_lr=g.conv_lr,
                weight_decay=g.weight_decay,
                cosface_scale=g.cosface_scale,
                cosface_margin=g.cosface_margin,
                etf_dr_weight=g.etf_dr_weight,
                eca_mode=g.eca_mode,
                eca_kernel_size=k_override,
                eca_lr=g.eca_lr,
            )
            plan.append((g, cfg))
    return plan


def print_plan(plan: List[Tuple[ECAGroup, RunConfig]], args: argparse.Namespace) -> None:
    dev = resolve_device(args.device, uses_conv=True)
    dt = resolve_compute_dtype(args.dtype, dev)
    k_auto = compute_eca_kernel_size(EMBED_DIM)
    print(f"\nExperiment #5 Additive ECA + Conv1D Plan ({len(plan)} run(s)):")
    if dev.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(
            f"  Device : CUDA ({gpu_name}, {vram_gb:.1f} GB VRAM) | dtype={dt} | "
            f"preload_gpu={not args.no_preload_gpu}"
        )
    else:
        print(f"  Device : {dev} | dtype={dt}")

    header = (
        f"  {'#':>2s} | {'Status':7s} | {'Group':18s} | {'Loss':14s} | "
        f"{'ECA Mode':15s} | {'k':>2s} | {'Params':>9s} | {'ConvLR':>6s} | {'EcaLR':>6s}"
    )
    print(header)
    print("  " + "-" * (len(header) + 12))
    for i, (g, cfg) in enumerate(plan, 1):
        stem = build_run_stem(cfg, args)
        ckpt_path = args.out_dir / f"{stem}_embedder.pt"
        exists = ckpt_path.exists()
        status = "REUSE" if (exists and not args.force) else ("RETRAIN" if exists else "TRAIN")
        blk = build_conv_block(
            cfg.conv_config,
            EMBED_DIM,
            eca_mode=cfg.eca_mode,
            eca_kernel_size=cfg.eca_kernel_size,
        )
        n_params = blk.num_parameters() if blk is not None else 0
        k_eff = cfg.eca_kernel_size if cfg.eca_kernel_size > 0 else k_auto
        print(
            f"  {i:2d} | {status:7s} | {g.group_id:18s} | {cfg.loss_key:14s} | "
            f"{cfg.eca_mode:15s} | {k_eff:2d} | {n_params:9,d} | {cfg.conv_lr:6.0e} | {cfg.effective_eca_lr:6.0e}"
        )
        print(f"     | -> {g.layer_desc}")
        print(f"     | -> stem: {stem}")


def main() -> None:
    args = parse_args()
    args.skip_existing = not args.force

    plan = resolve_plan(args)
    print_plan(plan, args)

    if args.dry_run:
        print("\n[DRY RUN] Exiting without training.")
        return

    t_load = time.perf_counter()
    if args.cache_path is not None and args.cache_path.exists():
        print(f"\nLoading explicit passage cache from {args.cache_path}")
        cache = load_pt(args.cache_path)
    else:
        cache = load_or_build_passage_cache(
            val_mode=args.val_mode,
            val_frac=args.val_frac,
            split_seed=args.split_seed,
            use_cache=not args.no_cache,
        )
    print(f"Loaded passage cache in {time.perf_counter() - t_load:.2f}s")

    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None
    primary_dev = resolve_device(args.device, uses_conv=True)
    if primary_dev.type == "cuda" and not args.no_preload_gpu:
        dev_csrs = preload_device_csrs(cache, primary_dev)

    records = []
    for i, (g, cfg) in enumerate(plan, 1):
        stem = build_run_stem(cfg, args)
        print(
            f"\n>>> ECA Run {i}/{len(plan)} [{g.tier} | {g.group_id}]: "
            f"{g.layer_desc} | loss={cfg.loss_key} | lr={cfg.lr} conv_lr={cfg.conv_lr} eca_lr={cfg.effective_eca_lr}"
        )
        print(f"    run_stem = {stem}")
        records.append(run_experiment(cfg, args, cache, dev_csrs=dev_csrs))

    json_path, csv_path, md_path = write_experiment_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print_final_table(records)
    print("\nSaved Experiment #5 Additive ECA outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
