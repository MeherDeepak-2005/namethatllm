"""Experiment #5 Extension Runner: Sequential Carry-Forward + Untested Conv1D Sweep.

Loads the leak-free prompt_group passage cache once and sequentially executes all
carry-forward and untested Experiment #5 Residual Conv1D + Mean Pooling configurations
across both retained losses (cosface and etf_dr_cosface), writing a single unified
leaderboard and CSV/JSON/Markdown report.

Configurations (12 runs total = 6 architecture/LR groups x 2 retained losses):
  1. carry_forward       : Conv1d(768, 768, k=3, groups=768) [dw_k3, 3,072 params]
                           lr=1e-2, conv_lr=1e-2  (already trained -> reused by default)
  2. dw_k5               : Conv1d(768, 768, k=5, groups=768) [dw_k5, 4,608 params]
                           lr=1e-2, conv_lr=1e-2
  3. bn_k3_r128          : Conv1d(768->128, k=3) -> GELU -> Conv1d(128->768, k=1) [394,112 params]
                           lr=1e-2, conv_lr=1e-3
  4. std_k3_lowlr        : Conv1d(768, 768, k=3, groups=1) [std_k3, 1,770,240 params]
                           lr=1e-2, conv_lr=5e-4
  5. std_k5_lowlr        : Conv1d(768, 768, k=5, groups=1) [std_k5, 2,949,888 params]
                           lr=1e-2, conv_lr=5e-4
  6. multiscale_k235_lowlr: Parallel k=2,3,5 (256 ch each) -> concat -> 1x1 Conv1d [2,557,440 params]
                           lr=1e-2, conv_lr=5e-4

All runs share Experiment #4 survivor hyperparameters:
  AdamW(betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2), effective batch_size=2048,
  grad_clip=1.0, max_epochs=40, early_stop patience=5 on val_passage_macro_f1,
  cosface_scale=20.0, cosface_margin=0.2, etf_dr_weight=5.0, seed=42, split_seed=42.

Examples:
    # Preview all 12 runs and check which checkpoints already exist
    python experiments/experiment_5/extension_experiments.py --dry-run

    # Run all carry-forward + untested experiments sequentially (reusing existing checkpoints)
    python experiments/experiment_5/extension_experiments.py

    # Run only specific groups (e.g., fastest untested first: dw_k5 + bn_k3_r128)
    python experiments/experiment_5/extension_experiments.py --groups carry_forward dw_k5 bn_k3_r128

    # Run only cosface across all groups
    python experiments/experiment_5/extension_experiments.py --losses cosface
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_5 import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_COSFACE_MARGIN,
    DEFAULT_COSFACE_SCALE,
    DEFAULT_EPOCHS,
    DEFAULT_ETF_DR_WEIGHT,
    DEFAULT_EVAL_MAX_TOKENS,
    DEFAULT_GEM_P_LR,
    DEFAULT_GRAD_CLIP,
    DEFAULT_INIT_P,
    DEFAULT_LR,
    DEFAULT_MAX_TOKENS_PER_MICROBATCH,
    DEFAULT_MICRO_BATCH_SIZE,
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
    RunConfig,
    build_conv_block,
    build_run_stem,
    load_or_build_passage_cache,
    print_final_table,
    run_experiment,
    write_experiment_reports,
)


@dataclass(frozen=True)
class ExtensionGroup:
    group_id: str
    category: str  # "carry_forward" or "untested"
    conv_config: str
    layer_desc: str
    lr: float
    conv_lr: float
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    cosface_scale: float = DEFAULT_COSFACE_SCALE
    cosface_margin: float = DEFAULT_COSFACE_MARGIN
    etf_dr_weight: float = DEFAULT_ETF_DR_WEIGHT
    pooling: str = "mean"


EXTENSION_GROUPS: List[ExtensionGroup] = [
    ExtensionGroup(
        group_id="carry_forward",
        category="carry_forward",
        conv_config="dw_k3",
        layer_desc="Conv1d(768, 768, k=3, pad=1, groups=768)",
        lr=1e-2,
        conv_lr=1e-2,
    ),
    ExtensionGroup(
        group_id="dw_k5",
        category="untested",
        conv_config="dw_k5",
        layer_desc="Conv1d(768, 768, k=5, pad=2, groups=768)",
        lr=1e-2,
        conv_lr=1e-2,
    ),
    ExtensionGroup(
        group_id="bn_k3_r128",
        category="untested",
        conv_config="bn_k3_r128",
        layer_desc="Conv1d(768->128, k=3) -> GELU -> Conv1d(128->768, k=1)",
        lr=1e-2,
        conv_lr=1e-3,
    ),
    ExtensionGroup(
        group_id="std_k3_lowlr",
        category="untested",
        conv_config="std_k3",
        layer_desc="Conv1d(768, 768, k=3, pad=1, groups=1)",
        lr=1e-2,
        conv_lr=5e-4,
    ),
    ExtensionGroup(
        group_id="std_k5_lowlr",
        category="untested",
        conv_config="std_k5",
        layer_desc="Conv1d(768, 768, k=5, pad=2, groups=1)",
        lr=1e-2,
        conv_lr=5e-4,
    ),
    ExtensionGroup(
        group_id="multiscale_k235_lowlr",
        category="untested",
        conv_config="multiscale_k235",
        layer_desc="Parallel Conv1d(768->256, k=2,3,5) -> concat -> Conv1d(768->768, k=1)",
        lr=1e-2,
        conv_lr=5e-4,
    ),
]

GROUP_MAP: Dict[str, ExtensionGroup] = {g.group_id: g for g in EXTENSION_GROUPS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run all Experiment #5 carry-forward + untested Conv1D configurations "
            "sequentially across cosface and etf_dr_cosface."
        )
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=[g.group_id for g in EXTENSION_GROUPS] + ["all", "untested"],
        default=["all"],
        help=(
            "Which extension groups to run sequentially (default: all = carry_forward + all 5 untested; "
            "'untested' runs only the 5 untested groups)."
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
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Max epochs per run (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=f"Early stopping patience (default: {DEFAULT_PATIENCE}).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=DEFAULT_MIN_DELTA,
    )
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
    parser.add_argument(
        "--mps-cache-limit-gb", type=float, default=DEFAULT_MPS_CACHE_LIMIT_GB
    )
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument(
        "--dtype", type=str.lower, choices=["fp32", "fp16", "bf16"], default="fp32"
    )
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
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
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument(
        "--report-prefix",
        type=str,
        default="experiment_5_extension",
        help="Prefix for combined JSON/CSV/MD reports (default: experiment_5_extension).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if a checkpoint already exists (default reuses existing checkpoints).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact sequential run plan and checkpoint status without training.",
    )
    parser.add_argument("--show", action="store_true")
    # Compatibility fields expected by experiment_5.run_experiment
    parser.set_defaults(
        gem_p_lr=DEFAULT_GEM_P_LR,
        init_p=DEFAULT_INIT_P,
        p_min=DEFAULT_P_MIN,
        p_max=DEFAULT_P_MAX,
    )
    return parser.parse_args()


def resolve_plan(args: argparse.Namespace) -> List[Tuple[ExtensionGroup, RunConfig]]:
    selected_groups: List[ExtensionGroup] = []
    for g_name in args.groups:
        if g_name == "all":
            for g in EXTENSION_GROUPS:
                if g not in selected_groups:
                    selected_groups.append(g)
        elif g_name == "untested":
            for g in EXTENSION_GROUPS:
                if g.category == "untested" and g not in selected_groups:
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

    plan: List[Tuple[ExtensionGroup, RunConfig]] = []
    for g in selected_groups:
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
            )
            plan.append((g, cfg))
    return plan


def print_plan(plan: List[Tuple[ExtensionGroup, RunConfig]], args: argparse.Namespace) -> None:
    print(f"\nExperiment #5 Extension Sequential Plan ({len(plan)} run(s)):")
    header = (
        f"  {'#':>2s} | {'Status':9s} | {'Group':21s} | {'Loss':14s} | "
        f"{'ConvParams':>10s} | {'EmbLR':>6s} | {'ConvLR':>6s} | Layer & Run Stem"
    )
    print(header)
    print("  " + "-" * (len(header) + 40))
    for i, (g, cfg) in enumerate(plan, 1):
        stem = build_run_stem(cfg, args)
        ckpt_path = args.out_dir / f"{stem}_embedder.pt"
        exists = ckpt_path.exists()
        status = "REUSE" if (exists and not args.force) else ("RETRAIN" if exists else "TRAIN")
        blk = build_conv_block(cfg.conv_config, EMBED_DIM)
        n_params = blk.num_parameters() if blk is not None else 0
        print(
            f"  {i:2d} | {status:9s} | {g.group_id:21s} | {cfg.loss_key:14s} | "
            f"{n_params:10,d} | {cfg.lr:6.0e} | {cfg.conv_lr:6.0e} | {g.layer_desc}"
        )
        print(f"     | {'':9s} | {'':21s} | {'':14s} | {'':10s} | {'':6s} | {'':6s} | -> {stem}")


def main() -> None:
    args = parse_args()
    args.skip_existing = not args.force

    plan = resolve_plan(args)
    print_plan(plan, args)

    if args.dry_run:
        print("\n[DRY RUN] Exiting without training.")
        return

    cache = load_or_build_passage_cache(
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
    )

    records = []
    for i, (g, cfg) in enumerate(plan, 1):
        stem = build_run_stem(cfg, args)
        print(
            f"\n>>> Extension Run {i}/{len(plan)} [{g.category} | {g.group_id}]: "
            f"{g.layer_desc} | loss={cfg.loss_key} | lr={cfg.lr} conv_lr={cfg.conv_lr}"
        )
        print(f"    run_stem = {stem}")
        records.append(run_experiment(cfg, args, cache))

    json_path, csv_path, md_path = write_experiment_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print_final_table(records)
    print("\nSaved Experiment #5 Extension outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
