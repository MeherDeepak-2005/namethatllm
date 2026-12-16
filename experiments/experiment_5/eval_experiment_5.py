"""Standalone Validation & 4-Axis Evaluation Script for Experiment #5.

Evaluates saved Experiment #5 checkpoints (Residual Conv1D + Mean/GeM, plus prior
Signed GeM checkpoints) and optional Experiment #4 survivor baselines on the exact
leak-free prompt_id-grouped split of aggregated_train.csv (68,605 unseen-prompt val
passages + 539 official-val passages).

Evaluation Protocol (strictly inference-time weights only; training-only CosFace head W discarded):
  1. Nearest Train Centroid (z @ U_train.T)
  2. Frozen Simplex ETF M   (z @ M, for etf_dr_cosface checkpoints)
  3. Post-hoc Linear Probe  (models/experiment_5/extension/<stem>_linear_probe.pt, if present)

Axes Evaluated:
  - Overall Passage Classification : Top-1 Acc, Macro-F1, Balanced Acc (Val & Official-Val)
  - Axis A (Obvious Families)      : 6-Way Lab Acc, Gemini Binary Acc, Easy Cross-Lab Cosine
  - Axis B (Within-Family)         : Conditional Within-Family Acc (Claude, Gemini, GLM, GPT), Sibling Cosines
  - Axis C (High-Sim Cross-Lab)    : Claude<->GLM, GPT<->Kimi, GPT<->Qwen Pair Acc & 18-Way Error
  - Axis D (Sample Deficiency)     : Minority-6 vs Majority-6 F1/Acc/Gap, Compactness, Passage Margin
  - Centroid Geometry & Stability  : Val ETF RMS, Train->Val Self-Similarity (Mean, Min, Top-1/18)

Outputs:
  - Console leaderboard (Val & Official-Val)
  - plots/experiment_5/eval_experiment_5_summary.csv
  - plots/experiment_5/eval_experiment_5_summary.json
  - plots/experiment_5/eval_experiment_5_report.md

Examples:
    python experiments/experiment_5/eval_experiment_5.py
    python experiments/experiment_5/eval_experiment_5.py --include-exp4-survivors
    python experiments/experiment_5/eval_experiment_5.py models/experiment_5/cosface_mean_conv_std_k3_adamw_e40_es5_prompt_group_embedder.pt
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    DEFAULT_EVAL_BATCH_SIZE_BAG,
    DEFAULT_EVAL_BATCH_SIZE_CONV,
    EMBED_DIM,
    KAGGLE_SUBMISSION_RESULTS,
    MODELS_DIR,
    PLOTS_DIR,
    SPLIT_SEED,
    VAL_FRAC,
    ResidualConv1DBlock,
    SignedGeMPooling,
    build_conv_block,
    build_pair_masks_np,
    compute_centroids_from_encoded,
    compute_cross_alignment,
    encode_split,
    evaluate_scores_4axis,
    load_or_build_passage_cache,
    load_pt,
    resolve_compute_dtype,
    resolve_device,
    summarize_sim_np,
)

EXP4_SURVIVOR_CKPTS: List[Path] = [
    ROOT_DIR / "models" / "experiment_4" / "cosface_adamw_e5_prompt_group_embedder.pt",
    ROOT_DIR
    / "models"
    / "experiment_4"
    / "etf_dr_cosface_adamw_e40_es5_prompt_group_embedder.pt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone 4-axis validation script for Experiment #5 checkpoints."
    )
    parser.add_argument(
        "checkpoints",
        nargs="*",
        type=Path,
        help="Optional explicit .pt checkpoint path(s). If omitted, evaluates all models/experiment_5/*_embedder.pt.",
    )
    parser.add_argument(
        "--include-exp4-survivors",
        action="store_true",
        help="Also evaluate Experiment #4 retained survivor checkpoints (cosface, etf_dr_cosface) side by side.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Directory scanned when no explicit checkpoints are passed (default: {MODELS_DIR}).",
    )
    parser.add_argument(
        "--out-plots-dir",
        type=Path,
        default=PLOTS_DIR,
        help=f"Output directory for eval CSV/JSON/MD reports (default: {PLOTS_DIR}).",
    )
    parser.add_argument(
        "--report-prefix",
        type=str,
        default="eval_experiment_5",
        help="Filename prefix for saved evaluation reports (default: eval_experiment_5).",
    )
    parser.add_argument(
        "--val-mode",
        type=str.lower,
        choices=["prompt_group", "official"],
        default="prompt_group",
    )
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Evaluation batch size (0=auto: 512 for Conv1D, 8192 for no-Conv1D).",
    )
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--dtype",
        type=str.lower,
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Rebuild passage cache instead of reusing cached tensors.",
    )
    return parser.parse_args()


def _reconstruct_checkpoint_modules(
    ckpt: Dict[str, Any],
    active_token_ids: torch.Tensor,
    device: torch.device,
) -> Tuple[
    torch.Tensor,
    Optional[ResidualConv1DBlock],
    str,
    Optional[SignedGeMPooling],
    str,
    int,
]:
    full_w = ckpt["state_dict"]["weight"].detach().cpu().float()
    active_w = full_w[active_token_ids].to(device)
    embed_dim = int(ckpt.get("embed_dim", active_w.size(1)))

    conv_cfg = ckpt.get("conv1d_config")
    conv_state = ckpt.get("conv1d_state_dict")
    conv_block: Optional[ResidualConv1DBlock] = None
    conv_name = "none"
    conv_params = 0
    if conv_cfg is not None and conv_state is not None:
        conv_name = str(conv_cfg["conv_type"])
        eca_mode = str(conv_cfg.get("eca_mode", "none"))
        eca_k = int(conv_cfg.get("eca_kernel_size", 0))
        conv_block = build_conv_block(
            conv_name,
            embed_dim=embed_dim,
            eca_mode=eca_mode,
            eca_kernel_size=eca_k,
        )
        assert conv_block is not None
        conv_block.load_state_dict(conv_state)
        conv_block = conv_block.to(device).eval()
        conv_params = conv_block.num_parameters()
        if eca_mode != "none":
            conv_name = f"{conv_name}+eca({eca_mode},k={conv_block.eca.kernel_size})"

    pooling = str(ckpt.get("pooling", "mean"))
    gem_pool: Optional[SignedGeMPooling] = None
    if pooling == "signed_gem" or ckpt.get("gem_state_dict") is not None:
        pooling = "signed_gem"
        g_cfg = ckpt.get("gem_config") or {}
        gem_pool = SignedGeMPooling(
            init_p=float(g_cfg.get("init_p", 3.0)),
            p_min=float(g_cfg.get("p_min", 1.0)),
            p_max=float(g_cfg.get("p_max", 10.0)),
            eps_pow=float(g_cfg.get("eps_pow", 1e-6)),
            eps_root=float(g_cfg.get("eps_root", 1e-3)),
        )
        if ckpt.get("gem_state_dict") is not None:
            gem_pool.load_state_dict(ckpt["gem_state_dict"])
        gem_pool = gem_pool.to(device).eval()

    return active_w, conv_block, pooling, gem_pool, conv_name, conv_params


def evaluate_checkpoint(
    ckpt_path: Path,
    cache: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ckpt = load_pt(ckpt_path)

    models: List[str] = cache["models"]
    n_classes = len(models)
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    split_stats: Dict[str, Any] = cache["split_stats"]
    model_to_idx = {m: i for i, m in enumerate(models)}
    pair_masks_np = build_pair_masks_np(models)

    tr_counts = split_stats["per_model_train_rows"]
    sorted_by_cnt = sorted(range(n_classes), key=lambda i: tr_counts[models[i]])
    minority_idxs = sorted_by_cnt[:6]
    majority_idxs = sorted_by_cnt[-6:]

    uses_conv = ckpt.get("conv1d_state_dict") is not None
    device = resolve_device(args.device, uses_conv=uses_conv)
    compute_dtype = resolve_compute_dtype(args.dtype, device)
    eval_bs = (
        args.eval_batch_size
        if args.eval_batch_size > 0
        else (DEFAULT_EVAL_BATCH_SIZE_CONV if uses_conv else DEFAULT_EVAL_BATCH_SIZE_BAG)
    )

    active_w, conv_block, pooling, gem_pool, conv_name, conv_params = (
        _reconstruct_checkpoint_modules(ckpt, active_token_ids, device)
    )

    train_csr = cache["train_csr"]
    val_csr = cache["val_csr"]
    official_val_csr = cache.get("official_val_csr")

    z_tr, y_tr = encode_split(
        active_w, conv_block, pooling, gem_pool, train_csr, eval_bs, compute_dtype
    )
    z_va, y_va = encode_split(
        active_w, conv_block, pooling, gem_pool, val_csr, eval_bs, compute_dtype
    )
    y_va_np = y_va.numpy()

    z_off: Optional[torch.Tensor] = None
    y_off_np: Optional[np.ndarray] = None
    if official_val_csr is not None:
        z_off, y_off = encode_split(
            active_w, conv_block, pooling, gem_pool, official_val_csr, eval_bs, compute_dtype
        )
        y_off_np = y_off.numpy()

    tr_cent = compute_centroids_from_encoded(z_tr, y_tr, n_classes)
    va_cent = compute_centroids_from_encoded(z_va, y_va, n_classes)
    va_sim = (va_cent @ va_cent.T).numpy()
    va_sim_summary = summarize_sim_np(va_sim, pair_masks_np, model_to_idx)
    _, align = compute_cross_alignment(tr_cent, va_cent, models)
    minority6_align = float(
        np.mean([align["self_sim_by_model"][models[i]] for i in minority_idxs])
    )

    # 1. Nearest Train Centroid
    val_cent = evaluate_scores_4axis(
        (z_va @ tr_cent.T).numpy(), y_va_np, models, minority_idxs, majority_idxs
    )
    off_cent = (
        evaluate_scores_4axis(
            (z_off @ tr_cent.T).numpy(), y_off_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None
        else None
    )

    # 2. Frozen Simplex ETF M (if present)
    etf_M = ckpt.get("etf_matrix")
    val_etf: Optional[Dict[str, Any]] = None
    off_etf: Optional[Dict[str, Any]] = None
    if etf_M is not None:
        etf_M_f = etf_M.detach().cpu().float()
        val_etf = evaluate_scores_4axis(
            (z_va @ etf_M_f).numpy(), y_va_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None:
            off_etf = evaluate_scores_4axis(
                (z_off @ etf_M_f).numpy(), y_off_np, models, minority_idxs, majority_idxs
            )

    # 3. Matching post-hoc linear probe (if present in sibling extension/ folder)
    run_stem = ckpt_path.name.replace("_embedder.pt", "")
    probe_path = ckpt_path.parent / "extension" / f"{run_stem}_linear_probe.pt"
    val_probe: Optional[Dict[str, Any]] = None
    off_probe: Optional[Dict[str, Any]] = None
    probe_best_epoch: Optional[int] = None
    if probe_path.exists():
        p_ckpt = load_pt(probe_path)
        head = nn.Linear(z_va.size(1), n_classes)
        head.load_state_dict(p_ckpt["linear_state_dict"])
        head.eval()
        probe_best_epoch = p_ckpt.get("best_epoch")
        with torch.no_grad():
            val_probe = evaluate_scores_4axis(
                head(z_va).numpy(), y_va_np, models, minority_idxs, majority_idxs
            )
            if z_off is not None and y_off_np is not None:
                off_probe = evaluate_scores_4axis(
                    head(z_off).numpy(), y_off_np, models, minority_idxs, majority_idxs
                )

    eval_sec = time.perf_counter() - t0
    del active_w, conv_block, gem_pool, z_tr, y_tr, z_va, y_va, z_off
    gc.collect()

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(ROOT_DIR))
        except ValueError:
            return str(p)

    loss_key = str(ckpt.get("loss_key", ckpt.get("loss_name", "unknown")))
    exp_name = str(ckpt.get("experiment", "experiment_4" if "experiment_4" in str(ckpt_path) else "experiment_5"))
    opt_params = ckpt.get("optimizer_params") or {}
    gem_p = float(ckpt["gem_p"]) if ckpt.get("gem_p") is not None else None

    print(
        f"  [EVAL {eval_sec:5.1f}s] {run_stem:50s} | "
        f"Val F1={val_cent['macro_f1']*100:5.2f}% Bal={val_cent['balanced_acc']*100:5.2f}% Top1={val_cent['top1_acc']*100:5.2f}% | "
        + (
            f"Off F1={off_cent['macro_f1']*100:5.2f}% Bal={off_cent['balanced_acc']*100:5.2f}%"
            if off_cent
            else "Off=N/A"
        )
    )

    return {
        "run_stem": run_stem,
        "checkpoint": _rel(ckpt_path),
        "experiment": exp_name,
        "loss_key": loss_key,
        "conv_config": conv_name,
        "conv_num_params": conv_params,
        "pooling": pooling,
        "gem_p": gem_p,
        "best_epoch": ckpt.get("best_epoch", ckpt.get("epochs")),
        "epochs_ran": ckpt.get("epochs_ran", ckpt.get("epochs")),
        "lr": opt_params.get("lr"),
        "conv_lr": opt_params.get("conv_lr"),
        "weight_decay": opt_params.get("weight_decay"),
        "train_time_sec": ckpt.get("train_time_sec"),
        "eval_time_sec": eval_sec,
        "val_sim_summary": va_sim_summary,
        "train_val_align": align,
        "minority6_align": minority6_align,
        "eval_centroid_val": val_cent,
        "eval_centroid_official_val": off_cent,
        "eval_etf_val": val_etf,
        "eval_etf_official_val": off_etf,
        "eval_linear_probe_val": val_probe,
        "eval_linear_probe_official_val": off_probe,
        "linear_probe_best_epoch": probe_best_epoch,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if val is not None else "—"


def write_eval_reports(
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
                "experiment": r["experiment"],
                "loss_key": r["loss_key"],
                "conv_config": r["conv_config"],
                "conv_num_params": r["conv_num_params"],
                "pooling": r["pooling"],
                "gem_p": r["gem_p"],
                "best_epoch": r["best_epoch"],
                "epochs_ran": r["epochs_ran"],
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
                "val_nonsib_mean": va_s["nonsib_mean"],
                "align_mean": al["self_sim_mean"],
                "align_min": al["self_sim_min"],
                "align_top1_hits": al["top1_hits"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    lines: List[str] = [
        "# Experiment #5 Standalone Validation Report",
        "",
        "- **Validation Split**: `aggregated_train.csv`, `val_mode=prompt_group` (`68,605` unseen-prompt val passages + `539` official-val passages, `0` shared prompts).",
        "- **Evaluation Protocol**: Inference-time embedder + Conv1D (if present) + pooling weights only; training-only CosFace head `W` discarded.",
        "",
        "## 1. Overall Leaderboard (Ranked by Nearest-Centroid Val Balanced Accuracy)",
        "",
        "| Rank | Run Stem | Exp | Loss | Conv1D | Pool | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val F1 | Off-Val Bal | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Val ETF RMS | Align (Min) |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(sorted_recs, 1):
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        pool_str = f"gem({r['gem_p']:.2f})" if r["gem_p"] is not None else r["pooling"]
        lines.append(
            f"| {rank} | `{r['run_stem']}` | {r['experiment']} | `{r['loss_key']}` | "
            f"`{r['conv_config']}` | {pool_str} | {r['best_epoch']}/{r['epochs_ran']} | "
            f"{_fmt_pct(c_va['top1_acc'])} | {_fmt_pct(c_va['macro_f1'])} | "
            f"**{_fmt_pct(c_va['balanced_acc'])}** | {_fmt_pct(c_off.get('macro_f1'))} | "
            f"{_fmt_pct(c_off.get('balanced_acc'))} | {_fmt_pct(c_va['lab6_acc'])} | "
            f"{_fmt_pct(c_va['high_sim_pair_acc'])} | {_fmt_pct(c_va['within_fam_acc'])} | "
            f"{_fmt_pct(c_va['minority6_f1'])} | {va_s['etf_rms']:.4f} | "
            f"{al['self_sim_mean']:+.3f} ({al['self_sim_min']:+.3f}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Scoring Head Comparison (Centroid vs Frozen ETF M vs Post-Hoc Linear Probe)",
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

    lines.extend(
        [
            "",
            "## 3. Axis-by-Axis Breakdown (Nearest Train Centroid)",
            "",
            "### A. Within-Family Separation",
            "| Run Stem | All Sib Cos | Within-Fam | Claude | Gemini | GLM | GPT |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sorted_recs:
        c_va = r["eval_centroid_val"]
        va_s = r["val_sim_summary"]
        lines.append(
            f"| `{r['run_stem']}` | {va_s['sib_mean']:+.3f} | {_fmt_pct(c_va['within_fam_acc'])} | "
            f"{_fmt_pct(c_va['within_claude_acc'])} | {_fmt_pct(c_va['within_gemini_acc'])} | "
            f"{_fmt_pct(c_va['within_glm_acc'])} | {_fmt_pct(c_va['within_gpt_acc'])} |"
        )

    lines.extend(
        [
            "",
            "### B. High-Sim Cross-Lab Differentiation & Sample Deficiency",
            "| Run Stem | High-Sim Avg | C/GLM Acc (18w Err) | G/K Acc (18w Err) | G/Q Acc (18w Err) | Min-6 F1 | Maj-6 F1 | Maj-Min Gap | Compactness | Margin |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in sorted_recs:
        c_va = r["eval_centroid_val"]
        lines.append(
            f"| `{r['run_stem']}` | {_fmt_pct(c_va['high_sim_pair_acc'])} | "
            f"{_fmt_pct(c_va['claude_glm_pair_acc'])} ({_fmt_pct(c_va['claude_glm_18way_err'])}) | "
            f"{_fmt_pct(c_va['gpt_kimi_pair_acc'])} ({_fmt_pct(c_va['gpt_kimi_18way_err'])}) | "
            f"{_fmt_pct(c_va['gpt_qwen_pair_acc'])} ({_fmt_pct(c_va['gpt_qwen_18way_err'])}) | "
            f"{_fmt_pct(c_va['minority6_f1'])} | {_fmt_pct(c_va['majority6_f1'])} | "
            f"{c_va['maj_min_f1_gap']*100:+.2f}pp | {c_va['compactness']:+.3f} | {c_va['passage_margin']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Kaggle Public Leaderboard Reference (CV-LB Correlation Suite)",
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
            "- **Full Val Bal-Acc vs Public LB (5 submissions)**: Pearson `r = 0.9989` (`R² = 0.9977`), Spearman `ρ = 0.90`, `LB = 0.79 * CV + 0.073`.",
            "- **Official-Val Bal-Acc vs Public LB (5 submissions)**: Pearson `r = 0.9910` (`R² = 0.9821`), Spearman `ρ = 0.90`, `LB = 0.81 * CV + 0.054`.",
        ]
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, csv_path, md_path


def main() -> None:
    args = parse_args()

    ckpt_paths: List[Path] = []
    if args.checkpoints:
        for p in args.checkpoints:
            if not p.exists():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            ckpt_paths.append(p)
    else:
        if args.models_dir.exists():
            ckpt_paths.extend(sorted(args.models_dir.glob("*_embedder.pt")))

    if args.include_exp4_survivors:
        for p in EXP4_SURVIVOR_CKPTS:
            if p.exists() and p not in ckpt_paths:
                ckpt_paths.append(p)

    if not ckpt_paths:
        print(f"No *_embedder.pt checkpoints found in {args.models_dir}.")
        return

    cache = load_or_build_passage_cache(
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
    )

    print(f"\nEvaluating {len(ckpt_paths)} checkpoint(s) on '{args.val_mode}' split:")
    records: List[Dict[str, Any]] = []
    for p in ckpt_paths:
        records.append(evaluate_checkpoint(p, cache, args))

    json_path, csv_path, md_path = write_eval_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print("\nSaved standalone Experiment #5 evaluation outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
