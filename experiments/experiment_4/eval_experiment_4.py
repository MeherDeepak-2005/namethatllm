"""Comprehensive Evaluation & Implementation-Aware Comparison for Experiment #4.

Evaluates all saved .pt checkpoints in models/experiment_4/ (and optional
baselines from models/experiment_1/ and models/experiment_3/) strictly using
their single nn.Embedding weights (no training-only heads used at eval time)
on the exact leak-free prompt_group split of aggregated_train.csv.

Measures 4 core axes requested for LLM fingerprinting:
  1. Obvious Families Apart        : Easy cross-lab separation (Gemini vs non-Gemini,
                                     Claude vs GPT, easy cross-lab pairs, 6-way lab acc).
  2. Within-Family Separation      : Hard sibling pairs (Claude, Gemini, Gemini-Flash trio,
                                     GLM, GPT, GPT-5.6 trio) + conditional within-family acc.
  3. High-Sim Cross-Lab Diff       : Historically fused cross-lab pairs from Experiment #1-#3
                                     (Claude vs GLM, GPT vs Kimi, GPT vs Qwen, Kimi vs Qwen)
                                     + cross-lab confusion rate on single passages.
  4. Single-Text Generalization &  : Nearest-train-centroid accuracy & macro-F1 on all 68,605
     Sample-Deficiency Robustness    unseen-prompt val rows + 539 official val rows, plus
                                     Minority-6 vs Majority-6 gap (testing ETF's thesis).

Explicitly accounts for implementation differences across:
  - Paradigm  : centroid (1 full-batch step/epoch) vs per_text (mini-batch passages)
  - Structure : pairwise vs frozen Simplex ETF buffer vs training-only prototype head
  - Optimizer : adam vs adamw vs muon

Outputs:
  - Console leaderboards + strengths/weaknesses analysis
  - plots/experiment_4/eval_summary.csv
  - plots/experiment_4/eval_report.md
  - plots/experiment_4/eval_heatmaps_grid.png
  - plots/experiment_4/eval_scorecard.png

Examples:
    python experiments/experiment_4/eval_experiment_4.py
    python experiments/experiment_4/eval_experiment_4.py --include-baselines
    python experiments/experiment_4/eval_experiment_4.py models/experiment_4/etf_dr_adamw_e5_prompt_group_embedder.pt
"""

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
EXP4_MODELS_DIR = ROOT_DIR / "models" / "experiment_4"
EXP4_CACHE_DIR = EXP4_MODELS_DIR / ".cache"
EXP4_PLOTS_DIR = ROOT_DIR / "plots" / "experiment_4"
UNTRAINED_CKPT = ROOT_DIR / "models" / "experiment_1" / "untrained_embedder.pt"
EXP3_MODELS_DIR = ROOT_DIR / "models" / "experiment_3"

MULTI_MODEL_FAMILIES = ("claude", "gemini", "glm", "gpt")
GEMINI_FLASH_TRIO = {"gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"}
GPT56_TRIO = {"gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"}
GPT_CORE = {"gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"}

IMPLEMENTATION_NOTES: Dict[str, Dict[str, str]] = {
    "untrained": {
        "paradigm": "baseline",
        "mechanism": "Random init nn.Embedding (0 steps); pure token-frequency geometry.",
        "extra_params": "None",
    },
    "centroid_sum": {
        "paradigm": "centroid",
        "mechanism": "Full-batch sum of centroid cosines (||sum u_i||^2 / K); 1 step/epoch.",
        "extra_params": "None",
    },
    "centroid_etf_sq": {
        "paradigm": "centroid",
        "mechanism": "Full-batch MSE of off-diagonal centroid cosines to Simplex ETF (-1/17); 1 step/epoch.",
        "extra_params": "None",
    },
    "centroid_logsumexp": {
        "paradigm": "centroid",
        "mechanism": "Full-batch temperature-scaled LogSumExp repulsion over centroid pairs; 1 step/epoch.",
        "extra_params": "None",
    },
    "etf_dr": {
        "paradigm": "per_text",
        "mechanism": "Mini-batch Dot-Regression onto frozen QR Simplex ETF vertices (BirdCLEF / Yang et al. 2022).",
        "extra_params": "Frozen (768x18) ETF buffer (0 learnable head params)",
    },
    "etf_cosface": {
        "paradigm": "per_text",
        "mechanism": "Mini-batch Large-Margin Cosine CE directly on frozen QR Simplex ETF vertices.",
        "extra_params": "Frozen (768x18) ETF buffer (0 learnable head params)",
    },
    "etf_dr_cosface": {
        "paradigm": "per_text",
        "mechanism": "Mini-batch Frozen-ETF CosFace margin CE + ETF Dot-Regression pull.",
        "extra_params": "Frozen (768x18) ETF buffer (0 learnable head params)",
    },
    "supcon": {
        "paradigm": "per_text",
        "mechanism": "Mini-batch Supervised Contrastive with prompt_id-grouped hard-negative batching.",
        "extra_params": "None",
    },
    "cosface": {
        "paradigm": "per_text",
        "mechanism": "Mini-batch Large-Margin Cosine CE with learnable prototypes (discarded at eval).",
        "extra_params": "Training-only (18x768) prototype matrix W (not used at eval)",
    },
    "fisher": {
        "paradigm": "per_text",
        "mechanism": "Mini-batch Fisher Discriminant: within-class passage compactness + between-class ETF MSE.",
        "extra_params": "None",
    },
}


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate and compare Experiment #4 loss functions & optimizers."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        type=Path,
        help="Optional checkpoint files or directories (default: models/experiment_4).",
    )
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Also include models/experiment_1/untrained_embedder.pt (if present).",
    )
    parser.add_argument(
        "--include-exp3",
        action="store_true",
        help="Also include models/experiment_3/*.pt checkpoints for cross-experiment comparison.",
    )
    parser.add_argument(
        "--val-mode",
        type=str.lower,
        choices=["prompt_group", "official"],
        default="prompt_group",
        help="Split cache mode to evaluate on (default: prompt_group).",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.2,
        help="Split cache val_frac (default: 0.2).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Split cache seed (default: 42).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXP4_PLOTS_DIR,
        help=f"Output directory for CSV, Markdown report, and plots (default: {EXP4_PLOTS_DIR}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Batch size for passage-level CPU evaluation (default: 4096).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively after saving PNGs.",
    )
    return parser.parse_args()


def load_pt(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def discover_checkpoints(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = []
    if args.include_baselines and UNTRAINED_CKPT.exists():
        paths.append(UNTRAINED_CKPT)
    if args.include_exp3 and EXP3_MODELS_DIR.exists():
        paths.extend(
            sorted(p for p in EXP3_MODELS_DIR.glob("*.pt") if ".cache" not in p.parts)
        )

    targets = args.targets if args.targets else [EXP4_MODELS_DIR]
    for t in targets:
        resolved = t if t.is_absolute() else (ROOT_DIR / t)
        if not resolved.exists():
            resolved = t
        if resolved.is_dir():
            paths.extend(
                sorted(p for p in resolved.rglob("*.pt") if ".cache" not in p.parts)
            )
        elif resolved.is_file() and resolved.suffix == ".pt":
            paths.append(resolved)
        else:
            raise FileNotFoundError(f"Checkpoint not found: {t}")

    seen = set()
    unique: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def build_detailed_pair_masks(models: List[str]) -> Dict[str, np.ndarray]:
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

    # High-similarity cross-lab confuser pairs (from experiments.md & Exp #1-#3)
    claude_vs_glm = mask_fn(
        lambda i, j, a, b, fa, fb: {fa, fb} == {"claude", "glm"}
    )
    gpt_vs_kimi = mask_fn(
        lambda i, j, a, b, fa, fb: (a in GPT_CORE and fb == "kimi")
        or (b in GPT_CORE and fa == "kimi")
    )
    gpt_vs_qwen = mask_fn(
        lambda i, j, a, b, fa, fb: (a in GPT_CORE and fb == "qwen")
        or (b in GPT_CORE and fa == "qwen")
    )
    kimi_vs_qwen = mask_fn(
        lambda i, j, a, b, fa, fb: {fa, fb} == {"kimi", "qwen"}
    )
    high_sim_cross = claude_vs_glm | gpt_vs_kimi | gpt_vs_qwen | kimi_vs_qwen

    # Obvious families apart (easy cross-lab pairs)
    gemini_vs_other = mask_fn(
        lambda i, j, a, b, fa, fb: (fa == "gemini") != (fb == "gemini")
    )
    claude_vs_gpt = mask_fn(
        lambda i, j, a, b, fa, fb: {fa, fb} == {"claude", "gpt"}
    )
    easy_cross = all_cross & (~high_sim_cross)

    # Detailed within-family sibling subsets
    claude_sib = mask_fn(lambda i, j, a, b, fa, fb: fa == "claude" and fb == "claude")
    gemini_sib = mask_fn(lambda i, j, a, b, fa, fb: fa == "gemini" and fb == "gemini")
    gemini_flash_sib = mask_fn(
        lambda i, j, a, b, fa, fb: a in GEMINI_FLASH_TRIO and b in GEMINI_FLASH_TRIO
    )
    glm_sib = mask_fn(lambda i, j, a, b, fa, fb: fa == "glm" and fb == "glm")
    gpt_sib = mask_fn(lambda i, j, a, b, fa, fb: fa == "gpt" and fb == "gpt")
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
        "claude_sib": claude_sib,
        "gemini_sib": gemini_sib,
        "gemini_flash_sib": gemini_flash_sib,
        "glm_sib": glm_sib,
        "gpt_sib": gpt_sib,
        "gpt56_sib": gpt56_sib,
    }


def slice_csr_batch_cpu(
    flat_ids: np.ndarray,
    offsets: np.ndarray,
    labels: np.ndarray,
    start: int,
    end: int,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    s0 = int(offsets[start])
    e1 = int(offsets[end])
    batch_ids = torch.from_numpy(flat_ids[s0:e1].astype(np.int64))
    batch_off = torch.from_numpy((offsets[start:end] - s0).astype(np.int64))
    batch_y = labels[start:end]
    return batch_ids, batch_off, batch_y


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


@torch.no_grad()
def evaluate_passages(
    active_weight: torch.Tensor,
    train_centroids: torch.Tensor,
    csr: Dict[str, torch.Tensor],
    models: List[str],
    minority_idxs: List[int],
    majority_idxs: List[int],
    batch_size: int,
) -> Dict[str, float]:
    flat_ids = csr["flat_ids"].numpy()
    offsets = csr["offsets"].numpy()
    labels_np = csr["labels"].numpy()
    n = len(labels_np)
    K = len(models)

    fams = [family_of(m) for m in models]
    unique_fams = sorted(set(fams))
    fam_to_id = {f: i for i, f in enumerate(unique_fams)}
    model_fam_ids = np.array([fam_to_id[f] for f in fams], dtype=np.int64)

    # Precompute family index masks for within-family conditional classification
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

    cm = np.zeros((K, K), dtype=np.int64)
    compact_sum = 0.0
    margin_sum = 0.0

    within_hits = {fam: 0 for fam in MULTI_MODEL_FAMILIES}
    within_totals = {fam: 0 for fam in MULTI_MODEL_FAMILIES}

    # Direct pairwise discrimination on high-sim cross-lab confuser pairs
    pair_correct = {"claude_glm": 0, "gpt_kimi": 0, "gpt_qwen": 0}
    pair_total = {"claude_glm": 0, "gpt_kimi": 0, "gpt_qwen": 0}

    c_T = train_centroids.T.contiguous()  # (D, K)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_ids, b_off, b_y = slice_csr_batch_cpu(flat_ids, offsets, labels_np, start, end)
        h = F.embedding_bag(b_ids, active_weight, b_off, mode="mean")
        z = F.normalize(h, p=2, dim=1)
        sims = (z @ c_T).numpy()  # (B, K)

        preds = sims.argmax(axis=1)
        np.add.at(cm, (b_y, preds), 1)

        row_ar = np.arange(len(b_y))
        true_sims = sims[row_ar, b_y]
        compact_sum += float(true_sims.sum())

        masked = sims.copy()
        masked[row_ar, b_y] = -1e9
        hardest_neg = masked.max(axis=1)
        margin_sum += float((true_sims - hardest_neg).sum())

        # Within-family conditional accuracy (given true family, pick exact model)
        for fam, members in fam_member_idxs.items():
            in_fam = np.isin(b_y, members)
            if not np.any(in_fam):
                continue
            sub_y = b_y[in_fam]
            sub_sims = sims[in_fam][:, members]
            sub_preds = members[sub_sims.argmax(axis=1)]
            within_hits[fam] += int((sub_preds == sub_y).sum())
            within_totals[fam] += int(len(sub_y))

        # High-sim cross-lab binary discrimination (e.g., among Claude+GLM models, did it pick right lab?)
        cg_members = np.array(sorted(claude_idx_set | glm_idx_set), dtype=np.int64)
        in_cg = np.isin(b_y, cg_members)
        if np.any(in_cg):
            sub_y = b_y[in_cg]
            sub_pred = cg_members[sims[in_cg][:, cg_members].argmax(axis=1)]
            pair_correct["claude_glm"] += int(
                (model_fam_ids[sub_pred] == model_fam_ids[sub_y]).sum()
            )
            pair_total["claude_glm"] += int(len(sub_y))

        gk_members = np.array(sorted(gpt_core_set | {kimi_idx}), dtype=np.int64)
        in_gk = np.isin(b_y, gk_members)
        if np.any(in_gk):
            sub_y = b_y[in_gk]
            sub_pred = gk_members[sims[in_gk][:, gk_members].argmax(axis=1)]
            pair_correct["gpt_kimi"] += int(
                (model_fam_ids[sub_pred] == model_fam_ids[sub_y]).sum()
            )
            pair_total["gpt_kimi"] += int(len(sub_y))

        gq_members = np.array(sorted(gpt_core_set | {qwen_idx}), dtype=np.int64)
        in_gq = np.isin(b_y, gq_members)
        if np.any(in_gq):
            sub_y = b_y[in_gq]
            sub_pred = gq_members[sims[in_gq][:, gq_members].argmax(axis=1)]
            pair_correct["gpt_qwen"] += int(
                (model_fam_ids[sub_pred] == model_fam_ids[sub_y]).sum()
            )
            pair_total["gpt_qwen"] += int(len(sub_y))

    total = float(cm.sum())
    top1_acc = float(np.trace(cm) / max(1.0, total))
    macro_f1 = macro_f1_from_cm(cm)

    per_class_recall = np.array(
        [cm[c, c] / max(1, cm[c, :].sum()) for c in range(K)], dtype=np.float64
    )
    minority_acc = float(per_class_recall[minority_idxs].mean())
    majority_acc = float(per_class_recall[majority_idxs].mean())
    minority_f1 = macro_f1_from_cm(cm, minority_idxs)
    majority_f1 = macro_f1_from_cm(cm, majority_idxs)

    # Family-level (6-way lab) accuracy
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

    lab_acc = lab_correct / max(1.0, total)
    gemini_vs_other_acc = gemini_bin_correct / max(1.0, total)

    # Overall cross-lab confusion rate among high-sim confuser pairs (in full 18-way preds)
    cg_err_num = sum(
        int(cm[i, j])
        for i in claude_idx_set
        for j in glm_idx_set
    ) + sum(
        int(cm[i, j])
        for i in glm_idx_set
        for j in claude_idx_set
    )
    cg_den = sum(int(cm[i, :].sum()) for i in (claude_idx_set | glm_idx_set))
    claude_glm_err = cg_err_num / max(1, cg_den)

    gk_err_num = sum(int(cm[i, kimi_idx]) + int(cm[kimi_idx, i]) for i in gpt_core_set)
    gk_den = sum(int(cm[i, :].sum()) for i in (gpt_core_set | {kimi_idx}))
    gpt_kimi_err = gk_err_num / max(1, gk_den)

    gq_err_num = sum(int(cm[i, qwen_idx]) + int(cm[qwen_idx, i]) for i in gpt_core_set)
    gq_den = sum(int(cm[i, :].sum()) for i in (gpt_core_set | {qwen_idx}))
    gpt_qwen_err = gq_err_num / max(1, gq_den)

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
        "lab6_acc": lab_acc,
        "gemini_bin_acc": gemini_vs_other_acc,
        "within_fam_acc": within_tot_hits / max(1, within_tot_n),
        "within_claude_acc": within_hits["claude"] / max(1, within_totals["claude"]),
        "within_gemini_acc": within_hits["gemini"] / max(1, within_totals["gemini"]),
        "within_glm_acc": within_hits["glm"] / max(1, within_totals["glm"]),
        "within_gpt_acc": within_hits["gpt"] / max(1, within_totals["gpt"]),
        "high_sim_pair_acc": high_sim_pair_acc,
        "claude_glm_pair_acc": pair_correct["claude_glm"] / max(1, pair_total["claude_glm"]),
        "gpt_kimi_pair_acc": pair_correct["gpt_kimi"] / max(1, pair_total["gpt_kimi"]),
        "gpt_qwen_pair_acc": pair_correct["gpt_qwen"] / max(1, pair_total["gpt_qwen"]),
        "claude_glm_18way_err": claude_glm_err,
        "gpt_kimi_18way_err": gpt_kimi_err,
        "gpt_qwen_18way_err": gpt_qwen_err,
        "minority6_acc": minority_acc,
        "majority6_acc": majority_acc,
        "minority6_f1": minority_f1,
        "majority6_f1": majority_f1,
        "min_maj_f1_gap": majority_f1 - minority_f1,
        "compactness": compact_sum / max(1.0, total),
        "margin": margin_sum / max(1.0, total),
    }


def infer_loss_key(ckpt: Dict[str, Any], path: Path) -> str:
    if "loss_key" in ckpt:
        return str(ckpt["loss_key"])
    exp = str(ckpt.get("experiment", ""))
    if exp == "experiment_1" or ckpt.get("epochs", 0) == 0:
        return "untrained"
    if exp == "experiment_3":
        return "exp3_centroid_sum"
    return path.stem


def evaluate_checkpoint(
    ckpt_path: Path,
    cache: Dict[str, Any],
    pair_masks: Dict[str, np.ndarray],
    minority_idxs: List[int],
    majority_idxs: List[int],
    batch_size: int,
) -> Tuple[Dict[str, Any], np.ndarray]:
    ckpt = load_pt(ckpt_path)
    models: List[str] = cache["models"]
    K = len(models)
    etf_target = -1.0 / (K - 1)
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    train_weights: torch.Tensor = cache["train_weights"]
    val_weights: torch.Tensor = cache["val_weights"]
    official_val_weights: Optional[torch.Tensor] = cache["official_val_weights"]

    # Reconstruct strictly the single nn.Embedding layer (ignoring any train-only heads)
    full_weight = ckpt["state_dict"]["weight"].float().cpu()
    active_weight = full_weight[active_token_ids].contiguous()

    with torch.no_grad():
        tr_emb = F.normalize(train_weights @ active_weight, p=2, dim=1)
        va_emb = F.normalize(val_weights @ active_weight, p=2, dim=1)
        tr_sim = (tr_emb @ tr_emb.T).numpy()
        va_sim = (va_emb @ va_emb.T).numpy()
        cross = (va_emb @ tr_emb.T).numpy()

        off_sim = None
        if official_val_weights is not None:
            off_emb = F.normalize(official_val_weights @ active_weight, p=2, dim=1)
            off_sim = (off_emb @ off_emb.T).numpy()

    diag_align = np.diag(cross)
    val_to_train_top1 = int((cross.argmax(axis=1) == np.arange(K)).sum())

    def m_mean(mat: np.ndarray, key: str) -> float:
        vals = mat[pair_masks[key]]
        return float(vals.mean()) if vals.size > 0 else float("nan")

    def m_max(mat: np.ndarray, key: str) -> float:
        vals = mat[pair_masks[key]]
        return float(vals.max()) if vals.size > 0 else float("nan")

    def m_pos_mean(mat: np.ndarray, key: str) -> float:
        vals = mat[pair_masks[key]]
        return float(np.maximum(0.0, vals).mean()) if vals.size > 0 else float("nan")

    def m_etf_rms(mat: np.ndarray, key: str) -> float:
        vals = mat[pair_masks[key]]
        return (
            float(np.sqrt(np.mean((vals - etf_target) ** 2)))
            if vals.size > 0
            else float("nan")
        )

    val_pass = evaluate_passages(
        active_weight=active_weight,
        train_centroids=tr_emb,
        csr=cache["val_csr"],
        models=models,
        minority_idxs=minority_idxs,
        majority_idxs=majority_idxs,
        batch_size=batch_size,
    )

    off_pass: Dict[str, float] = {}
    if cache.get("official_val_csr") is not None:
        off_pass = evaluate_passages(
            active_weight=active_weight,
            train_centroids=tr_emb,
            csr=cache["official_val_csr"],
            models=models,
            minority_idxs=minority_idxs,
            majority_idxs=majority_idxs,
            batch_size=batch_size,
        )

    loss_key = infer_loss_key(ckpt, ckpt_path)
    base_key = "centroid_sum" if loss_key == "exp3_centroid_sum" else loss_key
    impl = IMPLEMENTATION_NOTES.get(
        base_key,
        {"paradigm": ckpt.get("paradigm", "unknown"), "mechanism": "", "extra_params": ""},
    )

    opt = str(ckpt.get("optimizer", "none"))
    epochs = int(ckpt.get("epochs", 0))
    cb_mode = str(ckpt.get("loss_params", {}).get("class_balance", "none"))
    cb_str = f", cb={cb_mode}" if cb_mode not in ("none", "None", "") else ""
    run_id = (
        f"{loss_key} ({opt}, e{epochs}{cb_str})"
        if opt not in ("none", "None", "")
        else loss_key
    )

    # Probe exact pairs
    m2i = {m: i for i, m in enumerate(models)}
    probe_claude_glm = float(va_sim[m2i["claude-fable-5"], m2i["glm-5.3"]])
    probe_gpt_kimi = float(va_sim[m2i["gpt-5.5"], m2i["kimi-k3"]])
    probe_gpt_qwen = float(va_sim[m2i["gpt-5.5"], m2i["qwen3.8-max"]])

    row: Dict[str, Any] = {
        "run_id": run_id,
        "checkpoint": ckpt_path.name,
        "loss_key": loss_key,
        "paradigm": ckpt.get("paradigm", impl["paradigm"]),
        "optimizer": opt,
        "lr": ckpt.get("optimizer_params", {}).get("lr", np.nan),
        "weight_decay": ckpt.get("optimizer_params", {}).get("weight_decay", np.nan),
        "epochs": epochs,
        "steps": int(ckpt.get("total_optimizer_steps", epochs)),
        "train_time_sec": float(ckpt.get("train_time_sec", np.nan)),
        "has_train_head": bool(ckpt.get("has_train_head", False)),
        "uses_frozen_etf": bool(ckpt.get("uses_frozen_etf", False)),
        # Axis 1: Obvious Families Apart (centroid & passage)
        "val_easy_cross_cos": m_mean(va_sim, "easy_cross"),
        "val_gemini_other_cos": m_mean(va_sim, "gemini_vs_other"),
        "val_claude_gpt_cos": m_mean(va_sim, "claude_vs_gpt"),
        "val_all_cross_cos": m_mean(va_sim, "all_cross"),
        "val_easy_cross_etf_rms": m_etf_rms(va_sim, "easy_cross"),
        "pass_lab6_acc": val_pass["lab6_acc"],
        "pass_gemini_bin_acc": val_pass["gemini_bin_acc"],
        # Axis 2: Within-Family / Sibling Separation
        "val_sib_cos": m_mean(va_sim, "all_sib"),
        "val_sib_max": m_max(va_sim, "all_sib"),
        "val_sib_etf_rms": m_etf_rms(va_sim, "all_sib"),
        "val_claude_sib_cos": m_mean(va_sim, "claude_sib"),
        "val_gemini_sib_cos": m_mean(va_sim, "gemini_sib"),
        "val_gemini_flash_cos": m_mean(va_sim, "gemini_flash_sib"),
        "val_glm_sib_cos": m_mean(va_sim, "glm_sib"),
        "val_gpt_sib_cos": m_mean(va_sim, "gpt_sib"),
        "val_gpt56_cos": m_mean(va_sim, "gpt56_sib"),
        "pass_within_fam_acc": val_pass["within_fam_acc"],
        "pass_within_claude_acc": val_pass["within_claude_acc"],
        "pass_within_gemini_acc": val_pass["within_gemini_acc"],
        "pass_within_glm_acc": val_pass["within_glm_acc"],
        "pass_within_gpt_acc": val_pass["within_gpt_acc"],
        # Axis 3: High-Similarity Cross-Lab Differentiation
        "val_high_sim_cross_cos": m_mean(va_sim, "high_sim_cross"),
        "val_high_sim_cross_max": m_max(va_sim, "high_sim_cross"),
        "val_high_sim_cross_pos": m_pos_mean(va_sim, "high_sim_cross"),
        "val_claude_glm_cos": m_mean(va_sim, "claude_vs_glm"),
        "val_gpt_kimi_cos": m_mean(va_sim, "gpt_vs_kimi"),
        "val_gpt_qwen_cos": m_mean(va_sim, "gpt_vs_qwen"),
        "val_kimi_qwen_cos": m_mean(va_sim, "kimi_vs_qwen"),
        "probe_claude_fable_vs_glm53": probe_claude_glm,
        "probe_gpt55_vs_kimi": probe_gpt_kimi,
        "probe_gpt55_vs_qwen": probe_gpt_qwen,
        "pass_high_sim_pair_acc": val_pass["high_sim_pair_acc"],
        "pass_claude_glm_pair_acc": val_pass["claude_glm_pair_acc"],
        "pass_gpt_kimi_pair_acc": val_pass["gpt_kimi_pair_acc"],
        "pass_gpt_qwen_pair_acc": val_pass["gpt_qwen_pair_acc"],
        "pass_claude_glm_err": val_pass["claude_glm_18way_err"],
        "pass_gpt_kimi_err": val_pass["gpt_kimi_18way_err"],
        "pass_gpt_qwen_err": val_pass["gpt_qwen_18way_err"],
        # Axis 4: Overall Single-Text Generalization, Sample-Deficiency & Centroid Geometry
        "pass_val_top1": val_pass["top1_acc"],
        "pass_val_macro_f1": val_pass["macro_f1"],
        "pass_off_val_top1": off_pass.get("top1_acc", np.nan),
        "pass_off_val_macro_f1": off_pass.get("macro_f1", np.nan),
        "pass_minority6_acc": val_pass["minority6_acc"],
        "pass_majority6_acc": val_pass["majority6_acc"],
        "pass_minority6_f1": val_pass["minority6_f1"],
        "pass_majority6_f1": val_pass["majority6_f1"],
        "pass_min_maj_f1_gap": val_pass["min_maj_f1_gap"],
        "pass_compactness": val_pass["compactness"],
        "pass_margin": val_pass["margin"],
        "centroid_val_etf_rms": m_etf_rms(va_sim, "off_diag"),
        "centroid_tr_etf_rms": m_etf_rms(tr_sim, "off_diag"),
        "centroid_val_max_off": m_max(va_sim, "off_diag"),
        "centroid_off_val_etf_rms": m_etf_rms(off_sim, "off_diag") if off_sim is not None else np.nan,
        "centroid_align_mean": float(diag_align.mean()),
        "centroid_align_min": float(diag_align.min()),
        "centroid_align_minority6": float(diag_align[minority_idxs].mean()),
        "centroid_val_to_tr_top1": val_to_train_top1,
    }
    return row, va_sim


def build_strengths_weaknesses(df: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    """Generate quantitative, implementation-aware strengths & weaknesses per run."""
    trained = df[df["paradigm"] != "baseline"]
    ref = trained if len(trained) >= 2 else df

    med_val_f1 = float(ref["pass_val_macro_f1"].median())
    med_sib_acc = float(ref["pass_within_fam_acc"].median())
    med_high_acc = float(ref["pass_high_sim_pair_acc"].median())
    med_lab_acc = float(ref["pass_lab6_acc"].median())
    med_etf_rms = float(ref["centroid_val_etf_rms"].median())
    med_sib_cos = float(ref["val_sib_cos"].median())
    med_min_f1 = float(ref["pass_minority6_f1"].median())
    med_gap = float(ref["pass_min_maj_f1_gap"].median())
    med_align = float(ref["centroid_align_mean"].median())

    best_val_f1 = float(ref["pass_val_macro_f1"].max())
    best_off_f1 = float(ref["pass_off_val_macro_f1"].max())
    best_sib_acc = float(ref["pass_within_fam_acc"].max())
    best_high_acc = float(ref["pass_high_sim_pair_acc"].max())
    best_lab_acc = float(ref["pass_lab6_acc"].max())
    best_etf_rms = float(ref["centroid_val_etf_rms"].min())
    best_min_f1 = float(ref["pass_minority6_f1"].max())

    out: Dict[str, Dict[str, List[str]]] = {}
    for _, r in df.iterrows():
        strong: List[str] = []
        weak: List[str] = []

        # Passage-level overall & official val
        if r["pass_val_macro_f1"] >= best_val_f1 - 0.005:
            strong.append(
                f"Top-tier single-text Macro-F1 ({r['pass_val_macro_f1']*100:.2f}%, Top-1 {r['pass_val_top1']*100:.2f}%)"
            )
        elif r["pass_val_macro_f1"] > med_val_f1 + 0.02:
            strong.append(
                f"Above-median single-text Macro-F1 ({r['pass_val_macro_f1']*100:.2f}%)"
            )
        elif r["pass_val_macro_f1"] < med_val_f1 - 0.05:
            weak.append(
                f"Weak single-text Macro-F1 ({r['pass_val_macro_f1']*100:.2f}%, margin {r['pass_margin']:+.3f})"
            )

        if not np.isnan(r["pass_off_val_macro_f1"]) and r["pass_off_val_macro_f1"] >= best_off_f1 - 0.01:
            strong.append(
                f"Best/tied official-val proxy ({r['pass_off_val_macro_f1']*100:.2f}% Macro-F1, {r['pass_off_val_top1']*100:.2f}% Top-1)"
            )

        # Obvious families apart
        if r["pass_lab6_acc"] >= best_lab_acc - 0.005:
            strong.append(
                f"Strongest obvious-family separation (6-way Lab Acc {r['pass_lab6_acc']*100:.2f}%, Gemini bin {r['pass_gemini_bin_acc']*100:.2f}%)"
            )
        elif r["pass_lab6_acc"] < med_lab_acc - 0.05:
            weak.append(
                f"Lags on 6-way lab accuracy ({r['pass_lab6_acc']*100:.2f}%)"
            )

        # Sibling separation
        if r["pass_within_fam_acc"] >= best_sib_acc - 0.005:
            strong.append(
                f"Best within-family sibling accuracy ({r['pass_within_fam_acc']*100:.2f}% | Claude {r['pass_within_claude_acc']*100:.1f}%, Gemini {r['pass_within_gemini_acc']*100:.1f}%, GPT {r['pass_within_gpt_acc']*100:.1f}%)"
            )
        elif r["val_sib_cos"] < min(0.25, med_sib_cos - 0.1):
            strong.append(
                f"Clean centroid sibling separation (val sib cos {r['val_sib_cos']:+.3f}, GPT-5.6 trio {r['val_gpt56_cos']:+.3f}, Gemini-Flash trio {r['val_gemini_flash_cos']:+.3f})"
            )

        if r["val_sib_cos"] > 0.65:
            weak.append(
                f"Siblings remain fused at centroid level (val sib cos {r['val_sib_cos']:+.3f}, max {r['val_sib_max']:+.3f})"
            )
        elif r["pass_within_fam_acc"] < med_sib_acc - 0.04:
            weak.append(
                f"Weaker single-text sibling discrimination ({r['pass_within_fam_acc']*100:.2f}%)"
            )

        # High-sim cross-lab differentiation
        if r["pass_high_sim_pair_acc"] >= best_high_acc - 0.005:
            strong.append(
                f"Best high-sim cross-lab discrimination ({r['pass_high_sim_pair_acc']*100:.2f}% avg pair acc | Claude/GLM {r['pass_claude_glm_pair_acc']*100:.1f}%, GPT/Kimi {r['pass_gpt_kimi_pair_acc']*100:.1f}%, GPT/Qwen {r['pass_gpt_qwen_pair_acc']*100:.1f}%)"
            )
        elif r["val_high_sim_cross_cos"] < 0.15 and r["pass_high_sim_pair_acc"] >= med_high_acc:
            strong.append(
                f"Good high-sim cross-lab separation (centroid cos {r['val_high_sim_cross_cos']:+.3f}, pair acc {r['pass_high_sim_pair_acc']*100:.1f}%)"
            )

        if r["val_high_sim_cross_cos"] > 0.35 or r["pass_claude_glm_err"] > 0.15:
            weak.append(
                f"High-sim cross-lab bleed (Claude/GLM cos {r['val_claude_glm_cos']:+.3f}, 18-way err {r['pass_claude_glm_err']*100:.1f}%)"
            )

        # Sample-deficiency / minority robustness
        if r["pass_minority6_f1"] >= best_min_f1 - 0.005:
            strong.append(
                f"Best minority-6 class F1 ({r['pass_minority6_f1']*100:.2f}%, maj-min gap {r['pass_min_maj_f1_gap']*100:+.1f}pp)"
            )
        elif r["pass_min_maj_f1_gap"] < med_gap - 0.02 and r["pass_minority6_f1"] >= med_min_f1:
            strong.append(
                f"Low minority-collapse gap ({r['pass_min_maj_f1_gap']*100:+.1f}pp, minority-6 F1 {r['pass_minority6_f1']*100:.2f}%)"
            )
        elif r["pass_min_maj_f1_gap"] > med_gap + 0.04:
            weak.append(
                f"Pronounced minority-class drop (maj-min F1 gap {r['pass_min_maj_f1_gap']*100:+.1f}pp)"
            )

        # Centroid ETF geometry & alignment
        if r["centroid_val_etf_rms"] <= best_etf_rms + 0.02:
            strong.append(
                f"Closest to ideal Simplex ETF centroid geometry (Val ETF RMS {r['centroid_val_etf_rms']:.4f})"
            )
        if r["centroid_align_mean"] < med_align - 0.08 or r["centroid_val_to_tr_top1"] < 18:
            weak.append(
                f"Train->Val centroid drift / overfitting (align mean {r['centroid_align_mean']:+.3f}, min {r['centroid_align_min']:+.3f}, top1 {int(r['centroid_val_to_tr_top1'])}/18)"
            )
        elif r["centroid_align_mean"] > 0.96 and r["centroid_val_to_tr_top1"] == 18:
            strong.append(
                f"High train->val centroid stability (align {r['centroid_align_mean']:+.3f}, 18/18)"
            )

        # Implementation-specific notes
        if r["paradigm"] == "centroid":
            if not np.isnan(r["train_time_sec"]):
                strong.append(f"Very fast training ({r['train_time_sec']:.1f}s for {int(r['steps'])} steps)")
            weak.append(
                "Implementation limit: optimizes corpus means only (zero within-class passage variance penalty)"
            )
        elif r["paradigm"] == "per_text":
            if r["loss_key"] in ("etf_dr", "etf_cosface", "etf_dr_cosface"):
                strong.append("Zero learnable head params (frozen QR ETF buffer prevents minority collapse)")
            elif r["loss_key"] == "cosface":
                weak.append("Uses a training-only 18x768 prototype head W (discarded at nearest-centroid eval)")
            elif r["loss_key"] == "supcon":
                strong.append("Prompt-grouped hard-negative batching enforces topic invariance without a head")
            if not np.isnan(r["train_time_sec"]) and r["train_time_sec"] > 120:
                weak.append(f"Higher compute cost ({r['train_time_sec']:.0f}s over {int(r['steps'])} mini-batch steps)")

        if not strong:
            strong.append("Balanced mid-pack performance without major collapse")
        if not weak:
            weak.append("No major weaknesses relative to cohort")

        out[r["run_id"]] = {"strong": strong, "weak": weak}
    return out


def save_comparison_plots(
    df: pd.DataFrame,
    val_sims: Dict[str, np.ndarray],
    models: List[str],
    out_dir: Path,
    show: bool,
) -> Tuple[Path, Path]:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "eval_heatmaps_grid.png"
    card_path = out_dir / "eval_scorecard.png"

    # 1. Grid of Val 18x18 Heatmaps
    run_ids = df["run_id"].tolist()
    n_runs = len(run_ids)
    ncols = min(4, max(1, n_runs))
    nrows = math.ceil(n_runs / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.8 * ncols, 5.4 * nrows), squeeze=False
    )
    off_mask = ~np.eye(len(models), dtype=bool)
    vmin = min(float(val_sims[rid][off_mask].min()) for rid in run_ids)
    vmax = 1.0
    mid = (vmin + vmax) / 2.0

    last_im = None
    for idx, rid in enumerate(run_ids):
        ax = axes[idx // ncols][idx % ncols]
        mat = val_sims[rid]
        r = df.iloc[idx]
        last_im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_xticks(range(0, len(models), 2))
        ax.set_yticks(range(0, len(models), 2))
        ax.tick_params(labelsize=7.5)
        for i in range(len(models)):
            for j in range(len(models)):
                v = mat[i, j]
                col = "black" if v > mid else "white"
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color=col, fontsize=5.2)
        ax.set_title(
            f"{rid}\nF1={r['pass_val_macro_f1']*100:.1f}% | sib={r['val_sib_cos']:+.2f} | "
            f"hiX={r['val_high_sim_cross_cos']:+.2f}",
            fontsize=9.2,
        )

    for idx in range(n_runs, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    if last_im is not None:
        fig.subplots_adjust(right=0.92, top=0.90, wspace=0.22, hspace=0.32)
        cbar_ax = fig.add_axes([0.935, 0.15, 0.015, 0.72])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("Val Centroid Cosine Similarity", fontsize=10)

    fig.suptitle(
        "Experiment #4 — Unseen-Prompt Val 18x18 Centroid Similarity Across Losses",
        fontsize=13,
        y=0.97,
    )
    fig.savefig(grid_path, dpi=160, bbox_inches="tight")
    if not show:
        plt.close(fig)

    # 2. 4-Panel Comprehensive Scorecard
    fig2, axes2 = plt.subplots(2, 2, figsize=(17, 11.5))
    ax1, ax2, ax3, ax4 = axes2.flat

    labels = [
        f"{r['loss_key']}\n({r['optimizer']})" if r["optimizer"] != "none" else r["loss_key"]
        for _, r in df.iterrows()
    ]
    x = np.arange(len(labels))
    w = 0.25

    # Panel 1: Centroid Cosine Separation across the 3 pair categories
    ax1.bar(x - w, df["val_easy_cross_cos"], width=w, label="Obvious Cross-Lab", color="#2563eb")
    ax1.bar(x, df["val_high_sim_cross_cos"], width=w, label="High-Sim Cross-Lab (C/GLM, G/K/Q)", color="#d97706")
    ax1.bar(x + w, df["val_sib_cos"], width=w, label="Within-Family Siblings", color="#dc2626")
    ax1.axhline(-1.0 / (len(models) - 1), color="black", linestyle="--", linewidth=1, label="Ideal ETF (-1/17)")
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax1.set_ylabel("Mean Val Centroid Cosine (closer to -0.06 = better)")
    ax1.set_title("A. Centroid Geometry: Obvious vs High-Sim Cross-Lab vs Siblings")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: Single-Text Accuracy across the 3 Axes + Official Val
    w4 = 0.20
    ax2.bar(x - 1.5 * w4, df["pass_lab6_acc"] * 100, width=w4, label="Obvious: 6-Way Lab Acc", color="#2563eb")
    ax2.bar(x - 0.5 * w4, df["pass_high_sim_pair_acc"] * 100, width=w4, label="High-Sim Cross-Lab Pair Acc", color="#d97706")
    ax2.bar(x + 0.5 * w4, df["pass_within_fam_acc"] * 100, width=w4, label="Within-Family Sibling Acc", color="#dc2626")
    ax2.bar(x + 1.5 * w4, df["pass_val_macro_f1"] * 100, width=w4, label="18-Way Val Macro-F1", color="#10b981")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax2.set_ylabel("Score (%) — Higher is Better")
    ax2.set_ylim(0, 105)
    ax2.set_title("B. Single-Text Discrimination Across All 3 Axes (68,605 Val Passages)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # Panel 3: Sample-Deficiency Robustness (Minority-6 vs Majority-6 F1 + Official Val F1)
    ax3.bar(x - w, df["pass_majority6_f1"] * 100, width=w, label="Majority-6 F1", color="#6366f1")
    ax3.bar(x, df["pass_minority6_f1"] * 100, width=w, label="Minority-6 F1 (Sample-Scarce)", color="#ec4899")
    ax3.bar(x + w, df["pass_off_val_macro_f1"] * 100, width=w, label="Official-Val Macro-F1 (539 rows)", color="#14b8a6")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax3.set_ylabel("Macro-F1 (%) — Higher is Better")
    ax3.set_ylim(0, 105)
    ax3.set_title("C. Sample-Deficiency Robustness & Official-Val Generalization")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    # Panel 4: Implementation Trade-off — Centroid ETF RMS vs Single-Text Macro-F1
    p_colors = {"centroid": "#f59e0b", "per_text": "#10b981", "baseline": "#6b7280"}
    p_markers = {"centroid": "s", "per_text": "o", "baseline": "^"}
    for paradigm in ("baseline", "centroid", "per_text"):
        sub = df[df["paradigm"] == paradigm]
        if sub.empty:
            continue
        ax4.scatter(
            sub["centroid_val_etf_rms"],
            sub["pass_val_macro_f1"] * 100,
            s=110,
            c=p_colors.get(paradigm, "#3b82f6"),
            marker=p_markers.get(paradigm, "o"),
            label=f"Paradigm: {paradigm}",
            edgecolors="black",
            linewidth=0.7,
            zorder=3,
        )
    for _, r in df.iterrows():
        ax4.annotate(
            f"{r['loss_key']} ({r['optimizer']})",
            (r["centroid_val_etf_rms"], r["pass_val_macro_f1"] * 100),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7.8,
        )
    ax4.set_xlabel("Val Centroid ETF RMS Error (lower = closer to ideal Simplex ETF)")
    ax4.set_ylabel("Single-Text Val Macro-F1 (%) (higher = better)")
    ax4.set_title("D. Centroid Geometry vs Single-Text Generalization (by Paradigm)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8.5)

    fig2.suptitle(
        "Experiment #4 Evaluation Scorecard — 7 Losses (Single nn.Embedding Layer)",
        fontsize=13.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(card_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig2)

    return grid_path, card_path


def write_markdown_report(
    df: pd.DataFrame,
    sw: Dict[str, Dict[str, List[str]]],
    minority_models: List[str],
    majority_models: List[str],
    out_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("# Experiment #4 Evaluation Report — 7 Losses (Single `nn.Embedding`)")
    lines.append("")
    lines.append(
        "All checkpoints are evaluated **strictly using only their single `nn.Embedding(151665, 768)` weights** "
        "(mean-pooled token embeddings -> L2-normalized -> nearest train centroid for single-passage metrics). "
        "Any training-only head (e.g., `cosface`'s prototype matrix `W`) is discarded at evaluation time."
    )
    lines.append("")

    # 1. Main Leaderboard sorted by Single-Text Val Macro-F1
    df_ranked = df.sort_values("pass_val_macro_f1", ascending=False)
    lines.append("## 1. Overall Leaderboard (Ranked by Single-Text Val Macro-F1)")
    lines.append("")
    lines.append(
        "| Rank | Run | Paradigm | Val Top-1 | Val Macro-F1 | Off-Val F1 | Obvious Lab-6 | High-Sim Cross Acc | Within-Fam Acc | Minority-6 F1 | Val ETF RMS | Align (Min) |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rank, (_, r) in enumerate(df_ranked.iterrows(), start=1):
        off_f1 = f"{r['pass_off_val_macro_f1']*100:.2f}%" if not np.isnan(r["pass_off_val_macro_f1"]) else "n/a"
        lines.append(
            f"| {rank} | `{r['run_id']}` | {r['paradigm']} | "
            f"{r['pass_val_top1']*100:.2f}% | **{r['pass_val_macro_f1']*100:.2f}%** | {off_f1} | "
            f"{r['pass_lab6_acc']*100:.2f}% | {r['pass_high_sim_pair_acc']*100:.2f}% | "
            f"{r['pass_within_fam_acc']*100:.2f}% | {r['pass_minority6_f1']*100:.2f}% | "
            f"{r['centroid_val_etf_rms']:.4f} | {r['centroid_align_mean']:+.3f} ({r['centroid_align_min']:+.3f}) |"
        )
    lines.append("")

    # 2. The 3 Separation Axes (Centroid Geometry + Single-Passage Breakdown)
    lines.append("## 2. Axis-by-Axis Breakdown")
    lines.append("")
    lines.append("### A. Obvious Families Apart (Easy Cross-Lab Separation)")
    lines.append(
        "| Run | Easy Cross Cos | Gemini vs Other Cos | Claude vs GPT Cos | Easy Cross ETF RMS | 6-Way Lab Acc | Gemini Bin Acc |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in df_ranked.iterrows():
        lines.append(
            f"| `{r['run_id']}` | {r['val_easy_cross_cos']:+.3f} | {r['val_gemini_other_cos']:+.3f} | "
            f"{r['val_claude_gpt_cos']:+.3f} | {r['val_easy_cross_etf_rms']:.4f} | "
            f"{r['pass_lab6_acc']*100:.2f}% | {r['pass_gemini_bin_acc']*100:.2f}% |"
        )
    lines.append("")

    lines.append("### B. Within-Family / Sibling Separation (Hard Intra-Lab Pairs)")
    lines.append(
        "| Run | All Sib Cos | Sib Max | Gemini-Flash Trio Cos | GPT-5.6 Trio Cos | GLM Sib Cos | Within-Fam Acc | Claude | Gemini | GLM | GPT |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in df_ranked.iterrows():
        lines.append(
            f"| `{r['run_id']}` | {r['val_sib_cos']:+.3f} | {r['val_sib_max']:+.3f} | "
            f"{r['val_gemini_flash_cos']:+.3f} | {r['val_gpt56_cos']:+.3f} | {r['val_glm_sib_cos']:+.3f} | "
            f"**{r['pass_within_fam_acc']*100:.2f}%** | {r['pass_within_claude_acc']*100:.1f}% | "
            f"{r['pass_within_gemini_acc']*100:.1f}% | {r['pass_within_glm_acc']*100:.1f}% | "
            f"{r['pass_within_gpt_acc']*100:.1f}% |"
        )
    lines.append("")

    lines.append("### C. High-Similarity Cross-Lab Differentiation (`Claude↔GLM`, `GPT↔Kimi`, `GPT↔Qwen`)")
    lines.append(
        "| Run | High-Sim Cross Cos | Claude/GLM Cos | GPT/Kimi Cos | GPT/Qwen Cos | Pair Acc Avg | C/GLM Acc (18w Err) | G/K Acc (18w Err) | G/Q Acc (18w Err) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in df_ranked.iterrows():
        lines.append(
            f"| `{r['run_id']}` | {r['val_high_sim_cross_cos']:+.3f} | {r['val_claude_glm_cos']:+.3f} | "
            f"{r['val_gpt_kimi_cos']:+.3f} | {r['val_gpt_qwen_cos']:+.3f} | "
            f"**{r['pass_high_sim_pair_acc']*100:.2f}%** | "
            f"{r['pass_claude_glm_pair_acc']*100:.1f}% ({r['pass_claude_glm_err']*100:.1f}%) | "
            f"{r['pass_gpt_kimi_pair_acc']*100:.1f}% ({r['pass_gpt_kimi_err']*100:.1f}%) | "
            f"{r['pass_gpt_qwen_pair_acc']*100:.1f}% ({r['pass_gpt_qwen_err']*100:.1f}%) |"
        )
    lines.append("")

    lines.append("### D. Sample-Deficiency Robustness (Minority-6 vs Majority-6)")
    lines.append(f"- **Minority-6 classes** (fewest train rows): `{', '.join(minority_models)}`")
    lines.append(f"- **Majority-6 classes** (most train rows): `{', '.join(majority_models)}`")
    lines.append("")
    lines.append(
        "| Run | Minority-6 F1 | Majority-6 F1 | Maj-Min Gap | Minority-6 Align | Compactness | Passage Margin |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in df_ranked.iterrows():
        lines.append(
            f"| `{r['run_id']}` | **{r['pass_minority6_f1']*100:.2f}%** | {r['pass_majority6_f1']*100:.2f}% | "
            f"{r['pass_min_maj_f1_gap']*100:+.2f}pp | {r['centroid_align_minority6']:+.3f} | "
            f"{r['pass_compactness']:+.3f} | {r['pass_margin']:+.3f} |"
        )
    lines.append("")

    # 3. Implementation Differences & Paradigm Comparison
    lines.append("## 3. Implementation Differences (Paradigm, Head, & Optimizer)")
    lines.append("")
    lines.append(
        "| Loss | Paradigm | Extra Train Params | Steps | Time (s) | Optimizer | Mechanism |"
    )
    lines.append("|---|---|---|---:|---:|---|---|")
    for _, r in df_ranked.iterrows():
        base_key = "centroid_sum" if r["loss_key"] == "exp3_centroid_sum" else r["loss_key"]
        info = IMPLEMENTATION_NOTES.get(base_key, {"mechanism": "", "extra_params": ""})
        t_str = f"{r['train_time_sec']:.1f}" if not np.isnan(r["train_time_sec"]) else "n/a"
        lines.append(
            f"| `{r['loss_key']}` | {r['paradigm']} | {info['extra_params']} | "
            f"{int(r['steps'])} | {t_str} | `{r['optimizer']}` (lr={r['lr']}) | {info['mechanism']} |"
        )
    lines.append("")

    # Paradigm summary
    trained = df[df["paradigm"].isin(["centroid", "per_text"])]
    if len(trained["paradigm"].unique()) > 1:
        lines.append("### Paradigm Aggregate Comparison (`centroid` vs `per_text`)")
        lines.append("")
        lines.append("| Paradigm | Runs | Mean Val F1 | Best Val F1 | Mean Within-Fam Acc | Mean High-Sim Pair Acc | Mean Val ETF RMS | Mean Time (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for p_name, grp in trained.groupby("paradigm"):
            lines.append(
                f"| **{p_name}** | {len(grp)} | {grp['pass_val_macro_f1'].mean()*100:.2f}% | "
                f"{grp['pass_val_macro_f1'].max()*100:.2f}% | "
                f"{grp['pass_within_fam_acc'].mean()*100:.2f}% | "
                f"{grp['pass_high_sim_pair_acc'].mean()*100:.2f}% | "
                f"{grp['centroid_val_etf_rms'].mean():.4f} | "
                f"{grp['train_time_sec'].mean():.1f} |"
            )
        lines.append("")

    # Optimizer comparison if multiple optimizers were evaluated
    opts = [o for o in trained["optimizer"].unique() if o not in ("none", "")]
    if len(opts) > 1:
        lines.append("### Optimizer Comparison (`adam` vs `adamw` vs `muon`)")
        lines.append("")
        lines.append("| Optimizer | Runs | Mean Val F1 | Best Val F1 | Mean Within-Fam Acc | Mean Val ETF RMS | Mean Align |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for o_name, grp in trained.groupby("optimizer"):
            lines.append(
                f"| `{o_name}` | {len(grp)} | {grp['pass_val_macro_f1'].mean()*100:.2f}% | "
                f"{grp['pass_val_macro_f1'].max()*100:.2f}% | "
                f"{grp['pass_within_fam_acc'].mean()*100:.2f}% | "
                f"{grp['centroid_val_etf_rms'].mean():.4f} | "
                f"{grp['centroid_align_mean'].mean():+.3f} |"
            )
        lines.append("")

    # 4. Per-Run Strengths & Weaknesses
    lines.append("## 4. Per-Loss Strengths & Weaknesses")
    lines.append("")
    for _, r in df_ranked.iterrows():
        rid = r["run_id"]
        lines.append(f"### `{rid}` (`{r['paradigm']}`)")
        lines.append("- **Strong sides**:")
        for s in sw[rid]["strong"]:
            lines.append(f"  - {s}")
        lines.append("- **Weak sides**:")
        for w_item in sw[rid]["weak"]:
            lines.append(f"  - {w_item}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    vf_tag = f"{args.val_frac:.3f}".replace(".", "p")
    cache_path = EXP4_CACHE_DIR / f"passages_{args.val_mode}_vf{vf_tag}_s{args.split_seed}.pt"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Passage cache not found at {cache_path}. Run experiments/experiment_4/experiment_4.py first."
        )

    print(f"Loading passage & centroid cache from {cache_path}...")
    cache = load_pt(cache_path)
    models: List[str] = cache["models"]
    split_stats = cache["split_stats"]
    pair_masks = build_detailed_pair_masks(models)

    # Identify minority-6 and majority-6 models by training sample count
    counts = split_stats["per_model_train_rows"]
    sorted_by_count = sorted(range(len(models)), key=lambda i: counts[models[i]])
    minority_idxs = sorted_by_count[:6]
    majority_idxs = sorted_by_count[-6:]
    minority_models = [models[i] for i in minority_idxs]
    majority_models = [models[i] for i in majority_idxs]

    ckpts = discover_checkpoints(args)
    if not ckpts:
        raise RuntimeError("No .pt checkpoints found to evaluate.")

    print(
        f"Evaluating {len(ckpts)} checkpoint(s) on {split_stats['val_rows']:,d} unseen-prompt "
        f"val passages + {split_stats['official_val_rows']:,d} official-val passages..."
    )
    print(f"  Minority-6 models: {minority_models}")
    print(f"  Majority-6 models: {majority_models}\n")

    rows: List[Dict[str, Any]] = []
    val_sims: Dict[str, np.ndarray] = {}
    for p in ckpts:
        row, va_sim = evaluate_checkpoint(
            ckpt_path=p,
            cache=cache,
            pair_masks=pair_masks,
            minority_idxs=minority_idxs,
            majority_idxs=majority_idxs,
            batch_size=args.batch_size,
        )
        rows.append(row)
        val_sims[row["run_id"]] = va_sim
        print(
            f"  {row['run_id']:36s} | {row['paradigm']:8s} | "
            f"ValF1={row['pass_val_macro_f1']*100:5.2f}% OffF1={row['pass_off_val_macro_f1']*100:5.2f}% | "
            f"Lab6={row['pass_lab6_acc']*100:5.1f}% HiX={row['pass_high_sim_pair_acc']*100:5.1f}% "
            f"Sib={row['pass_within_fam_acc']*100:5.1f}% | "
            f"Min6F1={row['pass_minority6_f1']*100:5.1f}% | "
            f"ETF_RMS={row['centroid_val_etf_rms']:.4f} Align={row['centroid_align_mean']:+.3f}"
        )

    df = pd.DataFrame(rows)
    sw = build_strengths_weaknesses(df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "eval_summary.csv"
    md_path = args.out_dir / "eval_report.md"
    df.sort_values("pass_val_macro_f1", ascending=False).to_csv(csv_path, index=False)
    write_markdown_report(df, sw, minority_models, majority_models, md_path)

    grid_path, card_path = save_comparison_plots(
        df=df.sort_values("pass_val_macro_f1", ascending=False).reset_index(drop=True),
        val_sims=val_sims,
        models=models,
        out_dir=args.out_dir,
        show=args.show,
    )

    # Print concise winners summary across each requested axis
    trained = df[df["paradigm"] != "baseline"]
    if not trained.empty:
        print("\n" + "=" * 86)
        print("AXIS WINNERS (Trained Models Only)")
        print("=" * 86)
        winners = [
            ("Overall Single-Text Val Macro-F1", "pass_val_macro_f1", True, "%"),
            ("Official-Val Proxy Macro-F1", "pass_off_val_macro_f1", True, "%"),
            ("Obvious Families Apart (6-Way Lab Acc)", "pass_lab6_acc", True, "%"),
            ("Within-Family Sibling Acc", "pass_within_fam_acc", True, "%"),
            ("High-Sim Cross-Lab Pair Acc", "pass_high_sim_pair_acc", True, "%"),
            ("Sample-Deficiency Minority-6 F1", "pass_minority6_f1", True, "%"),
            ("Ideal Simplex ETF Centroid Geometry (ETF RMS)", "centroid_val_etf_rms", False, "f"),
            ("Smallest Sibling Centroid Cosine", "val_sib_cos", False, "s"),
        ]
        for title, col, higher, fmt in winners:
            idx = trained[col].idxmax() if higher else trained[col].idxmin()
            best = trained.loc[idx]
            val = best[col]
            v_str = (
                f"{val*100:.2f}%"
                if fmt == "%"
                else (f"{val:+.4f}" if fmt == "s" else f"{val:.4f}")
            )
            print(f"  {title:46s}: {best['run_id']:32s} ({v_str})")

    print(f"\nSaved CSV summary:    {csv_path}")
    print(f"Saved Markdown report:{md_path}")
    print(f"Saved Heatmaps grid:  {grid_path}")
    print(f"Saved Scorecard plot: {card_path}")


if __name__ == "__main__":
    main()
