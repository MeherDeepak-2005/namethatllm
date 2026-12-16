"""Load saved .pt embedding checkpoints from models/ and display their 18x18
cosine similarity heatmaps (and optional training curves) in matplotlib.

Examples:
    python scripts/visualize.py models/experiment_2/adam_e50_embedder.pt
    python scripts/visualize.py models/experiment_2
    python scripts/visualize.py models/experiment_2 --curves
    python scripts/visualize.py models/experiment_2/muon_e50_embedder.pt --epoch 10
    python scripts/visualize.py --all
"""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "train.csv"
MODELS_ROOT = ROOT_DIR / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load saved embedding .pt checkpoint(s) and display matplotlib plots."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        type=Path,
        help="Path(s) to .pt checkpoint file(s) or directory(ies) containing .pt files.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Load and display all .pt checkpoints found under models/.",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Optional epoch index to display from saved sim_matrices_per_epoch instead of final weights.",
    )
    parser.add_argument(
        "--split",
        type=str.lower,
        choices=["val", "train", "official_val", "cross"],
        default="val",
        help="Split matrix to display for Experiment #3 checkpoints (default: val).",
    )
    parser.add_argument(
        "--curves",
        action="store_true",
        help="Also plot training dynamics (loss, off-diag stats, step shift, probe pairs) if history is saved.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help=f"Dataset CSV path used when evaluating loaded embedding weights (default: {DATA_PATH})",
    )
    return parser.parse_args()


def load_checkpoint(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def discover_checkpoints(targets: List[Path], include_all: bool) -> List[Path]:
    found: List[Path] = []
    search_targets = [MODELS_ROOT] if include_all else targets
    for target in search_targets:
        resolved = target if target.is_absolute() else (ROOT_DIR / target)
        if not resolved.exists():
            resolved = target
        if resolved.is_dir():
            found.extend(
                sorted(p for p in resolved.rglob("*.pt") if ".cache" not in p.parts)
            )
        elif resolved.is_file() and resolved.suffix == ".pt":
            found.append(resolved)
        else:
            raise FileNotFoundError(f"Checkpoint path not found: {target}")

    # Deduplicate while preserving order
    seen = set()
    unique: List[Path] = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def build_model_token_weights(
    df: pd.DataFrame,
    models: List[str],
    tokenizer_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    tokenizer = Tokenizer.from_pretrained(tokenizer_name)
    per_model_weights: List[Dict[int, float]] = []
    active_ids_set = set()

    for model_name in models:
        texts = df.loc[df["model"] == model_name, "text"].astype(str).tolist()
        encodings = tokenizer.encode_batch(texts)
        non_empty = [enc.ids for enc in encodings if enc.ids]
        num_texts = len(non_empty)

        w_map: Dict[int, float] = defaultdict(float)
        for ids in non_empty:
            w = 1.0 / (num_texts * len(ids))
            for tid in ids:
                w_map[tid] += w
        active_ids_set.update(w_map.keys())
        per_model_weights.append(w_map)

    active_token_ids = sorted(active_ids_set)
    tid_to_col = {tid: col for col, tid in enumerate(active_token_ids)}

    weight_matrix = torch.zeros(
        (len(models), len(active_token_ids)), dtype=torch.float32
    )
    for row_idx, w_map in enumerate(per_model_weights):
        for tid, w in w_map.items():
            weight_matrix[row_idx, tid_to_col[tid]] = w

    return torch.tensor(active_token_ids, dtype=torch.long), weight_matrix


def compute_sim_from_embedder(
    ckpt: Dict[str, Any],
    active_token_ids: torch.Tensor,
    model_token_weights: torch.Tensor,
) -> np.ndarray:
    vocab_size = int(ckpt["vocab_size"])
    embed_dim = int(ckpt["embed_dim"])
    embedder = torch.nn.Embedding(vocab_size, embed_dim)
    embedder.load_state_dict(ckpt["state_dict"])
    embedder.eval()

    with torch.no_grad():
        active_embs = embedder.weight[active_token_ids]  # (U, EMBED_DIM)
        emb_matrix = model_token_weights @ active_embs  # (18, EMBED_DIM)
        emb_norm = F.normalize(emb_matrix, p=2, dim=1)
        sim_matrix = (emb_norm @ emb_norm.T).cpu().numpy()
    return sim_matrix


def format_run_label(ckpt_path: Path, ckpt: Dict[str, Any]) -> str:
    try:
        rel = ckpt_path.relative_to(ROOT_DIR)
    except ValueError:
        rel = ckpt_path
    opt = ckpt.get("optimizer")
    epochs = ckpt.get("epochs")
    if opt and opt != "none":
        return f"{rel.stem} ({opt}, e={epochs})"
    return rel.stem


def format_title(
    ckpt_path: Path,
    ckpt: Dict[str, Any],
    epoch_override: Optional[int],
) -> str:
    try:
        rel = str(ckpt_path.relative_to(ROOT_DIR))
    except ValueError:
        rel = str(ckpt_path)

    tokenizer_name = ckpt.get("tokenizer_name", "unknown")
    vocab_size = ckpt.get("vocab_size", "?")
    embed_dim = ckpt.get("embed_dim", "?")
    opt = ckpt.get("optimizer")
    opt_params = ckpt.get("optimizer_params", {})
    epochs = ckpt.get("epochs", 0)
    lr = opt_params.get("lr", ckpt.get("lr"))

    if opt in (None, "none") and epochs == 0:
        detail = f"Untrained nn.Embedding({vocab_size}, {embed_dim})"
    else:
        opt_str = (opt or "adam").upper()
        lr_str = f"lr={lr}" if lr is not None else ""
        wd = opt_params.get("weight_decay")
        wd_str = f", wd={wd}" if wd not in (None, 0.0) else ""
        ep_str = (
            f"epoch {epoch_override}/{epochs}"
            if epoch_override is not None
            else f"{epochs} epochs"
        )
        detail = (
            f"{opt_str}({lr_str}{wd_str}) | "
            f"nn.Embedding({vocab_size}, {embed_dim}) ({ep_str})"
        )

    return f"{rel}\nTokenizer: {tokenizer_name} | {detail}"


def plot_heatmap(
    sim_matrix: np.ndarray,
    models: List[str],
    title: str,
) -> None:
    model_ids = list(range(len(models)))
    off_diag = sim_matrix[~np.eye(len(models), dtype=bool)]
    vmin = float(off_diag.min())
    vmax = 1.0

    fig, (ax, ax_leg) = plt.subplots(
        1, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [3.2, 1.0]}
    )
    im = ax.imshow(sim_matrix, cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")

    ticks = np.arange(len(models))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(model_ids, fontsize=9)
    ax.set_yticklabels(model_ids, fontsize=9)
    ax.set_xlabel("Model ID", fontsize=10)
    ax.set_ylabel("Model ID", fontsize=10)

    ax.set_xticks(np.arange(-0.5, len(models), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.5, alpha=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)

    mid = (vmin + vmax) / 2.0
    for i in range(len(models)):
        for j in range(len(models)):
            val = sim_matrix[i, j]
            color = "black" if val > mid else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=7.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Cosine Similarity", fontsize=10)
    ax.set_title(title, fontsize=11, pad=12)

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
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
        transform=ax_leg.transAxes,
    )
    plt.tight_layout()


def plot_training_curves(
    runs_with_history: List[Tuple[str, List[Dict[str, Any]]]]
) -> None:
    if not runs_with_history:
        print("No saved training history found in the selected checkpoint(s).")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_loss, ax_off, ax_shift, ax_probes = axes.flat

    for label, hist in runs_with_history:
        ep = [h["epoch"] for h in hist]
        ax_loss.plot(ep, [h["loss"] for h in hist], marker="o", markersize=3, label=label)
        ax_off.plot(
            ep,
            [h["off_diag_mean"] for h in hist],
            marker="o",
            markersize=3,
            label=f"{label} (mean)",
        )
        ax_off.fill_between(
            ep,
            [h["off_diag_min"] for h in hist],
            [h["off_diag_max"] for h in hist],
            alpha=0.12,
        )
        ax_shift.plot(
            ep[1:],
            [h["emb_shift_mean"] for h in hist[1:]],
            marker="o",
            markersize=3,
            label=label,
        )
        probe_keys = list(hist[0].get("probes", {}).keys())
        for pk in probe_keys:
            ax_probes.plot(
                ep,
                [h["probes"][pk] for h in hist],
                linewidth=1.5,
                label=f"{label}: {pk}" if len(runs_with_history) > 1 else pk,
            )

    ax_loss.set_title("Loss (Sum of Row-Averaged Cosine Similarities)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    ax_off.set_title("Off-Diagonal Cosine Similarity (Mean & Min-Max Band)")
    ax_off.set_xlabel("Epoch")
    ax_off.set_ylabel("Cosine Similarity")
    ax_off.grid(True, alpha=0.3)
    ax_off.legend(fontsize=8)

    ax_shift.set_title("Mean Model Embedding Shift per Step (Unit Sphere L2)")
    ax_shift.set_xlabel("Epoch")
    ax_shift.set_ylabel("||u_t - u_{t-1}||_2")
    ax_shift.grid(True, alpha=0.3)
    ax_shift.legend(fontsize=8)

    ax_probes.set_title("Probe Pair Similarities Over Training")
    ax_probes.set_xlabel("Epoch")
    ax_probes.set_ylabel("Cosine Similarity")
    ax_probes.grid(True, alpha=0.3)
    ax_probes.legend(fontsize=7.5)

    fig.suptitle("Training Dynamics Comparison", fontsize=13)
    plt.tight_layout()


def main() -> None:
    args = parse_args()

    if not args.targets and not args.all:
        available = (
            sorted(p for p in MODELS_ROOT.rglob("*.pt") if ".cache" not in p.parts)
            if MODELS_ROOT.exists()
            else []
        )
        print("Available checkpoints under models/:")
        if not available:
            print("  (none found)")
        else:
            for p in available:
                print(f"  python scripts/visualize.py {p.relative_to(ROOT_DIR)}")
        print("\nOr display all with: python scripts/visualize.py --all")
        return

    ckpt_paths = discover_checkpoints(args.targets, args.all)
    if not ckpt_paths:
        print("No .pt checkpoints found matching the given target(s).")
        return

    df: Optional[pd.DataFrame] = None
    token_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    runs_with_history: List[Tuple[str, List[Dict[str, Any]]]] = []

    split_key_map = {
        "val": "val_sim_matrices_per_epoch",
        "train": "train_sim_matrices_per_epoch",
        "official_val": "official_val_sim_matrices_per_epoch",
        "cross": "train_val_cross_sim_per_epoch",
    }

    for ckpt_path in ckpt_paths:
        ckpt = load_checkpoint(ckpt_path)
        models = ckpt["models"]
        label = format_run_label(ckpt_path, ckpt)
        is_exp3 = ckpt.get("experiment") == "experiment_3"

        if is_exp3:
            key = split_key_map[args.split]
            saved_mats = ckpt.get(key)
            if saved_mats is None:
                raise ValueError(f"{ckpt_path} does not contain '{key}'.")
            ep_idx = saved_mats.shape[0] - 1 if args.epoch is None else args.epoch
            if not (0 <= ep_idx < saved_mats.shape[0]):
                raise ValueError(
                    f"--epoch {ep_idx} out of range [0, {saved_mats.shape[0] - 1}] for {ckpt_path}"
                )
            sim_matrix = saved_mats[ep_idx].cpu().numpy()
        elif args.epoch is not None:
            saved_mats = ckpt.get("sim_matrices_per_epoch")
            if saved_mats is None:
                raise ValueError(
                    f"{ckpt_path} does not contain 'sim_matrices_per_epoch' "
                    "required for --epoch."
                )
            if not (0 <= args.epoch < saved_mats.shape[0]):
                raise ValueError(
                    f"--epoch {args.epoch} out of range [0, {saved_mats.shape[0] - 1}] "
                    f"for {ckpt_path}"
                )
            sim_matrix = saved_mats[args.epoch].cpu().numpy()
        else:
            if df is None:
                df = pd.read_csv(args.data)
            tokenizer_name = ckpt.get("tokenizer_name", "Qwen/Qwen2.5-7B")
            if tokenizer_name not in token_cache:
                token_cache[tokenizer_name] = build_model_token_weights(
                    df, models, tokenizer_name
                )
            active_ids, weights = token_cache[tokenizer_name]
            sim_matrix = compute_sim_from_embedder(ckpt, active_ids, weights)

        try:
            display_path = str(ckpt_path.relative_to(ROOT_DIR))
        except ValueError:
            display_path = str(ckpt_path)
        off_diag = sim_matrix[~np.eye(len(models), dtype=bool)]
        split_note = f" [{args.split}]" if is_exp3 else ""
        print(
            f"Loaded {display_path}{split_note} | "
            f"off_diag mean={off_diag.mean():.4f} min={off_diag.min():.4f} max={off_diag.max():.4f}"
        )

        title = format_title(ckpt_path, ckpt, args.epoch)
        if is_exp3:
            title = f"{title} | split={args.split}"
        plot_heatmap(sim_matrix, models, title)

        if "history" in ckpt and ckpt["history"]:
            runs_with_history.append((label, ckpt["history"]))

    if args.curves:
        plot_training_curves(runs_with_history)

    plt.show()


if __name__ == "__main__":
    main()
