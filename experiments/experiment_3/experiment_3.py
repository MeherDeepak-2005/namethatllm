"""Experiment #3: Train an embedding layer on aggregated_train.csv with a
leak-free prompt_id-grouped train/val split to measure generalization across
all 18 LLMs (train vs val cosine similarity, sibling/non-sibling separation,
and per-model train->val centroid alignment).

Supports Adam, AdamW, and Muon optimizers.
Saves checkpoints to models/experiment_3/ and plots to plots/experiment_3/.
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "aggregated_train.csv"
MODELS_DIR = ROOT_DIR / "models" / "experiment_3"
PLOTS_DIR = ROOT_DIR / "plots" / "experiment_3"
CACHE_DIR = MODELS_DIR / ".cache"

TOKENIZER_NAME = "Qwen/Qwen2.5-7B"
EMBED_DIM = 768
SEED = 42
SPLIT_SEED = 42
VAL_FRAC = 0.2
EPOCHS = 50
ADAM_DEFAULT_LR = 1e-2
MUON_DEFAULT_LR = 2e-1
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5
WEIGHT_DECAY = 0.0
ADAMW_DEFAULT_WEIGHT_DECAY = 1e-2
TOKENIZE_CHUNK_SIZE = 4096

PROBE_PAIRS: List[Tuple[str, str]] = [
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "gemini-3.1-pro-preview"),
    ("gpt-5.5", "kimi-k3"),
]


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


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration to compute the zeroth power / orthogonalization of 2D G."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon - MomentUm Orthogonalized by Newton-schulz (Keller Jordan et al.)."""

    def __init__(
        self,
        params,
        lr: float = MUON_DEFAULT_LR,
        momentum: float = MUON_MOMENTUM,
        nesterov: bool = True,
        ns_steps: int = MUON_NS_STEPS,
        weight_decay: float = WEIGHT_DECAY,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon expects 2D parameters, got shape {tuple(p.shape)}"
                    )

                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                g_orth_in = g.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(g_orth_in, steps=ns_steps)

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(update, alpha=-lr * scale)

        return loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #3: Train nn.Embedding on aggregated_train.csv with a "
            "prompt_id-grouped train/val split to evaluate generalization."
        )
    )
    parser.add_argument(
        "--optimizer",
        type=str.lower,
        choices=["adam", "adamw", "muon"],
        default="adam",
        help="Optimizer to use: 'adam', 'adamw', or 'muon' (default: adam)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Number of full-train training epochs (default: {EPOCHS})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=(
            f"Learning rate (default: {ADAM_DEFAULT_LR} for adam/adamw, "
            f"{MUON_DEFAULT_LR} for muon)"
        ),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help=(
            f"Weight decay (default: {ADAMW_DEFAULT_WEIGHT_DECAY} for adamw, "
            f"{WEIGHT_DECAY} for adam/muon)"
        ),
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=MUON_MOMENTUM,
        help=f"Momentum for Muon (default: {MUON_MOMENTUM})",
    )
    parser.add_argument(
        "--ns-steps",
        type=int,
        default=MUON_NS_STEPS,
        help=f"Newton-Schulz orthogonalization steps for Muon (default: {MUON_NS_STEPS})",
    )
    parser.add_argument(
        "--no-nesterov",
        action="store_true",
        help="Disable Nesterov momentum in Muon",
    )
    parser.add_argument(
        "--val-mode",
        type=str.lower,
        choices=["prompt_group", "official"],
        default="prompt_group",
        help=(
            "Validation split strategy: 'prompt_group' holds out --val-frac of "
            "prompt_id groups across both official & external data (keeping "
            "flag_near_train_prompt rows in train); 'official' trains on external "
            "non-near-duplicate rows and validates on all 2,699 official rows "
            "(default: prompt_group)"
        ),
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=VAL_FRAC,
        help=f"Fraction of prompt_id groups held out for validation in prompt_group mode (default: {VAL_FRAC})",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=SPLIT_SEED,
        help=f"Random seed for deterministic train/val prompt split (default: {SPLIT_SEED})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed for embedding initialization (default: {SEED})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Re-tokenize aggregated_train.csv instead of loading cached token weight matrices",
    )
    parser.add_argument(
        "--out-embedder",
        type=Path,
        default=None,
        help="Output .pt path (default: models/experiment_3/<opt>_e<epochs>_<val_mode>_embedder.pt)",
    )
    parser.add_argument(
        "--out-plots-dir",
        type=Path,
        default=PLOTS_DIR,
        help=f"Directory for saved PNG plots (default: {PLOTS_DIR})",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive matplotlib windows after saving PNG plots",
    )
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(
    args: argparse.Namespace,
    active_weight: torch.nn.Parameter,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    lr = (
        args.lr
        if args.lr is not None
        else (MUON_DEFAULT_LR if args.optimizer == "muon" else ADAM_DEFAULT_LR)
    )

    if args.optimizer in ("adam", "adamw"):
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = (
            args.weight_decay
            if args.weight_decay is not None
            else (
                ADAMW_DEFAULT_WEIGHT_DECAY
                if args.optimizer == "adamw"
                else WEIGHT_DECAY
            )
        )
        opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
        opt = opt_cls(
            [active_weight],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        opt_params: Dict[str, Any] = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        return opt, opt_params

    if args.optimizer == "muon":
        nesterov = not args.no_nesterov
        weight_decay = (
            args.weight_decay if args.weight_decay is not None else WEIGHT_DECAY
        )
        opt = Muon(
            [active_weight],
            lr=lr,
            momentum=args.momentum,
            nesterov=nesterov,
            ns_steps=args.ns_steps,
            weight_decay=weight_decay,
        )
        opt_params = {
            "lr": lr,
            "momentum": args.momentum,
            "nesterov": nesterov,
            "ns_steps": args.ns_steps,
            "weight_decay": weight_decay,
            "aspect_scale": max(1.0, active_weight.size(0) / active_weight.size(1)) ** 0.5,
        }
        return opt, opt_params

    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def build_prompt_grouped_split(
    df: pd.DataFrame,
    val_mode: str,
    val_frac: float,
    split_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks (train_mask, val_mask, official_val_mask) with zero
    prompt_id overlap between train and val.
    """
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

        # Split official prompts deterministically
        off_prompts = np.array(sorted(set(prompts[is_official])))
        rng.shuffle(off_prompts)
        n_off_val = max(1, int(round(len(off_prompts) * val_frac)))
        val_off_set = set(off_prompts[:n_off_val].tolist())

        # Any external prompt containing a flag_near_train_prompt row stays in train
        # so near-duplicate official prompts never leak into validation.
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


def accumulate_split_weights(
    df: pd.DataFrame,
    mask: np.ndarray,
    models: List[str],
    tokenizer: Tokenizer,
    split_label: str,
) -> Tuple[List[Dict[int, float]], Dict[str, int]]:
    """Stream tokenization in chunks for a split and compute exact per-model
    token weight dicts (equivalent to mean-pooling tokens per text, then texts
    per model).
    """
    sub_df = df.loc[mask, ["model", "text"]]
    model_to_idx = {m: i for i, m in enumerate(models)}

    # Count non-empty rows per model in a streaming pass while summing token inverse-lengths
    raw_sums: List[Dict[int, float]] = [defaultdict(float) for _ in models]
    non_empty_counts = [0] * len(models)

    texts_all = sub_df["text"].astype(str).tolist()
    model_indices = [model_to_idx[m] for m in sub_df["model"].tolist()]
    total = len(texts_all)

    t0 = time.perf_counter()
    for start in range(0, total, TOKENIZE_CHUNK_SIZE):
        end = min(start + TOKENIZE_CHUNK_SIZE, total)
        encodings = tokenizer.encode_batch(texts_all[start:end])
        for enc, m_idx in zip(encodings, model_indices[start:end]):
            ids = enc.ids
            L = len(ids)
            if L == 0:
                continue
            non_empty_counts[m_idx] += 1
            inv_L = 1.0 / L
            target = raw_sums[m_idx]
            for tid in ids:
                target[tid] += inv_L

        if end == total or (start // TOKENIZE_CHUNK_SIZE) % 20 == 19:
            elapsed = time.perf_counter() - t0
            print(
                f"  Tokenized {split_label:12s}: {end:7,d}/{total:7,d} rows "
                f"({elapsed:.1f}s)"
            )

    weight_maps: List[Dict[int, float]] = []
    per_model_counts: Dict[str, int] = {}
    for m_idx, m_name in enumerate(models):
        cnt = non_empty_counts[m_idx]
        per_model_counts[m_name] = cnt
        if cnt > 0:
            inv_cnt = 1.0 / cnt
            weight_maps.append({tid: val * inv_cnt for tid, val in raw_sums[m_idx].items()})
        else:
            weight_maps.append({})

    return weight_maps, per_model_counts


def load_or_build_dataset_cache(
    val_mode: str,
    val_frac: float,
    split_seed: int,
    use_cache: bool,
) -> Dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vf_tag = f"{val_frac:.3f}".replace(".", "p")
    cache_path = CACHE_DIR / f"weights_{val_mode}_vf{vf_tag}_s{split_seed}.pt"

    if use_cache and cache_path.exists():
        print(f"Loading cached tokenized split weights from {cache_path}")
        try:
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(cache_path, map_location="cpu")

    print(f"Reading {DATA_PATH} and building leak-free '{val_mode}' split...")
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

    train_maps, train_counts = accumulate_split_weights(
        df, train_mask, models, tokenizer, "train"
    )
    val_maps, val_counts = accumulate_split_weights(
        df, val_mask, models, tokenizer, "val"
    )

    for m in models:
        assert train_counts[m] > 0, f"Model {m} has 0 train rows!"
        assert val_counts[m] > 0, f"Model {m} has 0 val rows!"

    has_official_val = int(official_val_mask.sum()) > 0
    official_val_maps: Optional[List[Dict[int, float]]] = None
    official_val_counts: Dict[str, int] = {}
    if has_official_val:
        if val_mode == "official":
            official_val_maps = val_maps
            official_val_counts = dict(val_counts)
        else:
            official_val_maps, official_val_counts = accumulate_split_weights(
                df, official_val_mask, models, tokenizer, "official_val"
            )
            if any(official_val_counts[m] == 0 for m in models):
                official_val_maps = None

    active_ids_set = set()
    for w_map in train_maps + val_maps:
        active_ids_set.update(w_map.keys())
    if official_val_maps is not None:
        for w_map in official_val_maps:
            active_ids_set.update(w_map.keys())

    active_token_ids = sorted(active_ids_set)
    tid_to_col = {tid: col for col, tid in enumerate(active_token_ids)}
    n_models = len(models)
    n_active = len(active_token_ids)

    def to_matrix(maps: List[Dict[int, float]]) -> torch.Tensor:
        mat = torch.zeros((n_models, n_active), dtype=torch.float32)
        for r, w_map in enumerate(maps):
            for tid, w in w_map.items():
                mat[r, tid_to_col[tid]] = w
        return mat

    train_weights = to_matrix(train_maps)
    val_weights = to_matrix(val_maps)
    official_val_weights = (
        to_matrix(official_val_maps) if official_val_maps is not None else None
    )

    train_active_tokens = set()
    for w_map in train_maps:
        train_active_tokens.update(w_map.keys())
    val_active_tokens = set()
    for w_map in val_maps:
        val_active_tokens.update(w_map.keys())

    split_stats: Dict[str, Any] = {
        "val_mode": val_mode,
        "val_frac": val_frac,
        "split_seed": split_seed,
        "total_rows_csv": int(len(df)),
        "train_rows": int(sum(train_counts.values())),
        "val_rows": int(sum(val_counts.values())),
        "official_val_rows": int(sum(official_val_counts.values())),
        "train_unique_prompts": int(len(train_prompts)),
        "val_unique_prompts": int(len(val_prompts)),
        "prompt_overlap": overlap,
        "train_unique_tokens": int(len(train_active_tokens)),
        "val_unique_tokens": int(len(val_active_tokens)),
        "val_unseen_tokens": int(len(val_active_tokens - train_active_tokens)),
        "per_model_train_rows": train_counts,
        "per_model_val_rows": val_counts,
        "per_model_official_val_rows": official_val_counts,
    }

    payload = {
        "models": models,
        "vocab_size": vocab_size,
        "active_token_ids": torch.tensor(active_token_ids, dtype=torch.long),
        "train_weights": train_weights,
        "val_weights": val_weights,
        "official_val_weights": official_val_weights,
        "split_stats": split_stats,
    }
    torch.save(payload, cache_path)
    print(f"Saved tokenized split weight cache to {cache_path}")
    return payload


def build_pair_masks(models: List[str], device: torch.device) -> Dict[str, torch.Tensor]:
    n = len(models)
    fams = [family_of(m) for m in models]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=device)
    sib = torch.zeros((n, n), dtype=torch.bool, device=device)
    nonsib = torch.zeros((n, n), dtype=torch.bool, device=device)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if fams[i] == fams[j]:
                sib[i, j] = True
            else:
                nonsib[i, j] = True
    return {"off_diag": off_diag, "sib": sib, "nonsib": nonsib}


def compute_normalized_and_sim(
    active_weight: torch.Tensor,
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    emb_matrix = weights @ active_weight  # (18, EMBED_DIM)
    emb_norm = F.normalize(emb_matrix, p=2, dim=1)
    sim_tensor = emb_norm @ emb_norm.T  # (18, 18)
    return emb_norm, sim_tensor


def summarize_sim(
    sim_tensor: torch.Tensor,
    masks: Dict[str, torch.Tensor],
    model_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    loss_val = float(sim_tensor.mean(dim=1).sum().item())
    off = sim_tensor[masks["off_diag"]]
    sib = sim_tensor[masks["sib"]]
    nonsib = sim_tensor[masks["nonsib"]]
    sib_mean = float(sib.mean().item())
    nonsib_mean = float(nonsib.mean().item())

    probes: Dict[str, float] = {}
    for a, b in PROBE_PAIRS:
        if a in model_to_idx and b in model_to_idx:
            probes[f"{a} vs {b}"] = float(
                sim_tensor[model_to_idx[a], model_to_idx[b]].item()
            )

    return {
        "loss": loss_val,
        "off_diag_mean": float(off.mean().item()),
        "off_diag_std": float(off.std().item()),
        "off_diag_min": float(off.min().item()),
        "off_diag_max": float(off.max().item()),
        "off_diag_rms": float(torch.sqrt((off * off).mean()).item()),
        "sib_mean": sib_mean,
        "nonsib_mean": nonsib_mean,
        "gap": sib_mean - nonsib_mean,
        "probes": probes,
    }


def compute_cross_alignment(
    train_emb_norm: torch.Tensor,
    val_emb_norm: torch.Tensor,
    models: List[str],
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute (18, 18) cross-similarity matrix U_val @ U_train.T where entry
    (i, j) is cosine similarity between val centroid i and train centroid j.
    """
    cross = val_emb_norm @ train_emb_norm.T  # (18, 18)
    diag = torch.diag(cross)
    preds = cross.argmax(dim=1)
    targets = torch.arange(len(models), device=cross.device)
    top1_hits = int((preds == targets).sum().item())

    self_sim_by_model = {
        models[i]: float(diag[i].item()) for i in range(len(models))
    }
    return cross, {
        "self_sim_by_model": self_sim_by_model,
        "self_sim_mean": float(diag.mean().item()),
        "self_sim_min": float(diag.min().item()),
        "top1_hits": top1_hits,
        "top1_acc": top1_hits / len(models),
    }


def save_experiment_plots(
    train_sim: np.ndarray,
    val_sim: np.ndarray,
    models: List[str],
    history: List[Dict[str, Any]],
    opt_name: str,
    optimizer_params: Dict[str, Any],
    epochs: int,
    val_mode: str,
    split_stats: Dict[str, Any],
    out_plots_dir: Path,
    show: bool,
) -> Tuple[Path, Path]:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_plots_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{opt_name}_e{epochs}_{val_mode}"
    heatmap_path = out_plots_dir / f"{stem}_train_val_heatmaps.png"
    curves_path = out_plots_dir / f"{stem}_curves.png"

    model_ids = list(range(len(models)))
    off_mask = ~np.eye(len(models), dtype=bool)
    vmin = float(min(train_sim[off_mask].min(), val_sim[off_mask].min()))
    vmax = 1.0
    mid = (vmin + vmax) / 2.0

    # 1. Side-by-side Train vs Val 18x18 heatmaps + legend
    fig, (ax_tr, ax_va, ax_leg) = plt.subplots(
        1, 3, figsize=(23, 9.5), gridspec_kw={"width_ratios": [3.0, 3.0, 1.15]}
    )
    for ax, mat, split_title in [
        (ax_tr, train_sim, f"TRAIN ({split_stats['train_rows']:,d} rows)"),
        (ax_va, val_sim, f"VAL ({split_stats['val_rows']:,d} rows, unseen prompts)"),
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

    lr = optimizer_params["lr"]
    wd = optimizer_params.get("weight_decay", 0.0)
    fig.suptitle(
        f"Experiment #3 (aggregated_train.csv, {val_mode}) — "
        f"{opt_name.upper()}(lr={lr}, wd={wd}) | {epochs} epochs",
        fontsize=12.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(heatmap_path, dpi=180, bbox_inches="tight")
    if not show:
        plt.close(fig)

    # 2. Training & Generalization Curves (2x2)
    ep = [h["epoch"] for h in history]
    fig2, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_loss, ax_fam, ax_align, ax_bar = axes.flat

    ax_loss.plot(ep, [h["train_loss"] for h in history], label="Train Loss", linewidth=2)
    ax_loss.plot(ep, [h["val_loss"] for h in history], label="Val Loss", linewidth=2, linestyle="--")
    if history[0].get("official_val_loss") is not None:
        ax_loss.plot(
            ep,
            [h["official_val_loss"] for h in history],
            label="Official-Val Loss",
            linewidth=1.5,
            linestyle=":",
        )
    ax_loss.set_title("Loss: Train vs Held-Out Val")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8.5)

    ax_fam.plot(ep, [h["train_sib_mean"] for h in history], label="Train Siblings", linewidth=2)
    ax_fam.plot(ep, [h["val_sib_mean"] for h in history], label="Val Siblings", linewidth=2, linestyle="--")
    ax_fam.plot(ep, [h["train_nonsib_mean"] for h in history], label="Train Non-Siblings", linewidth=2)
    ax_fam.plot(ep, [h["val_nonsib_mean"] for h in history], label="Val Non-Siblings", linewidth=2, linestyle="--")
    ax_fam.set_title("Sibling vs Non-Sibling Mean Similarity")
    ax_fam.set_xlabel("Epoch")
    ax_fam.set_ylabel("Cosine Similarity")
    ax_fam.grid(True, alpha=0.3)
    ax_fam.legend(fontsize=8)

    ax_align.plot(
        ep,
        [h["train_val_self_mean"] for h in history],
        label="Mean cos(u_train, u_val)",
        linewidth=2,
    )
    ax_align.plot(
        ep,
        [h["train_val_self_min"] for h in history],
        label="Min cos(u_train, u_val)",
        linewidth=1.5,
        linestyle="--",
    )
    ax_align.plot(
        ep,
        [h["train_val_top1_acc"] for h in history],
        label="Val->Train Top-1 Acc (out of 18)",
        linewidth=2,
        linestyle=":",
    )
    ax_align.set_title("Train-to-Val Centroid Generalization")
    ax_align.set_xlabel("Epoch")
    ax_align.set_ylabel("Score")
    ax_align.set_ylim(-0.2, 1.05)
    ax_align.grid(True, alpha=0.3)
    ax_align.legend(fontsize=8)

    final_self = history[-1]["train_val_self_sim"]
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
    ax_bar.set_title(f"Per-Model Generalization cos(u_train, u_val) @ Epoch {epochs}")
    ax_bar.set_xlabel("Cosine Similarity (higher = generalizes better)")
    ax_bar.set_xlim(min(0.0, min(bar_vals) - 0.05), 1.05)
    ax_bar.grid(True, axis="x", alpha=0.3)
    ax_bar.tick_params(axis="y", labelsize=8)

    fig2.suptitle(
        f"Experiment #3 Generalization Diagnostics — "
        f"{opt_name.upper()}(lr={lr}, wd={wd}) | {val_mode} | {epochs} epochs",
        fontsize=12.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig2.savefig(curves_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig2)

    return heatmap_path, curves_path


def main() -> None:
    args = parse_args()
    epochs: int = args.epochs
    seed: int = args.seed
    opt_name: str = args.optimizer

    if epochs < 0:
        raise ValueError(f"--epochs must be >= 0, got {epochs}")

    out_embedder: Path = args.out_embedder or (
        MODELS_DIR / f"{opt_name}_e{epochs}_{args.val_mode}_embedder.pt"
    )

    cache = load_or_build_dataset_cache(
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
    )
    models: List[str] = cache["models"]
    vocab_size: int = int(cache["vocab_size"])
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    split_stats: Dict[str, Any] = cache["split_stats"]
    model_to_idx = {name: idx for idx, name in enumerate(models)}

    device = get_device()
    train_weights = cache["train_weights"].to(device)
    val_weights = cache["val_weights"].to(device)
    official_val_weights = (
        cache["official_val_weights"].to(device)
        if cache["official_val_weights"] is not None
        else None
    )

    torch.manual_seed(seed)
    embedder = torch.nn.Embedding(vocab_size, EMBED_DIM)
    active_weight = torch.nn.Parameter(
        embedder.weight.data[active_token_ids].clone().to(device)
    )
    optimizer, optimizer_params = build_optimizer(args, active_weight)
    masks = build_pair_masks(models, device)

    print(f"\nTokenizer: {TOKENIZER_NAME} (vocab_size={vocab_size})")
    print(
        f"Embedder:  Trainable nn.Embedding({vocab_size}, {EMBED_DIM}) "
        f"({len(active_token_ids):,d} active tokens), seed={seed}, device={device}"
    )
    print(
        f"Split:     mode={args.val_mode}, train={split_stats['train_rows']:,d} rows "
        f"({split_stats['train_unique_prompts']:,d} prompts), "
        f"val={split_stats['val_rows']:,d} rows "
        f"({split_stats['val_unique_prompts']:,d} prompts), "
        f"official_val={split_stats['official_val_rows']:,d} rows, "
        f"prompt_overlap={split_stats['prompt_overlap']}, "
        f"val_unseen_tokens={split_stats['val_unseen_tokens']:,d}"
    )
    print(
        f"Training:  optimizer={opt_name}, params={optimizer_params}, "
        f"epochs={epochs}, loss=train_sim.mean(dim=1).sum()\n"
    )

    w = max(2, len(str(epochs)))
    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []

    def evaluate_and_record(
        epoch_idx: int,
        prev_train_loss: Optional[float],
        prev_val_loss: Optional[float],
        prev_train_emb: Optional[torch.Tensor],
        grad_norm: Optional[float],
        update_norm: Optional[float],
        step_time: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        with torch.no_grad():
            tr_emb, tr_sim = compute_normalized_and_sim(active_weight, train_weights)
            va_emb, va_sim = compute_normalized_and_sim(active_weight, val_weights)

            tr_s = summarize_sim(tr_sim, masks, model_to_idx)
            va_s = summarize_sim(va_sim, masks, model_to_idx)

            off_s: Optional[Dict[str, Any]] = None
            if official_val_weights is not None:
                _, off_sim = compute_normalized_and_sim(
                    active_weight, official_val_weights
                )
                off_s = summarize_sim(off_sim, masks, model_to_idx)
                official_val_sim_per_epoch.append(off_sim.detach().cpu().clone())

            cross_sim, align = compute_cross_alignment(tr_emb, va_emb, models)

            if prev_train_emb is not None:
                emb_shifts = (tr_emb - prev_train_emb).norm(dim=1)
                emb_shift_mean = float(emb_shifts.mean().item())
                emb_shift_max = float(emb_shifts.max().item())
            else:
                emb_shift_mean = 0.0
                emb_shift_max = 0.0

            d_tr = 0.0 if prev_train_loss is None else (tr_s["loss"] - prev_train_loss)
            d_va = 0.0 if prev_val_loss is None else (va_s["loss"] - prev_val_loss)

            train_sim_per_epoch.append(tr_sim.detach().cpu().clone())
            val_sim_per_epoch.append(va_sim.detach().cpu().clone())
            cross_sim_per_epoch.append(cross_sim.detach().cpu().clone())

            rec: Dict[str, Any] = {
                "epoch": epoch_idx,
                # Train
                "train_loss": tr_s["loss"],
                "delta_train_loss": d_tr,
                "train_off_diag_mean": tr_s["off_diag_mean"],
                "train_off_diag_std": tr_s["off_diag_std"],
                "train_off_diag_min": tr_s["off_diag_min"],
                "train_off_diag_max": tr_s["off_diag_max"],
                "train_off_diag_rms": tr_s["off_diag_rms"],
                "train_sib_mean": tr_s["sib_mean"],
                "train_nonsib_mean": tr_s["nonsib_mean"],
                "train_gap": tr_s["gap"],
                "train_probes": tr_s["probes"],
                # Val
                "val_loss": va_s["loss"],
                "delta_val_loss": d_va,
                "val_off_diag_mean": va_s["off_diag_mean"],
                "val_off_diag_std": va_s["off_diag_std"],
                "val_off_diag_min": va_s["off_diag_min"],
                "val_off_diag_max": va_s["off_diag_max"],
                "val_off_diag_rms": va_s["off_diag_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "val_nonsib_mean": va_s["nonsib_mean"],
                "val_gap": va_s["gap"],
                "val_probes": va_s["probes"],
                # Official-Val
                "official_val_loss": off_s["loss"] if off_s else None,
                "official_val_off_diag_mean": off_s["off_diag_mean"] if off_s else None,
                "official_val_sib_mean": off_s["sib_mean"] if off_s else None,
                "official_val_nonsib_mean": off_s["nonsib_mean"] if off_s else None,
                "official_val_gap": off_s["gap"] if off_s else None,
                # Generalization
                "gen_gap_loss": va_s["loss"] - tr_s["loss"],
                "train_val_self_sim": align["self_sim_by_model"],
                "train_val_self_mean": align["self_sim_mean"],
                "train_val_self_min": align["self_sim_min"],
                "train_val_top1_hits": align["top1_hits"],
                "train_val_top1_acc": align["top1_acc"],
                # Optimizer step diagnostics
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "weight_norm": float(active_weight.detach().norm().item()),
                "emb_shift_mean": emb_shift_mean,
                "emb_shift_max": emb_shift_max,
                "step_time_sec": step_time,
                # Compatibility aliases (matching experiment_2 history keys on val)
                "loss": va_s["loss"],
                "delta_loss": d_va,
                "off_diag_mean": va_s["off_diag_mean"],
                "off_diag_min": va_s["off_diag_min"],
                "off_diag_max": va_s["off_diag_max"],
                "probes": va_s["probes"],
            }
            history.append(rec)

            off_str = (
                f" | off_val={off_s['loss']:.4f}" if off_s is not None else ""
            )
            upd_str = f" | upd={update_norm:.2f}" if update_norm is not None else ""
            print(
                f"Epoch {epoch_idx:{w}d}/{epochs:{w}d} | "
                f"tr_loss={tr_s['loss']:8.5f} va_loss={va_s['loss']:8.5f}"
                f"{off_str} | "
                f"va_sib={va_s['sib_mean']:+.3f} va_nsib={va_s['nonsib_mean']:+.3f} | "
                f"align={align['self_sim_mean']:+.3f} top1={align['top1_hits']:2d}/18"
                f"{upd_str}"
            )
            return tr_emb, tr_sim, va_sim, tr_s["loss"], va_s["loss"]

    prev_tr_emb, last_tr_sim, last_va_sim, prev_tr_loss, prev_va_loss = (
        evaluate_and_record(
            epoch_idx=0,
            prev_train_loss=None,
            prev_val_loss=None,
            prev_train_emb=None,
            grad_norm=None,
            update_norm=None,
            step_time=0.0,
        )
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        _, tr_sim_tensor = compute_normalized_and_sim(active_weight, train_weights)
        loss = tr_sim_tensor.mean(dim=1).sum()
        loss.backward()

        grad_norm = float(active_weight.grad.detach().norm().item())
        prev_weight = active_weight.detach().clone()
        optimizer.step()
        step_time = time.perf_counter() - t0

        with torch.no_grad():
            update_norm = float((active_weight.detach() - prev_weight).norm().item())
            del prev_weight

        prev_tr_emb, last_tr_sim, last_va_sim, prev_tr_loss, prev_va_loss = (
            evaluate_and_record(
                epoch_idx=epoch,
                prev_train_loss=prev_tr_loss,
                prev_val_loss=prev_va_loss,
                prev_train_emb=prev_tr_emb,
                grad_norm=grad_norm,
                update_norm=update_norm,
                step_time=step_time,
            )
        )

    # Scatter trained active rows back into full CPU nn.Embedding and save checkpoint
    embedder.weight.data[active_token_ids] = active_weight.detach().cpu()
    out_embedder.parent.mkdir(parents=True, exist_ok=True)

    train_stack = torch.stack(train_sim_per_epoch, dim=0)
    val_stack = torch.stack(val_sim_per_epoch, dim=0)
    cross_stack = torch.stack(cross_sim_per_epoch, dim=0)
    official_val_stack = (
        torch.stack(official_val_sim_per_epoch, dim=0)
        if official_val_sim_per_epoch
        else None
    )

    checkpoint: Dict[str, Any] = {
        "state_dict": embedder.state_dict(),
        "experiment": "experiment_3",
        "dataset": str(DATA_PATH.name),
        "val_mode": args.val_mode,
        "val_frac": args.val_frac,
        "split_seed": args.split_seed,
        "split_stats": split_stats,
        "tokenizer_name": TOKENIZER_NAME,
        "vocab_size": vocab_size,
        "embed_dim": EMBED_DIM,
        "active_token_count": int(len(active_token_ids)),
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "optimizer": opt_name,
        "optimizer_params": optimizer_params,
        "loss_name": "train_sim.mean(dim=1).sum()",
        "models": models,
        "history": history,
        "train_sim_matrices_per_epoch": train_stack,
        "val_sim_matrices_per_epoch": val_stack,
        "official_val_sim_matrices_per_epoch": official_val_stack,
        "train_val_cross_sim_per_epoch": cross_stack,
        # Default alias for visualize.py
        "sim_matrices_per_epoch": val_stack,
        "cli_args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    }
    torch.save(checkpoint, out_embedder)

    train_np = last_tr_sim.cpu().numpy()
    val_np = last_va_sim.cpu().numpy()

    heatmap_path, curves_path = save_experiment_plots(
        train_sim=train_np,
        val_sim=val_np,
        models=models,
        history=history,
        opt_name=opt_name,
        optimizer_params=optimizer_params,
        epochs=epochs,
        val_mode=args.val_mode,
        split_stats=split_stats,
        out_plots_dir=args.out_plots_dir,
        show=args.show,
    )

    print("\nPer-Model Generalization cos(u_train, u_val) @ Final Epoch (lowest -> highest):")
    for m_name, sim_v in sorted(
        history[-1]["train_val_self_sim"].items(), key=lambda kv: kv[1]
    ):
        print(f"  {m_name:24s} ({family_of(m_name):6s}): {sim_v:+.4f}")

    print(f"\nSaved checkpoint to:      {out_embedder}")
    print(f"Saved Train/Val heatmaps: {heatmap_path}")
    print(f"Saved curves plot:        {curves_path}")


if __name__ == "__main__":
    main()
