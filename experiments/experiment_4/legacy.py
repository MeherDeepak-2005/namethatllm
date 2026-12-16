"""Experiment #4: Compare 7 loss functions with the exact same single nn.Embedding
layer (151,665 x 768, Qwen/Qwen2.5-7B tokenizer) and changeable optimizer
(Adam or AdamW) on a leak-free prompt_id-grouped split of aggregated_train.csv.

Losses implemented (all share the single nn.Embedding architecture):
  Centroid-level (corpus mean-of-means, 1 full-batch step/epoch):
    1. centroid_sum      : Experiment #3 baseline: S.mean(dim=1).sum() = ||sum u_i||^2 / K
    2. centroid_etf_sq   : Off-diagonal squared error against Simplex ETF target (-1/(K-1))
    3. centroid_logsumexp: Temperature-scaled LogSumExp repulsion (hard-pair focus)

  Per-text (mini-batch over individual passages):
    4. etf_dr            : BirdCLEF Frozen Simplex ETF + Dot-Regression loss (Yang et al. 2022)
    5. supcon            : Prompt-grouped Supervised Contrastive loss (Khosla et al. 2020)
    6. cosface           : Large-Margin Cosine loss (training-only prototype head; only embedding saved)
    7. fisher            : Fisher Discriminant loss (within-class passage compactness + between-class ETF)

Examples:
    python experiments/experiment_4/legacy.py --loss etf_dr --optimizer adamw --epochs 40 --patience 5
    python experiments/experiment_4/legacy.py --loss all --optimizer adamw --patience 5
    python experiments/experiment_4/legacy.py --loss centroid_etf_sq --optimizer adamw --epochs 100
"""

import argparse
import math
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
MODELS_DIR = ROOT_DIR / "models" / "experiment_4"
PLOTS_DIR = ROOT_DIR / "plots" / "experiment_4"
CACHE_DIR = MODELS_DIR / ".cache"

TOKENIZER_NAME = "Qwen/Qwen2.5-7B"
EMBED_DIM = 768
SEED = 42
SPLIT_SEED = 42
VAL_FRAC = 0.2
TOKENIZE_CHUNK_SIZE = 4096

# Optimizer defaults (Adam / AdamW)
ADAM_DEFAULT_LR = 1e-2
WEIGHT_DECAY = 0.0
ADAMW_DEFAULT_WEIGHT_DECAY = 1e-2

CENTROID_DEFAULT_EPOCHS = 100
TEXT_DEFAULT_EPOCHS = 40
DEFAULT_PATIENCE = 5
DEFAULT_MIN_DELTA = 1e-4
DEFAULT_BATCH_SIZE = 2048
SUPCON_DEFAULT_BATCH_SIZE = 1024

CENTROID_LOSSES = ("centroid_sum", "centroid_etf_sq", "centroid_logsumexp")
TEXT_LOSSES = ("etf_dr", "etf_cosface", "etf_dr_cosface", "supcon", "cosface", "fisher")
FROZEN_ETF_LOSSES = ("etf_dr", "etf_cosface", "etf_dr_cosface")
ALL_LOSSES = CENTROID_LOSSES + TEXT_LOSSES

PROBE_PAIRS: List[Tuple[str, str]] = [
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "gemini-3.1-pro-preview"),
    ("gpt-5.5", "kimi-k3"),
    ("gpt-5.5", "qwen3.8-max"),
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


def build_simplex_etf(embed_dim: int, n_classes: int, seed: int) -> torch.Tensor:
    """Construct frozen Simplex ETF prototype matrix M of shape (embed_dim, n_classes).

    Matches BirdCLEF PerchUtils/ConvCLEF.py (SimpleLinearProbeETF):
      - Unit-norm columns: ||m_k||_2 = 1
      - Equiangular off-diagonal cosine: m_i^T m_j = -1 / (K - 1)
    """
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


def dr_loss(
    sim_scores: torch.Tensor,
    target_idx: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dot-Regression loss (Yang et al. 2022), identical to BirdCLEF ConvCLEF.dr_loss."""
    target_sim = sim_scores.gather(1, target_idx.unsqueeze(1)).squeeze(1)
    per_sample = 0.5 * (target_sim - 1.0).pow(2)
    if sample_weights is not None:
        return (per_sample * sample_weights).sum() / sample_weights.sum().clamp(
            min=1e-8
        )
    return per_sample.mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment #4: Train a single nn.Embedding with 7 different loss functions "
            "and changeable optimizer (adam, adamw) on aggregated_train.csv."
        )
    )
    parser.add_argument(
        "--loss",
        type=str.lower,
        choices=list(ALL_LOSSES) + ["all", "centroid", "text"],
        default="all",
        help=(
            "Loss function to run: one of "
            f"{list(ALL_LOSSES)}, 'centroid' (all 3 centroid losses), "
            "'text' (all 4 per-text losses), or 'all' (all 7, default)."
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str.lower,
        choices=["adam", "adamw"],
        default="adamw",
        help="Optimizer to use: 'adam' or 'adamw' (default: adamw)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=(
            "Override max epochs for all selected losses. If omitted, uses "
            f"--centroid-epochs ({CENTROID_DEFAULT_EPOCHS}) for centroid losses and "
            f"--text-epochs ({TEXT_DEFAULT_EPOCHS}) for per-text losses."
        ),
    )
    parser.add_argument(
        "--centroid-epochs",
        type=int,
        default=CENTROID_DEFAULT_EPOCHS,
        help=f"Default epochs for centroid losses (default: {CENTROID_DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--text-epochs",
        type=int,
        default=TEXT_DEFAULT_EPOCHS,
        help=f"Default max epochs for per-text losses (default: {TEXT_DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=(
            "Early stopping patience in epochs for per-text losses (restores best "
            f"validation checkpoint; 0 disables early stopping; default: {DEFAULT_PATIENCE})"
        ),
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=DEFAULT_MIN_DELTA,
        help=f"Minimum metric improvement to reset early stopping patience (default: {DEFAULT_MIN_DELTA})",
    )
    parser.add_argument(
        "--es-metric",
        type=str.lower,
        choices=["val_passage_macro_f1", "val_passage_top1_acc", "val_etf_m_macro_f1"],
        default="val_passage_macro_f1",
        help="Validation metric monitored for early stopping (default: val_passage_macro_f1)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            f"Mini-batch size for per-text losses (default: {DEFAULT_BATCH_SIZE}, "
            f"or {SUPCON_DEFAULT_BATCH_SIZE} for supcon)"
        ),
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=f"Learning rate (default: {ADAM_DEFAULT_LR} for adam/adamw)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help=(
            f"Weight decay (default: {ADAMW_DEFAULT_WEIGHT_DECAY} for adamw, "
            f"{WEIGHT_DECAY} for adam)"
        ),
    )
    # Loss-specific hyperparameters
    parser.add_argument(
        "--lse-tau",
        type=float,
        default=0.1,
        help="Temperature tau for centroid_logsumexp (default: 0.1)",
    )
    parser.add_argument(
        "--supcon-tau",
        type=float,
        default=0.1,
        help="Temperature tau for supcon (default: 0.1)",
    )
    parser.add_argument(
        "--cosface-scale",
        type=float,
        default=20.0,
        help="Logit scale s for cosface (default: 20.0)",
    )
    parser.add_argument(
        "--cosface-margin",
        type=float,
        default=0.2,
        help="Cosine margin m for cosface / etf_cosface / etf_dr_cosface (default: 0.2)",
    )
    parser.add_argument(
        "--etf-dr-weight",
        type=float,
        default=5.0,
        help="Weight on dr_loss term inside etf_dr_cosface (default: 5.0)",
    )
    parser.add_argument(
        "--fisher-between-weight",
        type=float,
        default=2.0,
        help="Weight on between-class ETF separation in fisher loss (default: 2.0)",
    )
    parser.add_argument(
        "--anchor-lambda",
        type=float,
        default=0.0,
        help=(
            "Optional L2 anchor weight toward initial embedding weights in etf_dr "
            "(inspired by BirdCLEF v2 L2 anchor; default: 0.0)"
        ),
    )
    parser.add_argument(
        "--class-balance",
        type=str.lower,
        choices=["none", "sampler", "loss_weight"],
        default="none",
        help=(
            "Class balancing for per-text losses: 'none' (natural distribution), "
            "'sampler' (BirdCLEF-style inverse-frequency WeightedRandomSampler with replacement), "
            "or 'loss_weight' (inverse-frequency per-sample loss weighting without oversampling). "
            "(default: none)"
        ),
    )
    parser.add_argument(
        "--max-class-weight",
        type=float,
        default=10.0,
        help="Cap on inverse-frequency class weight (matches BirdCLEF max_weight=10.0; default: 10.0)",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max gradient norm clipping for per-text losses (<=0 disables; default: 1.0)",
    )
    # Split & cache options (matching experiment_3.py)
    parser.add_argument(
        "--val-mode",
        type=str.lower,
        choices=["prompt_group", "official"],
        default="prompt_group",
        help="Validation split strategy (default: prompt_group)",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=VAL_FRAC,
        help=f"Held-out prompt fraction in prompt_group mode (default: {VAL_FRAC})",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=SPLIT_SEED,
        help=f"Random seed for deterministic train/val split (default: {SPLIT_SEED})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed for embedding initialization & batching (default: {SEED})",
    )
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
        help=(
            "Compute device. 'auto' uses CUDA/MPS for centroid losses and CUDA/CPU "
            "for per-text embedding_bag (fast native C++ on CPU when MPS lacks embedding_bag)."
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Rebuild tokenized passage & centroid cache from aggregated_train.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Directory to save checkpoints (default: {MODELS_DIR})",
    )
    parser.add_argument(
        "--out-plots-dir",
        type=Path,
        default=PLOTS_DIR,
        help=f"Directory to save per-run plots (default: {PLOTS_DIR})",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip any loss whose output checkpoint already exists.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show matplotlib windows interactively after saving PNGs",
    )
    return parser.parse_args()


def resolve_device(device_arg: str, paradigm: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if paradigm == "centroid" and torch.backends.mps.is_available():
        return torch.device("mps")
    # Per-text uses F.embedding_bag, which is not implemented on MPS in PyTorch 2.0
    # and runs ~10x faster natively on multi-core CPU than MPS index_add_.
    return torch.device("cpu")


def build_optimizer(
    args: argparse.Namespace,
    params: List[torch.nn.Parameter],
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    lr = args.lr if args.lr is not None else ADAM_DEFAULT_LR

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
            params,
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

    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def build_prompt_grouped_split(
    df: pd.DataFrame,
    val_mode: str,
    val_frac: float,
    split_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact same leak-free prompt_id-grouped split as experiment_3.py."""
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
        ext_prompts = np.array(sorted(set(prompts[~is_official]) - near_prompt_set))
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
) -> Tuple[
    List[List[int]], List[int], List[int], List[Dict[int, float]], Dict[str, int]
]:
    """Tokenize a split into raw token-id lists, labels, prompt group IDs, and
    exact centroid token weight maps (identical to experiment_3.py).
    """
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
    """Pack variable-length passages into a compact CSR dict with remapped active IDs."""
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
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vf_tag = f"{val_frac:.3f}".replace(".", "p")
    cache_path = CACHE_DIR / f"passages_{val_mode}_vf{vf_tag}_s{split_seed}.pt"

    if use_cache and cache_path.exists():
        print(f"Loading cached tokenized passages & weights from {cache_path}")
        try:
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(cache_path, map_location="cpu")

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
    n_models = len(models)
    n_active = len(active_token_ids)

    def to_matrix(maps: List[Dict[int, float]]) -> torch.Tensor:
        mat = torch.zeros((n_models, n_active), dtype=torch.float32)
        for r, w_map in enumerate(maps):
            for tid, w in w_map.items():
                mat[r, tid_to_col[tid]] = w
        return mat

    train_weights = to_matrix(tr_maps)
    val_weights = to_matrix(va_maps)
    official_val_weights = to_matrix(off_maps) if off_maps is not None else None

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
        "train_weights": train_weights,
        "val_weights": val_weights,
        "official_val_weights": official_val_weights,
        "train_csr": train_csr,
        "val_csr": val_csr,
        "official_val_csr": official_val_csr,
        "split_stats": split_stats,
    }
    torch.save(payload, cache_path)
    print(f"Saved passage & centroid cache to {cache_path}")
    return payload


def build_pair_masks(
    models: List[str], device: torch.device
) -> Dict[str, torch.Tensor]:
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
    emb_matrix = weights @ active_weight
    emb_norm = F.normalize(emb_matrix, p=2, dim=1)
    sim_tensor = emb_norm @ emb_norm.T
    return emb_norm, sim_tensor


def summarize_sim(
    sim_tensor: torch.Tensor,
    masks: Dict[str, torch.Tensor],
    model_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    centroid_sum_val = float(sim_tensor.mean(dim=1).sum().item())
    off = sim_tensor[masks["off_diag"]]
    sib = sim_tensor[masks["sib"]]
    nonsib = sim_tensor[masks["nonsib"]]
    sib_mean = float(sib.mean().item())
    nonsib_mean = float(nonsib.mean().item())
    K = sim_tensor.size(0)
    etf_target = -1.0 / (K - 1)
    etf_rms = float(torch.sqrt(((off - etf_target) ** 2).mean()).item())

    probes: Dict[str, float] = {}
    for a, b in PROBE_PAIRS:
        if a in model_to_idx and b in model_to_idx:
            probes[f"{a} vs {b}"] = float(
                sim_tensor[model_to_idx[a], model_to_idx[b]].item()
            )

    return {
        "centroid_sum": centroid_sum_val,
        "etf_rms": etf_rms,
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
    cross = val_emb_norm @ train_emb_norm.T
    diag = torch.diag(cross)
    preds = cross.argmax(dim=1)
    targets = torch.arange(len(models), device=cross.device)
    top1_hits = int((preds == targets).sum().item())
    self_sim_by_model = {models[i]: float(diag[i].item()) for i in range(len(models))}
    return cross, {
        "self_sim_by_model": self_sim_by_model,
        "self_sim_mean": float(diag.mean().item()),
        "self_sim_min": float(diag.min().item()),
        "top1_hits": top1_hits,
        "top1_acc": top1_hits / len(models),
    }


def slice_csr_batch(
    flat_ids: np.ndarray,
    offsets: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather a mini-batch of variable-length token ID lists for F.embedding_bag."""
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

    return (
        torch.from_numpy(batch_ids).to(device, non_blocking=True),
        torch.from_numpy(batch_offsets).to(device, non_blocking=True),
        torch.from_numpy(labels[indices].astype(np.int64)).to(
            device, non_blocking=True
        ),
    )


def build_prompt_grouped_order(
    prompt_gids: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return a row permutation where passages sharing the same prompt_id stay adjacent.

    Used by SupCon so cross-model answers to the exact same prompt land in the same
    mini-batch as hard negatives, forcing topic invariance.
    """
    n_groups = int(prompt_gids.max()) + 1
    group_perm = rng.permutation(n_groups)
    mapped = group_perm[prompt_gids]
    # Add tiny random jitter within each prompt group so model order varies per epoch
    keys = mapped.astype(np.float64) + rng.random(len(prompt_gids)) * 0.5
    return np.argsort(keys, kind="mergesort")


def embed_passages_mean(
    active_weight: torch.Tensor,
    batch_ids: torch.Tensor,
    batch_offsets: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool token embeddings per passage using F.embedding_bag (or index_add_ on MPS)."""
    if active_weight.device.type == "mps":
        B = batch_offsets.size(0)
        total = batch_ids.size(0)
        ends = torch.empty_like(batch_offsets)
        ends[:-1] = batch_offsets[1:]
        ends[-1] = total
        lengths = (ends - batch_offsets).to(torch.int32)
        row_idx = torch.arange(
            B, device=active_weight.device, dtype=torch.int32
        ).repeat_interleave(lengths)
        embs = active_weight[batch_ids]
        out = torch.zeros(
            (B, active_weight.size(1)),
            device=active_weight.device,
            dtype=active_weight.dtype,
        )
        out.index_add_(0, row_idx.long(), embs)
        return out / lengths.clamp(min=1).float().unsqueeze(1)

    return F.embedding_bag(
        batch_ids,
        active_weight,
        batch_offsets,
        mode="mean",
    )


@torch.no_grad()
def eval_passage_nearest_centroid(
    active_weight: torch.Tensor,
    train_centroids: torch.Tensor,
    csr: Dict[str, torch.Tensor],
    batch_size: int = 4096,
) -> Dict[str, float]:
    """Quick single-text nearest-train-centroid Top-1 accuracy & mean compactness."""
    flat_ids = csr["flat_ids"].numpy()
    offsets = csr["offsets"].numpy()
    labels_np = csr["labels"].numpy()
    n = len(labels_np)
    device = active_weight.device
    centroids_T = train_centroids.T  # (D, 18)

    correct = 0
    compact_sum = 0.0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx = np.arange(start, end)
        b_ids, b_off, b_y = slice_csr_batch(flat_ids, offsets, labels_np, idx, device)
        h = embed_passages_mean(active_weight, b_ids, b_off)
        z = F.normalize(h, p=2, dim=1)
        sims = z @ centroids_T  # (B, 18)
        preds = sims.argmax(dim=1)
        correct += int((preds == b_y).sum().item())
        compact_sum += float(sims.gather(1, b_y.unsqueeze(1)).sum().item())

    return {
        "top1_acc": correct / max(1, n),
        "compactness": compact_sum / max(1, n),
    }


def compute_centroid_loss(
    loss_key: str,
    sim_tensor: torch.Tensor,
    masks: Dict[str, torch.Tensor],
    lse_tau: float,
) -> torch.Tensor:
    K = sim_tensor.size(0)
    if loss_key == "centroid_sum":
        return sim_tensor.mean(dim=1).sum()
    if loss_key == "centroid_etf_sq":
        etf_off = -1.0 / (K - 1)
        off = sim_tensor[masks["off_diag"]]
        return (off - etf_off).pow(2).mean()
    if loss_key == "centroid_logsumexp":
        logits = sim_tensor / lse_tau
        eye = torch.eye(K, dtype=torch.bool, device=sim_tensor.device)
        logits = logits.masked_fill(eye, -1e9)
        return torch.logsumexp(logits, dim=1).mean() - math.log(K - 1)
    raise ValueError(f"Unknown centroid loss: {loss_key}")


def compute_text_batch_loss(
    loss_key: str,
    z: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    etf_M: Optional[torch.Tensor],
    cosface_W: Optional[torch.nn.Parameter],
    args: argparse.Namespace,
    active_weight: torch.Tensor,
    init_weight: Optional[torch.Tensor],
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if loss_key == "etf_dr":
        assert etf_M is not None
        sim_scores = z @ etf_M  # (B, 18)
        loss = dr_loss(sim_scores, y, sample_weights=sample_weights)
        if args.anchor_lambda > 0.0 and init_weight is not None:
            loss = loss + args.anchor_lambda * F.mse_loss(active_weight, init_weight)
        return loss

    if loss_key in ("etf_cosface", "etf_dr_cosface"):
        assert etf_M is not None
        cos = z @ etf_M  # (B, 18), frozen Simplex ETF vertices
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = args.cosface_scale * (cos - args.cosface_margin * one_hot)
        if sample_weights is not None:
            per_s = F.cross_entropy(logits, y, reduction="none")
            loss = (per_s * sample_weights).sum() / sample_weights.sum().clamp(min=1e-8)
        else:
            loss = F.cross_entropy(logits, y)
        if loss_key == "etf_dr_cosface" and args.etf_dr_weight > 0.0:
            loss = loss + args.etf_dr_weight * dr_loss(
                cos, y, sample_weights=sample_weights
            )
        if args.anchor_lambda > 0.0 and init_weight is not None:
            loss = loss + args.anchor_lambda * F.mse_loss(active_weight, init_weight)
        return loss

    if loss_key == "supcon":
        B = z.size(0)
        sim = (z @ z.T) / args.supcon_tau
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        logits = sim.masked_fill(eye, -1e9)
        log_prob = F.log_softmax(logits, dim=1)
        pos_mask = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return (z * 0.0).sum()
        mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1)[
            valid
        ] / pos_counts[valid].float()
        if sample_weights is not None:
            sw = sample_weights[valid]
            return -(mean_log_prob_pos * sw).sum() / sw.sum().clamp(min=1e-8)
        return -mean_log_prob_pos.mean()

    if loss_key == "cosface":
        assert cosface_W is not None
        w_norm = F.normalize(cosface_W, p=2, dim=1)
        cos = z @ w_norm.T  # (B, 18)
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = args.cosface_scale * (cos - args.cosface_margin * one_hot)
        if sample_weights is not None:
            per_s = F.cross_entropy(logits, y, reduction="none")
            return (per_s * sample_weights).sum() / sample_weights.sum().clamp(min=1e-8)
        return F.cross_entropy(logits, y)

    if loss_key == "fisher":
        # Compute live normalized class centroids for classes present in batch
        D = z.size(1)
        sums = torch.zeros((n_classes, D), device=z.device, dtype=z.dtype)
        counts = torch.zeros(n_classes, device=z.device, dtype=z.dtype)
        sums.index_add_(0, y, z)
        counts.index_add_(0, y, torch.ones_like(y, dtype=z.dtype))
        present = counts > 0
        u_all = torch.zeros_like(sums)
        u_all[present] = F.normalize(
            sums[present] / counts[present].unsqueeze(1), p=2, dim=1
        )
        # Within-class passage compactness toward class centroid
        within_per_s = 1.0 - (z * u_all[y]).sum(dim=1)
        if sample_weights is not None:
            within = (within_per_s * sample_weights).sum() / sample_weights.sum().clamp(
                min=1e-8
            )
        else:
            within = within_per_s.mean()
        # Between-class Simplex ETF separation across present centroids
        u_p = u_all[present]
        kp = u_p.size(0)
        if kp > 1:
            sim_c = u_p @ u_p.T
            off_mask = ~torch.eye(kp, dtype=torch.bool, device=z.device)
            etf_off = -1.0 / (n_classes - 1)
            between = (sim_c[off_mask] - etf_off).pow(2).mean()
        else:
            between = torch.tensor(0.0, device=z.device)
        return within + args.fisher_between_weight * between

    raise ValueError(f"Unknown text loss: {loss_key}")


def save_run_plots(
    train_sim: np.ndarray,
    val_sim: np.ndarray,
    models: List[str],
    history: List[Dict[str, Any]],
    loss_key: str,
    paradigm: str,
    opt_name: str,
    optimizer_params: Dict[str, Any],
    epochs: int,
    val_mode: str,
    split_stats: Dict[str, Any],
    out_plots_dir: Path,
    show: bool,
    stem_override: Optional[str] = None,
    best_epoch: Optional[int] = None,
) -> Tuple[Path, Path]:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_plots_dir.mkdir(parents=True, exist_ok=True)
    stem = stem_override or f"{loss_key}_{opt_name}_e{epochs}_{val_mode}"
    heatmap_path = out_plots_dir / f"{stem}_heatmaps.png"
    curves_path = out_plots_dir / f"{stem}_curves.png"

    model_ids = list(range(len(models)))
    off_mask = ~np.eye(len(models), dtype=bool)
    vmin = float(min(train_sim[off_mask].min(), val_sim[off_mask].min()))
    vmax = 1.0
    mid = (vmin + vmax) / 2.0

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
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7,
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
    ep_desc = (
        f"best ep {best_epoch}/{history[-1]['epoch']} (max {epochs})"
        if best_epoch is not None
        else f"{epochs} epochs"
    )
    fig.suptitle(
        f"Experiment #4 [{loss_key} | {paradigm}] — "
        f"{opt_name.upper()}(lr={lr}, wd={wd}) | {ep_desc}",
        fontsize=12.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(heatmap_path, dpi=160, bbox_inches="tight")
    if not show:
        plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig2, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_loss, ax_fam, ax_align, ax_bar = axes.flat

    ax_loss.plot(
        ep, [h["train_obj_loss"] for h in history], label="Train Objective", linewidth=2
    )
    ax_loss.plot(
        ep,
        [h["val_etf_rms"] for h in history],
        label="Val ETF RMS",
        linewidth=2,
        linestyle="--",
    )
    if best_epoch is not None:
        ax_loss.axvline(
            best_epoch,
            color="red",
            linestyle=":",
            linewidth=1.2,
            label=f"Best Ep ({best_epoch})",
        )
    ax_loss.set_title(f"Objective ({loss_key}) & Val ETF RMS")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Value")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8.5)

    ax_fam.plot(
        ep, [h["train_sib_mean"] for h in history], label="Train Siblings", linewidth=2
    )
    ax_fam.plot(
        ep,
        [h["val_sib_mean"] for h in history],
        label="Val Siblings",
        linewidth=2,
        linestyle="--",
    )
    ax_fam.plot(
        ep,
        [h["train_nonsib_mean"] for h in history],
        label="Train Non-Siblings",
        linewidth=2,
    )
    ax_fam.plot(
        ep,
        [h["val_nonsib_mean"] for h in history],
        label="Val Non-Siblings",
        linewidth=2,
        linestyle="--",
    )
    ax_fam.set_title("Sibling vs Non-Sibling Centroid Cosine")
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
        [h["val_passage_top1_acc"] for h in history],
        label="Val Passage Top-1 Acc",
        linewidth=2,
        linestyle=":",
    )
    if "val_passage_macro_f1" in history[0]:
        ax_align.plot(
            ep,
            [h["val_passage_macro_f1"] for h in history],
            label="Val Passage Macro-F1",
            linewidth=2,
            linestyle="-.",
        )
    if best_epoch is not None:
        ax_align.axvline(
            best_epoch,
            color="red",
            linestyle=":",
            linewidth=1.2,
            label=f"Best Ep ({best_epoch})",
        )
    ax_align.set_title("Generalization: Centroid Alignment & Passage Metrics")
    ax_align.set_xlabel("Epoch")
    ax_align.set_ylabel("Score")
    ax_align.set_ylim(-0.1, 1.05)
    ax_align.grid(True, alpha=0.3)
    ax_align.legend(fontsize=8)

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

    fig2.suptitle(
        f"Experiment #4 Diagnostics [{loss_key} | {paradigm}] — "
        f"{opt_name.upper()}(lr={lr}, wd={wd}) | {ep_desc}",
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


def run_single_loss(
    loss_key: str,
    args: argparse.Namespace,
    cache: Dict[str, Any],
) -> Path:
    paradigm = "centroid" if loss_key in CENTROID_LOSSES else "per_text"
    epochs = (
        args.epochs
        if args.epochs is not None
        else (CENTROID_DEFAULT_EPOCHS if paradigm == "centroid" else args.text_epochs)
    )
    if args.epochs is None and paradigm == "centroid":
        epochs = args.centroid_epochs
    use_es = paradigm == "per_text" and args.patience > 0
    es_tag = f"_es{args.patience}" if use_es else ""
    cb_tag = (
        f"_cb_{args.class_balance}"
        if (paradigm == "per_text" and args.class_balance != "none")
        else ""
    )
    run_stem = f"{loss_key}_{args.optimizer}_e{epochs}{es_tag}{cb_tag}_{args.val_mode}"
    out_ckpt = args.out_dir / f"{run_stem}_embedder.pt"
    if args.skip_existing and out_ckpt.exists():
        print(f"\n[SKIP] {out_ckpt.name} already exists.")
        return out_ckpt
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (SUPCON_DEFAULT_BATCH_SIZE if loss_key == "supcon" else DEFAULT_BATCH_SIZE)
    )

    models: List[str] = cache["models"]
    n_classes = len(models)
    vocab_size = int(cache["vocab_size"])
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    split_stats: Dict[str, Any] = cache["split_stats"]
    model_to_idx = {name: idx for idx, name in enumerate(models)}

    device = resolve_device(args.device, paradigm)
    train_weights = cache["train_weights"].to(device)
    val_weights = cache["val_weights"].to(device)
    official_val_weights = (
        cache["official_val_weights"].to(device)
        if cache["official_val_weights"] is not None
        else None
    )
    train_csr = cache["train_csr"]
    val_csr = cache["val_csr"]

    torch.manual_seed(args.seed)
    embedder = torch.nn.Embedding(vocab_size, EMBED_DIM)
    active_weight = torch.nn.Parameter(
        embedder.weight.data[active_token_ids].clone().to(device)
    )
    init_weight: Optional[torch.Tensor] = (
        active_weight.detach().clone()
        if (loss_key in FROZEN_ETF_LOSSES and args.anchor_lambda > 0.0)
        else None
    )

    etf_M: Optional[torch.Tensor] = None
    cosface_W: Optional[torch.nn.Parameter] = None
    opt_params_list: List[torch.nn.Parameter] = [active_weight]

    if loss_key in FROZEN_ETF_LOSSES:
        etf_M = build_simplex_etf(EMBED_DIM, n_classes, args.seed).to(device)
    elif loss_key == "cosface":
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 2000)
        w_init = F.normalize(
            torch.randn(n_classes, EMBED_DIM, generator=gen), p=2, dim=1
        )
        cosface_W = torch.nn.Parameter(w_init.to(device))
        opt_params_list.append(cosface_W)

    optimizer, optimizer_params = build_optimizer(args, opt_params_list)
    masks = build_pair_masks(models, device)

    loss_params: Dict[str, Any] = {"paradigm": paradigm}
    if paradigm == "per_text":
        loss_params["class_balance"] = args.class_balance
        if args.class_balance != "none":
            loss_params["max_class_weight"] = args.max_class_weight
    if loss_key == "centroid_logsumexp":
        loss_params["lse_tau"] = args.lse_tau
    elif loss_key == "etf_dr":
        loss_params["anchor_lambda"] = args.anchor_lambda
        loss_params["batch_size"] = batch_size
    elif loss_key in ("etf_cosface", "etf_dr_cosface"):
        loss_params["cosface_scale"] = args.cosface_scale
        loss_params["cosface_margin"] = args.cosface_margin
        if loss_key == "etf_dr_cosface":
            loss_params["etf_dr_weight"] = args.etf_dr_weight
        loss_params["anchor_lambda"] = args.anchor_lambda
        loss_params["batch_size"] = batch_size
    elif loss_key == "supcon":
        loss_params["supcon_tau"] = args.supcon_tau
        loss_params["batch_size"] = batch_size
        loss_params["prompt_grouped_batching"] = True
    elif loss_key == "cosface":
        loss_params["cosface_scale"] = args.cosface_scale
        loss_params["cosface_margin"] = args.cosface_margin
        loss_params["batch_size"] = batch_size
    elif loss_key == "fisher":
        loss_params["fisher_between_weight"] = args.fisher_between_weight
        loss_params["batch_size"] = batch_size

    es_metric_name = args.es_metric
    if es_metric_name == "val_etf_m_macro_f1" and loss_key not in FROZEN_ETF_LOSSES:
        es_metric_name = "val_passage_macro_f1"

    print("\n" + "=" * 84)
    es_info = (
        f" | early_stop({es_metric_name}, patience={args.patience}, min_delta={args.min_delta})"
        if use_es
        else ""
    )
    print(
        f"Experiment #4 | loss={loss_key} ({paradigm}) | optimizer={args.optimizer} "
        f"| max_epochs={epochs} | device={device}{es_info}"
    )
    print(f"  optimizer_params={optimizer_params}")
    print(f"  loss_params={loss_params}")
    print("=" * 84)

    w_ep = max(2, len(str(epochs)))
    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []

    # Subsample 8,192 val passages for fast per-epoch tracking (full 68,605 scored in eval_experiment_4.py)
    rng_eval = np.random.default_rng(args.seed + 999)
    n_val_all = len(val_csr["labels"])
    sub_size = min(8192, n_val_all)
    val_sub_idx = np.sort(rng_eval.choice(n_val_all, size=sub_size, replace=False))
    val_sub_flat = val_csr["flat_ids"].numpy()
    val_sub_off = val_csr["offsets"].numpy()
    val_sub_y = val_csr["labels"].numpy()

    def _macro_f1_from_cm(cm: np.ndarray) -> float:
        f1s: List[float] = []
        for c in range(cm.shape[0]):
            tp = float(cm[c, c])
            fp = float(cm[:, c].sum() - tp)
            fn = float(cm[c, :].sum() - tp)
            denom = 2.0 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return float(np.mean(f1s))

    def quick_val_passage_metrics(train_centroids: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            # Always run F.embedding_bag on CPU when device is MPS (much faster than MPS index_add_)
            eval_dev = torch.device("cpu") if device.type == "mps" else device
            w_eval = active_weight.detach().to(eval_dev)
            c_T = train_centroids.detach().to(eval_dev).T
            m_eval = etf_M.detach().to(eval_dev) if etf_M is not None else None
            cm = np.zeros((n_classes, n_classes), dtype=np.int64)
            cm_m = (
                np.zeros((n_classes, n_classes), dtype=np.int64)
                if m_eval is not None
                else None
            )
            compact = 0.0
            for s in range(0, len(val_sub_idx), 2048):
                idx = val_sub_idx[s : s + 2048]
                b_ids, b_off, b_y = slice_csr_batch(
                    val_sub_flat, val_sub_off, val_sub_y, idx, eval_dev
                )
                h = embed_passages_mean(w_eval, b_ids, b_off)
                z = F.normalize(h, p=2, dim=1)
                sims = z @ c_T
                preds_np = sims.argmax(dim=1).cpu().numpy()
                y_np = b_y.cpu().numpy()
                np.add.at(cm, (y_np, preds_np), 1)
                compact += float(sims.gather(1, b_y.unsqueeze(1)).sum().item())
                if m_eval is not None and cm_m is not None:
                    preds_m = (z @ m_eval).argmax(dim=1).cpu().numpy()
                    np.add.at(cm_m, (y_np, preds_m), 1)

            res: Dict[str, float] = {
                "top1_acc": float(np.trace(cm) / len(val_sub_idx)),
                "macro_f1": _macro_f1_from_cm(cm),
                "compactness": compact / len(val_sub_idx),
            }
            if cm_m is not None and etf_M is not None:
                res["etf_m_top1_acc"] = float(np.trace(cm_m) / len(val_sub_idx))
                res["etf_m_macro_f1"] = _macro_f1_from_cm(cm_m)
                res["etf_m_align"] = float(
                    (train_centroids.detach() * etf_M.T).sum(dim=1).mean().item()
                )
            return res

    def evaluate_and_record(
        epoch_idx: int,
        train_obj_loss: float,
        grad_norm: Optional[float],
        update_norm: Optional[float],
        step_time: float,
        prev_train_emb: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            # Only run quick passage check on epoch 0, final epoch, or every epoch for text runs
            if (
                paradigm == "per_text"
                or epoch_idx in (0, epochs)
                or epoch_idx % 20 == 0
            ):
                p_metrics = quick_val_passage_metrics(tr_emb)
            else:
                p_metrics = {
                    "top1_acc": history[-1]["val_passage_top1_acc"],
                    "macro_f1": history[-1]["val_passage_macro_f1"],
                    "compactness": history[-1]["val_passage_compactness"],
                }

            if prev_train_emb is not None:
                emb_shifts = (tr_emb - prev_train_emb).norm(dim=1)
                emb_shift_mean = float(emb_shifts.mean().item())
                emb_shift_max = float(emb_shifts.max().item())
            else:
                emb_shift_mean = 0.0
                emb_shift_max = 0.0

            train_sim_per_epoch.append(tr_sim.detach().cpu().clone())
            val_sim_per_epoch.append(va_sim.detach().cpu().clone())
            cross_sim_per_epoch.append(cross_sim.detach().cpu().clone())

            rec: Dict[str, Any] = {
                "epoch": epoch_idx,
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
                "val_passage_top1_acc": p_metrics["top1_acc"],
                "val_passage_macro_f1": p_metrics["macro_f1"],
                "val_passage_compactness": p_metrics["compactness"],
                "val_etf_m_top1_acc": p_metrics.get("etf_m_top1_acc"),
                "val_etf_m_macro_f1": p_metrics.get("etf_m_macro_f1"),
                "train_etf_m_align": p_metrics.get("etf_m_align"),
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "weight_norm": float(active_weight.detach().norm().item()),
                "emb_shift_mean": emb_shift_mean,
                "emb_shift_max": emb_shift_max,
                "step_time_sec": step_time,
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

            should_print = (
                paradigm == "per_text"
                or epoch_idx in (0, 1, 5, 10, epochs)
                or epoch_idx % 20 == 0
            )
            if should_print:
                etf_str = (
                    f" | M_f1={p_metrics['etf_m_macro_f1'] * 100:5.2f}% cosM={p_metrics['etf_m_align']:+.3f}"
                    if "etf_m_macro_f1" in p_metrics
                    else ""
                )
                print(
                    f"  Ep {epoch_idx:{w_ep}d}/{epochs:{w_ep}d} | "
                    f"obj={train_obj_loss:8.4f} | va_etf_rms={va_s['etf_rms']:.4f} | "
                    f"va_sib={va_s['sib_mean']:+.3f} va_nsib={va_s['nonsib_mean']:+.3f} "
                    f"va_max={va_s['off_diag_max']:+.3f} | "
                    f"align={align['self_sim_mean']:+.3f} ({align['top1_hits']:2d}/18) | "
                    f"pass_f1={p_metrics['macro_f1'] * 100:5.2f}% top1={p_metrics['top1_acc'] * 100:5.2f}%"
                    f"{etf_str} | {step_time:.1f}s"
                )
            return tr_emb, tr_sim, va_sim

    # Initial epoch 0 evaluation
    with torch.no_grad():
        _, init_tr_sim = compute_normalized_and_sim(active_weight, train_weights)
        if paradigm == "centroid":
            init_obj = float(
                compute_centroid_loss(loss_key, init_tr_sim, masks, args.lse_tau).item()
            )
        else:
            init_obj = float("nan")
    prev_tr_emb, last_tr_sim, last_va_sim = evaluate_and_record(
        epoch_idx=0,
        train_obj_loss=init_obj if not math.isnan(init_obj) else 0.0,
        grad_norm=None,
        update_norm=None,
        step_time=0.0,
        prev_train_emb=None,
    )

    total_train_t0 = time.perf_counter()
    total_steps = 0
    best_epoch: Optional[int] = None
    best_score: float = -float("inf")
    best_active_weight_cpu: Optional[torch.Tensor] = None
    best_tr_sim: Optional[torch.Tensor] = None
    best_va_sim: Optional[torch.Tensor] = None
    no_improve = 0
    stopped_early = False
    epochs_ran = 0

    if paradigm == "centroid":
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            _, tr_sim_tensor = compute_normalized_and_sim(active_weight, train_weights)
            loss = compute_centroid_loss(loss_key, tr_sim_tensor, masks, args.lse_tau)
            loss.backward()

            grad_norm = float(active_weight.grad.detach().norm().item())
            prev_w = active_weight.detach().clone()
            optimizer.step()
            total_steps += 1
            epochs_ran = epoch
            step_time = time.perf_counter() - t0
            with torch.no_grad():
                upd_norm = float((active_weight.detach() - prev_w).norm().item())
                del prev_w

            prev_tr_emb, last_tr_sim, last_va_sim = evaluate_and_record(
                epoch_idx=epoch,
                train_obj_loss=float(loss.item()),
                grad_norm=grad_norm,
                update_norm=upd_norm,
                step_time=step_time,
                prev_train_emb=prev_tr_emb,
            )
    else:
        tr_flat = train_csr["flat_ids"].numpy()
        tr_off = train_csr["offsets"].numpy()
        tr_y = train_csr["labels"].numpy()
        tr_gids = train_csr["prompt_gids"].numpy()
        n_train = len(tr_y)
        rng_batch = np.random.default_rng(args.seed + 17)

        # Class balancing weights (BirdCLEF WeightedRandomSampler / inverse-freq weighting)
        class_counts = np.bincount(tr_y, minlength=n_classes).astype(np.float64)
        inv_class_w = np.minimum(
            n_train / (n_classes * np.maximum(class_counts, 1.0)),
            args.max_class_weight,
        )
        sampler_probs: Optional[np.ndarray] = None
        class_weights_t: Optional[torch.Tensor] = None
        if args.class_balance == "sampler":
            row_w = inv_class_w[tr_y]
            sampler_probs = row_w / row_w.sum()
        elif args.class_balance == "loss_weight":
            class_weights_t = torch.tensor(
                inv_class_w, dtype=torch.float32, device=device
            )

        if use_es:
            best_score = float(history[-1][es_metric_name])
            best_epoch = 0
            best_active_weight_cpu = active_weight.detach().cpu().clone()
            best_tr_sim = last_tr_sim.detach().cpu().clone()
            best_va_sim = last_va_sim.detach().cpu().clone()

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            if args.class_balance == "sampler" and sampler_probs is not None:
                perm = rng_batch.choice(
                    n_train, size=n_train, replace=True, p=sampler_probs
                )
            elif loss_key == "supcon":
                perm = build_prompt_grouped_order(tr_gids, rng_batch)
            else:
                perm = rng_batch.permutation(n_train)

            prev_w = active_weight.detach().clone()
            loss_sum = 0.0
            grad_norm_sum = 0.0
            n_batches = 0

            for start in range(0, n_train, batch_size):
                end = min(start + batch_size, n_train)
                if end - start < 32:
                    continue
                idx = perm[start:end]
                b_ids, b_off, b_y = slice_csr_batch(tr_flat, tr_off, tr_y, idx, device)
                b_sw = class_weights_t[b_y] if class_weights_t is not None else None

                optimizer.zero_grad(set_to_none=True)
                h = embed_passages_mean(active_weight, b_ids, b_off)
                z = F.normalize(h, p=2, dim=1)
                loss = compute_text_batch_loss(
                    loss_key=loss_key,
                    z=z,
                    y=b_y,
                    n_classes=n_classes,
                    etf_M=etf_M,
                    cosface_W=cosface_W,
                    args=args,
                    active_weight=active_weight,
                    init_weight=init_weight,
                    sample_weights=b_sw,
                )
                loss.backward()

                if args.grad_clip > 0.0:
                    gn = float(
                        torch.nn.utils.clip_grad_norm_(
                            opt_params_list, args.grad_clip
                        ).item()
                    )
                else:
                    gn = float(active_weight.grad.detach().norm().item())

                optimizer.step()
                loss_sum += float(loss.item())
                grad_norm_sum += gn
                n_batches += 1
                total_steps += 1

            epochs_ran = epoch
            step_time = time.perf_counter() - t0
            with torch.no_grad():
                upd_norm = float((active_weight.detach() - prev_w).norm().item())
                del prev_w

            prev_tr_emb, last_tr_sim, last_va_sim = evaluate_and_record(
                epoch_idx=epoch,
                train_obj_loss=loss_sum / max(1, n_batches),
                grad_norm=grad_norm_sum / max(1, n_batches),
                update_norm=upd_norm,
                step_time=step_time,
                prev_train_emb=prev_tr_emb,
            )

            if use_es:
                curr_score = float(history[-1][es_metric_name])
                if curr_score > best_score + args.min_delta:
                    best_score = curr_score
                    best_epoch = epoch
                    best_active_weight_cpu = active_weight.detach().cpu().clone()
                    best_tr_sim = last_tr_sim.detach().cpu().clone()
                    best_va_sim = last_va_sim.detach().cpu().clone()
                    no_improve = 0
                    print(
                        f"    -> [BEST] {es_metric_name}={best_score * 100:.2f}% @ epoch {best_epoch}"
                    )
                else:
                    no_improve += 1
                    print(
                        f"    -> [no_improve {no_improve}/{args.patience}] "
                        f"curr={curr_score * 100:.2f}% vs best={best_score * 100:.2f}% (ep {best_epoch})"
                    )
                    if no_improve >= args.patience:
                        stopped_early = True
                        print(
                            f"  Early stopping at epoch {epoch} — restoring best weights from epoch {best_epoch} "
                            f"({es_metric_name}={best_score * 100:.2f}%)"
                        )
                        break

    total_train_time = time.perf_counter() - total_train_t0

    # Scatter best (if early stopping enabled) or final active rows back into full CPU nn.Embedding
    final_active_cpu = (
        best_active_weight_cpu
        if (use_es and best_active_weight_cpu is not None)
        else active_weight.detach().cpu()
    )
    final_tr_sim = (
        best_tr_sim
        if (use_es and best_tr_sim is not None)
        else last_tr_sim.detach().cpu()
    )
    final_va_sim = (
        best_va_sim
        if (use_es and best_va_sim is not None)
        else last_va_sim.detach().cpu()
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

    checkpoint: Dict[str, Any] = {
        "state_dict": embedder.state_dict(),
        "experiment": "experiment_4",
        "loss_key": loss_key,
        "loss_name": loss_key,
        "paradigm": paradigm,
        "loss_params": loss_params,
        "has_train_head": loss_key == "cosface",
        "uses_frozen_etf": loss_key in FROZEN_ETF_LOSSES,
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
        "epochs": best_epoch if (use_es and best_epoch is not None) else epochs_ran,
        "max_epochs": epochs,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "early_stopping": {
            "enabled": use_es,
            "metric": es_metric_name if use_es else None,
            "patience": args.patience if use_es else 0,
            "min_delta": args.min_delta if use_es else 0.0,
            "best_score": best_score if use_es else None,
        },
        "total_optimizer_steps": total_steps,
        "train_time_sec": total_train_time,
        "optimizer": args.optimizer,
        "optimizer_params": optimizer_params,
        "models": models,
        "history": history,
        "train_sim_matrices_per_epoch": train_stack,
        "val_sim_matrices_per_epoch": val_stack,
        "official_val_sim_matrices_per_epoch": official_val_stack,
        "train_val_cross_sim_per_epoch": cross_stack,
        "sim_matrices_per_epoch": val_stack,
        "etf_matrix": etf_M.detach().cpu() if etf_M is not None else None,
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
        loss_key=loss_key,
        paradigm=paradigm,
        opt_name=args.optimizer,
        optimizer_params=optimizer_params,
        epochs=epochs,
        val_mode=args.val_mode,
        split_stats=split_stats,
        out_plots_dir=args.out_plots_dir,
        show=args.show,
        stem_override=run_stem,
        best_epoch=best_epoch if use_es else None,
    )

    print(
        f"Finished {loss_key} ({args.optimizer}) in {total_train_time:.1f}s "
        f"({total_steps} steps) -> {out_ckpt.name}"
    )
    print(f"  Plots: {heatmap_path.name}, {curves_path.name}")
    return out_ckpt


def main() -> None:
    args = parse_args()
    cache = load_or_build_passage_cache(
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
    )

    if args.loss == "all":
        selected = list(ALL_LOSSES)
    elif args.loss == "centroid":
        selected = list(CENTROID_LOSSES)
    elif args.loss == "text":
        selected = list(TEXT_LOSSES)
    else:
        selected = [args.loss]

    print(
        f"\nRunning Experiment #4 for {len(selected)} loss(es): {selected} "
        f"with optimizer={args.optimizer}"
    )
    saved: List[Path] = []
    for loss_key in selected:
        saved.append(run_single_loss(loss_key, args, cache))

    print("\nCompleted Experiment #4 runs:")
    for p in saved:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
