"""Experiment #2: Train an embedding layer over all 2,699 rows of data/train.csv
using the sum of averaged cosine similarities along axis=1 (dim=1).
Supports Adam, AdamW, and Muon optimizers and saves weights, hyperparameters,
and full per-step training diagnostics to models/experiment_2/.
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "data" / "train.csv"
MODELS_DIR = ROOT_DIR / "models" / "experiment_2"
TOKENIZER_NAME = "Qwen/Qwen2.5-7B"
EMBED_DIM = 768
SEED = 42
EPOCHS = 10
LR = 1e-2
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5
WEIGHT_DECAY = 0.0
ADAMW_DEFAULT_WEIGHT_DECAY = 1e-2

# Probe pairs to track hypothesis during training
PROBE_PAIRS: List[Tuple[str, str]] = [
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "gemini-3.1-pro-preview"),
    ("gpt-5.5", "kimi-k3"),
]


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
        lr: float = LR,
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
            "Experiment #2: Train only nn.Embedding on the sum of row-averaged "
            "cosine similarities (dim=1) across all 18 models."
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
        help=f"Number of full-dataset training epochs (default: {EPOCHS})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=LR,
        help=f"Learning rate (default: {LR})",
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
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed for embedding initialization (default: {SEED})",
    )
    parser.add_argument(
        "--out-embedder",
        type=Path,
        default=None,
        help="Output path for saved checkpoint (default: models/experiment_2/<opt>_e<epochs>_embedder.pt)",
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
            lr=args.lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        opt_params: Dict[str, Any] = {
            "lr": args.lr,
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
            lr=args.lr,
            momentum=args.momentum,
            nesterov=nesterov,
            ns_steps=args.ns_steps,
            weight_decay=weight_decay,
        )
        opt_params = {
            "lr": args.lr,
            "momentum": args.momentum,
            "nesterov": nesterov,
            "ns_steps": args.ns_steps,
            "weight_decay": weight_decay,
            "aspect_scale": max(1.0, active_weight.size(0) / active_weight.size(1)) ** 0.5,
        }
        return opt, opt_params

    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def build_model_token_weights(
    df: pd.DataFrame,
    models: List[str],
    tokenizer: Tokenizer,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compute the exact (18, U) weight matrix over all U unique tokens present
    across all rows in data/train.csv.
    """
    per_model_weights: List[Dict[int, float]] = []
    active_ids_set = set()
    total_rows = 0

    for model_name in models:
        texts = df.loc[df["model"] == model_name, "text"].astype(str).tolist()
        encodings = tokenizer.encode_batch(texts)
        non_empty = [enc.ids for enc in encodings if enc.ids]
        num_texts = len(non_empty)
        total_rows += num_texts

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

    return torch.tensor(active_token_ids, dtype=torch.long), weight_matrix, total_rows


def compute_normalized_and_sim(
    active_weight: torch.Tensor,
    model_token_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    emb_matrix = model_token_weights @ active_weight  # (18, EMBED_DIM)
    emb_norm = F.normalize(emb_matrix, p=2, dim=1)
    sim_tensor = emb_norm @ emb_norm.T  # (18, 18)
    return emb_norm, sim_tensor


def get_probe_dict(
    sim_tensor: torch.Tensor,
    model_to_idx: Dict[str, int],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for a, b in PROBE_PAIRS:
        if a in model_to_idx and b in model_to_idx:
            out[f"{a} vs {b}"] = float(
                sim_tensor[model_to_idx[a], model_to_idx[b]].item()
            )
    return out


def format_probe_metrics(probes: Dict[str, float]) -> str:
    return " | ".join(f"{k}={v:.4f}" for k, v in probes.items())


def main() -> None:
    args = parse_args()
    epochs: int = args.epochs
    seed: int = args.seed
    opt_name: str = args.optimizer

    if epochs < 0:
        raise ValueError(f"--epochs must be >= 0, got {epochs}")

    out_embedder: Path = args.out_embedder or (
        MODELS_DIR / f"{opt_name}_e{epochs}_embedder.pt"
    )

    df = pd.read_csv(DATA_PATH)
    models = sorted(df["model"].unique())
    assert len(models) == 18, f"Expected 18 models, found {len(models)}"
    model_to_idx = {name: idx for idx, name in enumerate(models)}

    tokenizer = Tokenizer.from_pretrained(TOKENIZER_NAME)
    vocab_size = tokenizer.get_vocab_size()
    device = get_device()

    # Initialize full embedding table on CPU identically to Experiment #1
    torch.manual_seed(seed)
    embedder = torch.nn.Embedding(vocab_size, EMBED_DIM)

    active_token_ids, weight_matrix_cpu, total_rows = build_model_token_weights(
        df, models, tokenizer
    )
    model_token_weights = weight_matrix_cpu.to(device)

    # Optimize only the active rows of embedder.weight on device
    active_weight = torch.nn.Parameter(
        embedder.weight.data[active_token_ids].clone().to(device)
    )
    optimizer, optimizer_params = build_optimizer(args, active_weight)
    off_diag_mask = ~torch.eye(len(models), dtype=torch.bool, device=device)

    print(f"Tokenizer: {TOKENIZER_NAME} (vocab_size={vocab_size})")
    print(
        f"Embedder:  Trainable nn.Embedding({vocab_size}, {EMBED_DIM}) "
        f"({len(active_token_ids)} active tokens), seed={seed}, device={device}"
    )
    print(
        f"Dataset:   {DATA_PATH} ({len(df)} rows total, {total_rows} non-empty rows/epoch, "
        f"{len(models)} models)"
    )
    print(
        f"Training:  optimizer={opt_name}, params={optimizer_params}, "
        f"epochs={epochs}, loss=sim_matrix.mean(dim=1).sum()\n"
    )

    w = max(2, len(str(epochs)))
    history: List[Dict[str, Any]] = []
    sim_matrices_per_epoch: List[torch.Tensor] = []

    # Log initial (untrained, epoch 0) baseline
    with torch.no_grad():
        prev_emb_norm, post_sim = compute_normalized_and_sim(
            active_weight, model_token_weights
        )
        prev_loss = float(post_sim.mean(dim=1).sum().item())
        init_off = post_sim[off_diag_mask]
        probes = get_probe_dict(post_sim, model_to_idx)
        sim_matrices_per_epoch.append(post_sim.detach().cpu().clone())

        history.append(
            {
                "epoch": 0,
                "loss": prev_loss,
                "delta_loss": 0.0,
                "off_diag_mean": float(init_off.mean().item()),
                "off_diag_std": float(init_off.std().item()),
                "off_diag_min": float(init_off.min().item()),
                "off_diag_max": float(init_off.max().item()),
                "grad_norm": None,
                "update_norm": None,
                "weight_norm": float(active_weight.detach().norm().item()),
                "emb_shift_mean": 0.0,
                "emb_shift_max": 0.0,
                "step_time_sec": 0.0,
                "probes": probes,
            }
        )
        probe_str = format_probe_metrics(probes)
        print(
            f"Epoch {0:{w}d}/{epochs:{w}d} | loss={prev_loss:.6f} | "
            f"off_diag mean={init_off.mean().item():.4f} "
            f"min={init_off.min().item():.4f} max={init_off.max().item():.4f}"
            + (f" | {probe_str}" if probe_str else "")
        )

    # Full-dataset training loop: all 2,699 rows per epoch
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        _, sim_tensor = compute_normalized_and_sim(active_weight, model_token_weights)
        loss = sim_tensor.mean(dim=1).sum()
        loss.backward()

        grad_norm = float(active_weight.grad.detach().norm().item())
        prev_weight = active_weight.detach().clone()
        optimizer.step()
        step_time = time.perf_counter() - t0

        with torch.no_grad():
            update_norm = float((active_weight.detach() - prev_weight).norm().item())
            del prev_weight

            post_emb_norm, post_sim = compute_normalized_and_sim(
                active_weight, model_token_weights
            )
            post_loss = float(post_sim.mean(dim=1).sum().item())
            delta_loss = post_loss - prev_loss
            prev_loss = post_loss

            emb_shifts = (post_emb_norm - prev_emb_norm).norm(dim=1)
            prev_emb_norm = post_emb_norm

            off_diag_vals = post_sim[off_diag_mask]
            probes = get_probe_dict(post_sim, model_to_idx)
            sim_matrices_per_epoch.append(post_sim.detach().cpu().clone())

            history.append(
                {
                    "epoch": epoch,
                    "loss": post_loss,
                    "delta_loss": delta_loss,
                    "off_diag_mean": float(off_diag_vals.mean().item()),
                    "off_diag_std": float(off_diag_vals.std().item()),
                    "off_diag_min": float(off_diag_vals.min().item()),
                    "off_diag_max": float(off_diag_vals.max().item()),
                    "grad_norm": grad_norm,
                    "update_norm": update_norm,
                    "weight_norm": float(active_weight.detach().norm().item()),
                    "emb_shift_mean": float(emb_shifts.mean().item()),
                    "emb_shift_max": float(emb_shifts.max().item()),
                    "step_time_sec": step_time,
                    "probes": probes,
                }
            )
            probe_str = format_probe_metrics(probes)
            print(
                f"Epoch {epoch:{w}d}/{epochs:{w}d} | loss={post_loss:.6f} "
                f"(d={delta_loss:+.4f}) | "
                f"off_diag mean={off_diag_vals.mean().item():.4f} "
                f"min={off_diag_vals.min().item():.4f} "
                f"max={off_diag_vals.max().item():.4f} | "
                f"upd={update_norm:.3f}"
                + (f" | {probe_str}" if probe_str else "")
            )

    sim_matrix = post_sim.cpu().numpy()

    # Copy trained active token embeddings back into the full nn.Embedding table and save
    embedder.weight.data[active_token_ids] = active_weight.detach().cpu()
    out_embedder.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: Dict[str, Any] = {
        "state_dict": embedder.state_dict(),
        "experiment": "experiment_2",
        "tokenizer_name": TOKENIZER_NAME,
        "vocab_size": vocab_size,
        "embed_dim": EMBED_DIM,
        "active_token_count": int(len(active_token_ids)),
        "total_rows_per_epoch": total_rows,
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "optimizer": opt_name,
        "optimizer_params": optimizer_params,
        "loss_name": "sim_matrix.mean(dim=1).sum()",
        "models": models,
        "history": history,
        "sim_matrices_per_epoch": torch.stack(sim_matrices_per_epoch, dim=0),
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    torch.save(checkpoint, out_embedder)

    model_ids = list(range(len(models)))
    sim_df = pd.DataFrame(sim_matrix, index=model_ids, columns=model_ids)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print("\nModel ID Legend:")
    for idx, name in enumerate(models):
        print(f"  {idx:2d}: {name}")
    print(
        f"\n18x18 Cosine Similarity Matrix after {epochs} Epochs "
        f"({opt_name.upper()}, Model IDs 0-17):"
    )
    print(sim_df.to_string())
    print(f"\nSaved trained embedding layer + full training history to {out_embedder}")
    try:
        rel_out = out_embedder.relative_to(ROOT_DIR)
    except ValueError:
        rel_out = out_embedder
    print(f"Visualize with: python scripts/visualize.py {rel_out}")


if __name__ == "__main__":
    main()
