"""Experiment #4 Extension: Frozen-Embedding Logit Scoring (No Linear Layer vs Linear Probe)
for the winning etf_dr_cosface checkpoints (unweighted + cb=loss_weight).

Evaluates Balanced Accuracy (macro-averaged per-class recall across all 18 LLMs)
on unseen-prompt val (68,605 passages) and official_val (539 passages):
  1. No linear layer — direct Frozen Simplex ETF logits (z @ M)
  2. No linear layer — nearest Train Centroid logits (z @ U_train.T)
  3. Linear probe    — frozen embedding + trainable nn.Linear(768, 18)

Leaves experiments/experiment_4/experiment_4.py and models/experiment_4/*.pt untouched.
Saves linear probe checkpoints to models/experiment_4/extension/.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT_DIR / "models" / "experiment_4"
EXT_MODELS_DIR = MODELS_DIR / "extension"
CACHE_PATH = MODELS_DIR / ".cache" / "passages_prompt_group_vf0p200_s42.pt"

CANDIDATE_CKPTS: List[Tuple[str, Path, bool]] = [
    (
        "etf_dr_cosface (unweighted)",
        MODELS_DIR / "etf_dr_cosface_adamw_e40_es5_prompt_group_embedder.pt",
        False,
    ),
    (
        "etf_dr_cosface (cb=loss_weight)",
        MODELS_DIR / "etf_dr_cosface_adamw_e40_es5_cb_loss_weight_prompt_group_embedder.pt",
        True,
    ),
]


def load_pt(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def balanced_accuracy_from_preds(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 18
) -> float:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    recalls = [
        cm[c, c] / cm[c, :].sum() for c in range(n_classes) if cm[c, :].sum() > 0
    ]
    return float(np.mean(recalls))


@torch.no_grad()
def encode_split(
    active_weight: torch.Tensor,
    csr: Dict[str, torch.Tensor],
    batch_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute frozen L2-normalized mean-pooled passage embeddings on CPU."""
    flat = csr["flat_ids"].numpy()
    off = csr["offsets"].numpy()
    labels = csr["labels"].clone()
    n = len(labels)
    D = active_weight.size(1)
    out = torch.empty((n, D), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        s0, e1 = int(off[s]), int(off[e])
        b_ids = torch.from_numpy(flat[s0:e1].astype(np.int64))
        b_off = torch.from_numpy((off[s:e] - s0).astype(np.int64))
        h = F.embedding_bag(b_ids, active_weight, b_off, mode="mean")
        out[s:e] = F.normalize(h, p=2, dim=1)

    return out, labels


def train_linear_probe(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_val: torch.Tensor,
    y_val: torch.Tensor,
    n_classes: int,
    class_balanced: bool,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    patience: int = 5,
    seed: int = 42,
) -> Tuple[nn.Linear, int, float]:
    """Train only a single nn.Linear(768, 18) on frozen normalized passage embeddings."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    head = nn.Linear(z_train.size(1), n_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    class_weights = None
    if class_balanced:
        counts = torch.bincount(y_train, minlength=n_classes).float().clamp(min=1.0)
        w = len(y_train) / (n_classes * counts)
        w = torch.clamp(w, max=10.0)
        class_weights = (w / w.mean()).to(device)

    y_va_np = y_val.numpy()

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
            loss = F.cross_entropy(logits, yb, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            preds = head(z_val.to(device)).argmax(dim=1).cpu().numpy()
        bal_acc = balanced_accuracy_from_preds(y_va_np, preds, n_classes)
        if bal_acc > best_bal_acc + 1e-4:
            best_bal_acc = bal_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        head.load_state_dict(best_state)
    head.cpu().eval()
    return head, best_epoch, best_bal_acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen etf_dr_cosface embeddings (no linear layer vs linear probe) on Balanced Accuracy."
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-linear",
        action="store_true",
        help="Only evaluate frozen embedding directly without training a linear layer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = load_pt(CACHE_PATH)
    models: List[str] = cache["models"]
    n_classes = len(models)
    active_ids: torch.Tensor = cache["active_token_ids"]
    tr_weights: torch.Tensor = cache["train_weights"]

    EXT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for label, ckpt_path, use_cb in CANDIDATE_CKPTS:
        ckpt = load_pt(ckpt_path)
        active_w = ckpt["state_dict"]["weight"][active_ids].float().contiguous()
        M = ckpt["etf_matrix"].float()  # (768, 18)
        tr_centroids = F.normalize(tr_weights @ active_w, p=2, dim=1)  # (18, 768)

        z_va, y_va = encode_split(active_w, cache["val_csr"])
        z_off, y_off = encode_split(active_w, cache["official_val_csr"])
        y_va_np = y_va.numpy()
        y_off_np = y_off.numpy()

        # 1. No linear layer: Frozen Simplex ETF M logits (z @ M)
        va_m_bal = balanced_accuracy_from_preds(
            y_va_np, (z_va @ M).argmax(dim=1).numpy(), n_classes
        )
        off_m_bal = balanced_accuracy_from_preds(
            y_off_np, (z_off @ M).argmax(dim=1).numpy(), n_classes
        )
        results.append((label, "No linear layer (z @ M)", "-", va_m_bal, off_m_bal))

        # 2. No linear layer: Nearest Train Centroid logits (z @ U_train.T)
        va_c_bal = balanced_accuracy_from_preds(
            y_va_np, (z_va @ tr_centroids.T).argmax(dim=1).numpy(), n_classes
        )
        off_c_bal = balanced_accuracy_from_preds(
            y_off_np, (z_off @ tr_centroids.T).argmax(dim=1).numpy(), n_classes
        )
        results.append((label, "No linear layer (z @ U_train.T)", "-", va_c_bal, off_c_bal))

        # 3. Frozen embedding + Linear(768 -> 18) probe
        if not args.skip_linear:
            z_tr, y_tr = encode_split(active_w, cache["train_csr"])
            head, best_ep, va_lin_bal = train_linear_probe(
                z_train=z_tr,
                y_train=y_tr,
                z_val=z_va,
                y_val=y_va,
                n_classes=n_classes,
                class_balanced=use_cb,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                seed=args.seed,
            )
            with torch.no_grad():
                off_lin_preds = head(z_off).argmax(dim=1).numpy()
            off_lin_bal = balanced_accuracy_from_preds(y_off_np, off_lin_preds, n_classes)

            tag = "cb_loss_weight" if use_cb else "unweighted"
            save_path = EXT_MODELS_DIR / f"etf_dr_cosface_{tag}_linear_probe.pt"
            torch.save(
                {
                    "source_embedder": str(ckpt_path.name),
                    "class_balanced_head": use_cb,
                    "best_epoch": best_ep,
                    "val_balanced_acc": va_lin_bal,
                    "official_val_balanced_acc": off_lin_bal,
                    "linear_state_dict": head.state_dict(),
                },
                save_path,
            )
            results.append(
                (label, "Frozen emb + Linear(768->18)", str(best_ep), va_lin_bal, off_lin_bal)
            )

    print(
        f"{'Candidate':34s} | {'Scoring Method':32s} | {'BestEp':>6s} | {'Val Bal-Acc':>11s} | {'Off-Val Bal-Acc':>15s}"
    )
    print("-" * 108)
    for cand, method, ep_s, va_b, off_b in results:
        print(
            f"{cand:34s} | {method:32s} | {ep_s:>6s} | {va_b*100:10.2f}% | {off_b*100:14.2f}%"
        )


if __name__ == "__main__":
    main()
