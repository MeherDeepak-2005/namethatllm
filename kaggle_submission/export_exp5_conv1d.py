"""Export and verify the best Experiment #5 Conv1D checkpoint for Kaggle submission.

Creates:
  - kaggle_submission/conv1d_dataset/<bundle_name>.pt
  - kaggle_submission/conv1d_dataset/tokenizer.json
  - kaggle_submission/conv1d_dataset/dataset-metadata.json
  - kaggle_submission/conv1d_kernel/infer.ipynb
  - kaggle_submission/conv1d_kernel/kernel-metadata.json
  - kaggle_submission/dry_run_conv1d_submission.parquet

Verifies exact end-to-end string-to-prediction reproduction on official_val (539 rows)
against the checkpoint's recorded metrics before upload.

Example:
    python kaggle_submission/export_exp5_conv1d.py \
      --checkpoint models/experiment_5/cosface_mean_conv_std_k3_adamw_e40_es5_prompt_group_embedder.pt \
      --scoring centroid
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
EXP5_DIR = ROOT_DIR / "experiments" / "experiment_5"
if str(EXP5_DIR) not in sys.path:
    sys.path.insert(0, str(EXP5_DIR))

from experiment_5 import (  # noqa: E402
    ResidualConv1DBlock,
    build_conv_block,
    iter_length_sorted_token_batches,
    load_pt,
)

TOKENIZER_SRC = ROOT_DIR / "kaggle_submission" / "dataset" / "tokenizer.json"
DATASET_DIR = ROOT_DIR / "kaggle_submission" / "conv1d_dataset"
KERNEL_DIR = ROOT_DIR / "kaggle_submission" / "conv1d_kernel"
DATASET_SLUG = "meherdeepak2005/namethatllm-exp5-conv1d"
KERNEL_SLUG = "meherdeepak2005/namethatllm-exp5-conv1d-infer"


def predict_texts_conv1d(
    texts: List[str],
    weight: torch.Tensor,
    conv_block: Optional[ResidualConv1DBlock],
    score_matrix: torch.Tensor,
    score_bias: Optional[torch.Tensor],
    models: List[str],
    tokenizer: Tokenizer,
    max_batch_size: int = 256,
    max_tokens: int = 32768,
) -> List[str]:
    """End-to-end string inference matching experiment_5.py ResidualConv1D + Mean Pooling."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = weight.to(device=device, dtype=torch.float32)
    vocab_size = w.size(0)
    if conv_block is not None:
        conv_block = conv_block.to(device).eval()
    score_w = score_matrix.to(device=device, dtype=torch.float32)
    score_b = score_bias.to(device=device, dtype=torch.float32) if score_bias is not None else None

    n = len(texts)
    pred_indices = np.zeros(n, dtype=np.int64)
    all_ids: List[List[int]] = []
    non_empty_indices: List[int] = []

    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        chunk = [("" if pd.isna(t) else str(t)) for t in texts[start:end]]
        encodings = tokenizer.encode_batch(chunk)
        for local_i, enc in enumerate(encodings):
            ids = [tid for tid in enc.ids if 0 <= tid < vocab_size]
            if ids:
                all_ids.append(ids)
                non_empty_indices.append(start + local_i)

    if not non_empty_indices:
        return [models[i] for i in pred_indices]

    lengths = np.array([len(ids) for ids in all_ids], dtype=np.int64)
    order = np.argsort(lengths, kind="mergesort")

    with torch.no_grad():
        for batch_pos in iter_length_sorted_token_batches(
            order, lengths, max_batch_size=max_batch_size, max_tokens=max_tokens
        ):
            B = len(batch_pos)
            b_lens = lengths[batch_pos]
            L_max = int(b_lens.max())
            padded = np.zeros((B, L_max), dtype=np.int64)
            mask_np = np.zeros((B, 1, L_max), dtype=np.float32)
            for bi, idx_in_ne in enumerate(batch_pos):
                ids = all_ids[int(idx_in_ne)]
                ln = len(ids)
                padded[bi, :ln] = ids
                mask_np[bi, 0, :ln] = 1.0

            ids_t = torch.from_numpy(padded).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            lens_t = torch.from_numpy(b_lens.astype(np.float32)).unsqueeze(1).to(device)

            x = F.embedding(ids_t, w).permute(0, 2, 1)  # (B, D, L)
            y = conv_block(x, mask_t, lens_t) if conv_block is not None else (x * mask_t)
            h = y.sum(dim=2, dtype=torch.float32) / lens_t.clamp(min=1.0)
            z = F.normalize(h, p=2, dim=1)
            scores = z @ score_w.T
            if score_b is not None:
                scores = scores + score_b.unsqueeze(0)
            preds = scores.argmax(dim=1).cpu().numpy()
            for bi, idx_in_ne in enumerate(batch_pos):
                pred_indices[non_empty_indices[int(idx_in_ne)]] = int(preds[bi])

    return [models[i] for i in pred_indices]


def build_kaggle_notebook(
    bundle_filename: str, meta: Dict[str, Any], dataset_slug: str = DATASET_SLUG
) -> Dict[str, Any]:
    dataset_leaf = dataset_slug.split("/")[-1]
    eca_str = (
        f" + ECA(`{meta['eca_mode']}`, k={meta.get('eca_kernel_size', 5)})"
        if meta.get("eca_mode", "none") != "none"
        else ""
    )
    title_md = (
        f"# Name That LLM — Experiment #5 Residual Conv1D Inference\n\n"
        f"- **Checkpoint**: `{meta['source_checkpoint']}`\n"
        f"- **Loss**: `{meta['loss_key']}` | **Conv1D**: `{meta['conv_config']}`{eca_str} | **Pooling**: `{meta['pooling']}`\n"
        f"- **Scoring**: `{meta['scoring']}` | **Best Epoch**: `{meta['best_epoch']}`\n"
        f"- **Local CV**: Full Val Bal-Acc `{meta['val_bal_acc']*100:.2f}%` (F1 `{meta['val_macro_f1']*100:.2f}%`) | "
        f"Official-Val Bal-Acc `{meta['off_val_bal_acc']*100:.2f}%` (F1 `{meta['off_val_macro_f1']*100:.2f}%`)\n"
    )

    cells = [
        ("markdown", title_md),
        (
            "code",
            f"""import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

t_start = time.perf_counter()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
BUNDLE_FILENAME = "{bundle_filename}"


def find_input_file(preferred_paths, filename):
    for p in preferred_paths:
        p = Path(p)
        if p.is_file():
            return p
    if INPUT_ROOT.exists():
        matches = sorted(INPUT_ROOT.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {{filename}} under {{preferred_paths}} or {{INPUT_ROOT}}")


TEST_PATH = find_input_file(
    [
        "/kaggle/input/competitions/name-that-llm/test.csv",
        "/kaggle/input/name-that-llm/test.csv",
    ],
    "test.csv",
)
BUNDLE_PATH = find_input_file(
    [
        f"/kaggle/input/datasets/{dataset_slug}/{{BUNDLE_FILENAME}}",
        f"/kaggle/input/{dataset_leaf}/{{BUNDLE_FILENAME}}",
    ],
    BUNDLE_FILENAME,
)
TOKENIZER_PATH = find_input_file(
    [
        f"/kaggle/input/datasets/{dataset_slug}/tokenizer.json",
        f"/kaggle/input/{dataset_leaf}/tokenizer.json",
    ],
    "tokenizer.json",
)
print(f"TEST_PATH      : {{TEST_PATH}}")
print(f"BUNDLE_PATH    : {{BUNDLE_PATH}}")
print(f"TOKENIZER_PATH : {{TOKENIZER_PATH}}")
""",
        ),
        (
            "code",
            """class ECABlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.kernel_size, padding=self.kernel_size // 2, bias=False)

    def forward(self, u: torch.Tensor, mask: torch.Tensor, lengths=None) -> torch.Tensor:
        denom = lengths.clamp(min=1.0).float() if lengths is not None else mask.sum(dim=2, dtype=torch.float32).clamp(min=1.0)
        g = u.sum(dim=2, dtype=torch.float32) / denom
        w = torch.sigmoid(F.conv1d(g.unsqueeze(1), self.conv.weight.float(), padding=self.kernel_size // 2)).squeeze(1)
        return u * w.to(dtype=u.dtype).unsqueeze(2)


class ResidualConv1DBlock(nn.Module):
    def __init__(self, embed_dim: int, conv_type: str, eca_mode: str = "none", eca_kernel_size: int = 0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.conv_type = str(conv_type)
        self.eca_mode = str(eca_mode)
        if conv_type == "std_k3":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        elif conv_type == "dw_k3":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        elif conv_type == "std_k5":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)
        elif conv_type == "dw_k5":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2, groups=embed_dim)
        elif conv_type == "multiscale_k235":
            branch_dim = embed_dim // 3
            self.conv_k2 = nn.Conv1d(embed_dim, branch_dim, kernel_size=2, padding=0)
            self.conv_k3 = nn.Conv1d(embed_dim, branch_dim, kernel_size=3, padding=1)
            self.conv_k5 = nn.Conv1d(embed_dim, branch_dim, kernel_size=5, padding=2)
            self.proj = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        elif conv_type == "bn_k3_r128":
            self.conv_down = nn.Conv1d(embed_dim, 128, kernel_size=3, padding=1)
            self.conv_up = nn.Conv1d(128, embed_dim, kernel_size=1)
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")
        self.eca = ECABlock1D(embed_dim, eca_kernel_size or 5) if self.eca_mode != "none" else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lengths=None) -> torch.Tensor:
        x = x * mask
        if self.conv_type in ("std_k3", "dw_k3", "std_k5", "dw_k5"):
            h = F.gelu(self.conv(x))
        elif self.conv_type == "multiscale_k235":
            h2 = self.conv_k2(F.pad(x, (0, 1)))
            h3 = self.conv_k3(x)
            h5 = self.conv_k5(x)
            h_cat = torch.cat((h2, h3, h5), dim=1) * mask
            h = F.gelu(self.proj(h_cat))
        elif self.conv_type == "bn_k3_r128":
            h_mid = F.gelu(self.conv_down(x)) * mask
            h = F.gelu(self.conv_up(h_mid))
        if self.eca is None:
            return (x + h) * mask
        if self.eca_mode == "inside_residual":
            return x + self.eca(h * mask, mask, lengths)
        if self.eca_mode == "post_residual":
            return self.eca((x + h) * mask, mask, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

try:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
except TypeError:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu")

models = list(bundle["models"])
w = bundle["weight"].to(device=device, dtype=torch.float32)
vocab_size = w.size(0)
embed_dim = w.size(1)

conv_block = None
if bundle.get("conv1d_config") is not None and bundle.get("conv1d_state_dict") is not None:
    ccfg = bundle["conv1d_config"]
    conv_block = ResidualConv1DBlock(
        embed_dim,
        ccfg["conv_type"],
        eca_mode=str(ccfg.get("eca_mode", "none")),
        eca_kernel_size=int(ccfg.get("eca_kernel_size", 0)),
    )
    conv_block.load_state_dict(bundle["conv1d_state_dict"])
    conv_block = conv_block.to(device).eval()

score_w = bundle["score_matrix"].to(device=device, dtype=torch.float32)
score_b = bundle["score_bias"].to(device=device, dtype=torch.float32) if bundle.get("score_bias") is not None else None
print(f"Loaded bundle metadata: {bundle.get('metadata')}")
del bundle

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
print(f"Ready in {time.perf_counter() - t_start:.2f}s | vocab_size={vocab_size}")
""",
        ),
        (
            "code",
            """test_df = pd.read_csv(TEST_PATH)
print(f"Loaded test.csv: shape={test_df.shape}, columns={list(test_df.columns)}")
assert "id" in test_df.columns and "text" in test_df.columns

texts = test_df["text"].tolist()
n_rows = len(texts)
pred_indices = np.zeros(n_rows, dtype=np.int64)
all_ids = []
non_empty_indices = []

t_inf = time.perf_counter()
for start in range(0, n_rows, 4096):
    end = min(start + 4096, n_rows)
    chunk = [("" if pd.isna(t) else str(t)) for t in texts[start:end]]
    encodings = tokenizer.encode_batch(chunk)
    for local_i, enc in enumerate(encodings):
        ids = [tid for tid in enc.ids if 0 <= tid < vocab_size]
        if ids:
            all_ids.append(ids)
            non_empty_indices.append(start + local_i)

lengths = np.array([len(ids) for ids in all_ids], dtype=np.int64)
order = np.argsort(lengths, kind="mergesort")
max_bs = 256
max_tokens = 32768

with torch.no_grad():
    s = 0
    n_ne = len(order)
    while s < n_ne:
        e = s + 1
        while e < n_ne and (e - s) < max_bs:
            if (e - s + 1) * int(lengths[order[e]]) > max_tokens:
                break
            e += 1
        batch_pos = order[s:e]
        s = e
        B = len(batch_pos)
        b_lens = lengths[batch_pos]
        L_max = int(b_lens.max())
        padded = np.zeros((B, L_max), dtype=np.int64)
        mask_np = np.zeros((B, 1, L_max), dtype=np.float32)
        for bi, idx_in_ne in enumerate(batch_pos):
            ids = all_ids[int(idx_in_ne)]
            ln = len(ids)
            padded[bi, :ln] = ids
            mask_np[bi, 0, :ln] = 1.0

        ids_t = torch.from_numpy(padded).to(device)
        mask_t = torch.from_numpy(mask_np).to(device)
        lens_t = torch.from_numpy(b_lens.astype(np.float32)).unsqueeze(1).to(device)

        x = F.embedding(ids_t, w).permute(0, 2, 1)
        y = conv_block(x, mask_t, lens_t) if conv_block is not None else (x * mask_t)
        h = y.sum(dim=2, dtype=torch.float32) / lens_t.clamp(min=1.0)
        z = F.normalize(h, p=2, dim=1)
        scores = z @ score_w.T
        if score_b is not None:
            scores = scores + score_b.unsqueeze(0)
        preds = scores.argmax(dim=1).cpu().numpy()
        for bi, idx_in_ne in enumerate(batch_pos):
            pred_indices[non_empty_indices[int(idx_in_ne)]] = int(preds[bi])

pred_models = [models[i] for i in pred_indices]
print(f"Inference finished on {n_rows:,d} rows in {time.perf_counter() - t_inf:.2f}s (non_empty={len(non_empty_indices):,d})")

out_path = WORK_DIR / "submission.parquet"
table = pa.table(
    {
        "id": pa.array(test_df["id"].astype(str).tolist(), type=pa.large_string()),
        "model": pa.array(pred_models, type=pa.large_string()),
    }
)
pq.write_table(table, out_path)

check_table = pq.read_table(out_path)
sub_df = check_table.to_pandas()
assert len(sub_df) == len(test_df), f"Row count mismatch: {len(sub_df)} != {len(test_df)}"
assert list(sub_df.columns) == ["id", "model"], f"Columns mismatch: {list(sub_df.columns)}"
assert sub_df["id"].isna().sum() == 0 and sub_df["model"].isna().sum() == 0
assert (sub_df["id"].astype(str).to_numpy() == test_df["id"].astype(str).to_numpy()).all()
assert set(sub_df["model"].unique()).issubset(set(models))
print(f"Saved valid submission to {out_path} ({out_path.stat().st_size:,d} bytes) | total={time.perf_counter()-t_start:.2f}s")
print(sub_df["model"].value_counts())
print(sub_df.head(10))
""",
        ),
    ]
    return {
        "cells": [
            {
                "cell_type": ctype,
                "metadata": {},
                "source": [line + "\n" for line in src.rstrip("\n").split("\n")],
                **({"execution_count": None, "outputs": []} if ctype == "code" else {}),
            }
            for ctype, src in cells
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export best Exp #5 Conv1D checkpoint for Kaggle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--scoring",
        choices=["centroid", "etf", "linear_probe"],
        default="centroid",
    )
    parser.add_argument("--fp16-weight", action="store_true", help="Store embedding weight in fp16 (~233 MB).")
    parser.add_argument("--enable-gpu", action="store_true", help="Enable GPU on Kaggle kernel.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--kernel-dir", type=Path, default=KERNEL_DIR)
    parser.add_argument("--dataset-slug", type=str, default=DATASET_SLUG)
    parser.add_argument("--kernel-slug", type=str, default=KERNEL_SLUG)
    parser.add_argument("--bundle-filename", type=str, default="exp5_conv1d_best_infer.pt")
    args = parser.parse_args()

    ckpt = load_pt(args.checkpoint)
    models = list(ckpt["models"])
    embed_dim = int(ckpt["embed_dim"])
    summary = ckpt["summary_record"]

    conv_cfg = ckpt.get("conv1d_config")
    conv_state = ckpt.get("conv1d_state_dict")
    conv_block: Optional[ResidualConv1DBlock] = None
    if conv_cfg is not None and conv_state is not None:
        conv_block = build_conv_block(
            conv_cfg["conv_type"],
            embed_dim=embed_dim,
            eca_mode=str(conv_cfg.get("eca_mode", "none")),
            eca_kernel_size=int(conv_cfg.get("eca_kernel_size", 0)),
        )
        assert conv_block is not None
        conv_block.load_state_dict(conv_state)
        conv_block.eval()

    score_bias: Optional[torch.Tensor] = None
    if args.scoring == "centroid":
        score_matrix = F.normalize(ckpt["train_centroids"].detach().cpu().float(), p=2, dim=1)
        val_m = summary["eval_centroid_val"]
        off_m = summary["eval_centroid_official_val"]
    elif args.scoring == "etf":
        score_matrix = ckpt["etf_matrix"].detach().cpu().float().T.contiguous()
        val_m = summary["eval_etf_val"]
        off_m = summary["eval_etf_official_val"]
    else:
        run_stem = args.checkpoint.name.replace("_embedder.pt", "")
        probe_path = args.checkpoint.parent / "extension" / f"{run_stem}_linear_probe.pt"
        p_ckpt = load_pt(probe_path)
        score_matrix = p_ckpt["linear_state_dict"]["weight"].detach().cpu().float().contiguous()
        score_bias = p_ckpt["linear_state_dict"]["bias"].detach().cpu().float().contiguous()
        val_m = summary["eval_linear_probe_val"]
        off_m = summary["eval_linear_probe_official_val"]

    w_full = ckpt["state_dict"]["weight"].detach().cpu().float().contiguous()
    w_store = w_full.half().contiguous() if args.fp16_weight else w_full

    dataset_dir = args.dataset_dir
    kernel_dir = args.kernel_dir
    dataset_slug = args.dataset_slug
    kernel_slug = args.kernel_slug
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    bundle_filename = args.bundle_filename
    meta = {
        "source_checkpoint": args.checkpoint.name,
        "loss_key": str(ckpt["loss_key"]),
        "conv_config": str(ckpt.get("conv_config", "none")),
        "eca_mode": str(ckpt.get("eca_mode", "none")),
        "eca_kernel_size": int(ckpt.get("eca_kernel_size", 0)),
        "pooling": str(ckpt.get("pooling", "mean")),
        "scoring": args.scoring,
        "best_epoch": int(ckpt["best_epoch"]),
        "val_bal_acc": float(val_m["balanced_acc"]),
        "val_macro_f1": float(val_m["macro_f1"]),
        "off_val_bal_acc": float(off_m["balanced_acc"]),
        "off_val_macro_f1": float(off_m["macro_f1"]),
    }

    bundle = {
        "weight": w_store,
        "conv1d_state_dict": conv_state,
        "conv1d_config": conv_cfg,
        "score_matrix": score_matrix,
        "score_bias": score_bias,
        "models": models,
        "metadata": meta,
    }
    bundle_path = dataset_dir / bundle_filename
    torch.save(bundle, bundle_path)
    shutil.copy2(TOKENIZER_SRC, dataset_dir / "tokenizer.json")
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": dataset_slug.split("/")[-1],
                "id": dataset_slug,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved bundle to {bundle_path} ({bundle_path.stat().st_size / 1e6:.1f} MB)")

    # Verify exact end-to-end string reproduction on official_val (539 rows)
    agg_df = pd.read_csv(
        ROOT_DIR / "aggregated_train.csv",
        usecols=["prompt_id", "text", "model", "is_official"],
    )
    is_official = agg_df["is_official"].astype(bool).to_numpy()
    prompts = agg_df["prompt_id"].astype(str).to_numpy()
    rng = np.random.default_rng(42)
    off_prompts = np.array(sorted(set(prompts[is_official])))
    rng.shuffle(off_prompts)
    val_off_set = set(off_prompts[: max(1, int(round(len(off_prompts) * 0.2)))].tolist())
    off_df = agg_df.loc[
        is_official & np.fromiter((p in val_off_set for p in prompts), dtype=bool, count=len(prompts))
    ].reset_index(drop=True)

    tokenizer = Tokenizer.from_file(str(dataset_dir / "tokenizer.json"))
    preds = predict_texts_conv1d(
        off_df["text"].tolist(),
        weight=w_store,
        conv_block=conv_block,
        score_matrix=score_matrix,
        score_bias=score_bias,
        models=models,
        tokenizer=tokenizer,
    )
    m2i = {m: i for i, m in enumerate(models)}
    y_true = np.array([m2i[m] for m in off_df["model"].tolist()], dtype=np.int64)
    y_pred = np.array([m2i[m] for m in preds], dtype=np.int64)
    cm = np.zeros((18, 18), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    recalls = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    precs = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    f1s = np.divide(2 * precs * recalls, precs + recalls, out=np.zeros_like(tp), where=(precs + recalls) > 0)
    bal_acc = float(recalls.mean())
    macro_f1 = float(f1s.mean())
    print(
        f"Verified Official-Val -> Bal-Acc: {bal_acc*100:.2f}% (expected {meta['off_val_bal_acc']*100:.2f}%) | "
        f"Macro-F1: {macro_f1*100:.2f}% (expected {meta['off_val_macro_f1']*100:.2f}%)"
    )
    assert abs(bal_acc - meta["off_val_bal_acc"]) < 0.002, f"Bal-Acc mismatch: {bal_acc} vs {meta['off_val_bal_acc']}"

    # Dry-run on data/test.csv
    test_df = pd.read_csv(ROOT_DIR / "data" / "test.csv")
    test_preds = predict_texts_conv1d(
        test_df["text"].tolist(),
        weight=w_store,
        conv_block=conv_block,
        score_matrix=score_matrix,
        score_bias=score_bias,
        models=models,
        tokenizer=tokenizer,
    )
    dry_out = ROOT_DIR / "kaggle_submission" / "dry_run_conv1d_submission.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array(test_df["id"].astype(str).tolist(), type=pa.large_string()),
                "model": pa.array(test_preds, type=pa.large_string()),
            }
        ),
        dry_out,
    )
    print(f"Dry-run test.csv predictions saved to {dry_out}:\n{pq.read_table(dry_out).to_pandas()}")

    # Write Kaggle kernel notebook & metadata
    (kernel_dir / "infer.ipynb").write_text(
        json.dumps(build_kaggle_notebook(bundle_filename, meta, dataset_slug=dataset_slug), indent=2) + "\n"
    )
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_slug,
                "title": kernel_slug.split("/")[-1],
                "code_file": "infer.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": bool(args.enable_gpu),
                "enable_tpu": False,
                "enable_internet": False,
                "dataset_sources": [dataset_slug],
                "competition_sources": ["name-that-llm"],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Generated Kaggle kernel at {kernel_dir / 'infer.ipynb'}")


if __name__ == "__main__":
    main()
