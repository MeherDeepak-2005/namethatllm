"""Export and verify Experiment #6 RoPE + DWConv1D + ECA (`dw_k3_eca_in`, CosFace) for Kaggle submission.

Creates:
  - kaggle_submission/rope_dwk3_eca_dataset/cosface_rope_dw_k3_eca_in.pt
  - kaggle_submission/rope_dwk3_eca_dataset/tokenizer.json
  - kaggle_submission/rope_dwk3_eca_dataset/dataset-metadata.json
  - kaggle_submission/rope_dwk3_eca_kernels/namethatllm-exp6-cosface-rope-dwk3-eca-in/infer.ipynb
  - kaggle_submission/rope_dwk3_eca_kernels/namethatllm-exp6-cosface-rope-dwk3-eca-in/kernel-metadata.json

Verifies exact end-to-end string-to-prediction reproduction on official_val (539 rows)
against the checkpoint's recorded metrics before Kaggle upload.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
EXP5_DIR = ROOT_DIR / "experiments" / "experiment_5"
EXP6_DIR = ROOT_DIR / "experiments" / "experiment_6"
for _p in (str(EXP5_DIR), str(EXP6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiment_5 import build_conv_block, iter_length_sorted_token_batches, load_pt  # noqa: E402
from experiment_6 import RotaryPositionalEmbedding1D  # noqa: E402

TOKENIZER_SRC = ROOT_DIR / "kaggle_submission" / "dataset" / "tokenizer.json"
DATASET_DIR = ROOT_DIR / "kaggle_submission" / "rope_dwk3_eca_dataset"
KERNELS_DIR = ROOT_DIR / "kaggle_submission" / "rope_dwk3_eca_kernels"
DATASET_SLUG = "meherdeepak2005/namethatllm-exp6-rope-dwk3-eca"
KERNEL_SLUG = "namethatllm-exp6-cosface-rope-dwk3-eca-in"
DEFAULT_CKPT = (
    ROOT_DIR
    / "models"
    / "experiment_6"
    / "cosface_mean_rope_b10000_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group_embedder.pt"
)


def predict_texts_rope_dwk3_eca(
    texts: List[str],
    weight: torch.Tensor,
    rope: RotaryPositionalEmbedding1D,
    conv_block: torch.nn.Module,
    centroids: torch.Tensor,
    models: List[str],
    tokenizer: Tokenizer,
    max_batch_size: int = 256,
    max_tokens: int = 32768,
) -> List[str]:
    """End-to-end string inference matching experiment_6.py (Embedding -> RoPE -> DWConv1D+ECA -> MeanPool -> L2Norm)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = weight.to(device=device, dtype=torch.float32)
    vocab_size = w.size(0)
    rope = rope.to(device).eval()
    conv_block = conv_block.to(device).eval()
    cent = F.normalize(centroids.to(device=device, dtype=torch.float32), p=2, dim=1)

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

            x_bld = F.embedding(ids_t, w)
            x_bld = rope(x_bld)
            x = x_bld.permute(0, 2, 1)
            y = conv_block(x, mask_t, lens_t)
            h = y.sum(dim=2, dtype=torch.float32) / lens_t.clamp(min=1.0)
            z = F.normalize(h, p=2, dim=1)
            preds = (z @ cent.T).argmax(dim=1).cpu().numpy()
            for bi, idx_in_ne in enumerate(batch_pos):
                pred_indices[non_empty_indices[int(idx_in_ne)]] = int(preds[bi])

    return [models[i] for i in pred_indices]


def make_notebook_json(
    bundle_filename: str,
    meta: Dict[str, Any],
    dataset_slug: str = DATASET_SLUG,
) -> Dict[str, Any]:
    rope_cfg = meta["rope_config"]
    eca_mode = meta["eca_mode"]
    eca_k = meta["eca_kernel_size"]
    dataset_leaf = dataset_slug.split("/")[-1]
    title_md = (
        f"# Name That LLM — {meta['experiment']} RoPE + DWConv1D + ECA (`dw_k3_eca_in`, k={eca_k}) Inference\n\n"
        f"- **Architecture**: `nn.Embedding(151665, 768)` -> `RoPE(base={rope_cfg['base']}, layout={rope_cfg['layout']})` "
        f"-> `x_rope + ECA({eca_mode}, k={eca_k})(GELU(DWConv1d(768, k=3, pad=1, groups=768)(x_rope)))` -> `Mean Pool` -> `L2 Norm`\n"
        f"- **Checkpoint**: `{meta['source_checkpoint']}` (Best Ep `{meta['best_epoch']}`)\n"
        f"- **Scoring**: Nearest Train Centroid (`z @ train_centroids.T`)\n"
        f"- **Local CV**: Val Top-1 `{meta['val_top1_acc']*100:.2f}%` | Val Bal-Acc `{meta['val_bal_acc']*100:.2f}%` "
        f"(F1 `{meta['val_macro_f1']*100:.2f}%`) | Official-Val Bal-Acc `{meta['off_val_bal_acc']*100:.2f}%` "
        f"(F1 `{meta['off_val_macro_f1']*100:.2f}%`)\n"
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
        "/kaggle/input/datasets/{dataset_slug}/tokenizer.json",
        "/kaggle/input/{dataset_leaf}/tokenizer.json",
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
            """class RotaryPositionalEmbedding1D(nn.Module):
    def __init__(self, dim: int = 768, base: float = 10000.0, layout: str = "interleaved", init_max_seq_len: int = 2048):
        super().__init__()
        self.dim = int(dim)
        self.base = float(base)
        self.layout = str(layout)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / float(self.dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos_cached", torch.empty(0, dtype=torch.float32), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0, dtype=torch.float32), persistent=False)
        self._cached_len = 0
        self._build_cache(init_max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        alloc_len = ((max(int(seq_len), 2048) + 255) // 256) * 256
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        t = torch.arange(alloc_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self._cos_cached = torch.cos(freqs).unsqueeze(0)
        self._sin_cached = torch.sin(freqs).unsqueeze(0)
        self._cached_len = alloc_len

    def forward(self, x_bld: torch.Tensor) -> torch.Tensor:
        B, L, D = x_bld.shape
        if L > self._cached_len or self._cos_cached.device != x_bld.device or self._cos_cached.numel() == 0:
            self._build_cache(L, device=x_bld.device)
        cos = self._cos_cached[:, :L, :]
        sin = self._sin_cached[:, :L, :]
        orig_dtype = x_bld.dtype
        xf = x_bld.float()
        half = D // 2
        if self.layout == "interleaved":
            x_pairs = xf.view(B, L, half, 2)
            x_even = x_pairs[..., 0]
            x_odd = x_pairs[..., 1]
            out_even = x_even * cos - x_odd * sin
            out_odd = x_even * sin + x_odd * cos
            out = torch.stack((out_even, out_odd), dim=-1).reshape(B, L, D)
        else:
            x1 = xf[..., :half]
            x2 = xf[..., half:]
            out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.to(dtype=orig_dtype)


class ECABlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.kernel_size, padding=self.kernel_size // 2, bias=False)

    def forward(self, u: torch.Tensor, mask: torch.Tensor, lengths=None) -> torch.Tensor:
        denom = lengths.clamp(min=1.0).float() if lengths is not None else mask.sum(dim=2, dtype=torch.float32).clamp(min=1.0)
        g = u.sum(dim=2, dtype=torch.float32) / denom
        w = torch.sigmoid(
            F.conv1d(g.unsqueeze(1), self.conv.weight.float(), bias=None, padding=self.kernel_size // 2)
        ).squeeze(1)
        return u * w.to(dtype=u.dtype).unsqueeze(2)


class ResidualDWConv1DECA(nn.Module):
    def __init__(self, embed_dim: int, kernel_size: int = 3, eca_mode: str = "inside_residual", eca_kernel_size: int = 5):
        super().__init__()
        self.eca_mode = str(eca_mode)
        self.conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=embed_dim
        )
        self.eca = ECABlock1D(embed_dim, kernel_size=eca_kernel_size) if self.eca_mode != "none" else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lengths=None) -> torch.Tensor:
        x = x * mask
        h = F.gelu(self.conv(x))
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
vocab_size, embed_dim = w.size(0), w.size(1)

rcfg = bundle["rope_config"]
rope = RotaryPositionalEmbedding1D(
    dim=int(rcfg["dim"]),
    base=float(rcfg["base"]),
    layout=str(rcfg["layout"]),
).to(device).eval()

ccfg = bundle["conv1d_config"]
conv_block = ResidualDWConv1DECA(
    embed_dim=embed_dim,
    kernel_size=3,
    eca_mode=str(ccfg.get("eca_mode", "inside_residual")),
    eca_kernel_size=int(ccfg.get("eca_kernel_size", 5)),
)
conv_block.load_state_dict(bundle["conv1d_state_dict"])
conv_block = conv_block.to(device).eval()

centroids = F.normalize(bundle["train_centroids"].to(device=device, dtype=torch.float32), p=2, dim=1)
print(f"Loaded metadata: {bundle.get('metadata')}")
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

        x_bld = F.embedding(ids_t, w)
        x_bld = rope(x_bld)
        x = x_bld.permute(0, 2, 1)
        y = conv_block(x, mask_t, lens_t)
        h = y.sum(dim=2, dtype=torch.float32) / lens_t.clamp(min=1.0)
        z = F.normalize(h, p=2, dim=1)
        preds = (z @ centroids.T).argmax(dim=1).cpu().numpy()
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
assert list(sub_df.columns) == ["id", "model"]
assert sub_df["id"].isna().sum() == 0 and sub_df["model"].isna().sum() == 0
assert (sub_df["id"].astype(str).to_numpy() == test_df["id"].astype(str).to_numpy()).all()
assert set(sub_df["model"].unique()).issubset(set(models))
print(f"Saved valid submission to {out_path} ({out_path.stat().st_size:,d} bytes) | total={time.perf_counter()-t_start:.2f}s")
print(sub_df["model"].value_counts())
print(sub_df.head(5))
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--kernels-dir", type=Path, default=KERNELS_DIR)
    parser.add_argument("--dataset-slug", type=str, default=DATASET_SLUG)
    parser.add_argument("--kernel-slug", type=str, default=KERNEL_SLUG)
    parser.add_argument("--bundle-filename", type=str, default="cosface_rope_dw_k3_eca_in.pt")
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"

    dataset_dir = args.dataset_dir
    kernels_dir = args.kernels_dir
    dataset_slug = args.dataset_slug
    kernel_slug = args.kernel_slug
    dataset_title = dataset_slug.split("/")[-1]

    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernels_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(TOKENIZER_SRC, dataset_dir / "tokenizer.json")
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": dataset_title,
                "id": dataset_slug,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n"
    )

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
    test_df = pd.read_csv(ROOT_DIR / "data" / "test.csv")
    tokenizer = Tokenizer.from_file(str(dataset_dir / "tokenizer.json"))

    ckpt = load_pt(ckpt_path)
    models = list(ckpt["models"])
    m2i = {m: i for i, m in enumerate(models)}
    y_off_true = np.array([m2i[m] for m in off_df["model"].tolist()], dtype=np.int64)

    sr = ckpt["summary_record"]
    val_m = sr["eval_centroid_val"]
    off_m = sr["eval_centroid_official_val"]

    w_fp16 = ckpt["state_dict"]["weight"].detach().cpu().float().half().contiguous()
    tr_cent = F.normalize(ckpt["train_centroids"].detach().cpu().float(), p=2, dim=1).contiguous()
    conv_state = {k: v.detach().cpu().float().contiguous() for k, v in ckpt["conv1d_state_dict"].items()}
    conv_cfg = dict(ckpt["conv1d_config"])
    rope_cfg = dict(ckpt["rope_config"])
    eca_mode = str(ckpt["eca_mode"])
    eca_k = int(ckpt["eca_kernel_size"])

    meta = {
        "tag": "cosface_rope_dw_k3_eca_in",
        "experiment": ckpt.get("experiment", "experiment_6"),
        "source_checkpoint": ckpt_path.name,
        "loss_key": str(ckpt["loss_key"]),
        "conv_config": str(ckpt["conv_config"]),
        "eca_mode": eca_mode,
        "eca_kernel_size": eca_k,
        "rope_config": rope_cfg,
        "pooling": str(ckpt["pooling"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "val_top1_acc": float(val_m["top1_acc"]),
        "val_bal_acc": float(val_m["balanced_acc"]),
        "val_macro_f1": float(val_m["macro_f1"]),
        "off_val_bal_acc": float(off_m["balanced_acc"]),
        "off_val_macro_f1": float(off_m["macro_f1"]),
    }

    bundle_fname = args.bundle_filename
    bundle = {
        "weight": w_fp16,
        "rope_config": rope_cfg,
        "conv1d_state_dict": conv_state,
        "conv1d_config": conv_cfg,
        "train_centroids": tr_cent,
        "models": models,
        "metadata": meta,
    }
    out_pt = dataset_dir / bundle_fname
    torch.save(bundle, out_pt)

    # Verify exact end-to-end string inference on official_val (539 rows) using saved fp16 bundle
    rope = RotaryPositionalEmbedding1D(
        dim=int(rope_cfg["dim"]),
        base=float(rope_cfg["base"]),
        layout=str(rope_cfg["layout"]),
    )
    conv_blk = build_conv_block("dw_k3", embed_dim=w_fp16.size(1), eca_mode=eca_mode, eca_kernel_size=eca_k)
    assert conv_blk is not None
    conv_blk.load_state_dict(conv_state)
    conv_blk.eval()

    preds = predict_texts_rope_dwk3_eca(
        off_df["text"].tolist(),
        weight=w_fp16,
        rope=rope,
        conv_block=conv_blk,
        centroids=tr_cent,
        models=models,
        tokenizer=tokenizer,
    )
    y_pred = np.array([m2i[m] for m in preds], dtype=np.int64)
    cm = np.zeros((18, 18), dtype=np.int64)
    np.add.at(cm, (y_off_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    recalls = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0)
    precs = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    f1s = np.divide(2 * precs * recalls, precs + recalls, out=np.zeros_like(tp), where=(precs + recalls) > 0)
    off_bal = float(recalls.mean())
    off_f1 = float(f1s.mean())
    print(
        f"[OK] {bundle_fname} ({out_pt.stat().st_size/1e6:.1f} MB) | "
        f"Verified Off-Val Bal={off_bal*100:.2f}% (exp {meta['off_val_bal_acc']*100:.2f}%), "
        f"F1={off_f1*100:.2f}% (exp {meta['off_val_macro_f1']*100:.2f}%)"
    )
    assert abs(off_bal - meta["off_val_bal_acc"]) < 0.006, (
        f"Bal mismatch: {off_bal} vs {meta['off_val_bal_acc']}"
    )
    assert abs(off_f1 - meta["off_val_macro_f1"]) < 0.006, (
        f"F1 mismatch: {off_f1} vs {meta['off_val_macro_f1']}"
    )

    t_preds = predict_texts_rope_dwk3_eca(
        test_df["text"].tolist(),
        weight=w_fp16,
        rope=rope,
        conv_block=conv_blk,
        centroids=tr_cent,
        models=models,
        tokenizer=tokenizer,
    )
    print(f"     data/test.csv dry-run preds: {t_preds}")

    kdir = kernels_dir / kernel_slug
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "infer.ipynb").write_text(
        json.dumps(make_notebook_json(bundle_fname, meta, dataset_slug=dataset_slug), indent=2) + "\n"
    )
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"meherdeepak2005/{kernel_slug}",
                "title": kernel_slug,
                "code_file": "infer.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": False,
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
    print(f"\nVerified bundle and generated Kaggle kernel at {kdir}")


if __name__ == "__main__":
    main()
