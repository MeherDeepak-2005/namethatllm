"""Export and verify the best Experiment #5 BiLSTM model for Kaggle submission.

Model exported (Nearest Train Centroid scoring, exact ResidualLSTMBlock BiLSTM + Mean Pooling):
  - cosface_bilstm_med256 : cosface_mean_bilstm_med_bn256_1L_adamw_e40_es5_llr1e-3_bf16_prompt_group_embedder.pt
    Architecture: nn.Embedding(151665, 768)
      -> ResidualLSTMBlock: Linear(768->256) -> 1L BiLSTM(256, 256) -> Linear(512->768) + residual
      -> Masked Mean Pooling -> L2 Norm
    Local CV (Nearest Centroid): Val Bal-Acc ~46.54% (F1 ~44.60%) | Off-Val Bal-Acc ~47.84% (F1 ~45.84%)
"""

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
if str(EXP5_DIR) not in sys.path:
    sys.path.insert(0, str(EXP5_DIR))

from experiment_5 import load_pt  # noqa: E402
from extension_lstm_experiment import ResidualLSTMBlock  # noqa: E402

TOKENIZER_SRC = ROOT_DIR / "kaggle_submission" / "dataset" / "tokenizer.json"
DATASET_DIR = ROOT_DIR / "kaggle_submission" / "bilstm_med256_dataset"
KERNELS_DIR = ROOT_DIR / "kaggle_submission" / "bilstm_med256_kernels"
DATASET_SLUG = "meherdeepak2005/namethatllm-exp5-bilstm-med256"
KERNEL_SLUG = "namethatllm-exp5-cosface-bilstm-med256"
TAG = "cosface_bilstm_med256"
REL_CKPT = "models/experiment_5/cosface_mean_bilstm_med_bn256_1L_adamw_e40_es5_llr1e-3_bf16_prompt_group_embedder.pt"


@torch.no_grad()
def predict_texts_bilstm(
    texts: List[Any],
    weight: torch.Tensor,
    lstm_block: ResidualLSTMBlock,
    centroids: torch.Tensor,
    models: List[str],
    tokenizer: Tokenizer,
    device: torch.device = torch.device("cpu"),
    max_bs: int = 256,
    max_tokens: int = 32768,
) -> List[str]:
    vocab_size = weight.size(0)
    w = weight.to(device=device, dtype=torch.float32)
    cent = F.normalize(centroids.to(device=device, dtype=torch.float32), p=2, dim=1)
    lstm_block = lstm_block.to(device).eval()

    n_rows = len(texts)
    pred_indices = np.zeros(n_rows, dtype=np.int64)
    all_ids: List[List[int]] = []
    non_empty_indices: List[int] = []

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
    n_ne = len(order)
    s = 0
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
        mask_np = np.zeros((B, L_max, 1), dtype=np.float32)
        for bi, idx_in_ne in enumerate(batch_pos):
            ids = all_ids[int(idx_in_ne)]
            ln = len(ids)
            padded[bi, :ln] = ids
            mask_np[bi, :ln, 0] = 1.0

        ids_t = torch.from_numpy(padded).to(device)
        mask_bl1 = torch.from_numpy(mask_np).to(device)
        lens_1d = torch.from_numpy(b_lens.astype(np.float32)).to(device)

        x_bld = F.embedding(ids_t, w)
        y_bld = lstm_block(x_bld, mask_bl1, lens_1d)
        h = (y_bld.float() * mask_bl1).sum(dim=1) / lens_1d.unsqueeze(1).clamp(min=1.0)
        z = F.normalize(h, p=2, dim=1)
        preds = (z @ cent.T).argmax(dim=1).cpu().numpy()
        for bi, idx_in_ne in enumerate(batch_pos):
            pred_indices[non_empty_indices[int(idx_in_ne)]] = int(preds[bi])

    return [models[i] for i in pred_indices]


def make_notebook_json(tag: str, bundle_filename: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    title_md = (
        f"# Name That LLM — Experiment #5 Best BiLSTM Inference: `{tag}`\n\n"
        f"- **Architecture**: `nn.Embedding(151665, 768)` -> `x + Linear(512->768)(1L BiLSTM(256, 256)(Linear(768->256)(x)))` -> `Mean Pool` -> `L2 Norm`\n"
        f"- **Checkpoint**: `{meta['source_checkpoint']}` (Best Ep `{meta['best_epoch']}`)\n"
        f"- **Scoring**: Nearest Train Centroid (`z @ train_centroids.T`)\n"
        f"- **Local CV**: Val Bal-Acc `{meta['val_bal_acc']*100:.2f}%` (F1 `{meta['val_macro_f1']*100:.2f}%`) | "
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
        f"/kaggle/input/datasets/{DATASET_SLUG}/{{BUNDLE_FILENAME}}",
        f"/kaggle/input/namethatllm-exp5-bilstm-med256/{{BUNDLE_FILENAME}}",
    ],
    BUNDLE_FILENAME,
)
TOKENIZER_PATH = find_input_file(
    [
        "/kaggle/input/datasets/{DATASET_SLUG}/tokenizer.json",
        "/kaggle/input/namethatllm-exp5-bilstm-med256/tokenizer.json",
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
            """def build_rev_idx(lengths_1d: torch.Tensor, L_max: int) -> torch.Tensor:
    ar = torch.arange(L_max, device=lengths_1d.device, dtype=torch.long).unsqueeze(0)
    ln = lengths_1d.to(dtype=torch.long).unsqueeze(1)
    return torch.where(ar < ln, (ln - 1 - ar).clamp(min=0), ar)


class ResidualLSTMBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        in_proj_dim: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.in_proj_dim = int(in_proj_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.dropout_p = float(dropout)
        self.num_dirs = 2 if self.bidirectional else 1

        self.in_proj = nn.Linear(self.embed_dim, self.in_proj_dim)
        self.fwd_layers = nn.ModuleList()
        self.bwd_layers = nn.ModuleList() if self.bidirectional else None

        curr_dim = self.in_proj_dim
        for _ in range(self.num_layers):
            self.fwd_layers.append(nn.LSTM(curr_dim, self.hidden_size, num_layers=1, batch_first=True))
            if self.bwd_layers is not None:
                self.bwd_layers.append(nn.LSTM(curr_dim, self.hidden_size, num_layers=1, batch_first=True))
            curr_dim = self.hidden_size * self.num_dirs

        self.drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()
        self.out_proj = nn.Linear(curr_dim, self.embed_dim)

    def forward(self, x_bld: torch.Tensor, mask_bl1: torch.Tensor, lengths_1d: torch.Tensor) -> torch.Tensor:
        x = x_bld * mask_bl1
        h = self.in_proj(x) * mask_bl1
        rev_idx = build_rev_idx(lengths_1d, x.size(1)) if self.bidirectional else None

        for layer_i in range(self.num_layers):
            h_f, _ = self.fwd_layers[layer_i](h)
            if self.bwd_layers is not None:
                rev_in = rev_idx.unsqueeze(2).expand(-1, -1, h.size(2))
                h_rev = h.gather(1, rev_in)
                h_b_rev, _ = self.bwd_layers[layer_i](h_rev)
                rev_out = rev_idx.unsqueeze(2).expand(-1, -1, h_b_rev.size(2))
                h_b = h_b_rev.gather(1, rev_out)
                h = torch.cat((h_f, h_b), dim=2) * mask_bl1
            else:
                h = h_f * mask_bl1
            if layer_i + 1 < self.num_layers:
                h = self.drop(h) * mask_bl1

        delta = self.out_proj(self.drop(h))
        return (x + delta) * mask_bl1


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

try:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
except TypeError:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu")

models = list(bundle["models"])
w = bundle["weight"].to(device=device, dtype=torch.float32)
vocab_size, embed_dim = w.size(0), w.size(1)

lcfg = bundle["lstm_config"]
lstm_block = ResidualLSTMBlock(
    embed_dim=int(lcfg["embed_dim"]),
    in_proj_dim=int(lcfg["in_proj_dim"]),
    hidden_size=int(lcfg["hidden_size"]),
    num_layers=int(lcfg["num_layers"]),
    bidirectional=bool(lcfg["bidirectional"]),
    dropout=float(lcfg["dropout"]),
)
lstm_block.load_state_dict(bundle["lstm_state_dict"])
lstm_block = lstm_block.to(device).eval()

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
        mask_np = np.zeros((B, L_max, 1), dtype=np.float32)
        for bi, idx_in_ne in enumerate(batch_pos):
            ids = all_ids[int(idx_in_ne)]
            ln = len(ids)
            padded[bi, :ln] = ids
            mask_np[bi, :ln, 0] = 1.0

        ids_t = torch.from_numpy(padded).to(device)
        mask_bl1 = torch.from_numpy(mask_np).to(device)
        lens_1d = torch.from_numpy(b_lens.astype(np.float32)).to(device)

        x_bld = F.embedding(ids_t, w)
        y_bld = lstm_block(x_bld, mask_bl1, lens_1d)
        h = (y_bld.float() * mask_bl1).sum(dim=1) / lens_1d.unsqueeze(1).clamp(min=1.0)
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
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(TOKENIZER_SRC, DATASET_DIR / "tokenizer.json")
    (DATASET_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "namethatllm-exp5-bilstm-med256",
                "id": DATASET_SLUG,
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
    tokenizer = Tokenizer.from_file(str(DATASET_DIR / "tokenizer.json"))

    ckpt_path = ROOT_DIR / REL_CKPT
    ckpt = load_pt(ckpt_path)
    models = list(ckpt["models"])
    m2i = {m: i for i, m in enumerate(models)}
    y_off_true = np.array([m2i[m] for m in off_df["model"].tolist()], dtype=np.int64)

    sr = ckpt["summary_record"]
    val_m = sr["eval_centroid_val"]
    off_m = sr["eval_centroid_official_val"]

    w_fp16 = ckpt["state_dict"]["weight"].detach().cpu().float().half().contiguous()
    tr_cent = F.normalize(ckpt["train_centroids"].detach().cpu().float(), p=2, dim=1).contiguous()
    lstm_state = {k: v.detach().cpu().float().contiguous() for k, v in ckpt["lstm_state_dict"].items()}
    lstm_cfg = dict(ckpt["lstm_config"])

    meta = {
        "tag": TAG,
        "source_checkpoint": ckpt_path.name,
        "loss_key": str(ckpt["loss_key"]),
        "direction": str(ckpt["direction"]),
        "param_name": str(ckpt["param_name"]),
        "pooling": str(ckpt["pooling"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "val_bal_acc": float(val_m["balanced_acc"]),
        "val_macro_f1": float(val_m["macro_f1"]),
        "off_val_bal_acc": float(off_m["balanced_acc"]),
        "off_val_macro_f1": float(off_m["macro_f1"]),
    }

    bundle_fname = f"{TAG}.pt"
    bundle = {
        "weight": w_fp16,
        "lstm_state_dict": lstm_state,
        "lstm_config": lstm_cfg,
        "train_centroids": tr_cent,
        "models": models,
        "metadata": meta,
    }
    out_pt = DATASET_DIR / bundle_fname
    torch.save(bundle, out_pt)

    # Verify exact end-to-end string inference on official_val (539 rows) using saved fp16 bundle
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    lstm_blk = ResidualLSTMBlock(
        embed_dim=int(lstm_cfg["embed_dim"]),
        in_proj_dim=int(lstm_cfg["in_proj_dim"]),
        hidden_size=int(lstm_cfg["hidden_size"]),
        num_layers=int(lstm_cfg["num_layers"]),
        bidirectional=bool(lstm_cfg["bidirectional"]),
        dropout=float(lstm_cfg["dropout"]),
    )
    lstm_blk.load_state_dict(lstm_state)
    lstm_blk.eval()

    preds = predict_texts_bilstm(
        off_df["text"].tolist(),
        weight=w_fp16,
        lstm_block=lstm_blk,
        centroids=tr_cent,
        models=models,
        tokenizer=tokenizer,
        device=device,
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
        f"[OK] {bundle_fname:28s} ({out_pt.stat().st_size/1e6:5.1f} MB) | "
        f"Verified Off-Val Bal={off_bal*100:.2f}% (exp {meta['off_val_bal_acc']*100:.2f}%), "
        f"F1={off_f1*100:.2f}% (exp {meta['off_val_macro_f1']*100:.2f}%)"
    )
    assert abs(off_bal - meta["off_val_bal_acc"]) < 0.005, f"Bal mismatch: {off_bal} vs {meta['off_val_bal_acc']}"
    assert abs(off_f1 - meta["off_val_macro_f1"]) < 0.005, f"F1 mismatch: {off_f1} vs {meta['off_val_macro_f1']}"

    # Dry run on data/test.csv
    t_preds = predict_texts_bilstm(
        test_df["text"].tolist(),
        weight=w_fp16,
        lstm_block=lstm_blk,
        centroids=tr_cent,
        models=models,
        tokenizer=tokenizer,
        device=device,
    )
    print(f"     data/test.csv dry-run preds: {t_preds}")

    # Generate Kaggle kernel directory (GPU-enabled for fast BiLSTM inference)
    kdir = KERNELS_DIR / KERNEL_SLUG
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "infer.ipynb").write_text(
        json.dumps(make_notebook_json(TAG, bundle_fname, meta), indent=2) + "\n"
    )
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"meherdeepak2005/{KERNEL_SLUG}",
                "title": KERNEL_SLUG,
                "code_file": "infer.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": False,
                "dataset_sources": [DATASET_SLUG],
                "competition_sources": ["name-that-llm"],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nBundle verified and Kaggle kernel directory generated at {kdir}!")


if __name__ == "__main__":
    main()
