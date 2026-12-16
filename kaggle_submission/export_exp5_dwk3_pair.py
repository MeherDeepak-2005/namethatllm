"""Export and verify both improving Experiment #5 Conv1D (dw_k3) models for Kaggle submission.

Models exported (both Nearest Train Centroid scoring, exact ResidualConv1D dw_k3 + Mean Pooling):
  1. cosface_dw_k3        : cosface_mean_conv_dw_k3_adamw_e40_es5_prompt_group_embedder.pt
                            Val Bal-Acc 47.79% (F1 45.96%) | Off-Val Bal-Acc 48.23% (F1 46.28%)
  2. etf_dr_cosface_dw_k3 : etf_dr_cosface_mean_conv_dw_k3_adamw_e40_es5_prompt_group_embedder.pt
                            Val Bal-Acc 47.23% (F1 45.75%) | Off-Val Bal-Acc 47.87% (F1 46.41%)
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
EXP5_DIR = ROOT_DIR / "experiments" / "experiment_5"
if str(EXP5_DIR) not in sys.path:
    sys.path.insert(0, str(EXP5_DIR))

from experiment_5 import build_conv_block, load_pt  # noqa: E402
from export_exp5_conv1d import predict_texts_conv1d  # noqa: E402

TOKENIZER_SRC = ROOT_DIR / "kaggle_submission" / "dataset" / "tokenizer.json"
DATASET_DIR = ROOT_DIR / "kaggle_submission" / "conv1d_dwk3_dataset"
KERNELS_DIR = ROOT_DIR / "kaggle_submission" / "conv1d_dwk3_kernels"
DATASET_SLUG = "meherdeepak2005/namethatllm-exp5-conv1d-dwk3"

MODELS_SPEC = [
    (
        "cosface_dw_k3",
        "namethatllm-exp5-cosface-dwk3",
        "models/experiment_5/cosface_mean_conv_dw_k3_adamw_e40_es5_prompt_group_embedder.pt",
    ),
    (
        "etf_dr_cosface_dw_k3",
        "namethatllm-exp5-etf-dr-cosface-dwk3",
        "models/experiment_5/etf_dr_cosface_mean_conv_dw_k3_adamw_e40_es5_prompt_group_embedder.pt",
    ),
]


def make_notebook_json(tag: str, bundle_filename: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    title_md = (
        f"# Name That LLM — Experiment #5 Conv1D (`dw_k3`) Inference: `{tag}`\n\n"
        f"- **Architecture**: `nn.Embedding(151665, 768)` -> `x + GELU(Conv1d(768, 768, k=3, pad=1, groups=768))` -> `Mean Pool` -> `L2 Norm`\n"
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
        f"/kaggle/input/namethatllm-exp5-conv1d-dwk3/{{BUNDLE_FILENAME}}",
    ],
    BUNDLE_FILENAME,
)
TOKENIZER_PATH = find_input_file(
    [
        "/kaggle/input/datasets/{DATASET_SLUG}/tokenizer.json",
        "/kaggle/input/namethatllm-exp5-conv1d-dwk3/tokenizer.json",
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
            """class ResidualDWConv1D(nn.Module):
    def __init__(self, embed_dim: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=embed_dim
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x * mask
        y = x + F.gelu(self.conv(x))
        return y * mask


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

try:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
except TypeError:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu")

models = list(bundle["models"])
w = bundle["weight"].to(device=device, dtype=torch.float32)
vocab_size, embed_dim = w.size(0), w.size(1)

conv_block = ResidualDWConv1D(embed_dim=embed_dim, kernel_size=3)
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

        x = F.embedding(ids_t, w).permute(0, 2, 1)
        y = conv_block(x, mask_t)
        h = (y * mask_t).sum(dim=2) / lens_t.clamp(min=1.0)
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
                "title": "namethatllm-exp5-conv1d-dwk3",
                "id": DATASET_SLUG,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n"
    )

    # Official-val split for exact end-to-end string reproduction verification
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

    for tag, slug, rel_ckpt in MODELS_SPEC:
        ckpt_path = ROOT_DIR / rel_ckpt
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

        meta = {
            "tag": tag,
            "source_checkpoint": ckpt_path.name,
            "loss_key": str(ckpt["loss_key"]),
            "conv_config": str(ckpt["conv_config"]),
            "pooling": str(ckpt["pooling"]),
            "best_epoch": int(ckpt["best_epoch"]),
            "val_bal_acc": float(val_m["balanced_acc"]),
            "val_macro_f1": float(val_m["macro_f1"]),
            "off_val_bal_acc": float(off_m["balanced_acc"]),
            "off_val_macro_f1": float(off_m["macro_f1"]),
        }

        bundle_fname = f"{tag}.pt"
        bundle = {
            "weight": w_fp16,
            "conv1d_state_dict": conv_state,
            "conv1d_config": conv_cfg,
            "train_centroids": tr_cent,
            "models": models,
            "metadata": meta,
        }
        out_pt = DATASET_DIR / bundle_fname
        torch.save(bundle, out_pt)

        # Verify exact end-to-end string inference on official_val (539 rows) using saved fp16 bundle
        conv_blk = build_conv_block("dw_k3", embed_dim=w_fp16.size(1))
        assert conv_blk is not None
        conv_blk.load_state_dict(conv_state)
        conv_blk.eval()

        preds = predict_texts_conv1d(
            off_df["text"].tolist(),
            weight=w_fp16,
            conv_block=conv_blk,
            score_matrix=tr_cent,
            score_bias=None,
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
            f"[OK] {bundle_fname:24s} ({out_pt.stat().st_size/1e6:5.1f} MB) | "
            f"Verified Off-Val Bal={off_bal*100:.2f}% (exp {meta['off_val_bal_acc']*100:.2f}%), "
            f"F1={off_f1*100:.2f}% (exp {meta['off_val_macro_f1']*100:.2f}%)"
        )
        assert abs(off_bal - meta["off_val_bal_acc"]) < 0.002, f"Bal mismatch: {off_bal} vs {meta['off_val_bal_acc']}"
        assert abs(off_f1 - meta["off_val_macro_f1"]) < 0.002, f"F1 mismatch: {off_f1} vs {meta['off_val_macro_f1']}"

        # Dry run on data/test.csv
        t_preds = predict_texts_conv1d(
            test_df["text"].tolist(),
            weight=w_fp16,
            conv_block=conv_blk,
            score_matrix=tr_cent,
            score_bias=None,
            models=models,
            tokenizer=tokenizer,
        )
        print(f"     data/test.csv dry-run preds: {t_preds}")

        # Generate Kaggle kernel directory
        kdir = KERNELS_DIR / slug
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "infer.ipynb").write_text(
            json.dumps(make_notebook_json(tag, bundle_fname, meta), indent=2) + "\n"
        )
        (kdir / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": f"meherdeepak2005/{slug}",
                    "title": slug,
                    "code_file": "infer.ipynb",
                    "language": "python",
                    "kernel_type": "notebook",
                    "is_private": True,
                    "enable_gpu": False,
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

    print("\nBoth bundles verified and both Kaggle kernel directories generated!")


if __name__ == "__main__":
    main()
