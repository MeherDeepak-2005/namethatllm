"""Generate kaggle_submission/kernel/infer.ipynb (clean nbformat 4 notebook)."""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_PATH = ROOT_DIR / "kaggle_submission" / "kernel" / "infer.ipynb"

CELLS = [
    (
        "markdown",
        """# Name That LLM — Experiment #5 Inference (CosFace + Signed GeM Pooling + Nearest Train Centroid)

- **Checkpoint**: `cosface_gem_adamw_e40_es5_prompt_group_embedder.pt` (Best Epoch 6, GeM `p = 2.5142`)
- **Scoring**: Nearest L2-normalized GeM train centroid (`z @ train_centroids.T`)
- **Local CV**:
  - Full Val (68,605 unseen-prompt passages): Top-1 `50.04%`, Macro-F1 `46.53%`, Balanced Acc `47.90%`
  - Official-Val (539 official passages): Macro-F1 `46.70%`, Balanced Acc `48.61%`
""",
    ),
    (
        "code",
        """import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

t_start = time.perf_counter()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")


def find_input_file(preferred_paths, filename):
    for p in preferred_paths:
        p = Path(p)
        if p.is_file():
            return p
    if INPUT_ROOT.exists():
        matches = sorted(INPUT_ROOT.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {filename} under {preferred_paths} or {INPUT_ROOT}")


TEST_PATH = find_input_file(
    [
        "/kaggle/input/competitions/name-that-llm/test.csv",
        "/kaggle/input/name-that-llm/test.csv",
    ],
    "test.csv",
)
BUNDLE_PATH = find_input_file(
    [
        "/kaggle/input/datasets/meherdeepak2005/namethatllm-exp5-cosface-gem/cosface_gem_infer.pt",
        "/kaggle/input/namethatllm-exp5-cosface-gem/cosface_gem_infer.pt",
    ],
    "cosface_gem_infer.pt",
)
TOKENIZER_PATH = find_input_file(
    [
        "/kaggle/input/datasets/meherdeepak2005/namethatllm-exp5-cosface-gem/tokenizer.json",
        "/kaggle/input/namethatllm-exp5-cosface-gem/tokenizer.json",
    ],
    "tokenizer.json",
)

print(f"TEST_PATH      : {TEST_PATH}")
print(f"BUNDLE_PATH    : {BUNDLE_PATH}")
print(f"TOKENIZER_PATH : {TOKENIZER_PATH}")
""",
    ),
    (
        "code",
        """# Load model bundle & offline Qwen/Qwen2.5-7B tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

try:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
except TypeError:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu")

models = list(bundle["models"])
gem_p = float(bundle["gem_p"])
gem_cfg = bundle["gem_config"]
eps_pow = float(gem_cfg["eps_pow"])
eps_root = float(gem_cfg["eps_root"])

print(f"Loaded {len(models)} classes | GeM p={gem_p:.6f} | eps_pow={eps_pow} | eps_root={eps_root}")
print(f"Metadata: {bundle.get('metadata', {})}")

# Pre-transform full embedding table once for Signed GeM pooling
w = bundle["weight"].to(device=device, dtype=torch.float32)
exp_pow = 0.5 * (gem_p - 1.0)
w_pow = w * (w * w + (eps_pow * eps_pow)).pow(exp_pow)
del w

centroids = F.normalize(
    bundle["train_centroids"].to(device=device, dtype=torch.float32), p=2, dim=1
)
del bundle

vocab_size = w_pow.size(0)
exp_root = 0.5 * (1.0 / gem_p - 1.0)
tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
print(f"Ready in {time.perf_counter() - t_start:.2f}s | vocab_size={vocab_size}")
""",
    ),
    (
        "code",
        """# Run batched Signed GeM + Nearest Train Centroid inference on test.csv
test_df = pd.read_csv(TEST_PATH)
print(f"Loaded test.csv: shape={test_df.shape}, columns={list(test_df.columns)}")
assert "id" in test_df.columns and "text" in test_df.columns, f"Unexpected columns: {test_df.columns}"

texts = test_df["text"].tolist()
n_rows = len(texts)
batch_size = 4096
pred_indices = np.zeros(n_rows, dtype=np.int64)
empty_count = 0

t_inf = time.perf_counter()
with torch.no_grad():
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        chunk = [("" if pd.isna(t) else str(t)) for t in texts[start:end]]
        encodings = tokenizer.encode_batch(chunk)

        flat_ids = []
        offsets = []
        non_empty_local = []
        for local_i, enc in enumerate(encodings):
            ids = [tid for tid in enc.ids if 0 <= tid < vocab_size]
            if ids:
                offsets.append(len(flat_ids))
                flat_ids.extend(ids)
                non_empty_local.append(local_i)
            else:
                empty_count += 1

        if non_empty_local:
            b_ids = torch.tensor(flat_ids, dtype=torch.long, device=device)
            b_off = torch.tensor(offsets, dtype=torch.long, device=device)
            m = F.embedding_bag(b_ids, w_pow, b_off, mode="mean")
            h = m * (m * m + (eps_root * eps_root)).pow(exp_root)
            z = F.normalize(h, p=2, dim=1)
            scores = z @ centroids.T
            preds = scores.argmax(dim=1).cpu().numpy()
            for local_i, p_idx in zip(non_empty_local, preds):
                pred_indices[start + local_i] = int(p_idx)

        if end == n_rows or (start // batch_size) % 5 == 4:
            print(f"  Encoded {end:,d}/{n_rows:,d} rows ({time.perf_counter() - t_inf:.2f}s)")

pred_models = [models[i] for i in pred_indices]
print(f"Inference finished in {time.perf_counter() - t_inf:.2f}s (empty passages={empty_count})")
""",
    ),
    (
        "code",
        """# Save submission.parquet matching sample_submission.parquet schema & validate strictly
out_path = WORK_DIR / "submission.parquet"
ids_list = test_df["id"].astype(str).tolist()

table = pa.table(
    {
        "id": pa.array(ids_list, type=pa.large_string()),
        "model": pa.array(pred_models, type=pa.large_string()),
    }
)
pq.write_table(table, out_path)

# Read back and verify
check_table = pq.read_table(out_path)
sub_df = check_table.to_pandas()
assert len(sub_df) == len(test_df), f"Row count mismatch: {len(sub_df)} != {len(test_df)}"
assert list(sub_df.columns) == ["id", "model"], f"Column mismatch: {list(sub_df.columns)}"
assert sub_df["id"].isna().sum() == 0 and sub_df["model"].isna().sum() == 0, "Null values found!"
assert (sub_df["id"].astype(str).to_numpy() == test_df["id"].astype(str).to_numpy()).all(), "ID order mismatch!"
valid_set = set(models)
assert set(sub_df["model"].unique()).issubset(valid_set), "Invalid model labels predicted!"

print(f"Saved valid submission to {out_path} ({out_path.stat().st_size:,d} bytes)")
print("Schema:")
print(check_table.schema)
print("\\nPrediction counts:")
print(sub_df["model"].value_counts())
print("\\nHead:")
print(sub_df.head(10))
print(f"\\nTotal runtime: {time.perf_counter() - t_start:.2f}s")
""",
    ),
]


def main():
    nb = {
        "cells": [
            {
                "cell_type": ctype,
                "metadata": {},
                "source": [line + "\n" for line in src.rstrip("\n").split("\n")],
                **({"execution_count": None, "outputs": []} if ctype == "code" else {}),
            }
            for ctype, src in CELLS
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, indent=2) + "\n")
    print(f"Wrote {NB_PATH}")


if __name__ == "__main__":
    main()
