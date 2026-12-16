"""Export 4 Experiment #4 models for CV-LB correlation proof on Kaggle name-that-llm.

Selected 4-model ladder (paired with already-scored Exp #5 CosFace+GeM @ 0.445 LB):
  1. exp4_logsumexp : Val Bal-Acc 0.2284 | Off-Val Bal-Acc 0.2352
  2. exp4_fisher    : Val Bal-Acc 0.3285 | Off-Val Bal-Acc 0.3692
  3. exp4_supcon    : Val Bal-Acc 0.4073 | Off-Val Bal-Acc 0.4225
  4. exp4_cosface   : Val Bal-Acc 0.4774 | Off-Val Bal-Acc 0.4824
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = (
    ROOT_DIR
    / "models"
    / "experiment_4"
    / ".cache"
    / "passages_prompt_group_vf0p200_s42.pt"
)
TOKENIZER_SRC = ROOT_DIR / "kaggle_submission" / "dataset" / "tokenizer.json"
CORR_DATASET_DIR = ROOT_DIR / "kaggle_submission" / "corr_dataset"
CORR_KERNELS_DIR = ROOT_DIR / "kaggle_submission" / "corr_kernels"
DATASET_SLUG = "meherdeepak2005/namethatllm-exp4-corr-probe"

MODELS_SPEC = [
    (
        "exp4_logsumexp",
        "namethatllm-corr-exp4-logsumexp",
        "models/experiment_4/centroid_logsumexp_adamw_e100_prompt_group_embedder.pt",
        0.2284,
        0.2352,
    ),
    (
        "exp4_fisher",
        "namethatllm-corr-exp4-fisher",
        "models/experiment_4/fisher_adamw_e5_prompt_group_embedder.pt",
        0.3285,
        0.3692,
    ),
    (
        "exp4_supcon",
        "namethatllm-corr-exp4-supcon",
        "models/experiment_4/supcon_adamw_e5_prompt_group_embedder.pt",
        0.4073,
        0.4225,
    ),
    (
        "exp4_cosface",
        "namethatllm-corr-exp4-cosface",
        "models/experiment_4/cosface_adamw_e5_prompt_group_embedder.pt",
        0.4774,
        0.4824,
    ),
]


def encode_mean_csr(active_w: torch.Tensor, csr: dict, batch_size: int = 8192):
    flat = csr["flat_ids"].numpy()
    off = csr["offsets"].numpy()
    labels = csr["labels"]
    n = len(labels)
    out = torch.empty((n, active_w.size(1)), dtype=torch.float32)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            s0, e1 = int(off[s]), int(off[e])
            b_ids = torch.from_numpy(flat[s0:e1].astype(np.int64))
            b_off = torch.from_numpy((off[s:e] - s0).astype(np.int64))
            m = F.embedding_bag(b_ids, active_w, b_off, mode="mean")
            out[s:e] = F.normalize(m, p=2, dim=1)
    return out, labels.numpy()


def predict_texts_mean(texts, weight_fp16, train_centroids, models, tokenizer, batch_size=4096):
    w = weight_fp16.float()
    centroids = F.normalize(train_centroids.float(), p=2, dim=1)
    vocab_size = w.size(0)
    n = len(texts)
    pred_indices = np.zeros(n, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = [("" if pd.isna(t) else str(t)) for t in texts[start:end]]
            encodings = tokenizer.encode_batch(chunk)
            flat_ids, offsets, non_empty_local = [], [], []
            for local_i, enc in enumerate(encodings):
                ids = [tid for tid in enc.ids if 0 <= tid < vocab_size]
                if ids:
                    offsets.append(len(flat_ids))
                    flat_ids.extend(ids)
                    non_empty_local.append(local_i)
            if not non_empty_local:
                continue
            b_ids = torch.tensor(flat_ids, dtype=torch.long)
            b_off = torch.tensor(offsets, dtype=torch.long)
            m = F.embedding_bag(b_ids, w, b_off, mode="mean")
            z = F.normalize(m, p=2, dim=1)
            preds = (z @ centroids.T).argmax(dim=1).numpy()
            for local_i, p_idx in zip(non_empty_local, preds):
                pred_indices[start + local_i] = int(p_idx)
    return [models[i] for i in pred_indices]


def make_notebook_json(tag: str, bundle_filename: str, val_bal: float, off_bal: float) -> dict:
    cells = [
        (
            "markdown",
            f"# Name That LLM — CV-LB Correlation Probe: `{tag}`\n\n"
            f"- Mean-pooled Experiment #4 embedder + Nearest Train Centroid\n"
            f"- Local Val Balanced Acc: `{val_bal:.4f}` | Official-Val Balanced Acc: `{off_bal:.4f}`\n",
        ),
        (
            "code",
            f"""import time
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
    raise FileNotFoundError(f"Could not locate {{filename}}")


TEST_PATH = find_input_file(
    [
        "/kaggle/input/competitions/name-that-llm/test.csv",
        "/kaggle/input/name-that-llm/test.csv",
    ],
    "test.csv",
)
BUNDLE_PATH = find_input_file(
    [
        f"/kaggle/input/datasets/meherdeepak2005/namethatllm-exp4-corr-probe/{{BUNDLE_FILENAME}}",
        f"/kaggle/input/namethatllm-exp4-corr-probe/{{BUNDLE_FILENAME}}",
    ],
    BUNDLE_FILENAME,
)
TOKENIZER_PATH = find_input_file(
    [
        "/kaggle/input/datasets/meherdeepak2005/namethatllm-exp4-corr-probe/tokenizer.json",
        "/kaggle/input/namethatllm-exp4-corr-probe/tokenizer.json",
    ],
    "tokenizer.json",
)
print(f"TEST_PATH={{TEST_PATH}}")
print(f"BUNDLE_PATH={{BUNDLE_PATH}}")
print(f"TOKENIZER_PATH={{TOKENIZER_PATH}}")
""",
        ),
        (
            "code",
            """try:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
except TypeError:
    bundle = torch.load(BUNDLE_PATH, map_location="cpu")

models = list(bundle["models"])
w = bundle["weight"].float()
centroids = F.normalize(bundle["train_centroids"].float(), p=2, dim=1)
vocab_size = w.size(0)
print(f"Loaded {bundle.get('metadata')} | vocab_size={vocab_size} in {time.perf_counter()-t_start:.2f}s")
del bundle

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
test_df = pd.read_csv(TEST_PATH)
texts = test_df["text"].tolist()
n_rows = len(texts)
batch_size = 4096
pred_indices = np.zeros(n_rows, dtype=np.int64)

t_inf = time.perf_counter()
with torch.no_grad():
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        chunk = [("" if pd.isna(t) else str(t)) for t in texts[start:end]]
        encodings = tokenizer.encode_batch(chunk)
        flat_ids, offsets, non_empty_local = [], [], []
        for local_i, enc in enumerate(encodings):
            ids = [tid for tid in enc.ids if 0 <= tid < vocab_size]
            if ids:
                offsets.append(len(flat_ids))
                flat_ids.extend(ids)
                non_empty_local.append(local_i)
        if non_empty_local:
            b_ids = torch.tensor(flat_ids, dtype=torch.long)
            b_off = torch.tensor(offsets, dtype=torch.long)
            m = F.embedding_bag(b_ids, w, b_off, mode="mean")
            z = F.normalize(m, p=2, dim=1)
            preds = (z @ centroids.T).argmax(dim=1).numpy()
            for local_i, p_idx in zip(non_empty_local, preds):
                pred_indices[start + local_i] = int(p_idx)

pred_models = [models[i] for i in pred_indices]
print(f"Inference done on {n_rows:,d} rows in {time.perf_counter()-t_inf:.2f}s")

out_path = WORK_DIR / "submission.parquet"
table = pa.table(
    {
        "id": pa.array(test_df["id"].astype(str).tolist(), type=pa.large_string()),
        "model": pa.array(pred_models, type=pa.large_string()),
    }
)
pq.write_table(table, out_path)
sub_df = pq.read_table(out_path).to_pandas()
assert len(sub_df) == len(test_df)
assert list(sub_df.columns) == ["id", "model"]
assert sub_df["id"].isna().sum() == 0 and sub_df["model"].isna().sum() == 0
assert (sub_df["id"].astype(str).to_numpy() == test_df["id"].astype(str).to_numpy()).all()
assert set(sub_df["model"].unique()).issubset(set(models))
print(f"Saved {out_path} ({out_path.stat().st_size:,d} bytes) | total={time.perf_counter()-t_start:.2f}s")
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


def main():
    CORR_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    CORR_KERNELS_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(TOKENIZER_SRC, CORR_DATASET_DIR / "tokenizer.json")
    (CORR_DATASET_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "namethatllm-exp4-corr-probe",
                "id": DATASET_SLUG,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n"
    )

    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    active_ids = cache["active_token_ids"]
    models = list(cache["models"])
    n_classes = len(models)

    # Load official_val rows for end-to-end string tokenization verification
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
    m2i = {m: i for i, m in enumerate(models)}
    y_off_true = np.array([m2i[m] for m in off_df["model"].tolist()], dtype=np.int64)
    tokenizer = Tokenizer.from_file(str(CORR_DATASET_DIR / "tokenizer.json"))

    for tag, slug, rel_ckpt, exp_val_bal, exp_off_bal in MODELS_SPEC:
        ckpt_path = ROOT_DIR / rel_ckpt
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        w_full = c["state_dict"]["weight"].detach().cpu().float()
        w_act = w_full[active_ids]
        z_tr, y_tr = encode_mean_csr(w_act, cache["train_csr"])
        sums = torch.zeros((n_classes, w_act.size(1)), dtype=torch.float32)
        cnts = torch.zeros(n_classes, dtype=torch.float32)
        y_tr_t = torch.from_numpy(y_tr)
        sums.index_add_(0, y_tr_t, z_tr)
        cnts.index_add_(0, y_tr_t, torch.ones_like(y_tr_t, dtype=torch.float32))
        tr_cent = F.normalize(sums / cnts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)

        bundle_fname = f"{tag}.pt"
        bundle = {
            "weight": w_full.half().contiguous(),
            "train_centroids": tr_cent.contiguous(),
            "models": models,
            "metadata": {
                "tag": tag,
                "source_checkpoint": ckpt_path.name,
                "val_bal_acc": exp_val_bal,
                "off_val_bal_acc": exp_off_bal,
            },
        }
        out_pt = CORR_DATASET_DIR / bundle_fname
        torch.save(bundle, out_pt)

        # Verify end-to-end string inference on official_val
        preds = predict_texts_mean(off_df["text"].tolist(), bundle["weight"], tr_cent, models, tokenizer)
        y_pred = np.array([m2i[m] for m in preds], dtype=np.int64)
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        np.add.at(cm, (y_off_true, y_pred), 1)
        tp = np.diag(cm).astype(np.float64)
        off_bal = float(np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) > 0).mean())
        print(
            f"Exported {bundle_fname:20s} ({out_pt.stat().st_size/1e6:5.1f} MB) | "
            f"Verified Off-Val Bal-Acc = {off_bal:.4f} (expected {exp_off_bal:.4f})"
        )
        assert abs(off_bal - exp_off_bal) < 0.002, f"Mismatch for {tag}: {off_bal} vs {exp_off_bal}"

        # Create kernel folder
        kdir = CORR_KERNELS_DIR / slug
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "infer.ipynb").write_text(
            json.dumps(make_notebook_json(tag, bundle_fname, exp_val_bal, exp_off_bal), indent=2) + "\n"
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

    print("\nAll 4 bundles verified and 4 Kaggle kernel directories generated!")


if __name__ == "__main__":
    main()
