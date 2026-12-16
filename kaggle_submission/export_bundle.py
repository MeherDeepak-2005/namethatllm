"""Export and verify the Experiment #5 best model inference bundle for Kaggle submission.

Best model:
  models/experiment_5/cosface_gem_adamw_e40_es5_prompt_group_embedder.pt
  Scoring head: Nearest GeM Train Centroid (z @ train_centroids.T)
  Local CV:
    - Val (68,605 unseen-prompt passages): Top-1 50.04%, Macro-F1 46.53%, Balanced Acc 47.90%
    - Official-Val (539 official passages): Macro-F1 46.70%, Balanced Acc 48.61%
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = (
    ROOT_DIR
    / "models"
    / "experiment_5"
    / "cosface_gem_adamw_e40_es5_prompt_group_embedder.pt"
)
EXP4_CACHE_PATH = (
    ROOT_DIR
    / "models"
    / "experiment_4"
    / ".cache"
    / "passages_prompt_group_vf0p200_s42.pt"
)
DATASET_DIR = ROOT_DIR / "kaggle_submission" / "dataset"
BUNDLE_PATH = DATASET_DIR / "cosface_gem_infer.pt"
TOKENIZER_OUT = DATASET_DIR / "tokenizer.json"


def predict_texts(
    texts,
    weight: torch.Tensor,
    gem_p: float,
    eps_pow: float,
    eps_root: float,
    train_centroids: torch.Tensor,
    models: list,
    tokenizer: Tokenizer,
    batch_size: int = 4096,
):
    """Exact Signed GeM + Nearest Train Centroid inference matching experiment_5.py."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = weight.to(device=device, dtype=torch.float32)
    exp_pow = 0.5 * (gem_p - 1.0)
    w_pow = w * (w * w + (eps_pow * eps_pow)).pow(exp_pow)
    del w

    centroids = F.normalize(train_centroids.to(device=device, dtype=torch.float32), p=2, dim=1)
    exp_root = 0.5 * (1.0 / gem_p - 1.0)
    vocab_size = w_pow.size(0)

    n = len(texts)
    pred_indices = np.zeros(n, dtype=np.int64)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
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

            if not non_empty_local:
                continue

            b_ids = torch.tensor(flat_ids, dtype=torch.long, device=device)
            b_off = torch.tensor(offsets, dtype=torch.long, device=device)
            m = F.embedding_bag(b_ids, w_pow, b_off, mode="mean")
            h = m * (m * m + (eps_root * eps_root)).pow(exp_root)
            z = F.normalize(h, p=2, dim=1)
            scores = z @ centroids.T
            preds = scores.argmax(dim=1).cpu().numpy()

            for local_i, p_idx in zip(non_empty_local, preds):
                pred_indices[start + local_i] = int(p_idx)

    return [models[i] for i in pred_indices]


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    bundle = {
        "weight": ckpt["state_dict"]["weight"].detach().cpu().contiguous(),
        "gem_p": float(ckpt["gem_p"]),
        "gem_config": dict(ckpt["gem_config"]),
        "train_centroids": ckpt["train_centroids"].detach().cpu().contiguous(),
        "models": list(ckpt["models"]),
        "metadata": {
            "experiment": ckpt["experiment"],
            "candidate": ckpt["candidate"],
            "best_epoch": int(ckpt["best_epoch"]),
            "tokenizer_name": ckpt["tokenizer_name"],
            "vocab_size": int(ckpt["vocab_size"]),
            "embed_dim": int(ckpt["embed_dim"]),
        },
    }
    torch.save(bundle, BUNDLE_PATH)
    print(f"Saved inference bundle to {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1e6:.1f} MB)")

    tok_src = Path(hf_hub_download("Qwen/Qwen2.5-7B", "tokenizer.json", local_files_only=True))
    shutil.copy2(tok_src, TOKENIZER_OUT)
    print(f"Copied tokenizer.json to {TOKENIZER_OUT} ({TOKENIZER_OUT.stat().st_size / 1e6:.1f} MB)")

    # Write Kaggle dataset metadata
    meta = {
        "title": "namethatllm-exp5-cosface-gem",
        "id": "meherdeepak2005/namethatllm-exp5-cosface-gem",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DATASET_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Verify exact reproduction on official_val split
    print("\nVerifying exact reproduction on official_val (539 rows)...")
    agg_df = pd.read_csv(
        ROOT_DIR / "aggregated_train.csv",
        usecols=["prompt_id", "text", "model", "is_official", "flag_near_train_prompt"],
    )
    is_official = agg_df["is_official"].astype(bool).to_numpy()
    prompts = agg_df["prompt_id"].astype(str).to_numpy()
    rng = np.random.default_rng(42)
    off_prompts = np.array(sorted(set(prompts[is_official])))
    rng.shuffle(off_prompts)
    n_off_val = max(1, int(round(len(off_prompts) * 0.2)))
    val_off_set = set(off_prompts[:n_off_val].tolist())
    off_val_mask = is_official & np.fromiter((p in val_off_set for p in prompts), dtype=bool, count=len(prompts))
    off_df = agg_df.loc[off_val_mask].reset_index(drop=True)
    print(f"Official-val rows: {len(off_df)}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_OUT))
    preds = predict_texts(
        off_df["text"].tolist(),
        weight=bundle["weight"],
        gem_p=bundle["gem_p"],
        eps_pow=float(bundle["gem_config"]["eps_pow"]),
        eps_root=float(bundle["gem_config"]["eps_root"]),
        train_centroids=bundle["train_centroids"],
        models=bundle["models"],
        tokenizer=tokenizer,
    )

    models = bundle["models"]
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
    print(f"Verified Official-Val -> Macro-F1: {macro_f1*100:.2f}% (expected 46.70%) | Balanced Acc: {bal_acc*100:.2f}% (expected 48.61%)")
    assert abs(bal_acc - 0.48614303959131544) < 1e-4, f"Mismatch in bal_acc: {bal_acc}"
    assert abs(macro_f1 - 0.4669616079223917) < 1e-4, f"Mismatch in macro_f1: {macro_f1}"
    print("EXACT MATCH CONFIRMED!")

    # Verify dry run on data/test.csv
    test_df = pd.read_csv(ROOT_DIR / "data" / "test.csv")
    test_preds = predict_texts(
        test_df["text"].tolist(),
        weight=bundle["weight"],
        gem_p=bundle["gem_p"],
        eps_pow=float(bundle["gem_config"]["eps_pow"]),
        eps_root=float(bundle["gem_config"]["eps_root"]),
        train_centroids=bundle["train_centroids"],
        models=bundle["models"],
        tokenizer=tokenizer,
    )
    table = pa.table(
        {
            "id": pa.array(test_df["id"].astype(str).tolist(), type=pa.large_string()),
            "model": pa.array(test_preds, type=pa.large_string()),
        }
    )
    dry_out = ROOT_DIR / "kaggle_submission" / "dry_run_submission.parquet"
    pq.write_table(table, dry_out)
    check = pq.read_table(dry_out)
    print("\nDry-run test.csv submission schema:\n", check.schema)
    print(check.to_pandas())


if __name__ == "__main__":
    main()
