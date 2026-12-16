"""Experiment #1: 18x18 cosine similarity baseline using an open-source LLM
tokenizer and an untrained embedding layer on data/train.csv.
Saves the untrained embedding checkpoint to models/experiment_1/.
"""

from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "data" / "train.csv"
TOKENIZER_NAME = "Qwen/Qwen2.5-7B"
EMBED_DIM = 768
SEED = 42
OUT_EMBEDDER = ROOT_DIR / "models" / "experiment_1" / "untrained_embedder.pt"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    models = sorted(df["model"].unique())
    assert len(models) == 18, f"Expected 18 models, found {len(models)}"

    tokenizer = Tokenizer.from_pretrained(TOKENIZER_NAME)
    vocab_size = tokenizer.get_vocab_size()

    torch.manual_seed(SEED)
    embedder = torch.nn.Embedding(vocab_size, EMBED_DIM)

    model_embeddings = []
    with torch.no_grad():
        for model_name in models:
            texts = df.loc[df["model"] == model_name, "text"].astype(str).tolist()
            encodings = tokenizer.encode_batch(texts)

            text_vecs = []
            for enc in encodings:
                ids = enc.ids
                if not ids:
                    continue
                token_tensor = torch.tensor(ids, dtype=torch.long)
                text_vecs.append(embedder(token_tensor).mean(dim=0))

            model_vec = torch.stack(text_vecs, dim=0).mean(dim=0)
            model_embeddings.append(model_vec)

        emb_matrix = torch.stack(model_embeddings, dim=0)  # (18, EMBED_DIM)
        emb_norm = F.normalize(emb_matrix, p=2, dim=1)
        sim_tensor = emb_norm @ emb_norm.T
        sim_matrix = sim_tensor.cpu().numpy()

    OUT_EMBEDDER.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": embedder.state_dict(),
            "experiment": "experiment_1",
            "tokenizer_name": TOKENIZER_NAME,
            "vocab_size": vocab_size,
            "embed_dim": EMBED_DIM,
            "seed": SEED,
            "epochs": 0,
            "optimizer": "none",
            "optimizer_params": {},
            "models": models,
            "sim_matrices_per_epoch": sim_tensor.detach().cpu().unsqueeze(0),
        },
        OUT_EMBEDDER,
    )

    model_ids = list(range(len(models)))
    sim_df = pd.DataFrame(sim_matrix, index=model_ids, columns=model_ids)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(f"Tokenizer: {TOKENIZER_NAME} (vocab_size={vocab_size})")
    print(f"Embedder:  Untrained nn.Embedding({vocab_size}, {EMBED_DIM}), seed={SEED}")
    print(f"Dataset:   {DATA_PATH} ({len(df)} rows, {len(models)} models)\n")
    print("Model ID Legend:")
    for idx, name in enumerate(models):
        print(f"  {idx:2d}: {name}")
    print("\n18x18 Cosine Similarity Matrix (Model IDs 0-17):")
    print(sim_df.to_string())
    print(f"\nSaved untrained embedding layer to {OUT_EMBEDDER}")
    print(f"Visualize with: python scripts/visualize.py {OUT_EMBEDDER.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
