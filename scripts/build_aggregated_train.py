"""Build a clean, deduplicated aggregated_train.csv from official train.csv and external datasets."""

import os
import pandas as pd

MODEL_TO_LAB = {
    "claude-fable-5": "anthropic",
    "claude-opus-4-6": "anthropic",
    "claude-opus-4-8": "anthropic",
    "claude-opus-5": "anthropic",
    "claude-sonnet-5": "anthropic",
    "gemini-3.1-pro-preview": "google",
    "gemini-3.6-flash": "google",
    "gemini-3.7-flash": "google",
    "gemini-3.8-flash": "google",
    "glm-5.3": "zai",
    "glm-5.3-flash": "zai",
    "gpt-5.5": "openai",
    "gpt-5.6-luna": "openai",
    "gpt-5.6-sol": "openai",
    "gpt-5.6-terra": "openai",
    "gpt-6-astra": "openai",
    "kimi-k3": "moonshot",
    "qwen3.8-max": "qwen",
}

COLUMNS = [
    "id",
    "prompt_id",
    "text",
    "model",
    "lab",
    "is_official",
    "source",
    "n_words",
    "is_single_paragraph",
    "gen_route",
    "gen_reasoning",
    "style_score",
    "flag_near_train_prompt",
]


def load_official() -> pd.DataFrame:
    df = pd.read_csv("data/train.csv")
    return pd.DataFrame({
        "id": df["id"].astype(str),
        "prompt_id": df["prompt_id"].astype(str),
        "text": df["text"].astype(str),
        "model": df["model"].astype(str),
        "is_official": True,
        "source": "official_train",
        "gen_route": "official",
        "gen_reasoning": "",
        "style_score": pd.NA,
        "flag_near_train_prompt": False,
    })


def load_open_pool() -> pd.DataFrame:
    df = pd.read_parquet("data/external/open_pool/ntl_open_pool.parquet")
    prompt_col = df["prompt_canon"].fillna(df["prompt_group"]).fillna("").astype(str)
    return pd.DataFrame({
        "id": df["id"].astype(str),
        "prompt_id": "open_pool:" + prompt_col,
        "text": df["text"].astype(str),
        "model": df["model"].astype(str),
        "is_official": False,
        "source": df["source_dataset"].fillna("crtproduction/name-that-llm-open-pool").astype(str),
        "gen_route": df["gen_route"].fillna("").astype(str),
        "gen_reasoning": df["gen_reasoning"].fillna("").astype(str),
        "style_score": df["style_score"],
        "flag_near_train_prompt": df["flag_near_train_prompt"].fillna(False).astype(bool),
    })


def load_ntl_13k() -> pd.DataFrame:
    df = pd.read_csv("data/external/ntl_13k/train_competition_format.csv")
    prov = pd.read_csv(
        "data/external/ntl_13k/provenance.csv",
        usecols=["id", "serving_provider", "requested_effort"],
    ).drop_duplicates(subset=["id"])
    df = df.merge(prov, on="id", how="left")
    return pd.DataFrame({
        "id": "ntl13k_" + df["id"].astype(str),
        "prompt_id": "ntl13k:" + df["prompt_id"].fillna("").astype(str),
        "text": df["text"].astype(str),
        "model": df["model"].astype(str),
        "is_official": False,
        "source": "alisheryusufov/name-that-llm-13k-api-responses-with-provenance",
        "gen_route": df["serving_provider"].fillna("").astype(str),
        "gen_reasoning": df["requested_effort"].fillna("").astype(str),
        "style_score": pd.NA,
        "flag_near_train_prompt": False,
    })


def load_in_style_pool() -> pd.DataFrame:
    df = pd.read_parquet("data/external/in_style_pool/pool_v1.parquet")
    return pd.DataFrame({
        "id": [f"instyle_{i:06d}" for i in range(len(df))],
        "prompt_id": "instyle:" + df["prompt_id"].fillna("").astype(str),
        "text": df["text"].astype(str),
        "model": df["model"].astype(str),
        "is_official": False,
        "source": df["source"].fillna("prvsiyan/ntl-public-in-style-pool-v1").astype(str),
        "gen_route": "",
        "gen_reasoning": "",
        "style_score": pd.NA,
        "flag_near_train_prompt": False,
    })


def load_prvsiyan_ext() -> pd.DataFrame:
    df = pd.read_csv("data/external/prvsiyan_ext/passages_clean.csv")
    return pd.DataFrame({
        "id": "prvsiyan_" + df["id"].astype(str),
        "prompt_id": "prvsiyan:" + df["prompt_id"].fillna("").astype(str),
        "text": df["text"].astype(str),
        "model": df["model"].astype(str),
        "is_official": False,
        "source": "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
        "gen_route": df["provider_route"].fillna("").astype(str),
        "gen_reasoning": df["reasoning_setting"].fillna("").astype(str),
        "style_score": pd.NA,
        "flag_near_train_prompt": False,
    })


def load_extra_api() -> pd.DataFrame:
    df = pd.read_csv("data/external/extra_api/ntl_extra_passages_claude.csv")
    return pd.DataFrame({
        "id": "extraapi_" + df["id"].astype(str),
        "prompt_id": "extraapi:" + df["prompt_id"].fillna("").astype(str),
        "text": df["text"].astype(str),
        "model": df["model"].astype(str),
        "is_official": False,
        "source": "seyitkaangunes/ntl-extra-api-passages",
        "gen_route": "anthropic",
        "gen_reasoning": "",
        "style_score": pd.NA,
        "flag_near_train_prompt": False,
    })


def main() -> None:
    parts = [
        ("official_train", load_official()),
        ("open_pool", load_open_pool()),
        ("ntl_13k", load_ntl_13k()),
        ("in_style_pool", load_in_style_pool()),
        ("prvsiyan_ext", load_prvsiyan_ext()),
        ("extra_api", load_extra_api()),
    ]

    for name, part in parts:
        print(f"Loaded {name:16s}: {len(part):7,d} rows")

    combined = pd.concat([p for _, p in parts], ignore_index=True)

    # Clean text & filter to valid 18 models
    combined["text"] = combined["text"].astype(str).str.strip()
    combined = combined[combined["text"].str.len() > 0].copy()
    combined = combined[combined["model"].isin(MODEL_TO_LAB)].copy()

    # Check for exact-text label conflicts before deduplicating
    text_nmodels = combined.groupby("text")["model"].nunique()
    conflicting_texts = set(text_nmodels[text_nmodels > 1].index)
    if conflicting_texts:
        print(f"Dropping {len(conflicting_texts)} texts with conflicting model labels across sources")
        # Never drop official rows; drop conflicting external rows
        combined = combined[combined["is_official"] | ~combined["text"].isin(conflicting_texts)].copy()

    # Deduplicate by exact text (keeps highest-priority source first)
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["text"], keep="first").copy()
    print(f"Deduplicated exact texts: {before_dedup:,d} -> {len(combined):,d} rows")

    # Verify zero overlap with test.csv
    test_df = pd.read_csv("data/test.csv")
    test_texts = set(test_df["text"].astype(str).str.strip())
    test_overlap = combined["text"].isin(test_texts).sum()
    if test_overlap > 0:
        print(f"WARNING: Removing {test_overlap} rows overlapping with test.csv")
        combined = combined[~combined["text"].isin(test_texts)].copy()
    else:
        print("Verified 0 overlap with data/test.csv")

    # Derived metadata columns
    combined["lab"] = combined["model"].map(MODEL_TO_LAB)
    combined["n_words"] = combined["text"].str.split().str.len().astype(int)
    combined["is_single_paragraph"] = ~combined["text"].str.contains(r"[\r\n]", regex=True)

    # Ensure globally unique IDs
    assert combined["id"].is_unique, "Duplicate IDs detected!"

    # Neatly sort: official rows first, then external rows grouped by model & source
    combined = combined.sort_values(
        by=["is_official", "model", "source", "prompt_id", "id"],
        ascending=[False, True, True, True, True],
    ).reset_index(drop=True)

    combined = combined[COLUMNS]

    out_path = "aggregated_train.csv"
    combined.to_csv(out_path, index=False)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)

    print(f"\nSaved {out_path} ({len(combined):,d} rows, {size_mb:.1f} MB)")
    print(f"Official rows: {int(combined['is_official'].sum()):,d}")
    print(f"External rows: {int((~combined['is_official']).sum()):,d}")
    print(f"Unique sources: {combined['source'].nunique()}")
    print("\nRows per model (official vs external vs total):")
    summary = (
        combined.groupby("model")["is_official"]
        .agg(official="sum", total="count")
        .assign(external=lambda d: d["total"] - d["official"])
        [["official", "external", "total"]]
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
