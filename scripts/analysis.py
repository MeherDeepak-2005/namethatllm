import pandas as pd

file = "./data/train.csv"
df = pd.read_csv(file)

prompt_model_counts = (
    df.groupby("prompt_id")["model"]
    .agg(unique_models="nunique", total_rows="count")
    .reset_index()
    .sort_values(by=["unique_models", "prompt_id"], ascending=[False, True])
)

print(f"Total rows: {len(df)}")
print(f"Total unique prompts: {df['prompt_id'].nunique()}")
print(f"Total unique models: {df['model'].nunique()}")
print("\nUnique models per prompt_id:")
print(prompt_model_counts.to_string(index=False))

print("\nDistribution of unique models per prompt_id:")
print(prompt_model_counts["unique_models"].value_counts().sort_index())

