# Experiment #1

- **Dataset**: `data/train.csv` (18 models, 2,699 rows)
- **Tokenizer**: `Qwen/Qwen2.5-7B` (open-source LLM tokenizer via `tokenizers`)
- **Embedder**: Untrained `torch.nn.Embedding(vocab_size=151665, embedding_dim=768)` (`seed=42`); mean-pooled over tokens per text, then mean-pooled across texts per model
- **Similarity Metric**: Pairwise cosine similarity across all 18 models
- **Output**: 18x18 cosine similarity grid with model IDs 0-17 and legend (checkpoint saved to `models/experiment_1/untrained_embedder.pt`; visualize via `python scripts/visualize.py models/experiment_1/untrained_embedder.pt`)
- **Script**: `experiments/experiment_1/experiment_1.py`

### Observations
- **Claude (0–4) & GLM (9–10) overlap**: `glm-5.3` (9) and `glm-5.3-flash` (10) are tightly fused with Claude — `claude-fable-5` (0) vs `glm-5.3` (`0.9952`) and `glm-5.3-flash` (`0.9949`), and `claude-opus-4-8` (2) vs `glm-5.3` (`0.9936`) and `glm-5.3-flash` (`0.9930`). Notably, `claude-fable-5` vs `glm-5.3` (`0.9952`) is higher than `claude-fable-5` against any other Claude model (`0.9855`–`0.9951`).
- **OpenAI GPT-5.5/5.6 (11–14) + Kimi (16) + Qwen (17) overlap**:
  - `kimi-k3` (16) is closest to `gpt-5.5` / `gpt-5.6-*` (`0.9921`–`0.9935`: `gpt-5.5` `0.9935`, `gpt-5.6-sol` `0.9932`, `gpt-5.6-terra` `0.9923`, `gpt-5.6-luna` `0.9921`), higher than its similarity with Claude/GLM (`0.9742`–`0.9876`, peaking at `glm-5.3` `0.9876`, `glm-5.3-flash` `0.9865`, `claude-sonnet-5` `0.9856`, `claude-fable-5` `0.9855`, `claude-opus-4-8` `0.9855`).
  - `qwen3.8-max` (17) also clusters tightly with `gpt-5.5` / `gpt-5.6-*` (`0.9922`–`0.9924`) and `kimi-k3` (`0.9895`).
  - `gpt-5.5` / `gpt-5.6-*` (11–14) are tightly grouped internally (`0.9940`–`0.9958`), while `gpt-6-astra` (15) sits further from them (`0.9777`–`0.9841`) and closer to GLM/Claude (`0.9702`–`0.9831`).
- **Gemini (5–8) separation**: The Gemini family (`0.9788`–`0.9943` internally) is the most separated from other labs, with `gemini-3.1-pro-preview` (5) showing the lowest cross-lab similarities (`0.9324` vs `qwen3.8-max`, `0.9368`–`0.9441` vs `gpt-5.5`/`gpt-5.6-*`, `0.9426` vs `kimi-k3`).


# Experiment #4

- **Dataset**: `aggregated_train.csv` (18 models, 296,947 train / 68,605 val / 539 official-val rows; leak-free `prompt_id`-grouped split, `seed=42`)
- **Tokenizer**: `Qwen/Qwen2.5-7B`
- **Embedder**: Single trainable `torch.nn.Embedding(vocab_size=151665, embedding_dim=768)` (`51,135` active tokens)
- **Losses Tested**: 3 centroid-level (`centroid_sum`, `centroid_etf_sq`, `centroid_logsumexp` @ 100 epochs) + 4 per-text (`etf_dr`, `supcon`, `cosface`, `fisher` @ 5 epochs)
- **Optimizers Tested**: `AdamW` (`lr=1e-2`, `wd=1e-2`) vs `Muon` (`lr=2e-1` centroid / `2e-2` per-text, `wd=0.0`)
- **Scripts**: `experiments/experiment_4/experiment_4.py`, `experiments/experiment_4/eval_experiment_4.py`

### Optimizer Comparison (All 7 Losses, Single-Passage Nearest-Centroid Eval)

| Loss | Paradigm | AdamW Val F1 | Muon Val F1 | AdamW Off-Val F1 | Muon Off-Val F1 | AdamW Lab-6 | Muon Lab-6 | AdamW Within-Fam | Muon Within-Fam | AdamW High-Sim Cross | Muon High-Sim Cross | AdamW Val ETF RMS | Muon Val ETF RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface` | per_text | **45.96%** | 38.05% | **46.45%** | 39.20% | **82.29%** | 77.31% | **58.39%** | 51.18% | **88.16%** | 84.73% | 0.5226 | 0.5624 |
| `etf_dr` | per_text | **42.84%** | 26.56% | **44.29%** | 27.02% | **80.76%** | 66.19% | **55.20%** | 42.15% | **87.26%** | 81.78% | 0.5967 | 0.5544 |
| `supcon` | per_text | **38.72%** | 35.51% | **41.05%** | 35.66% | **77.70%** | 73.44% | **50.84%** | 48.99% | **82.55%** | 80.16% | 0.7244 | 0.8045 |
| `fisher` | per_text | **30.12%** | 19.36% | **33.71%** | 22.57% | **72.11%** | 57.00% | **44.28%** | 36.48% | **85.28%** | 77.79% | 0.4186 | 0.4825 |
| `centroid_logsumexp` | centroid | **20.60%** | 13.20% | **21.44%** | 15.46% | **53.78%** | 35.80% | **38.34%** | 36.55% | 76.47% | **76.53%** | 0.9045 | 0.2218 |
| `centroid_etf_sq` | centroid | **19.15%** | 15.14% | **20.09%** | 15.40% | **56.93%** | 41.90% | 35.17% | **36.41%** | 70.49% | **76.92%** | 0.8096 | 0.2887 |
| `centroid_sum` | centroid | **17.33%** | 16.79% | **20.24%** | 17.89% | **58.24%** | 50.72% | 32.13% | **35.07%** | **75.86%** | 75.35% | 0.6728 | 0.5120 |

- **Aggregate (7 runs each)**: `AdamW` mean Val Macro-F1 **30.67%** (best **45.96%**) vs `Muon` mean Val Macro-F1 **23.52%** (best **38.05%**).
- **Decision**: Removed `Muon` from `experiments/experiment_4/experiment_4.py` and moved on with `AdamW` / `Adam`.

### Selected Candidates Going Forward (`AdamW`, `lr=1e-2`, `wd=1e-2`)

| Candidate | Best Ep | Val Top-1 (Cent) | Val Macro-F1 (Cent) | Off-Val F1 (Cent) | Val Top-1 (`M`) | Val Macro-F1 (`M`) | Off-Val F1 (`M`) | Lab-6 Acc | High-Sim Cross Acc | Within-Fam Acc | Minority-6 F1 (Cent) | Val ETF RMS | Align (Min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface` | 5 | 49.61% | 45.96% | 46.45% | — | — | — | 82.29% | 88.16% | 58.39% | 35.17% | 0.5226 | +0.988 (+0.960) |
| `etf_dr_cosface` (unweighted) | 7 / 12 | 49.02% | 45.66% | 45.55% | 49.64% | 44.74% | 42.09% | 82.16% | 88.07% | 57.96% | 34.65% | 0.5637 | +0.988 (+0.952) |
| `etf_dr_cosface` (`cb=loss_weight`) | 6 / 11 | 48.26% | 45.24% | 45.13% | 48.02% | 45.25% | 45.37% | 81.79% | 87.71% | 57.28% | 34.90% | 0.5674 | +0.987 (+0.929) |

#### Candidate Hyperparameters
- **Shared**: `optimizer=adamw` (`lr=1e-2`, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=1e-2`), `batch_size=2048`, `grad_clip=1.0`, `seed=42`, `val_mode=prompt_group` (`val_frac=0.2`, `split_seed=42`).
- **`cosface`**: `cosface_scale=20.0`, `cosface_margin=0.2`, `class_balance=none`, `epochs=5` (`725` steps), early stopping off, learnable `(18 x 768)` head `W` discarded at eval (`models/experiment_4/cosface_adamw_e5_prompt_group_embedder.pt`).
- **`etf_dr_cosface` (unweighted)**: frozen QR Simplex ETF `M (768 x 18)`, `cosface_scale=20.0`, `cosface_margin=0.2`, `etf_dr_weight=5.0`, `anchor_lambda=0.0`, `class_balance=none`, `max_epochs=40`, early stopping on `val_passage_macro_f1` (`patience=5`, `min_delta=1e-4`; best ep `7` / ran `12`, `1,740` steps) (`models/experiment_4/etf_dr_cosface_adamw_e40_es5_prompt_group_embedder.pt`).
- **`etf_dr_cosface` (`cb=loss_weight`)**: frozen QR Simplex ETF `M (768 x 18)`, `cosface_scale=20.0`, `cosface_margin=0.2`, `etf_dr_weight=5.0`, `anchor_lambda=0.0`, `class_balance=loss_weight` (`max_class_weight=10.0`), `max_epochs=40`, early stopping on `val_passage_macro_f1` (`patience=5`, `min_delta=1e-4`; best ep `6` / ran `11`, `1,595` steps) (`models/experiment_4/etf_dr_cosface_adamw_e40_es5_cb_loss_weight_prompt_group_embedder.pt`).


# Experiment #6

- **Dataset**: `aggregated_train.csv` (18 models, 296,947 train / 68,605 unseen-prompt val / 539 official-val rows; `prompt_group` split, `val_frac=0.2`, `split_seed=42`)
- **Tokenizer**: `Qwen/Qwen2.5-7B`
- **Architecture**: `nn.Embedding(151665, 768)` -> `RoPE(base=10000.0, layout=interleaved)` -> `ResidualConv1D(dw_k3, k=3, groups=768) [+ ECA(inside_residual, k=5)]` -> `Masked Mean Pool` -> `L2 Norm`
- **Training**: `cosface` (`scale=20.0`, `margin=0.2`, unweighted), `AdamW` (`lr=1e-2`, `conv_lr=1e-2`, `eca_lr=1e-2`, `wd=1e-2`, `wd=0.0` on biases/ECA), `batch_size=2048`, `bf16`, `max_epochs=40`, early stopping on `val_passage_macro_f1` (`patience=5`)
- **Script**: `experiments/experiment_6/experiment_6.py`

### RoPE Ablation vs Matched Experiment #5 Baselines (Nearest Train Centroid)

| Variant | RoPE | ECA Mode | Best Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val F1 | Off-Val Bal-Acc | Lab-6 | High-Sim | Within-Fam | Passage Margin | Public LB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp #5 `dw_k3` | No | `none` | 5/10 | — | — | 47.79% | — | 48.23% | — | — | — | — | `0.458` |
| Exp #5 `dw_k3 + ECA` | No | `inside_residual` (k=5) | 5/10 | 49.61% | 46.05% | 47.85% | 46.97% | 48.61% | 82.25% | 88.15% | 58.44% | +0.0040 | `0.456` |
| Exp #6 `dw_k3_no_eca` | Yes (`b=10000`) | `none` | 4/9 | 50.19% | 45.98% | 47.79% | 44.22% | 47.11% | 82.68% | 88.50% | 58.86% | +0.0054 | `0.463` |
| Exp #6 `dw_k3_eca_in` | Yes (`b=10000`) | `inside_residual` (k=5) | 4/9 | 50.05% | 45.84% | 47.67% | 45.85% | 48.41% | 82.61% | 88.45% | 58.78% | +0.0051 | `0.467` |

### Post-Hoc Scoring & Geometry Check on Frozen `dw_k3_eca_in` (`0.467` LB Checkpoint)

Evaluated strictly using train-split statistics (`296,947` rows) on full val (`68,605`) and official val (`539`):

| Post-Hoc Method | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val Bal-Acc | Off-Val F1 | Min-6 Acc | Maj-6 Acc | Public LB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`z @ U_tr.T`) | 50.05% | 45.84% | 47.67% | 48.41% | 45.85% | 36.02% | 49.13% | `0.467` |
| PriorAdj `tau=0.015` (`-τ log π_train`) | 48.86% | 45.54% | 48.04% | 48.59% | 46.87% | 41.75% | 45.43% | `0.458` |
| SubCenters `K=2` (raw, train K-means) | 49.71% | 45.88% | 47.52% | 48.60% | 46.74% | 36.65% | 48.53% | — |
| SubCenters `K=2` + PriorAdj (`0.02`) | 47.83% | 45.12% | 47.79% | 48.97% | 47.84% | 44.19% | 43.09% | — |
| SubCenters `K=3` + PriorAdj (`0.02`) | 47.00% | 44.58% | 47.35% | 49.69% | 48.66% | 44.84% | 41.61% | — |
| Centering (balanced train class mean) | 49.78% | 45.25% | 47.34% | 48.60% | 45.87% | 35.46% | 48.72% | — |
| Shrinkage LDA (best `alpha=0.50`) | 48.50% | 45.07% | 46.34% | 45.43% | 43.21% | 35.96% | 47.60% | — |
| Whitened Centroid (best `alpha=0.50`) | 48.17% | 44.27% | 45.97% | 45.43% | 42.89% | 35.24% | 46.79% | — |
| ABTT (drop top-1 PC) | 39.62% | 35.54% | 39.04% | 40.99% | 38.14% | 33.12% | 32.78% | — |

### Observed Patterns
- **Co-movement of representation metrics vs Public LB**: Runs that improved Public LB (`Exp #5 dw_k3+ECA` `0.456` → `Exp #6 dw_k3_no_eca` `0.463` → `Exp #6 dw_k3_eca_in` `0.467`) moved **Val Top-1 (`+0.43pp` to `+0.58pp`), Lab-6 (`+0.36pp` to `+0.42pp`), Within-Family (`+0.34pp` to `+0.42pp`, Within-Gemini `+1.24pp` to `+1.48pp`), High-Sim Cross-Lab (`+0.30pp` to `+0.36pp`), and Passage Margin (`+0.0040 -> +0.0051/+0.0054`) upward together**.
- **Single-metric trade-offs did not transfer to LB**: `PriorAdj (tau=0.015)` raised `Val Bal-Acc` (`+0.37pp`) and `Off-Val Bal-Acc` (`+0.18pp`, `+1` net row out of 539: `12` Wrong→Correct vs `11` Correct→Wrong) while lowering `Val Top-1` (`-1.19pp`) and `Val Macro-F1` (`-0.30pp`), and dropped Public LB by `-0.009` (`0.467 -> 0.458`).
- **Prediction skew under `U_train` tracks neighborhood crowding rather than raw `log(pi_train)`**: On balanced `official_val` (`True=30`/class), baseline `z @ U_tr.T` predicted low-train-count models near/above parity (`qwen3.8-max`: `26`, `gemini-3.1-pro-preview`: `33`, `gpt-5.5`: `34`), whereas under-predicted models sat in crowded sibling/cross-lab neighborhoods (`glm-5.3`: `7`, `gemini-3.7-flash`: `8`, `glm-5.3-flash`: `16`, `kimi-k3`: `17` vs `gemini-3.8-flash`: `54`, `claude-sonnet-5`: `50`, `claude-fable-5`: `48`). Applying `-0.015 * log(pi_train)` pushed `qwen3.8-max` predictions from `26 -> 39` (`Prec` `46.2% -> 38.5%`) and traded `+4` TPs on `gemini-3.7-flash` for `-4` TPs on `gemini-3.8-flash`.
- **RoPE + ECA interaction**: Without RoPE, `ECA(inside_residual, k=5)` scored `0.456` vs `0.458` without ECA (`-0.002`). With interleaved RoPE, `ECA(inside_residual, k=5)` scored `0.467` vs `0.463` without ECA (`+0.004`).
- **Post-hoc embedding transforms**: Centering, Shrinkage LDA, whitening, and ABTT all lowered `Val Top-1`, `Val Macro-F1`, and `Val Bal-Acc` on frozen CosFace embeddings.
- **Training dynamics & compute**: Both Exp #6 runs peaked at epoch 4 (`train loss` `5.51 -> 1.05` by epoch 9; `align` `0.996 -> 0.865`), and ran ~2.2× slower than Exp #5 (`78s` train + `31s` eval/epoch vs `36s` + `13s`).
