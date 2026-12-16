# Experiment #5 — Residual Conv1D + Mean Pooling (`cosface` & `etf_dr_cosface`)

## 1. Empirical Loss & Pooling Selection Record (Pure Results)

### 1.1 Experiment #4 Validation Results (Single `nn.Embedding(151665, 768)`, Mean Pooling, Nearest Train Centroid)
- **Split**: `aggregated_train.csv` — `296,947` train / `68,605` unseen-prompt val / `539` official-val rows (`val_mode=prompt_group`, `val_frac=0.2`, `split_seed=42`, `0` shared `prompt_id`s).
- **Optimizer Comparison (7 base losses)**: `AdamW` (`lr=1e-2`, `wd=1e-2`) mean Val Macro-F1 `30.67%` (max `45.96%`) vs `Muon` mean Val Macro-F1 `23.52%` (max `38.05%`).

| Loss | Paradigm | Epochs | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val F1 | Off-Val Bal-Acc | Lab-6 Acc | High-Sim Cross | Within-Fam | Min-6 F1 | Val ETF RMS | Align Mean (Min, Top-1) | Status in Exp #5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `cosface` | `per_text` | 5 | 49.61% | 45.96% | 47.74% | 46.45% | 48.24% | 82.29% | 88.16% | 58.39% | 35.17% | 0.5226 | +0.988 (+0.960, 18/18) | **Retained** |
| `etf_cosface` | `per_text` | 7 | 49.20% | 45.71% | — | 45.27% | — | 82.29% | 88.19% | 58.12% | 34.70% | 0.5389 | +0.986 (+0.946, 18/18) | Dropped |
| `etf_dr_cosface` | `per_text` | 7 | 49.02% | 45.66% | — | 45.55% | — | 82.16% | 88.07% | 57.96% | 34.65% | 0.5637 | +0.988 (+0.952, 18/18) | **Retained** |
| `etf_cosface (cb=loss_weight)` | `per_text` | 6 | 48.49% | 45.32% | — | 45.64% | — | 81.73% | 87.67% | 57.54% | 34.75% | 0.5420 | +0.984 (+0.918, 17/18) | Dropped |
| `etf_dr_cosface (cb=loss_weight)` | `per_text` | 6 | 48.26% | 45.24% | — | 45.13% | — | 81.79% | 87.71% | 57.28% | 34.90% | 0.5674 | +0.987 (+0.929, 17/18) | Dropped |
| `etf_dr` | `per_text` | 11 | 47.91% | 44.92% | — | 45.16% | — | 81.86% | 88.00% | 56.99% | 34.24% | 0.5580 | +0.986 (+0.915, 17/18) | Dropped |
| `etf_dr (cb=loss_weight)` | `per_text` | 12 | 46.94% | 44.47% | — | 45.24% | — | 81.04% | 87.35% | 56.11% | 34.54% | 0.5573 | +0.985 (+0.916, 17/18) | Dropped |
| `supcon` | `per_text` | 5 | — | 38.72% | 40.73% | 41.05% | 42.25% | 77.70% | 82.55% | 50.84% | — | 0.7244 | — | Dropped |
| `fisher` | `per_text` | 5 | — | 30.12% | 32.85% | 33.71% | 36.92% | 72.11% | 85.28% | 44.28% | — | 0.4186 | — | Dropped |
| `centroid_logsumexp` | `centroid` | 100 | — | 20.60% | 22.84% | 21.44% | 23.52% | 53.78% | 76.47% | 38.34% | — | 0.9045 | — | Dropped |
| `centroid_etf_sq` | `centroid` | 100 | — | 19.15% | — | 20.09% | — | 56.93% | 70.49% | 35.17% | — | 0.8096 | — | Dropped |
| `centroid_sum` | `centroid` | 100 | — | 17.33% | — | 20.24% | — | 58.24% | 75.86% | 32.13% | — | 0.6728 | — | Dropped |

### 1.2 Experiment #5 Prior Signed GeM Pooling Results (`init_p=3.0`, Nearest GeM Train Centroid)

| Candidate | Best Ep | Learned GeM `p` | Val Top-1 | Val Macro-F1 (Δ Exp4) | Val Bal-Acc | Off-Val F1 (Δ Exp4) | Off-Val Bal-Acc | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Align (Min) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `cosface` (unweighted) | 6/11 | 2.514 | 50.04% | 46.53% (+0.57pp) | 47.90% | 46.70% (+0.25pp) | 48.61% | 82.65% | 88.39% | 58.80% | 35.44% | +0.980 (+0.937) | **Retained** |
| `etf_dr_cosface` (unweighted) | 6/11 | 2.201 | 49.69% | 46.43% (+0.77pp) | 47.63% | 44.41% (-1.14pp) | 45.83% | 82.36% | 88.21% | 58.53% | 35.26% | +0.985 (+0.945) | **Retained** |
| `etf_dr_cosface (cb=loss_weight)` | 6/11 | 2.192 | 48.96% | 45.99% (+0.75pp) | 47.49% | 44.65% (-0.48pp) | 46.57% | 82.20% | 88.06% | 57.79% | 35.35% | +0.982 (+0.911) | Dropped |

### 1.3 Kaggle Public Leaderboard Submissions (`name-that-llm`, Metric: Balanced Accuracy)

All 5 scored Kaggle submissions (Nearest Train Centroid inference, `plots/cv_lb_correlation.png`, `kaggle_submission/export_bundle.py`, `kaggle_submission/export_corr_suite.py`):

| Submission Kernel | Experiment | Loss | Pooling | Full Val Bal-Acc (68,605) | Official-Val Bal-Acc (539) | Kaggle Public LB |
|---|---|---|---|---:|---:|---:|
| `namethatllm-corr-exp4-logsumexp` | Exp #4 | `centroid_logsumexp` | Mean | 22.84% | 23.52% | **0.252** |
| `namethatllm-corr-exp4-fisher` | Exp #4 | `fisher` | Mean | 32.85% | 36.92% | **0.334** |
| `namethatllm-corr-exp4-supcon` | Exp #4 | `supcon` | Mean | 40.73% | 42.25% | **0.397** |
| `namethatllm-exp5-cosface-gem` | Exp #5 | `cosface` | Signed GeM (`p=2.514`) | 47.90% | 48.61% | **0.445** |
| `namethatllm-corr-exp4-cosface` | Exp #4 | `cosface` | Mean | 47.74% | 48.24% | **0.454** |
| `namethatllm-exp5-etf-dr-cosface-dwk3` | Exp #5 | `etf_dr_cosface` + `Conv1d(768,768,k=3,g=768)` | Mean | 47.23% | 47.87% | **0.436** |
| `namethatllm-exp5-cosface-dwk3` | Exp #5 | `cosface` + `Conv1d(768,768,k=3,g=768)` | Mean | 47.79% | 48.23% | **0.458** |
| `namethatllm-exp5-cosface-dwk3-eca-in` | Exp #5 | `cosface` + `Conv1d(dw_k3)` + `ECA(inside_residual, k=5)` | Mean | 47.85% | 48.61% | **0.456** |
| `namethatllm-exp5-qwen4-dwk3-eca-in` | Exp #5 | `cosface` + Pretrained `Qwen4-35B` (`D=2048, emb_lr=1e-4`) + `dw_k3` + `ECA(k=7, s=2)` | Mean | 47.69% | 48.22% | **0.448** |
| `namethatllm-exp5-cosface-bilstm-med256` | Exp #5 | `cosface` + `1L BiLSTM(256)` (`768→256→BiLSTM(256)→768`) | Mean | 46.54% | 47.84% | **0.437** |

- **Full Val Balanced Acc vs Public LB (5-point CV-LB suite)**: Pearson `r = 0.9989` (`R² = 0.9977`), Spearman `ρ = 0.90`, linear fit `LB = 0.79 * CV + 0.073`.
- **Official-Val Balanced Acc vs Public LB (5-point CV-LB suite)**: Pearson `r = 0.9910` (`R² = 0.9821`), Spearman `ρ = 0.90`, linear fit `LB = 0.81 * CV + 0.054`.
- **Mean vs Signed GeM on Kaggle Public LB (`cosface`)**: Mean pooling scored `0.454` vs Signed GeM (`p=2.514`) `0.445` (`+0.009` LB for Mean pooling).
- **Conv1D (`dw_k3`) on Kaggle Public LB**: `cosface + Conv1d(dw_k3)` scored `0.458` (`+0.004` LB over Exp #4 `cosface` mean `0.454`); `etf_dr_cosface + Conv1d(dw_k3)` scored `0.436` (`-0.022` LB vs `cosface + Conv1d(dw_k3)`).

### 1.4 Factual Summary of Dropped vs Retained Losses
- **Dropped**:
  - `centroid_sum`, `centroid_etf_sq`, `centroid_logsumexp`: Val Macro-F1 `17.33%–20.60%`, `centroid_logsumexp` Public LB `0.252`.
  - `fisher`: Val Macro-F1 `30.12%`, Val Bal-Acc `32.85%`, Public LB `0.334`.
  - `supcon`: Val Macro-F1 `38.72%`, Val Bal-Acc `40.73%`, Public LB `0.397`.
  - `etf_dr` & `etf_dr (cb=loss_weight)`: Val Macro-F1 `44.92%` / `44.47%`, alignment `17/18`.
  - `etf_cosface` & `etf_cosface (cb=loss_weight)`: Off-Val F1 `45.27%` (unweighted) vs `45.55%` for `etf_dr_cosface`; `cb=loss_weight` alignment `17/18`.
  - `etf_dr_cosface (cb=loss_weight)`: lower than unweighted `etf_dr_cosface` across Exp #4 (`45.24%` vs `45.66%` Val F1, `48.26%` vs `49.02%` Top-1, `17/18` vs `18/18` align) and Exp #5 GeM (`45.99%` vs `46.43%` Val F1, `47.49%` vs `47.63%` Val Bal-Acc, `57.79%` vs `58.53%` Within-Fam).
- **Retained (2 losses)**:
  1. `cosface` (unweighted): highest Val Macro-F1 (`45.96%` Exp #4 / `46.53%` Exp #5 GeM), highest Off-Val Macro-F1 (`46.45%` / `46.70%`), highest Public LB (`0.454` mean).
  2. `etf_dr_cosface` (unweighted): `0` learnable classifier head parameters (frozen QR Simplex ETF `M`), highest frozen-ETF Off-Val F1 (`45.55%` Exp #4) and train-val alignment (`+0.988`, `18/18` Exp #4; `+0.985` Exp #5 GeM).

---

## 2. Residual Conv1D + Mean Pooling Architecture

```
token_ids (B, L)
  -> nn.Embedding(151665, 768)   [padding masked to 0]
  -> ResidualConv1DBlock         [y = (x + GELU(Conv1D(x))) * mask]
  -> Masked Mean Pooling         [h = sum_t(y_t) / L_i]
  -> L2 Normalization            [z = h / ||h||_2]
  -> Loss (cosface OR etf_dr_cosface)
```

Supported `--conv-configs`:
- `std_k3`: `nn.Conv1d(768, 768, kernel_size=3, padding=1)` (`1,770,240` params)
- `dw_k3`: `nn.Conv1d(768, 768, kernel_size=3, padding=1, groups=768)` (`3,072` params)
- `std_k5`: `nn.Conv1d(768, 768, kernel_size=5, padding=2)` (`2,949,888` params)
- `dw_k5`: `nn.Conv1d(768, 768, kernel_size=5, padding=2, groups=768)` (`4,608` params)
- `multiscale_k235`: parallel `k=2, 3, 5` (`256` ch each) -> concat (`768`) -> `1x1` `Conv1d(768, 768, k=1)` (`2,557,440` params)
- `bn_k3_r128`: bottleneck `Conv1d(768, 128, k=3, pad=1) -> GELU -> Conv1d(128, 768, k=1)` (`394,112` params)
- `none`: no Conv1D (baseline `F.embedding_bag`)

Shared Experiment #4 survivor defaults: `AdamW(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, wd=1e-2)`, effective `batch_size=2048` (accumulated via length-sorted `--micro-batch-size 256`), `grad_clip=1.0`, `epochs=40`, early stopping `patience=5` on `val_passage_macro_f1`, `cosface_scale=20.0`, `cosface_margin=0.2`, `etf_dr_weight=5.0`.

---

## 3. Commands

### Preview Sweep Grid (Dry Run)
```bash
python experiments/experiment_5/experiment_5.py --dry-run
```

### Run Multi-Param Conv1D Sweep Across Both Retained Losses (`cosface` + `etf_dr_cosface`)
```bash
python experiments/experiment_5/experiment_5.py \
  --conv-configs std_k3 dw_k3 std_k5 multiscale_k235 \
  --poolings mean \
  --losses all \
  --skip-existing
```

### Run Standalone Validation Script (`eval_experiment_5.py`)
```bash
# Evaluate all Experiment #5 checkpoints + Experiment #4 retained survivors side by side
python experiments/experiment_5/eval_experiment_5.py --include-exp4-survivors

# Evaluate specific checkpoint(s)
python experiments/experiment_5/eval_experiment_5.py models/experiment_5/cosface_mean_conv_std_k3_adamw_e40_es5_prompt_group_embedder.pt
```

---

## 4. Residual Unidirectional & Bidirectional LSTM Extension (`extension_lstm_experiment.py`)

- **Architecture**: `nn.Embedding(151665, 768) -> x + out_proj((Bi)LSTM(in_proj(x))) -> Masked Mean Pool -> L2 Norm`
- **Grid (12 models)**: `2 directions (lstm, bilstm) × 3 param configs × 2 losses (cosface, etf_dr_cosface)`, trained sequentially on NVIDIA L4 (`bf16`, GPU-resident `DeviceCSR`, `AdamW`, `batch_size=2048`, `patience=5` on `val_passage_macro_f1`).
- **Full reports**: `plots/experiment_5/experiment_5_lstm_{report.md,summary.csv,summary.json}`.

| Rank | Direction | Layers & Width | Dropout | Emb LR / LSTM LR | LSTM Params | Loss | Best Ep | Val Top-1 | Val Macro-F1 | Val Bal Acc | Δ vs Conv1D `dw_k3` | Off-Val Bal Acc | Frozen ETF Val Bal | Linear Probe Val Bal |
|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `bilstm` | 1L `768→256→BiLSTM(256)→768` | 0.1 | `1e-2` / `1e-3` | 1,643,520 | `cosface` | 4/9 | 48.35% | 44.60% | **46.54%** | -1.25pp | 47.84% | — | 46.66% |
| 2 | `lstm` | 1L `768→256→LSTM(256)→768` | 0.1 | `1e-2` / `1e-3` | 920,576 | `cosface` | 4/9 | 48.03% | 44.46% | **46.31%** | -1.48pp | 48.21% | — | 46.21% |
| 3 | `bilstm` | 1L `768→128→BiLSTM(128)→768` | 0.0 | `1e-2` / `1e-3` | 560,000 | `cosface` | 4/9 | 47.92% | 44.19% | **46.10%** | -1.69pp | 46.53% | — | 46.36% |
| 4 | `lstm` | 1L `768→128→LSTM(128)→768` | 0.0 | `1e-2` / `1e-3` | 329,600 | `cosface` | 4/9 | 47.52% | 43.83% | **45.78%** | -2.01pp | 48.21% | — | 46.34% |
| 5 | `bilstm` | 2L `768→128→BiLSTM(128)→768` | 0.1 | `1e-2` / `5e-4` | 955,264 | `cosface` | 6/11 | 47.66% | 44.32% | **45.58%** | -2.21pp | 47.10% | — | 46.19% |
| 6 | `bilstm` | 1L `768→256→BiLSTM(256)→768` | 0.1 | `1e-2` / `1e-3` | 1,643,520 | `etf_dr_cosface` | 6/11 | 46.67% | 44.03% | **44.85%** | -2.94pp | 46.37% | 43.75% | 44.53% |
| 7 | `lstm` | 2L `768→128→LSTM(128)→768` | 0.1 | `1e-2` / `5e-4` | 461,696 | `cosface` | 7/12 | 46.77% | 43.43% | **44.79%** | -3.00pp | 44.87% | — | 45.46% |
| 8 | `lstm` | 1L `768→256→LSTM(256)→768` | 0.1 | `1e-2` / `1e-3` | 920,576 | `etf_dr_cosface` | 5/10 | 46.08% | 43.35% | **44.51%** | -3.28pp | 45.07% | 44.29% | 44.54% |
| 9 | `bilstm` | 1L `768→128→BiLSTM(128)→768` | 0.0 | `1e-2` / `1e-3` | 560,000 | `etf_dr_cosface` | 5/10 | 46.08% | 43.14% | **44.45%** | -3.34pp | 45.98% | 44.00% | 44.73% |
| 10 | `lstm` | 1L `768→128→LSTM(128)→768` | 0.0 | `1e-2` / `1e-3` | 329,600 | `etf_dr_cosface` | 4/9 | 45.17% | 42.35% | **43.73%** | -4.06pp | 42.66% | 44.21% | 45.03% |
| 11 | `bilstm` | 2L `768→128→BiLSTM(128)→768` | 0.1 | `1e-2` / `5e-4` | 955,264 | `etf_dr_cosface` | 8/13 | 45.65% | 42.96% | **43.69%** | -4.10pp | 47.66% | 43.40% | 44.24% |
| 12 | `lstm` | 2L `768→128→LSTM(128)→768` | 0.1 | `1e-2` / `5e-4` | 461,696 | `etf_dr_cosface` | 7/12 | 44.45% | 41.58% | **42.90%** | -4.89pp | 43.55% | 43.65% | 44.46% |

- **Empirical outcome**: `0/12` LSTM/BiLSTM models beat Exp #5 `Conv1d(dw_k3) + cosface` (`47.79%` Val Bal Acc, `48.23%` Off-Val Bal Acc, `0.458` Public LB) or Exp #4 Mean `cosface` (`47.74%` Val Bal Acc, `0.454` Public LB). Across all matched pairs: `cosface > etf_dr_cosface` (`6/6`), `bilstm > lstm` (`6/6`), and `1L 256 > 1L 128 > 2L 128` (`4/4`).
- **Kaggle Public LB verification**: Submitted Rank #1 BiLSTM (`meherdeepak2005/namethatllm-exp5-cosface-bilstm-med256`, ref `59858268`) -> **`0.437` Public LB** (`-0.021` vs `Conv1d(dw_k3) + cosface` `0.458`, `-0.017` vs Exp #4 Mean `cosface` `0.454`).

---

## 5. Additive ECA + Residual Conv1D Extension (`extensions_experiment_5.py`)

- **Architecture**: `nn.Embedding(151665, 768)` -> `ResidualConv1D + ECABlock1D(Masked GAP -> Conv1d(1->1, k=5, bias=False) -> Sigmoid)` -> `Masked Mean Pool` -> `L2 Norm` (`3,077` Conv+ECA params on `dw_k3`).
- **Core Grid (4 models)**: `2 ECA placements (inside_residual, post_residual) × 2 losses (cosface, etf_dr_cosface)` on `dw_k3`, trained on Colab NVIDIA L4 (`bf16`, GPU-preloaded `DeviceCSR`).
- **Full reports**: `plots/experiment_5/experiment_5_eca_{report.md,summary.csv,summary.json}`.

| Rank | Backbone | ECA Mode (`k=5`) | Loss | Best Ep | Val Top-1 | Val Macro-F1 | Val Bal Acc | Off-Val F1 | Off-Val Bal Acc | Align Mean (Min, Hits) | Public LB |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | `dw_k3` | `inside_residual` (`x + ECA(h)`) | `cosface` | 5/10 | 49.61% | 46.05% | **47.85%** | **46.97%** | **48.61%** | +0.989 (+0.962, 18/18) | **0.456** |
| 2 | `dw_k3` | `post_residual` (`ECA(x + h)`) | `cosface` | 8/13 | **49.90%** | **46.54%** | 47.70% | 45.89% | 47.66% | +0.964 (+0.902, 17/18) | — |
| 3 | `dw_k3` | `post_residual` (`ECA(x + h)`) | `etf_dr_cosface` | 10/15 | 49.52% | 46.20% | 47.29% | 46.70% | 48.07% | +0.973 (+0.911, 17/18) | — |
| 4 | `dw_k3` | `inside_residual` (`x + ECA(h)`) | `etf_dr_cosface` | 6/11 | 49.03% | 45.75% | 47.24% | 46.51% | 47.87% | +0.990 (+0.954, 18/18) | — |

- **Kaggle Public LB verification**: Submitted Rank #1 (`meherdeepak2005/namethatllm-exp5-cosface-dwk3-eca-in`, ref `59865819`) -> **`0.456` Public LB** (`-0.002` vs `Conv1d(dw_k3) + cosface` `0.458`, `+0.002` vs Exp #4 Mean `cosface` `0.454`, `+0.011` vs Signed GeM `0.445`, `+0.019` vs BiLSTM `0.437`).

---

## 6. Pretrained `Qwen/Qwen4-35B-A3B` Tokenizer + Embedding + `dw_k3` + ECA (`extension_qwen4_eca_experiment.py`)

- **Architecture**: Single-shard extracted `Qwen/Qwen4-35B-A3B` `model.language_model.embed_tokens.weight` (`248,320 × 2,048`, `55,023` active tokens, `emb_lr=1e-4`, `emb_wd=1e-4`) -> `x + ECA(k=7, scale=2.0)(GELU(DWConv1d(2048, k=3)))` (`8,199` params, `conv_lr=eca_lr=head_lr=1e-2`, zero-init conv bias) -> Masked Mean Pool -> L2 Norm (`cosface`, Colab L4 `bf16`).
- **Results (Best Ep `5/10`)**: Val Top-1 `49.37%`, Val Macro-F1 `45.95%`, Val Bal-Acc `47.69%`, Off-Val Macro-F1 `46.63%`, Off-Val Bal-Acc `48.22%`, Val ETF RMS `0.5074`, Val Sibling Cos `0.7901`, Align `+0.990` (`18/18`).
- **Kaggle Public LB verification**: Submitted offline `tiktoken` bundle (`meherdeepak2005/namethatllm-exp5-qwen4-dwk3-eca-in`, ref `59879060`, verified `0/539` token mismatches & exact `48.22%` Off-Val Bal-Acc) -> **`0.448` Public LB** (`-0.010` vs from-scratch `dw_k3` `0.458`, `-0.008` vs from-scratch `dw_k3 + ECA` `0.456`, `+0.003` vs Signed GeM `0.445`, `+0.011` vs BiLSTM `0.437`).
- **Full reports**: `plots/experiment_5/experiment_5_qwen4_eca_{report.md,summary.csv,summary.json}`.
