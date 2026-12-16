# Experiment #5 Evaluation Report — Residual Conv1D Sweep (`cosface` & `etf_dr_cosface`)

- **Architecture**: `nn.Embedding(151665, 768)` -> `ResidualConv1D (x + GELU(Conv1D(x)))` -> `Mean Pool` -> `L2 Norm`
- **Retained Losses**: `cosface` (unweighted), `etf_dr_cosface` (unweighted)
- **Evaluation**: All 68,605 unseen-prompt val passages + 539 official-val passages

## 1. Overall Leaderboard (Nearest Train Centroid vs Exp #4 Mean Pooling Baseline)

| Run | Loss | Conv1D | Pool | Ep | Val Top-1 | Val Macro-F1 (Δ Exp4) | Val Bal-Acc | Off-Val F1 (Δ Exp4) | Off-Val Bal | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Align (Min) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | `cosface` | `dw_k3` | `mean` | 5/10 | 49.61% | **46.05%** (+0.09pp) | **47.85%** | 46.97% (+0.52pp) | 48.61% | 82.25% | 88.15% | 58.44% | 35.40% | +0.989 (+0.962) |
| `cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | `cosface` | `dw_k3` | `mean` | 8/13 | 49.90% | **46.54%** (+0.58pp) | **47.70%** | 45.89% (-0.56pp) | 47.66% | 82.20% | 88.36% | 58.63% | 35.76% | +0.964 (+0.902) |
| `etf_dr_cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | `etf_dr_cosface` | `dw_k3` | `mean` | 10/15 | 49.52% | **46.20%** (+0.54pp) | **47.29%** | 46.70% (+1.15pp) | 48.07% | 82.45% | 88.44% | 58.31% | 35.11% | +0.973 (+0.911) |
| `etf_dr_cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | `etf_dr_cosface` | `dw_k3` | `mean` | 6/11 | 49.03% | **45.75%** (+0.09pp) | **47.24%** | 46.51% (+0.96pp) | 47.87% | 82.14% | 88.04% | 57.94% | 34.93% | +0.990 (+0.954) |

## 2. Scoring Head Comparison (Centroid vs Frozen ETF M vs Post-Hoc Linear Probe)

| Run | Scoring Method | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val F1 | Off-Val Bal-Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | Nearest Centroid (`z @ U_train.T`) | — | 49.61% | 46.05% | 47.85% | 46.97% | 48.61% |
| `cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | Frozen Emb + `Linear(768->18)` | 5 | 50.26% | 47.06% | 47.23% | 45.60% | 46.96% |
| `cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | Nearest Centroid (`z @ U_train.T`) | — | 49.90% | 46.54% | 47.70% | 45.89% | 47.66% |
| `cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | Frozen Emb + `Linear(768->18)` | 6 | 49.18% | 46.31% | 46.36% | 44.90% | 45.82% |
| `etf_dr_cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | Nearest Centroid (`z @ U_train.T`) | — | 49.52% | 46.20% | 47.29% | 46.70% | 48.07% |
| `etf_dr_cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | Frozen ETF (`z @ M`) | — | 48.95% | 44.45% | 45.01% | 41.34% | 43.79% |
| `etf_dr_cosface_mean_conv_dw_k3_eca_post_k5_adamw_e40_es5_bf16_prompt_group` | Frozen Emb + `Linear(768->18)` | 5 | 48.65% | 45.90% | 45.84% | 44.19% | 45.28% |
| `etf_dr_cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | Nearest Centroid (`z @ U_train.T`) | — | 49.03% | 45.75% | 47.24% | 46.51% | 47.87% |
| `etf_dr_cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | Frozen ETF (`z @ M`) | — | 49.88% | 44.75% | 45.54% | 42.06% | 45.09% |
| `etf_dr_cosface_mean_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | Frozen Emb + `Linear(768->18)` | 5 | 49.79% | 46.73% | 46.78% | 45.06% | 46.40% |

## 3. Kaggle Public Leaderboard Reference & Loss Retention Record

| Submission Kernel | Exp | Loss | Pooling | Val Bal-Acc (68,605) | Off-Val Bal-Acc (539) | Kaggle Public LB |
|---|---|---|---|---:|---:|---:|
| `namethatllm-corr-exp4-logsumexp` | Exp #4 | `centroid_logsumexp` | mean | 22.84% | 23.52% | 0.252 |
| `namethatllm-corr-exp4-fisher` | Exp #4 | `fisher` | mean | 32.85% | 36.92% | 0.334 |
| `namethatllm-corr-exp4-supcon` | Exp #4 | `supcon` | mean | 40.73% | 42.25% | 0.397 |
| `namethatllm-exp5-cosface-gem` | Exp #5 | `cosface` | signed_gem (p=2.514) | 47.90% | 48.61% | 0.445 |
| `namethatllm-corr-exp4-cosface` | Exp #4 | `cosface` | mean | 47.74% | 48.24% | 0.454 |

- **CV-LB Correlation (5 submissions)**: Full Val Bal-Acc Pearson `r = 0.9989` (`R² = 0.9977`), Spearman `ρ = 0.90`, `LB = 0.79 * CV + 0.073`; Official-Val Bal-Acc Pearson `r = 0.9910` (`R² = 0.9821`), Spearman `ρ = 0.90`, `LB = 0.81 * CV + 0.054`.
- **Retained Losses**: `cosface` (unweighted) and `etf_dr_cosface` (unweighted).
- **Dropped Losses (observed metrics)**: `centroid_sum` (17.33% Val F1), `centroid_etf_sq` (19.15% Val F1), `centroid_logsumexp` (20.60% Val F1, 0.252 LB), `fisher` (30.12% Val F1, 0.334 LB), `supcon` (38.72% Val F1, 0.397 LB), `etf_dr` (44.92% Val F1, 17/18 align), `etf_cosface` (45.71% Val F1, 45.27% Off-Val F1), `etf_dr_cosface (cb=loss_weight)` (45.24% Exp4 / 45.99% Exp5 Val F1, 17/18 Exp4 align).
