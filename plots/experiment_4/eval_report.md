# Experiment #4 Evaluation Report — 7 Losses (Single `nn.Embedding`)

All checkpoints are evaluated **strictly using only their single `nn.Embedding(151665, 768)` weights** (mean-pooled token embeddings -> L2-normalized -> nearest train centroid for single-passage metrics). Any training-only head (e.g., `cosface`'s prototype matrix `W`) is discarded at evaluation time.

## 1. Overall Leaderboard (Ranked by Single-Text Val Macro-F1)

| Rank | Run | Paradigm | Val Top-1 | Val Macro-F1 | Off-Val F1 | Obvious Lab-6 | High-Sim Cross Acc | Within-Fam Acc | Minority-6 F1 | Val ETF RMS | Align (Min) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `cosface (adamw, e5)` | per_text | 49.61% | **45.96%** | 46.45% | 82.29% | 88.16% | 58.39% | 35.17% | 0.5226 | +0.988 (+0.960) |
| 2 | `etf_cosface (adamw, e7)` | per_text | 49.20% | **45.71%** | 45.27% | 82.29% | 88.19% | 58.12% | 34.70% | 0.5389 | +0.986 (+0.946) |
| 3 | `etf_dr_cosface (adamw, e7)` | per_text | 49.02% | **45.66%** | 45.55% | 82.16% | 88.07% | 57.96% | 34.65% | 0.5637 | +0.988 (+0.952) |
| 4 | `etf_cosface (adamw, e6, cb=loss_weight)` | per_text | 48.49% | **45.32%** | 45.64% | 81.73% | 87.67% | 57.54% | 34.75% | 0.5420 | +0.984 (+0.918) |
| 5 | `etf_dr_cosface (adamw, e6, cb=loss_weight)` | per_text | 48.26% | **45.24%** | 45.13% | 81.79% | 87.71% | 57.28% | 34.90% | 0.5674 | +0.987 (+0.929) |
| 6 | `etf_dr (adamw, e11)` | per_text | 47.91% | **44.92%** | 45.16% | 81.86% | 88.00% | 56.99% | 34.24% | 0.5580 | +0.986 (+0.915) |
| 7 | `etf_dr (adamw, e12, cb=loss_weight)` | per_text | 46.94% | **44.47%** | 45.24% | 81.04% | 87.35% | 56.11% | 34.54% | 0.5573 | +0.985 (+0.916) |

## 2. Axis-by-Axis Breakdown

### A. Obvious Families Apart (Easy Cross-Lab Separation)
| Run | Easy Cross Cos | Gemini vs Other Cos | Claude vs GPT Cos | Easy Cross ETF RMS | 6-Way Lab Acc | Gemini Bin Acc |
|---|---:|---:|---:|---:|---:|---:|
| `cosface (adamw, e5)` | -0.260 | -0.339 | -0.360 | 0.3234 | 82.29% | 98.09% |
| `etf_cosface (adamw, e7)` | -0.296 | -0.341 | -0.430 | 0.3457 | 82.29% | 98.09% |
| `etf_dr_cosface (adamw, e7)` | -0.322 | -0.379 | -0.444 | 0.3741 | 82.16% | 98.13% |
| `etf_cosface (adamw, e6, cb=loss_weight)` | -0.276 | -0.366 | -0.357 | 0.3388 | 81.73% | 98.12% |
| `etf_dr_cosface (adamw, e6, cb=loss_weight)` | -0.303 | -0.397 | -0.391 | 0.3687 | 81.79% | 98.14% |
| `etf_dr (adamw, e11)` | -0.331 | -0.370 | -0.438 | 0.3708 | 81.86% | 98.05% |
| `etf_dr (adamw, e12, cb=loss_weight)` | -0.354 | -0.396 | -0.474 | 0.3920 | 81.04% | 98.02% |

### B. Within-Family / Sibling Separation (Hard Intra-Lab Pairs)
| Run | All Sib Cos | Sib Max | Gemini-Flash Trio Cos | GPT-5.6 Trio Cos | GLM Sib Cos | Within-Fam Acc | Claude | Gemini | GLM | GPT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface (adamw, e5)` | +0.766 | +0.997 | +0.930 | +0.964 | +0.997 | **58.39%** | 65.6% | 58.6% | 55.7% | 51.9% |
| `etf_cosface (adamw, e7)` | +0.789 | +0.997 | +0.942 | +0.971 | +0.997 | **58.12%** | 65.1% | 58.1% | 56.0% | 51.8% |
| `etf_dr_cosface (adamw, e7)` | +0.823 | +0.998 | +0.955 | +0.978 | +0.998 | **57.96%** | 65.0% | 58.0% | 56.0% | 51.5% |
| `etf_cosface (adamw, e6, cb=loss_weight)` | +0.810 | +0.998 | +0.938 | +0.977 | +0.998 | **57.54%** | 64.7% | 56.9% | 56.8% | 51.1% |
| `etf_dr_cosface (adamw, e6, cb=loss_weight)` | +0.843 | +0.998 | +0.954 | +0.982 | +0.998 | **57.28%** | 64.4% | 56.7% | 56.8% | 50.6% |
| `etf_dr (adamw, e11)` | +0.817 | +0.998 | +0.970 | +0.983 | +0.998 | **56.99%** | 64.1% | 55.9% | 56.3% | 50.8% |
| `etf_dr (adamw, e12, cb=loss_weight)` | +0.808 | +0.998 | +0.961 | +0.982 | +0.998 | **56.11%** | 63.4% | 54.2% | 56.1% | 50.0% |

### C. High-Similarity Cross-Lab Differentiation (`Claude↔GLM`, `GPT↔Kimi`, `GPT↔Qwen`)
| Run | High-Sim Cross Cos | Claude/GLM Cos | GPT/Kimi Cos | GPT/Qwen Cos | Pair Acc Avg | C/GLM Acc (18w Err) | G/K Acc (18w Err) | G/Q Acc (18w Err) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface (adamw, e5)` | +0.694 | +0.792 | +0.396 | +0.782 | **88.16%** | 78.8% (19.2%) | 93.1% (4.0%) | 92.6% (5.6%) |
| `etf_cosface (adamw, e7)` | +0.693 | +0.796 | +0.369 | +0.810 | **88.19%** | 78.7% (19.2%) | 93.0% (4.3%) | 92.9% (5.5%) |
| `etf_dr_cosface (adamw, e7)` | +0.710 | +0.827 | +0.357 | +0.834 | **88.07%** | 78.5% (19.4%) | 92.8% (4.5%) | 92.9% (5.6%) |
| `etf_cosface (adamw, e6, cb=loss_weight)` | +0.701 | +0.832 | +0.374 | +0.767 | **87.67%** | 78.6% (19.3%) | 92.8% (4.4%) | 91.7% (6.6%) |
| `etf_dr_cosface (adamw, e6, cb=loss_weight)` | +0.717 | +0.859 | +0.352 | +0.799 | **87.71%** | 78.6% (19.3%) | 92.5% (4.7%) | 92.1% (6.4%) |
| `etf_dr (adamw, e11)` | +0.689 | +0.776 | +0.363 | +0.876 | **88.00%** | 78.0% (20.0%) | 92.7% (4.5%) | 93.3% (5.1%) |
| `etf_dr (adamw, e12, cb=loss_weight)` | +0.623 | +0.782 | +0.207 | +0.736 | **87.35%** | 77.6% (20.1%) | 92.5% (4.4%) | 92.0% (6.2%) |

### D. Sample-Deficiency Robustness (Minority-6 vs Majority-6)
- **Minority-6 classes** (fewest train rows): `qwen3.8-max, gemini-3.7-flash, gemini-3.1-pro-preview, kimi-k3, glm-5.3, gpt-5.5`
- **Majority-6 classes** (most train rows): `claude-opus-4-8, gpt-5.6-sol, gpt-5.6-terra, claude-sonnet-5, gpt-5.6-luna, gemini-3.8-flash`

| Run | Minority-6 F1 | Majority-6 F1 | Maj-Min Gap | Minority-6 Align | Compactness | Passage Margin |
|---|---:|---:|---:|---:|---:|---:|
| `cosface (adamw, e5)` | **35.17%** | 49.33% | +14.16pp | +0.978 | +0.423 | +0.003 |
| `etf_cosface (adamw, e7)` | **34.70%** | 49.10% | +14.40pp | +0.972 | +0.471 | -0.001 |
| `etf_dr_cosface (adamw, e7)` | **34.65%** | 48.92% | +14.27pp | +0.976 | +0.549 | -0.005 |
| `etf_cosface (adamw, e6, cb=loss_weight)` | **34.75%** | 48.05% | +13.31pp | +0.963 | +0.459 | -0.002 |
| `etf_dr_cosface (adamw, e6, cb=loss_weight)` | **34.90%** | 47.76% | +12.86pp | +0.971 | +0.538 | -0.006 |
| `etf_dr (adamw, e11)` | **34.24%** | 47.76% | +13.52pp | +0.969 | +0.664 | -0.017 |
| `etf_dr (adamw, e12, cb=loss_weight)` | **34.54%** | 46.66% | +12.13pp | +0.964 | +0.640 | -0.020 |

## 3. Implementation Differences (Paradigm, Head, & Optimizer)

| Loss | Paradigm | Extra Train Params | Steps | Time (s) | Optimizer | Mechanism |
|---|---|---|---:|---:|---|---|
| `cosface` | per_text | Training-only (18x768) prototype matrix W (not used at eval) | 725 | 108.4 | `adamw` (lr=0.01) | Mini-batch Large-Margin Cosine CE with learnable prototypes (discarded at eval). |
| `etf_cosface` | per_text | Frozen (768x18) ETF buffer (0 learnable head params) | 1740 | 269.4 | `adamw` (lr=0.01) | Mini-batch Large-Margin Cosine CE directly on frozen QR Simplex ETF vertices. |
| `etf_dr_cosface` | per_text | Frozen (768x18) ETF buffer (0 learnable head params) | 1740 | 407.0 | `adamw` (lr=0.01) | Mini-batch Frozen-ETF CosFace margin CE + ETF Dot-Regression pull. |
| `etf_cosface` | per_text | Frozen (768x18) ETF buffer (0 learnable head params) | 1595 | 368.8 | `adamw` (lr=0.01) | Mini-batch Large-Margin Cosine CE directly on frozen QR Simplex ETF vertices. |
| `etf_dr_cosface` | per_text | Frozen (768x18) ETF buffer (0 learnable head params) | 1595 | 249.1 | `adamw` (lr=0.01) | Mini-batch Frozen-ETF CosFace margin CE + ETF Dot-Regression pull. |
| `etf_dr` | per_text | Frozen (768x18) ETF buffer (0 learnable head params) | 2320 | 343.7 | `adamw` (lr=0.01) | Mini-batch Dot-Regression onto frozen QR Simplex ETF vertices (BirdCLEF / Yang et al. 2022). |
| `etf_dr` | per_text | Frozen (768x18) ETF buffer (0 learnable head params) | 2465 | 353.4 | `adamw` (lr=0.01) | Mini-batch Dot-Regression onto frozen QR Simplex ETF vertices (BirdCLEF / Yang et al. 2022). |

## 4. Per-Loss Strengths & Weaknesses

### `cosface (adamw, e5)` (`per_text`)
- **Strong sides**:
  - Top-tier single-text Macro-F1 (45.96%, Top-1 49.61%)
  - Best/tied official-val proxy (46.45% Macro-F1, 48.24% Top-1)
  - Strongest obvious-family separation (6-way Lab Acc 82.29%, Gemini bin 98.09%)
  - Best within-family sibling accuracy (58.39% | Claude 65.6%, Gemini 58.6%, GPT 51.9%)
  - Best high-sim cross-lab discrimination (88.16% avg pair acc | Claude/GLM 78.8%, GPT/Kimi 93.1%, GPT/Qwen 92.6%)
  - Best minority-6 class F1 (35.17%, maj-min gap +14.2pp)
  - Closest to ideal Simplex ETF centroid geometry (Val ETF RMS 0.5226)
  - High train->val centroid stability (align +0.988, 18/18)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.766, max +0.997)
  - High-sim cross-lab bleed (Claude/GLM cos +0.792, 18-way err 19.2%)
  - Uses a training-only 18x768 prototype head W (discarded at nearest-centroid eval)

### `etf_cosface (adamw, e7)` (`per_text`)
- **Strong sides**:
  - Top-tier single-text Macro-F1 (45.71%, Top-1 49.20%)
  - Strongest obvious-family separation (6-way Lab Acc 82.29%, Gemini bin 98.09%)
  - Best within-family sibling accuracy (58.12% | Claude 65.1%, Gemini 58.1%, GPT 51.8%)
  - Best high-sim cross-lab discrimination (88.19% avg pair acc | Claude/GLM 78.7%, GPT/Kimi 93.0%, GPT/Qwen 92.9%)
  - Best minority-6 class F1 (34.70%, maj-min gap +14.4pp)
  - Closest to ideal Simplex ETF centroid geometry (Val ETF RMS 0.5389)
  - High train->val centroid stability (align +0.986, 18/18)
  - Zero learnable head params (frozen QR ETF buffer prevents minority collapse)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.789, max +0.997)
  - High-sim cross-lab bleed (Claude/GLM cos +0.796, 18-way err 19.2%)
  - Higher compute cost (269s over 1740 mini-batch steps)

### `etf_dr_cosface (adamw, e7)` (`per_text`)
- **Strong sides**:
  - Top-tier single-text Macro-F1 (45.66%, Top-1 49.02%)
  - Best/tied official-val proxy (45.55% Macro-F1, 46.75% Top-1)
  - Strongest obvious-family separation (6-way Lab Acc 82.16%, Gemini bin 98.13%)
  - Best within-family sibling accuracy (57.96% | Claude 65.0%, Gemini 58.0%, GPT 51.5%)
  - Best high-sim cross-lab discrimination (88.07% avg pair acc | Claude/GLM 78.5%, GPT/Kimi 92.8%, GPT/Qwen 92.9%)
  - High train->val centroid stability (align +0.988, 18/18)
  - Zero learnable head params (frozen QR ETF buffer prevents minority collapse)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.823, max +0.998)
  - High-sim cross-lab bleed (Claude/GLM cos +0.827, 18-way err 19.4%)
  - Higher compute cost (407s over 1740 mini-batch steps)

### `etf_cosface (adamw, e6, cb=loss_weight)` (`per_text`)
- **Strong sides**:
  - Best/tied official-val proxy (45.64% Macro-F1, 47.68% Top-1)
  - Best minority-6 class F1 (34.75%, maj-min gap +13.3pp)
  - Closest to ideal Simplex ETF centroid geometry (Val ETF RMS 0.5420)
  - Zero learnable head params (frozen QR ETF buffer prevents minority collapse)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.810, max +0.998)
  - High-sim cross-lab bleed (Claude/GLM cos +0.832, 18-way err 19.3%)
  - Train->Val centroid drift / overfitting (align mean +0.984, min +0.918, top1 17/18)
  - Higher compute cost (369s over 1595 mini-batch steps)

### `etf_dr_cosface (adamw, e6, cb=loss_weight)` (`per_text`)
- **Strong sides**:
  - Strongest obvious-family separation (6-way Lab Acc 81.79%, Gemini bin 98.14%)
  - Best high-sim cross-lab discrimination (87.71% avg pair acc | Claude/GLM 78.6%, GPT/Kimi 92.5%, GPT/Qwen 92.1%)
  - Best minority-6 class F1 (34.90%, maj-min gap +12.9pp)
  - Zero learnable head params (frozen QR ETF buffer prevents minority collapse)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.843, max +0.998)
  - High-sim cross-lab bleed (Claude/GLM cos +0.859, 18-way err 19.3%)
  - Train->Val centroid drift / overfitting (align mean +0.987, min +0.929, top1 17/18)
  - Higher compute cost (249s over 1595 mini-batch steps)

### `etf_dr (adamw, e11)` (`per_text`)
- **Strong sides**:
  - Strongest obvious-family separation (6-way Lab Acc 81.86%, Gemini bin 98.05%)
  - Best high-sim cross-lab discrimination (88.00% avg pair acc | Claude/GLM 78.0%, GPT/Kimi 92.7%, GPT/Qwen 93.3%)
  - Zero learnable head params (frozen QR ETF buffer prevents minority collapse)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.817, max +0.998)
  - High-sim cross-lab bleed (Claude/GLM cos +0.776, 18-way err 20.0%)
  - Train->Val centroid drift / overfitting (align mean +0.986, min +0.915, top1 17/18)
  - Higher compute cost (344s over 2320 mini-batch steps)

### `etf_dr (adamw, e12, cb=loss_weight)` (`per_text`)
- **Strong sides**:
  - Zero learnable head params (frozen QR ETF buffer prevents minority collapse)
- **Weak sides**:
  - Siblings remain fused at centroid level (val sib cos +0.808, max +0.998)
  - High-sim cross-lab bleed (Claude/GLM cos +0.782, 18-way err 20.1%)
  - Train->Val centroid drift / overfitting (align mean +0.985, min +0.916, top1 17/18)
  - Higher compute cost (353s over 2465 mini-batch steps)
