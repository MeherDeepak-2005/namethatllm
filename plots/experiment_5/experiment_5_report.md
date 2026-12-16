# Experiment #5 Evaluation Report — Signed GeM Pooling (Survived Exp #4 Candidates)

- **Architecture**: `nn.Embedding(151665, 768)` -> `SignedGeMPooling(learnable scalar p, init=3.0)` -> `L2 Norm`
- **Optimizer**: `AdamW(lr=1e-2, wd=1e-2)` on embedding/head, `wd=0.0` on GeM `p`
- **Evaluation**: All 68,605 unseen-prompt val passages + 539 official-val passages

## 1. Overall Leaderboard (Nearest GeM Centroid vs Exp #4 Mean Pooling)

| Candidate | Best Ep | GeM `p` | Val Top-1 | Val Macro-F1 (Δ Exp4) | Val Bal-Acc | Off-Val F1 (Δ Exp4) | Lab-6 | High-Sim Cross | Within-Fam | Min-6 F1 | Val ETF RMS | Align (Min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface (unweighted)` | 6/11 | 2.514 | 50.04% | **46.53%** (+0.57pp) | 47.90% | 46.70% (+0.25pp) | 82.65% | 88.39% | 58.80% | 35.44% | 0.5202 | +0.980 (+0.937) |
| `etf_dr_cosface (unweighted)` | 6/11 | 2.201 | 49.69% | **46.43%** (+0.77pp) | 47.63% | 44.41% (-1.14pp) | 82.36% | 88.21% | 58.53% | 35.26% | 0.5547 | +0.985 (+0.945) |
| `etf_dr_cosface (cb=loss_weight)` | 6/11 | 2.192 | 48.96% | **45.99%** (+0.75pp) | 47.49% | 44.65% (-0.48pp) | 82.20% | 88.06% | 57.79% | 35.35% | 0.5563 | +0.982 (+0.911) |

## 2. Scoring Head Comparison (No Linear Layer vs Frozen GeM + Linear(768->18) Probe)

| Candidate | Scoring Method | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc (Δ Exp4) | Off-Val F1 | Off-Val Bal-Acc (Δ Exp4) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cosface (unweighted)` | Nearest Centroid (`z @ U_train.T`) | — | 50.04% | 46.53% | 47.90% | 46.70% | 48.61% |
| `cosface (unweighted)` | Frozen GeM + `Linear(768->18)` | 9 | 49.63% | 46.48% | **46.50%** (—) | 43.96% | **46.03%** (—) |
| `etf_dr_cosface (unweighted)` | Nearest Centroid (`z @ U_train.T`) | — | 49.69% | 46.43% | 47.63% | 44.41% | 45.83% |
| `etf_dr_cosface (unweighted)` | Frozen ETF (`z @ M`) | — | 50.15% | 44.64% | 45.52% | 38.92% | 42.49% |
| `etf_dr_cosface (unweighted)` | Frozen GeM + `Linear(768->18)` | 4 | 49.71% | 46.43% | **46.43%** (-0.10pp) | 43.08% | **44.73%** (-0.92pp) |
| `etf_dr_cosface (cb=loss_weight)` | Nearest Centroid (`z @ U_train.T`) | — | 48.96% | 45.99% | 47.49% | 44.65% | 46.57% |
| `etf_dr_cosface (cb=loss_weight)` | Frozen ETF (`z @ M`) | — | 48.59% | 45.59% | 47.39% | 45.32% | 47.11% |
| `etf_dr_cosface (cb=loss_weight)` | Frozen GeM + `Linear(768->18)` | 1 | 49.01% | 46.61% | **47.25%** (+0.04pp) | 44.44% | **45.84%** (-0.54pp) |

## 3. Axis-by-Axis Breakdown (Nearest GeM Centroid)

### A. Within-Family Separation
| Candidate | All Sib Cos | Sib Max | Gemini-Flash Cos | GPT-5.6 Cos | GLM Sib Cos | Within-Fam | Claude | Gemini | GLM | GPT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface (unweighted)` | +0.793 | +0.997 | +0.944 | +0.971 | +0.997 | **58.80%** | 65.72% | 58.94% | 56.27% | 52.58% |
| `etf_dr_cosface (unweighted)` | +0.831 | +0.998 | +0.956 | +0.979 | +0.998 | **58.53%** | 65.31% | 58.66% | 56.33% | 52.36% |
| `etf_dr_cosface (cb=loss_weight)` | +0.838 | +0.998 | +0.954 | +0.982 | +0.998 | **57.79%** | 64.83% | 57.30% | 56.84% | 51.36% |

### B. High-Sim Cross-Lab Differentiation (`Claude<->GLM`, `GPT<->Kimi`, `GPT<->Qwen`)
| Candidate | High-Sim Cos | C/GLM Cos | G/K Cos | G/Q Cos | Pair Acc Avg | C/GLM Acc (18w Err) | G/K Acc (18w Err) | G/Q Acc (18w Err) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosface (unweighted)` | +0.724 | +0.804 | +0.456 | +0.825 | **88.39%** | 78.83% (19.36%) | 93.38% (4.09%) | 92.96% (5.37%) |
| `etf_dr_cosface (unweighted)` | +0.740 | +0.837 | +0.436 | +0.856 | **88.21%** | 78.57% (19.56%) | 92.88% (4.63%) | 93.19% (5.31%) |
| `etf_dr_cosface (cb=loss_weight)` | +0.730 | +0.851 | +0.411 | +0.808 | **88.06%** | 78.60% (19.45%) | 92.78% (4.58%) | 92.79% (5.79%) |

### C. Sample-Deficiency Robustness (Minority-6 vs Majority-6)
| Candidate | Minority-6 F1 | Majority-6 F1 | Maj-Min Gap | Minority-6 Align | Compactness | Passage Margin |
|---|---:|---:|---:|---:|---:|---:|
| `cosface (unweighted)` | **35.44%** | 50.03% | +14.59pp | +0.966 | +0.390 | +0.0039 |
| `etf_dr_cosface (unweighted)` | **35.26%** | 49.78% | +14.51pp | +0.973 | +0.495 | -0.0013 |
| `etf_dr_cosface (cb=loss_weight)` | **35.35%** | 48.49% | +13.15pp | +0.961 | +0.486 | -0.0023 |
