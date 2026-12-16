# Experiment #6 Evaluation Report — RoPE after Embedding + Residual DWConv1D (`dw_k3`, CosFace)

- **Architecture**: `nn.Embedding(151665, 768)` -> `RoPE(base=10000.0)` -> `ResidualConv1D(dw_k3) [+ ECA(inside_residual, k=5)]` -> `Masked Mean Pool` -> `L2 Norm`
- **Loss**: `cosface` (`scale=20.0`, `margin=0.2`, unweighted, `AdamW(lr=1e-2, wd=1e-2)`)
- **Evaluation**: All 68,605 unseen-prompt val passages + 539 official-val passages

## 1. Experiment #6 Results vs Matched Experiment #5 Baselines (Nearest Train Centroid)

| Variant | ECA Mode | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc (Δ Exp5) | Off-Val F1 | Off-Val Bal-Acc (Δ Exp5) | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Align (Min, Hits) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dw_k3_no_eca` | `none` | 4/9 | 50.19% | 45.98% | **47.79%** (+0.00pp) | 44.22% | **47.11%** (-1.12pp) | 82.68% | 88.50% | 58.86% | 34.22% | +0.974 (+0.924, 17/18) |
| `dw_k3_eca_in` | `inside_residual` | 4/9 | 50.05% | 45.84% | **47.67%** (-0.17pp) | 45.85% | **48.41%** (-0.20pp) | 82.61% | 88.45% | 58.78% | 34.00% | +0.978 (+0.930, 17/18) |

## 2. Matched Experiment #5 Reference Baselines (No RoPE)

| Baseline | Val Bal-Acc (68,605) | Off-Val Bal-Acc (539) | Kaggle Public LB |
|---|---:|---:|---:|
| Exp #5 `cosface + dw_k3` (No RoPE, No ECA) | 47.79% | 48.23% | 0.458 |
| Exp #5 `cosface + dw_k3 + ECA(inside_residual, k=5)` (No RoPE) | 47.85% | 48.61% | 0.456 |

## 3. Scoring Head Comparison (Nearest Centroid vs Post-Hoc Linear Probe)

| Variant | Scoring Method | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc | Off-Val F1 | Off-Val Bal-Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `dw_k3_no_eca` | Nearest Centroid (`z @ U_train.T`) | — | 50.19% | 45.98% | 47.79% | 44.22% | 47.11% |
| `dw_k3_no_eca` | Frozen Emb + `Linear(768->18)` | 2 | 49.19% | 45.21% | 45.56% | 42.57% | 45.10% |
| `dw_k3_eca_in` | Nearest Centroid (`z @ U_train.T`) | — | 50.05% | 45.84% | 47.67% | 45.85% | 48.41% |
| `dw_k3_eca_in` | Frozen Emb + `Linear(768->18)` | 2 | 49.30% | 45.27% | 45.64% | 41.60% | 44.34% |
