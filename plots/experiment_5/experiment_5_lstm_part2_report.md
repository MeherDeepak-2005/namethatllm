{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".md",
        "format_name": "markdown"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "316dd145",
      "cell_type": "markdown",
      "source": "# Experiment #5 Extension Report \u2014 Normal LSTM vs Bidirectional LSTM (12 Models)\n\n- **Architecture**: `nn.Embedding(151665, 768)` -> `ResidualLSTMBlock (in_proj -> (Bi)LSTM -> out_proj + residual)` -> `Masked Mean Pool` -> `L2 Norm`\n- **Grid**: `2 directions (lstm, bilstm)` \u00d7 `3 param configs (small_bn128_1L, med_bn256_1L, deep_bn128_2L)` \u00d7 `2 losses (cosface, etf_dr_cosface)`\n- **Reference Baselines**: Exp #4 `cosface` mean (`47.74%` Val Bal, `48.24%` Off-Val Bal, `0.454` LB); Exp #5 `cosface + Conv1d(dw_k3)` (`47.79%` Val Bal, `48.23%` Off-Val Bal, `0.458` LB).\n\n## 1. Leaderboard (Ranked by Nearest-Centroid Val Balanced Accuracy)\n\n| Rank | Dir | Param Config | Loss | Params | Ep | Val Top-1 | Val F1 (\u0394 Exp4) | Val Bal-Acc | Off-Val F1 | Off-Val Bal | Lab-6 | High-Sim | Within-Fam | Min-6 F1 | Margin | Align (Min) |\n|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n| 1 | `bilstm` | `deep_bn128_2L` | `cosface` | 955,264 | 6/11 | 47.66% | 44.32% (-1.64pp) | **45.58%** | 45.12% | 47.10% | 81.17% | 87.19% | 56.63% | 32.98% | +0.0094 | +0.983 (+0.960) |\n| 2 | `bilstm` | `deep_bn128_2L` | `etf_dr_cosface` | 955,264 | 8/13 | 45.65% | 42.96% (-2.70pp) | **43.69%** | 46.29% | 47.66% | 80.45% | 86.19% | 54.47% | 32.08% | -0.0212 | +0.980 (+0.945) |\n\n## 2. Scoring Head Comparison (Centroid vs Frozen ETF M vs Linear Probe)\n\n| Run Stem | Centroid Val Bal | Centroid Off Bal | ETF M Val Bal | ETF M Off Bal | Linear Probe Val Bal | Linear Probe Off Bal |\n|---|---:|---:|---:|---:|---:|---:|\n| `cosface_mean_bilstm_deep_bn128_2L_adamw_e40_es5_llr5e-4_bf16_prompt_group` | 45.58% | 47.10% | \u2014 | \u2014 | 46.19% | 48.24% |\n| `etf_dr_cosface_mean_bilstm_deep_bn128_2L_adamw_e40_es5_llr5e-4_bf16_prompt_group` | 43.69% | 47.66% | 43.40% | 44.13% | 44.24% | 44.89% |",
      "metadata": {}
    }
  ]
}