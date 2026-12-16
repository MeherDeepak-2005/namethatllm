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
      "id": "58543872",
      "cell_type": "markdown",
      "source": "# Experiment #6 Evaluation Report \u2014 RoPE + Residual DWConv1D (+ECA, BF16-Optimized)\n\n- **Evaluation**: All 68,605 unseen-prompt val passages + 539 official-val passages\n\n## 1. Results vs Matched Experiment #5 Baselines (Nearest Train Centroid)\n\n| Run Stem | Ep | Val Top-1 | Val Macro-F1 | Val Bal-Acc (\u0394 Exp5) | Off-Val Bal (\u0394 Exp5) | Lab-6 | High-Sim | Within-Fam | Compact | Margin | Time |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n| `cosface_mean_rope_b10000_conv_dw_k3_eca_in_k5_adamw_e40_es5_bf16_prompt_group` | 5/10 | 50.18% | 45.77% | **47.54%** (-0.30pp) | **48.40%** (-0.21pp) | 82.79% | 88.67% | 58.83% | 0.3785 | +0.0064 | 432s |",
      "metadata": {}
    }
  ]
}