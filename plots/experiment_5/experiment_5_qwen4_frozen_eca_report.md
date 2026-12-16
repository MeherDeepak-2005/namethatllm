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
      "id": "9767fa7f",
      "cell_type": "markdown",
      "source": "# Experiment #5 Extension \u2014 Frozen Qwen4-35B-A3B Tokenizer & Embedding + Trainable Residual Conv1D + ECA\n\n| Run | Loss | Conv + ECA | Trainable Params | ConvLR / EcaLR | Ep | Val Top-1 | Val F1 | Val Bal-Acc | Off-Val Bal | Val ETF RMS | Sib Cos | Min-6 Acc | Align (Min) |\n|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n| `qwen4_35b_a3b_frozen_emb_cosface_conv_bn_k3_r256_eca_in_k7_clr1e-3_e20_es5_bf16_prompt_group` | `cosface` | `bn_k3_r256` + `inside_residual`(k=7) | 2,136,327 | `1e-03` / `1e-02` | 7/12 | 36.06% | 33.54% | **36.04%** | 38.17% | 0.7594 | 0.9205 | 33.23% | +0.999 (+0.997, 18/18) |\n| `qwen4_35b_a3b_frozen_emb_cosface_conv_dw_k3_eca_in_k7_clr0p01_e20_es5_bf16_prompt_group` | `cosface` | `dw_k3` + `inside_residual`(k=7) | 45,063 | `1e-02` / `1e-02` | 20/20 | 21.39% | 19.26% | **21.31%** | 22.07% | 0.7774 | 0.9278 | 20.82% | +0.995 (+0.977, 18/18) |\n| `qwen4_35b_a3b_frozen_emb_cosface_conv_dw_k3_eca_post_k7_clr0p01_e20_es5_bf16_prompt_group` | `cosface` | `dw_k3` + `post_residual`(k=7) | 45,063 | `1e-02` / `1e-02` | 20/20 | 21.31% | 19.23% | **21.28%** | 22.80% | 0.7421 | 0.9147 | 20.89% | +0.994 (+0.971, 18/18) |",
      "metadata": {}
    }
  ]
}