# Experiment 10D — Global and within-family embeddings

Colab NVIDIA L4, seed 42, BF16, batch 2,048. Training used commit `15a0e33f1a99e9198e03b10a47db5c29878b7f49`.
The prompt split has 296,947 training and 68,605 validation passages with no shared prompt IDs.
The 539 official validation rows are a subset of validation.

The 768-channel lookup packs 512 global channels and 256 specialist channels.
The shared RoPE, depthwise k3 and ECA encoder feeds a joint CosFace loss plus two
half-weight auxiliary CosFace losses using normalized slices of the same classifier.
The global slice sees all labels. The specialist competes against siblings only.
Kimi and Qwen contribute zero specialist loss. Inference uses the full vector and
nearest training centroids without requiring the family label.

Macro-F1 selected epoch 4 of 9. The comparison uses the historical
Experiment 8 single-kernel baseline at epoch 4. One seed cannot establish a reliable small difference.

| Metric | Baseline | 10D | Change (pp) |
| --- | ---: | ---: | ---: |
| balanced_acc | 47.67% | 47.36% | -0.31 |
| macro_f1 | 45.84% | 45.43% | -0.40 |
| top1_acc | 50.04% | 49.67% | -0.38 |
| lab6_acc | 82.61% | 82.17% | -0.44 |
| within_fam_acc | 58.77% | 58.72% | -0.05 |
| within_claude_acc | 65.84% | 65.64% | -0.20 |
| within_gemini_acc | 59.84% | 59.57% | -0.27 |
| within_glm_acc | 55.31% | 56.66% | +1.35 |
| within_gpt_acc | 52.14% | 51.95% | -0.19 |
| Official balanced accuracy | 48.41% | 48.95% | +0.54 |

Median of three timed validation passes after warm-up with a 262,144-token cap.
Peaks measure PyTorch allocated memory. The L4 logged a recoverable allocation warning.

| Model | Passages/s | Inference peak MiB | Run peak MiB |
| --- | ---: | ---: | ---: |
| Baseline | 15,756 | 5,340 | 5,483 |
| 10D | 15,661 | 5,340 | 5,483 |

[Metrics and epoch history](../../plots/experiment_10/results.json)

To reproduce on hosted Colab L4 or T4, verify the training commit above and run from the repository root.

```sh
python scripts/training_csv.py restore
python experiments/experiment_10/train.py
```

## Kaggle submission

Private [notebook version 2](https://www.kaggle.com/code/meherdeepak2005/namethatllm-exp10d-global-specialist?version=2)
produced submission `60079342` with a public score of **0.464**. The FP16 export reproduced official validation
balanced accuracy of 48.95% and macro-F1 of 46.55% to two decimal places.
The original epoch 4 checkpoint has SHA-256
`2e2f5a320d3d06a3d7225b4936814c304c18aef61b9a3c5f2125db15d43759f6`.
Weights are excluded from Git.

```sh
python kaggle_submission/export_exp6_rope_dwk3_eca.py --checkpoint models/experiment_10/epoch4.pt --dataset-dir kaggle_submission/exp10d_dataset --kernels-dir kaggle_submission/exp10d_kernels --dataset-slug meherdeepak2005/namethatllm-exp10d-weights --kernel-slug namethatllm-exp10d-global-specialist
```
