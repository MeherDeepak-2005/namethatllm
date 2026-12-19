# Experiment 11B — Frozen random embeddings

On hosted Colab L4, commit `cd918e21131837a334caac1b42be597300b1fa5f`
trained a six-layer, eight-head, 512-wide bidirectional Transformer with a 2,048-wide
feedforward block and a CosFace head. The Transformer has 19,703,040 parameters.
The Qwen tokenizer was fixed. Seed 42 initialized a random 768-channel lookup.
Both the selected and final active embedding rows matched initialization exactly.
The model uses interleaved RoPE on the inputs and masked mean pooling.
Training used BF16, a 1,024-passage batch and 32,768-token microbatch limit.

The prompt split contained 296,947 training and 68,605 validation passages.
Epoch 10 led on both macro-F1 and balanced accuracy. Validation informed selection.
Official validation is a 539-passage subset. No Kaggle submission was made.

| Validation metric | 11B | Historical 10D |
| --- | ---: | ---: |
| Balanced accuracy | 36.46% | 47.36% |
| Macro-F1 | 37.29% | 45.43% |
| Top-1 | 38.28% | 49.67% |
| Within-family accuracy | 47.14% | 58.72% |
| Official balanced accuracy | 38.61% | 48.95% |

The encoder, lookup training, supervision and optimization settings changed together.
These results cannot isolate the effect of freezing. The final epoch still improved.

The original padded run was interrupted during epoch 2 to enable snapshots.
Its first epoch took 571.1 seconds including evaluation. The restart packed valid tokens
for variable-length Flash Attention and disabled attention-weight dropout while retaining
0.1 feedforward and residual dropout. Its first epoch took 390.8 seconds.
All ten completed epochs wrote separate training snapshots on Colab.

The restarted run used 3,922 seconds for the epoch loop. Median inference throughput
was 3,190 passages/s after warm-up on L4, batch 2,048, token cap 131,072.
PyTorch reported 3,794 MiB peak allocated inference memory and 4,900 MiB peak
allocated across the run before the benchmark. These exclude allocator reserves.
An allocation warning recovered. The historical 10D benchmark used a higher
262,144-token cap, so the throughput comparison is approximate.

[Metrics and history](../../plots/experiment_11/results.json)

To reproduce on hosted Colab L4 with PyTorch 2.14.1 and CUDA 13.0, check out the
training commit and run from the repository root.

```sh
python scripts/training_csv.py restore
python experiments/experiment_11/frozen.py
```
