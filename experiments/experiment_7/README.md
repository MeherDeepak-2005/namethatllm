# 7A · Training volume and unseen-prompt recall

The [Experiment 6 report](../../plots/experiment_6/experiment_6_rope_report.md)
gives 47.67% balanced accuracy for RoPE + ECA at epoch 4. This is a historical
reference. Rerun the full arm for each training seed to make paired comparisons.

## Split audit

The cached prompt-group split (seed 42, fraction 0.2) reports zero shared
prompt IDs. Validation stays at 68,605 passages from 12,579 prompts.
Shuffle training prompt groups once per draw and take the prefix closest to
each target passage count. All 18 classes occur in every subset.

| Target | Passages across draws | Distinct prompts |
|---|---:|---:|
| 12.5% | 37,117–37,119 | 6,718–6,890 |
| 25% | 74,239–74,247 | 13,453–13,890 |
| 50% | 148,469–148,473 | 24,581–27,026 |
| 75% | 222,712–222,719 | 37,867–40,337 |
| 100% | 296,947 | 51,264 |

In draw 101, validation token types absent from training decline from 6,343
to 3,777, 2,018, 1,339 and 947. This measures vocabulary coverage only.

## Run from the repository root

Use the Experiment 6 Python environment. The first command regenerates audit.json.
The loop trains 39 models and saves a checkpoint for each. Use a GPU for training.

```sh
python experiments/experiment_7/volume.py
for seed in 42 43 44; do
  for draw in 101 102 103; do
    for level in 125 250 500 750; do
      python experiments/experiment_7/volume.py --train "$level" --draw "$draw" --seed "$seed" || exit 1
    done
  done
  python experiments/experiment_7/volume.py --train 1000 --seed "$seed" || exit 1
done
python experiments/experiment_7/compare.py > paired.csv
```

One evaluation interval samples 296,947 passages by concatenating independent
shuffles of the subset and truncating the last shuffle. Each interval has
145 optimizer updates at batch size 2,048. Smaller arms repeat passages more
often. Use exact subset centroids and the Experiment 6 validation macro-F1
selection rule (minimum improvement 0.0001, patience 5, maximum 40 intervals).
Report mean recall across 18 classes at that checkpoint and at shared steps.
Validation informs selection, so selected scores are not independent test estimates.

The comparison script emits adjacent increases in percentage points for each
available pair. Compare the first five intervals across all runs. Later steps
may omit early-stopped runs. Average over draws within each seed before
summarizing across seeds, since each full arm is shared across three draws.
