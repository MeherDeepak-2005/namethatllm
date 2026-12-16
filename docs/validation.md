# Public leaderboard validation audit

The [competition](https://www.kaggle.com/competitions/name-that-llm/overview/abstract) scores mean recall across 18 models. Use the same predictions as inference. Never assign one prediction per model by force. Test prompt membership and author distribution are unknown.

## Reproduce the audit

Run from the repository root in the ml environment. The local bundles, original seed-42 cache and aggregated CSV are required.

```sh
python scripts/replay_validation.py
python scripts/replay_early.py
python scripts/replay_qwen.py
python scripts/validation_audit.py
python scripts/official_folds.py --build 0 1 2 3 4
```

For a new model trained on the same historical split, export a CSV with id and prediction (model name) for each of the 68,605 validation rows. Run the following with a fresh name. The command checks IDs, aligns the rows and refuses to overwrite an existing prediction file.

```sh
python scripts/validation_audit.py --predictions new.csv --name candidate_01
```

The original split has 539 official rows and 68,066 external rows. No normalized exact response duplicates crossed train and validation. Semantic duplicates and differently named prompts can still cross. The four Experiment 2 checkpoints trained on all official rows, so their scores use external rows only. Experiments 2 and 3 use reconstructed mean-token centroids. Experiments 4–6 use exported scoring weights with local FP32 arithmetic. Small changes from device precision, pooling order or export can flip borderline predictions.

Historical public scores in [lb_history.csv](../scripts/lb_history.csv) come from the [Experiment 5 records](../experiments/experiment_5/README.md) and [Experiment 6 notes](experiments.md). No live score lookup succeeded. Fill in missing values only after matching the actual submission. Missing public scores are excluded. The LDAM estimate of about 0.45 is deliberately excluded.

## Read the results

[Scores](../plots/lb_validation/scores.csv) separates training report values from fresh predictions. [Correlation](../plots/lb_validation/correlation.csv) reports Pearson, Spearman rank correlation and mean absolute score error. All comparisons are retrospective. Variants sharing a checkpoint are dependent.

- **full** uses the original holdout. **official** uses the 30 held-out official prompts.
- **panel** keeps 7,731 responses across 218 prompts with all 18 models. **equal_panel** averages repeated responses within each prompt and model so each pair contributes equally.
- **matched** starts with equal panels and iteratively matches eight topic clusters, newline frequency, per-model length bins and model frequencies. Updates are clipped. Topic clusters come from TF-IDF on pooled responses because the original prompt texts are unavailable. Official training responses supply the target distribution, which may differ from the hidden test.
- **source** downweights large model/source/generation-route groups by inverse square root of their size, divides repeated prompt-model weights by multiplicity and matches model-specific official word-count histograms. Bin edges use official word-count quantiles.
- [Paired intervals](../plots/lb_validation/paired.csv) compare equal-panel scores with the original RoPE + ECA submission. The 95% intervals resample 218 whole prompts 5,000 times. They cover local prompt variation only.
- [Forward estimates](../plots/lb_validation/forward.csv) apply the mean public-minus-local difference from Experiments 4–5 with full validation at least 0.45 to Experiment 6. This simple adjustment failed to generalize. The baseline and variants were already known during method design.

For the nine Experiment 5–6 pairs, use source as a ranking diagnostic and panel as a score check. Source raised Spearman from 0.310 to 0.510. Panel cut mean absolute error from 0.02413 to 0.00764 but ranked models poorly. Only two panel scores were within 0.002. None of the six methods ranked the three confirmed Experiment 6 submissions correctly. Freeze the methods before comparing new submissions. Do not treat a 0.002 gain as conclusive.

## Five-fold official evaluation

[Fold assignments](../plots/lb_validation/folds.csv) distribute official prompts by topic cluster and mean length. Each fold holds out 30 whole prompts. The 68,066 external development rows drive early stopping by balanced accuracy. External groups flagged near official prompts or containing normalized official duplicates are excluded. Each run trains on the other 120 official prompts and eligible external training rows. This changes the training population relative to historical runs.

The caches are in models/experiment_6_oof/fold0 through fold4. The following command trains five new models and pools predictions before averaging class recall. Existing single-split checkpoints cannot supply unseen predictions for the remaining official prompts.

```sh
python scripts/official_folds.py --train --combine
```

The five caches were built and checked. A reduced CPU smoke test exercised training and prediction export. Full fold training has not been run. The historical correlations above do not measure five-fold performance.
