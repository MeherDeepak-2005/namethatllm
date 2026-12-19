# Repository instructions for AI agents

## Training

When the user asks to train or fine-tune a model, run training only on a Google Colab hosted runtime. If Colab is unavailable, report the blocker and do not start training locally.

Prefer GitHub for transferring training code to Colab. Before starting a run, push any required code and configuration changes to the project's GitHub repository, then clone or fetch from GitHub in Colab. Check out and verify the intended commit SHA before training. Leave the running checkout unchanged until the run finishes. Exclude unrelated edits, secrets, datasets, and model checkpoints from these pushes.

## Local work

Use the Conda environment `ml` throughout this repository. Activate it in each new local shell before running project commands, including scripts, tests, and dependency installation. Shell activation may not persist between tool calls.

In Bash or Zsh, run this in the same shell as the command and proceed only if it succeeds.

```sh
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate ml && test "$CONDA_DEFAULT_ENV" = ml
```

Use `python -m pip` for pip operations and the `ml` interpreter for local notebooks. If activation fails, stop and report the problem. Keep project Python commands in ml. The Colab CLI exception below applies only to runtime management.

After activating `ml`, use `gh` for GitHub. For Google Colab, run the CLI from Conda `base` with `conda run -n base --no-capture-output colab ...`. This leaves the project shell in `ml`. If the CLI is absent from `base`, check for an existing `colab` in `ml` and use it if available. If neither environment has the CLI, report the blocker. Keep all local project scripts, tests, and notebooks in `ml`.

When the user requests a Kaggle submission, activate `ml` and use `kaggle competitions submit` with the existing Kaggle CLI login.

## Architecture rationale

The baseline architecture is deliberately small so experiments run quickly and we can tell which individual changes improve performance.

In every future experiment, benchmark and record inference throughput (passages per second) and peak GPU memory usage (VRAM) for every architecture. Use comparable conditions so we can assess performance gains alongside speed and memory costs and keep iteration fast.
