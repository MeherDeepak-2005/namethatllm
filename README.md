# Name That LLM

Kaggle experiments for identifying the language model behind a passage.

## Start from a clone

Run these commands from the project root with Python 3.11 or newer.

```sh
python3 scripts/training_csv.py restore
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/analysis.py
python experiments/experiment_3/experiment_3.py --help
```

Restore uses only the standard library. It verifies all nine parts and the
combined SHA-256 before writing the 365,552-row `aggregated_train.csv`
expected by training and export scripts. It preserves a differing local file.
After pulling changed parts, move your old CSV aside before restoring.

## Project guide

- [Experiments](experiments/) contains one folder per experiment. Experiment 4
  retains its earlier implementation as `legacy.py`.
- [Experiment notes](docs/experiments.md) and [similarity ideas](docs/walkthrough.md)
  accompany the [plots and evaluation reports](plots/).
- [Scripts](scripts/) covers analysis, Hugging Face overlap audits, aggregation,
  CSV management and checkpoint visualization.
- [Kaggle submission](kaggle_submission/) holds exporters, metadata and notebooks.
  Checkpoints in `models/`, exported weights and Colab archives stay local.

## Updating training data

Each CSV in [data/aggregated_train](data/aggregated_train/) has its own header.
Use the order in the manifest. To rebuild from raw sources, supply the external
files referenced by `scripts/build_aggregated_train.py` under `data/external/`
and run that script from the root. Those raw downloads are excluded from Git.

After updating the combined file, run `python3 scripts/training_csv.py split`
and commit the parts and manifest together. GitHub Actions checks Python
syntax and CSV integrity on pushes and pull requests. Keep this repository
private pending review of competition and external dataset redistribution terms.

[Local validation and public leaderboard audit](docs/validation.md)
