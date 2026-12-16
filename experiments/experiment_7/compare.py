"""Emit paired percentage-point differences from completed volume jobs."""
import csv
import json
import sys
from itertools import pairwise
from volume import HERE, DRAWS, SEEDS, LEVELS

root = HERE.parents[1] / "plots" / "experiment_7"
writer = csv.writer(sys.stdout)
writer.writerow(["draw", "seed", "from_permille", "to_permille", "step", "delta_pp"])
for seed in SEEDS:
    for draw in DRAWS:
        runs = {}
        for level in LEVELS:
            path = root / f"v{level}_d{draw if level != 1000 else 0}_s{seed}" / "recall.json"
            if path.exists():
                runs[level] = json.loads(path.read_text())
        for lo, hi in pairwise(LEVELS):
            if lo not in runs or hi not in runs:
                continue
            a, b = runs[lo], runs[hi]
            keys = [draw, seed, lo, hi]
            writer.writerow([*keys, "selected", 100 * (b["selected"] - a["selected"])])
            for step in sorted(a["recall"].keys() & b["recall"].keys(), key=int):
                writer.writerow([*keys, step, 100 * (b["recall"][step] - a["recall"][step])])
