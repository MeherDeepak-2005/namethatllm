"""Audit nested subsets or run one paired Experiment 7A training job."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment_6"))
import experiment_6_optimized as exp6

LEVELS = (125, 250, 500, 750, 1000)  # per thousand
DRAWS = (101, 102, 103)
SEEDS = (42, 43, 44)


def subsets(groups, draw):
    sizes = np.bincount(groups)
    order = np.random.default_rng(draw).permutation(len(sizes))
    totals = sizes[order].cumsum()
    for level in LEVELS:
        k = int(np.abs(totals - len(groups) * level / 1000).argmin()) + 1
        yield level, np.flatnonzero(np.isin(groups, order[:k]))


def restrict(cache, rows):
    src = cache["train_csr"]
    offsets = src["offsets"].numpy()
    keep = np.zeros(len(offsets) - 1, dtype=bool)
    keep[rows] = True
    lengths = np.diff(offsets)
    flat = src["flat_ids"].numpy()[np.repeat(keep, lengths)]
    csr = dict(flat_ids=torch.from_numpy(flat),
               offsets=src["offsets"].new_tensor(np.r_[0, lengths[rows].cumsum()]),
               labels=src["labels"][rows], prompt_gids=src["prompt_gids"][rows])
    counts = np.bincount(csr["labels"].numpy(), minlength=18)
    assert counts.min() > 0 and csr["offsets"][-1] == len(flat)
    seen = np.bincount(flat, minlength=len(cache["active_token_ids"])) > 0
    val = cache["val_csr"]["flat_ids"].numpy()
    stats = dict(cache["split_stats"], train_rows=len(rows),
                 train_unique_prompts=len(np.unique(csr["prompt_gids"])),
                 per_model_train_rows=dict(zip(cache["models"], counts.tolist())),
                 train_unique_tokens=int(seen.sum()),
                 val_unseen_tokens=int((~seen[np.unique(val)]).sum()))
    return dict(cache, train_csr=csr, split_stats=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, choices=LEVELS, help="volume in thousandths")
    parser.add_argument("--draw", type=int, choices=DRAWS, default=101)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    opts = parser.parse_args()
    sys.argv[1:] = []
    args = exp6.parse_args()
    cache = exp6.load_or_build_passage_cache("prompt_group", 0.2, 42, use_cache=True)
    stats = cache["split_stats"]
    assert (stats["train_rows"], stats["val_rows"], stats["prompt_overlap"]) == (296947, 68605, 0)
    groups = cache["train_csr"]["prompt_gids"].numpy()
    labels = cache["train_csr"]["labels"].numpy()
    audit = []
    for draw in DRAWS:
        previous = np.array([], dtype=int)
        for level, rows in subsets(groups, draw):
            assert np.isin(previous, rows).all() and len(rows) > len(previous)
            previous = rows
            counts = np.bincount(labels[rows], minlength=18)
            assert len(counts) == 18 and counts.min() > 0
            audit.append(dict(draw=draw, level=level, rows=len(rows),
                              prompts=len(np.unique(groups[rows])), smallest_class=int(counts.min())))
            if (draw, level) == (opts.draw, opts.train):
                selected = rows
        assert len(previous) == len(groups)
    if opts.train is None:
        (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        for row in audit:
            print(*row.values())
        return

    args.variants = ["dw_k3_eca_in"]
    args.seed = opts.seed
    args.skip_existing = not args.force
    args.skip_linear_probe = args.exact_epoch_centroids = True
    name = f"v{opts.train}_d{opts.draw if opts.train != 1000 else 0}_s{opts.seed}"
    args.out_dir = args.out_dir.parent / "experiment_7" / name
    args.out_plots_dir = args.out_plots_dir.parent / "experiment_7" / name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_plots_dir.mkdir(parents=True, exist_ok=True)
    small = restrict(cache, selected)
    device = exp6.resolve_device(args.device, uses_conv=True)
    dev = exp6.preload_device_csrs(small, device) if device.type == "cuda" and not args.no_preload_gpu else None
    record = exp6.run_rope_experiment(exp6.resolve_plan(args)[0], args, small,
                                      dev_csrs=dev, samples_per_epoch=len(groups))
    steps, remainder = divmod(record["total_steps"], record["epochs_ran"])
    assert remainder == 0
    result = dict(selected=record["eval_centroid_val"]["balanced_acc"],
                  best_epoch=record["best_epoch"], steps_per_epoch=steps,
                  recall={h["epoch"] * steps: h["val_passage_balanced_acc"] for h in record["history"]})
    (args.out_plots_dir / "recall.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
