"""Run from repo root on Colab after scripts/training_csv.py restore."""
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment_6"))
import experiment_6_optimized as base


@torch.inference_mode()
def measure(record, cache, dev, width):
    ck = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
    w = ck["state_dict"]["weight"][cache["active_token_ids"]].cuda()
    block = base.RoPEResidualConv1DBlock(width, "inside_residual", 5)
    block.load_state_dict(ck["conv1d_state_dict"])
    rope = base.RotaryPositionalEmbedding1D(dim=width, base=10000,
                                            layout="interleaved", fp32_math=True)
    encoder = base.RoPEConvSequenceEncoder(rope, block).cuda().eval()
    centers = ck["train_centroids"].cuda().T.contiguous()
    rates = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        z, _ = base.encode_split_rope(w, encoder, cache["val_csr"], 2048,
                                      torch.bfloat16, 65536, dev_csr=dev["val"],
                                      return_on_device=True)
        (z @ centers).argmax(1)
        torch.cuda.synchronize()
        if i:
            rates.append(len(z) / (time.perf_counter() - start))
        del z
    peak = torch.cuda.max_memory_allocated() / 2**30
    # Restrict to observed training rows. Exclude untouched validation-only IDs.
    rows = torch.unique(cache["train_csr"]["flat_ids"].long()).cuda()
    x = w[rows].double()
    singular = torch.linalg.eigvalsh(x.T @ x).clamp_min(0).sqrt()
    p = singular / singular.sum()
    rank = (-torch.special.xlogy(p, p).sum()).exp().item()
    return dict(passages_s=statistics.median(rates), rates=rates,
                inference_peak_GiB=peak, effective_rank=rank, rank_fraction=rank/width)


def main():
    assert Path("/content").is_dir() and "L4" in torch.cuda.get_device_name()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    args = base.parse_args()
    args.variants = ["dw_k3_eca_in"]
    args.eca_kernel_size = 5
    args.seed, args.dtype = 42, "bf16"
    args.lr = args.conv_lr = args.eca_lr = .01
    args.batch_size, args.epochs, args.patience = 2048, 40, 5
    args.skip_existing = False
    args.skip_linear_probe = args.exact_epoch_centroids = True
    args.eval_max_tokens = 65536
    cache = base.load_or_build_passage_cache("prompt_group", .2, 42, True)
    dev = base.preload_device_csrs(cache, torch.device("cuda"))
    widths = (768, 1536, 256, 512, 3072)
    start = int(os.environ.get("START_WIDTH", widths[0]))
    for width in widths[widths.index(start):]:
        base.EMBED_DIM = width
        args.max_tokens_per_microbatch = min(131072, 100663296 // width)
        args.out_dir = Path("models/experiment_14") / str(width)
        args.out_plots_dir = Path("plots/experiment_14") / str(width)
        for folder in (args.out_dir, args.out_plots_dir):
            folder.mkdir(parents=True, exist_ok=True)
        cfg = base.resolve_plan(args)[0]
        print("WIDTH", width, sha, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        record = base.run_rope_experiment(cfg, args, cache, dev_csrs=dev)
        record.update(width=width, sha=sha, run_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        record.update(measure(record, cache, dev, width))
        (args.out_plots_dir / "results.json").write_text(json.dumps(record, default=str))
        print("RESULT", width, record["best_epoch"], record["eval_centroid_val"]["macro_f1"],
              record["passages_s"], record["inference_peak_GiB"], record["effective_rank"], flush=True)


if __name__ == "__main__":
    main()
