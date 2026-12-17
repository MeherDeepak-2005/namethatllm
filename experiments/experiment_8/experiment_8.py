"""Run once per arm on hosted Colab with --arm inception or --arm baseline."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment_6"))
import experiment_6_optimized as base


class InceptionConv(nn.Module):
    kernels = (3, 5, 7, 9)

    def __init__(self, dim):
        super().__init__()
        if dim % 4:
            raise ValueError("Embedding width must be divisible by four")
        # Each filter sees four channels. All branches cover the entire input.
        self.branches = nn.ModuleList(
            nn.Conv1d(dim, dim // 4, k, padding=k // 2, groups=dim // 4)
            for k in self.kernels
        )

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class InceptionBlock(base.RoPEResidualConv1DBlock):
    def __init__(self, embed_dim, **kwargs):
        super().__init__(embed_dim, **kwargs)
        self.conv_type = "inception"
        self.conv = InceptionConv(embed_dim)

    def forward_bld(self, x, mask, lengths=None):
        return self.forward(x.transpose(1, 2), mask.transpose(1, 2), lengths).transpose(1, 2)

    def config_dict(self):
        return dict(super().config_dict(), kernels=self.conv.kernels, groups=self.embed_dim // 4)


@torch.inference_mode()
def benchmark(weight, encoder, csr, batch, dtype, limit, device_csr, centers, head, z, labels):
    w = F.normalize(head.float().cpu())
    pred = (z @ w.T).argmax(1)
    stats = dict(gpu=torch.cuda.get_device_name(), batch=batch, token_limit=limit,
                 run_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                 head_macro_f1=f1_score(labels, pred, average="macro"),
                 agreement=(pred == (z @ centers.T).argmax(1)).float().mean().item(),
                 cosine=(w * centers).sum(1).mean().item())
    u = centers.to(weight.device)
    rates = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        torch.cuda.synchronize()
        start = time.perf_counter()
        encoded, _ = base.encode_split_rope(
            weight, encoder, csr, batch, dtype, limit, dev_csr=device_csr, return_on_device=True)
        (encoded @ u.T).argmax(1)
        torch.cuda.synchronize()
        if i:
            rates.append(len(labels) / (time.perf_counter() - start))
        del encoded
    stats.update(passages_per_second=statistics.median(rates), rates=rates,
                 inference_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    print(stats, flush=True)
    return {"benchmark": stats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["inception", "baseline"], required=True)
    arm = parser.parse_args().arm
    sys.argv[1:] = []
    args = base.parse_args()
    args.variants = ["dw_k3_eca_in"]
    args.seed = 42
    args.skip_existing = True
    args.skip_linear_probe = args.exact_epoch_centroids = True
    args.out_dir = args.out_dir.parent / "experiment_8" / arm
    args.out_plots_dir = args.out_plots_dir.parent / "experiment_8" / arm
    for path in (args.out_dir, args.out_plots_dir):
        path.mkdir(parents=True, exist_ok=True)
    cfg = base.resolve_plan(args)[0]
    factory = base.RoPEResidualConv1DBlock
    if arm == "inception":
        factory = InceptionBlock
        cfg = replace(cfg, variant_id="inception_eca_in", conv_config="inception",
                      layer_desc=cfg.layer_desc.replace("dw_k3", "inception"))
    cache = base.load_or_build_passage_cache("prompt_group", 0.2, 42, use_cache=True)
    split = cache["split_stats"]
    assert (split["train_rows"], split["val_rows"], split["prompt_overlap"]) == (296947, 68605, 0)
    dev = base.preload_device_csrs(cache, torch.device("cuda"))
    record = base.run_rope_experiment(cfg, args, cache, dev_csrs=dev, block_factory=factory,
                                      benchmark=benchmark, experiment="experiment_8")
    (args.out_plots_dir / "results.json").write_text(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
