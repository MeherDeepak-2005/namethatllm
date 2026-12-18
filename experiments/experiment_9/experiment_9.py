"""Bidirectional Transformer using the experiment 8 scoring protocol."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment_8"))
from experiment_8 import base, benchmark


class Transformer(nn.Module):
    # The shared trainer expects these fields on each replacement block.
    eca = None

    def __init__(self, embed_dim, eca_mode, eca_kernel_size):
        super().__init__()
        self.project = nn.Linear(embed_dim, 192)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(192, 3, 768, dropout=0.1,
                                       activation="gelu", batch_first=True,
                                       norm_first=True)
            for _ in range(3)
        ])
        self.output = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, embed_dim))

    def forward(self, x, mask, lengths):
        padding = ~mask[:, 0].bool()
        hidden = self.project(x.transpose(1, 2))
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=padding)
        return self.output(hidden).transpose(1, 2) * mask

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return dict(architecture="transformer", layers=3, heads=3, width=192,
                    feedforward=768, dropout=0.1, eca_kernel_size=None,
                    eca_num_parameters=0, num_parameters=self.num_parameters())


def main():
    args = base.parse_args()
    args.variants = ["dw_k3_no_eca"]
    args.max_tokens_per_microbatch = 65536
    args.eval_max_tokens = 262144
    args.seed = 42
    args.skip_existing = True
    args.skip_linear_probe = args.exact_epoch_centroids = True
    args.out_dir = args.out_dir.parent / "experiment_9"
    args.out_plots_dir = args.out_plots_dir.parent / "experiment_9"
    for path in (args.out_dir, args.out_plots_dir):
        path.mkdir(parents=True, exist_ok=True)
    cfg = replace(base.resolve_plan(args)[0], variant_id="transformer",
                  conv_config="transformer", conv_lr=0.0003,
                  layer_desc="RoPE -> Transformer x3 -> masked mean")
    cache = base.load_or_build_passage_cache("prompt_group", 0.2, 42, use_cache=True)
    split = cache["split_stats"]
    assert (split["train_rows"], split["val_rows"], split["prompt_overlap"]) == (296947, 68605, 0)
    dev = base.preload_device_csrs(cache, torch.device("cuda"))
    record = base.run_rope_experiment(cfg, args, cache, dev_csrs=dev,
                                      block_factory=Transformer, benchmark=benchmark,
                                      experiment="experiment_9")
    (args.out_plots_dir / "results.json").write_text(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
