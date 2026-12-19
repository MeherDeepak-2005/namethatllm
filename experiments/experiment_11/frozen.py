"""Experiment 11B. Frozen random lookup with a bidirectional Transformer."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment_10"))
from train import base, benchmark


class Transformer(nn.Module):
    eca = None

    def __init__(self, embed_dim, eca_mode, eca_kernel_size):
        super().__init__()
        self.project = nn.Linear(embed_dim, 512)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(512, 8, 2048, dropout=0.1, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(6)
        )
        self.output = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, embed_dim))

    def forward(self, x, mask, lengths):
        from torch.nn.attention.varlen import varlen_attn
        # Gather valid tokens once. Cumulative offsets isolate each passage.
        valid = mask[:, 0].bool()
        offsets = F.pad(valid.sum(1).cumsum(0, dtype=torch.int32), (1, 0))
        h = self.project(x.transpose(1, 2)[valid])
        limit = x.shape[-1]
        for layer in self.layers:
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(h), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = qkv.view(-1, 3, 8, 64).unbind(1)
            context = varlen_attn(q, k, v, offsets, offsets, limit, limit)
            h = h + layer.dropout1(attn.out_proj(context.reshape(-1, 512)))
            ff = layer.dropout(F.gelu(layer.linear1(layer.norm2(h))))
            h = h + layer.dropout2(layer.linear2(ff))
        output = self.output(h)
        padded = output.new_zeros((*valid.shape, output.shape[-1]))
        padded[valid] = output
        return padded.transpose(1, 2)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return dict(architecture="transformer", layers=6, heads=8, width=512,
                    feedforward=2048, dropout=0.1, eca_kernel_size=None,
                    packed_attention=True, attention_dropout=0.0, frozen_random_embedding=True, eca_num_parameters=0,
                    num_parameters=self.num_parameters())


def main():
    assert Path("/content").is_dir() and "L4" in torch.cuda.get_device_name()
    torch.backends.mha.set_fastpath_enabled(False)
    args = base.parse_args()
    args.variants = ["dw_k3_no_eca"]
    args.seed, args.dtype = 42, "bf16"
    args.epochs, args.patience = 10, 3
    args.batch_size, args.grad_clip = 1024, 1.0
    args.max_tokens_per_microbatch = 32768
    args.eval_batch_size, args.eval_max_tokens = 2048, 131072
    args.skip_existing = False
    args.skip_linear_probe = args.exact_epoch_centroids = True
    args.out_dir = args.out_dir.parent / "experiment_11"
    args.out_plots_dir = args.out_plots_dir.parent / "experiment_11"
    for path in (args.out_dir, args.out_plots_dir):
        path.mkdir(parents=True, exist_ok=True)
    cfg = replace(base.resolve_plan(args)[0], variant_id="frozen_random_6x512",
                  conv_config="transformer", conv_lr=0.0003, lr=0.001,
                  layer_desc="Frozen random -> RoPE -> Transformer x6 -> masked mean")
    cache = base.load_or_build_passage_cache("prompt_group", 0.2, 42, use_cache=True)
    split = cache["split_stats"]
    assert (split["train_rows"], split["val_rows"], split["prompt_overlap"]) == (296947, 68605, 0)
    dev = base.preload_device_csrs(cache, torch.device("cuda"))
    record = base.run_rope_experiment(
        cfg, args, cache, dev_csrs=dev, benchmark=benchmark, experiment="experiment_11",
        block_factory=Transformer, freeze_embedding=True, save_each_epoch=True)
    record["source_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    record["frozen_lookup_verified"] = True
    (args.out_plots_dir / "results.json").write_text(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
