"""Experiment 12. Frozen Experiment 6 lookup with a bidirectional Transformer."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment_10"))
from train import base, benchmark


LOOKUP_SHA = "532a029ee341f0fbf6f9d6bf98845ab52c0a4ed5ccd6f9f6d57fab13857a2d3d"


def load_lookup():
    path = Path("/content/lookup.f32")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != LOOKUP_SHA:
            raise ValueError("Experiment 6 embedding checksum mismatch")
    print("Verified Experiment 6 epoch 4 lookup", LOOKUP_SHA, flush=True)
    return torch.from_file(str(path), size=151665 * 768).reshape(151665, 768)


class Transformer(nn.Module):
    eca = None

    def __init__(self, embed_dim, eca_mode, eca_kernel_size):
        super().__init__()
        self.project = nn.Linear(embed_dim, 768)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(768, 12, 3072, dropout=0.1, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(12)
        )
        self.output = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, embed_dim))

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
            q, k, v = qkv.view(-1, 3, 12, 64).unbind(1)
            context = varlen_attn(q, k, v, offsets, offsets, limit, limit)
            h = h + layer.dropout1(attn.out_proj(context.reshape(-1, 768)))
            ff = layer.dropout(F.gelu(layer.linear1(layer.norm2(h))))
            h = h + layer.dropout2(layer.linear2(ff))
        output = self.output(h)
        padded = output.new_zeros((*valid.shape, output.shape[-1]))
        padded[valid] = output
        return x * mask + 0.1 * padded.transpose(1, 2)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def config_dict(self):
        return dict(architecture="transformer", layers=12, heads=12, width=768,
                    feedforward=3072, dropout=0.1, eca_kernel_size=None,
                    packed_attention=True, attention_dropout=0.0, frozen_lookup_sha=LOOKUP_SHA, residual_scale=0.1, eca_num_parameters=0,
                    num_parameters=self.num_parameters())


def main():
    assert Path("/content").is_dir() and "L4" in torch.cuda.get_device_name()
    torch.backends.mha.set_fastpath_enabled(False)
    args = base.parse_args()
    args.variants = ["dw_k3_no_eca"]
    args.seed, args.dtype = 42, "bf16"
    args.epochs, args.patience = 6, 2
    args.batch_size, args.grad_clip = 1024, 1.0
    args.max_tokens_per_microbatch = 12288
    args.eval_batch_size, args.eval_max_tokens = 2048, 131072
    args.skip_existing = False
    args.skip_linear_probe = args.exact_epoch_centroids = True
    args.out_dir = args.out_dir.parent / "experiment_12"
    args.out_plots_dir = args.out_plots_dir.parent / "experiment_12"
    for path in (args.out_dir, args.out_plots_dir):
        path.mkdir(parents=True, exist_ok=True)
    cfg = replace(base.resolve_plan(args)[0], variant_id="frozen_exp6_12x768",
                  conv_config="transformer", conv_lr=0.0001, lr=0.001,
                  layer_desc="Frozen Exp6 -> RoPE -> residual Transformer x12 -> masked mean")
    lookup = load_lookup()
    cache = base.load_or_build_passage_cache("prompt_group", 0.2, 42, use_cache=True)
    assert cache["vocab_size"] == lookup.shape[0]
    split = cache["split_stats"]
    assert (split["train_rows"], split["val_rows"], split["prompt_overlap"]) == (296947, 68605, 0)
    dev = base.preload_device_csrs(cache, torch.device("cuda"))
    record = base.run_rope_experiment(
        cfg, args, cache, dev_csrs=dev, benchmark=benchmark, experiment="experiment_12",
        block_factory=Transformer, freeze_embedding=True, initial_embedding=lookup, save_each_epoch=True)
    record["lookup_sha256"] = LOOKUP_SHA
    record["source_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    record["frozen_lookup_verified"] = True
    (args.out_plots_dir / "results.json").write_text(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
