"""10D: packed 512 + 256 embedding channels with tied CosFace head slices."""
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment_6"))
import experiment_6_optimized as base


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


def objective(models, device):
    families = [m.split("-")[0] for m in models]
    same = torch.tensor([[a == b for b in families] for a in families], device=device)
    assert sorted(same.sum(1).tolist()) == [1, 1, 2, 2] + [4]*4 + [5]*10

    def loss(z, y, head, scale, margin):
        joint = base.compute_cosface_loss(z, y, head, scale, margin)
        target = F.one_hot(y, len(models)).float()

        def logits(channels):
            features = F.normalize(z[:, channels].float())
            weights = F.normalize(head.weight[:, channels].float())
            return scale * (features @ weights.T - margin * target)

        global_loss = F.cross_entropy(logits(slice(512)), y)
        # Singleton families have a single valid logit, hence zero auxiliary loss.
        siblings = logits(slice(512, None)).masked_fill(~same[y], -torch.inf)
        return joint + 0.5 * global_loss + 0.5 * F.cross_entropy(siblings, y)

    return loss


def main():
    import subprocess
    if not Path("/content").is_dir() or not any(
        gpu in torch.cuda.get_device_name() for gpu in ("L4", "T4")
    ):
        raise RuntimeError("Use hosted Colab L4 or T4")
    args = base.parse_args()
    args.variants = ["dw_k3_eca_in"]
    args.seed = 42
    args.skip_existing = False
    args.dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    args.skip_linear_probe = args.exact_epoch_centroids = True
    args.eval_max_tokens = 262144
    args.out_dir = args.out_dir.parent / "experiment_10"
    args.out_plots_dir = args.out_plots_dir.parent / "experiment_10"
    for path in (args.out_dir, args.out_plots_dir):
        path.mkdir(parents=True, exist_ok=True)
    cfg = replace(base.resolve_plan(args)[0], variant_id="global512_specialist256")
    assert cfg.rope_layout == "interleaved"
    cache = base.load_or_build_passage_cache("prompt_group", 0.2, 42, use_cache=True)
    split = cache["split_stats"]
    assert (split["train_rows"], split["val_rows"], split["prompt_overlap"]) == (296947, 68605, 0)
    dev = base.preload_device_csrs(cache, torch.device("cuda"))
    record = base.run_rope_experiment(
        cfg, args, cache, dev_csrs=dev, benchmark=benchmark, experiment="experiment_10",
        loss_fn=objective(cache["models"], "cuda"))
    record["source_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (args.out_plots_dir / "results.json").write_text(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
