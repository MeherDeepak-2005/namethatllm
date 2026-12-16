"""Experiment #5 Extension: Pretrained Qwen4-35B-A3B Tokenizer + Embedding Layer
with Full-LR Residual Conv1D + Additive ECA and Minimal-LR Embedding Fine-Tuning.

Key Design:
  1. Efficient Single-Shard Extraction from Hugging Face (`Qwen/Qwen4-35B-A3B` by default):
     - Reads `config.json`, `tokenizer.json` (or `AutoTokenizer`), and `model.safetensors.index.json`.
     - Downloads ONLY the single `.safetensors` shard containing `embed_tokens.weight`
       (~3-4 GB instead of ~70 GB for the full 35B model), extracts the `(vocab_size, hidden_size)`
       embedding matrix (`248,320 x 2,048` for Qwen4-35B-A3B), and optionally deletes the shard.
     - Slices to active dataset tokens only (~55K-75K rows -> ~450-600 MB fp32) and caches
       both tokenized CSR passages and extracted active embeddings on disk for instant reuse.

  2. Pretrained-Safe Architecture (D = 2048, adaptive ECA k = 7):
     - `nn.Embedding` initialized from pretrained Qwen4 `embed_tokens.weight`.
     - Residual Conv1D (`dw_k3`, `dw_k5`, `bn_k3_r256`, `std_k3`) with **zero-initialized bias**
       so step-0 Conv1D activations match the ~0.02 std scale of pretrained LLM embeddings
       instead of drowning them with random Kaiming bias (~0.57).
     - Additive ECA (`inside_residual`: `x + ECA(GELU(Conv1D(x)) * mask)` or
       `post_residual`: `ECA((x + GELU(Conv1D(x))) * mask)`) with Masked GAP,
       adaptive odd kernel `k = |(log2(D)+1)/2|_odd` (`k=7` for `D=2048`), and
       configurable `--eca-scale` (default `2.0` -> `2 * sigmoid(0) = 1.0` exact identity
       that can both boost up to 2x and suppress down to 0x; use `1.0` for canonical `(0,1)`).

  3. Decoupled 4-Group Fused AdamW (Minimal Embedding LR + Full Conv/ECA/Head LR):
     - Embedding (`active_weight`) : minimal LR (`--emb-lr 1e-4`), low WD (`--emb-wd 1e-4`)
     - CosFace Head (`cosface_W`)  : full LR (`--head-lr 1e-2`), WD `1e-2`
     - Conv1D weights / biases     : full LR (`--conv-lr 1e-2` for dw, `1e-3` bn, `5e-4` std)
     - ECA weights (`k=7` params)  : full LR (`--eca-lr 1e-2`), WD `0.0`
     - Optional `--freeze-emb-epochs N` warmup before unfreezing the pretrained embedding table.

  4. Full GPU-Resident Fast Engine (Colab T4 / L4 / A100):
     - Preloads all CSR splits onto GPU VRAM (~215 MB), zero per-microbatch H2D copies,
       zero `.item()` sync stalls, auto `bf16` (L4/A100) / `fp16 + GradScaler` (T4),
       and 100% GPU-resident per-epoch evaluation.

Examples:
    # Preview plan locally
    python experiments/experiment_5/extension_qwen4_eca_experiment.py --dry-run

    # Run on Google Colab (L4 / A100 / T4) with default Qwen/Qwen4-35B-A3B
    python -u experiments/experiment_5/extension_qwen4_eca_experiment.py \
      --data-path /content/aggregated_train.csv \
      --groups dw_k3_eca_in dw_k3_eca_post \
      --losses cosface \
      --emb-lr 1e-4 --conv-lr 1e-2 --eca-lr 1e-2 --head-lr 1e-2
"""

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_5 import (  # noqa: E402
    DATA_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_COSFACE_MARGIN,
    DEFAULT_COSFACE_SCALE,
    DEFAULT_EPOCHS,
    DEFAULT_ETF_DR_WEIGHT,
    DEFAULT_GRAD_CLIP,
    DEFAULT_MIN_DELTA,
    DEFAULT_MPS_CACHE_LIMIT_GB,
    DEFAULT_PATIENCE,
    DEFAULT_WEIGHT_DECAY,
    ECA_MODE_CHOICES,
    KAGGLE_SUBMISSION_RESULTS,
    LOSS_CHOICES,
    LOSS_SPECS,
    MODELS_DIR,
    PLOTS_DIR,
    SEED,
    SPLIT_SEED,
    TOKENIZE_CHUNK_SIZE,
    VAL_FRAC,
    DeviceCSR,
    LossSpec,
    _conv1d_bld_mps,
    _fmt_float_tag,
    _fmt_pct,
    _safe_cross_entropy,
    balanced_accuracy_from_cm,
    build_pair_masks_np,
    build_prompt_grouped_split,
    build_simplex_etf,
    compute_centroids_from_encoded,
    compute_cross_alignment,
    compute_eca_kernel_size,
    cuda_autocast,
    dr_loss,
    empty_device_cache,
    evaluate_scores_4axis,
    family_of,
    iter_cuda_sorted_microbatches,
    iter_fixed_shape_batches,
    load_pt,
    macro_f1_from_cm,
    make_cuda_grad_scaler,
    pack_passages_csr,
    preload_device_csrs,
    resolve_compute_dtype,
    resolve_device,
    slice_csr_padded_batch,
    summarize_sim_np,
    train_linear_probe,
)

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_EMB_LR = 1e-4
DEFAULT_EMB_WD = 1e-4
DEFAULT_HEAD_LR = 1e-2
DEFAULT_CONV_LR = 1e-2
DEFAULT_ECA_LR = 1e-2
DEFAULT_ECA_SCALE = 2.0  # 2 * sigmoid(0) = 1.0 (exact identity; can boost >1x and suppress <1x)
CONV_CHOICES_QWEN = ("dw_k3", "dw_k5", "bn_k3_r256", "std_k3")


def _slugify_model_id(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


class ScaledECABlock1D(nn.Module):
    """Efficient Channel Attention (ECA-Net) with Masked GAP and optional 2x centered gate.

    When `gate_scale == 2.0` (default) and `zero_init == True`:
      - At step 0: `2.0 * sigmoid(0) == 1.0` (exact identity — does NOT shrink Conv1D residual!)
      - During training: gate spans `(0.0, 2.0)`, allowing both suppression and amplification.
    When `gate_scale == 1.0`:
      - Canonical ECA-Net `(0.0, 1.0)` sigmoid gate.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 0,
        gate_scale: float = DEFAULT_ECA_SCALE,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.gate_scale = float(gate_scale)
        k = int(kernel_size) if int(kernel_size) > 0 else compute_eca_kernel_size(self.channels)
        if k < 1 or k % 2 == 0:
            raise ValueError(f"ECA kernel_size must be a positive odd integer, got {k}")
        self.kernel_size = k
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        if zero_init:
            nn.init.zeros_(self.conv.weight)

    def channel_weights(self, pooled_bd: torch.Tensor) -> torch.Tensor:
        a = F.conv1d(
            pooled_bd.float().unsqueeze(1),
            self.conv.weight.float(),
            bias=None,
            padding=self.kernel_size // 2,
        )
        return (self.gate_scale * torch.sigmoid(a)).squeeze(1)

    def forward(
        self,
        u: torch.Tensor,
        mask: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        denom = (
            lengths.clamp(min=1.0).float()
            if lengths is not None
            else mask.sum(dim=2, dtype=torch.float32).clamp(min=1.0)
        )
        g = u.sum(dim=2, dtype=torch.float32) / denom
        w = self.channel_weights(g).to(dtype=u.dtype).unsqueeze(2)
        return u * w

    def forward_bld(
        self,
        u_bld: torch.Tensor,
        mask_bl1: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        denom = (
            lengths.clamp(min=1.0).float()
            if lengths is not None
            else mask_bl1.sum(dim=1, dtype=torch.float32).clamp(min=1.0)
        )
        g = u_bld.sum(dim=1, dtype=torch.float32) / denom
        w = self.channel_weights(g).to(dtype=u_bld.dtype).unsqueeze(1)
        return u_bld * w

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PretrainedResidualConvECABlock(nn.Module):
    """Residual Conv1D + Additive ECA block adapted for pretrained LLM embeddings (e.g., D=2048).

    Zero-initializes all Conv1D biases so step-0 residual activations match the small
    std (~0.02) of pretrained LLM token embeddings rather than drowning them with ~0.57 bias.
    """

    def __init__(
        self,
        embed_dim: int,
        conv_type: str,
        eca_mode: str = "inside_residual",
        eca_kernel_size: int = 0,
        eca_scale: float = DEFAULT_ECA_SCALE,
        zero_init_bias: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.conv_type = str(conv_type)
        if eca_mode not in ECA_MODE_CHOICES:
            raise ValueError(f"Unsupported eca_mode: {eca_mode}")
        self.eca_mode = str(eca_mode)
        self.eca_scale = float(eca_scale)

        if conv_type == "dw_k3":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        elif conv_type == "dw_k5":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2, groups=embed_dim)
        elif conv_type == "std_k3":
            self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        elif conv_type == "bn_k3_r256":
            self.bottleneck_rank = 256
            self.conv_down = nn.Conv1d(embed_dim, self.bottleneck_rank, kernel_size=3, padding=1)
            self.conv_up = nn.Conv1d(self.bottleneck_rank, embed_dim, kernel_size=1)
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type} (choices: {CONV_CHOICES_QWEN})")

        if zero_init_bias:
            for m in self.modules():
                if isinstance(m, nn.Conv1d) and m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.eca: Optional[ScaledECABlock1D] = (
            ScaledECABlock1D(
                channels=embed_dim,
                kernel_size=eca_kernel_size,
                gate_scale=eca_scale,
                zero_init=True,
            )
            if self.eca_mode != "none"
            else None
        )

    def _conv_residual(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.conv_type in ("dw_k3", "dw_k5", "std_k3"):
            return F.gelu(self.conv(x))
        if self.conv_type == "bn_k3_r256":
            h_mid = F.gelu(self.conv_down(x)) * mask
            return F.gelu(self.conv_up(h_mid))
        raise ValueError(f"Unsupported conv_type: {self.conv_type}")

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x * mask
        h = self._conv_residual(x, mask)
        if self.eca is None:
            return (x + h) * mask
        if self.eca_mode == "inside_residual":
            return x + self.eca(h * mask, mask, lengths)
        if self.eca_mode == "post_residual":
            return self.eca((x + h) * mask, mask, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")

    def _conv_residual_bld(self, x: torch.Tensor, mask_bl1: torch.Tensor) -> torch.Tensor:
        if self.conv_type in ("dw_k3", "std_k3"):
            return F.gelu(_conv1d_bld_mps(x, self.conv, 1, 1))
        if self.conv_type == "dw_k5":
            return F.gelu(_conv1d_bld_mps(x, self.conv, 2, 2))
        if self.conv_type == "bn_k3_r256":
            h_mid = F.gelu(_conv1d_bld_mps(x, self.conv_down, 1, 1)) * mask_bl1
            return F.gelu(_conv1d_bld_mps(h_mid, self.conv_up, 0, 0))
        raise ValueError(f"Unsupported conv_type: {self.conv_type}")

    def forward_bld(
        self,
        x_bld: torch.Tensor,
        mask_bl1: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x_bld * mask_bl1
        h = self._conv_residual_bld(x, mask_bl1)
        if self.eca is None:
            return (x + h) * mask_bl1
        if self.eca_mode == "inside_residual":
            return x + self.eca.forward_bld(h * mask_bl1, mask_bl1, lengths)
        if self.eca_mode == "post_residual":
            return self.eca.forward_bld((x + h) * mask_bl1, mask_bl1, lengths)
        raise ValueError(f"Unsupported eca_mode: {self.eca_mode}")

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> Dict[str, Any]:
        return {
            "conv_type": self.conv_type,
            "embed_dim": self.embed_dim,
            "residual": True,
            "activation": "gelu",
            "zero_init_bias": True,
            "eca_mode": self.eca_mode,
            "eca_kernel_size": self.eca.kernel_size if self.eca is not None else 0,
            "eca_scale": self.eca_scale if self.eca is not None else 0.0,
            "eca_num_parameters": self.eca.num_parameters() if self.eca is not None else 0,
            "num_parameters": self.num_parameters(),
        }


# =============================================================================
# Pretrained Hugging Face Tokenizer & Single-Shard Embedding Loader
# =============================================================================

def load_hf_tokenizer(model_id: str, hf_token: Optional[str] = None):
    """Load fast tokenizer for `model_id` (prefers `tokenizers.Tokenizer`, falls back to `AutoTokenizer`)."""
    from huggingface_hub import hf_hub_download

    try:
        from tokenizers import Tokenizer

        tok_path = hf_hub_download(repo_id=model_id, filename="tokenizer.json", token=hf_token)
        tok = Tokenizer.from_file(tok_path)
        return ("tokenizers", tok, tok_path)
    except Exception as exc:
        print(f"  [INFO] Direct tokenizer.json load failed ({exc}); falling back to AutoTokenizer...")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, token=hf_token, trust_remote_code=True)
        return ("transformers", tok, None)


def encode_texts_batch(tok_kind: str, tok: Any, texts: List[str]) -> List[List[int]]:
    if tok_kind == "tokenizers":
        return [enc.ids for enc in tok.encode_batch(texts)]
    out = tok(texts, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False)
    return out["input_ids"]


def get_tokenizer_vocab_size(tok_kind: str, tok: Any) -> int:
    if tok_kind == "tokenizers":
        return int(tok.get_vocab_size())
    return int(len(tok))


def extract_pretrained_embedding_table(
    model_id: str,
    hf_token: Optional[str] = None,
    cleanup_shard: bool = True,
) -> Tuple[torch.Tensor, str, Dict[str, Any]]:
    """Download ONLY the single safetensors shard holding `embed_tokens.weight` and load it.

    Avoids downloading all ~70 GB of a 35B parameter model.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    t0 = time.perf_counter()
    cfg_path = hf_hub_download(repo_id=model_id, filename="config.json", token=hf_token)
    with open(cfg_path, "r", encoding="utf-8") as f:
        hf_cfg = json.load(f)

    # Handle both top-level configs and multimodal configs (text_config)
    text_cfg = hf_cfg.get("text_config", hf_cfg)
    expected_vocab = int(text_cfg.get("vocab_size", 0))
    expected_dim = int(text_cfg.get("hidden_size", 0))
    print(
        f"HF config for {model_id}: expected vocab_size={expected_vocab:,d}, "
        f"hidden_size={expected_dim:,d}"
    )

    shard_file: Optional[str] = None
    embed_key: Optional[str] = None

    # 1. Try sharded safetensors index (standard for 35B models)
    try:
        idx_path = hf_hub_download(
            repo_id=model_id, filename="model.safetensors.index.json", token=hf_token
        )
        with open(idx_path, "r", encoding="utf-8") as f:
            weight_map: Dict[str, str] = json.load(f)["weight_map"]

        candidates = [
            k
            for k in weight_map.keys()
            if k.endswith("embed_tokens.weight")
            and "vision" not in k.lower()
            and "audio" not in k.lower()
            and "ngram" not in k.lower()
        ]
        if not candidates:
            candidates = [k for k in weight_map.keys() if "embed_tokens.weight" in k]
        if not candidates:
            raise KeyError(
                f"Could not find embed_tokens.weight in {model_id} index. "
                f"Sample keys: {list(weight_map.keys())[:10]}"
            )
        # Prefer shortest canonical key (e.g., model.embed_tokens.weight or model.language_model.embed_tokens.weight)
        candidates.sort(key=len)
        embed_key = candidates[0]
        shard_file = weight_map[embed_key]
        print(f"Located embedding tensor '{embed_key}' in single shard '{shard_file}'")
    except Exception as exc:
        print(f"  [INFO] No sharded index found ({exc}); trying single model.safetensors...")
        shard_file = "model.safetensors"

    shard_path = hf_hub_download(repo_id=model_id, filename=shard_file, token=hf_token)
    with safe_open(shard_path, framework="pt", device="cpu") as sf:
        if embed_key is None:
            keys = [
                k
                for k in sf.keys()
                if k.endswith("embed_tokens.weight") and "vision" not in k.lower()
            ]
            if not keys:
                raise KeyError(f"Could not locate embed_tokens.weight in {shard_file}")
            keys.sort(key=len)
            embed_key = keys[0]
        emb_weight = sf.get_tensor(embed_key).to(dtype=torch.float32).contiguous()

    if cleanup_shard:
        try:
            real_shard = Path(shard_path).resolve()
            if real_shard.exists():
                real_shard.unlink()
            if Path(shard_path).is_symlink():
                Path(shard_path).unlink()
            print(f"  Cleaned up temporary shard {shard_file} to save Colab disk space.")
        except OSError:
            pass

    w_std = float(emb_weight.std().item())
    w_norm_mean = float(emb_weight.norm(dim=1).mean().item())
    print(
        f"Loaded pretrained '{embed_key}' {tuple(emb_weight.shape)} in {time.perf_counter() - t0:.1f}s "
        f"| std={w_std:.4f}, mean_row_norm={w_norm_mean:.4f}"
    )
    meta = {
        "model_id": model_id,
        "embed_key": embed_key,
        "shard_file": shard_file,
        "vocab_size": int(emb_weight.size(0)),
        "embed_dim": int(emb_weight.size(1)),
        "init_std": w_std,
        "init_mean_row_norm": w_norm_mean,
    }
    return emb_weight, embed_key, meta


def tokenize_split_passages_generic(
    df: pd.DataFrame,
    row_mask: np.ndarray,
    models: List[str],
    tok_kind: str,
    tok: Any,
    vocab_size: int,
    split_name: str,
) -> Tuple[List[List[int]], List[int], List[int], List[Dict[int, float]], Dict[str, int]]:
    model_to_idx = {m: i for i, m in enumerate(models)}
    sub = df.loc[row_mask, ["prompt_id", "text", "model"]]
    prompt_vals = sub["prompt_id"].astype(str).tolist()
    text_vals = ["" if pd.isna(t) else str(t) for t in sub["text"].tolist()]
    model_vals = sub["model"].tolist()

    unique_prompts = sorted(set(prompt_vals))
    prompt_to_gid = {p: i for i, p in enumerate(unique_prompts)}

    passages: List[List[int]] = []
    labels: List[int] = []
    prompt_gids: List[int] = []
    weighted_maps: List[Dict[int, float]] = [dict() for _ in range(len(models))]
    row_counts: Dict[str, int] = {m: 0 for m in models}
    skipped_empty = 0

    t0 = time.perf_counter()
    n = len(text_vals)
    for start in range(0, n, TOKENIZE_CHUNK_SIZE):
        end = min(start + TOKENIZE_CHUNK_SIZE, n)
        enc_ids = encode_texts_batch(tok_kind, tok, text_vals[start:end])
        for offset, ids_raw in enumerate(enc_ids):
            ids = [tid for tid in ids_raw if 0 <= tid < vocab_size]
            if not ids:
                skipped_empty += 1
                continue
            m_name = model_vals[start + offset]
            cls_idx = model_to_idx[m_name]
            passages.append(ids)
            labels.append(cls_idx)
            prompt_gids.append(prompt_to_gid[prompt_vals[start + offset]])
            row_counts[m_name] += 1
            w_map = weighted_maps[cls_idx]
            inv_len = 1.0 / len(ids)
            for tid in ids:
                w_map[tid] = w_map.get(tid, 0.0) + inv_len

    print(
        f"  [{split_name}] Tokenized {len(passages):,d} passages "
        f"(skipped_empty={skipped_empty}) in {time.perf_counter() - t0:.1f}s"
    )
    return passages, labels, prompt_gids, weighted_maps, row_counts


def load_or_build_pretrained_cache(
    model_id: str,
    data_path: Path,
    cache_dir: Path,
    val_mode: str,
    val_frac: float,
    split_seed: int,
    use_cache: bool,
    hf_token: Optional[str],
    cleanup_shard: bool,
    explicit_cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load or build model-specific CSR passage cache + extracted pretrained active embeddings."""
    slug = _slugify_model_id(model_id)
    vf_tag = f"{val_frac:.3f}".replace(".", "p")
    cache_path = (
        explicit_cache_path
        if explicit_cache_path is not None
        else (cache_dir / f"passages_{slug}_{val_mode}_vf{vf_tag}_s{split_seed}.pt")
    )

    if use_cache and cache_path.exists():
        print(f"Loading cached Qwen4 passages + pretrained active embeddings from {cache_path}")
        return load_pt(cache_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Data CSV not found at {data_path}. Upload aggregated_train.csv and pass --data-path."
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tok_kind, tok, tok_file = load_hf_tokenizer(model_id, hf_token=hf_token)
    emb_full, embed_key, emb_meta = extract_pretrained_embedding_table(
        model_id, hf_token=hf_token, cleanup_shard=cleanup_shard
    )
    vocab_size = int(emb_full.size(0))
    embed_dim = int(emb_full.size(1))

    print(f"Reading {data_path} and building leak-free '{val_mode}' split for {model_id}...")
    df = pd.read_csv(
        data_path,
        usecols=["prompt_id", "text", "model", "is_official", "flag_near_train_prompt"],
    )
    models = sorted(df["model"].unique().tolist())
    assert len(models) == 18, f"Expected 18 models, found {len(models)}"

    train_mask, val_mask, official_val_mask = build_prompt_grouped_split(
        df, val_mode=val_mode, val_frac=val_frac, split_seed=split_seed
    )
    train_prompts = set(df.loc[train_mask, "prompt_id"].astype(str))
    val_prompts = set(df.loc[val_mask, "prompt_id"].astype(str))
    overlap = len(train_prompts & val_prompts)
    assert overlap == 0, f"Prompt leakage detected: {overlap} shared prompt_ids!"

    tr_p, tr_y, tr_g, tr_maps, tr_counts = tokenize_split_passages_generic(
        df, train_mask, models, tok_kind, tok, vocab_size, "train"
    )
    va_p, va_y, va_g, va_maps, va_counts = tokenize_split_passages_generic(
        df, val_mask, models, tok_kind, tok, vocab_size, "val"
    )

    has_official_val = int(official_val_mask.sum()) > 0
    off_p: Optional[List[List[int]]] = None
    off_y: List[int] = []
    off_g: List[int] = []
    off_maps: Optional[List[Dict[int, float]]] = None
    off_counts: Dict[str, int] = {}
    if has_official_val:
        if val_mode == "official":
            off_p, off_y, off_g = va_p, va_y, va_g
            off_maps, off_counts = va_maps, dict(va_counts)
        else:
            off_p, off_y, off_g, off_maps, off_counts = tokenize_split_passages_generic(
                df, official_val_mask, models, tok_kind, tok, vocab_size, "official_val"
            )
            if any(off_counts[m] == 0 for m in models):
                off_maps = None

    active_ids_set = set()
    for w_map in tr_maps + va_maps:
        active_ids_set.update(w_map.keys())
    if off_maps is not None:
        for w_map in off_maps:
            active_ids_set.update(w_map.keys())

    active_token_ids = sorted(active_ids_set)
    tid_to_col = {tid: col for col, tid in enumerate(active_token_ids)}
    active_ids_t = torch.tensor(active_token_ids, dtype=torch.long)
    pretrained_active_weight = emb_full[active_ids_t].clone().contiguous()
    del emb_full
    gc.collect()

    print(
        f"  Active tokens: {len(active_token_ids):,d} / {vocab_size:,d} "
        f"({pretrained_active_weight.numel() * 4 / 1e6:.1f} MB fp32)"
    )
    train_csr = pack_passages_csr(tr_p, tr_y, tr_g, tid_to_col)
    val_csr = pack_passages_csr(va_p, va_y, va_g, tid_to_col)
    official_val_csr = (
        pack_passages_csr(off_p, off_y, off_g, tid_to_col)
        if off_p is not None and len(off_p) > 0
        else None
    )

    train_active = set().union(*[m.keys() for m in tr_maps])
    val_active = set().union(*[m.keys() for m in va_maps])
    split_stats: Dict[str, Any] = {
        "val_mode": val_mode,
        "val_frac": val_frac,
        "split_seed": split_seed,
        "total_rows_csv": int(len(df)),
        "train_rows": int(sum(tr_counts.values())),
        "val_rows": int(sum(va_counts.values())),
        "official_val_rows": int(sum(off_counts.values())),
        "train_unique_prompts": int(len(train_prompts)),
        "val_unique_prompts": int(len(val_prompts)),
        "prompt_overlap": overlap,
        "train_unique_tokens": int(len(train_active)),
        "val_unique_tokens": int(len(val_active)),
        "val_unseen_tokens": int(len(val_active - train_active)),
        "per_model_train_rows": tr_counts,
        "per_model_val_rows": va_counts,
        "per_model_official_val_rows": off_counts,
    }

    payload = {
        "model_id": model_id,
        "embed_key": embed_key,
        "embed_meta": emb_meta,
        "tokenizer_vocab_size": get_tokenizer_vocab_size(tok_kind, tok),
        "models": models,
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "active_token_ids": active_ids_t,
        "pretrained_active_weight": pretrained_active_weight,
        "train_csr": train_csr,
        "val_csr": val_csr,
        "official_val_csr": official_val_csr,
        "split_stats": split_stats,
    }
    torch.save(payload, cache_path)
    print(f"Saved Qwen4 cache to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return payload


# =============================================================================
# Experiment Groups & Forward / Eval Helpers
# =============================================================================

@dataclass(frozen=True)
class QwenECAGroup:
    group_id: str
    tier: str
    conv_config: str
    eca_mode: str
    conv_lr: float
    eca_lr: float
    layer_desc: str


QWEN_ECA_GROUPS: List[QwenECAGroup] = [
    QwenECAGroup(
        group_id="dw_k3_eca_in",
        tier="core",
        conv_config="dw_k3",
        eca_mode="inside_residual",
        conv_lr=1e-2,
        eca_lr=1e-2,
        layer_desc="x + ECA(k=7)(GELU(DWConv1d(D, k=3)))",
    ),
    QwenECAGroup(
        group_id="dw_k3_eca_post",
        tier="core",
        conv_config="dw_k3",
        eca_mode="post_residual",
        conv_lr=1e-2,
        eca_lr=1e-2,
        layer_desc="ECA(k=7)(x + GELU(DWConv1d(D, k=3)))",
    ),
    QwenECAGroup(
        group_id="bn_k3_r256_eca_in",
        tier="extended",
        conv_config="bn_k3_r256",
        eca_mode="inside_residual",
        conv_lr=1e-3,
        eca_lr=1e-2,
        layer_desc="x + ECA(k=7)(GELU(BottleneckConv1d(D->256->D, k=3)))",
    ),
    QwenECAGroup(
        group_id="dw_k5_eca_in",
        tier="extended",
        conv_config="dw_k5",
        eca_mode="inside_residual",
        conv_lr=1e-2,
        eca_lr=1e-2,
        layer_desc="x + ECA(k=7)(GELU(DWConv1d(D, k=5)))",
    ),
    QwenECAGroup(
        group_id="std_k3_eca_in",
        tier="extended",
        conv_config="std_k3",
        eca_mode="inside_residual",
        conv_lr=5e-4,
        eca_lr=1e-2,
        layer_desc="x + ECA(k=7)(GELU(Conv1d(D, D, k=3)))",
    ),
]
GROUP_MAP: Dict[str, QwenECAGroup] = {g.group_id: g for g in QWEN_ECA_GROUPS}


@dataclass(frozen=True)
class QwenRunConfig:
    model_id: str
    loss_key: str
    conv_config: str
    eca_mode: str
    eca_kernel_size: int
    eca_scale: float
    emb_lr: float
    emb_wd: float
    head_lr: float
    conv_lr: float
    eca_lr: float
    weight_decay: float
    freeze_emb_epochs: int
    cosface_scale: float
    cosface_margin: float
    etf_dr_weight: float

    @property
    def spec(self) -> LossSpec:
        return LOSS_SPECS[self.loss_key]


def build_qwen_run_stem(cfg: QwenRunConfig, args: argparse.Namespace, embed_dim: int) -> str:
    slug = _slugify_model_id(cfg.model_id.split("/")[-1])
    k_eff = cfg.eca_kernel_size if cfg.eca_kernel_size > 0 else compute_eca_kernel_size(embed_dim)
    eca_short = (
        "noeca"
        if cfg.eca_mode == "none"
        else ("eca_in" if cfg.eca_mode == "inside_residual" else "eca_post")
    )
    es_tag = f"_es{args.patience}" if args.patience > 0 else ""
    parts = [
        slug,
        cfg.loss_key,
        f"conv_{cfg.conv_config}",
        f"{eca_short}_k{k_eff}" if cfg.eca_mode != "none" else "noeca",
        f"elr{_fmt_float_tag(cfg.emb_lr)}",
        f"clr{_fmt_float_tag(cfg.conv_lr)}",
    ]
    if cfg.eca_mode != "none" and not math.isclose(cfg.eca_scale, 2.0, rel_tol=1e-9):
        parts.append(f"escl{_fmt_float_tag(cfg.eca_scale)}")
    if cfg.freeze_emb_epochs > 0:
        parts.append(f"fze{cfg.freeze_emb_epochs}")
    parts.append(f"e{args.epochs}{es_tag}")
    dev_tmp = resolve_device(args.device, uses_conv=True)
    dt_tmp = resolve_compute_dtype(args.dtype, dev_tmp)
    dt_tag = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}.get(dt_tmp, "fp32")
    if dt_tag != "fp32":
        parts.append(dt_tag)
    parts.append(args.val_mode)
    return "_".join(parts)


def forward_passages_qwen(
    active_weight: torch.Tensor,
    conv_block: PretrainedResidualConvECABlock,
    ids_padded: torch.Tensor,
    mask: torch.Tensor,
    lengths: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    if active_weight.device.type == "mps":
        mask_bl1 = mask.transpose(1, 2)
        if compute_dtype != active_weight.dtype:
            x_bld = F.embedding(ids_padded, active_weight.to(compute_dtype))
            y_bld = conv_block.forward_bld(x_bld, mask_bl1.to(compute_dtype), lengths)
        else:
            x_bld = F.embedding(ids_padded, active_weight)
            y_bld = conv_block.forward_bld(x_bld, mask_bl1, lengths)
        h = y_bld.sum(dim=1, dtype=torch.float32) / lengths.clamp(min=1.0)
        return F.normalize(h, p=2, dim=1)

    if compute_dtype != active_weight.dtype and active_weight.device.type == "cuda":
        with cuda_autocast(compute_dtype):
            x = F.embedding(ids_padded, active_weight).permute(0, 2, 1)
            y = conv_block(x, mask, lengths)
    elif compute_dtype != active_weight.dtype:
        x = F.embedding(ids_padded, active_weight.to(compute_dtype)).permute(0, 2, 1)
        y = conv_block(x, mask.to(compute_dtype), lengths)
    else:
        x = F.embedding(ids_padded, active_weight).permute(0, 2, 1)
        y = conv_block(x, mask, lengths)

    h = y.sum(dim=2, dtype=torch.float32) / lengths.clamp(min=1.0)
    return F.normalize(h, p=2, dim=1)


@torch.no_grad()
def encode_split_qwen(
    active_weight: torch.Tensor,
    conv_block: PretrainedResidualConvECABlock,
    csr: Dict[str, torch.Tensor],
    batch_size: int,
    compute_dtype: torch.dtype,
    eval_max_tokens: int,
    mps_cache_limit_gb: float,
    dev_csr: Optional[DeviceCSR] = None,
    return_on_device: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = active_weight.device
    D = active_weight.size(1)
    was_training = conv_block.training
    conv_block.eval()

    if dev_csr is not None and dev.type == "cuda":
        n = dev_csr.n_passages
        order_gpu, slices = dev_csr.get_sorted_eval_plan(
            max_batch_size=batch_size, max_tokens=eval_max_tokens, align_l=8
        )
        out_dev = torch.empty((n, D), device=dev, dtype=torch.float32)
        for s, e, l_max in slices:
            idx_t = order_gpu[s:e]
            ids_pad, mask_t, lens_t, _ = dev_csr.slice_padded_batch_gpu(
                idx_t=idx_t, l_max=l_max, include_labels=False
            )
            z_b = forward_passages_qwen(
                active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
            )
            out_dev.index_copy_(0, idx_t, z_b)
        if was_training:
            conv_block.train()
        if return_on_device:
            return out_dev, dev_csr.labels
        return out_dev.cpu(), csr["labels"].clone()

    flat = csr["flat_ids"].numpy()
    off = csr["offsets"].numpy()
    labels = csr["labels"].clone()
    n = len(labels)
    out = torch.empty((n, D), dtype=torch.float32)
    lengths_all = dev_csr.lengths_np if dev_csr is not None else (off[1:] - off[:-1])
    use_fixed = dev.type == "mps"
    for idx, b_fixed, l_fixed in iter_fixed_shape_batches(
        np.arange(n, dtype=np.int64), lengths_all, batch_size, eval_max_tokens
    ):
        b_real = len(idx)
        ids_pad, mask_t, lens_t, _ = slice_csr_padded_batch(
            flat, off, None, idx, 0, dev,
            fixed_b=b_fixed if use_fixed else None,
            fixed_l=l_fixed if use_fixed else None,
        )
        z_b = forward_passages_qwen(
            active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
        )[:b_real].cpu()
        out[torch.from_numpy(idx)] = z_b
        del ids_pad, mask_t, lens_t, z_b
        if mps_cache_limit_gb > 0.0:
            empty_device_cache(dev, mps_cache_limit_gb)

    empty_device_cache(dev)
    if was_training:
        conv_block.train()
    if return_on_device:
        return out.to(dev), labels.to(dev)
    return out, labels


@torch.no_grad()
def compute_split_centroids_qwen(
    active_weight: torch.Tensor,
    conv_block: PretrainedResidualConvECABlock,
    csr: Dict[str, torch.Tensor],
    n_classes: int,
    batch_size: int,
    compute_dtype: torch.dtype,
    eval_max_tokens: int,
    mps_cache_limit_gb: float,
    dev_csr: Optional[DeviceCSR] = None,
    return_on_device: bool = False,
) -> torch.Tensor:
    dev = active_weight.device
    D = active_weight.size(1)
    was_training = conv_block.training
    conv_block.eval()

    if dev_csr is not None and dev.type == "cuda":
        order_gpu, slices = dev_csr.get_sorted_eval_plan(
            max_batch_size=batch_size, max_tokens=eval_max_tokens, align_l=8
        )
        sums = torch.zeros((n_classes, D), device=dev, dtype=torch.float32)
        counts = torch.zeros(n_classes, device=dev, dtype=torch.float32)
        for s, e, l_max in slices:
            idx_t = order_gpu[s:e]
            ids_pad, mask_t, lens_t, y_b_dev = dev_csr.slice_padded_batch_gpu(
                idx_t=idx_t, l_max=l_max, include_labels=True
            )
            assert y_b_dev is not None
            z_b = forward_passages_qwen(
                active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
            )
            sums.index_add_(0, y_b_dev, z_b)
            counts.index_add_(0, y_b_dev, torch.ones_like(y_b_dev, dtype=torch.float32))
        if was_training:
            conv_block.train()
        cent = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)
        return cent if return_on_device else cent.cpu()

    flat = csr["flat_ids"].numpy()
    off = csr["offsets"].numpy()
    labels_np = csr["labels"].numpy()
    n = len(labels_np)
    lengths_all = dev_csr.lengths_np if dev_csr is not None else (off[1:] - off[:-1])
    use_fixed = dev.type == "mps"
    sums = torch.zeros((n_classes, D), dtype=torch.float32)
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for idx, b_fixed, l_fixed in iter_fixed_shape_batches(
        np.arange(n, dtype=np.int64), lengths_all, batch_size, eval_max_tokens
    ):
        b_real = len(idx)
        ids_pad, mask_t, lens_t, _ = slice_csr_padded_batch(
            flat, off, None, idx, 0, dev,
            fixed_b=b_fixed if use_fixed else None,
            fixed_l=l_fixed if use_fixed else None,
        )
        z_b = forward_passages_qwen(
            active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
        )[:b_real].cpu()
        y_b = torch.from_numpy(labels_np[idx].astype(np.int64))
        sums.index_add_(0, y_b, z_b)
        counts.index_add_(0, y_b, torch.ones_like(y_b, dtype=torch.float32))
        del ids_pad, mask_t, lens_t, z_b
        if mps_cache_limit_gb > 0.0:
            empty_device_cache(dev, mps_cache_limit_gb)

    empty_device_cache(dev)
    if was_training:
        conv_block.train()
    cent = F.normalize(sums / counts.clamp(min=1.0).unsqueeze(1), p=2, dim=1)
    return cent.to(dev) if return_on_device else cent


def compute_loss_qwen(
    cfg: QwenRunConfig,
    z: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    etf_M: Optional[torch.Tensor],
    cosface_W: Optional[nn.Parameter],
) -> torch.Tensor:
    if cfg.loss_key == "cosface":
        assert cosface_W is not None
        w_norm = F.normalize(cosface_W, p=2, dim=1)
        cos = z @ w_norm.T
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = cfg.cosface_scale * (cos - cfg.cosface_margin * one_hot)
        return _safe_cross_entropy(logits, y)
    if cfg.loss_key == "etf_dr_cosface":
        assert etf_M is not None
        cos = z @ etf_M
        one_hot = F.one_hot(y, num_classes=n_classes).to(cos.dtype)
        logits = cfg.cosface_scale * (cos - cfg.cosface_margin * one_hot)
        loss = _safe_cross_entropy(logits, y)
        if cfg.etf_dr_weight > 0.0:
            loss = loss + cfg.etf_dr_weight * dr_loss(cos, y)
        return loss
    raise ValueError(f"Unsupported loss_key: {cfg.loss_key}")


def build_optimizer_param_groups(
    cfg: QwenRunConfig,
    active_weight: nn.Parameter,
    conv_block: PretrainedResidualConvECABlock,
    cosface_W: Optional[nn.Parameter],
) -> Tuple[List[Dict[str, Any]], List[nn.Parameter]]:
    """Build decoupled 4-group AdamW parameter groups:
      1. Pretrained embedding (`active_weight`): minimal LR (`cfg.emb_lr`), low WD (`cfg.emb_wd`)
      2. CosFace head (`cosface_W`): full LR (`cfg.head_lr`), WD `cfg.weight_decay`
      3. Conv1D weights / biases: full LR (`cfg.conv_lr`), bias WD `0.0`
      4. ECA weights: full LR (`cfg.eca_lr`), WD `0.0`
    """
    groups: List[Dict[str, Any]] = [
        {"name": "embedding", "params": [active_weight], "lr": cfg.emb_lr, "weight_decay": cfg.emb_wd}
    ]
    all_params: List[nn.Parameter] = [active_weight]

    if cosface_W is not None:
        groups.append(
            {"name": "head", "params": [cosface_W], "lr": cfg.head_lr, "weight_decay": cfg.weight_decay}
        )
        all_params.append(cosface_W)

    eca_params = [p for n, p in conv_block.named_parameters() if n.startswith("eca.")]
    conv_decay = [
        p for n, p in conv_block.named_parameters()
        if not n.startswith("eca.") and not n.endswith("bias")
    ]
    conv_no_decay = [
        p for n, p in conv_block.named_parameters()
        if not n.startswith("eca.") and n.endswith("bias")
    ]
    if conv_decay:
        groups.append(
            {"name": "conv_weight", "params": conv_decay, "lr": cfg.conv_lr, "weight_decay": cfg.weight_decay}
        )
        all_params.extend(conv_decay)
    if conv_no_decay:
        groups.append(
            {"name": "conv_bias", "params": conv_no_decay, "lr": cfg.conv_lr, "weight_decay": 0.0}
        )
        all_params.extend(conv_no_decay)
    if eca_params:
        groups.append(
            {"name": "eca", "params": eca_params, "lr": cfg.eca_lr, "weight_decay": 0.0}
        )
        all_params.extend(eca_params)

    return groups, all_params


def run_qwen_experiment(
    cfg: QwenRunConfig,
    args: argparse.Namespace,
    cache: Dict[str, Any],
    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None,
) -> Dict[str, Any]:
    spec = cfg.spec
    use_es = args.patience > 0
    models: List[str] = cache["models"]
    n_classes = len(models)
    vocab_size = int(cache["vocab_size"])
    embed_dim = int(cache["embed_dim"])
    active_token_ids: torch.Tensor = cache["active_token_ids"]
    pretrained_active_w: torch.Tensor = cache["pretrained_active_weight"]
    split_stats: Dict[str, Any] = cache["split_stats"]

    run_stem = build_qwen_run_stem(cfg, args, embed_dim)
    out_ckpt = args.out_dir / f"{run_stem}_embedder.pt"
    if args.skip_existing and out_ckpt.exists():
        print(f"\n[SKIP] {out_ckpt.name} already exists — loading saved summary.")
        existing = load_pt(out_ckpt)
        if "summary_record" in existing:
            return existing["summary_record"]

    model_to_idx = {name: idx for idx, name in enumerate(models)}
    pair_masks_np = build_pair_masks_np(models)
    train_csr = cache["train_csr"]
    val_csr = cache["val_csr"]
    official_val_csr = cache.get("official_val_csr")

    tr_counts = split_stats["per_model_train_rows"]
    sorted_by_cnt = sorted(range(n_classes), key=lambda i: tr_counts[models[i]])
    minority_idxs = sorted_by_cnt[:6]
    majority_idxs = sorted_by_cnt[-6:]

    device = resolve_device(args.device, uses_conv=True)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    compute_dtype = resolve_compute_dtype(args.dtype, device)
    # Scale token budgets proportionally to embedding dim (e.g., D=2048 -> ~48K train / ~96K eval tokens)
    dim_scale = max(1.0, embed_dim / 768.0)
    auto_tr_tokens = max(16384, int((131072 / dim_scale) // 4096) * 4096) if is_cuda else 8192
    auto_ev_tokens = max(32768, int((262144 / dim_scale) // 4096) * 4096) if is_cuda else 16384
    eff_micro_bs = args.micro_batch_size if args.micro_batch_size > 0 else (512 if is_cuda else 128)
    eff_max_tokens = args.max_tokens_per_microbatch if args.max_tokens_per_microbatch > 0 else auto_tr_tokens
    eff_eval_bs = args.eval_batch_size if args.eval_batch_size > 0 else (1024 if is_cuda else 256)
    eff_eval_max_tokens = args.eval_max_tokens if args.eval_max_tokens > 0 else auto_ev_tokens

    owns_dev_csrs = False
    if dev_csrs is None and is_cuda and not args.no_preload_gpu:
        dev_csrs = preload_device_csrs(cache, device)
        owns_dev_csrs = True
    train_dev_csr = dev_csrs.get("train") if dev_csrs is not None else None
    val_dev_csr = dev_csrs.get("val") if dev_csrs is not None else None
    off_dev_csr = dev_csrs.get("official_val") if dev_csrs is not None else None

    torch.manual_seed(args.seed)
    active_weight = nn.Parameter(pretrained_active_w.clone().float().to(device))
    conv_block = PretrainedResidualConvECABlock(
        embed_dim=embed_dim,
        conv_type=cfg.conv_config,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
        eca_scale=cfg.eca_scale,
        zero_init_bias=True,
    ).to(device)

    etf_M: Optional[torch.Tensor] = None
    cosface_W: Optional[nn.Parameter] = None
    if spec.uses_frozen_etf:
        etf_M = build_simplex_etf(embed_dim, n_classes, args.seed).to(device)
    elif spec.has_train_head:
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 2000)
        w_init = F.normalize(torch.randn(n_classes, embed_dim, generator=gen), p=2, dim=1)
        cosface_W = nn.Parameter(w_init.to(device))

    param_groups, all_opt_params = build_optimizer_param_groups(
        cfg, active_weight, conv_block, cosface_W
    )
    used_fused = False
    if is_cuda:
        try:
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8, fused=True)
            used_fused = True
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    dtype_name = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}.get(
        compute_dtype, str(compute_dtype)
    )
    print("\n" + "=" * 104)
    print(
        f"Exp #5 Qwen4 Pretrained | model={cfg.model_id} (D={embed_dim}, active={len(active_token_ids):,d}) "
        f"| loss={cfg.loss_key} | conv={cfg.conv_config} + ECA({cfg.eca_mode}, k={conv_block.eca.kernel_size if conv_block.eca else 0}, "
        f"scale={cfg.eca_scale})"
    )
    print(
        f"  LRs: emb_lr={cfg.emb_lr} (wd={cfg.emb_wd}, freeze_ep={cfg.freeze_emb_epochs}) | "
        f"conv_lr={cfg.conv_lr} | eca_lr={cfg.eca_lr} (wd=0) | head_lr={cfg.head_lr}"
    )
    print(
        f"  Runtime: device={device} ({dtype_name}, fused={used_fused}, gpu_csr={train_dev_csr is not None}) "
        f"| micro_bs={eff_micro_bs} max_tok={eff_max_tokens:,d} eval_max_tok={eff_eval_max_tokens:,d}"
    )
    print(f"  run_stem = {run_stem}")
    print("=" * 104)

    w_ep = max(2, len(str(args.epochs)))
    history: List[Dict[str, Any]] = []
    train_sim_per_epoch: List[torch.Tensor] = []
    val_sim_per_epoch: List[torch.Tensor] = []
    official_val_sim_per_epoch: List[torch.Tensor] = []
    cross_sim_per_epoch: List[torch.Tensor] = []
    etf_M_cpu = etf_M.detach().cpu() if etf_M is not None else None

    def _conv_norm() -> float:
        return float(
            math.sqrt(
                sum(float(p.detach().float().pow(2).sum().item()) for p in conv_block.parameters())
            )
        )

    def _eca_norm() -> Optional[float]:
        if conv_block.eca is None:
            return None
        return float(conv_block.eca.conv.weight.detach().float().norm().item())

    def evaluate_epoch(
        epoch_idx: int,
        train_obj_loss: float,
        grad_norm: Optional[float],
        update_norm: Optional[float],
        step_time: float,
        prev_train_centroids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eval_t0 = time.perf_counter()
        with torch.no_grad():
            gpu_eval = is_cuda and train_dev_csr is not None and val_dev_csr is not None
            tr_cent_dev = compute_split_centroids_qwen(
                active_weight, conv_block, train_csr, n_classes, eff_eval_bs,
                compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb,
                dev_csr=train_dev_csr, return_on_device=gpu_eval,
            )
            z_va_t, y_va_t = encode_split_qwen(
                active_weight, conv_block, val_csr, eff_eval_bs,
                compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb,
                dev_csr=val_dev_csr, return_on_device=gpu_eval,
            )
            va_cent_dev = compute_centroids_from_encoded(z_va_t, y_va_t, n_classes)

            if gpu_eval:
                sims_cent_gpu = z_va_t @ tr_cent_dev.T
                preds_cent_gpu = sims_cent_gpu.argmax(dim=1)
                cm_cent = (
                    torch.bincount(y_va_t * n_classes + preds_cent_gpu, minlength=n_classes * n_classes)
                    .view(n_classes, n_classes)
                    .cpu()
                    .numpy()
                )
                va_top1 = float(np.trace(cm_cent) / len(y_va_t))
                va_macro_f1 = macro_f1_from_cm(cm_cent)
                va_bal_acc = balanced_accuracy_from_cm(cm_cent)
                va_compact = float(sims_cent_gpu.gather(1, y_va_t.unsqueeze(1)).mean().item())
                del sims_cent_gpu, preds_cent_gpu

                va_m_top1 = va_m_f1 = va_m_bal = tr_m_align = None
                if etf_M is not None:
                    preds_m_gpu = (z_va_t @ etf_M).argmax(dim=1)
                    cm_m = (
                        torch.bincount(y_va_t * n_classes + preds_m_gpu, minlength=n_classes * n_classes)
                        .view(n_classes, n_classes)
                        .cpu()
                        .numpy()
                    )
                    va_m_top1 = float(np.trace(cm_m) / len(y_va_t))
                    va_m_f1 = macro_f1_from_cm(cm_m)
                    va_m_bal = balanced_accuracy_from_cm(cm_m)
                    tr_m_align = float((tr_cent_dev * etf_M.T).sum(dim=1).mean().item())
                    del preds_m_gpu

                tr_cent = tr_cent_dev.cpu()
                va_cent = va_cent_dev.cpu()
                del z_va_t, tr_cent_dev, va_cent_dev
            else:
                tr_cent, va_cent = tr_cent_dev, va_cent_dev
                y_va_np = y_va_t.numpy()
                sims_cent = (z_va_t @ tr_cent.T).numpy()
                preds_cent = sims_cent.argmax(axis=1)
                cm_cent = np.zeros((n_classes, n_classes), dtype=np.int64)
                np.add.at(cm_cent, (y_va_np, preds_cent), 1)
                va_top1 = float(np.trace(cm_cent) / len(y_va_np))
                va_macro_f1 = macro_f1_from_cm(cm_cent)
                va_bal_acc = balanced_accuracy_from_cm(cm_cent)
                va_compact = float(sims_cent[np.arange(len(y_va_np)), y_va_np].mean())
                va_m_top1 = va_m_f1 = va_m_bal = tr_m_align = None
                if etf_M_cpu is not None:
                    preds_m = (z_va_t @ etf_M_cpu).argmax(dim=1).numpy()
                    cm_m = np.zeros((n_classes, n_classes), dtype=np.int64)
                    np.add.at(cm_m, (y_va_np, preds_m), 1)
                    va_m_top1 = float(np.trace(cm_m) / len(y_va_np))
                    va_m_f1 = macro_f1_from_cm(cm_m)
                    va_m_bal = balanced_accuracy_from_cm(cm_m)
                    tr_m_align = float((tr_cent * etf_M_cpu.T).sum(dim=1).mean().item())
                del z_va_t, sims_cent

            tr_sim = tr_cent @ tr_cent.T
            va_sim = va_cent @ va_cent.T
            tr_s = summarize_sim_np(tr_sim.numpy(), pair_masks_np, model_to_idx)
            va_s = summarize_sim_np(va_sim.numpy(), pair_masks_np, model_to_idx)

            off_s: Optional[Dict[str, Any]] = None
            if official_val_csr is not None:
                off_cent = compute_split_centroids_qwen(
                    active_weight, conv_block, official_val_csr, n_classes, eff_eval_bs,
                    compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb,
                    dev_csr=off_dev_csr, return_on_device=False,
                )
                off_sim = off_cent @ off_cent.T
                off_s = summarize_sim_np(off_sim.numpy(), pair_masks_np, model_to_idx)
                official_val_sim_per_epoch.append(off_sim.clone())

            cross_sim, align = compute_cross_alignment(tr_cent, va_cent, models)
            if prev_train_centroids is not None:
                emb_shifts = (tr_cent - prev_train_centroids).norm(dim=1)
                emb_shift_mean = float(emb_shifts.mean().item())
                emb_shift_max = float(emb_shifts.max().item())
            else:
                emb_shift_mean = emb_shift_max = 0.0

            e_norm = _eca_norm()
            eval_time = time.perf_counter() - eval_t0
            train_sim_per_epoch.append(tr_sim.clone())
            val_sim_per_epoch.append(va_sim.clone())
            cross_sim_per_epoch.append(cross_sim.clone())

            rec: Dict[str, Any] = {
                "epoch": epoch_idx,
                "conv_weight_norm": _conv_norm(),
                "eca_weight_norm": e_norm,
                "train_obj_loss": float(train_obj_loss),
                "train_etf_rms": tr_s["etf_rms"],
                "train_sib_mean": tr_s["sib_mean"],
                "train_nonsib_mean": tr_s["nonsib_mean"],
                "val_etf_rms": va_s["etf_rms"],
                "val_sib_mean": va_s["sib_mean"],
                "val_nonsib_mean": va_s["nonsib_mean"],
                "official_val_etf_rms": off_s["etf_rms"] if off_s else None,
                "train_val_self_sim": align["self_sim_by_model"],
                "train_val_self_mean": align["self_sim_mean"],
                "train_val_self_min": align["self_sim_min"],
                "train_val_top1_hits": align["top1_hits"],
                "val_passage_top1_acc": va_top1,
                "val_passage_macro_f1": va_macro_f1,
                "val_passage_balanced_acc": va_bal_acc,
                "val_passage_compactness": va_compact,
                "val_etf_m_macro_f1": va_m_f1,
                "val_etf_m_balanced_acc": va_m_bal,
                "train_etf_m_align": tr_m_align,
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "emb_shift_mean": emb_shift_mean,
                "emb_shift_max": emb_shift_max,
                "step_time_sec": step_time,
                "eval_time_sec": eval_time,
            }
            history.append(rec)

            eca_str = f" | eca||={e_norm:.3f}" if e_norm is not None else ""
            print(
                f"  Ep {epoch_idx:{w_ep}d}/{args.epochs:{w_ep}d}{eca_str} | "
                f"obj={train_obj_loss:8.4f} | va_etf={va_s['etf_rms']:.4f} sib={va_s['sib_mean']:.3f} | "
                f"align={align['self_sim_mean']:+.3f} ({align['top1_hits']:2d}/18) | "
                f"f1={va_macro_f1*100:5.2f}% bal={va_bal_acc*100:5.2f}% top1={va_top1*100:5.2f}% | "
                f"tr={step_time:.1f}s ev={eval_time:.1f}s"
            )
            return tr_cent, tr_sim, va_sim

    prev_tr_cent, last_tr_sim, last_va_sim = evaluate_epoch(
        epoch_idx=0, train_obj_loss=0.0, grad_norm=None, update_norm=None,
        step_time=0.0, prev_train_centroids=None,
    )

    tr_flat = train_csr["flat_ids"].numpy()
    tr_off = train_csr["offsets"].numpy()
    tr_y = train_csr["labels"].numpy()
    tr_lens = tr_off[1:] - tr_off[:-1]
    n_train = len(tr_y)
    rng_batch = np.random.default_rng(args.seed + 17)
    use_grad_scaler = is_cuda and compute_dtype == torch.float16
    scaler = make_cuda_grad_scaler(enabled=use_grad_scaler)

    total_train_t0 = time.perf_counter()
    total_steps = 0
    best_epoch = 0
    best_score = float(history[-1][args.es_metric])
    best_active_weight_cpu = active_weight.detach().cpu().clone()
    best_conv_state_cpu = {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
    best_tr_sim = last_tr_sim.clone()
    best_va_sim = last_va_sim.clone()
    no_improve = 0
    stopped_early = False
    epochs_ran = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        conv_block.train()
        emb_frozen = epoch <= cfg.freeze_emb_epochs
        active_weight.requires_grad_(not emb_frozen)
        if epoch == cfg.freeze_emb_epochs + 1 and cfg.freeze_emb_epochs > 0:
            print(f"  [Unfreeze] Unfreezing pretrained Qwen4 embeddings at epoch {epoch} (lr={cfg.emb_lr})")

        perm = rng_batch.permutation(n_train)
        prev_w = active_weight.detach().clone()
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        grad_norm_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        n_batches = 0

        for start in range(0, n_train, args.batch_size):
            end = min(start + args.batch_size, n_train)
            macro_n = end - start
            if macro_n < 32:
                continue
            idx = perm[start:end]
            optimizer.zero_grad(set_to_none=True)

            if is_cuda and train_dev_csr is not None:
                micro_bs = min(eff_micro_bs, macro_n)
                inv_macro = 1.0 / float(macro_n)
                for idx_t, b_real, l_max in iter_cuda_sorted_microbatches(
                    idx, tr_lens, micro_bs, eff_max_tokens, device, align_l=8
                ):
                    scale_w = b_real * inv_macro
                    ids_pad, mask_t, lens_t, b_y = train_dev_csr.slice_padded_batch_gpu(
                        idx_t=idx_t, l_max=l_max, include_labels=True
                    )
                    assert b_y is not None
                    z = forward_passages_qwen(
                        active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
                    )
                    m_loss = compute_loss_qwen(cfg, z, b_y, n_classes, etf_M, cosface_W)
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
            else:
                micro_bs = min(eff_micro_bs, macro_n)
                use_fixed = device.type == "mps"
                for m_idx, b_fixed, l_fixed in iter_fixed_shape_batches(
                    idx, tr_lens, micro_bs, eff_max_tokens
                ):
                    b_real = len(m_idx)
                    scale_w = b_real / float(macro_n)
                    ids_pad, mask_t, lens_t, b_y = slice_csr_padded_batch(
                        tr_flat, tr_off, tr_y, m_idx, 0, device,
                        fixed_b=b_fixed if use_fixed else None,
                        fixed_l=l_fixed if use_fixed else None,
                    )
                    assert b_y is not None
                    z = forward_passages_qwen(
                        active_weight, conv_block, ids_pad, mask_t, lens_t, compute_dtype
                    )[:b_real]
                    m_loss = compute_loss_qwen(cfg, z, b_y, n_classes, etf_M, cosface_W)
                    scaled_loss = m_loss * scale_w
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    loss_sum_t.add_(m_loss.detach().float(), alpha=scale_w)
                    del ids_pad, mask_t, lens_t, b_y, z, m_loss, scaled_loss
                    if args.mps_cache_limit_gb > 0.0:
                        empty_device_cache(device, args.mps_cache_limit_gb)

            if use_grad_scaler:
                scaler.unscale_(optimizer)

            active_grad_params = [p for p in all_opt_params if p.grad is not None]
            if args.grad_clip > 0.0 and active_grad_params:
                gn_t = torch.nn.utils.clip_grad_norm_(active_grad_params, args.grad_clip)
                grad_norm_sum_t.add_(gn_t.detach().float())

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            n_batches += 1
            total_steps += 1

        if is_cuda:
            torch.cuda.synchronize()
        epochs_ran = epoch
        step_time = time.perf_counter() - t0
        loss_sum = float(loss_sum_t.item())
        grad_norm_sum = float(grad_norm_sum_t.item())
        with torch.no_grad():
            upd_norm = float((active_weight.detach() - prev_w).norm().item())
            del prev_w

        prev_tr_cent, last_tr_sim, last_va_sim = evaluate_epoch(
            epoch_idx=epoch,
            train_obj_loss=loss_sum / max(1, n_batches),
            grad_norm=grad_norm_sum / max(1, n_batches),
            update_norm=upd_norm,
            step_time=step_time,
            prev_train_centroids=prev_tr_cent,
        )

        curr_score = float(history[-1][args.es_metric])
        if curr_score > best_score + args.min_delta:
            best_score = curr_score
            best_epoch = epoch
            best_active_weight_cpu = active_weight.detach().cpu().clone()
            best_conv_state_cpu = {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()}
            best_tr_sim = last_tr_sim.clone()
            best_va_sim = last_va_sim.clone()
            no_improve = 0
            print(f"    -> [BEST] {args.es_metric}={best_score*100:.2f}% @ epoch {best_epoch}")
        elif use_es:
            no_improve += 1
            print(
                f"    -> [no_improve {no_improve}/{args.patience}] "
                f"curr={curr_score*100:.2f}% vs best={best_score*100:.2f}% (ep {best_epoch})"
            )
            if no_improve >= args.patience:
                stopped_early = True
                print(f"  Early stopping at epoch {epoch} — restoring best weights from epoch {best_epoch}")
                break

    total_train_time = time.perf_counter() - total_train_t0
    final_active_cpu = best_active_weight_cpu if use_es else active_weight.detach().cpu().clone()
    final_conv = PretrainedResidualConvECABlock(
        embed_dim=embed_dim,
        conv_type=cfg.conv_config,
        eca_mode=cfg.eca_mode,
        eca_kernel_size=cfg.eca_kernel_size,
        eca_scale=cfg.eca_scale,
        zero_init_bias=True,
    )
    final_conv.load_state_dict(best_conv_state_cpu if use_es else {k: v.detach().cpu().clone() for k, v in conv_block.state_dict().items()})
    final_conv.eval()

    del active_weight, conv_block, optimizer, cosface_W
    empty_device_cache(device)

    # Full 4-axis evaluation on best checkpoint
    print(f"\n  Running full-split evaluation for {run_stem} (best ep={best_epoch})...")
    final_active_eval = final_active_cpu.to(device)
    final_conv_eval = final_conv.to(device)

    z_va, y_va = encode_split_qwen(
        final_active_eval, final_conv_eval, val_csr, eff_eval_bs,
        compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb, dev_csr=val_dev_csr,
    )
    y_va_np = y_va.numpy()
    z_off, y_off_np = None, None
    if official_val_csr is not None:
        z_off, y_off = encode_split_qwen(
            final_active_eval, final_conv_eval, official_val_csr, eff_eval_bs,
            compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb, dev_csr=off_dev_csr,
        )
        y_off_np = y_off.numpy()
    z_tr, y_tr = encode_split_qwen(
        final_active_eval, final_conv_eval, train_csr, eff_eval_bs,
        compute_dtype, eff_eval_max_tokens, args.mps_cache_limit_gb, dev_csr=train_dev_csr,
    )

    final_tr_cent = compute_centroids_from_encoded(z_tr, y_tr, n_classes)
    final_va_cent = compute_centroids_from_encoded(z_va, y_va, n_classes)
    final_va_sim = final_va_cent @ final_va_cent.T
    final_va_sim_summary = summarize_sim_np(final_va_sim.numpy(), pair_masks_np, model_to_idx)
    _, final_align = compute_cross_alignment(final_tr_cent, final_va_cent, models)
    minority6_align = float(np.mean([final_align["self_sim_by_model"][models[i]] for i in minority_idxs]))

    val_cent_metrics = evaluate_scores_4axis(
        (z_va @ final_tr_cent.T).numpy(), y_va_np, models, minority_idxs, majority_idxs
    )
    off_cent_metrics = (
        evaluate_scores_4axis(
            (z_off @ final_tr_cent.T).numpy(), y_off_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None
        else None
    )

    val_etf_metrics = off_etf_metrics = None
    if etf_M_cpu is not None:
        val_etf_metrics = evaluate_scores_4axis(
            (z_va @ etf_M_cpu).numpy(), y_va_np, models, minority_idxs, majority_idxs
        )
        if z_off is not None and y_off_np is not None:
            off_etf_metrics = evaluate_scores_4axis(
                (z_off @ etf_M_cpu).numpy(), y_off_np, models, minority_idxs, majority_idxs
            )

    val_probe_metrics = off_probe_metrics = None
    probe_best_epoch = None
    if not args.skip_linear_probe:
        probe_head, probe_best_epoch, _ = train_linear_probe(
            z_train=z_tr, y_train=y_tr, z_val=z_va, y_val=y_va, n_classes=n_classes,
            epochs=args.probe_epochs, batch_size=args.batch_size, lr=args.probe_lr,
            weight_decay=args.probe_weight_decay, patience=args.probe_patience, seed=args.seed,
        )
        with torch.no_grad():
            va_probe_logits = probe_head(z_va).numpy()
            off_probe_logits = probe_head(z_off).numpy() if z_off is not None else None
        val_probe_metrics = evaluate_scores_4axis(
            va_probe_logits, y_va_np, models, minority_idxs, majority_idxs
        )
        if off_probe_logits is not None and y_off_np is not None:
            off_probe_metrics = evaluate_scores_4axis(
                off_probe_logits, y_off_np, models, minority_idxs, majority_idxs
            )
        ext_dir = args.out_dir / "extension"
        ext_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "source_embedder": out_ckpt.name,
                "model_id": cfg.model_id,
                "loss_key": cfg.loss_key,
                "best_epoch": probe_best_epoch,
                "val_balanced_acc": val_probe_metrics["balanced_acc"],
                "val_macro_f1": val_probe_metrics["macro_f1"],
                "official_val_balanced_acc": off_probe_metrics["balanced_acc"] if off_probe_metrics else None,
                "linear_state_dict": probe_head.state_dict(),
            },
            ext_dir / f"{run_stem}_linear_probe.pt",
        )

    del z_tr, y_tr, z_va, y_va, z_off, final_active_eval, final_conv_eval
    if owns_dev_csrs:
        del train_dev_csr, val_dev_csr, off_dev_csr, dev_csrs
    empty_device_cache(device)
    gc.collect()

    print(f"  --- Evaluation Summary: {run_stem} (best ep={best_epoch}) ---")
    print(
        f"    Nearest Centroid: Val Top-1={val_cent_metrics['top1_acc']*100:.2f}% | "
        f"Val F1={val_cent_metrics['macro_f1']*100:.2f}% | "
        f"Val Bal={val_cent_metrics['balanced_acc']*100:.2f}% | "
        f"Val ETF RMS={final_va_sim_summary['etf_rms']:.4f} | SibCos={final_va_sim_summary['sib_mean']:.4f}"
        + (
            f" | Off-Val F1={off_cent_metrics['macro_f1']*100:.2f}% "
            f"Bal={off_cent_metrics['balanced_acc']*100:.2f}%"
            if off_cent_metrics else ""
        )
    )
    if val_probe_metrics is not None:
        print(
            f"    Linear Probe    : Val F1={val_probe_metrics['macro_f1']*100:.2f}% | "
            f"Val Bal={val_probe_metrics['balanced_acc']*100:.2f}%"
            + (
                f" | Off-Val Bal={off_probe_metrics['balanced_acc']*100:.2f}%"
                if off_probe_metrics else ""
            )
        )

    # Save compact active-only checkpoint (~500 MB instead of 2.0 GB full 248K x 2048 table)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    conv_cfg_dict = final_conv.config_dict()
    summary_record: Dict[str, Any] = {
        "run_stem": run_stem,
        "model_id": cfg.model_id,
        "loss_key": cfg.loss_key,
        "conv_config": cfg.conv_config,
        "eca_mode": cfg.eca_mode,
        "eca_kernel_size": conv_cfg_dict["eca_kernel_size"],
        "eca_scale": cfg.eca_scale,
        "conv_num_params": conv_cfg_dict["num_parameters"],
        "embed_dim": embed_dim,
        "vocab_size": vocab_size,
        "active_token_count": int(len(active_token_ids)),
        "emb_lr": cfg.emb_lr,
        "emb_wd": cfg.emb_wd,
        "head_lr": cfg.head_lr,
        "conv_lr": cfg.conv_lr,
        "eca_lr": cfg.eca_lr,
        "freeze_emb_epochs": cfg.freeze_emb_epochs,
        "best_epoch": best_epoch if use_es else epochs_ran,
        "epochs_ran": epochs_ran,
        "train_time_sec": total_train_time,
        "val_sim_summary": final_va_sim_summary,
        "train_val_align": final_align,
        "minority6_align": minority6_align,
        "eval_centroid_val": val_cent_metrics,
        "eval_centroid_official_val": off_cent_metrics,
        "eval_etf_val": val_etf_metrics,
        "eval_etf_official_val": off_etf_metrics,
        "eval_linear_probe_val": val_probe_metrics,
        "eval_linear_probe_official_val": off_probe_metrics,
        "linear_probe_best_epoch": probe_best_epoch,
        "history": history,
    }

    checkpoint: Dict[str, Any] = {
        "experiment": "experiment_5_qwen4_eca",
        "model_id": cfg.model_id,
        "tokenizer_name": cfg.model_id,
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "active_token_ids": active_token_ids,
        "active_weight": final_active_cpu.half() if args.save_fp16_ckpt else final_active_cpu,
        "active_weight_dtype": "fp16" if args.save_fp16_ckpt else "fp32",
        "conv1d_state_dict": final_conv.cpu().state_dict(),
        "conv1d_config": conv_cfg_dict,
        "train_centroids": final_tr_cent,
        "etf_matrix": etf_M_cpu,
        "models": models,
        "loss_key": cfg.loss_key,
        "best_epoch": best_epoch if use_es else epochs_ran,
        "epochs_ran": epochs_ran,
        "seed": args.seed,
        "split_stats": split_stats,
        "history": history,
        "summary_record": summary_record,
    }
    torch.save(checkpoint, out_ckpt)
    print(f"Saved checkpoint to {out_ckpt} ({out_ckpt.stat().st_size / 1e6:.1f} MB)")
    return summary_record


def write_qwen_reports(
    records: List[Dict[str, Any]],
    out_plots_dir: Path,
    report_prefix: str,
) -> Tuple[Path, Path, Path]:
    out_plots_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_plots_dir / f"{report_prefix}_summary.json"
    csv_path = out_plots_dir / f"{report_prefix}_summary.csv"
    md_path = out_plots_dir / f"{report_prefix}_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    rows = []
    for r in records:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        rows.append({
            "run_stem": r["run_stem"],
            "model_id": r["model_id"],
            "loss_key": r["loss_key"],
            "conv_config": r["conv_config"],
            "eca_mode": r["eca_mode"],
            "eca_kernel_size": r["eca_kernel_size"],
            "eca_scale": r["eca_scale"],
            "conv_num_params": r["conv_num_params"],
            "emb_lr": r["emb_lr"],
            "conv_lr": r["conv_lr"],
            "eca_lr": r["eca_lr"],
            "head_lr": r["head_lr"],
            "best_epoch": r["best_epoch"],
            "epochs_ran": r["epochs_ran"],
            "train_time_sec": r["train_time_sec"],
            "val_top1_cent": c_va["top1_acc"],
            "val_macro_f1_cent": c_va["macro_f1"],
            "val_bal_acc_cent": c_va["balanced_acc"],
            "off_macro_f1_cent": c_off.get("macro_f1"),
            "off_bal_acc_cent": c_off.get("balanced_acc"),
            "val_etf_rms": va_s["etf_rms"],
            "val_sib_mean": va_s["sib_mean"],
            "lab6_acc": c_va["lab6_acc"],
            "within_fam_acc": c_va["within_fam_acc"],
            "high_sim_pair_acc": c_va["high_sim_pair_acc"],
            "minority6_acc": c_va["minority6_acc"],
            "minority6_f1": c_va["minority6_f1"],
            "align_mean": al["self_sim_mean"],
            "align_min": al["self_sim_min"],
            "align_top1_hits": al["top1_hits"],
        })
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    sorted_recs = sorted(records, key=lambda x: x["eval_centroid_val"]["balanced_acc"], reverse=True)
    lines = [
        "# Experiment #5 Extension — Pretrained Qwen4-35B-A3B Embedding + Residual Conv1D + ECA",
        "",
        "| Run | Loss | Conv + ECA | EmbLR / ConvLR / EcaLR | Ep | Val Top-1 | Val F1 | Val Bal-Acc | Off-Val Bal | Val ETF RMS | Sib Cos | Min-6 Acc | Align (Min) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted_recs:
        c_va = r["eval_centroid_val"]
        c_off = r["eval_centroid_official_val"] or {}
        va_s = r["val_sim_summary"]
        al = r["train_val_align"]
        lines.append(
            f"| `{r['run_stem']}` | `{r['loss_key']}` | `{r['conv_config']}` + `{r['eca_mode']}`(k={r['eca_kernel_size']}) | "
            f"`{r['emb_lr']:.0e}` / `{r['conv_lr']:.0e}` / `{r['eca_lr']:.0e}` | "
            f"{r['best_epoch']}/{r['epochs_ran']} | {_fmt_pct(c_va['top1_acc'])} | "
            f"{_fmt_pct(c_va['macro_f1'])} | **{_fmt_pct(c_va['balanced_acc'])}** | "
            f"{_fmt_pct(c_off.get('balanced_acc'))} | {va_s['etf_rms']:.4f} | {va_s['sib_mean']:.4f} | "
            f"{_fmt_pct(c_va['minority6_acc'])} | {al['self_sim_mean']:+.3f} ({al['self_sim_min']:+.3f}, {al['top1_hits']}/18) |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pretrained Qwen4-35B-A3B tokenizer + embedding layer (minimal LR) with "
            "full-LR Residual Conv1D + Additive ECA."
        )
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID to extract tokenizer + embed_tokens from (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Optional Hugging Face token (defaults to HF_TOKEN env var).",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=[g.group_id for g in QWEN_ECA_GROUPS] + ["core", "all"],
        default=["core"],
        help="Conv1D+ECA groups to run (default: core = dw_k3_eca_in + dw_k3_eca_post).",
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=list(LOSS_CHOICES) + ["all"],
        default=["cosface"],
        help="Losses to train (default: cosface; use 'all' for cosface + etf_dr_cosface).",
    )
    parser.add_argument("--emb-lr", type=float, default=DEFAULT_EMB_LR, help="Minimal LR for pretrained Qwen4 embeddings (default: 1e-4).")
    parser.add_argument("--emb-wd", type=float, default=DEFAULT_EMB_WD, help="Weight decay for pretrained embeddings (default: 1e-4).")
    parser.add_argument("--head-lr", type=float, default=DEFAULT_HEAD_LR, help="Full LR for CosFace prototype head W (default: 1e-2).")
    parser.add_argument("--conv-lr", type=float, default=None, help="Optional override for Conv1D LR (default: group-specific).")
    parser.add_argument("--eca-lr", type=float, default=None, help="Optional override for ECA LR (default: 1e-2).")
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--eca-kernel-size", type=int, default=0, help="0 = adaptive odd formula (k=7 for D=2048).")
    parser.add_argument(
        "--eca-scale",
        type=float,
        default=DEFAULT_ECA_SCALE,
        help="Sigmoid gate scale (default: 2.0 -> starts at 1.0 identity; 1.0 = canonical (0,1)).",
    )
    parser.add_argument(
        "--freeze-emb-epochs",
        type=int,
        default=0,
        help="Optional warmup epochs with frozen pretrained embeddings before unfreezing at --emb-lr (default: 0 = train jointly from ep 1).",
    )
    parser.add_argument("--cosface-scale", type=float, default=DEFAULT_COSFACE_SCALE)
    parser.add_argument("--cosface-margin", type=float, default=DEFAULT_COSFACE_MARGIN)
    parser.add_argument("--etf-dr-weight", type=float, default=DEFAULT_ETF_DR_WEIGHT)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--min-delta", type=float, default=DEFAULT_MIN_DELTA)
    parser.add_argument(
        "--es-metric",
        type=str.lower,
        choices=["val_passage_macro_f1", "val_passage_balanced_acc", "val_passage_top1_acc"],
        default="val_passage_balanced_acc",
        help="Early stopping metric (default: val_passage_balanced_acc to match competition metric).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--micro-batch-size", type=int, default=0, help="0 = auto (512 on CUDA).")
    parser.add_argument("--max-tokens-per-microbatch", type=int, default=0, help="0 = auto scaled to embed_dim (~48K for D=2048).")
    parser.add_argument("--eval-batch-size", type=int, default=0, help="0 = auto (1024 on CUDA).")
    parser.add_argument("--eval-max-tokens", type=int, default=0, help="0 = auto (~96K for D=2048).")
    parser.add_argument("--mps-cache-limit-gb", type=float, default=DEFAULT_MPS_CACHE_LIMIT_GB)
    parser.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument("--dtype", type=str.lower, choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", type=str.lower, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--no-preload-gpu", action="store_true")
    parser.add_argument("--keep-hf-shard", action="store_true", help="Keep downloaded ~3-4 GB HF shard on disk after extracting embeddings.")
    parser.add_argument("--save-fp16-ckpt", action="store_true", help="Save active_weight in fp16 inside checkpoint (~250 MB vs ~500 MB).")
    parser.add_argument("--probe-epochs", type=int, default=30)
    parser.add_argument("--probe-patience", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--probe-weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-linear-probe", action="store_true")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--val-mode", choices=["prompt_group", "official"], default="prompt_group")
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out-plots-dir", type=Path, default=PLOTS_DIR)
    parser.add_argument("--report-prefix", type=str, default="experiment_5_qwen4_eca")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_plan(args: argparse.Namespace) -> List[Tuple[QwenECAGroup, QwenRunConfig]]:
    selected_groups: List[QwenECAGroup] = []
    for g_name in args.groups:
        if g_name == "all":
            for g in QWEN_ECA_GROUPS:
                if g not in selected_groups:
                    selected_groups.append(g)
        elif g_name == "core":
            for g in QWEN_ECA_GROUPS:
                if g.tier == "core" and g not in selected_groups:
                    selected_groups.append(g)
        else:
            g = GROUP_MAP[g_name]
            if g not in selected_groups:
                selected_groups.append(g)

    selected_losses: List[str] = []
    for l_name in args.losses:
        if l_name == "all":
            for l in LOSS_CHOICES:
                if l not in selected_losses:
                    selected_losses.append(l)
        elif l_name not in selected_losses:
            selected_losses.append(l_name)

    plan: List[Tuple[QwenECAGroup, QwenRunConfig]] = []
    for g in selected_groups:
        for loss_key in selected_losses:
            cfg = QwenRunConfig(
                model_id=args.model_id,
                loss_key=loss_key,
                conv_config=g.conv_config,
                eca_mode=g.eca_mode,
                eca_kernel_size=args.eca_kernel_size,
                eca_scale=args.eca_scale,
                emb_lr=args.emb_lr,
                emb_wd=args.emb_wd,
                head_lr=args.head_lr,
                conv_lr=float(args.conv_lr if args.conv_lr is not None else g.conv_lr),
                eca_lr=float(args.eca_lr if args.eca_lr is not None else g.eca_lr),
                weight_decay=args.weight_decay,
                freeze_emb_epochs=args.freeze_emb_epochs,
                cosface_scale=args.cosface_scale,
                cosface_margin=args.cosface_margin,
                etf_dr_weight=args.etf_dr_weight,
            )
            plan.append((g, cfg))
    return plan


def main() -> None:
    args = parse_args()
    args.skip_existing = not args.force
    plan = resolve_plan(args)

    preview_dim = 2048
    k_preview = args.eca_kernel_size if args.eca_kernel_size > 0 else compute_eca_kernel_size(preview_dim)
    print(f"\nExperiment #5 Pretrained Qwen4 + Conv1D + ECA Plan ({len(plan)} run(s)):")
    print(f"  Model ID : {args.model_id} (expected D=2048, adaptive ECA k={k_preview}, gate_scale={args.eca_scale})")
    print(f"  LRs      : emb_lr={args.emb_lr} (wd={args.emb_wd}) | head_lr={args.head_lr} | freeze_emb_epochs={args.freeze_emb_epochs}")
    for i, (g, cfg) in enumerate(plan, 1):
        blk = PretrainedResidualConvECABlock(
            preview_dim, cfg.conv_config, cfg.eca_mode, cfg.eca_kernel_size, cfg.eca_scale
        )
        stem = build_qwen_run_stem(cfg, args, preview_dim)
        print(
            f"  {i:2d} | {g.group_id:18s} | {cfg.loss_key:14s} | {blk.num_parameters():10,d} params | "
            f"conv_lr={cfg.conv_lr:.0e} eca_lr={cfg.eca_lr:.0e} | {stem}"
        )

    if args.dry_run:
        print("\n[DRY RUN] Exiting without downloading weights or training.")
        return

    cache = load_or_build_pretrained_cache(
        model_id=args.model_id,
        data_path=args.data_path,
        cache_dir=args.out_dir / ".cache",
        val_mode=args.val_mode,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        use_cache=not args.no_cache,
        hf_token=args.hf_token,
        cleanup_shard=not args.keep_hf_shard,
        explicit_cache_path=args.cache_path,
    )

    dev_csrs: Optional[Dict[str, Optional[DeviceCSR]]] = None
    primary_dev = resolve_device(args.device, uses_conv=True)
    if primary_dev.type == "cuda" and not args.no_preload_gpu:
        dev_csrs = preload_device_csrs(cache, primary_dev)

    records = []
    for i, (g, cfg) in enumerate(plan, 1):
        print(f"\n>>> Qwen4 Run {i}/{len(plan)} [{g.group_id} | {cfg.loss_key}]: {g.layer_desc}")
        records.append(run_qwen_experiment(cfg, args, cache, dev_csrs=dev_csrs))

    json_path, csv_path, md_path = write_qwen_reports(
        records, args.out_plots_dir, args.report_prefix
    )
    print("\nSaved Qwen4 Pretrained ECA outputs:")
    print(f"  - Report : {md_path}")
    print(f"  - CSV    : {csv_path}")
    print(f"  - JSON   : {json_path}")


if __name__ == "__main__":
    main()
