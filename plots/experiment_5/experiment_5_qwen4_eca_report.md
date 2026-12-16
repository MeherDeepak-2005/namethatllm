# Experiment #5 Extension — Pretrained Qwen4-35B-A3B Embedding + Residual Conv1D + ECA

| Run | Loss | Conv + ECA | EmbLR / ConvLR / EcaLR | Ep | Val Top-1 | Val F1 | Val Bal-Acc | Off-Val Bal | Val ETF RMS | Sib Cos | Min-6 Acc | Align (Min) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_35b_a3b_cosface_conv_dw_k3_eca_in_k7_elr1e-4_clr0p01_e15_es5_bf16_prompt_group` | `cosface` | `dw_k3` + `inside_residual`(k=7) | `1e-04` / `1e-02` / `1e-02` | 5/10 | 49.37% | 45.95% | **47.69%** | 48.22% | 0.5074 | 0.7901 | 38.61% | +0.990 (+0.970, 18/18) |
