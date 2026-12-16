# Experiment #5 Extension — Residual Unidirectional & Bidirectional LSTM Sweep (All 12 Models)

- **Hardware / Precision**: NVIDIA L4 (23 GB VRAM), native `bf16`, GPU-resident `DeviceCSR` (`207.9 MB` preloaded onto CUDA).
- **Split**: `aggregated_train.csv` — `296,947` train / `68,605` unseen-prompt val / `539` official-val (`val_mode=prompt_group`, `val_frac=0.2`, `split_seed=42`).
- **Baselines**: Exp #4 Mean `cosface` Val Bal Acc = `47.74%` (`0.454` LB) | Exp #5 `Conv1d(768,768,k=3,groups=768)` + `cosface` Val Bal Acc = `47.79%`, Off-Val Bal Acc = `48.23%` (`0.458` LB).

## Leaderboard (Sorted by Nearest Centroid Val Balanced Accuracy)

| Rank | Direction | Layers & Width | Dropout | Emb LR / LSTM LR | LSTM Params | Loss | Best Ep | Val Top-1 | Val Macro-F1 | Val Bal Acc | Δ vs Conv1D | Off-Val Bal Acc | Frozen ETF Val Bal | Linear Probe Val Bal |
|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `bilstm` | 1L `768→256→BiLSTM(256)→768` | 0.1 | `1e-02` / `1e-03` | 1,643,520 | `cosface` | 4/9 | 48.35% | 44.60% | **46.54%** | -1.25pp | 47.84% | — | 46.66% |
| 2 | `lstm` | 1L `768→256→LSTM(256)→768` | 0.1 | `1e-02` / `1e-03` | 920,576 | `cosface` | 4/9 | 48.03% | 44.46% | **46.31%** | -1.48pp | 48.21% | — | 46.21% |
| 3 | `bilstm` | 1L `768→128→BiLSTM(128)→768` | 0.0 | `1e-02` / `1e-03` | 560,000 | `cosface` | 4/9 | 47.92% | 44.19% | **46.10%** | -1.69pp | 46.53% | — | 46.36% |
| 4 | `lstm` | 1L `768→128→LSTM(128)→768` | 0.0 | `1e-02` / `1e-03` | 329,600 | `cosface` | 4/9 | 47.52% | 43.83% | **45.78%** | -2.01pp | 48.21% | — | 46.34% |
| 5 | `bilstm` | 2L `768→128→BiLSTM(128)→768` | 0.1 | `1e-02` / `5e-04` | 955,264 | `cosface` | 6/11 | 47.66% | 44.32% | **45.58%** | -2.21pp | 47.10% | — | 46.19% |
| 6 | `bilstm` | 1L `768→256→BiLSTM(256)→768` | 0.1 | `1e-02` / `1e-03` | 1,643,520 | `etf_dr_cosface` | 6/11 | 46.67% | 44.03% | **44.85%** | -2.94pp | 46.37% | 43.75% | 44.53% |
| 7 | `lstm` | 2L `768→128→LSTM(128)→768` | 0.1 | `1e-02` / `5e-04` | 461,696 | `cosface` | 7/12 | 46.77% | 43.43% | **44.79%** | -3.00pp | 44.87% | — | 45.46% |
| 8 | `lstm` | 1L `768→256→LSTM(256)→768` | 0.1 | `1e-02` / `1e-03` | 920,576 | `etf_dr_cosface` | 5/10 | 46.08% | 43.35% | **44.51%** | -3.28pp | 45.07% | 44.29% | 44.54% |
| 9 | `bilstm` | 1L `768→128→BiLSTM(128)→768` | 0.0 | `1e-02` / `1e-03` | 560,000 | `etf_dr_cosface` | 5/10 | 46.08% | 43.14% | **44.45%** | -3.34pp | 45.98% | 44.00% | 44.73% |
| 10 | `lstm` | 1L `768→128→LSTM(128)→768` | 0.0 | `1e-02` / `1e-03` | 329,600 | `etf_dr_cosface` | 4/9 | 45.17% | 42.35% | **43.73%** | -4.06pp | 42.66% | 44.21% | 45.03% |
| 11 | `bilstm` | 2L `768→128→BiLSTM(128)→768` | 0.1 | `1e-02` / `5e-04` | 955,264 | `etf_dr_cosface` | 8/13 | 45.65% | 42.96% | **43.69%** | -4.10pp | 47.66% | 43.40% | 44.24% |
| 12 | `lstm` | 2L `768→128→LSTM(128)→768` | 0.1 | `1e-02` / `5e-04` | 461,696 | `etf_dr_cosface` | 7/12 | 44.45% | 41.58% | **42.90%** | -4.89pp | 43.55% | 43.65% | 44.46% |
