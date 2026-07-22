# Bearing RUL Prediction — Performance Engineering
**DS-GA 1019 · Advanced Python for Data Science · NYU, Spring 2026**

**Team:** Shengkai Yang · Xiaoning Hu · Ye Liu · Arya Lakshmanan

---

## How to Reproduce

All notebooks run on **Google Colab with NVIDIA T4 GPU**. The CSV data files must be uploaded to Google Drive at:
```
MyDrive/bearing_rul/data/temp/*.csv
```
If your Drive root is different, please update the `csv_glob` path variable at the top of each notebook accordingly.

**Note on Timing Reproducibility:** Wall-clock times vary across Colab sessions 
due to differences in GPU/CPU allocation, Drive I/O latency, and background load. 
Exact timing numbers reported in the paper reflect a single reference run on an 
NVIDIA T4 instance. Re-running the notebooks will produce the same 
**relative speedups and trends** (e.g., Stage 1 feature extraction ~64×, Stage 2 Numba ~758×), but absolute times may differ by 20 to 30 percent in either direction. Accuracy metrics (R², MSE, MAE) are 
fully deterministic given the fixed random seed (`SEED=42`) and will match exactly.

Run the notebooks in this order:

| Step | Notebook | Environment | Purpose |
|---|---|---|---|
| 1 | `stage1_Data_Pipeline & Feature_e....ipynb` | Google Colab | Stage 1 baseline vs optimized |
| 2 | `stage2_linear_regression_numba....ipynb` | Google Colab | Stage 2 baseline vs optimized |
| 3 | `stage3_dataloading_pytorch.ipynb` | Google Colab (GPU) | Stage 3 baseline vs optimized |
| 4 | `stage4_integration_benchmark.ipynb` | Google Colab (GPU) | End-to-end benchmark (775k / 2M / 5M) |
| 5 | `baseline_timing.ipynb` | Google Colab (GPU) | Unoptimized baseline total time (reference for speedup) |

**Note:** Stages 1–3 are isolated per-stage benchmarks. Stage 4 is the full integrated pipeline and is the primary reproducibility target. `baseline_timing.ipynb` provides the unoptimized reference time used in the end-to-end speedup calculation.

---

## Background

This project is motivated by predictive maintenance in **industrial rotating machinery**, where bearing failure is one of the most common causes of unplanned downtime. By predicting a bearing's Remaining Useful Life (RUL), maintenance can be scheduled proactively before failure occurs.

The dataset comes from a **lab-based bearing endurance test** (27 cycles × 8h ≈ 216 hours, 775k temperature rows sampled every 2s, Sep–Oct 2021). The health signal is the temperature difference between load and observation zones per bearing, smoothed with a Savitzky-Golay filter. RUL is a piecewise-linear label: 1.0 (healthy) until the RMS of the temperature differential exceeds the degradation threshold, then linearly decreasing to 0.0.

---

## Project Goal

This project does **not** improve model accuracy. It treats the existing pipeline as a workload and focuses entirely on **performance engineering**:

- Profile each stage to identify bottlenecks
- Implement targeted optimizations: NumPy vectorization · Numba JIT · PyTorch DataLoader
- Benchmark throughput at 775k / 2M / 5M rows
- Confirm no accuracy degradation after optimization (Stage 3 R² ≈ 0.98–0.99)
