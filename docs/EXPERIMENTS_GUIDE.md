# Conducting Comparative Active Learning Experiments

1. Create a project and upload a multi-class dataset containing at least 30+ images across `train_pool`, `val`, and `test` (with folder labels or `manifest.csv` so `val`/`test` evaluation metrics can be measured cleanly).
2. Navigate to **Strategy Comparison** (`/experiments`).
3. Choose **5-Strategy Comparison** (`Random`, `Uncertainty`, `Diversity`, `QBC`, `Hybrid`) or **Hybrid Ablation Study** (`Complete Hybrid`, `w/o Uncertainty`, `w/o Diversity`, `w/o QBC`).
4. Configure the identical initial fraction (e.g., `0.20`), number of AL rounds, budget per round, backbone, and epochs.
5. Launch **Execute Benchmark Suite**. Every strategy starts from the exact same initial labeled subset and evaluates on the identical untouched test split.
6. Inspect the **Macro F1 vs Annotation Budget** learning curve and export results as CSV or JSON from **Research Analytics**.
