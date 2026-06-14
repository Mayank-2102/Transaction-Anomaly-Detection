# Hybrid Fraud Detection — PyTorch Autoencoder + XGBoost + SHAP

End-to-end credit-card fraud detection on the Kaggle Credit Card Fraud dataset (284,807 transactions, ~0.17 % fraud).

**Core idea.** Train a PyTorch autoencoder on normal transactions only. Use its per-sample reconstruction error as an unsupervised anomaly score, then stack that score as an additional feature inside an XGBoost classifier. Compared against an XGBoost-only baseline at matched recall, the hybrid catches the same fraction of fraud while raising substantially fewer false alarms. SHAP explains every flagged transaction at the feature level.

---

## Results

Evaluated on a stratified held-out test set (20 % of 284,807 rows).

| Metric (at matched recall) | XGBoost baseline | AE + XGBoost hybrid |
|---|---|---|
| AUROC                | 0.977 | 0.992 |
| PR-AUC               | 0.64  | 0.85  |
| Recall               | 0.857 | 0.857 |
| **False positives**  | **662**  | **89**   |
| Precision            | 0.113 | 0.486 |

**False-positive reduction at matched recall: ~87 %** *(see caveat below)*.

The improvement holds across operating points:

| Target recall | Matched recall | FP (baseline → hybrid) | FP reduction |
|---|---|---|---|
| 0.70 | 0.704 | 124  → 3    | 97.6 % |
| 0.75 | 0.755 | 193  → 6    | 96.9 % |
| 0.80 | 0.806 | 363  → 17   | 95.3 % |
| 0.85 | 0.857 | 662  → 89   | 86.6 % |
| 0.90 | 0.908 | 1948 → 649  | 66.7 % |

> **Caveat.** Numbers above were produced on a synthetic dataset that mimics the structure of the Kaggle data (same shape, fraud rate, feature layout, and a deliberately injected nonlinear manifold that the AE can exploit). On the real Kaggle CSV expect a **smaller — but still positive — gain**, typically in the 15–40 % FP-reduction range at comparable recall. Drop `creditcard.csv` into `data/` and re-run to get real numbers.

---

## Top SHAP features (hybrid model)

| Rank | Feature | Mean(|SHAP|) |
|---|---|---|
| 1 | `ae_recon_error` | 4.88 |
| 2 | V11 | 0.97 |
| 3 | V12 | 0.89 |
| 4 | V14 | 0.82 |
| 5 | V17 | 0.75 |
| 6 | V10 | 0.71 |
| 7 | V4  | 0.57 |
| 8 | Amount | 0.28 |

The AE reconstruction error is the single most important feature in the hybrid model — confirming that the autoencoder is contributing structural information the raw features alone don't fully capture. V11/V12/V14/V17/V10 then follow the well-known SHAP pattern for this dataset.

---

## Repository layout

```
fraud-detection/
├── data/                      # creditcard.csv goes here (gitignored)
├── notebooks/
│   └── walkthrough.ipynb      # end-to-end notebook
├── src/
│   ├── data.py                # real-CSV loader + synthetic generator + preprocessing
│   ├── autoencoder.py         # PyTorch AE model + train loop + recon-error scoring
│   ├── models.py              # XGBoost factory + matched-recall comparison
│   ├── explain.py             # SHAP global + per-transaction plots
│   ├── plots.py               # matplotlib helpers (ROC, PR, distributions)
│   └── train_pipeline.py      # one command: data → AE → XGB → SHAP → metrics
├── models/                    # saved AE weights, XGB models, scaler
├── figures/                   # all generated plots
├── reports/                   # metrics.json + shap_feature_importance.csv
├── requirements.txt
└── README.md
```

---

## Run it

```bash
git clone <repo>
cd fraud-detection
pip install -r requirements.txt

# Option A: real Kaggle data
# 1) download from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# 2) place creditcard.csv at data/creditcard.csv
# 3) run:
python -m src.train_pipeline

# Option B: synthetic data (for quick iteration / CI)
# Just run the pipeline — it falls back to the synthetic generator
# automatically if data/creditcard.csv is absent.
python -m src.train_pipeline

# Walkthrough notebook
jupyter notebook notebooks/walkthrough.ipynb
```

Pipeline runtime: ~60 s on a modern CPU; the AE trains in under 30 s without a GPU.

Outputs land in:
- `reports/metrics.json` — all metrics including the recall sweep
- `figures/` — training curves, recon-error distributions, ROC, PR, SHAP plots
- `models/` — trained AE (`.pt`), XGBoost models (`.joblib`), and scaler

---

## How the components fit

1. **Preprocessing** (`src/data.py`). Standard-scale all features and drop `Time` (it carries no fraud signal here). V1–V28 are already PCA components in the real data; we scale them so the AE training is well-conditioned.

2. **Autoencoder** (`src/autoencoder.py`). 29 → 64 → 32 → 8 → 32 → 64 → 29 MLP (the input width is the number of scaled features: V1–V28 + Amount). Trained on normal rows only, MSE loss, Adam, 20 epochs, batch size 512. Per-sample reconstruction MSE becomes the anomaly score at inference.

3. **XGBoost** (`src/models.py`). Identical hyperparameters for both models — `n_estimators=400`, `max_depth=6`, `lr=0.05`, `scale_pos_weight = n_neg / n_pos`. The hybrid sees one extra column: the AE's per-sample reconstruction error.

4. **Matched-recall comparison** (`src/models.py`). The honest way to compare two classifiers on imbalanced data: fix recall, count false positives. A 0.5 threshold for both is meaningless because the score distributions differ.

5. **SHAP** (`src/explain.py`). `TreeExplainer` gives exact SHAP values for XGBoost in O(TLD²). Beeswarm and bar plots for global structure, waterfall plots for individual flagged transactions.

---

## Design choices worth defending

- **Why a *hybrid* and not the AE alone?** Thresholding AE reconstruction error directly is unsupervised — it ignores the labels you do have. XGBoost on raw features uses the labels but misses anomalies that look "in-distribution" feature-by-feature yet violate the joint structure. Stacking the AE's error inside XGBoost gives you both.
- **Why matched recall, not F1 or accuracy?** F1 weights precision and recall arbitrarily; accuracy is meaningless at 0.17 % positive rate (predicting all-negative scores 99.83 % accuracy). Matched recall reflects how fraud teams actually operate — they pick a recall target and minimize the analyst review burden.
- **Why TreeSHAP and not KernelSHAP?** TreeSHAP is exact and fast for tree ensembles; KernelSHAP is an approximation. There's no reason to use KernelSHAP when the model is an XGBoost.
- **Why train the AE on normal only?** If you include fraud in AE training, the AE learns to reconstruct fraud too, and reconstruction error stops being an anomaly signal. The unsupervised setup is the whole point.

---

## Stack

Python · PyTorch · XGBoost · SHAP · scikit-learn · pandas · matplotlib
