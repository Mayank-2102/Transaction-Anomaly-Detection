"""
End-to-end training pipeline.

Steps:
  1. Load data (real Kaggle CSV if present, else synthetic).
  2. Stratified train/val/test split.
  3. Train AE on normal-class train rows only.
  4. Compute AE reconstruction error for every row in every split.
  5. Train two XGBoost models on train+val:
       baseline_xgb : raw features
       hybrid_xgb   : raw features + recon_error
  6. Compare on the held-out test set:
       - AUROC, PR-AUC
       - False positives at MATCHED RECALL (the headline number)
  7. Run SHAP on the hybrid model; save plots and importance ranking.
  8. Save metrics.json + figures.

Run:
    python -m src.train_pipeline
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .autoencoder import TrainConfig, reconstruction_error, train_autoencoder
from .data import load_data, preprocess
from .explain import explain_individual, explain_model
from .models import compare_at_matched_recall, make_xgb
from .plots import (
    plot_pr,
    plot_recon_error_distribution,
    plot_roc,
    plot_training_curves,
)


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def main(
    target_recall: float = 0.85,
    ae_epochs: int = 20,
    seed: int = 42,
    use_real_csv: bool = False,
) -> dict:
    FIG.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    t0 = time.time()
    print("=" * 60)
    print("1) Loading data")
    df = load_data(use_real=use_real_csv)
    print(f"   shape={df.shape}, fraud rate={df['Class'].mean():.5f}")

    X, y, scaler, feature_names = preprocess(df)

    print("\n2) Train/val/test split (stratified)")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.1, stratify=y_trainval, random_state=seed
    )
    print(
        f"   train={X_train.shape}, val={X_val.shape}, test={X_test.shape}\n"
        f"   train fraud={y_train.sum()}, val fraud={y_val.sum()}, "
        f"test fraud={y_test.sum()}"
    )

    # -----------------------------------------------------------------
    # 3) Autoencoder on normal-class train rows
    # -----------------------------------------------------------------
    print("\n3) Training autoencoder on NORMAL train rows only")
    X_train_normal = X_train[y_train == 0]
    print(f"   normal rows for AE training: {X_train_normal.shape[0]}")
    ae_cfg = TrainConfig(epochs=ae_epochs, seed=seed)
    ae, history = train_autoencoder(X_train_normal, ae_cfg)
    torch.save(ae.state_dict(), MODELS / "autoencoder.pt")
    plot_training_curves(history, FIG / "ae_training_curves.png")

    # -----------------------------------------------------------------
    # 4) Reconstruction error for every row
    # -----------------------------------------------------------------
    print("\n4) Computing reconstruction error on all splits")
    err_train = reconstruction_error(ae, X_train)
    err_val = reconstruction_error(ae, X_val)
    err_test = reconstruction_error(ae, X_test)

    plot_recon_error_distribution(
        err_test[y_test == 0],
        err_test[y_test == 1],
        FIG / "recon_error_dist_test.png",
    )

    # Quick AE-only AUROC just to confirm the AE feature carries signal
    from sklearn.metrics import roc_auc_score
    ae_only_auroc = roc_auc_score(y_test, err_test)
    print(f"   AE-only AUROC on test (sanity check): {ae_only_auroc:.4f}")

    # -----------------------------------------------------------------
    # 5) XGBoost baseline + hybrid
    # -----------------------------------------------------------------
    print("\n5) Training XGBoost models")
    X_trainval_raw = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    err_trainval = np.concatenate([err_train, err_val])

    scale_pos_weight = (y_trainval == 0).sum() / max((y_trainval == 1).sum(), 1)
    print(f"   scale_pos_weight={scale_pos_weight:.1f}")

    # baseline
    base_xgb = make_xgb(scale_pos_weight=scale_pos_weight, seed=seed)
    base_xgb.fit(X_trainval_raw, y_trainval)

    # hybrid: raw + AE error as an extra column
    X_trainval_hyb = np.column_stack([X_trainval_raw, err_trainval])
    X_test_hyb = np.column_stack([X_test, err_test])
    hyb_xgb = make_xgb(scale_pos_weight=scale_pos_weight, seed=seed)
    hyb_xgb.fit(X_trainval_hyb, y_trainval)

    joblib.dump(base_xgb, MODELS / "xgb_baseline.joblib")
    joblib.dump(hyb_xgb, MODELS / "xgb_hybrid.joblib")
    joblib.dump(scaler, MODELS / "scaler.joblib")

    # -----------------------------------------------------------------
    # 6) Test-set evaluation
    # -----------------------------------------------------------------
    print("\n6) Evaluating on held-out test set")
    base_scores = base_xgb.predict_proba(X_test)[:, 1]
    hyb_scores = hyb_xgb.predict_proba(X_test_hyb)[:, 1]

    base_rep, hyb_rep, fp_reduction = compare_at_matched_recall(
        y_test, base_scores, hyb_scores, target_recall=target_recall
    )

    # Sweep across operating points so the comparison isn't a single-point fluke
    sweep = []
    for tr in [0.70, 0.75, 0.80, 0.85, 0.90]:
        b, h, fpr = compare_at_matched_recall(y_test, base_scores, hyb_scores, tr)
        sweep.append(
            {
                "target_recall": tr,
                "matched_recall": b.matched_recall,
                "fp_baseline": b.fp,
                "fp_hybrid": h.fp,
                "fp_reduction_pct": fpr,
                "precision_baseline": b.precision,
                "precision_hybrid": h.precision,
            }
        )
    print("\n   FP reduction across operating points:")
    for s in sweep:
        print(
            f"     target_recall={s['target_recall']:.2f}  "
            f"matched={s['matched_recall']:.4f}  "
            f"FP {s['fp_baseline']:>5d} -> {s['fp_hybrid']:>5d}  "
            f"({s['fp_reduction_pct']:+.1f}%)"
        )

    print(f"\n   ----- at matched recall ({base_rep.matched_recall:.4f}) -----")
    print(f"   baseline: AUROC={base_rep.auroc:.4f}  "
          f"PR-AUC={base_rep.pr_auc:.4f}  FP={base_rep.fp}  "
          f"precision={base_rep.precision:.4f}")
    print(f"   hybrid  : AUROC={hyb_rep.auroc:.4f}  "
          f"PR-AUC={hyb_rep.pr_auc:.4f}  FP={hyb_rep.fp}  "
          f"precision={hyb_rep.precision:.4f}")
    print(f"   ==> false-positive reduction: {fp_reduction:+.1f}%")

    plot_roc(
        {"baseline": (y_test, base_scores), "hybrid": (y_test, hyb_scores)},
        FIG / "roc_compare.png",
    )
    plot_pr(
        {"baseline": (y_test, base_scores), "hybrid": (y_test, hyb_scores)},
        FIG / "pr_compare.png",
    )

    # -----------------------------------------------------------------
    # 7) SHAP on hybrid model
    # -----------------------------------------------------------------
    print("\n7) SHAP analysis on hybrid model")
    hyb_feature_names = feature_names + ["ae_recon_error"]
    # Use a sample for global plots (faster, plenty of statistical power)
    n_sample = min(5000, X_test_hyb.shape[0])
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(X_test_hyb.shape[0], size=n_sample, replace=False)
    X_sample = pd.DataFrame(X_test_hyb[sample_idx], columns=hyb_feature_names)

    importance_df, shap_values = explain_model(
        hyb_xgb, X_sample, out_dir=FIG, top_k=12
    )
    importance_df.to_csv(REPORTS / "shap_feature_importance.csv", index=False)
    print("\n   top features by mean(|SHAP|):")
    print(importance_df.head(10).to_string(index=False))

    # Waterfall plots for a few flagged fraud transactions
    fraud_in_sample = np.where(y_test[sample_idx] == 1)[0][:3]
    if len(fraud_in_sample) > 0:
        explain_individual(
            hyb_xgb, X_sample, list(fraud_in_sample.astype(int)), out_dir=FIG
        )

    # -----------------------------------------------------------------
    # 8) Persist metrics
    # -----------------------------------------------------------------
    metrics = {
        "dataset": {
            "n_rows": int(len(df)),
            "fraud_rate": float(df["Class"].mean()),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "fraud_in_test": int(y_test.sum()),
            "source": "real_kaggle_csv" if use_real_csv else "synthetic",
        },
        "autoencoder": {
            "epochs": ae_cfg.epochs,
            "final_val_loss": history["val_loss"][-1],
            "ae_only_test_auroc": float(ae_only_auroc),
        },
        "baseline_xgb": base_rep.as_dict(),
        "hybrid_xgb": hyb_rep.as_dict(),
        "comparison": {
            "target_recall": target_recall,
            "matched_recall": base_rep.matched_recall,
            "fp_reduction_pct": fp_reduction,
            "fp_baseline": base_rep.fp,
            "fp_hybrid": hyb_rep.fp,
        },
        "recall_sweep": sweep,
        "top_shap_features": importance_df.head(10).to_dict(orient="records"),
        "wall_time_seconds": time.time() - t0,
    }
    with open(REPORTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nDone in {metrics['wall_time_seconds']:.1f}s")
    print(f"   metrics  -> {REPORTS / 'metrics.json'}")
    print(f"   figures  -> {FIG}")
    print(f"   models   -> {MODELS}")
    return metrics


if __name__ == "__main__":
    main()
