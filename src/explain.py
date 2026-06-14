"""
SHAP explanations for the hybrid XGBoost model.

TreeExplainer gives exact SHAP values for tree ensembles. We produce a global
beeswarm + bar plot (mean|SHAP| importance) and per-transaction waterfall plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def explain_model(
    model,
    X_sample: pd.DataFrame,
    out_dir: str | Path = ".",
    top_k: int = 12,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Global SHAP. Saves beeswarm + bar plots, returns (importance_df, shap_values)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # mean(|SHAP|) per feature -> importance ranking
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # beeswarm
    plt.figure()
    shap.summary_plot(
        shap_values, X_sample, max_display=top_k, show=False
    )
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_beeswarm.png", dpi=130, bbox_inches="tight")
    plt.close()

    # bar
    plt.figure()
    shap.summary_plot(
        shap_values, X_sample, plot_type="bar", max_display=top_k, show=False
    )
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_bar.png", dpi=130, bbox_inches="tight")
    plt.close()

    return importance_df, shap_values


def explain_individual(
    model,
    X_sample: pd.DataFrame,
    row_indices: List[int],
    out_dir: str | Path = ".",
) -> None:
    """Per-transaction waterfall plots for the given positional row indices."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.ravel(base_value)[-1])

    for idx in row_indices:
        row = X_sample.iloc[[idx]]
        sv = explainer.shap_values(row)[0]
        explanation = shap.Explanation(
            values=sv,
            base_values=base_value,
            data=row.iloc[0].values,
            feature_names=list(X_sample.columns),
        )
        plt.figure()
        shap.plots.waterfall(explanation, show=False)
        plt.tight_layout()
        plt.savefig(
            out_dir / f"shap_waterfall_idx{idx}.png", dpi=130, bbox_inches="tight"
        )
        plt.close()
