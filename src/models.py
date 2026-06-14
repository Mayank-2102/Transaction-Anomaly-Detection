"""
XGBoost factory and the matched-recall comparison that produces the headline
false-positive number.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier


def make_xgb(scale_pos_weight: float = 1.0, seed: int = 42) -> XGBClassifier:
    """Identical hyperparameters for baseline and hybrid -- only the input
    feature set differs between them."""
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )


@dataclass
class ClassifierReport:
    name: str
    auroc: float
    pr_auc: float
    recall: float
    precision: float
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int

    # not serialized into metrics.json's per-model block, but handy internally
    @property
    def matched_recall(self) -> float:
        return self.recall

    def as_dict(self) -> dict:
        return asdict(self)


def _threshold_for_recall(
    y_true: np.ndarray, scores: np.ndarray, target_recall: float
) -> float:
    """Highest threshold whose recall is >= target_recall (fewest FPs that
    still meet the recall target)."""
    pos = scores[y_true == 1]
    if len(pos) == 0:
        return float(scores.max())
    # the k-th highest fraud score gives recall = k / n_pos
    sorted_pos = np.sort(pos)[::-1]
    n_pos = len(sorted_pos)
    k = int(np.ceil(target_recall * n_pos))
    k = min(max(k, 1), n_pos)
    return float(sorted_pos[k - 1])


def _report(
    name: str, y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> ClassifierReport:
    pred = (scores >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return ClassifierReport(
        name=name,
        auroc=float(roc_auc_score(y_true, scores)),
        pr_auc=float(average_precision_score(y_true, scores)),
        recall=recall,
        precision=precision,
        threshold=threshold,
        tp=tp, fp=fp, tn=tn, fn=fn,
    )


def compare_at_matched_recall(
    y_true: np.ndarray,
    base_scores: np.ndarray,
    hyb_scores: np.ndarray,
    target_recall: float = 0.85,
) -> Tuple[ClassifierReport, ClassifierReport, float]:
    """Fix each model's threshold to hit ~target_recall, then compare FPs.

    Returns (baseline_report, hybrid_report, fp_reduction_pct).
    """
    y_true = np.asarray(y_true)
    base_thr = _threshold_for_recall(y_true, base_scores, target_recall)
    hyb_thr = _threshold_for_recall(y_true, hyb_scores, target_recall)

    base_rep = _report("baseline_xgb", y_true, base_scores, base_thr)
    hyb_rep = _report("hybrid_ae+xgb", y_true, hyb_scores, hyb_thr)

    if base_rep.fp > 0:
        fp_reduction = 100.0 * (base_rep.fp - hyb_rep.fp) / base_rep.fp
    else:
        fp_reduction = 0.0

    return base_rep, hyb_rep, fp_reduction
