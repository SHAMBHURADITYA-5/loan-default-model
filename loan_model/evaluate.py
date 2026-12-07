"""Metrics, uncertainty, the approval cutoff and the fair-lending audit."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Ranking quality (AUC, average precision) and probability quality (Brier)."""
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def bootstrap_ci(
    stat: Callable[[np.ndarray], float], n: int, *, rounds: int = 500, seed: int = 7
) -> tuple[float, float]:
    """95% interval for `stat(row_indices)`, resampling rows with replacement."""
    rng = np.random.default_rng(seed)
    values = [stat(rng.integers(0, n, n)) for _ in range(rounds)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def auc_gap_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, **kw: int) -> dict[str, float]:
    """AUC of `a` minus AUC of `b` on the same people, with a paired 95% interval."""
    gap = roc_auc_score(y, a) - roc_auc_score(y, b)
    low, high = bootstrap_ci(
        lambda i: roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]), len(y), **kw
    )
    return {"gap": float(gap), "low": low, "high": high}


def break_even_cutoff(margin: float, loss: float) -> float:
    """Highest default probability at which a loan still pays on average.

    A good loan earns `margin` of the amount lent and a bad one loses `loss` of it, so the
    expected result is (1 - p) * margin - p * loss, which is zero at margin / (margin + loss).
    """
    if margin <= 0 or loss <= 0:
        raise ValueError("margin and loss must both be positive")
    return margin / (margin + loss)


def profit(y: np.ndarray, approve: np.ndarray, amount: np.ndarray, margin: float, loss: float):
    """Total profit from the approved loans, in the currency of `amount`."""
    result = np.where(y == 1, -loss, margin) * amount
    return float(result[approve].sum())


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Predicted against actual default rate in equal-sized groups."""
    return [
        {"predicted": float(p[i].mean()), "actual": float(y[i].mean()), "n": int(len(i))}
        for i in np.array_split(np.argsort(p), bins)
    ]


def group_audit(y: np.ndarray, p: np.ndarray, approve: np.ndarray, group: np.ndarray) -> dict:
    """Approval and default rates per group, and the approval ratio regulators look at."""
    rows = {}
    for g in sorted(set(group)):
        m = group == g
        good = m & (y == 0)
        rows[str(g)] = {
            "n": int(m.sum()),
            "approval_rate": float(approve[m].mean()),
            "good_customers_rejected": float(1 - approve[good].mean()),
            "predicted_default": float(p[m].mean()),
            "actual_default": float(y[m].mean()),
        }
    rates = [r["approval_rate"] for r in rows.values()]
    return {"groups": rows, "approval_ratio": min(rates) / max(rates)}
