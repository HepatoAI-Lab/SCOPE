"""Held-out survival metrics. Larger scores imply greater hazard."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.datasets import choose, outcomes, read_rows, require


def c_index(t, e, score):
    """Harrell's C with half credit for tied scores and deaths before tied censoring."""
    concordance = pairs = 0
    for i in np.flatnonzero(e):
        other = score[(t > t[i]) | ((t == t[i]) & (e == 0))]
        pairs += len(other)
        concordance += (other < score[i]).sum() + 0.5 * (other == score[i]).sum()
    return float(concordance / pairs) if pairs else np.nan


def censoring_km(t, e):
    """Reverse Kaplan–Meier. Treat failures before withdrawals at each time."""
    times, idx, counts = np.unique(t, return_inverse=True, return_counts=True)
    at_risk = counts[::-1].cumsum()[::-1]
    deaths = np.bincount(idx, weights=e)
    remaining = at_risk - deaths
    frac = np.divide(counts - deaths, remaining, out=np.zeros_like(deaths), where=remaining > 0)
    g = np.r_[1.0, np.cumprod(1 - frac)]
    return times, g[idx], g


def time_auc(t, e, risk, horizon, min_controls=10, min_survival=0.05):
    """Marginal IPCW cumulative/dynamic AUC. Returns NaN when support fails."""
    cases = (t <= horizon) & (e == 1)
    controls = np.sort(risk[t > horizon])
    times, g_before, g_after = censoring_km(t, e)
    g_h = g_after[np.searchsorted(times, horizon, side="right")]
    if (
        not cases.any()
        or len(controls) < max(1, min_controls)
        or g_h < min_survival
        or g_h <= 0
        or (g_before[cases] <= 0).any()
    ):
        return np.nan
    # All controls receive the same weight and it cancels in the ratio.
    left = np.searchsorted(controls, risk[cases], side="left")
    right = np.searchsorted(controls, risk[cases], side="right")
    return float(np.average((left + right) / (2 * len(controls)), weights=1 / g_before[cases]))


def km_curve(t, e):
    if not len(t):
        return
    yield 0.0, len(t), 0, 0, 1.0
    survival = 1.0
    for u in np.unique(t):
        n = int((t >= u).sum())
        d = int(e[t == u].sum())
        c = int((t == u).sum()) - d
        survival *= 1 - d / n
        yield u, n, d, c, survival


def evaluate(predictions, followup, out, split=None, months=(12, 24, 36, 48, 60), min_controls=10):
    pred, labels = read_rows(predictions), choose(read_rows(followup), split)
    require(labels, ["center", "os_months", "death"])
    if "split" in labels and labels.split.eq("train").any():
        raise ValueError("Training rows are not held-out data")
    if set(labels.patient_id) != set(pred.patient_id):
        raise ValueError("Predictions and follow-up must match exactly by patient ID")
    if any(m <= 0 for m in months) or not months or min_controls < 1:
        raise ValueError("Expected positive months and a positive minimum control count")
    joined = labels[["patient_id", "center", "os_months", "death"]].merge(
        pred, on="patient_id", validate="1:1"
    )
    models = ["SCOPE-MRI"] + (["SCOPE-Clinical"] if "SCOPE-Clinical" in pred else [])
    metrics, steps = [], []
    for center, rows in joined.groupby("center"):
        t, e = outcomes(rows)
        for model in models:
            require(rows, [model, model + "_group"])
            groups = rows[model + "_group"].to_numpy()
            risk = rows[model].to_numpy(float)
            if not np.isfinite(risk).all() or not np.isin(groups, ["high", "low"]).all():
                raise ValueError("Invalid risk or group")
            vals = {
                "center": center,
                "model": model,
                "n": len(t),
                "deaths": int(e.sum()),
                "c_index": c_index(t, e, risk),
            }
            for h in months:
                vals[f"auc_{h}m"] = time_auc(t, e, risk, h, min_controls)
                vals[f"controls_{h}m"] = int((t > h).sum())
            for group in ("low", "high"):
                mask = groups == group
                vals[f"n_{group}"] = int(mask.sum())
                for u, n, d, c, s in km_curve(t[mask], e[mask]):
                    steps.append([center, model, group, u, n, d, c, s])
            metrics.append(vals)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metrics).to_csv(out / "performance.csv", index=False, na_rep="NA")
    pd.DataFrame(
        steps,
        columns=["center", "model", "group", "months", "at_risk", "deaths", "censored", "survival"],
    ).to_csv(out / "km.csv", index=False)
    return metrics
