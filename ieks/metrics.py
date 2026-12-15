"""Reconstruction, R^2 and timing summaries used for the paper's tables."""
import numpy as np
import pandas as pd

from .transitions import sampling, bolus_feeding, temporal_propagation

METHODS = ("bm", "eaekf", "eks", "ieks")
METHOD_LABELS = {"bm": "BM", "eaekf": "EA-EKF", "eks": "EKS", "ieks": "IEKS"}


def reconstruct(est, events, n_vars):
    """Forward-propagate the event-wise model from the estimated initial state,
    using the estimated rates of each step. Returns a DataFrame shaped like est."""
    values = est.iloc[:, 2:].to_numpy(dtype=float)
    xa = values[0].copy()
    out = values.copy()
    for k in sorted(events):
        etype, kw = events[k]["Type"], events[k]["kwargs"]
        xa[n_vars + 1:] = values[k, n_vars + 1:]
        if etype == "tp":
            xa = temporal_propagation(xa, **kw)
        elif etype == "samp":
            xa = sampling(xa, kw["Vs"])
        else:
            xa = bolus_feeding(xa, **kw)
        out[k + 1] = xa
    rec = est.copy()
    rec.iloc[:, 2:] = out
    return rec


def r2(y, y_hat):
    y, y_hat = np.asarray(y, dtype=float), np.asarray(y_hat, dtype=float)
    return 1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)


def reconstruction_r2(results, dataset, methods=("eks", "ieks")):
    """R^2 of the reconstructed states at the sampling times (Table 4), per batch.

    'estimated': smoothed state vs reconstruction; 'measured': measurement vs reconstruction.
    """
    n = dataset.n_vars
    rows = []
    for bid in dataset.batch_ids:
        res, meas = results[bid], dataset[bid].meas
        for m in methods:
            est = res[m]
            rec = reconstruct(est, res["events"], n)
            at_samples = (est["Type"] == "post-sampling").to_numpy()
            for i in range(n):
                e = est.iloc[at_samples, i + 2].to_numpy(dtype=float)
                r = rec.iloc[at_samples, i + 2].to_numpy(dtype=float)
                y = meas.iloc[:, i + 2].to_numpy(dtype=float)
                ok = np.isfinite(y)
                rows.append({"batch": bid, "method": METHOD_LABELS[m], "variable": est.columns[i + 2],
                             "estimated": r2(e, r), "measured": r2(y[ok], r[ok])})
    return pd.DataFrame(rows)


def summarize(per_batch, value_cols, by="method", order=None):
    """Mean and SD (ddof=1) over batches."""
    g = per_batch.groupby(by, sort=False)[value_cols]
    mean, sd = g.mean(), g.std(ddof=1)
    if order is not None:
        mean, sd = mean.reindex(order), sd.reindex(order)
    return mean, sd


def timing_table(results):
    rows = []
    for bid, res in results.items():
        t = res["timing"]
        rows.append({"batch": bid, "n_iterations": t["n_iterations"], "bm_time_s": t["bm_time"],
                     "iter0_time_s": t["iter0_time"],
                     "mean_iter_time_s": float(np.mean(t["iter_times"])) if t["iter_times"] else np.nan,
                     "ieks_time_s": t["ieks_time"], "total_time_s": t["total_time"]})
    return pd.DataFrame(rows)
