"""Run BM, EA-EKF, EKS and IEKS on every batch of a dataset."""
from time import perf_counter

import numpy as np

from .bm import run_bm
from .filters import IEKS

# Q_c^theta of the paper (Table 2), in the order [mu_net, nu_1, ..., nu_d]
Q_THETA_SIMULATED = [1e-2, 1e-1, 1e-1, 1e-1, 1e-1, 1e0]
Q_THETA_EXPERIMENTAL = [5e-3, 1e-1, 2e-1, 1e-4, 1e-3, 1e-3, 1e0]


def default_r_ratio(n_vars):
    """r_i = 0.05 for Xv and the last variable (product), 0.08 for metabolites, 0.01 for V."""
    return np.array([0.05] + [0.08] * (n_vars - 2) + [0.05] + [0.01])


def run_pipeline(dataset, q_theta, r_ratio=None, p_theta_scale=100.0, t_inc=0.1, tol=1e-6,
                 max_iter=100, verbose=False):
    """Estimate states and specific rates for every batch.

    q_theta: diagonal of Q_c^theta (one value per measured variable).
    Returns {batch_id: result}; each result holds DataFrames 'bm', 'eaekf', 'eks', 'ieks'
    (columns Time, Type, states, V, rates), covariances '<method>_cov', the event map
    'events', the IEKS 'convergence' history and wall-clock 'timing'.
    """
    n = dataset.n_vars
    q_theta = np.asarray(q_theta, dtype=float)
    if q_theta.shape != (n,):
        raise ValueError("q_theta needs %d values (one per measured variable), got %d" % (n, q_theta.size))
    Q_theta = np.diag(q_theta)
    r_ratio = default_r_ratio(n) if r_ratio is None else np.asarray(r_ratio, dtype=float)

    # Q_c^x = 1e-12 I keeps the states on the event-wise mass balance
    Qa_c = np.block([[np.diag([1e-12] * (n + 1)), np.zeros((n + 1, n))],
                     [np.zeros((n, n + 1)), Q_theta]])
    ieks = IEKS(Qa_c, r_ratio)

    out = {}
    for batch in dataset:
        t_batch = perf_counter()
        bm, events = run_bm(batch, t_inc)
        bm_time = perf_counter() - t_batch

        xa0 = bm.iloc[0, 2:].to_numpy(dtype=float)
        P0_x = np.diag(xa0[:n + 1] * r_ratio) ** 2
        # unmeasured initial values get a wide prior
        first = batch.meas.iloc[0, 2:n + 3].isna()
        for i in range(n):
            if first.iloc[i]:
                P0_x[i, i] = float(batch.meas.iloc[:, i + 2].max()) ** 2
        Pa0 = np.block([[P0_x, np.zeros((n + 1, n))],
                        [np.zeros((n, n + 1)), p_theta_scale * Q_theta]])

        r = ieks.run(events, batch.meas, xa0, Pa0, tol=tol, max_iter=max_iter)

        res = {"bm": bm, "events": events, "convergence": r["convergence"]}
        for m in ("eaekf", "eks", "ieks"):
            mean, cov = r[m]
            df = bm.copy()
            df.iloc[:, 2:] = mean
            res[m], res[m + "_cov"] = df, cov
        res["timing"] = dict(r["timing"], bm_time=bm_time, total_time=perf_counter() - t_batch,
                             n_iterations=len(r["convergence"]))
        out[batch.batch_id] = res
        if verbose:
            print("batch %s: %d IEKS iterations, %.2f s" % (batch.batch_id, len(r["convergence"]),
                                                            res["timing"]["total_time"]))
    return out
