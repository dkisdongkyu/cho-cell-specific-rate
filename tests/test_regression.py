"""Regression against the runs behind the paper (simulated data).

    python -m pytest tests
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single-threaded BLAS is faster for these small matrices

import numpy as np
import pytest

from ieks import load_dataset, run_pipeline, Q_THETA_SIMULATED
from ieks import metrics

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
REF = np.load(os.path.join(HERE, "reference_simulated.npz"))

# Table 4 of the paper: (EKS, IEKS) estimated vs reconstructed, then measured vs reconstructed
TABLE4 = {
    "estimated": [(0.962, 0.034, 1.000, 0.000), (0.758, 0.344, 1.000, 0.000), (0.988, 0.011, 1.000, 0.000),
                  (0.869, 0.194, 1.000, 0.000), (0.962, 0.037, 1.000, 0.000), (0.993, 0.007, 1.000, 0.000)],
    "measured": [(0.962, 0.032, 0.992, 0.006), (0.695, 0.350, 0.887, 0.099), (0.973, 0.013, 0.988, 0.005),
                 (0.861, 0.166, 0.958, 0.038), (0.943, 0.037, 0.976, 0.010), (0.991, 0.006, 0.996, 0.002)],
}


@pytest.fixture(scope="module")
def sim():
    ds = load_dataset(os.path.join(DATA, "simulated_9batches"))
    return ds, run_pipeline(ds, Q_THETA_SIMULATED)


def test_estimates(sim):
    ds, res = sim
    for i, bid in enumerate(ds.batch_ids):
        post = (res[bid]["bm"]["Type"] == "post-sampling").to_numpy()
        for m in metrics.METHODS:
            ref = REF["at_sampling_" + m][i]
            new = res[bid][m].iloc[post, 2:].to_numpy(dtype=float)
            assert np.allclose(new, ref, rtol=1e-9, atol=1e-10), (bid, m)
        hist = REF["convergence"][i]
        hist = hist[np.isfinite(hist)]
        assert len(res[bid]["convergence"]) == len(hist)
        assert np.allclose(res[bid]["convergence"], hist, rtol=1e-6)


def test_table4_r2(sim):
    ds, res = sim
    r2 = metrics.reconstruction_r2(res, ds)
    for col, rows in TABLE4.items():
        mean, sd = metrics.summarize(r2, [col], by=["method", "variable"])
        for var, expected in zip(ds.batches[0].meas.columns[2:], rows):
            got = (mean.loc[("EKS", var), col], sd.loc[("EKS", var), col],
                   mean.loc[("IEKS", var), col], sd.loc[("IEKS", var), col])
            assert np.allclose(np.round(got, 3), expected, atol=1e-9), (col, var, got)
