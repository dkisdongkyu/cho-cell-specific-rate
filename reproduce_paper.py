"""Reproduce the simulated-data results of the paper.

    python reproduce_paper.py

Writes to results/paper/:
    table4_reconstruction_r2.csv     reconstruction R^2 at the sampling times (EKS, IEKS)
    convergence_timing.csv           IEKS iterations and wall-clock time per batch
    fig3_convergence.pdf, fig4_estimates_batch5.pdf, fig5_reconstruction_batch5.pdf
    estimates.pkl                    all estimates (output of ieks.run_pipeline)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single-threaded BLAS, as for the timing in the paper

import pickle

import pandas as pd

from ieks import load_dataset, run_pipeline, Q_THETA_SIMULATED
from ieks import metrics, plotting

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results", "paper")
BATCH = 5
TOL = 1e-6


def fmt(mean, sd, digits=4):
    if mean.ndim == 2:
        return pd.DataFrame({c: fmt(mean[c], sd[c], digits) for c in mean.columns})
    return pd.Series(["%.*f ± %.*f" % (digits, m, digits, s) for m, s in zip(mean, sd)], index=mean.index)


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 160)

    ds = load_dataset(os.path.join(DATA, "simulated_9batches"))
    n = ds.n_vars
    res = run_pipeline(ds, Q_THETA_SIMULATED, t_inc=0.1, tol=TOL, max_iter=100)
    with open(os.path.join(OUT, "estimates.pkl"), "wb") as fh:
        pickle.dump(res, fh)

    # Table 4
    r2 = metrics.reconstruction_r2(res, ds)
    rows = {}
    for col in ("estimated", "measured"):
        m_, s_ = metrics.summarize(r2, [col], by=["method", "variable"])
        for (method, var), v in m_[col].items():
            rows.setdefault(var, {})["%s_vs_reconstructed_%s_mean" % (col, method)] = v
            rows[var]["%s_vs_reconstructed_%s_sd" % (col, method)] = s_.loc[(method, var), col]
    t4 = pd.DataFrame(rows).T.reindex(ds.batches[0].meas.columns[2:2 + n])
    t4.index.name = "variable"
    t4.to_csv(os.path.join(OUT, "table4_reconstruction_r2.csv"))
    print("\nTable 4. Reconstruction R^2 at the sampling times (mean ± SD)")
    shown = pd.DataFrame({"%s vs rec. (%s)" % (c.capitalize(), m): fmt(t4["%s_vs_reconstructed_%s_mean" % (c, m)],
                                                                      t4["%s_vs_reconstructed_%s_sd" % (c, m)], 3)
                          for c in ("estimated", "measured") for m in ("EKS", "IEKS")})
    print(shown.to_string())

    # convergence and timing
    tt = metrics.timing_table(res)
    tt.to_csv(os.path.join(OUT, "convergence_timing.csv"), index=False)
    print("\nIEKS iterations: %d-%d, wall time per batch: %.2f ± %.2f s (this machine)"
          % (tt["n_iterations"].min(), tt["n_iterations"].max(), tt["total_time_s"].mean(),
             tt["total_time_s"].std(ddof=1)))

    # figures
    plotting.plot_convergence([("Simulated", res, "#1f5fbf", "-")], TOL, os.path.join(OUT, "fig3_convergence.pdf"))

    batch = ds[BATCH]
    plotting.plot_estimates(batch, res[BATCH], os.path.join(OUT, "fig4_estimates_batch%d.pdf" % BATCH), xticks=(0, 5, 10))

    rec = {m: metrics.reconstruct(res[BATCH][m], res[BATCH]["events"], n) for m in ("eks", "ieks")}
    plotting.plot_reconstruction(batch, res[BATCH]["eks"], rec["eks"], res[BATCH]["ieks"], rec["ieks"],
                                 os.path.join(OUT, "fig5_reconstruction_batch%d.pdf" % BATCH), xticks=(0, 5, 10))

    print("\nTables and figures written to %s" % os.path.relpath(OUT, HERE))


if __name__ == "__main__":
    main()
