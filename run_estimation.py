"""Estimate states and specific rates with BM, EA-EKF, EKS and IEKS.

    python run_estimation.py data/simulated_9batches
    python run_estimation.py data/my_data --q-theta 5e-3 1e-1 2e-1 1e-4 1e-3 1e-3 1

Writes to results/<dataset name>/:
    bm.csv, eaekf.csv, eks.csv, ieks.csv   trajectories of all batches (Kalman methods with SD columns)
    estimates.pkl                          output of ieks.run_pipeline
    batch_<id>.pdf                         states and rates of each batch
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single-threaded BLAS is faster for these small matrices

import argparse
import pickle

import numpy as np
import pandas as pd

from ieks import load_dataset, run_pipeline, Q_THETA_SIMULATED
from ieks.metrics import METHODS
from ieks.plotting import plot_estimates

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="dataset folder with measurements.csv, feed_bolus.csv, feed_cont.csv, "
                                   "variable_info.json")
    ap.add_argument("--q-theta", type=float, nargs="+",
                    help="diagonal of Q_c^theta, one value per measured variable "
                         "(default: the paper's values for the simulated data)")
    ap.add_argument("--r-ratio", type=float, nargs="+",
                    help="relative measurement noise per variable and V (default: 0.05, 0.08..., 0.05, 0.01)")
    ap.add_argument("--t-inc", type=float, default=0.1, help="auxiliary propagation step in days")
    ap.add_argument("--tol", type=float, default=1e-6, help="IEKS convergence tolerance")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--out", help="output folder (default: results/<dataset name>)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    ds = load_dataset(args.folder, verbose=True)
    q_theta = args.q_theta
    if q_theta is None:
        if ds.n_vars != len(Q_THETA_SIMULATED):
            raise SystemExit("this dataset has %d variables: give --q-theta with %d values"
                             % (ds.n_vars, ds.n_vars))
        q_theta = Q_THETA_SIMULATED
    out = args.out or os.path.join(HERE, "results", os.path.basename(os.path.normpath(args.folder)))
    os.makedirs(out, exist_ok=True)

    res = run_pipeline(ds, q_theta, r_ratio=args.r_ratio, t_inc=args.t_inc, tol=args.tol,
                       max_iter=args.max_iter, verbose=True)
    with open(os.path.join(out, "estimates.pkl"), "wb") as fh:
        pickle.dump(res, fh)

    for m in METHODS:
        frames = []
        for bid, r in res.items():
            df = r[m].copy()
            if m + "_cov" in r:
                sd = np.sqrt(np.maximum(np.diagonal(r[m + "_cov"], axis1=1, axis2=2), 0.0))
                df = pd.concat([df, pd.DataFrame(sd, columns=["SD " + c for c in df.columns[2:]])], axis=1)
            df.insert(0, "Batch id", bid)
            frames.append(df)
        pd.concat(frames, ignore_index=True).to_csv(os.path.join(out, m + ".csv"), index=False)

    if not args.no_plots:
        for batch in ds:
            plot_estimates(batch, res[batch.batch_id], os.path.join(out, "batch_%s.pdf" % batch.batch_id))
    print("results written to %s" % out)


if __name__ == "__main__":
    main()
