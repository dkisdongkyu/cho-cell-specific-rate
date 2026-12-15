"""EA-EKF, RTS smoother and the iterated extended Kalman smoother (IEKS)."""
from time import perf_counter

import numpy as np

from .transitions import sampling, bolus_feeding, temporal_propagation


def _transition(etype, xa, kwargs):
    if etype == "tp":
        return temporal_propagation(xa, **kwargs, return_jacobian=True)
    if etype == "samp":
        return sampling(xa, kwargs["Vs"], return_jacobian=True)
    if etype == "bolus":
        return bolus_feeding(xa, **kwargs, return_jacobian=True)
    raise ValueError("unknown event type: %s" % etype)


def _selection(n, idx):
    H = np.zeros((len(idx), n))
    for i, j in enumerate(idx):
        H[i, j] = 1.0
    return H


class EAEKF:
    """Event-aware extended Kalman filter.

    Qa_c: continuous-time process noise of the augmented state (scaled by dt on 'tp' steps).
    r_ratio: relative measurement noise, R = diag((r_i * y_i)^2) over the observed variables.
    """

    def __init__(self, Qa_c, r_ratio):
        self.Qa_c = Qa_c
        self.r_ratio = r_ratio

    def predict(self, xa, Pa, etype, kwargs, xa_ref=None):
        """Prediction step; with xa_ref the model is linearized at xa_ref (LEKF of the IEKS)."""
        if xa_ref is None:
            xa_pred, F = _transition(etype, xa, kwargs)
        else:
            f_ref, F = _transition(etype, xa_ref, kwargs)
            xa_pred = f_ref + F @ (xa - xa_ref)
        Pa_pred = F @ Pa @ F.T
        if etype == "tp":
            Pa_pred = Pa_pred + self.Qa_c * kwargs["dt"]
        return xa_pred, Pa_pred, F

    def update(self, xa_pred, Pa_pred, z, idx, xa_ref=None):
        H = _selection(len(xa_pred), idx)
        R = np.diag(self.r_ratio[idx] * z) ** 2
        S = H @ Pa_pred @ H.T + R
        K = Pa_pred @ H.T @ np.linalg.inv(S)
        if xa_ref is None:
            innovation = z - xa_pred[idx]
        else:
            innovation = z - xa_ref[idx] - H @ (xa_pred - xa_ref)
        xa_upd = xa_pred + K @ innovation
        Pa_upd = (np.eye(len(xa_pred)) - K @ H) @ Pa_pred
        return xa_upd, Pa_upd


def rts_step(xa_f, Pa_f, xa_pred, Pa_pred, F, xa_s_next, Pa_s_next):
    C = Pa_f @ F.T @ np.linalg.inv(Pa_pred)
    xa_s = xa_f + C @ (xa_s_next - xa_pred)
    Pa_s = Pa_f + C @ (Pa_s_next - Pa_pred) @ C.T
    return xa_s, Pa_s


class IEKS:
    """Iterated extended Kalman smoother on an event schedule.

    Iteration 0 is EA-EKF + RTS (= EKS). Each further iteration re-linearizes the
    forward pass around the previous smoothed trajectory and smooths again, until the
    largest scale-normalized change of the trajectory falls below tol.
    """

    def __init__(self, Qa_c, r_ratio):
        self.filter = EAEKF(Qa_c, r_ratio)

    def forward(self, events, meas, xa0, Pa0, xa_ref=None):
        """Filter pass; meas is the measurement table (values in columns 2:)."""
        xa, Pa = xa0.copy(), Pa0.copy()
        xa_f, Pa_f, xa_p, Pa_p, Fs = [xa], [Pa], [], [], []
        samp_count = 0
        for k in sorted(events):
            etype, kwargs = events[k]["Type"], events[k].get("kwargs", {})
            ref_k = None if xa_ref is None else xa_ref[k]
            xa_pred, Pa_pred, F = self.filter.predict(xa, Pa, etype, kwargs, ref_k)
            xa_p.append(xa_pred)
            Pa_p.append(Pa_pred)
            Fs.append(F)

            xa, Pa = xa_pred, Pa_pred
            if etype == "samp":
                samp_count += 1
                z_row = meas.iloc[samp_count, 2:].to_numpy(dtype=float)
                idx = np.array(kwargs.get("measured_indices", []), dtype=int)
                if idx.size > 0:
                    z = z_row[idx]
                    ok = np.isfinite(z)
                    if ok.any():
                        ref_next = None if xa_ref is None else xa_ref[k + 1]
                        xa, Pa = self.filter.update(xa_pred, Pa_pred, z[ok], idx[ok].tolist(), ref_next)
            xa_f.append(xa)
            Pa_f.append(Pa)
        return xa_f, Pa_f, xa_p, Pa_p, Fs

    @staticmethod
    def backward(xa_f, Pa_f, xa_p, Pa_p, Fs):
        n = len(xa_p)
        xa_s, Pa_s = [None] * (n + 1), [None] * (n + 1)
        xa_s[-1], Pa_s[-1] = xa_f[-1].copy(), Pa_f[-1].copy()
        for k in range(n - 1, -1, -1):
            xa_s[k], Pa_s[k] = rts_step(xa_f[k], Pa_f[k], xa_p[k], Pa_p[k], Fs[k], xa_s[k + 1], Pa_s[k + 1])
        return np.asarray(xa_s, dtype=float), np.asarray(Pa_s, dtype=float)

    def run(self, events, meas, xa0, Pa0, tol=1e-6, max_iter=100, verbose=False):
        """Return a dict with the EA-EKF, EKS and IEKS trajectories (mean, covariance),
        the convergence history and wall-clock times."""
        t0 = perf_counter()
        fwd0 = self.forward(events, meas, xa0, Pa0)
        xa_eks, Pa_eks = self.backward(*fwd0)
        iter0_time = perf_counter() - t0

        xa_s, Pa_s = xa_eks, Pa_eks
        history, iter_times = [], []
        for it in range(max_iter):
            t_it = perf_counter()
            prev = xa_s
            xa_s, Pa_s = self.backward(*self.forward(events, meas, xa0, Pa0, xa_ref=prev))
            scale = np.max(np.abs(prev), axis=0)
            change = float(np.max(np.abs(xa_s - prev) / (scale + 1e-12)))
            history.append(change)
            iter_times.append(perf_counter() - t_it)
            if verbose:
                print("IEKS iteration %d: normalized max change %.3e" % (it + 1, change))
            if change < tol:
                break
        else:
            if history:
                print("IEKS did not converge in %d iterations (last change %.3e)" % (max_iter, history[-1]))

        return {
            "eaekf": (np.asarray(fwd0[0], dtype=float), np.asarray(fwd0[1], dtype=float)),
            "eks": (xa_eks, Pa_eks),
            "ieks": (xa_s, Pa_s),
            "convergence": history,
            "timing": {"iter0_time": iter0_time, "iter_times": iter_times,
                       "ieks_time": perf_counter() - t0},
        }
