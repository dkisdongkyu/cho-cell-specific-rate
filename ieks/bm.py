"""Back-calculation method (BM) and the event schedule shared by all estimators.

BM fills missing measurements by mass balance and computes interval-wise specific
rates between consecutive samples. Its re-simulated trajectory on the event
schedule is the BM estimate and also provides the Time/Type template and the
initial state used by the Kalman estimators.
"""
import numpy as np
import pandas as pd

from .transitions import sampling, bolus_feeding, temporal_propagation


def rate_names(batch):
    """Plain rate names from the LaTeX abbreviations, e.g. '\\mathrm{Glc}' -> 'nu_Glc'."""
    plain = [a.replace("\\mathrm", "").replace("{", "").replace("}", "").replace("\\", "").replace(" ", "")
             for a in batch.abbreviations[1:]]
    return ["mu_net"] + ["nu_" + a for a in plain]


def _feed_arrays(batch):
    """Bolus feeds as [time + 1e-6, volume, C...] and continuous feeds as [start, end, flow, C...]."""
    feed_bolus = None
    if batch.feed_bolus is not None and not batch.feed_bolus.empty:
        times = batch.feed_bolus["Time (day)"].values.astype(float) + 1e-6
        feed_bolus = np.column_stack((times, batch.feed_bolus.iloc[:, 1:].values.astype(float)))
    feed_cont = None
    if batch.feed_cont is not None and not batch.feed_cont.empty:
        fc = batch.feed_cont
        feed_cont = np.column_stack((
            fc["Feed start (day)"].values.astype(float),
            fc["Feed end (day)"].values.astype(float),
            fc["Flow rate (L/day)"].values.astype(float),
            fc.iloc[:, 3:].values.astype(float),
        ))
    return feed_bolus, feed_cont


def feed_mass_in_interval(feed_bolus, feed_cont, t_start, t_end, n_states):
    """Amount of each component added in [t_start, t_end); index 0 (Xv) is always zero."""
    n_in = np.zeros(n_states)
    if feed_bolus is not None and len(feed_bolus) > 0:
        idx = (feed_bolus[:, 0] >= t_start) & (feed_bolus[:, 0] < t_end)
        if np.any(idx):
            n_in[1:] += np.sum(feed_bolus[idx, 1][:, None] * feed_bolus[idx, 2:], axis=0)
    if feed_cont is not None and len(feed_cont) > 0:
        dt = np.minimum(t_end, feed_cont[:, 1]) - np.maximum(t_start, feed_cont[:, 0])
        mask = dt > 0
        if np.any(mask):
            vol = feed_cont[mask, 2] * dt[mask]
            n_in[1:] += np.sum(vol[:, None] * feed_cont[mask, 3:], axis=0)
    return n_in


def _mu_interval(xv, v_post, alpha, t, i0, i1, eps=1e-12):
    """mu_net over a block i0 -> i1 that may contain missing Xv."""
    if i0 < 0 or i1 >= len(t) or i1 <= i0:
        return None
    if np.isnan(xv[i0]) or np.isnan(xv[i1]):
        return None
    dt = t[i1] - t[i0]
    if dt <= 0:
        return None
    x0, x1 = xv[i0] * v_post[i0], xv[i1] * v_post[i1]
    if x0 <= eps or x1 <= eps:
        return None
    w = np.prod(alpha[i0 + 1:i1 + 1])
    if not np.isfinite(w) or w <= eps:
        return None
    return np.log((x1 * w) / x0) / dt


def _mu_stepwise(xv, v_post, alpha, t, eps=1e-12):
    mu = np.full(len(t) - 1, np.nan)
    for i in range(len(t) - 1):
        if np.isnan(xv[i]) or np.isnan(xv[i + 1]):
            continue
        dt = t[i + 1] - t[i]
        if dt <= 0:
            continue
        x0, x1, a1 = xv[i] * v_post[i], xv[i + 1] * v_post[i + 1], alpha[i + 1]
        if x0 > eps and x1 > eps and a1 > eps:
            mu[i] = np.log((x1 * a1) / x0) / dt
    return mu


def _impute_xv_block(xv, v_post, alpha, t, i0, i1, eps=1e-12):
    mu = _mu_interval(xv, v_post, alpha, t, i0, i1, eps)
    filled = []
    if mu is None:
        return xv, filled
    x_post = xv[i0] * v_post[i0]
    for k in range(i0, i1):
        x_post = x_post * np.exp(mu * (t[k + 1] - t[k])) / alpha[k + 1]
        if np.isnan(xv[k + 1]):
            xv[k + 1] = x_post / v_post[k + 1]
            filled.append(k + 1)
    return xv, filled


def _extrapolate_xv_left(xv, v_post, alpha, t, eps=1e-12):
    n = len(xv)
    r = next((i for i in range(n) if not np.isnan(xv[i])), None)
    if r is None or r == 0:
        return xv, []
    s = next((i for i in range(r + 1, n) if not np.isnan(xv[i])), None)
    if s is None:
        return xv, []
    mu = _mu_interval(xv, v_post, alpha, t, r, s, eps)
    if mu is None:
        return xv, []
    filled = []
    x_next = xv[r] * v_post[r]
    for k in range(r - 1, -1, -1):
        x_curr = (x_next * alpha[k + 1]) / np.exp(mu * (t[k + 1] - t[k]))
        xv[k] = x_curr / v_post[k]
        x_next = x_curr
        filled.append(k)
    return xv, sorted(filled)


def _extrapolate_xv_right(xv, v_post, alpha, t, eps=1e-12):
    n = len(xv)
    q = next((i for i in range(n - 1, -1, -1) if not np.isnan(xv[i])), None)
    if q is None or q == n - 1:
        return xv, []
    p = next((i for i in range(q - 1, -1, -1) if not np.isnan(xv[i])), None)
    if p is None:
        return xv, []
    mu = _mu_interval(xv, v_post, alpha, t, p, q, eps)
    if mu is None:
        return xv, []
    filled = []
    x_post = xv[q] * v_post[q]
    for k in range(q, n - 1):
        x_post = x_post * np.exp(mu * (t[k + 1] - t[k])) / alpha[k + 1]
        xv[k + 1] = x_post / v_post[k + 1]
        filled.append(k + 1)
    return xv, sorted(filled)


def _nu_block(conc, xv, v_post, alpha, t, mu_all, feed_bolus, feed_cont, j, i0, i1, n_states, eps=1e-12):
    """Constant specific rate of component j that closes the mass balance over block i0 -> i1."""
    if i1 <= i0 or np.isnan(conc[i0]) or np.isnan(conc[i1]):
        return None
    m = i1 - i0
    w = np.ones(m + 1)
    for r in range(1, m + 1):
        a = alpha[i0 + r]
        if not np.isfinite(a) or a <= eps:
            return None
        w[r] = w[r - 1] * a
    ni = conc * v_post
    x_tot = xv * v_post
    num = w[m] * ni[i1] - ni[i0]
    den = 0.0
    for r in range(m):
        k = i0 + r
        num -= w[r] * feed_mass_in_interval(feed_bolus, feed_cont, t[k], t[k + 1], n_states)[j]
        mu = mu_all[k]
        if np.isnan(mu) or abs(mu) < eps:
            return None
        den += (w[r] / mu) * (x_tot[k + 1] * alpha[k + 1] - x_tot[k])
    if abs(den) < eps:
        return None
    return num / den


def _impute_conc_block(conc, xv, v_post, alpha, t, mu_all, feed_bolus, feed_cont, j, i0, i1, nu,
                       n_states, eps=1e-12):
    filled = []
    n_post = conc[i0] * v_post[i0]
    x_tot = xv * v_post
    for k in range(i0, i1):
        f_in = feed_mass_in_interval(feed_bolus, feed_cont, t[k], t[k + 1], n_states)[j]
        mu = mu_all[k]
        dx = x_tot[k + 1] * alpha[k + 1] - x_tot[k]
        if np.isnan(mu) or abs(mu) < eps:
            n_pre = n_post + f_in
        else:
            n_pre = n_post + f_in + (nu / mu) * dx
        n_post = n_pre / alpha[k + 1]
        if np.isnan(conc[k + 1]):
            conc[k + 1] = n_post / v_post[k + 1]
            filled.append(k + 1)
    return conc, filled


def _extrapolate_conc_left(conc, xv, v_post, alpha, t, mu_all, feed_bolus, feed_cont, j, n_states,
                           eps=1e-12):
    n = len(conc)
    r = next((i for i in range(n) if not np.isnan(conc[i])), None)
    if r is None or r == 0:
        return conc, []
    s = next((i for i in range(r + 1, n) if not np.isnan(conc[i])), None)
    if s is None:
        return conc, []
    nu = _nu_block(conc, xv, v_post, alpha, t, mu_all, feed_bolus, feed_cont, j, r, s, n_states, eps)
    if nu is None:
        return conc, []
    filled = []
    n_next = conc[r] * v_post[r]
    x_tot = xv * v_post
    for i in range(r - 1, -1, -1):
        f_in = feed_mass_in_interval(feed_bolus, feed_cont, t[i], t[i + 1], n_states)[j]
        mu = mu_all[i]
        dx = x_tot[i + 1] * alpha[i + 1] - x_tot[i]
        no_mu = np.isnan(mu) or abs(mu) < eps
        n_curr = n_next * alpha[i + 1] - f_in - (0.0 if no_mu else (nu / mu) * dx)
        if n_curr < 0.0:
            # clip at zero and adjust the rate used for the next step
            if abs(dx) >= eps and not no_mu:
                nu = mu * (n_next * alpha[i + 1] - f_in) / dx
            n_curr = 0.0
        conc[i] = n_curr / v_post[i]
        n_next = n_curr
        filled.append(i)
    return conc, sorted(filled)


def _extrapolate_conc_right(conc, xv, v_post, alpha, t, mu_all, feed_bolus, feed_cont, j, n_states,
                            eps=1e-12):
    n = len(conc)
    q = next((i for i in range(n - 1, -1, -1) if not np.isnan(conc[i])), None)
    if q is None or q == n - 1:
        return conc, []
    p = next((i for i in range(q - 1, -1, -1) if not np.isnan(conc[i])), None)
    if p is None:
        return conc, []
    nu = _nu_block(conc, xv, v_post, alpha, t, mu_all, feed_bolus, feed_cont, j, p, q, n_states, eps)
    if nu is None:
        return conc, []
    filled = []
    n_post = conc[q] * v_post[q]
    x_tot = xv * v_post
    for i in range(q, n - 1):
        f_in = feed_mass_in_interval(feed_bolus, feed_cont, t[i], t[i + 1], n_states)[j]
        mu = mu_all[i]
        dx = x_tot[i + 1] * alpha[i + 1] - x_tot[i]
        if np.isnan(mu) or abs(mu) < eps:
            n_pre = n_post + f_in
        else:
            n_pre = n_post + f_in + (nu / mu) * dx
        n_post = n_pre / alpha[i + 1]
        if n_post < 0.0:
            if abs(dx) >= eps and not (np.isnan(mu) or abs(mu) < eps):
                nu = mu * (-n_post - f_in) / dx
            n_post = 0.0
        conc[i + 1] = n_post / v_post[i + 1]
        filled.append(i + 1)
    return conc, sorted(filled)


def specific_rates(x, t, v_post, alpha, feed_bolus, feed_cont, eps=1e-12):
    """Interval-wise [mu_net, nu_1..nu_d] between consecutive samples (rows of x)."""
    n, m = len(t), x.shape[1]
    rates = np.full((n - 1, m), np.nan)
    mu = _mu_stepwise(x[:, 0], v_post, alpha, t, eps)
    rates[:, 0] = mu
    x_tot = x[:, 0] * v_post
    for i in range(n - 1):
        if np.isnan(mu[i]) or abs(mu[i]) < eps:
            continue
        dx = x_tot[i + 1] * alpha[i + 1] - x_tot[i]
        if np.isnan(dx) or abs(dx) < eps:
            continue
        n_in = feed_mass_in_interval(feed_bolus, feed_cont, t[i], t[i + 1], m)
        num = x[i + 1, 1:] * v_post[i + 1] * alpha[i + 1] - x[i, 1:] * v_post[i] - n_in[1:]
        rates[i, 1:] = mu[i] * (num / dx)
    return rates


def impute_and_back_calculate(batch, eps=1e-12):
    """Impute missing measurements by mass balance and back-calculate the specific rates.

    Returns (x_imp, rates, f_unknown): imputed samples [Time, variables..., Volume],
    interval-wise rates and the unrecorded volume flow per interval.
    """
    meas = batch.meas
    x = meas.iloc[:, 2:-1].values.astype(float).copy()
    n, m = x.shape
    x_cols = meas.iloc[:, 2:-1].columns.tolist()
    rate_cols = rate_names(batch)

    t = meas.iloc[:, 0].values.astype(float)
    v_post = meas["Volume (L)"].values.astype(float)
    v_s = meas["Sampling volume (L)"].values.astype(float)
    alpha = 1.0 + np.divide(v_s, v_post, out=np.full_like(v_post, np.nan), where=(v_post != 0))
    feed_bolus, feed_cont = _feed_arrays(batch)
    f_unknown = unknown_volume_flow(batch, eps)

    xv = x[:, 0]
    if np.any(np.isnan(xv)):
        missing = np.isnan(xv)
        k = 0
        while k < n:
            if missing[k]:
                lo, hi = k - 1, k + 1
                while hi < n and missing[hi]:
                    hi += 1
                if lo >= 0 and hi < n:
                    xv, _ = _impute_xv_block(xv, v_post, alpha, t, lo, hi, eps)
                k = hi
            else:
                k += 1
    if np.isnan(xv[0]):
        xv, _ = _extrapolate_xv_left(xv, v_post, alpha, t, eps)
    if np.isnan(xv[-1]):
        xv, _ = _extrapolate_xv_right(xv, v_post, alpha, t, eps)
    x[:, 0] = xv
    mu_all = _mu_stepwise(x[:, 0], v_post, alpha, t, eps)

    for j in range(1, m):
        c = x[:, j].copy()
        args = (x[:, 0], v_post, alpha, t, mu_all, feed_bolus, feed_cont, j)
        if np.isnan(c[0]):
            c, _ = _extrapolate_conc_left(c, *args, m, eps)
        if np.isnan(c[-1]):
            c, _ = _extrapolate_conc_right(c, *args, m, eps)
        missing = np.isnan(c)
        k = 0
        while k < n and np.any(missing):
            if missing[k]:
                lo, hi = k - 1, k + 1
                while hi < n and missing[hi]:
                    hi += 1
                if lo >= 0 and hi < n:
                    nu = _nu_block(c, *args, lo, hi, m, eps)
                    if nu is not None:
                        c, _ = _impute_conc_block(c, *args, lo, hi, nu, m, eps)
                k = hi
            else:
                k += 1
        x[:, j] = c

    rates = specific_rates(x, t, v_post, alpha, feed_bolus, feed_cont, eps)

    x_imp = pd.DataFrame(x, columns=x_cols)
    x_imp.insert(0, "Time (day)", t)
    x_imp["Volume (L)"] = v_post
    rates = pd.DataFrame(rates, columns=rate_cols)
    rates.insert(0, "Time start (day)", t[:-1])
    rates.insert(1, "Time end (day)", t[1:])
    return x_imp, rates, f_unknown


def unknown_volume_flow(batch, eps=1e-12):
    """Volume change per interval not explained by sampling and recorded feeds (L/day)."""
    meas = batch.meas
    t = meas["Time (day)"].to_numpy(dtype=float)
    v_post = meas["Volume (L)"].to_numpy(dtype=float)
    v_pre = v_post + meas["Sampling volume (L)"].to_numpy(dtype=float)
    n = len(t)
    if n < 2:
        raise ValueError("need at least two samples")
    feed_bolus, feed_cont = _feed_arrays(batch)

    f = np.full(n - 1, np.nan)
    for i in range(n - 1):
        dt = t[i + 1] - t[i]
        if not np.isfinite(dt) or dt <= eps:
            continue
        v_bolus = 0.0
        if feed_bolus is not None:
            mask = (feed_bolus[:, 0] >= t[i]) & (feed_bolus[:, 0] < t[i + 1])
            if np.any(mask):
                v_bolus = float(feed_bolus[mask, 1].sum())
        v_cont = 0.0
        if feed_cont is not None:
            overlap = np.maximum(0.0, np.minimum(t[i + 1], feed_cont[:, 1]) - np.maximum(t[i], feed_cont[:, 0]))
            if np.any(overlap > 0):
                v_cont = float((feed_cont[:, 2] * overlap).sum())
        if not (np.isfinite(v_post[i]) and np.isfinite(v_pre[i + 1])):
            continue
        f[i] = (v_pre[i + 1] - v_post[i] - v_bolus - v_cont) / dt

    return pd.DataFrame({"Time start (day)": t[:-1], "Time end (day)": t[1:], "F_unknown (L/day)": f})


def event_schedule(batch, t_inc=0.1, eps=1e-9):
    """Time/Type rows: sampling and bolus events plus auxiliary propagation steps every t_inc."""
    events = [(float(tt), 0, "sampling") for tt in batch.meas["Time (day)"].values.astype(float)]
    if batch.feed_bolus is not None and not batch.feed_bolus.empty:
        events += [(float(tt), 1, "bolus") for tt in batch.feed_bolus["Time (day)"].values.astype(float)]
    events.sort(key=lambda e: (e[0], e[1]))
    if not events:
        return pd.DataFrame(columns=["Time (day)", "Type"])

    rows = []
    t_curr = events[0][0]
    for t_event, _, kind in events:
        while t_curr + t_inc <= t_event - eps:
            t_curr += t_inc
            rows.append({"Time (day)": t_curr, "Type": "interpolated"})
        t_curr = t_event
        rows.append({"Time (day)": t_curr, "Type": "pre-%s" % kind})
        rows.append({"Time (day)": t_curr, "Type": "post-%s" % kind})
    schedule = pd.DataFrame(rows)
    if schedule.iloc[0]["Type"] == "pre-sampling":
        schedule = schedule.iloc[1:].reset_index(drop=True)
    return schedule


def event_map(schedule, batch, f_unknown, n_vars, eps=1e-9):
    """Transition k -> k+1 of the schedule: {'Type': 'samp'|'bolus'|'tp', 'kwargs': {...}}."""
    meas_t = batch.meas["Time (day)"].values.astype(float)
    meas_vals = batch.meas.iloc[:, 2:].values.astype(float)
    meas_vs = batch.meas["Sampling volume (L)"].values.astype(float)

    bolus_at = {}
    if batch.feed_bolus is not None and not batch.feed_bolus.empty:
        b_times = batch.feed_bolus["Time (day)"].values.astype(float)
        b_vols = batch.feed_bolus.iloc[:, 1].values.astype(float)
        b_concs = batch.feed_bolus.iloc[:, 2:].values.astype(float)
        for i, tt in enumerate(b_times):
            bolus_at.setdefault(float(tt), []).append(i)
    _, feed_cont = _feed_arrays(batch)

    events = {}
    for k in range(len(schedule) - 1):
        t_curr = float(schedule.iloc[k]["Time (day)"])
        t_next = float(schedule.iloc[k + 1]["Time (day)"])
        next_type = str(schedule.iloc[k + 1]["Type"])

        if next_type == "post-sampling":
            idx = np.where(np.isclose(meas_t, t_next, atol=eps))[0]
            if len(idx) == 0:
                raise ValueError("no measurement at t=%s" % t_next)
            i = int(idx[0])
            events[k] = {"Type": "samp", "kwargs": {
                "Vs": float(meas_vs[i]),
                "measured_indices": np.where(~np.isnan(meas_vals[i, :]))[0].tolist(),
            }}
        elif next_type == "post-bolus":
            key = next((kk for kk in bolus_at if np.isclose(kk, t_next, atol=eps)), None)
            if key is None or not bolus_at[key]:
                raise ValueError("no bolus feed at t=%s" % t_next)
            i = bolus_at[key].pop(0)
            events[k] = {"Type": "bolus", "kwargs": {"C_bf": b_concs[i, :].astype(float),
                                                     "V_bf": float(b_vols[i])}}
        else:
            dt = t_next - t_curr
            if dt > 1e-12:
                n_in = feed_mass_in_interval(None, feed_cont, t_curr, t_next, n_vars)[1:]
                f_idx = np.where((f_unknown["Time start (day)"] <= t_curr + 1e-7) &
                                 (f_unknown["Time end (day)"] >= t_next - 1e-7))[0]
                f_unk = float(f_unknown["F_unknown (L/day)"].iloc[int(f_idx[0])]) if len(f_idx) > 0 else 0.0
                v_cont = 0.0
                if feed_cont is not None:
                    overlap = np.maximum(0.0, np.minimum(t_next, feed_cont[:, 1]) - np.maximum(t_curr, feed_cont[:, 0]))
                    v_cont = float(np.sum(feed_cont[:, 2] * overlap))
                v_in = float(v_cont + f_unk * dt)
            else:
                n_in = np.zeros(n_vars - 1, dtype=float)
                v_in = 0.0
            events[k] = {"Type": "tp", "kwargs": {"dt": float(dt), "N_in": n_in, "V_in": float(v_in)}}
    return events


def run_bm(batch, t_inc=0.1, eps=1e-12, schedule_eps=1e-9):
    """BM trajectory on the event schedule and the event map.

    Returns (bm, events): bm is a DataFrame [Time, Type, variables..., Volume, rates...]
    with one row per schedule step; events[k] is the transition from row k to k+1.
    """
    x_imp, rates, f_unknown = impute_and_back_calculate(batch, eps)
    n_vars = x_imp.shape[1] - 2
    xa0 = np.concatenate([x_imp.iloc[0, 1:].to_numpy(dtype=float), rates.iloc[0, 2:].to_numpy(dtype=float)])
    columns = ["Time (day)", "Type"] + list(x_imp.columns[1:]) + list(rates.columns[2:])

    schedule = event_schedule(batch, t_inc=t_inc, eps=schedule_eps)
    events = event_map(schedule, batch, f_unknown, n_vars, eps=schedule_eps)
    if schedule.empty:
        return pd.DataFrame([[float(x_imp.iloc[0, 0]), "post-sampling"] + xa0.tolist()], columns=columns), events

    xa = xa0.copy()
    t_curr = float(schedule.iloc[0]["Time (day)"])
    rows = [[t_curr, "post-sampling"] + xa.tolist()]
    samp_count = 0
    for k in range(len(events)):
        etype, kw = events[k]["Type"], events[k]["kwargs"]
        if etype == "samp":
            xa = sampling(xa, kw["Vs"])
            samp_count += 1
            # rates switch to the next sampling interval
            if samp_count < len(rates):
                xa[n_vars + 1:] = rates.iloc[samp_count, 2:].to_numpy(dtype=float)
            label = "post-sampling"
        elif etype == "bolus":
            xa = bolus_feeding(xa, **kw)
            label = "post-bolus"
        else:
            xa = temporal_propagation(xa, kw["dt"])
            t_curr += float(kw["dt"])
            # inlet applied after the kinetic step
            v_prev = xa[n_vars]
            v_new = v_prev + kw["V_in"]
            xa[n_vars] = v_new
            if v_new > 1e-12:
                xa[0] = (xa[0] * v_prev) / v_new
                xa[1:n_vars] = (xa[1:n_vars] * v_prev + kw["N_in"]) / v_new
            nxt = events[k + 1]["Type"] if k < len(events) - 1 else None
            label = {"samp": "pre-sampling", "bolus": "pre-bolus"}.get(nxt, "interpolated")
        rows.append([t_curr, label] + xa.tolist())
    return pd.DataFrame(rows, columns=columns), events
