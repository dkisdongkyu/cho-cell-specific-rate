"""Loading and checking fed-batch datasets (see README for the file format)."""
import json
import os

import numpy as np
import pandas as pd


class Batch:
    """One culture: measurements, bolus feeds, continuous feeds and variable metadata."""

    def __init__(self, batch_id, meas, feed_bolus, feed_cont, variable_info):
        self.batch_id = batch_id
        self.meas = meas
        self.feed_bolus = feed_bolus
        self.feed_cont = feed_cont
        self.names = list(variable_info.keys())
        self.units = [v["unit"] for v in variable_info.values()]
        self.abbreviations = [v["abbreviation"] for v in variable_info.values()]
        self.rate_units = [v.get("specific_rate_unit", "") for v in variable_info.values()]
        self.n_vars = len(variable_info)

    def __repr__(self):
        return "Batch(id=%s, samples=%d, variables=%d)" % (self.batch_id, len(self.meas), self.n_vars)


class Dataset:
    def __init__(self, batches):
        self.batches = batches
        self.batch_ids = [b.batch_id for b in batches]
        self.n_vars = batches[0].n_vars if batches else 0
        self._by_id = {b.batch_id: b for b in batches}

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)

    def __getitem__(self, batch_id):
        return self._by_id[batch_id]

    def __repr__(self):
        return "Dataset(batches=%s)" % self.batch_ids


def merge_same_time_bolus(feed_bolus):
    """Merge bolus feeds given at the same time: volumes add, concentrations are volume-weighted."""
    if feed_bolus is None or len(feed_bolus) == 0:
        return feed_bolus
    t_col, v_col = "Time (day)", "Feed volume (L)"
    conc_cols = [c for c in feed_bolus.columns if c not in (t_col, v_col)]
    rows = []
    for _, g in feed_bolus.groupby(t_col, sort=True):
        V = g[v_col].to_numpy(dtype=float)
        Vsum = float(np.sum(V))
        row = {t_col: float(g[t_col].iloc[0]), v_col: Vsum}
        for c in conc_cols:
            x = g[c].to_numpy(dtype=float)
            row[c] = float(np.sum(x * V) / Vsum) if Vsum > 0 else float(np.mean(x))
        rows.append(row)
    return pd.DataFrame(rows, columns=feed_bolus.columns)


def check_dataset(meas, feed_bolus, feed_cont, variable_info):
    """Raise ValueError if the four input files do not follow the expected format."""
    def ensure(cond, msg):
        if not cond:
            raise ValueError(msg)

    for name, df in (("measurements.csv", meas), ("feed_bolus.csv", feed_bolus),
                     ("feed_cont.csv", feed_cont)):
        ensure(df.columns[0] == "Batch id", "first column of %s must be 'Batch id'" % name)
    ids = set(meas["Batch id"].unique())
    ensure(set(feed_bolus["Batch id"].unique()) <= ids, "feed_bolus.csv has batch ids not in measurements.csv")
    ensure(set(feed_cont["Batch id"].unique()) <= ids, "feed_cont.csv has batch ids not in measurements.csv")

    for idx, col in {1: "Time (day)", 2: "Sampling volume (L)", 3: "VCD (10^9 cells/L)",
                     -1: "Volume (L)"}.items():
        ensure(meas.columns[idx] == col, "column %d of measurements.csv must be '%s'" % (idx, col))
    ensure(list(feed_bolus.columns[1:3]) == ["Time (day)", "Feed volume (L)"],
           "columns 2-3 of feed_bolus.csv must be 'Time (day)', 'Feed volume (L)'")
    ensure(list(feed_cont.columns[1:4]) == ["Feed start (day)", "Feed end (day)", "Flow rate (L/day)"],
           "columns 2-4 of feed_cont.csv must be 'Feed start (day)', 'Feed end (day)', 'Flow rate (L/day)'")

    for col in ("Time (day)", "Sampling volume (L)", "Volume (L)"):
        ensure(not meas[col].isna().any(), "'%s' in measurements.csv must not be empty" % col)
    for name, df in (("feed_bolus.csv", feed_bolus), ("feed_cont.csv", feed_cont)):
        empty = df.isna().to_numpy()
        if empty.any():
            row, col = np.argwhere(empty)[0]
            raise ValueError("%s has an empty cell in line %d, column '%s' (write 0 for a component "
                             "the feed does not contain)" % (name, row + 2, df.columns[col]))

    variables = meas.columns[3:-1]
    for bid, g in meas.groupby("Batch id", sort=False):
        ensure(np.all(np.diff(g["Time (day)"].to_numpy(dtype=float)) > 0),
               "sampling times of batch %s must increase from row to row" % bid)
        for col in variables:
            k = int(g[col].notna().sum())
            ensure(k >= 2, "'%s' of batch %s has %d measured value(s), but every variable needs at least "
                   "two per batch" % (col, bid, k))
        t0 = float(g["Time (day)"].iloc[0])
        tf = feed_bolus.loc[feed_bolus["Batch id"] == bid, "Time (day)"]
        ensure(bool((tf >= t0).all()), "batch %s has a bolus feed before its first sample" % bid)
        # a zero initial value has zero initial variance, which a feed at the same time cannot follow
        zero = [c for c in list(variables) + ["Volume (L)"] if g[c].iloc[0] == 0]
        ensure(not ((tf == t0).any() and zero),
               "batch %s has a bolus feed at its first sample time, but the initial value of %s is 0. "
               "Record the feed slightly later, e.g. at %g day" % (bid, ", ".join("'%s'" % c for c in zero),
                                                                   t0 + 0.001))

    ensure(all(c in feed_bolus.columns[3:] for c in variables[1:]),
           "feed_bolus.csv must contain every measured concentration column")
    ensure(all(c in feed_cont.columns[3:] for c in variables[1:]),
           "feed_cont.csv must contain every measured concentration column")
    ensure(len(variable_info) == len(variables),
           "variable_info.json must have one entry per measured variable: %s" % list(variables))
    for key, info in variable_info.items():
        for field in ("unit", "specific_rate_unit", "abbreviation"):
            ensure(isinstance(info.get(field), str), "'%s' of '%s' in variable_info.json must be a string"
                   % (field, key))


def load_dataset(folder, verbose=False):
    """Read measurements.csv, feed_bolus.csv, feed_cont.csv and variable_info.json from a folder."""
    # utf-8-sig also reads files saved with a byte order mark (e.g. "CSV UTF-8" from Excel)
    meas = pd.read_csv(os.path.join(folder, "measurements.csv"), encoding="utf-8-sig")
    feed_bolus = pd.read_csv(os.path.join(folder, "feed_bolus.csv"), encoding="utf-8-sig")
    feed_cont = pd.read_csv(os.path.join(folder, "feed_cont.csv"), encoding="utf-8-sig")
    with open(os.path.join(folder, "variable_info.json"), encoding="utf-8-sig") as fh:
        variable_info = json.load(fh)
    check_dataset(meas, feed_bolus, feed_cont, variable_info)
    # feed concentrations are used by position, so put them in the order of measurements.csv
    conc = list(meas.columns[4:-1])
    feed_bolus = feed_bolus[["Batch id", "Time (day)", "Feed volume (L)"] + conc]
    feed_cont = feed_cont[["Batch id", "Feed start (day)", "Feed end (day)", "Flow rate (L/day)"] + conc]

    batches = []
    for bid in meas["Batch id"].unique():
        batches.append(Batch(
            batch_id=bid,
            meas=meas[meas["Batch id"] == bid].iloc[:, 1:].copy(),
            feed_bolus=merge_same_time_bolus(feed_bolus[feed_bolus["Batch id"] == bid].iloc[:, 1:].copy()),
            feed_cont=feed_cont[feed_cont["Batch id"] == bid].iloc[:, 1:].copy(),
            variable_info=variable_info,
        ))
    dataset = Dataset(batches)
    if verbose:
        print("Loaded %d batches from %s, variables: %s" % (len(batches), folder, batches[0].names))
    return dataset
