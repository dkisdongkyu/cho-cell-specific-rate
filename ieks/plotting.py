"""Figures: convergence, estimates of one batch and state reconstruction."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
COLORS = {"bm": "red", "eaekf": "darkorange", "eks": "magenta", "ieks": "royalblue"}


def _std(cov):
    return np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 0.0))


def _labels(batch):
    states = ["$%s~(%s)$" % (a, u) for a, u in zip(batch.abbreviations, batch.units)]
    rate_syms = ["\\mu_{\\mathrm{net}}"] + ["\\nu_%s" % a for a in batch.abbreviations[1:]]
    rates = ["$%s~(%s)$" % (s, u) for s, u in zip(rate_syms, batch.rate_units)]
    return states, rates


def plot_convergence(curves, tol, path):
    """curves: list of (label, results, color, linestyle). Wall time per batch is shown in a box."""
    style = dict(STYLE, **{"font.size": 8, "axes.linewidth": 0.7, "xtick.direction": "in",
                           "ytick.direction": "in", "xtick.major.size": 3, "ytick.major.size": 3})
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.4, 2.7))
        handles, n_max, box = [], 1, ["Wall time per batch"]
        for label, results, color, ls in curves:
            hists = [np.asarray(r["convergence"], dtype=float) for r in results.values()]
            for h in hists:
                ax.semilogy(np.arange(1, h.size + 1), h, color=color, linestyle=ls, linewidth=1.0, alpha=0.55,
                            marker="o", markersize=2.6, markerfacecolor=color, markeredgecolor="none")
            n_max = max(n_max, max(h.size for h in hists))
            handles.append(Line2D([], [], color=color, linestyle=ls, linewidth=1.4, marker="o", markersize=3.2,
                                  label="%s (%d batches)" % (label, len(hists))))
            t = np.array([r["timing"]["total_time"] for r in results.values()])
            box.append(r"%s: $%.2f \pm %.2f$ s" % (label, t.mean(), t.std(ddof=1) if t.size > 1 else 0.0))

        ax.axhline(tol, color="0.35", linestyle=(0, (4, 3)), linewidth=0.9, zorder=0)
        ax.set_xlabel("IEKS iteration")
        ax.set_ylabel("Normalized maximum state change")
        ax.set_xticks(np.arange(1, n_max + 1))
        ax.set_xlim(0.7, n_max + 0.3)
        ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper right", handlelength=2.2)
        ax.text(0.8, tol * 1.25, r"tolerance $\epsilon = 10^{%d}$" % int(round(np.log10(tol))),
                va="bottom", ha="left", fontsize=6.8, color="0.30")
        ax.text(0.03, 0.03, "\n".join(box), transform=ax.transAxes, va="bottom", ha="left", fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f4f6f8", ec="0.7", lw=0.6))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 6.0, hi)
        fig.tight_layout(pad=0.4)
        fig.savefig(path)
        plt.close(fig)


def plot_estimates(batch, res, path, methods=("bm", "eaekf", "eks", "ieks"), xticks=None):
    """States (top row) and specific rates (bottom row) of one batch, IEKS with +-2 sigma."""
    n = batch.n_vars
    state_labels, rate_labels = _labels(batch)
    ieks = res["ieks"]
    t = ieks["Time (day)"].to_numpy(dtype=float)
    sd = _std(res["ieks_cov"])
    meas = batch.meas
    names = {"bm": "BM", "eaekf": "EA-EKF", "eks": "EKS"}
    styles = {"bm": "-", "eaekf": "-.", "eks": ":"}
    fs, lw, ms = 18, 1.75, 7
    band = (Patch(facecolor=COLORS["ieks"], edgecolor="none", alpha=0.3),)

    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, n, figsize=(3.3 * n, 8))
        for i in range(n):
            ax = axs[0, i]
            h0 = []
            y = meas.iloc[:, i + 2].to_numpy(dtype=float)
            h0.append((ax.plot(meas["Time (day)"], y, "+", ms=ms, color=COLORS["bm"], zorder=20)[0], "Measured"))
            mean = ieks.iloc[:, i + 2].to_numpy(dtype=float)
            ax.fill_between(t, mean - 2 * sd[:, i], mean + 2 * sd[:, i], color=COLORS["ieks"], alpha=0.3,
                            linewidth=0, zorder=15)
            ax.plot(t, mean, color=COLORS["ieks"], linewidth=lw, zorder=16)
            post = (ieks["Type"] == "post-sampling").to_numpy()
            ax.plot(t[post], mean[post], "s", ms=ms, mec=COLORS["ieks"], mfc="none", zorder=17)
            h0.append((band + (Line2D([0], [0], color=COLORS["ieks"], linewidth=lw, marker="s", markersize=ms,
                                      markeredgecolor=COLORS["ieks"], markerfacecolor="none"),),
                       "IEKS (w/ $\\pm 2\\sigma$)"))
            y_max = np.nanmax([np.nanmax(y), np.nanmax(mean + 2 * sd[:, i])])
            if np.isfinite(y_max) and y_max > 0:
                ax.set_ylim(-0.05 * y_max, 1.1 * y_max)
            ax.set_ylabel(state_labels[i], fontsize=fs)

            ax = axs[1, i]
            j = n + 1 + i
            h1 = []
            for m in methods:
                if m == "ieks":
                    continue
                df = res[m]
                line = ax.plot(df["Time (day)"], df.iloc[:, j + 2], styles[m], color=COLORS[m], linewidth=lw,
                               zorder={"bm": 10, "eaekf": 11, "eks": 22}[m])[0]
                h1.append((line, names[m]))
            mean = ieks.iloc[:, j + 2].to_numpy(dtype=float)
            ax.fill_between(t, mean - 2 * sd[:, j], mean + 2 * sd[:, j], color=COLORS["ieks"], alpha=0.3,
                            linewidth=0, zorder=13)
            ax.plot(t, mean, color=COLORS["ieks"], linewidth=lw, zorder=14)
            h1.append((band + (Line2D([0], [0], color=COLORS["ieks"], linewidth=lw),), "IEKS (w/ $\\pm 2\\sigma$)"))
            ax.set_ylabel(rate_labels[i], fontsize=fs)

            for ax in axs[:, i]:
                ax.set_xlabel("Time (day)", fontsize=fs)
                ax.tick_params(labelsize=fs)
                if xticks is not None:
                    ax.set_xticks(xticks)
            if i == 0:
                legend0, legend1 = h0, h1

        hm = {tuple: HandlerTuple(ndivide=1, pad=0.0)}
        fig.legend(*zip(*legend0), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1), frameon=False,
                   fontsize=fs, handler_map=hm)
        fig.legend(*zip(*legend1), loc="center", ncol=5, bbox_to_anchor=(0.5, 0.465), frameon=False,
                   fontsize=fs, handler_map=hm)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.subplots_adjust(hspace=0.45)
        fig.savefig(path)
        plt.close(fig)


def plot_reconstruction(batch, est_eks, rec_eks, est_ieks, rec_ieks, path, xticks=None):
    """Estimated vs reconstructed states for EKS (top row) and IEKS (bottom row)."""
    n = batch.n_vars
    state_labels, _ = _labels(batch)
    meas = batch.meas
    fs, lw = 13, 2.5
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, n, figsize=(2.5 * n, 5))
        for i in range(n):
            vals = np.concatenate([d.iloc[:, i + 2].to_numpy(dtype=float)
                                   for d in (est_eks, rec_eks, est_ieks, rec_ieks)]
                                  + [meas.iloc[:, i + 2].to_numpy(dtype=float)])
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = (hi - lo) * 0.05 or 0.1
            for row, (name, est, rec) in enumerate((("EKS", est_eks, rec_eks), ("IEKS", est_ieks, rec_ieks))):
                ax = axs[row, i]
                ax.plot(est["Time (day)"], est.iloc[:, i + 2], color="darkgrey", linewidth=lw,
                        label="Estimated (%s)" % name)
                ax.plot(rec["Time (day)"], rec.iloc[:, i + 2], color="green", linestyle=(0, (1, 1.25)),
                        linewidth=lw, label="Reconstructed")
                ax.plot(meas["Time (day)"], meas.iloc[:, i + 2], "+", color="red", markersize=7,
                        markeredgewidth=1, label="Measured")
                ax.set_ylabel(state_labels[i], fontsize=fs)
                ax.set_xlabel("Time (day)", fontsize=fs)
                ax.set_ylim(lo - pad, hi + pad)
                ax.tick_params(labelsize=fs)
                if xticks is not None:
                    ax.set_xticks(xticks)
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
                   bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=fs)
        fig.legend(*axs[1, 0].get_legend_handles_labels(), loc="center", ncol=3,
                   bbox_to_anchor=(0.5, 0.45), frameon=False, fontsize=fs)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.subplots_adjust(hspace=0.7)
        fig.savefig(path)
        plt.close(fig)
