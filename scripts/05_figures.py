"""Stage 5 (revision): figures for the 6-page IEEE paper (PNG, 300 dpi).

Column-width figures are 3.4 in wide, full-width ones 7.0 in. The v1 script (10 figures for the
long report) is kept as scripts/05_figures_v1.py.
  fig_confusion_rf     multiclass RF, random protocol, first seed (v1 Fig. 5)
  fig_shap_grouped     binary RF, grouped features, range over 5 seeds, HGB rank (v1 Fig. 6a)
  fig_shap_families    per-family profile, grouped features (v1 Fig. 7)
  fig_scaling          speedup, Karp-Flatt and effective frequency with the controls (v1 Fig. 9a)
  fig_batch            batch throughput/latency and forest-size inference (v1 Fig. 10)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ids_research import results_io as R  # noqa: E402
from ids_research.benchmarks import scaling_summary  # noqa: E402
from ids_research.config import get_logger, load_config  # noqa: E402

log = get_logger("figures")
CFG = load_config()
FIG = CFG["paths"]["figures_dir"]
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f5f9ff"] + R.SEQ_BLUE)
COL, FULL = 3.4, 7.0
SHORT = {"logreg": "LR", "dtree": "DT", "rf": "RF", "hgb": "HGB"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": R.TEXT, "xtick.color": R.TEXT_2, "ytick.color": R.TEXT_2, "text.color": R.TEXT,
    "axes.grid": True, "grid.color": R.GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    log.info("saved %s", name)


def short_group(g: str, n: int = 26) -> str:
    base, _, rest = g.partition(" (+")
    base = base if len(base) <= n else base[: n - 1] + "."
    return base + (f" (+{rest}" if rest else "")


# --------------------------------------------------------------------------- detection
def fig_confusion(model="rf", protocol="random"):
    cm = R.csv(f"metrics/confusion_{protocol}_multiclass_{model}.csv")
    if cm is None:
        return
    cm = cm.set_index(cm.columns[0])
    order = cm.sum(axis=1).sort_values(ascending=False).index
    cm = cm.loc[order, order]
    norm = cm.div(cm.sum(axis=1), axis=0).to_numpy()
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    im = ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            v = cm.iat[i, j]
            if v > 0:
                ax.text(j, i, f"{v:,}" if v < 1000 else f"{v / 1000:.0f}k", ha="center", va="center",
                        fontsize=5.2, color="white" if norm[i, j] > 0.6 else R.TEXT)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=55, ha="right", fontsize=6)
    ax.set_yticks(range(len(cm.index)), cm.index, fontsize=6)
    ax.set_xlabel("predicted family")
    ax.set_ylabel("true family")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("row share (recall)", fontsize=6.5)
    cb.outline.set_visible(False)
    save(fig, f"fig_confusion_{model}")


# --------------------------------------------------------------------------- explanations
def fig_shap_grouped(k: int = 10):
    g = R.csv("shap/grouped_importance_binary.csv")
    if g is None:
        return
    g = g.head(k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    y = np.arange(len(g))
    ax.barh(y, g.mean_abs_shap, height=0.62, color=R.PALETTE[0])
    ax.errorbar(g.mean_abs_shap, y, xerr=[g.mean_abs_shap - g.min_over_seeds, g.max_over_seeds - g.mean_abs_shap],
                fmt="none", ecolor=R.TEXT, elinewidth=0.8, capsize=1.5)
    for yi, (v, hr) in enumerate(zip(g.max_over_seeds, g.hgb_rank)):
        ax.text(v * 1.02 + 0.0004, yi, f"HGB #{hr:.0f}", va="center", fontsize=5.5, color=R.TEXT_2)
    ax.set_yticks(y, [short_group(s) for s in g.group], fontsize=6)
    ax.set_xlabel("mean |SHAP| for P(attack), binary RF")
    ax.set_xlim(0, g.max_over_seeds.max() * 1.28)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_shap_grouped")


def fig_shap_families(n_global: int = 5, n_own: int = 2):
    prof = R.csv("shap/family_profile_multiclass.csv")
    gi = R.csv("shap/grouped_importance_binary.csv")
    if prof is None or gi is None:
        return
    prof = prof.set_index("family").sort_values("n_flows", ascending=False)
    n = prof.pop("n_flows")
    norm = prof.div(prof.max(axis=1), axis=0)
    rows = [r for r in gi.group[:n_global] if r in norm.columns]
    own = {f: list(norm.loc[f].nlargest(n_own).index) for f in norm.index}
    for f in norm.index:
        rows += [r for r in own[f] if r not in rows]
    M = norm[rows].T.to_numpy()
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for j, f in enumerate(norm.index):
        for r in own[f]:
            i = rows.index(r)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=R.PALETTE[1], lw=1.1))
    ax.axhline(len([r for r in gi.group[:n_global] if r in norm.columns]) - 0.5, color=R.TEXT_2, lw=0.7, ls="--")
    ax.set_xticks(range(len(norm.index)), [f"{f}\n({n[f]})" for f in norm.index], rotation=55, ha="right",
                  fontsize=5.6)
    ax.set_yticks(range(len(rows)), [short_group(r, 22) for r in rows], fontsize=5.8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean |SHAP| / family max.", fontsize=6)
    cb.outline.set_visible(False)
    save(fig, "fig_shap_families")


# --------------------------------------------------------------------------- architecture
def scaling_table() -> pd.DataFrame | None:
    frames = [R.csv("benchmarks/training_runs.csv"), R.csv("benchmarks/training_runs_turbo_off.csv")]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    return scaling_summary(pd.concat(frames, ignore_index=True))


def fig_scaling():
    s = scaling_table()
    if s is None:
        return
    styles = {"default": ("-", "turbo on (default)"), "turbo_off": ("--", "turbo off (max. state 99%)"),
              "cache_resident": (":", "cache-resident data")}
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.85))
    for (m, cond), g in s.groupby(["model", "condition"]):
        ls, _ = styles[cond]
        kw = dict(color=R.MODEL_COLORS[m], marker=R.MODEL_MARKERS[m], ls=ls, markeredgecolor="white",
                  markeredgewidth=0.6)
        axes[0].plot(g.threads, g.speedup, **kw)
        gk = g[g.threads > 1]
        axes[1].plot(gk.threads, gk.karp_flatt, **kw)
        axes[2].plot(g.threads, g.freq_eff_mhz / 1000, **kw)
    axes[0].plot([1, 8], [1, 8], color=R.TEXT_2, lw=0.7, ls="--")
    axes[0].set_ylabel("speedup T(1)/T(p)")
    axes[0].set_title("(a) training speedup", loc="left")
    axes[1].set_ylabel("Karp-Flatt serial fraction e")
    axes[1].set_title("(b) Karp-Flatt metric", loc="left")
    axes[2].set_ylabel("effective clock (GHz)")
    axes[2].set_title("(c) effective clock frequency", loc="left")
    for ax in axes:
        ax.axvline(4, color="#cccccc", lw=0.7)
        ax.set_xlabel("threads p (pinned, physical cores first)")
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    h = [plt.Line2D([], [], color=R.MODEL_COLORS[m], marker=R.MODEL_MARKERS[m], ls="-", markeredgecolor="white")
         for m in ("rf", "hgb")]
    lab = ["Random Forest", "Hist. Gradient Boosting (p <= 4)"]
    for cond in ("default", "turbo_off", "cache_resident"):
        if cond in set(s.condition):
            h.append(plt.Line2D([], [], color=R.TEXT_2, ls=styles[cond][0]))
            lab.append(styles[cond][1])
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_scaling")


def fig_batch():
    bi = R.csv("benchmarks/batch_inference.csv")
    fs = R.csv("benchmarks/forest_size.csv")
    if bi is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.85))
    for m, g in bi.groupby("model"):
        for p, ls in ((1, "-"), (8, "--")):
            gg = g[g.threads == p].sort_values("batch_size")
            kw = dict(color=R.MODEL_COLORS[m], marker=R.MODEL_MARKERS[m], ls=ls, markeredgecolor="white",
                      markeredgewidth=0.6)
            axes[0].plot(gg.batch_size, gg.throughput_rows_s, label=R.MODEL_LABELS[m] if p == 1 else None, **kw)
            axes[1].plot(gg.batch_size, gg.latency_median_ms, **kw)
    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch size (flows per call)")
    axes[0].set_ylabel("throughput (flows/s)")
    axes[1].set_ylabel("median time per call (ms)")
    axes[0].set_title("(a) throughput", loc="left")
    axes[1].set_title("(b) time per predict call", loc="left")
    if fs is not None:
        g = fs.groupby(["trees", "threads"]).agg(mb=("in_memory_mb", "first"), us=("us_per_flow_per_tree", "median"),
                                                 fps=("flows_per_s", "median")).reset_index()
        for p, ls in ((1, "-"), (4, "--")):
            gg = g[g.threads == p]
            axes[2].plot(gg.mb, gg.us * 1000, color=R.MODEL_COLORS["rf"], marker="^", ls=ls, markeredgecolor="white")
        axes[2].set_yscale("log")
        for x, lab in ((0.5, "L2 (512 KB/core)"), (8, "L3 (8 MB)")):
            axes[2].axvline(x, color="#bbbbbb", lw=0.7)
            axes[2].text(x * 1.08, axes[2].get_ylim()[1] * 0.97, lab, fontsize=5.5, color=R.TEXT_2, va="top")
        axes[2].set_xscale("log")
        axes[2].set_xlabel("RF node arrays in memory (MB), 1 to 100 trees")
        axes[2].set_ylabel("ns per flow per tree")
        axes[2].set_title("(c) RF inference cost vs forest size", loc="left")
    else:
        axes[2].set_visible(False)
    h, lab = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=R.TEXT_2, ls="-"), plt.Line2D([], [], color=R.TEXT_2, ls="--")]
    lab += ["1 thread", "8 threads (c: 4)"]
    fig.legend(h, lab, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_batch")


def main():
    for f in (fig_confusion, fig_shap_grouped, fig_shap_families, fig_scaling, fig_batch):
        try:
            f()
        except Exception as exc:  # noqa: BLE001
            log.exception("%s failed: %s", f.__name__, exc)


if __name__ == "__main__":
    main()
