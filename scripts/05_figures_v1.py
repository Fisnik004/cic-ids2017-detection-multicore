"""Stage 5: publication figures (PNG, 300 dpi) and summary tables from saved results."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ids_research import results_io as R  # noqa: E402
from ids_research.benchmarks import amdahl_speedup  # noqa: E402
from ids_research.config import get_logger, load_config  # noqa: E402

log = get_logger("figures")
CFG = load_config()
FIG = CFG["paths"]["figures_dir"]
TAB = CFG["paths"]["tables_dir"]
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f5f9ff"] + R.SEQ_BLUE)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": R.TEXT, "xtick.color": R.TEXT_2, "ytick.color": R.TEXT_2, "text.color": R.TEXT,
    "axes.grid": True, "grid.color": R.GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    log.info("saved %s", name)


def model_line(ax, x, y, m, **kw):
    ax.plot(x, y, color=R.MODEL_COLORS[m], marker=R.MODEL_MARKERS[m], label=R.MODEL_LABELS[m],
            markeredgecolor="white", markeredgewidth=1, **kw)


# --------------------------------------------------------------------------- data
def fig_class_distribution():
    dist = R.csv("tables/class_distribution.csv")
    raw = R.js("metrics/data_summary.json")
    if dist is None or raw is None or "family_counts_raw" not in raw:
        return
    fam = dist["family"].tolist()
    raw_c = pd.Series(raw["family_counts_raw"]).reindex(fam)
    clean_c = dist.set_index("family")[["train", "test"]].sum(axis=1).reindex(fam)
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    y = np.arange(len(fam))
    ax.barh(y + 0.2, raw_c, height=0.38, color=R.PALETTE[0], label="raw records")
    ax.barh(y - 0.2, clean_c, height=0.38, color=R.PALETTE[1], label="unique, valid records")
    for yi, (r, c) in enumerate(zip(raw_c, clean_c)):
        ax.text(max(r, c) * 1.25, yi, f"{(1 - c / r) * 100:.0f}% removed", va="center", fontsize=6.5,
                color=R.TEXT_2)
    ax.set_yticks(y, fam)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, raw_c.max() * 30)
    ax.set_xlabel("flow records (log scale)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_class_distribution")


# --------------------------------------------------------------------------- performance
def fig_per_class_f1():
    res = R.csv("metrics/model_results.csv")
    if res is None:
        return
    models = [m for m in CFG["experiments"]["models"] if m in set(res.model)]
    mats, classes = [], None
    for m in models:
        pc = R.csv(f"metrics/per_class_multiclass_{m}.csv")
        if pc is None:
            return
        pc = pc.sort_values("support", ascending=False)
        classes = classes or pc["class"].tolist()
        mats.append(pc.set_index("class").loc[classes, "f1"].to_numpy())
    support = R.csv(f"metrics/per_class_multiclass_{models[0]}.csv").set_index("class").loc[classes, "support"]
    M = np.vstack(mats)
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.6 else R.TEXT)
    ax.set_xticks(range(len(classes)), [f"{c}\n(n={s:,})" for c, s in zip(classes, support)], fontsize=6)
    ax.set_yticks(range(len(models)), [R.MODEL_LABELS[m] for m in models])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("F1", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, "fig_per_class_f1")


def fig_confusion(model="rf"):
    cm = R.csv(f"metrics/confusion_multiclass_{model}.csv")
    if cm is None:
        return
    cm = cm.set_index(cm.columns[0])
    norm = cm.div(cm.sum(axis=1), axis=0).to_numpy()
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            if cm.iat[i, j] > 0:
                ax.text(j, i, f"{cm.iat[i, j]:,}" if cm.iat[i, j] < 1000 else f"{cm.iat[i, j] / 1000:.0f}k",
                        ha="center", va="center", fontsize=5.5, color="white" if norm[i, j] > 0.6 else R.TEXT)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(cm.index)), cm.index, fontsize=6)
    ax.set_xlabel("predicted family")
    ax.set_ylabel("true family")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("row share (recall)", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, f"fig_confusion_{model}")


def fig_learning_curve():
    lc = R.csv("metrics/learning_curve.csv")
    if lc is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.1))
    axes[0].plot(lc.train_rows, lc.macro_f1, color=R.PALETTE[0], marker="o", markeredgecolor="white",
                 label="proportional subsets")
    res = R.csv("metrics/model_results.csv")
    if res is not None:
        rf = res[(res.task == "multiclass") & (res.model == "rf")].iloc[0]
        for ax, yv in ((axes[0], rf.macro_f1), (axes[1], rf.train_s)):
            ax.plot([rf.train_rows], [yv], color=R.PALETTE[1], marker="D", ls="none", markersize=6,
                    markeredgecolor="white", label="minority-keeping sample")
    axes[0].legend(loc="lower right")
    axes[0].set_ylabel("macro-F1 (full test set)")
    axes[1].plot(lc.train_rows, lc.train_s, color=R.PALETTE[0], marker="o", markeredgecolor="white")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("training time (s, 8 threads)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("training rows")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_learning_curve")


# --------------------------------------------------------------------------- explainability
def fig_shap():
    d = R.path("shap/shap_values_binary.npz")
    imp = R.csv("shap/shap_importance_binary.csv")
    if not d.exists() or imp is None:
        return
    z = np.load(d, allow_pickle=True)
    shap_attack = z["shap"][:, :, 1]
    X = z["X"]
    feats = list(z["features"])
    top = imp["feature"].head(12).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    ax.barh(range(len(top)), imp.set_index("feature").loc[top, "mean_over_classes"], color=R.PALETTE[0],
            height=0.65)
    ax.set_yticks(range(len(top)), top, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("mean |SHAP| (probability)")
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) mean |SHAP|", loc="left")
    ax = axes[1]
    rng = np.random.default_rng(0)
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    for k, f in enumerate(top):
        j = feats.index(f)
        v = shap_attack[:, j]
        x = X[:, j]
        lo, hi = np.nanpercentile(x, [5, 95])
        c = np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)
        ax.scatter(v, k + rng.uniform(-0.28, 0.28, len(v)), c=c, cmap=cmap, s=3, linewidths=0, rasterized=True)
    ax.set_yticks(range(len(top)), [])
    ax.invert_yaxis()
    ax.axvline(0, color=R.TEXT_2, lw=0.8)
    ax.set_xlabel("SHAP value for P(attack)")
    ax.set_title("(b) SHAP value of each flow", loc="left")
    ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"], fontsize=6)
    cb.set_label("feature value", fontsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_shap_binary")


def fig_shap_families():
    """Per-family mean |SHAP|, each family scaled to its own maximum over ALL features.

    Rows: the six globally strongest features plus every feature that is in some family's
    own top three, so family-specific evidence (e.g. WebAttack timing features) is visible.
    Each family's own top three cells are outlined."""
    imp = R.csv("shap/shap_importance_multiclass.csv")
    pc = R.csv("metrics/per_class_multiclass_rf.csv")
    if imp is None:
        return
    imp = imp.set_index("feature")
    cls = [c for c in imp.columns if c != "mean_over_classes"]
    if pc is not None:                                   # same family order as the per-class figure
        cls = [c for c in pc.sort_values("support", ascending=False)["class"] if c in cls]
    norm = imp[cls] / imp[cls].max(axis=0)
    top3 = {c: list(norm[c].nlargest(3).index) for c in cls}
    rows = list(imp.index[:6])
    for c in cls:
        rows += [f for f in top3[c] if f not in rows]
    M = norm.loc[rows, cls].to_numpy()
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for j, c in enumerate(cls):
        for f in top3[c]:
            i = rows.index(f)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=R.PALETTE[1], lw=1.4))
    ax.axhline(5.5, color=R.TEXT_2, lw=0.8, ls="--")
    ax.set_xticks(range(len(cls)), cls, fontsize=6.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=6.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("mean |SHAP| / family maximum", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, "fig_shap_families")


# --------------------------------------------------------------------------- architecture
def fig_scaling():
    tr = R.csv("benchmarks/training_scaling.csv")
    fit = R.js("benchmarks/amdahl_fit.json")
    pi = R.csv("benchmarks/parallel_inference_scaling.csv")
    ing = R.csv("benchmarks/ingestion_scaling.csv")
    if tr is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True)
    pp = np.linspace(1, 8, 50)
    ax = axes[0]
    for m, g in tr.groupby("model"):
        model_line(ax, g.threads, g.speedup, m)
        if fit:
            ax.plot(pp, amdahl_speedup(pp, fit[m]["amdahl_f_physical_cores"]), color=R.MODEL_COLORS[m], lw=1,
                    ls=":")
    ax.set_title("(a) model training", loc="left")
    ax.set_ylabel("speedup T(1)/T(p)")
    panels = [(axes[1], pi, "(b) inference, processes"), (axes[2], ing, "(c) CSV ingestion, processes")]
    for ax, df, title in panels:
        if df is None:
            ax.set_visible(False)
            continue
        if "model" in df:
            for m, g in df.groupby("model"):
                model_line(ax, g.threads, g.speedup, m)
        else:
            ax.plot(df.threads, df.speedup, color=R.PALETTE[4], marker="o", markeredgecolor="white",
                    label="parse+clean+Parquet")
            ax.legend(loc="upper left")
        ax.set_title(title, loc="left")
    for ax in axes:
        ax.plot([1, 8], [1, 8], color=R.TEXT_2, lw=0.8, ls="--", label="_ideal")
        ax.axvline(4, color="#cccccc", lw=0.8)
        ax.set_xlabel("threads / workers p")
        ax.set_xticks([1, 2, 4, 6, 8])
    axes[0].text(4.1, 7.2, "4 physical\ncores", fontsize=6, color=R.TEXT_2)
    h, lab = axes[0].get_legend_handles_labels()
    if pi is not None:
        h2, l2 = axes[1].get_legend_handles_labels()
        for hh, ll in zip(h2, l2):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_scaling")


def fig_batch():
    bi = R.csv("benchmarks/batch_inference.csv")
    if bi is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for m, g in bi.groupby("model"):
        for p, ls in ((1, "-"), (8, "--")):
            gg = g[g.threads == p].sort_values("batch_size")
            lab = R.MODEL_LABELS[m] if p == 1 else None
            axes[0].plot(gg.batch_size, gg.throughput_rows_s, color=R.MODEL_COLORS[m], marker=R.MODEL_MARKERS[m],
                         ls=ls, label=lab, markeredgecolor="white")
            axes[1].plot(gg.batch_size, gg.latency_median_ms, color=R.MODEL_COLORS[m], marker=R.MODEL_MARKERS[m],
                         ls=ls, markeredgecolor="white")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("batch size (flows)")
    axes[0].set_ylabel("throughput (flows/s)")
    axes[1].set_ylabel("median latency per batch (ms)")
    axes[0].set_title("(a) throughput", loc="left")
    axes[1].set_title("(b) latency", loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=R.TEXT_2, ls="-"), plt.Line2D([], [], color=R.TEXT_2, ls="--")]
    lab += ["1 thread", "8 threads"]
    fig.legend(h, lab, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig_batch")


def fig_storage():
    sto = R.csv("benchmarks/storage.csv")
    if sto is None:
        return
    reads = sto[sto.operation.str.startswith("read")].groupby(["format", "operation"]).agg(
        wall=("wall_s", "mean"), sd=("wall_s", "std"), size=("size_mb", "max"), rss=("rss_peak_mb", "max")
    ).reset_index()
    order = ["raw CSV (c parser)", "raw CSV (pyarrow parser)", "cleaned CSV", "Parquet (snappy)", "Parquet (zstd)"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1))
    full = reads[~reads.operation.str.contains("columns") | reads.operation.eq("read all columns")]
    full = full[full.operation.isin(["read all + parse", "read all columns"])].set_index("format").reindex(order)
    proj = reads[reads.operation.str.match(r"read \d+ columns")].set_index("format").reindex(order)
    y = np.arange(len(order))
    axes[0].barh(y, full["size"], color=R.PALETTE[0], height=0.6)
    for yi, v in zip(y, full["size"]):
        axes[0].text(v + 15, yi, f"{v:,.0f}", va="center", fontsize=6.5)
    axes[0].set_xlabel("size on disk (MB)")
    axes[0].set_yticks(y, order)
    axes[0].set_xlim(0, full["size"].max() * 1.25)
    ekw = dict(ecolor=R.TEXT_2, elinewidth=0.8, capsize=0)
    axes[1].barh(y - 0.2, full["wall"], height=0.38, color=R.PALETTE[0], xerr=full["sd"], error_kw=ekw,
                 label="all columns")
    axes[1].barh(y + 0.2, proj["wall"], height=0.38, color=R.PALETTE[1], xerr=proj["sd"], error_kw=ekw,
                 label="6 columns")
    axes[1].set_yticks(y, [])
    axes[1].set_xlabel("read time (s)")
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axes[0].set_title("(a) storage footprint", loc="left")
    axes[1].set_title("(b) load into pandas", loc="left")
    fig.tight_layout()
    save(fig, "fig_storage")


def fig_pipeline():
    """Architecture of the analytics pipeline (boxes and arrows)."""
    fig, ax = plt.subplots(figsize=(6.6, 1.35))
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 22)
    ax.axis("off")
    boxes = [
        ("Ingestion", "8 CSV files\n2.83 M flows\nparallel parsing"),
        ("Preparation", "NaN/inf filter\nde-duplication\nfloat32, Parquet"),
        ("Splitting","stratified 70/30\nminority-keeping\ntraining sample"),
        ("Models", "LR, DT, RF, HGB\nbinary and\n9 families"),
        ("Explanation", "TreeSHAP\nglobal, per family\nand per flow"),
        ("Benchmarks", "CPU, memory,\nlatency and\nthroughput"),
    ]
    w, gap = 14.4, 2.7
    for i, (t, s) in enumerate(boxes):
        x = i * (w + gap) + 0.5
        ax.add_patch(plt.Rectangle((x, 2), w, 18, facecolor="#f3f7fd", edgecolor=R.PALETTE[0], lw=1))
        ax.text(x + w / 2, 16.5, t, ha="center", va="center", fontsize=7, weight="bold")
        ax.text(x + w / 2, 8.3, s, ha="center", va="center", fontsize=5.8, color=R.TEXT_2, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.2, 11), xytext=(x + w + 0.2, 11),
                        arrowprops=dict(arrowstyle="-|>", color=R.TEXT_2, lw=1))
    save(fig, "fig_pipeline")


# --------------------------------------------------------------------------- tables
def tables():
    res = R.csv("metrics/model_results.csv")
    if res is not None:
        res["Model"] = res.model.map(R.MODEL_LABELS)
        b = res[res.task == "binary"]
        b[["Model", "accuracy", "precision", "recall_detection_rate", "f1", "f1_ci_low", "f1_ci_high",
           "false_positive_rate", "mcc", "roc_auc", "pr_auc", "fp", "fn"]].to_csv(TAB / "binary_results.csv",
                                                                                 index=False)
        m = res[res.task == "multiclass"]
        m[["Model", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
           "macro_f1_ci_low", "macro_f1_ci_high", "weighted_f1", "mcc", "train_s", "predict_s",
           "predict_throughput_rows_s", "model_size_mb", "train_rss_delta_mb"]].to_csv(
            TAB / "multiclass_results.csv", index=False)


def main():
    for f in (fig_pipeline, fig_class_distribution, fig_per_class_f1, fig_confusion, fig_learning_curve, fig_shap,
              fig_shap_families, fig_scaling, fig_batch, fig_storage, tables):
        try:
            f()
        except Exception as exc:  # noqa: BLE001
            log.exception("%s failed: %s", f.__name__, exc)


if __name__ == "__main__":
    main()
