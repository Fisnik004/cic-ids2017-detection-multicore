"""Interactive research dashboard.

Run:  .venv\\Scripts\\streamlit run dashboard\\app.py
Every chart reads the saved experiment outputs in results/; the "Live scoring" tab loads
the trained models and scores real held-out CIC-IDS2017 flows (or an uploaded CSV).
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from threadpoolctl import threadpool_limits

from ids_research import data as D
from ids_research import results_io as R
from ids_research.config import PROJECT_ROOT, load_config, load_json
from ids_research.explain import local_explanation, tree_explainer
from ids_research.models import set_n_jobs
from ids_research.profiling import measure

st.set_page_config(page_title="IDS Big Data & Architecture", layout="wide")
CFG = load_config()
P = CFG["paths"]
LAYOUT = dict(template="plotly_white", font=dict(color=R.TEXT), margin=dict(l=10, r=10, t=40, b=10))
MODEL_COLOR_MAP = {R.MODEL_LABELS[k]: v for k, v in R.MODEL_COLORS.items()}


@st.cache_data
def load_test_sample(n: int = 50000) -> pd.DataFrame:
    test = pd.read_parquet(P["processed_dir"] / "test.parquet")
    return test.sample(n=min(n, len(test)), random_state=CFG["seed"]).reset_index(drop=True)


@st.cache_data
def features() -> list[str]:
    return load_json(P["processed_dir"] / "features.json")["features"]


@st.cache_resource
def load_model(task: str, name: str):
    return joblib.load(P["models_dir"] / f"{task}_{name}.joblib")


@st.cache_resource
def load_explainer(task: str, name: str):
    return tree_explainer(load_model(task, name))


def need(df, what: str) -> bool:
    if df is None:
        st.info(f"{what} not available yet: run the corresponding script in scripts/.")
        return False
    return True


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Model"] = df["model"].map(R.MODEL_LABELS)
    return df


st.title("Architecture-aware big data analytics for network intrusion detection")
st.caption("CIC-IDS2017 (official MachineLearningCSV release) - results produced on this machine.")

tabs = st.tabs(["Overview", "Detection performance", "Explainability", "Computer architecture", "Live scoring"])

# --------------------------------------------------------------------------- overview
with tabs[0]:
    summ, sysi = R.js("metrics/data_summary.json"), R.js("system_info.json")
    if need(summ, "Data summary"):
        c = st.columns(5)
        c[0].metric("Raw flows", f"{summ['rows_raw']:,}")
        c[1].metric("Invalid (NaN/inf) removed", f"{summ['rows_raw'] - summ['rows_after_validity_filter']:,}")
        c[2].metric("Duplicates removed", f"{summ['deduplication']['exact_duplicates_removed']:,}")
        c[3].metric("Unique flows used", f"{summ['deduplication']['rows_out']:,}")
        c[4].metric("Features", summ["n_features"])
        dist = R.csv("tables/class_distribution.csv")
        if dist is not None:
            long = dist.melt(id_vars="family", var_name="split", value_name="flows")
            fig = px.bar(long, x="flows", y="family", color="split", barmode="group", orientation="h",
                         log_x=True, color_discrete_sequence=R.PALETTE, title="Flows per family (log scale)")
            fig.update_layout(**LAYOUT, yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(dist, hide_index=True)
    if sysi:
        st.subheader("Hardware and software")
        st.json({k: sysi[k] for k in ("cpu_name", "cpu_physical_cores", "cpu_logical_cores", "ram_total_gb",
                                      "platform", "python", "packages") if k in sysi}, expanded=False)

# --------------------------------------------------------------------------- performance
with tabs[1]:
    res = R.csv("metrics/model_results.csv")
    if need(res, "Model results"):
        task = st.radio("Task", ["binary", "multiclass"], horizontal=True, key="perf_task")
        sub = labelled(res[res.task == task])
        if task == "binary":
            cols = ["Model", "accuracy", "precision", "recall_detection_rate", "f1", "false_positive_rate",
                    "mcc", "roc_auc", "pr_auc", "train_s", "predict_throughput_rows_s", "model_size_mb"]
            metric = "f1"
        else:
            cols = ["Model", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                    "weighted_f1", "mcc", "train_s", "predict_throughput_rows_s", "model_size_mb"]
            metric = "macro_f1"
        st.dataframe(sub[[c for c in cols if c in sub]].round(4), hide_index=True)
        lo, hi = (f"{metric}_ci_low", f"{metric}_ci_high")
        fig = go.Figure()
        for _, r in sub.iterrows():
            fig.add_trace(go.Bar(x=[r["Model"]], y=[r[metric]], name=r["Model"],
                                 marker_color=R.MODEL_COLORS[r["model"]],
                                 error_y=dict(type="data", symmetric=False, array=[r[hi] - r[metric]],
                                              arrayminus=[r[metric] - r[lo]])))
        fig.update_layout(**LAYOUT, title=f"{metric} with 95 % bootstrap CI", showlegend=False,
                          yaxis=dict(range=[max(0, sub[lo].min() - 0.05), 1.0]))
        st.plotly_chart(fig, width="stretch")

        frames = []
        for m in sub["model"]:
            pc = R.csv(f"metrics/per_class_{task}_{m}.csv")
            if pc is not None:
                pc["Model"] = R.MODEL_LABELS[m]
                frames.append(pc)
        if frames:
            pc = pd.concat(frames)
            heat = pc.pivot(index="Model", columns="class", values="f1")
            order = pc.drop_duplicates("class").sort_values("support", ascending=False)["class"]
            fig = px.imshow(heat[order], text_auto=".3f", color_continuous_scale=R.SEQ_BLUE, zmin=0, zmax=1,
                            aspect="auto", title="Per-class F1 (columns ordered by test support)")
            fig.update_layout(**LAYOUT)
            st.plotly_chart(fig, width="stretch")
        m_sel = st.selectbox("Confusion matrix for", sub["model"], format_func=R.MODEL_LABELS.get)
        cm = R.csv(f"metrics/confusion_{task}_{m_sel}.csv")
        if cm is not None:
            cm = cm.set_index(cm.columns[0])
            norm = cm.div(cm.sum(axis=1), axis=0)
            fig = px.imshow(norm, text_auto=".2f", color_continuous_scale=R.SEQ_BLUE, zmin=0, zmax=1,
                            labels=dict(x="Predicted", y="True", color="Row share"),
                            title=f"Row-normalised confusion matrix - {R.MODEL_LABELS[m_sel]}")
            fig.update_traces(customdata=cm.to_numpy(), hovertemplate="true %{y}<br>pred %{x}<br>share %{z:.3f}"
                              "<br>flows %{customdata}<extra></extra>")
            fig.update_layout(**LAYOUT)
            st.plotly_chart(fig, width="stretch")

    ab = R.csv("metrics/imbalance_ablation_per_class.csv")
    if ab is not None:
        st.subheader("Class-imbalance ablation (multiclass recall per family)")
        ab["setting"] = ab["model"].map(R.MODEL_LABELS) + " / class_weight=" + ab["class_weight"]
        fig = px.imshow(ab.pivot(index="setting", columns="class", values="recall"), text_auto=".2f",
                        color_continuous_scale=R.SEQ_BLUE, zmin=0, zmax=1, aspect="auto")
        fig.update_layout(**LAYOUT)
        st.plotly_chart(fig, width="stretch")
    lc = R.csv("metrics/learning_curve.csv")
    if lc is not None:
        st.subheader("Learning curve (Random Forest, multiclass)")
        c1, c2 = st.columns(2)
        f1 = px.line(lc, x="train_rows", y="macro_f1", markers=True, log_x=True, title="Macro-F1 vs training rows")
        f2 = px.line(lc, x="train_rows", y="train_s", markers=True, log_x=True, log_y=True,
                     title="Training time (s) vs training rows")
        for f in (f1, f2):
            f.update_traces(line_color=R.PALETTE[0])
            f.update_layout(**LAYOUT)
        c1.plotly_chart(f1, width="stretch")
        c2.plotly_chart(f2, width="stretch")

# --------------------------------------------------------------------------- explainability
with tabs[2]:
    task = st.radio("Task", ["binary", "multiclass"], horizontal=True, key="shap_task")
    imp = R.csv(f"shap/shap_importance_{task}.csv")
    if need(imp, "SHAP results"):
        k = st.slider("Top features", 5, 30, 15)
        top = imp.head(k)
        fig = px.bar(top[::-1], x="mean_over_classes", y="feature", orientation="h",
                     title=f"Mean |SHAP| (Random Forest, {task})", color_discrete_sequence=[R.PALETTE[0]])
        fig.update_layout(**LAYOUT, xaxis_title="mean |SHAP value| (probability units)")
        st.plotly_chart(fig, width="stretch")
        if task == "multiclass":
            cls_cols = [c for c in imp.columns if c not in ("feature", "mean_over_classes")]
            fig = px.imshow(top.set_index("feature")[cls_cols], color_continuous_scale=R.SEQ_BLUE, aspect="auto",
                            title="Mean |SHAP| per attack family")
            fig.update_layout(**LAYOUT)
            st.plotly_chart(fig, width="stretch")
        comp = R.csv(f"shap/importance_comparison_{task}.csv")
        if comp is not None:
            fig = px.scatter(comp, x="impurity_rank", y="shap_rank", hover_name="feature",
                             title="Rank agreement: SHAP vs impurity importance (1 = most important)",
                             color_discrete_sequence=[R.PALETTE[0]])
            fig.update_traces(marker=dict(size=9, line=dict(width=2, color="white")))
            fig.update_layout(**LAYOUT)
            st.plotly_chart(fig, width="stretch")

    st.subheader("Explain a single held-out flow")
    try:
        sample = load_test_sample()
        fam = st.selectbox("Attack family", sorted(sample[D.FAMILY_COL].astype(str).unique()))
        pool = sample[sample[D.FAMILY_COL].astype(str) == fam]
        i = st.number_input("Flow index within family", 0, len(pool) - 1, 0)
        row = pool.iloc[int(i)]
        x = row[features()].to_numpy(np.float32)
        model = load_model("multiclass", "rf")
        proba = model.predict_proba(x.reshape(1, -1))[0]
        classes = list(model.classes_)
        pred = classes[int(np.argmax(proba))]
        st.write(f"True family **{fam}**, predicted **{pred}** (p = {proba.max():.3f})")
        loc = local_explanation(load_explainer("multiclass", "rf"), x, features(), classes.index(pred)).head(12)
        fig = px.bar(loc[::-1], x="shap", y="feature", orientation="h", hover_data=["value"],
                     color=np.where(loc["shap"][::-1] > 0, "raises", "lowers"),
                     color_discrete_map={"raises": R.PALETTE[7], "lowers": R.PALETTE[0]},
                     title=f"Contributions to P({pred}); base value {loc.attrs['base_value']:.3f}")
        fig.update_layout(**LAYOUT, legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    except FileNotFoundError:
        st.info("Trained models not found: run scripts/02_train_evaluate.py first.")

# --------------------------------------------------------------------------- architecture
with tabs[3]:
    tr = R.csv("benchmarks/training_scaling.csv")
    if need(tr, "Training scaling benchmark"):
        tr = labelled(tr)
        c1, c2 = st.columns(2)
        fig = px.line(tr, x="threads", y="speedup", color="Model", markers=True, error_y=None,
                      color_discrete_map=MODEL_COLOR_MAP, title="Training speedup T(1)/T(p)")
        fig.add_trace(go.Scatter(x=[1, 8], y=[1, 8], mode="lines", name="ideal",
                                 line=dict(color=R.TEXT_2, dash="dot", width=1)))
        fig.add_vline(x=4, line=dict(color=R.GRID, dash="dash"), annotation_text="4 physical cores")
        c1.plotly_chart(fig.update_layout(**LAYOUT), width="stretch")
        fig = px.line(tr, x="threads", y="efficiency", color="Model", markers=True,
                      color_discrete_map=MODEL_COLOR_MAP, title="Parallel efficiency S(p)/p")
        c2.plotly_chart(fig.update_layout(**LAYOUT), width="stretch")
        st.dataframe(tr[["Model", "threads", "wall_mean", "wall_std", "speedup", "efficiency", "parallelism",
                         "cpu_util", "rss_peak_mb", "freq_mhz"]].round(3), hide_index=True)
        fit = R.js("benchmarks/amdahl_fit.json")
        if fit:
            st.caption("Amdahl parallel fraction f fitted on measured speedups: " + ", ".join(
                f"{R.MODEL_LABELS[k]} f={v['amdahl_f_physical_cores']:.3f} (p<=4), {v['amdahl_f_all_threads']:.3f} (p<=8)"
                for k, v in fit.items()))
    bi = R.csv("benchmarks/batch_inference.csv")
    if bi is not None:
        bi = labelled(bi)
        bi["Threads"] = bi["threads"].astype(str) + " thread(s)"
        fig = px.line(bi, x="batch_size", y="throughput_rows_s", color="Model", line_dash="Threads", markers=True,
                      log_x=True, log_y=True, color_discrete_map=MODEL_COLOR_MAP,
                      title="Inference throughput (flows/s) vs batch size")
        st.plotly_chart(fig.update_layout(**LAYOUT), width="stretch")
        fig = px.line(bi, x="batch_size", y="latency_median_ms", color="Model", line_dash="Threads", markers=True,
                      log_x=True, log_y=True, color_discrete_map=MODEL_COLOR_MAP,
                      title="Median latency per batch (ms)")
        st.plotly_chart(fig.update_layout(**LAYOUT), width="stretch")
    pi = R.csv("benchmarks/parallel_inference_scaling.csv")
    ing = R.csv("benchmarks/ingestion_scaling.csv")
    c1, c2 = st.columns(2)
    if pi is not None:
        pi = labelled(pi)
        fig = px.line(pi, x="threads", y="speedup", color="Model", markers=True, color_discrete_map=MODEL_COLOR_MAP,
                      title="Data-parallel inference speedup (processes)")
        c1.plotly_chart(fig.update_layout(**LAYOUT), width="stretch")
    if ing is not None:
        fig = px.line(ing, x="threads", y="speedup", markers=True, title="Parallel ingestion speedup (processes)")
        fig.update_traces(line_color=R.PALETTE[0])
        c2.plotly_chart(fig.update_layout(**LAYOUT), width="stretch")
    sto = R.csv("benchmarks/storage.csv")
    if sto is not None:
        agg = sto.groupby(["format", "operation"]).agg(wall_s=("wall_s", "mean"), size_mb=("size_mb", "max"),
                                                       rss_peak_mb=("rss_peak_mb", "max")).reset_index()
        st.subheader("Storage formats")
        st.dataframe(agg.round(2), hide_index=True)

# --------------------------------------------------------------------------- live scoring
with tabs[4]:
    st.write("Score real held-out test flows (or your own CICFlowMeter CSV) and measure the cost on this machine.")
    up = st.file_uploader("Optional: CICFlowMeter CSV (same 78-column layout as CIC-IDS2017)", type="csv")
    c = st.columns(4)
    task = c[0].selectbox("Task", ["multiclass", "binary"])
    name = c[1].selectbox("Model", CFG["experiments"]["models"], index=2, format_func=R.MODEL_LABELS.get)
    n_rows = c[2].select_slider("Flows", [1000, 5000, 10000, 50000], value=10000)
    threads = c[3].select_slider("Threads", [1, 2, 4, 8], value=8)
    batch = st.select_slider("Batch size", [1, 16, 256, 4096, 65536], value=4096)
    if st.button("Run scoring"):
        try:
            if up is not None:
                raw = D.read_raw_csv(up)
                df, _ = D.clean_frame(raw, CFG["data"]["drop_features"])
                truth = None
            else:
                df = load_test_sample().head(n_rows)
                truth = D.target_vector(df, task)
            X = D.feature_matrix(df, features())
            if batch == 1:
                X = X[:2000]
                truth = truth[:2000] if truth is not None else None
            model = load_model(task, name)
            set_n_jobs(model, threads)
            preds = []
            with threadpool_limits(limits=threads), measure() as m:
                for s in range(0, len(X), batch):
                    preds.append(model.predict(X[s:s + batch]))
            set_n_jobs(model, -1)
            pred = np.concatenate(preds)
            r = m.result
            k = st.columns(4)
            k[0].metric("Throughput", f"{len(X) / r.wall_s:,.0f} flows/s")
            k[1].metric("Wall time", f"{r.wall_s:.3f} s")
            k[2].metric("Effective cores", f"{r.effective_parallelism:.2f}")
            k[3].metric("Peak RSS", f"{r.rss_peak_mb:,.0f} MB")
            out = pd.Series(pred).astype(str).value_counts().rename_axis("prediction").reset_index(name="flows")
            st.dataframe(out, hide_index=True)
            if truth is not None:
                acc = float((pred.astype(str) == truth.astype(str)).mean())
                st.success(f"Agreement with ground-truth labels on these {len(X):,} flows: {acc:.4f}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scoring failed: {exc}")

st.caption(f"Project root: {PROJECT_ROOT}")
