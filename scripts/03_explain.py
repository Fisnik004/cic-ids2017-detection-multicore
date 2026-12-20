"""Stage 3 (revision): SHAP explanations with grouped correlated features, seed stability,
agreement with a second model family, a per-family profile and one concrete alert explanation.

Explained sample: stratified from the random-protocol test split (first seed): a proportional
allocation of `explain.n_samples` flows with a floor of 30 flows per family (all flows of a family
with fewer than 30), so the exact size is n_samples plus the top-ups; it is written to shap_meta.json.

Feature groups: features whose pairwise |Spearman rho| >= 0.9 on the training sample
(complete-linkage clustering, so every pair inside a group meets the threshold). Because SHAP
values are additive, a group's attribution for one flow is the sum of its members' values.

Outputs (results/shap/): feature_groups.csv, grouped_importance_binary.csv (mean, min, max over
seeds and the HGB column), family_profile_multiclass.csv, local_alert.csv, shap_meta.json,
shap_values_binary.npz. The v1 script is kept as scripts/03_explain_v1.py.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from ids_research import data as D
from ids_research.config import get_logger, load_config, load_json, save_json, set_seed
from ids_research.explain import shap_values_3d, tree_explainer
from ids_research.models import final_estimator
from ids_research.profiling import measure, pinned

log = get_logger("explain")
CFG = load_config()
P = CFG["paths"]
SEEDS = CFG["experiments"]["seeds"]
SEED = SEEDS[0]
OUT = P["results_dir"] / "shap"
OUT.mkdir(parents=True, exist_ok=True)


def feature_groups(train: pd.DataFrame, features: list[str], thr: float = 0.9) -> pd.Series:
    sub = train.sample(n=min(len(train), 60000), random_state=SEED)
    rho = np.abs(spearmanr(sub[features].to_numpy(), nan_policy="omit").statistic)
    rho = np.nan_to_num(rho, nan=0.0)
    np.fill_diagonal(rho, 1.0)
    dist = squareform(1 - rho, checks=False)
    lab = fcluster(linkage(dist, "complete"), t=1 - thr, criterion="distance")
    return pd.Series(lab, index=features, name="group_id")


def attack_output(shap3: np.ndarray) -> np.ndarray:
    """(n, features) SHAP of the attack output: class 1 for two-output models, the single
    (log-odds) output for HGB."""
    return shap3[:, :, -1]


def grouped(sv: np.ndarray, features: list[str], groups: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(sv, columns=features)
    return df.T.groupby(groups.reindex(features).to_numpy()).sum().T      # (n, groups)


def _shap_attack(model_path, X):
    model = joblib.load(model_path)
    return attack_output(shap_values_3d(tree_explainer(model), X))


def main() -> None:
    set_seed(SEED)
    ex = CFG["explain"]
    features = load_json(P["processed_dir"] / "features.json")["features"]
    test = pd.read_parquet(P["processed_dir"] / "test.parquet")
    sample = D.stratified_subset(test, D.FAMILY_COL, ex["n_samples"], SEED, min_per_class=30)
    del test
    X = D.feature_matrix(sample, features)
    fam = sample[D.FAMILY_COL].astype(str).to_numpy()
    meta = {"n_explained": int(len(X)), "allocation": "proportional to test family counts, floor 30",
            "n_proportional_target": ex["n_samples"],
            "per_family": pd.Series(fam).value_counts().to_dict(), "task": "binary (attack output) and multiclass"}

    # ---------------------------------------------------------------- groups
    train = pd.read_parquet(P["processed_dir"] / "train_sample.parquet", columns=features)
    groups = feature_groups(train, features)
    del train
    # ---------------------------------------------------------------- binary RF, first seed: cost
    rf_path = P["models_dir"] / "binary_rf.joblib"
    rf = joblib.load(rf_path)
    explainer = tree_explainer(rf)
    with pinned(1), measure() as m:
        shap_rf = shap_values_3d(explainer, X)
    meta["cost_binary_rf"] = {"seconds": m.result.wall_s, "ms_per_flow": 1000 * m.result.wall_s / len(X),
                              "busy_cores": m.result.effective_parallelism, "rss_peak_mb": m.result.rss_peak_mb,
                              "freq_eff_mhz": m.result.freq_eff_mean_mhz}
    log.info("binary RF SHAP: %.1f ms/flow", meta["cost_binary_rf"]["ms_per_flow"])
    sv = attack_output(shap_rf)
    base = float(np.atleast_1d(explainer.expected_value)[-1])
    imp_feat = pd.Series(np.abs(sv).mean(axis=0), index=features)

    # group labels: strongest member + number of others
    gname = {}
    for gid, members in groups.groupby(groups).groups.items():
        mem = imp_feat.reindex(list(members)).sort_values(ascending=False)
        gname[gid] = mem.index[0] + (f" (+{len(mem) - 1})" if len(mem) > 1 else "")
    gtab = pd.DataFrame({"feature": features, "group_id": groups.reindex(features).to_numpy()})
    gtab["group"] = gtab["group_id"].map(gname)
    gtab["mean_abs_shap_feature"] = imp_feat.reindex(features).to_numpy()
    gtab.sort_values(["group_id", "mean_abs_shap_feature"], ascending=[True, False]).to_csv(
        OUT / "feature_groups.csv", index=False)
    meta["n_groups"] = int(groups.nunique())
    meta["n_multi_member_groups"] = int((groups.value_counts() > 1).sum())

    # ---------------------------------------------------------------- seed stability (other seeds in parallel)
    others = [s for s in SEEDS if s != SEED]
    paths = [P["models_dir"] / "seeds" / f"binary_rf_seed{s}.joblib" for s in others]
    sv_seeds = Parallel(n_jobs=min(4, len(paths)), backend="loky")(delayed(_shap_attack)(p, X) for p in paths)
    per_seed = {SEED: grouped(sv, features, groups).abs().mean()}
    for s, v in zip(others, sv_seeds):
        per_seed[s] = grouped(v, features, groups).abs().mean()
    G = pd.DataFrame(per_seed).rename(index=gname)
    # ---------------------------------------------------------------- second family: HGB
    hgb = joblib.load(P["models_dir"] / "binary_hgb.joblib")
    sv_h = attack_output(shap_values_3d(tree_explainer(hgb), X))
    G_h = grouped(sv_h, features, groups).abs().mean().rename(index=gname)
    ranks = G.rank(ascending=False)
    out = pd.DataFrame({"mean_abs_shap": G.mean(axis=1), "min_over_seeds": G.min(axis=1),
                        "max_over_seeds": G.max(axis=1), "rank_seed0": ranks[SEED],
                        "rank_min": ranks.min(axis=1), "rank_max": ranks.max(axis=1),
                        "hgb_mean_abs_shap_logodds": G_h, "hgb_rank": G_h.rank(ascending=False)})
    out = out.sort_values("mean_abs_shap", ascending=False)
    out.index.name = "group"
    out.to_csv(OUT / "grouped_importance_binary.csv")
    k = 10
    top = [set(G[s].sort_values(ascending=False).head(k).index) for s in G.columns]
    meta["seed_stability"] = {
        "seeds": list(map(int, G.columns)), "top10_common_to_all_seeds": len(set.intersection(*top)),
        "min_pairwise_spearman": float(min(spearmanr(G[a], G[b]).statistic for i, a in enumerate(G.columns)
                                           for b in list(G.columns)[i + 1:])),
        "top5_identical_order": bool(all(list(G[s].sort_values(ascending=False).head(5).index)
                                         == list(G[SEED].sort_values(ascending=False).head(5).index) for s in G.columns))}
    meta["rf_vs_hgb"] = {"spearman_grouped": float(spearmanr(out["mean_abs_shap"], out["hgb_mean_abs_shap_logodds"]).statistic),
                         "top10_overlap": len(set(out.head(k).index) & set(G_h.sort_values(ascending=False).head(k).index))}
    meta["impurity_vs_shap_spearman_features"] = float(
        spearmanr(imp_feat, pd.Series(final_estimator(rf).feature_importances_, index=features)).statistic)
    log.info("stability %s | rf vs hgb %s", meta["seed_stability"], meta["rf_vs_hgb"])

    # ---------------------------------------------------------------- per-family profile (multiclass RF)
    rfm = joblib.load(P["models_dir"] / "multiclass_rf.joblib")
    em = tree_explainer(rfm)
    with pinned(1), measure() as m:
        shap_m = shap_values_3d(em, X)
    meta["cost_multiclass_rf"] = {"seconds": m.result.wall_s, "ms_per_flow": 1000 * m.result.wall_s / len(X)}
    classes = [str(c) for c in final_estimator(rfm).classes_]
    prof = {}
    for ci, c in enumerate(classes):
        rows = fam == c
        if rows.sum():
            prof[c] = grouped(shap_m[rows, :, ci], features, groups).abs().mean().rename(index=gname)
    prof = pd.DataFrame(prof).T
    prof.index.name = "family"
    prof["n_flows"] = pd.Series(fam).value_counts().reindex(prof.index).to_numpy()
    prof.to_csv(OUT / "family_profile_multiclass.csv")

    # ---------------------------------------------------------------- one alert explained
    p_att = rf.predict_proba(X)[:, 1]
    cand = np.flatnonzero((fam == "Bot") & (p_att >= 0.5))
    i = int(cand[np.argsort(p_att[cand])[len(cand) // 2]]) if len(cand) else int(np.argmax(p_att))
    gi = grouped(sv[i:i + 1], features, groups).iloc[0].rename(index=gname)
    loc = pd.DataFrame({"shap": gi}).assign(abs=lambda d: d["shap"].abs()).sort_values("abs", ascending=False)
    feat_vals = pd.Series(X[i], index=features)
    loc["representative_value"] = [feat_vals[g.split(" (+")[0]] for g in loc.index]
    loc.drop(columns="abs").head(8).to_csv(OUT / "local_alert.csv")
    meta["local_alert"] = {"family": fam[i], "p_attack": float(p_att[i]), "base_value": base,
                           "sum_shap": float(sv[i].sum()), "check_base_plus_sum": float(base + sv[i].sum())}
    np.savez_compressed(OUT / "shap_values_binary.npz", shap=sv.astype(np.float32), X=X, features=np.array(features),
                        family=fam, base=np.array([base]))
    save_json(meta, OUT / "shap_meta.json")
    log.info("done: %s", {k_: meta[k_] for k_ in ("n_explained", "n_groups", "local_alert")})


if __name__ == "__main__":
    main()
