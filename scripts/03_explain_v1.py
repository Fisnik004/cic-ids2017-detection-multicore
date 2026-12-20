"""Stage 3: SHAP explanations of the trained tree ensemble, compared with impurity importance.

Outputs (results/shap/): shap_importance_<task>.csv, shap_values_<task>.npz,
importance_comparison_<task>.csv, shap_cost.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ids_research import data as D
from ids_research.config import get_logger, load_config, load_json, save_json, set_seed
from ids_research.explain import global_importance, shap_values_3d, tree_explainer
from ids_research.models import final_estimator
from ids_research.profiling import measure
import joblib

log = get_logger("explain")


def main() -> None:
    cfg = load_config()
    P = cfg["paths"]
    seed = cfg["seed"]
    set_seed(seed)
    ex = cfg["explain"]
    features = load_json(P["processed_dir"] / "features.json")["features"]
    test = pd.read_parquet(P["processed_dir"] / "test.parquet")
    out = P["results_dir"] / "shap"
    out.mkdir(parents=True, exist_ok=True)
    cost = {}
    for task in ex["tasks"]:
        model = joblib.load(P["models_dir"] / f"{task}_{ex['model']}.joblib")
        est = final_estimator(model)
        classes = ["Benign", "Attack"] if task == "binary" else [str(c) for c in est.classes_]
        # Stratified explanation sample; small classes are kept whole so they are represented.
        sample = D.stratified_subset(test, D.FAMILY_COL, ex["n_samples"], seed, min_per_class=30)
        X = D.feature_matrix(sample, features)
        explainer = tree_explainer(model)
        with measure() as m:
            shap3 = shap_values_3d(explainer, X)
        cost[task] = {"n_samples": len(X), "seconds": m.result.wall_s,
                      "ms_per_sample": 1000 * m.result.wall_s / len(X),
                      "effective_parallelism": m.result.effective_parallelism,
                      "rss_peak_mb": m.result.rss_peak_mb}
        log.info("%s: SHAP for %d flows in %.1fs", task, len(X), m.result.wall_s)
        imp = global_importance(shap3, features, classes)
        imp.index.name = "feature"
        imp.to_csv(out / f"shap_importance_{task}.csv")
        np.savez_compressed(out / f"shap_values_{task}.npz", shap=shap3.astype(np.float32), X=X,
                            features=np.array(features), classes=np.array(classes),
                            family=sample[D.FAMILY_COL].astype(str).to_numpy(),
                            base=np.atleast_1d(explainer.expected_value))
        comp = pd.DataFrame({"shap_mean_abs": imp["mean_over_classes"],
                             "impurity_importance": pd.Series(est.feature_importances_, index=features)})
        comp["shap_rank"] = comp["shap_mean_abs"].rank(ascending=False)
        comp["impurity_rank"] = comp["impurity_importance"].rank(ascending=False)
        comp = comp.sort_values("shap_rank")
        comp.index.name = "feature"
        comp.to_csv(out / f"importance_comparison_{task}.csv")
        rho_all = spearmanr(comp["shap_mean_abs"], comp["impurity_importance"]).statistic
        top = comp.head(ex["top_k"])
        overlap = len(set(top.index) & set(comp.sort_values("impurity_rank").head(ex["top_k"]).index))
        cost[task].update({"spearman_shap_vs_impurity": float(rho_all), f"top{ex['top_k']}_overlap": overlap})
        log.info("%s: Spearman(SHAP, impurity)=%.3f, top-%d overlap=%d", task, rho_all, ex["top_k"], overlap)
    save_json(cost, out / "shap_cost.json")


if __name__ == "__main__":
    main()
