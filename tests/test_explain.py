import numpy as np

from ids_research.explain import global_importance, local_explanation, shap_values_3d, tree_explainer
from ids_research.models import build_model


def test_shap_additivity_and_shapes(toy_xy):
    X, y = toy_xy
    model = build_model("rf", {"n_estimators": 10}, n_jobs=1, seed=0).fit(X, y)
    ex = tree_explainer(model)
    sv = shap_values_3d(ex, X[:50])
    assert sv.shape == (50, X.shape[1], 3)
    # SHAP values plus base value reproduce the predicted probabilities (local accuracy).
    recon = sv.sum(axis=1) + np.atleast_1d(ex.expected_value)
    assert np.allclose(recon, model.predict_proba(X[:50]), atol=1e-5)
    feats = [f"f{i}" for i in range(X.shape[1])]
    imp = global_importance(sv, feats, list(model.classes_))
    assert imp.index[0] in ("f0", "f1", "f2")
    loc = local_explanation(ex, X[0], feats, 0)
    assert len(loc) == X.shape[1] and "base_value" in loc.attrs
