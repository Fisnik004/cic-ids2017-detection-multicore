import numpy as np
import pytest

from ids_research import evaluate as E
from ids_research.models import MODEL_NAMES, build_model, set_n_jobs, signed_log1p


def test_signed_log1p_is_odd_and_monotone():
    x = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    y = signed_log1p(x)
    assert np.allclose(y, -y[::-1]) and np.all(np.diff(y) > 0)


@pytest.mark.parametrize("name", list(MODEL_NAMES))
def test_every_model_fits_and_predicts(name, toy_xy):
    X, y = toy_xy
    model = build_model(name, {"n_estimators": 10, "max_iter": 50}, n_jobs=1, seed=0)
    model.fit(X, y)
    pred = model.predict(X)
    assert pred.shape == y.shape
    assert E.multiclass_metrics(y, pred)["accuracy"] > 0.8
    set_n_jobs(model, 2)          # must not fail for models without n_jobs


def test_binary_metrics_known_values():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    s = np.array([.1, .2, .3, .6, .9, .8, .7, .4])
    m = E.binary_metrics(y, p, s)
    assert m["tp"] == 3 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 3
    assert m["false_positive_rate"] == pytest.approx(0.25)
    assert m["recall_detection_rate"] == pytest.approx(0.75)
    assert m["roc_auc"] == pytest.approx(0.9375)


def test_bootstrap_ci_contains_point_estimate(toy_xy):
    _, y = toy_xy
    rng = np.random.default_rng(1)
    pred = np.where(rng.random(len(y)) < 0.9, y, "Benign")
    lo, hi = E.bootstrap_ci(y, pred, E.macro_f1, n_resamples=50)
    assert lo <= E.macro_f1(y, pred) <= hi


def test_confusion_frame_labels():
    cm = E.confusion_frame(np.array(["a", "b"]), np.array(["a", "a"]), ["a", "b"])
    assert cm.loc["b", "a"] == 1 and cm.to_numpy().sum() == 2
