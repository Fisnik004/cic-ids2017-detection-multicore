"""Classification metrics for the binary and multiclass tasks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_recall_fscore_support, precision_score,
    recall_score, roc_auc_score,
)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_detection_rate": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if y_score is not None:
        m["roc_auc"] = roc_auc_score(y_true, y_score)
        m["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: float(v) if not isinstance(v, int) else v for k, v in m.items()}


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f, "support": s})


def confusion_frame(y_true: np.ndarray, y_pred: np.ndarray, labels: list) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[str(x) for x in labels], columns=[str(x) for x in labels])


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric, n_resamples: int = 200,
                 seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of a metric over test-set resamples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        vals[i] = metric(y_true[idx], y_pred[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


# --------------------------------------------------------------------------- revision: statistics
def macro_f1_subset(y_true, y_pred, labels) -> float:
    """Macro-F1 over `labels` only (the well-represented families). Flows of other classes still
    count as errors of the class they were confused with."""
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))


def rare_class_counts(y_true, y_pred, rare) -> dict:
    """Rare families as raw counts: detected/total and flows of other classes predicted as them."""
    out = {}
    for c in rare:
        t = y_true == c
        out[f"{c}_detected"] = int((t & (y_pred == c)).sum())
        out[f"{c}_total"] = int(t.sum())
        out[f"{c}_false_pred"] = int((~t & (y_pred == c)).sum())
    return out


def _f1_from_confusion(cm: np.ndarray, cls: np.ndarray) -> np.ndarray:
    tp = cm[cls, cls]
    fp = cm[:, cls].sum(axis=0) - tp
    fn = cm[cls, :].sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros(len(cls)), where=denom > 0)


def paired_bootstrap(y_true: np.ndarray, preds: dict[str, np.ndarray], task: str, keep_labels=None,
                     n_resamples: int = 1000, seed: int = 42, pairs=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percentile CIs of the main metric per model and of paired differences between models.

    All models are evaluated on the same resampled index sets, so differences are paired.
    binary: F1 of the attack class and FPR; multiclass: macro-F1 over `keep_labels`.
    Returns (per-model CIs, pairwise differences with CI and two-sided bootstrap p-value)."""
    classes = np.unique(np.concatenate([y_true, *preds.values()]))
    code = {c: i for i, c in enumerate(classes)}
    yt = np.vectorize(code.get)(y_true) if y_true.dtype.kind in "OUS" else np.searchsorted(classes, y_true)
    enc = {m: (np.vectorize(code.get)(p) if p.dtype.kind in "OUS" else np.searchsorted(classes, p))
           for m, p in preds.items()}
    K, n = len(classes), len(yt)
    keep = (np.array([code[c] for c in keep_labels]) if keep_labels is not None else np.arange(K))
    pos = code.get(1, None)
    rng = np.random.default_rng(seed)
    names = list(preds)
    stats = {m: [] for m in names}
    fprs = {m: [] for m in names}
    flat = {m: yt * K + enc[m] for m in names}

    def score(idx_counts):
        out = {}
        for m in names:
            cm = (np.bincount(flat[m], weights=idx_counts, minlength=K * K).reshape(K, K)
                  if idx_counts is not None else np.bincount(flat[m], minlength=K * K).reshape(K, K))
            if task == "binary":
                out[m] = (_f1_from_confusion(cm, np.array([pos]))[0],
                          cm[1 - pos, pos] / max(cm[1 - pos, :].sum(), 1))
            else:
                out[m] = (_f1_from_confusion(cm, keep).mean(), np.nan)
        return out

    point = score(None)
    for _ in range(n_resamples):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        s = score(w)
        for m in names:
            stats[m].append(s[m][0])
            fprs[m].append(s[m][1])
    ci = pd.DataFrame([{"model": m, "point": point[m][0], "ci_low": np.quantile(stats[m], 0.025),
                        "ci_high": np.quantile(stats[m], 0.975), "fpr_point": point[m][1],
                        "fpr_ci_low": np.nanquantile(fprs[m], 0.025) if task == "binary" else np.nan,
                        "fpr_ci_high": np.nanquantile(fprs[m], 0.975) if task == "binary" else np.nan}
                       for m in names])
    rows = []
    for a, b in (pairs or [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]):
        d = np.array(stats[a]) - np.array(stats[b])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        rows.append({"model_a": a, "model_b": b, "diff_point": point[a][0] - point[b][0],
                     "diff_ci_low": np.quantile(d, 0.025), "diff_ci_high": np.quantile(d, 0.975),
                     "p_bootstrap": float(min(p, 1.0))})
    return ci, pd.DataFrame(rows)


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on per-flow correctness of two classifiers."""
    from scipy.stats import binomtest  # noqa: PLC0415
    ca, cb = pred_a == y_true, pred_b == y_true
    b = int((ca & ~cb).sum())      # only A correct
    c = int((~ca & cb).sum())      # only B correct
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_a_correct": b, "only_b_correct": c, "p_mcnemar": float(p)}
