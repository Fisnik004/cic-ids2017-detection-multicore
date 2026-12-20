"""Shared fixtures. The synthetic frames here exist only to exercise the code paths;
they are never used as experimental evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

RAW_HEADER = [" Destination Port", " Flow Duration", " Total Fwd Packets", "Flow Bytes/s",
              " Fwd Header Length", " Fwd Header Length.1", " Constant", " Label"]


@pytest.fixture
def raw_csv(tmp_path):
    """A tiny file in the raw CICFlowMeter layout (leading spaces, cp1252 dash, inf, NaN, duplicates)."""
    rows = [
        [80, 100, 2, 10.0, 40, 40, 0, "BENIGN"],
        [80, 100, 2, 10.0, 40, 40, 0, "BENIGN"],                 # exact duplicate
        [443, 5, 1, "Infinity", 20, 20, 0, "BENIGN"],             # inf
        [22, 7, 3, "NaN", 60, 60, 0, "SSH-Patator"],              # NaN
        [80, 300, 9, 99.0, 180, 180, 0, "Web Attack \x96 XSS"],
        [80, 301, 9, 98.0, 180, 180, 0, "DDoS"],
        [8080, 301, 9, 98.0, 180, 180, 0, "BENIGN"],              # same features as DDoS once port dropped
    ]
    df = pd.DataFrame(rows, columns=RAW_HEADER)
    path = tmp_path / "Tuesday-WorkingHours.pcap_ISCX.csv"
    df.to_csv(path, index=False, encoding="latin-1")
    return path


@pytest.fixture
def family_map():
    return {"BENIGN": "Benign", "SSH-Patator": "BruteForce", "Web Attack - XSS": "WebAttack", "DDoS": "DDoS"}


@pytest.fixture
def toy_xy():
    """Separable toy classification data for model smoke tests."""
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = np.where(X[:, 0] + X[:, 1] > 0.5, "DoS", np.where(X[:, 2] > 1.0, "Bot", "Benign"))
    return X, y
