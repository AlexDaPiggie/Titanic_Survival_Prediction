"""Modal GPU runner v16: TabICL foundation model on View T0/T1 under SPLIT3_PLAN.

Saves out-of-fold and test probabilities to reports/modal_v16_bundle.npz.

Usage:
    modal run scripts/modal_train_v16.py
"""

import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("titanic-tabicl")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "pandas", "scipy", "scikit-learn>=1.4", "torch", "tabicl",
                 "lightgbm", "xgboost", "catboost")
    .add_local_dir(str(ROOT / "src" / "titanic"), remote_path="/root/src/titanic")
    .add_local_dir(str(ROOT / "data" / "raw"), remote_path="/root/data/raw")
)


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=1500)
def run():
    sys.path.insert(0, "/root/src")
    import numpy as np
    import pandas as pd
    from tabicl import TabICLClassifier

    from titanic.evaluate import SPLIT3_PLAN
    from titanic.features import build_frames
    from titanic.v7_mega import _build_view_t

    raw_tr = pd.read_csv("/root/data/raw/train.csv")
    raw_te = pd.read_csv("/root/data/raw/test.csv")
    X, y_s, _ = build_frames(raw_tr, raw_te)
    y = y_s.to_numpy().astype(int)

    def proba(tr_raw, y_tr, un_raw):
        out = []
        for clip in (False, True):  # View T0, T1
            a, b = _build_view_t(tr_raw, y_tr, un_raw, clip_mr=clip)[:2]
            m = TabICLClassifier(random_state=2026).fit(np.asarray(a), y_tr)
            out.append(m.predict_proba(np.asarray(b))[:, 1])
        return np.mean(out, axis=0)

    oof = np.zeros((SPLIT3_PLAN.n_repeats, len(y)))
    for rep, tr, va in SPLIT3_PLAN.splits(X, y_s):
        oof[rep, va] = proba(raw_tr.iloc[tr], y[tr], raw_tr.iloc[va])
    test = proba(raw_tr, y, raw_te)
    return oof.tolist(), test.tolist()


@app.local_entrypoint()
def main():
    import numpy as np

    oof, test = (np.array(v) for v in run.remote())
    np.savez_compressed(ROOT / "reports" / "modal_v16_bundle.npz", oof=oof, test=test)
    print("saved", oof.shape, test.shape)
