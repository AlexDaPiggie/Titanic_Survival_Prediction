"""Experiment log: every CV run is saved so runs can be compared later.

Layout:
    reports/runs.csv               one row per run (metrics, git state, params)
    reports/runs/<run_id>/oof.csv  OOF probabilities, one column per repeat
    reports/runs/<run_id>/meta.json
"""

import json
import subprocess
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd

from titanic.config import REPORTS, ROOT
from titanic.evaluate import CVPlan, CVResult

RUNS_DIR = REPORTS / "runs"
RUNS_LOG = REPORTS / "runs.csv"
EXPERIMENTS_LOG = ROOT / "experiments.csv"
EXP_COLS = [
    "exp_id", "timestamp", "change", "CV", "CV_group_blind",
    "CV_logloss", "LB", "pred_pos_test", "runtime", "kept", "notes",
]


def log_experiment(
    exp_id,
    change,
    cv,
    cv_group_blind="",
    cv_logloss="",
    lb="",
    pred_pos_test="",
    runtime=0.0,
    kept=True,
    notes="",
):
    """Append one experiment row to root experiments.csv."""
    row = {
        "exp_id": exp_id,
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "change": change,
        "CV": round(float(cv), 5) if cv != "" and cv is not None else "",
        "CV_group_blind": (
            round(float(cv_group_blind), 5)
            if cv_group_blind != "" and cv_group_blind is not None
            else ""
        ),
        "CV_logloss": (
            round(float(cv_logloss), 5)
            if cv_logloss != "" and cv_logloss is not None
            else ""
        ),
        "LB": round(float(lb), 5) if lb != "" and lb is not None else "",
        "pred_pos_test": int(pred_pos_test) if pred_pos_test != "" and pred_pos_test is not None else "",
        "runtime": round(float(runtime), 2),
        "kept": bool(kept),
        "notes": notes,
    }
    if EXPERIMENTS_LOG.exists():
        df = pd.read_csv(EXPERIMENTS_LOG)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row], columns=EXP_COLS)
    df.to_csv(EXPERIMENTS_LOG, index=False)
    return row


def _git_state():
    """(short sha, dirty flag) of the code; ignores files under reports/."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!reports"],
                                cwd=ROOT, capture_output=True, text=True).stdout
        return sha, bool(status.strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "nogit", True


def save_run(res, params=None, note=""):
    """Write a summarized CVResult to disk and the log. Returns the run id."""
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{res.name}"
    out = RUNS_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res.oof.T, columns=[f"rep{i}" for i in range(len(res.oof))]).to_csv(
        out / "oof.csv", index=False, float_format="%.6f")
    sha, dirty = _git_state()
    meta = {"run_id": run_id, "model": res.name, "plan": asdict(res.plan),
            "git": sha, "dirty": dirty, "params": params or {}, "note": note,
            "metrics": res.metrics}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    row = {"run_id": run_id, "model": res.name, "git": sha, "dirty": dirty,
           "plan": f"{res.plan.n_splits}x{res.plan.n_repeats}@{res.plan.seed}",
           **{k: round(v, 5) for k, v in res.metrics.items()}, "note": note,
           "params": json.dumps(params or {}, default=str)}
    log = pd.concat([load_log(), pd.DataFrame([row])], ignore_index=True)
    log.to_csv(RUNS_LOG, index=False)
    return run_id


def load_log():
    """The run log as a DataFrame (empty if no runs yet)."""
    return pd.read_csv(RUNS_LOG) if RUNS_LOG.exists() else pd.DataFrame()


def resolve(ref):
    """Run id from an exact id or a model name (latest run of that model)."""
    if (RUNS_DIR / ref).exists():
        return ref
    log = load_log()
    hits = log[log["model"] == ref] if len(log) else log
    if not len(hits):
        raise KeyError(f"no run or model named {ref!r}")
    return hits["run_id"].iloc[-1]


def load_run(ref):
    """Load a saved run back as a CVResult."""
    run_id = resolve(ref)
    meta = json.loads((RUNS_DIR / run_id / "meta.json").read_text())
    oof = pd.read_csv(RUNS_DIR / run_id / "oof.csv").to_numpy().T
    res = CVResult(meta["model"], CVPlan(**meta["plan"]), np.asarray(oof),
                   meta["metrics"].get("seconds", 0.0), meta["metrics"])
    return res
