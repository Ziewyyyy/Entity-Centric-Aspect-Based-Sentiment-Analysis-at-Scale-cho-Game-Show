"""Shared raw-input builders and score fusion for V5 TF-IDF models."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ASPECT_LABELS = ["VOCAL", "DANCE", "PERFORMANCE", "VISUAL", "PERSONALITY",
                 "INTERACTION", "CONTENT", "PRODUCTION", "GENERAL",
                 "POPULARITY", "AWARD_RESULT"]
SENTIMENT_LABELS = ["NEG", "NEU", "POS"]
FEATURE_VERSION = "v5-marked-opinion-1"
SCORE_VERSION = "svm-softmax-lgbm-proba-1"
DEFAULT_WEIGHTS = ROOT / "models/baselines_v5/hybrid_weights.json"


def aspect_inputs(rows):
    return pd.DataFrame({
        "context": [r["text"][:r["start"]] + " <opinion> " + r["opinion"] +
                    " </opinion> " + r["text"][r["end"]:] for r in rows],
        "opinion": [r["opinion"] for r in rows],
    })


def sentiment_input(r):
    t, s, e = r["text"], r["start"], r["end"]
    return (t[:s] + " OP_START " + t[s:e] + " OP_END " + t[e:]
            + " TARGET_OPINION " + r["opinion"] + " ASPECT_" + r["aspect"])


def model_paths():
    return {f"{task}_{kind}": Path(os.getenv(
        f"ABSA_{task.upper()}_{kind.upper()}_MODEL",
        ROOT / f"models/baselines_v5/{task}_tfidf_{kind}/model.joblib"))
        for task in ("aspect", "sentiment") for kind in ("svm", "lightgbm")}


def weights_path():
    return Path(os.getenv("ABSA_HYBRID_WEIGHTS", DEFAULT_WEIGHTS))


def sha256(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def class_scores(model, X, labels):
    """Aligned normalized scores; SVM softmax scores are not calibrated probabilities."""
    classes = list(map(str, model.named_steps["classifier"].classes_))
    if len(classes) != len(labels) or set(classes) != set(labels):
        raise ValueError(f"Unexpected classifier labels: {classes}; expected {labels}")
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(X), dtype=np.float64)
    else:
        raw = np.asarray(model.decision_function(X), dtype=np.float64)
        if raw.ndim == 1:
            raw = np.column_stack((-raw, raw))
        raw = np.exp(raw - raw.max(axis=1, keepdims=True))
    aligned = raw[:, [classes.index(label) for label in labels]]
    total = aligned.sum(axis=1, keepdims=True)
    if not np.isfinite(aligned).all() or (aligned < 0).any() or (total <= 0).any():
        raise ValueError("Invalid classifier scores")
    return aligned / total


def fuse_scores(svm, lightgbm, weights):
    return weights["svm"] * svm + weights["lightgbm"] * lightgbm


def load_weights(path, paths):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Hybrid weights not found: {path}. Run python -X utf8 training/tune_hybrid_weights.py first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("selection_split") != "val" or data.get("metric") != "macro_f1"
            or data.get("feature_version") != FEATURE_VERSION
            or data.get("score_version") != SCORE_VERSION
            or data.get("sentiment_aspect_input") != "predicted_aspect"):
        raise ValueError("Incompatible Hybrid weights; rerun validation tuning.")
    for task in ("aspect", "sentiment"):
        record = data["tasks"][task]
        if record["labels"] != (ASPECT_LABELS if task == "aspect" else SENTIMENT_LABELS):
            raise ValueError(f"Invalid {task} label order")
        w = record["weights"]
        if set(w) != {"svm", "lightgbm"} or any(
                type(v) not in (int, float) or not 0 <= v <= 1 for v in w.values()
        ) or abs(sum(w.values()) - 1) > 1e-9:
            raise ValueError(f"Invalid {task} fusion weights")
    for name, model in paths.items():
        if data["model_sha256"].get(name) != sha256(model):
            raise ValueError(f"Hybrid weights do not match {name}; rerun validation tuning.")
    return data
