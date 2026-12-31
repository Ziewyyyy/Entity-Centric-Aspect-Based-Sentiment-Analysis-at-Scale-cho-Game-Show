"""Select two TF-IDF fusion weights on Validation only, without refitting models."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.metrics import f1_score
from training.baselines.hybrid_features import (
    ASPECT_LABELS, SENTIMENT_LABELS, FEATURE_VERSION, SCORE_VERSION,
    aspect_inputs, sentiment_input, model_paths, weights_path, sha256,
    class_scores, fuse_scores,
)


def read_validation(path, label, labels):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty validation file: {path}")
    keys = set()
    for r in rows:
        t, s, e = r["text"], r["start"], r["end"]
        key = (str(r["comment_id"]), s, e)
        if not (0 <= s < e <= len(t) and t[s:e] == r["opinion"]):
            raise ValueError(f"Invalid validation span: {key}")
        if key in keys or r[label] not in labels:
            raise ValueError(f"Duplicate span or invalid class: {key}")
        if "augmentation" in r:
            raise ValueError(f"Augmented validation row: {key}")
        keys.add(key)
    return rows


def select_weights(svm, lgb, gold, labels, steps=20):
    """Grid on [0,1], maximize macro F1; ties prefer balanced fusion."""
    trials = []
    for i in range(steps + 1):
        w = i / steps
        weights = {"svm": w, "lightgbm": 1 - w}
        pred = np.asarray(labels)[fuse_scores(svm, lgb, weights).argmax(axis=1)]
        score = f1_score(gold, pred, labels=labels, average="macro", zero_division=0)
        trials.append({"weights": weights, "val_macro_f1": float(score)})
    best = max(trials, key=lambda r: (r["val_macro_f1"], -abs(r["weights"]["svm"] - .5)))
    return {**best, "labels": labels, "samples": len(gold), "trials": trials}


def tune(data_root, paths, steps):
    # Explicit val filenames: no Test reads, no fitting, no test-derived decisions.
    val_paths = {task: data_root / task / "val.jsonl" for task in ("aspect", "sentiment")}
    aspect = read_validation(val_paths["aspect"], "aspect", ASPECT_LABELS)
    sentiment = read_validation(val_paths["sentiment"], "sentiment", SENTIMENT_LABELS)
    models = {name: joblib.load(path) for name, path in paths.items()}
    A = aspect_inputs(aspect)
    aw = select_weights(class_scores(models["aspect_svm"], A, ASPECT_LABELS),
                        class_scores(models["aspect_lightgbm"], A, ASPECT_LABELS),
                        [r["aspect"] for r in aspect], ASPECT_LABELS, steps)
    # Sentiment receives predicted Aspect on gold opinion spans, as in serving.
    S = aspect_inputs(sentiment)
    scores = fuse_scores(class_scores(models["aspect_svm"], S, ASPECT_LABELS),
                         class_scores(models["aspect_lightgbm"], S, ASPECT_LABELS),
                         aw["weights"])
    predicted_aspects = np.asarray(ASPECT_LABELS)[scores.argmax(axis=1)]
    X = [sentiment_input({**r, "aspect": str(a)}) for r, a in zip(sentiment, predicted_aspects)]
    sw = select_weights(class_scores(models["sentiment_svm"], X, SENTIMENT_LABELS),
                        class_scores(models["sentiment_lightgbm"], X, SENTIMENT_LABELS),
                        [r["sentiment"] for r in sentiment], SENTIMENT_LABELS, steps)
    return {"selection_split": "val", "metric": "macro_f1",
            "feature_version": FEATURE_VERSION, "score_version": SCORE_VERSION,
            "sentiment_aspect_input": "predicted_aspect", "opinion_span_input": "gold",
            "grid_steps": steps,
            "validation_sha256": {task: sha256(path) for task, path in val_paths.items()},
            "model_sha256": {name: sha256(path) for name, path in paths.items()},
            "tasks": {"aspect": aw, "sentiment": sw}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/repaired_v4")
    parser.add_argument("--output", type=Path, default=weights_path())
    parser.add_argument("--grid-steps", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.grid_steps < 1:
        parser.error("--grid-steps must be positive")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists; use --overwrite to deliberately retune on Validation")
    result = tune(args.data_root, model_paths(), args.grid_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, args.output)
    for task, record in result["tasks"].items():
        print(f"{task}: {record['weights']} | Validation Macro F1={record['val_macro_f1']:.6f}")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
