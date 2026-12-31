"""Train TF-IDF + LinearSVC / LightGBM on the existing Aspect splits."""
import argparse
import hashlib
import json
import time
import unicodedata
from pathlib import Path
from collections import Counter

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
ASPECTS = set("VOCAL DANCE PERFORMANCE VISUAL PERSONALITY INTERACTION CONTENT PRODUCTION EDITING GENERAL POPULARITY AWARD_RESULT".split())


def text_key(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def load_data(directory, allow_oversampling=False):
    data, hashes, ids, texts = {}, {}, {}, {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        raw = path.read_bytes()
        hashes[split] = hashlib.sha256(raw).hexdigest()
        rows, by_id, seen_spans, replica_ids = [], {}, {}, set()
        for i, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            cid = r.get("comment_id")
            text, opinion, aspect = (r.get(k) for k in ("text", "opinion", "aspect"))
            a, b = r.get("start"), r.get("end")
            loc = f"{path}:{i} ({cid})"
            if cid is None or not str(cid).strip() or not isinstance(text, str) or not isinstance(opinion, str):
                raise ValueError(f"Missing comment_id/text/opinion: {loc}")
            if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a < b <= len(text) or text[a:b] != opinion:
                raise ValueError(f"Invalid opinion offsets: {loc}")
            if not opinion.strip() or aspect not in ASPECTS:
                raise ValueError(f"Empty opinion or unknown aspect: {loc}: {aspect}")
            cid = str(cid)
            if cid in by_id and by_id[cid] != text:
                raise ValueError(f"Conflicting comment texts: {loc}")
            key = (cid, a, b)
            provenance = r.get("augmentation")
            if key in seen_spans:
                # Repetitions must be explicit, training-only, and identical to
                # the original row after removing replica provenance.
                replica = provenance if isinstance(provenance, dict) else {}
                original = {k: v for k, v in r.items() if k != "augmentation"}
                rid = replica.get("replica_id")
                if not (allow_oversampling and split == "train"
                        and replica.get("method") == "random_oversampling"
                        and replica.get("source_comment_id") == cid
                        and replica.get("source_start") == a and replica.get("source_end") == b
                        and isinstance(rid, str) and rid and rid not in replica_ids
                        and original == seen_spans[key]):
                    raise ValueError(f"Duplicate/conflicting opinion span: {loc}")
                replica_ids.add(rid)
            else:
                if "augmentation" in r:
                    raise ValueError(f"Replica without original train row: {loc}")
                seen_spans[key] = r
            by_id[cid] = text
            rows.append(r)
        if not rows:
            raise ValueError(f"Empty split: {path}")
        data[split], ids[split], texts[split] = rows, set(by_id), {text_key(t) for t in by_id.values()}
        print(f"{split}: {len(rows)} opinions, {len(by_id)} comments, labels={dict(Counter(r['aspect'] for r in rows))}")
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            if ids[a] & ids[b] or texts[a] & texts[b]:
                raise ValueError(f"Data leakage between {a} and {b}: IDs={len(ids[a]&ids[b])}, normalized texts={len(texts[a]&texts[b])}")
    return data, hashes


def make_inputs(rows):
    # Same information as the PhoBERT classifier: full comment, marked target, opinion.
    return pd.DataFrame({
        "context": [r["text"][:r["start"]] + " <opinion> " + r["opinion"] + " </opinion> " + r["text"][r["end"]:] for r in rows],
        "opinion": [r["opinion"] for r in rows],
    })


def vectorizers():
    opts = dict(sublinear_tf=True, lowercase=True, strip_accents=None, min_df=1)
    return ColumnTransformer([
        ("context_words", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", max_features=18000, **opts), "context"),
        ("context_chars", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=22000, **opts), "context"),
        ("opinion_words", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", max_features=10000, **opts), "opinion"),
        ("opinion_chars", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=15000, **opts), "opinion"),
    ], transformer_weights={"context_words": 1.0, "context_chars": 0.7, "opinion_words": 1.5, "opinion_chars": 1.0}, sparse_threshold=1.0)


def scores(y, pred, labels):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, labels=labels, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "classification_report": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "labels": labels,
    }


def candidates(model, seed, jobs):
    if model == "svm":
        return [(dict(C=c, class_weight=w), LinearSVC(C=c, class_weight=w, random_state=seed, max_iter=10000)) for c in (0.25, 1.0, 4.0) for w in (None, "balanced")]
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise SystemExit("Install LightGBM: python -m pip install lightgbm") from exc
    result = []
    for leaves, estimators in ((15, 200), (31, 300)):
        for weight in (None, "balanced"):
            params = dict(num_leaves=leaves, n_estimators=estimators, learning_rate=0.05, class_weight=weight, min_child_samples=5)
            result.append((params, LGBMClassifier(**params, random_state=seed, n_jobs=jobs, verbosity=-1, deterministic=True, force_col_wise=True)))
    return result


def run_model(name, args, data, hashes, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; use --output-root for a new experiment.")
    X = {s: make_inputs(data[s]) for s in SPLITS}
    y = {s: [r["aspect"] for r in data[s]] for s in SPLITS}
    if len(set(y["train"])) < 2:
        raise ValueError("Train must contain at least two classes.")
    val_labels = sorted(set(y["train"]) | set(y["val"]))
    test_labels = sorted(set(y["train"]) | set(y["test"]))
    missing = sorted((set(y["val"]) | set(y["test"])) - set(y["train"]))
    if missing:
        print("WARNING: labels absent in train (cannot be learned):", missing)
    models = candidates(name, args.seed, args.jobs)
    if args.class_weight_mode == "none":
        models = [(params, estimator) for params, estimator in models if params.get("class_weight") is None]
    start = time.perf_counter()
    vec = vectorizers()
    train_vec = vec.fit_transform(X["train"])
    val_vec = vec.transform(X["val"])
    best, trials = None, []
    for params, estimator in models:
        t = time.perf_counter()
        estimator.fit(train_vec, y["train"])
        fit_seconds = time.perf_counter() - t
        prediction = estimator.predict(val_vec)
        metric = f1_score(y["val"], prediction, labels=val_labels, average="macro", zero_division=0)
        print(f"{name} | {params} | val macro F1={metric:.4f}", flush=True)
        trials.append({"params": params, "val_f1_macro": metric, "fit_seconds": fit_seconds})
        if best is None or metric > best[0]:
            best = (metric, params, estimator, fit_seconds)
    tuning_seconds = time.perf_counter() - start
    _, params, estimator, fit_seconds = best
    model = Pipeline([("tfidf", vec), ("classifier", estimator)])
    val_pred = model.predict(X["val"])
    # Test is evaluated only after the hyperparameters have been chosen on validation.
    test_pred = model.predict(X["test"])
    metrics = {"task": "aspect", "model": name, "seed": args.seed,
        "data_dir": str(args.data_dir.resolve()), "dataset_sha256": hashes,
        "sample_counts": {s: len(data[s]) for s in SPLITS},
        "class_counts": {s: dict(Counter(y[s])) for s in SPLITS},
        "selected_params": params, "trials": trials,
        "selected_classifier_fit_seconds": fit_seconds, "tuning_seconds_including_tfidf": tuning_seconds,
        "validation": scores(y["val"], val_pred, val_labels),
        "test": scores(y["test"], test_pred, test_labels)}
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for split, pred in (("val", val_pred), ("test", test_pred)):
        labels = val_labels if split == "val" else test_labels
        report = classification_report(y[split], pred, labels=labels, digits=4, zero_division=0)
        print(f"\n===== ASPECT {name.upper()} {split.upper()} =====\n{report}")
        print(f"Accuracy: {accuracy_score(y[split], pred):.6f}")
        print(f"Macro F1: {metrics['validation' if split == 'val' else 'test']['f1_macro']:.6f}")
        (output / f"{split}_report.txt").write_text(report, encoding="utf-8")
        pd.DataFrame(confusion_matrix(y[split], pred, labels=labels), index=labels, columns=labels).to_csv(output / f"{split}_confusion_matrix.csv", encoding="utf-8-sig")
        with (output / f"{split}_predictions.jsonl").open("w", encoding="utf-8") as f:
            for r, p in zip(data[split], pred):
                f.write(json.dumps({**r, "predicted_aspect": str(p), "correct": r["aspect"] == p}, ensure_ascii=False) + "\n")
    print("Saved:", output)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("svm", "lightgbm", "both"), default="both")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/repaired_v4/aspect")
    parser.add_argument("--output-root", type=Path, default=ROOT / "models/baselines")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--allow-oversampling", action="store_true", help="Allow explicit identical training replicas only")
    parser.add_argument("--class-weight-mode", choices=("search", "none"), default="search")
    args = parser.parse_args()
    names = ("svm", "lightgbm") if args.model == "both" else (args.model,)
    data, hashes = load_data(args.data_dir, args.allow_oversampling)
    for name in names:
        output = args.output_root / f"aspect_tfidf_{name}"
        run_model(name, args, data, hashes, output)


if __name__ == "__main__":
    main()

