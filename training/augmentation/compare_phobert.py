"""Compare paired PhoBERT test predictions on the exact same gold rows."""
import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[2]
ASPECTS = ["VOCAL", "DANCE", "PERFORMANCE", "VISUAL", "PERSONALITY", "INTERACTION",
           "CONTENT", "PRODUCTION", "GENERAL", "POPULARITY", "AWARD_RESULT"]
SENTIMENTS = ["NEG", "NEU", "POS"]


def read_prediction(folder, task):
    if task == "aspect":
        with (folder / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = [json.loads(line) for line in (folder / "test_predictions.jsonl").read_text(encoding="utf-8-sig").split("\n") if line.strip()]
    keys, gold, predicted = [], [], []
    labels = ASPECTS if task == "aspect" else SENTIMENTS
    for r in rows:
        keys.append((str(r["comment_id"]), r["text"], int(r["start"]), int(r["end"]),
                     r["opinion"], r[f"gold_{task}"]))
        gold.append(r[f"gold_{task}"])
        predicted.append(r[f"predicted_{task}"])
    if not keys or len(keys) != len(set(keys)) or not set(gold + predicted) <= set(labels):
        raise ValueError(f"Invalid test predictions: {folder}")
    return keys, gold, predicted


def compare(data_root, analysis_root, task):
    variants = ("control", "oversampled")
    labels = ASPECTS if task == "aspect" else SENTIMENTS
    results = {}
    source = [json.loads(line) for line in (data_root / "control" / task / "test.jsonl").read_text(encoding="utf-8-sig").split("\n") if line.strip()]
    expected = {(str(r["comment_id"]), r["text"], r["start"], r["end"], r["opinion"], r[task]) for r in source}
    if len(expected) != len(source):
        raise ValueError("Duplicate test input")
    for variant in variants:
        keys, gold, pred = read_prediction(analysis_root / variant / task, task)
        if set(keys) != expected:
            raise ValueError(f"Prediction coverage differs from exact test data: {variant}/{task}")
        report = classification_report(gold, pred, labels=labels, zero_division=0, output_dict=True)
        results[variant] = {"samples": len(keys), "accuracy": accuracy_score(gold, pred),
                            "macro_f1": report["macro avg"]["f1-score"], "per_class": {label: report[label] for label in labels}}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("aspect", "sentiment", "both"), default="both")
    p.add_argument("--data-root", type=Path, default=ROOT / "data/augmented/oversampling_v5")
    p.add_argument("--analysis-root", type=Path, default=ROOT / "data/analysis/oversampling_v5")
    a = p.parse_args()
    tasks = ("aspect", "sentiment") if a.task == "both" else (a.task,)
    results = {task: compare(a.data_root, a.analysis_root, task) for task in tasks}
    out = a.analysis_root / f"comparison_{a.task}.csv"
    # Exclusive creation: don't silently replace a previous report.
    with out.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "label", "support", "control", "oversampled", "delta"])
        writer.writeheader()
        for task, r in results.items():
            control, ros = r["control"], r["oversampled"]
            for label in ("macro_f1", "accuracy", *control["per_class"]):
                if label in ("macro_f1", "accuracy"):
                    before, after = control[label], ros[label]
                    support = control["samples"]
                else:
                    before, after = control["per_class"][label]["f1-score"], ros["per_class"][label]["f1-score"]
                    support = control["per_class"][label]["support"]
                writer.writerow(dict(task=task, label=label, support=support, control=before,
                                     oversampled=after, delta=after-before))
            print(f"{task}: macro F1 {control['macro_f1']:.6f} -> {ros['macro_f1']:.6f}")
    print("Saved:", out)


if __name__ == "__main__":
    main()
