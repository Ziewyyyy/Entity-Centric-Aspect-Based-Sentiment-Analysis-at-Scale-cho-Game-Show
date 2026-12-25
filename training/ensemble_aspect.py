"""Evaluate a PhoBERT + TF-IDF/SVM + TF-IDF/LightGBM Aspect ensemble.

Weights are selected on validation Macro-F1 only; test is evaluated once after
selection. Base model artifacts are local under models/ (gitignored).
"""
import argparse, json, itertools
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from underthesea import word_tokenize

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["VOCAL", "DANCE", "PERFORMANCE", "VISUAL", "PERSONALITY",
          "INTERACTION", "CONTENT", "PRODUCTION", "GENERAL",
          "POPULARITY", "AWARD_RESULT"]
MARK_START, MARK_END = "<opinion>", "</opinion>"


def read_jsonl(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    for i, r in enumerate(rows):
        text, opinion, start, end = r["text"], r["opinion"], r["start"], r["end"]
        if text[start:end] != opinion:
            raise ValueError(f"Opinion offset mismatch at {path}, row {i}, comment={r.get('comment_id')}")
        if r["aspect"] not in LABELS:
            raise ValueError(f"Unknown aspect {r['aspect']}")
    return rows


def model_input(row):
    text, start, end = row["text"], row["start"], row["end"]
    before = word_tokenize(text[:start].strip(), format="text") if text[:start].strip() else ""
    target = word_tokenize(text[start:end].strip(), format="text")
    after = word_tokenize(text[end:].strip(), format="text") if text[end:].strip() else ""
    opinion = word_tokenize(row["opinion"], format="text")
    marked = " ".join(x for x in (before, MARK_START, target, MARK_END, after) if x)
    return f"{marked} </s> {opinion}"


def softmax(x, temperature=1.0):
    z = np.asarray(x, dtype=np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def align_columns(probabilities, classes, labels):
    out = np.zeros((len(probabilities), len(labels)), dtype=np.float64)
    index = {str(label): i for i, label in enumerate(classes)}
    for j, label in enumerate(labels):
        if label in index:
            out[:, j] = probabilities[:, index[label]]
    sums = out.sum(axis=1, keepdims=True)
    return out / np.maximum(sums, 1e-12)


def phobert_probs(rows, model_dir, batch_size, max_length, device):
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    if set(id2label.values()) != set(LABELS):
        raise ValueError(f"PhoBERT label mismatch: {id2label}")
    texts = [model_input(r) for r in rows]
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start+batch_size], padding=True,
                            truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            chunks.append(probs)
    raw = np.concatenate(chunks, axis=0)
    return align_columns(raw, [id2label[i] for i in range(len(id2label))], LABELS)


def svm_probs(model, inputs, temperature):
    clf = model.named_steps["classifier"]
    scores = model.decision_function(inputs)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    return align_columns(softmax(scores, temperature), clf.classes_, LABELS)


def get_probs(model, rows, temperature):
    inputs = model.named_steps["tfidf"]
    X = inputs.transform(__import__("pandas").DataFrame({
        "context": [r["text"][:r["start"]] + " <opinion> " + r["opinion"] + " </opinion> " + r["text"][r["end"]:] for r in rows],
        "opinion": [r["opinion"] for r in rows],
    }))
    clf = model.named_steps["classifier"]
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)
        return align_columns(p, clf.classes_, LABELS)
    return svm_probs(model, X, temperature)


def macro_f1(y, p):
    return f1_score(y, np.asarray(LABELS)[p.argmax(axis=1)],
                    labels=LABELS, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/repaired_v4/aspect")
    ap.add_argument("--phobert-dir", type=Path, default=ROOT / "models/aspect_phobert_v4")
    ap.add_argument("--svm", type=Path, default=ROOT / "models/baselines/aspect_tfidf_svm/model.joblib")
    ap.add_argument("--lightgbm", type=Path, default=ROOT / "models/baselines/aspect_tfidf_lightgbm/model.joblib")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "data/analysis/aspect_ensemble")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--svm-temperature", type=float, default=1.0)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    train = read_jsonl(args.data_dir / "train.jsonl")
    val = read_jsonl(args.data_dir / "val.jsonl")
    test = read_jsonl(args.data_dir / "test.jsonl")
    yv = np.array([r["aspect"] for r in val])
    yt = np.array([r["aspect"] for r in test])

    svm = joblib.load(args.svm)
    lgbm = joblib.load(args.lightgbm)
    print("Loading PhoBERT and calculating validation probabilities...")
    pv = phobert_probs(val, args.phobert_dir, args.batch_size, args.max_length, args.device)
    ps = get_probs(svm, val, args.svm_temperature)
    pl = get_probs(lgbm, val, args.svm_temperature)

    best = None
    grid = np.arange(0, 1 + args.step/2, args.step)
    for ws in grid:
        for wl in grid:
            wp = 1.0 - ws - wl
            if wp < -1e-9:
                continue
            probs = wp*pv + ws*ps + wl*pl
            score = macro_f1(yv, probs)
            candidate = (score, wp, ws, wl)
            if best is None or candidate[0] > best[0]:
                best = candidate
    score, wp, ws, wl = best
    print(f"Selected on validation: PhoBERT={wp:.2f}, SVM={ws:.2f}, LightGBM={wl:.2f}, Macro-F1={score:.6f}")

    # Recompute validation and test with the selected weights. Test is not used for tuning.
    pv_test = phobert_probs(test, args.phobert_dir, args.batch_size, args.max_length, args.device)
    ps_test = get_probs(svm, test, args.svm_temperature)
    pl_test = get_probs(lgbm, test, args.svm_temperature)
    pv_ens = wp*pv + ws*ps + wl*pl
    pt_ens = wp*pv_test + ws*ps_test + wl*pl_test

    reports = {}
    for name, y, p in (("validation", yv, pv_ens), ("test", yt, pt_ens)):
        pred = np.asarray(LABELS)[p.argmax(axis=1)]
        reports[name] = {
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)),
            "classification_report": classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0),
        }
        print(f"\n===== ASPECT ENSEMBLE {name.upper()} =====")
        print(classification_report(y, pred, labels=LABELS, digits=4, zero_division=0))

    args.output_dir.mkdir(parents=True)
    result = {
        "task": "aspect", "method": "weighted_soft_voting",
        "labels": LABELS, "weights": {"phobert": wp, "svm": ws, "lightgbm": wl},
        "svm_score_temperature": args.svm_temperature,
        "weight_selection": "validation_macro_f1_grid_search",
        "validation": reports["validation"], "test": reports["test"],
        "sample_counts": {"train": len(train), "validation": len(val), "test": len(test)},
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", args.output_dir / "metrics.json")


if __name__ == "__main__":
    main()
