"""Offline sentiment ensemble, with gold opinion and aspect inputs."""
import argparse
import json
import hashlib
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from baselines.train_sentiment_baseline import read_rows, check_splits, build_input

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["NEG", "NEU", "POS"]

def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def align(p, classes):
    if set(classes) != set(LABELS):
        raise ValueError(f"Label mismatch: {classes}")
    return p[:, [list(classes).index(l) for l in LABELS]]

def neural_input(r):
    t, s, e = r["text"], r["start"], r["end"]
    return t[:s] + " <op> " + t[s:e] + " </op> " + t[e:] + " </s> Aspect: " + r["aspect"]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT/"data/repaired_v4/sentiment")
    ap.add_argument("--phobert-dir", type=Path, default=ROOT/"models/sentiment_phobert_v4")
    ap.add_argument("--svm", type=Path, default=ROOT/"models/baselines/sentiment_tfidf_svm/model.joblib")
    ap.add_argument("--lightgbm", type=Path, default=ROOT/"models/baselines/sentiment_tfidf_lightgbm/model.joblib")
    ap.add_argument("--output-dir", type=Path, default=ROOT/"data/analysis/sentiment_ensemble")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not 0 < args.step <= 1 or abs(round(1/args.step)*args.step-1)>1e-8:
        ap.error("--step must divide 1 exactly")
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    paths = {s: args.data_dir/f"{s}.jsonl" for s in ("train","val","test")}
    rows = {s: read_rows(p) for s,p in paths.items()}
    check_splits(rows)
    hashes = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s,p in paths.items()}
    for path in (args.svm,args.lightgbm):
        metrics = path.parent/"metrics.json"
        if metrics.exists():
            recorded = json.loads(metrics.read_text(encoding="utf-8")).get("split_sha256", {})
            if any(hashes.get(k)!=v for k,v in recorded.items()):
                raise ValueError(f"Dataset hash mismatch: {path}")
        else:
            print("WARNING: cannot verify dataset hashes for", path)
    svm, lgbm = joblib.load(args.svm), joblib.load(args.lightgbm)
    tokenizer = AutoTokenizer.from_pretrained(args.phobert_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(args.phobert_dir).to(args.device).eval()
    classes = [model.config.id2label[i] for i in range(model.config.num_labels)]
    def probabilities(records):
        texts = [neural_input(r) for r in records]
        chunks = []
        with torch.inference_mode():
            for i in range(0,len(texts),args.batch_size):
                batch = tokenizer(texts[i:i+args.batch_size], padding=True, truncation=True, max_length=192, return_tensors="pt")
                logits = model(**{k:v.to(args.device) for k,v in batch.items()}).logits
                chunks.append(logits.float().softmax(-1).cpu().numpy())
        x = [build_input(r) for r in records]
        return np.stack([align(np.concatenate(chunks), classes),
                         align(softmax(svm.decision_function(x)), svm.classes_),
                         align(lgbm.predict_proba(x), lgbm.classes_)])
    def predict(p,w):
        return np.asarray(LABELS)[np.tensordot(w,p,axes=1).argmax(axis=1)]
    def report(y,pred):
        out = classification_report(y,pred,labels=LABELS,zero_division=0,output_dict=True)
        return {"accuracy":float(np.mean(np.asarray(y)==pred)),
                "macro_f1":out["macro avg"]["f1-score"],
                "weighted_f1":out["weighted avg"]["f1-score"],
                "classification_report":out,
                "confusion_matrix":confusion_matrix(y,pred,labels=LABELS).tolist()}
    yv = [r["sentiment"] for r in rows["val"]]
    pv = probabilities(rows["val"])
    n = round(1/args.step)
    trials = []
    for i in range(n,-1,-1):
        for j in range(n-i,-1,-1):
            w = [i/n,j/n,(n-i-j)/n]
            score = f1_score(yv,predict(pv,w),labels=LABELS,average="macro",zero_division=0)
            trials.append({"weights":w,"macro_f1":float(score)})
    best = max(trials,key=lambda x:x["macro_f1"])
    w = best["weights"]
    print("Selected on validation:", best)
    yt = [r["sentiment"] for r in rows["test"]]
    pt = probabilities(rows["test"])
    result = {"labels":LABELS,"gold_aspect_input":True,"gold_opinion_input":True,
              "weights":dict(zip(["phobert","svm","lightgbm"],w)),
              "dataset_sha256":hashes,"trials":trials,"models":{}}
    for name,weights in zip(["phobert","svm","lightgbm","ensemble"],[[1,0,0],[0,1,0],[0,0,1],w]):
        result["models"][name] = {}
        for split,y,p in (("validation",yv,pv),("test",yt,pt)):
            pred = predict(p,weights)
            result["models"][name][split] = report(y,pred)
            print(f"\n===== {name.upper()} {split.upper()} =====")
            print(classification_report(y,pred,labels=LABELS,digits=4,zero_division=0))
    args.output_dir.mkdir(parents=True)
    (args.output_dir/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Saved:",args.output_dir/"metrics.json")

if __name__ == "__main__":
    main()
