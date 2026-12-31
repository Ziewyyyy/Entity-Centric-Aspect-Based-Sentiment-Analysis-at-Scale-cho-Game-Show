"""CPU sentiment baselines. Fit TF-IDF on train only; select on validation."""
import argparse
import sys
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

# Support direct script execution from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.baselines.hybrid_features import sentiment_input

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

LABELS = ['NEG', 'NEU', 'POS']
ASPECTS = set('VOCAL DANCE PERFORMANCE VISUAL PERSONALITY INTERACTION CONTENT PRODUCTION GENERAL POPULARITY AWARD_RESULT'.split())


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'Empty split: {path}')
    for r in rows:
        t, s, e = r['text'], r['start'], r['end']
        if not (0 <= s < e <= len(t) and t[s:e] == r['opinion']):
            raise ValueError(f'Invalid opinion offset: {r.get("comment_id")}')
        if r['sentiment'] not in LABELS or r['aspect'] not in ASPECTS:
            raise ValueError(f'Invalid label: {r.get("comment_id")}')
    return rows


build_input = sentiment_input

def normalize(t):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', t).casefold()).strip()


def check_splits(splits):
    for i, a in enumerate(splits):
        for b in list(splits)[i+1:]:
            ids = {r['comment_id'] for r in splits[a]} & {r['comment_id'] for r in splits[b]}
            texts = {normalize(r['text']) for r in splits[a]} & {normalize(r['text']) for r in splits[b]}
            if ids or texts:
                raise ValueError(f'Leakage {a}/{b}: {len(ids)} IDs, {len(texts)} normalized texts')


def features():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b', sublinear_tf=True, max_features=50000)),
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(2, 5), sublinear_tf=True, max_features=80000)),
    ])


def candidates(name):
    if name == 'svm':
        for c in (0.1, 1, 3):
            for weight in (None, 'balanced'):
                yield LinearSVC(C=c, class_weight=weight, random_state=42, max_iter=10000)
    else:
        from lightgbm import LGBMClassifier
        for leaves in (15, 31):
            for weight in (None, 'balanced'):
                yield LGBMClassifier(objective='multiclass', n_estimators=300, learning_rate=0.05,
                                     num_leaves=leaves, class_weight=weight, random_state=42,
                                     n_jobs=4, verbosity=-1)


def evaluate(model, X, y, split, out):
    start = time.perf_counter()
    pred = model.predict(X)
    elapsed = time.perf_counter() - start
    report = classification_report(y, pred, labels=LABELS, zero_division=0)
    print(f'\n===== SENTIMENT {out.name.upper()} {split.upper()} =====\n{report}')
    (out / f'{split}_report.txt').write_text(report, encoding='utf-8')
    metrics = classification_report(y, pred, labels=LABELS, zero_division=0, output_dict=True)
    metrics['accuracy'] = accuracy_score(y, pred)
    metrics['macro_f1'] = f1_score(y, pred, labels=LABELS, average='macro', zero_division=0)
    metrics['prediction_seconds'] = elapsed
    print(f"Accuracy: {metrics['accuracy']:.6f}\nMacro F1: {metrics['macro_f1']:.6f}")
    return metrics, pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['svm', 'lightgbm', 'both'], default='both')
    p.add_argument('--data-dir', type=Path, default=Path('data/repaired_v4/sentiment'))
    p.add_argument('--output-dir', type=Path, default=Path('models/baselines'))
    p.add_argument('--validation-only', action='store_true')
    p.add_argument('--class-weight-mode', choices=['search', 'none'], default='search')
    args = p.parse_args()
    names = ['train', 'val'] + ([] if args.validation_only else ['test'])
    paths = {n: args.data_dir / f'{n}.jsonl' for n in names}
    splits = {n: read_rows(path) for n, path in paths.items()}
    check_splits(splits)
    X = {n: [build_input(r) for r in rows] for n, rows in splits.items()}
    y = {n: [r['sentiment'] for r in rows] for n, rows in splits.items()}
    if set(y['train']) != set(LABELS):
        raise ValueError('Training split must contain all three sentiments')
    print('Split sizes:', {n: len(rows) for n, rows in splits.items()})
    for name in (['svm', 'lightgbm'] if args.model == 'both' else [args.model]):
        out = args.output_dir / f'sentiment_tfidf_{name}'
        out.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        tfidf = features()
        train = tfidf.fit_transform(X['train'])
        val = tfidf.transform(X['val'])
        best, best_score, trials = None, -1, []
        for clf in candidates(name):
            if args.class_weight_mode == 'none' and clf.get_params().get('class_weight') is not None:
                continue
            clf.fit(train, y['train'])
            score = f1_score(y['val'], clf.predict(val), labels=LABELS, average='macro', zero_division=0)
            trials.append({'params': clf.get_params(), 'val_macro_f1': score})
            print(name, clf.get_params(), 'val_macro_f1=', score)
            if score > best_score:
                best, best_score = clf, score
        elapsed = time.perf_counter() - start
        model = Pipeline([('tfidf', tfidf), ('classifier', best)])
        joblib.dump(model, out / 'model.joblib')
        metrics = {'model': name, 'labels': LABELS, 'gold_aspect_input': True,
                   'training_and_selection_seconds': elapsed, 'trials': trials,
                   'best_params': best.get_params(), 'split_sizes': {n: len(v) for n,v in splits.items()},
                   'split_sha256': {n: hashlib.sha256(path.read_bytes()).hexdigest() for n,path in paths.items()}}
        metrics['val'], _ = evaluate(model, X['val'], y['val'], 'val', out)
        if 'test' in splits:
            metrics['test'], pred = evaluate(model, X['test'], y['test'], 'test', out)
            with (out / 'test_predictions.jsonl').open('w', encoding='utf-8') as f:
                for r, label in zip(splits['test'], pred):
                    f.write(json.dumps(dict(r, predicted_sentiment=str(label)), ensure_ascii=False) + '\n')
            np.savetxt(out / 'test_confusion_matrix.csv', confusion_matrix(y['test'], pred, labels=LABELS), fmt='%d', delimiter=',', header=','.join(LABELS), comments='')
        (out / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Saved:', out.resolve())


if __name__ == '__main__':
    main()


