#!/usr/bin/env python
"""CRF baselines for Entity and Opinion span extraction."""
import argparse
import json
import re
from pathlib import Path

import joblib
import sklearn_crfsuite
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ENTITY_TYPES = {"ARTIST", "TEAM", "PERFORMANCE", "SHOW"}


def load_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def load_glued_aliases():
    path = ROOT / "annotation" / "entity_dictionary.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Entity dictionary not found: {path}"
        )

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    aliases = set()

    for item in data.get("artists", []):
        names = [
            item.get("canonical_name", ""),
            *item.get("aliases", []),
        ]

        for alias in names:
            alias = alias.strip()

            if (
                (len(alias) >= 4 or alias.casefold() in {"rhy", "cap"})
                and re.fullmatch(
                    r"\w+",
                    alias,
                    flags=re.UNICODE,
                )
            ):
                aliases.add(alias.casefold())

    # Explicit short artist aliases used in glued names only.
    aliases.update({"rhy", "cap"})

    return tuple(
        sorted(
            aliases,
            key=lambda a: (-len(a), a),
        )
    )

GLUED_ALIASES = load_glued_aliases()

def split_glued_artist_names(token):
    folded = token.casefold()

    if len(folded) != len(token):
        return [token]

    memo = {}

    def solve(pos):
        if pos == len(folded):
            return []

        if pos in memo:
            return memo[pos]

        for alias in GLUED_ALIASES:
            if folded.startswith(alias, pos):
                tail = solve(pos + len(alias))

                if tail is not None:
                    memo[pos] = [
                        token[pos:pos + len(alias)],
                        *tail,
                    ]
                    return memo[pos]

        memo[pos] = None
        return None

    parts = solve(0)

    if parts is not None and len(parts) >= 2:
        return parts

    return [token]

def segment_with_offsets(text):
    words = []

    for match in re.finditer(
        r"\w+|[^\w\s]",
        text,
        re.UNICODE,
    ):
        token = match.group()
        offset = match.start()

        parts = split_glued_artist_names(token)

        for part in parts:
            words.append({
                "text": part,
                "start": offset,
                "end": offset + len(part),
            })

            offset += len(part)

    return words

def tokenize(text, task="entity"):
    if task == "entity":
        return segment_with_offsets(text)

    return [
        {"text": m.group(), "start": m.start(), "end": m.end()}
        for m in TOKEN_RE.finditer(text)
    ]



def make_labels(row, tokens, task):
    text = row["text"]
    key = "entities" if task == "entity" else "opinions"
    spans = sorted(row.get(key, []), key=lambda x: (x["start"], x["end"]))
    labels = ["O"] * len(tokens)
    last_end = 0

    for span in spans:
        start, end = span.get("start"), span.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(text):
            raise ValueError(f"{row.get('comment_id')}: invalid span {span}")
        if text[start:end] != span.get("text"):
            raise ValueError(f"{row.get('comment_id')}: offset/text mismatch {span}")
        if start < last_end:
            raise ValueError(f"{row.get('comment_id')}: overlapping {task} spans")
        last_end = end

        if task == "entity":
            typ = span.get("type")
            if typ not in ENTITY_TYPES:
                raise ValueError(f"{row.get('comment_id')}: unknown entity type {typ!r}")
        else:
            typ = "OPINION"

        indices = [i for i, t in enumerate(tokens) if t["start"] < end and start < t["end"]]
        if not indices:
            raise ValueError(f"{row.get('comment_id')}: span has no token: {span}")
        for i in indices:
            tok = tokens[i]
            if tok["start"] < start or tok["end"] > end:
                raise ValueError(
                    f"{row.get('comment_id')}: span boundary falls inside token "
                    f"{tok!r}; span={span!r}. Fix annotation/tokenization, do not shift offsets."
                )
            if labels[i] != "O":
                raise ValueError(f"{row.get('comment_id')}: overlapping token labels")
        for j, i in enumerate(indices):
            labels[i] = ("B-" if j == 0 else "I-") + typ
    return labels


def shape(word):
    chars = []
    for c in word:
        v = "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        if not chars or chars[-1] != v:
            chars.append(v)
    return "".join(chars)


def features(tokens, i):
    w = tokens[i]["text"]
    low = w.casefold()
    f = {
        "bias": 1.0, "word": w, "lower": low, "shape": shape(w),
        "isupper": w.isupper(), "istitle": w.istitle(), "isdigit": w.isdigit(),
        "prefix1": low[:1], "prefix2": low[:2], "prefix3": low[:3],
        "suffix1": low[-1:], "suffix2": low[-2:], "suffix3": low[-3:],
        "is_punct": not any(c.isalnum() for c in w),
        "BOS": i == 0, "EOS": i == len(tokens) - 1,
    }
    if i:
        p = tokens[i-1]["text"]
        f.update({"-1:lower": p.casefold(), "-1:istitle": p.istitle(), "-1:isupper": p.isupper()})
    if i + 1 < len(tokens):
        n = tokens[i+1]["text"]
        f.update({"+1:lower": n.casefold(), "+1:istitle": n.istitle(), "+1:isupper": n.isupper()})
    if i > 1:
        f["-2:lower"] = tokens[i-2]["text"].casefold()
    if i + 2 < len(tokens):
        f["+2:lower"] = tokens[i+2]["text"].casefold()
    return f


def prepare(rows, task):
    X, y = [], []
    for row in rows:
        toks = tokenize(row["text"], task)
        X.append([features(toks, i) for i in range(len(toks))])
        y.append(make_labels(row, toks, task))
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["entity", "opinion"], required=True)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--c1", type=float, default=0.1)
    parser.add_argument("--c2", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.task == "entity":
        data_dir = ROOT / "data" / "repaired_v4"
    else:
        data_dir = ROOT / "data" / "repaired_v4" / "opinion"

    output = args.output_dir or (ROOT / "models" / "baselines" / f"{args.task}_crf")
    train, val, test = [load_jsonl(data_dir / f"{s}.jsonl") for s in ("train", "val", "test")]
    X_train, y_train = prepare(train, args.task)
    X_val, y_val = prepare(val, args.task)
    X_test, y_test = prepare(test, args.task)

    print(f"Task={args.task} | Train={len(train)} Val={len(val)} Test={len(test)}")
    model = sklearn_crfsuite.CRF(
        algorithm="lbfgs", c1=args.c1, c2=args.c2,
        max_iterations=args.max_iterations,
        all_possible_transitions=True, verbose=True,
    )
    model.fit(X_train, y_train)

    for name, X, y in (("VALIDATION", X_val, y_val), ("TEST", X_test, y_test)):
        pred = model.predict(X)
        print(f"\n===== {args.task.upper()} CRF {name} =====")
        print(classification_report(y, pred, digits=4, zero_division=0))
        print("Precision:", precision_score(y, pred, zero_division=0))
        print("Recall:", recall_score(y, pred, zero_division=0))
        print("Span F1:", f1_score(y, pred, zero_division=0))

    test_pred = model.predict(X_test)
    metrics = {
        "task": args.task, "model": "CRF-lbfgs",
        "seed": 42, "c1": args.c1, "c2": args.c2,
        "max_iterations": args.max_iterations,
        "test_precision": precision_score(y_test, test_pred, zero_division=0),
        "test_recall": recall_score(y_test, test_pred, zero_division=0),
        "test_span_f1": f1_score(y_test, test_pred, zero_division=0),
        "train_comments": len(train), "validation_comments": len(val), "test_comments": len(test),
    }
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; pass a new --output-dir.")
    output.mkdir(parents=True)
    joblib.dump(model, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pred_path = output / "test_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row, toks, tags in zip(test, [tokenize(r["text"], args.task) for r in test], test_pred):
            spans, active = [], None
            for tok, tag in zip(toks, tags):
                prefix, _, typ = tag.partition("-")
                if prefix == "B":
                    if active:
                        spans.append(active)
                    active = {"start": tok["start"], "end": tok["end"], "type": typ}
                elif prefix == "I" and active and active["type"] == typ:
                    active["end"] = tok["end"]
                else:
                    if active:
                        spans.append(active)
                        active = None
            if active:
                spans.append(active)
            for s in spans:
                s["text"] = row["text"][s["start"]:s["end"]]
            key = "predicted_entities" if args.task == "entity" else "predicted_opinions"
            f.write(json.dumps({"comment_id": row["comment_id"], "text": row["text"], key: spans}, ensure_ascii=False) + "\n")

    print("Saved:", output)


if __name__ == "__main__":
    main()
