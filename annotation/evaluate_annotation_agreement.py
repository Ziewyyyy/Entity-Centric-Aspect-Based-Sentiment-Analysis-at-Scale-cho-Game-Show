"""ABSA annotation agreement (Label Studio and AI JSONL), Python 3.10+.
No API calls, no additional libraries. Run --help for examples.
A is the reference for precision/recall; F1 and Cohen's kappa are symmetric.
"""
import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTITY_TYPES = {"ARTIST", "TEAM", "SHOW", "PERFORMANCE"}
ASPECTS = {"GENERAL", "VOCAL", "DANCE", "PERFORMANCE", "VISUAL",
           "PERSONALITY", "INTERACTION", "CONTENT", "PRODUCTION", "EDITING",
           "POPULARITY", "AWARD_RESULT"}
SENTIMENTS = {"POS", "NEG", "NEU"}
RELATION = "HAS_OPINION"


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON array")
        return data


def annotator_id(annotation):
    who = annotation.get("completed_by")
    if isinstance(who, dict):
        who = who.get("id") or who.get("email")
    return None if who is None else str(who)


def submitted(task):
    return [a for a in task.get("annotations", [])
            if not a.get("was_cancelled") and not a.get("skipped")
            and isinstance(a.get("result"), list)]


def annotators(tasks):
    return {annotator_id(a) for t in tasks for a in submitted(t)
            if annotator_id(a) is not None}


@dataclass
class Labels:
    text: str
    entities: set = field(default_factory=set)
    opinions: set = field(default_factory=set)
    aspects: dict = field(default_factory=dict)
    sentiments: dict = field(default_factory=dict)
    relations: set = field(default_factory=set)
    warnings: Counter = field(default_factory=Counter)

    def add_span(self, start, end, surface, label):
        if (type(start) is not int or type(end) is not int or
                not 0 <= start < end <= len(self.text) or
                self.text[start:end] != surface):
            raise ValueError(f"offset/text mismatch: {start}:{end} {surface!r}")
        if label not in ENTITY_TYPES | {"OPINION"}:
            raise ValueError(f"unknown span label: {label!r}")
        span = (start, end, label)
        target = self.opinions if label == "OPINION" else self.entities
        if span in target:
            self.warnings["duplicate_span"] += 1
        target.add(span)
        return span

    def add_choice(self, span, kind, value):
        target, allowed = ((self.aspects, ASPECTS) if kind == "aspect"
                           else (self.sentiments, SENTIMENTS))
        if span not in self.opinions:
            raise ValueError(f"{kind} must belong to an OPINION")
        if value not in allowed:
            raise ValueError(f"unknown {kind}: {value!r}")
        if span in target and target[span] != value:
            raise ValueError(f"conflicting {kind} choices on {span}")
        target[span] = value

    def add_relation(self, source, target, label):
        if label != RELATION:
            raise ValueError(f"unknown relation type: {label!r}")
        # Match project's export_relations.py: normalize orientation.
        if source in self.opinions and target in self.entities:
            source, target = target, source
            self.warnings["reversed_relation_normalized"] += 1
        if source not in self.entities or target not in self.opinions:
            raise ValueError("relation must connect entity and opinion")
        self.relations.add((source, target))

    def complete(self):
        for spans in (self.entities, self.opinions):
            last_end = 0
            for start, end, _ in sorted(spans):
                if start < last_end:
                    raise ValueError("overlapping spans within entity/opinion group")
                last_end = end
        return self

    def full_tuples(self):
        return {(e, o, self.aspects[o], self.sentiments[o])
                for e, o in self.relations
                if o in self.aspects and o in self.sentiments}


def from_ls(text, result):
    labels = Labels(text)
    ids = {}
    for r in result:
        if r.get("type") != "labels":
            continue
        v = r["value"]
        names = v.get("labels", [])
        if len(names) != 1:
            raise ValueError("expected one label per span")
        rid = r["id"]
        if rid in ids:
            raise ValueError(f"duplicate region id: {rid}")
        ids[rid] = labels.add_span(v["start"], v["end"], v["text"], names[0])
    for r in result:
        typ, name = r.get("type"), r.get("from_name")
        if typ == "choices" and name in {"aspect", "sentiment"}:
            v = r["value"]
            values = v.get("choices", [])
            if not values:
                continue
            if len(values) != 1 or r["id"] not in ids:
                raise ValueError(f"invalid {name} region/choices")
            span = ids[r["id"]]
            for key, expected in (("start", span[0]), ("end", span[1]),
                                  ("text", text[span[0]:span[1]])):
                if key in v and v[key] != expected:
                    raise ValueError(f"{name} span mismatch: {r['id']}")
            labels.add_choice(span, name, values[0])
        elif typ == "relation":
            names = r.get("labels") or []
            if not names:
                names = [RELATION]
                labels.warnings["unlabeled_relation_normalized"] += 1
            if len(names) != 1:
                raise ValueError("expected one relation label")
            # LS may represent the arrow using direction=left.
            a, b = r["from_id"], r["to_id"]
            if r.get("direction") == "left":
                a, b = b, a
            labels.add_relation(ids[a], ids[b], names[0])
    return labels.complete()


def from_ai(record):
    labels = Labels(record["text"])
    ids = {}
    for group in ("entities", "opinions"):
        for s in record[group]:
            if s["id"] in ids:
                raise ValueError(f"duplicate region id: {s['id']}")
            label = s.get("label")
            if (group == "opinions") != (label == "OPINION"):
                raise ValueError("incorrect span group")
            span = labels.add_span(s["start"], s["end"], s["text"], label)
            ids[s["id"]] = span
            if group == "opinions":
                for kind in ("aspect", "sentiment"):
                    if s.get(kind) is not None:
                        labels.add_choice(span, kind, s[kind])
    for r in record["relations"]:
        labels.add_relation(ids[r["from_id"]], ids[r["to_id"]], r["label"])
    return labels.complete()


def task_key(task):
    data = task["data"]
    # Cross-file alignment requires a stable comment_id, never LS task id.
    cid = data.get("comment_id")
    if cid is None or not str(cid).strip():
        raise ValueError("task missing data.comment_id; stable ID required")
    if not isinstance(data.get("text"), str):
        raise ValueError(f"{cid}: task missing data.text")
    return str(cid), data["text"]


def unique_add(out, cid, label):
    if cid in out:
        raise ValueError(f"duplicate comment_id or multiple selected annotations: {cid}")
    out[cid] = label


def human_map(tasks, who, invalid=None):
    out, seen = {}, set()
    for task in tasks:
        cid, text = task_key(task)
        candidates = [a for a in submitted(task)
                      if who is None or annotator_id(a) == who]
        if len(candidates) > 1:
            raise ValueError(f"{cid}: multiple submitted annotations; specify annotator or resolve duplicate")
        if candidates:
            if cid in seen:
                raise ValueError(f"duplicate selected comment_id: {cid}")
            seen.add(cid)
            try:
                unique_add(out, cid, from_ls(text, candidates[0]["result"]))
            except (ValueError, KeyError, TypeError) as e:
                if invalid is None:
                    raise ValueError(f"{cid}: {e}") from e
                invalid[cid] = str(e)
    return out


def ai_map(rows, model=None, invalid=None):
    out, seen = {}, set()
    for row in rows:
        if "data" in row:
            cid, text = task_key(row)
            preds = [p for p in row.get("predictions", [])
                     if isinstance(p.get("result"), list)
                     and (model is None or p.get("model_version") == model)]
            if not preds:
                continue
            if len(preds) != 1:
                raise ValueError(f"{cid}: multiple predictions; select --model-version")
            if cid in seen:
                raise ValueError(f"duplicate selected comment_id: {cid}")
            seen.add(cid)
            try:
                unique_add(out, cid, from_ls(text, preds[0]["result"]))
            except (ValueError, KeyError, TypeError) as e:
                if invalid is None:
                    raise ValueError(f"{cid}: {e}") from e
                invalid[cid] = str(e)
        else:
            if model is not None and row.get("model") != model:
                continue
            cid = row.get("comment_id")
            if cid is None or not str(cid).strip():
                raise ValueError("AI record missing comment_id")
            cid = str(cid)
            if cid in seen:
                raise ValueError(f"duplicate selected comment_id: {cid}")
            seen.add(cid)
            try:
                unique_add(out, cid, from_ai(row))
            except (ValueError, KeyError, TypeError) as e:
                if invalid is None:
                    raise ValueError(f"{cid}: {e}") from e
                invalid[cid] = str(e)
    return out


def score_counts(a, b, matched):
    return {"a_count": a, "b_count": b, "matched": matched,
            "precision": matched / b if b else None,
            "recall": matched / a if a else None,
            "f1": 2 * matched / (a + b) if a + b else None}


def add_sets(counter, a, b):
    counter.update(a=len(a), b=len(b), matched=len(a & b))


def kappa(confusion):
    n = sum(confusion.values())
    if not n:
        return {"n": 0, "accuracy": None, "kappa": None,
                "expected_agreement": None, "confusion": {}}
    ca, cb = Counter(), Counter()
    for (x, y), count in confusion.items():
        ca[x] += count
        cb[y] += count
    observed = sum(v for (x, y), v in confusion.items() if x == y)
    expected_numerator = sum(ca[k] * cb[k] for k in ca)
    denom = n * n - expected_numerator
    return {"n": n, "accuracy": observed / n,
            "kappa": (observed * n - expected_numerator) / denom if denom else None,
            "expected_agreement": expected_numerator / (n * n),
            "confusion": {x: {y: confusion.get((x, y), 0) for y in sorted(cb)}
                          for x in sorted(ca)}}


def bio(text, spans):
    tags = ["O"] * len(text)
    for start, end, label in sorted(spans):
        tags[start] = "B-" + label
        for i in range(start + 1, end):
            tags[i] = "I-" + label
    return tags


def evaluate(a, b):
    counts = {k: Counter() for k in
              ("entity", "opinion", "relation", "full_absa", *sorted(ENTITY_TYPES))}
    conf = {k: Counter() for k in
            ("entity_bio", "opinion_bio", "aspect", "sentiment", "relation")}
    attr_coverage = {k: Counter() for k in ("aspect", "sentiment")}
    warnings = {"a": Counter(), "b": Counter()}
    rows, mismatched_text = [], []
    only_a, only_b = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
    all_agree = 0
    for cid in sorted(a.keys() & b.keys()):
        x, y = a[cid], b[cid]
        if x.text != y.text:
            mismatched_text.append(cid)
            continue
        warnings["a"].update(x.warnings)
        warnings["b"].update(y.warnings)
        values = {"entity": (x.entities, y.entities),
                  "opinion": (x.opinions, y.opinions),
                  "relation": (x.relations, y.relations),
                  "full_absa": (x.full_tuples(), y.full_tuples())}
        row = {"comment_id": cid, "text": x.text}
        for key, (s, t) in values.items():
            add_sets(counts[key], s, t)
            row[key + "_f1"] = score_counts(len(s), len(t), len(s & t))["f1"]
            row[key + "_only_a"] = json.dumps(sorted(s - t), ensure_ascii=False)
            row[key + "_only_b"] = json.dumps(sorted(t - s), ensure_ascii=False)
        for label in sorted(ENTITY_TYPES):
            add_sets(counts[label], {s for s in x.entities if s[2] == label},
                     {s for s in y.entities if s[2] == label})
        for key, sx, sy in (("entity_bio", x.entities, y.entities),
                             ("opinion_bio", x.opinions, y.opinions)):
            bx, by = bio(x.text, sx), bio(x.text, sy)
            conf[key].update((i, j) for c, i, j in zip(x.text, bx, by)
                             if not c.isspace())
        shared = x.opinions & y.opinions
        common_entities = x.entities & y.entities
        for key, xa, ya in (("aspect", x.aspects, y.aspects),
                            ("sentiment", x.sentiments, y.sentiments)):
            available = {s for s in shared if s in xa and s in ya}
            attr_coverage[key].update(shared=len(shared), comparable=len(available),
                                      missing_a=len(shared - xa.keys()),
                                      missing_b=len(shared - ya.keys()))
            conf[key].update((xa[s], ya[s]) for s in available)
            row[key + "_disagreements"] = json.dumps(
                [(s, xa.get(s), ya.get(s)) for s in sorted(shared)
                 if s not in xa or s not in ya or xa[s] != ya[s]], ensure_ascii=False)
        for e in common_entities:
            for o in shared:
                conf["relation"][str(int((e, o) in x.relations)),
                                 str(int((e, o) in y.relations))] += 1
        row["all_labels_agree"] = (x.entities == y.entities and x.opinions == y.opinions
                                   and x.aspects == y.aspects and x.sentiments == y.sentiments
                                   and x.relations == y.relations)
        all_agree += row["all_labels_agree"]
        rows.append(row)
    summary = {"a_records": len(a), "b_records": len(b),
               "compared_comments": len(rows), "only_a": len(only_a), "only_b": len(only_b),
               "text_mismatch_count": len(mismatched_text), "all_labels_agree": all_agree,
               "exact_comment_agreement": all_agree / len(rows) if rows else None,
               "excluded_ids": {"only_a": only_a, "only_b": only_b,
                                "text_mismatch": mismatched_text}}
    return {"summary": summary,
            "exact_match_micro": {k: score_counts(c["a"], c["b"], c["matched"])
                                  for k, c in counts.items()},
            "cohen_kappa": {k: kappa(c) for k, c in conf.items()},
            "attribute_coverage_on_shared_opinions": {
                k: {**{f: c[f] for f in ("shared", "comparable", "missing_a", "missing_b")},
                    "coverage": c["comparable"] / c["shared"] if c["shared"] else None}
                for k, c in attr_coverage.items()},
            "normalization_warnings": warnings}, rows


def fmt(x):
    return "N/A" if x is None else f"{x:.4f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples (run in project root):
  AI vs human:    --input data/labeled/reviewed.json --ai data/auto_labeled/extra480_predictions.jsonl
  Two exports:    --input annotator_a.json --compare annotator_b.json
  Same export:    --input double_annotated.json --annotator-a 1 --annotator-b 2
  Embedded AI:    --input reviewed.json --embedded-predictions
A = human/reference. B = second human or AI. No valid shared comments => no scores.
""")
    p.add_argument("--input", type=Path, required=True, help="Label Studio full JSON export, A")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--compare", type=Path, help="Second human's Label Studio full JSON export")
    g.add_argument("--ai", type=Path, help="Original AI predictions JSONL or LS prediction tasks JSON")
    g.add_argument("--embedded-predictions", action="store_true", help="Use predictions in --input as B")
    p.add_argument("--annotator-a", help="completed_by ID (or email if present)")
    p.add_argument("--annotator-b", help="completed_by ID (or email if present)")
    p.add_argument("--model-version", help="Filter AI model/version, when needed")
    p.add_argument("--strict", action="store_true", help="Stop on any structurally invalid annotation")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "evaluation" / "annotation_agreement")
    args = p.parse_args()
    try:
        tasks = records(args.input)
        ids_a = annotators(tasks)
        aa, bb = args.annotator_a, args.annotator_b
        mode = "ai_vs_human" if args.ai or args.embedded_predictions else "human_vs_human"
        if mode == "ai_vs_human" and bb is not None:
            raise ValueError("--annotator-b is for human-vs-human only")
        if mode == "human_vs_human" and args.model_version:
            raise ValueError("--model-version is for AI comparisons only")
        if mode == "human_vs_human" and not args.compare:
            if aa is None and bb is None and len(ids_a) == 2:
                aa, bb = sorted(ids_a)
            elif aa is not None and bb is None and len(ids_a - {aa}) == 1:
                bb = next(iter(ids_a - {aa}))
            elif bb is not None and aa is None and len(ids_a - {bb}) == 1:
                aa = next(iter(ids_a - {bb}))
            if aa is None or bb is None or aa == bb:
                raise ValueError("Need two independent annotators. Found IDs: "
                                 + repr(sorted(ids_a)) + ". Use --annotator-a/--annotator-b, "
                                 "--compare, or --ai with original predictions.")
        if aa is None and len(ids_a) > 1:
            raise ValueError(f"Select --annotator-a from {sorted(ids_a)}")
        invalid_a, invalid_b = {}, {}
        a = human_map(tasks, aa, None if args.strict else invalid_a)
        if mode == "ai_vs_human":
            b = ai_map(records(args.ai) if args.ai else tasks, args.model_version,
                       None if args.strict else invalid_b)
        else:
            other = records(args.compare) if args.compare else tasks
            ids_b = annotators(other)
            if bb is None and len(ids_b) > 1:
                raise ValueError(f"Select --annotator-b from {sorted(ids_b)}")
            b = human_map(other, bb, None if args.strict else invalid_b)
            if args.compare and args.compare.resolve() == args.input.resolve() and (aa is None or bb is None or aa == bb):
                raise ValueError("Same input file requires two distinct annotator IDs")
        report, rows = evaluate(a, b)
        report["summary"].update(invalid_a=len(invalid_a), invalid_b=len(invalid_b))
        report["invalid_annotations"] = {"a": invalid_a, "b": invalid_b}
        report.update(mode=mode, reference_source=str(args.input),
                      comparison_source=str(args.ai or args.compare or args.input),
                      annotator_a=aa or (sorted(ids_a)[0] if len(ids_a) == 1 else None),
                      annotator_b=bb,
                      ai_model_filter=args.model_version,
                      notes=[
                          "Kappa: BIO at non-whitespace character positions (includes O); no tokenization.",
                          "Aspect/sentiment: exact common opinion spans with labels present in both.",
                          "Relation kappa: candidate pairs of common typed entities and common opinions.",
                          "Relation/full ABSA F1: exact span endpoints; full ABSA requires both aspect and sentiment.",
                          "Empty denominators or degenerate kappa are null, not perfect agreement.",
                          "Malformed records are excluded and listed in invalid_annotations; use --strict to stop.",
                          "only_a/only_b count usable IDs missing on the other side, including invalid partners.",
                          "AI vs corrected AI labels is review agreement, not independent human IAA.",
                          "Unlabeled HAS_OPINION and reversed directions normalized per project's relation export."
                      ])
        if not rows:
            raise ValueError(f"No comparable comments: {report['summary']}. "
                             "Check comment_id, exact text and submitted annotations.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "agreement_report.json"
        csv_path = args.output_dir / "agreement_details.csv"
        inputs = {Path(v).resolve() for v in (args.input, args.ai, args.compare) if v}
        if json_path.resolve() in inputs or csv_path.resolve() in inputs:
            raise ValueError("Output cannot overwrite an input")
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("===== ANNOTATION AGREEMENT =====")
        print("MODE:", mode)
        for k, v in report["summary"].items():
            if k != "excluded_ids":
                print(k, "=", fmt(v) if isinstance(v, float) else v)
        print("\nEXACT SPAN / RELATION MICRO F1")
        for name, s in report["exact_match_micro"].items():
            print(f"{name:16} A={s['a_count']:5} B={s['b_count']:5} "
                  f"P={fmt(s['precision'])} R={fmt(s['recall'])} F1={fmt(s['f1'])}")
        print("\nCOHEN'S KAPPA")
        for name, s in report["cohen_kappa"].items():
            print(f"{name:16} N={s['n']:7} accuracy={fmt(s['accuracy'])} kappa={fmt(s['kappa'])}")
        if invalid_a or invalid_b:
            print("WARNING: Invalid annotations excluded; see invalid_annotations in report.")
        print("\nAttribute coverage:", report["attribute_coverage_on_shared_opinions"])
        print("Saved:", json_path)
        print("Saved:", csv_path)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.exit(2, f"ERROR: {e}\n")


if __name__ == "__main__":
    raise SystemExit(main())
