"""Exact-match end-to-end evaluation of V5 PhoBERT and hybrid serving.

Gold: relation spans + opinion-level aspect/sentiment labels. Inference sees
only raw text. Metrics are micro-averaged over unique comment-level tuples.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
TASKS = ("entity", "opinion", "relation", "aspect", "sentiment")
ENTITY_TYPES = {"ARTIST", "TEAM", "PERFORMANCE", "SHOW"}
ASPECTS = {"VOCAL", "DANCE", "PERFORMANCE", "VISUAL", "PERSONALITY",
           "INTERACTION", "CONTENT", "PRODUCTION", "GENERAL", "POPULARITY",
           "AWARD_RESULT"}
SENTIMENTS = {"NEG", "NEU", "POS"}
FIELDS = ("entity_start", "entity_end", "entity_type",
          "opinion_start", "opinion_end", "aspect", "sentiment")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").split("\n") if line.strip()]
    return rows, hashlib.sha256(raw).hexdigest()


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def comment_id(row):
    value = row["comment_id"]
    if value is None or not str(value).strip():
        raise ValueError("Missing comment_id")
    return str(value)


def span_key(span, text, field="text"):
    start, end = span["start"], span["end"]
    if type(start) is not int or type(end) is not int or not (0 <= start < end <= len(text)):
        raise ValueError(f"Invalid offsets: {span}")
    if span[field] != text[start:end]:
        raise ValueError(f"Offset/text mismatch: {span}")
    return start, end


def entity_key(span, text, predicted=False):
    start, end = span_key(span, text, "entity" if predicted else "text")
    label = span["entity_type" if predicted else "type"]
    if label not in ENTITY_TYPES:
        raise ValueError(f"Unknown entity type: {label}")
    return start, end, label


def label_index(rows, task, comments, audit):
    """Join labels by exact ID/offset; reject conflicts; trim outer whitespace
    only on the label join to match exporter-cleaned relation spans."""
    index = {}
    for row in rows:
        cid = comment_id(row)
        text = row["text"]
        if cid not in comments or comments[cid]["text"] != text:
            raise ValueError(f"{task}: comment missing from relation split or text mismatch: {cid}")
        s, e = span_key(row, text, "opinion")
        trimmed = text[s:e].strip()
        if not trimmed:
            raise ValueError(f"{task}: empty span in {cid}")
        ns = s + len(text[s:e]) - len(text[s:e].lstrip())
        ne = e - (len(text[s:e]) - len(text[s:e].rstrip()))
        if (ns, ne) != (s, e):
            audit["label_rows_trimmed"][task] += 1
        key = (cid, ns, ne)
        if row["aspect"] not in ASPECTS:
            raise ValueError(f"{task}: unknown aspect in {cid}: {row['aspect']}")
        if task == "sentiment" and row["sentiment"] not in SENTIMENTS:
            raise ValueError(f"Unknown sentiment in {cid}: {row['sentiment']}")
        value = (row["aspect"], row["sentiment"]) if task == "sentiment" else row["aspect"]
        if key in index:
            if index[key] != value:
                raise ValueError(f"{task}: conflicting labels for {key}")
            audit["duplicate_label_rows"][task] += 1
        index[key] = value
    return index


def unique_comments(rows, task):
    result = {}
    for row in rows:
        cid = comment_id(row)
        if cid in result:
            raise ValueError(f"Duplicate comment_id in {task}: {cid}")
        result[cid] = row
    return result


def relation_indices(rel, entities, opinions, predicted=False):
    e = rel["entity_index" if predicted else "entity"]
    o = rel["opinion_index" if predicted else "opinion"]
    if type(e) is not int or type(o) is not int or not (0 <= e < len(entities) and 0 <= o < len(opinions)):
        raise ValueError(f"Invalid relation index: {rel}")
    return e, o


def audit_data(data_root, split, leakage_policy="strict", report_dir=None):
    """Audit all task splits for ID/text leakage before scoring either model."""
    if leakage_policy not in ("strict", "exclude-eval"):
        raise ValueError(f"Unknown leakage policy: {leakage_policy}")
    data_root = Path(data_root)
    files = {}
    selected = {}
    by_id, by_text = {}, {}
    within = {s: {} for s in SPLITS}
    for task in TASKS:
        for part in SPLITS:
            path = data_root / (f"{part}.jsonl" if task == "entity" else f"{task}/{part}.jsonl")
            rows, sha = read_rows(path)
            files[f"{task}/{part}"] = {"rows": len(rows), "sha256": sha}
            for row in rows:
                cid, text = comment_id(row), row["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Empty/non-string text: {task}/{part}/{cid}")
                previous = by_id.setdefault(cid, (part, text))
                if previous != (part, text):
                    raise ValueError(f"ID leakage or text inconsistency: {cid} ({task}/{part})")
                normalized = normalize_text(text)
                by_text.setdefault(normalized, {}).setdefault(part, {}).setdefault(cid, set()).add(task)
                within[part].setdefault(normalized, set()).add(cid)
            if part == split:
                selected[task] = rows

    # Report every conflict, rather than stopping at the first duplicate.
    # Filtering is evaluation-only; original training artifacts and files remain unchanged.
    conflicts = []
    affected = {part: set() for part in SPLITS}
    for normalized, parts in sorted(by_text.items()):
        if len(parts) < 2:
            continue
        group = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        for part in SPLITS:
            for cid, task_names in sorted(parts.get(part, {}).items()):
                affected[part].add(cid)
                conflicts.append({"group_id": group, "split": part, "comment_id": cid,
                                  "text": by_id[cid][1], "tasks": ", ".join(sorted(task_names))})
    overlap = {
        "policy": leakage_policy,
        "duplicate_groups": len({r["group_id"] for r in conflicts}),
        "affected_comment_counts": {p: len(ids) for p, ids in affected.items()},
        "affected_comment_ids": {p: sorted(ids) for p, ids in affected.items()},
        "selected_split": split,
    }
    if report_dir is not None:
        write_json(report_dir / "split_overlap.json", overlap)
        with (report_dir / "cross_split_duplicates.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["group_id", "split", "comment_id", "text", "tasks"])
            writer.writeheader()
            writer.writerows(conflicts)
        print("Cross-split duplicate report:", report_dir / "cross_split_duplicates.csv")
    if conflicts and leakage_policy == "strict":
        raise ValueError(
            f"Cross-split normalized text leakage: {overlap['duplicate_groups']} groups; "
            f"affected comment counts: {overlap['affected_comment_counts']}. "
            "Inspect cross_split_duplicates.csv. For an evaluation-only filtered subset, "
            "explicitly use --leakage-policy exclude-eval. For a fully clean training experiment, "
            "deduplicate, re-split and retrain all models."
        )

    original_relations = unique_comments(selected["relation"], "relation")
    original_total = len(original_relations)
    leak_ids = affected[split] if leakage_policy == "exclude-eval" else set()
    if leak_ids:
        for task in TASKS:
            selected[task] = [row for row in selected[task] if comment_id(row) not in leak_ids]
    excluded_leak_ids = sorted(set(original_relations) & leak_ids)
    audit = {
        "split": split,
        "data_root": str(data_root.resolve()),
        "source_files": files,
        "split_overlap": overlap,
        "leakage_excluded_comment_ids": excluded_leak_ids,
        "same_split_duplicate_text_groups": {
            s: sum(len(ids) > 1 for ids in groups.values()) for s, groups in within.items()
        },
        "label_rows_trimmed": Counter(),
        "duplicate_label_rows": Counter(),
        "incomplete_comments": [],
        "orphan_labels": [],
    }
    relations = unique_comments(selected["relation"], "relation")
    entities = unique_comments(selected["entity"], "entity")
    opinions = unique_comments(selected["opinion"], "opinion")
    if set(entities) != set(relations) or set(opinions) != set(relations):
        raise ValueError("Entity, opinion and relation comment_id sets differ in selected split. "
                         "Rebuild a common split (including empty annotations).")
    aspects = label_index(selected["aspect"], "aspect", relations, audit)
    sentiments = label_index(selected["sentiment"], "sentiment", relations, audit)
    samples = []
    known_opinion_keys = set()
    for cid, row in relations.items():
        text = row["text"]
        ee = [entity_key(e, text) for e in row["entities"]]
        oo = [span_key(o, text) for o in row["opinions"]]
        if set(ee) != {entity_key(e, text) for e in entities[cid]["entities"]}:
            raise ValueError(f"Entity spans differ between relation and entity splits: {cid}; "
                             f"relation={ee}; entity={entities[cid]['entities']}")
        if set(oo) != {span_key(o, text) for o in opinions[cid]["opinions"]}:
            raise ValueError(f"Opinion spans differ between relation and opinion splits: {cid}; "
                             f"relation={oo}; opinion={opinions[cid]['opinions']}")
        if len(set(ee)) != len(ee) or len(set(oo)) != len(oo):
            raise ValueError(f"Duplicate relation span in {cid}")
        known_opinion_keys.update((cid, *o) for o in oo)
        quad, links = set(), set()
        issues = []
        for rel in row["relations"]:
            ei, oi = relation_indices(rel, ee, oo)
            e, o = ee[ei], oo[oi]
            link = (*e, *o)
            links.add(link)
            key = (cid, *o)
            aspect, sentiment = aspects.get(key), sentiments.get(key)
            if aspect is None or sentiment is None:
                issues.append({"opinion_start": o[0], "opinion_end": o[1],
                               "missing_aspect": aspect is None, "missing_sentiment": sentiment is None})
                continue
            if sentiment[0] != aspect:
                raise ValueError(f"Aspect mismatch between aspect/sentiment label records: {key}")
            quad.add((*link, aspect, sentiment[1]))
        if issues:
            audit["incomplete_comments"].append({"comment_id": cid, "issues": issues,
                                                  "gold_links": len(links)})
            continue
        samples.append({"comment_id": cid, "text": text, "entity": set(ee),
                        "opinion": set(oo), "relation": links, "quadruple": quad})

    for task, index in (("aspect", aspects), ("sentiment", sentiments)):
        for key in sorted(set(index) - known_opinion_keys):
            audit["orphan_labels"].append({"task": task, "comment_id": key[0],
                                            "start": key[1], "end": key[2]})
    # Orphans are inconsistent annotations. Do not score those comments.
    orphan_ids = {r["comment_id"] for r in audit["orphan_labels"]}
    samples = [sample for sample in samples if sample["comment_id"] not in orphan_ids]
    audit["gold_excluded_comment_ids"] = sorted(orphan_ids | {c["comment_id"] for c in audit["incomplete_comments"]})
    audit["excluded_comment_ids"] = sorted(set(audit["gold_excluded_comment_ids"]) | set(excluded_leak_ids))
    audit["total_comments"] = original_total
    audit["scorable_comments"] = len(samples)
    audit["gold_quadruples"] = sum(len(s["quadruple"]) for s in samples)
    audit["comments_without_gold_quadruples"] = sum(not s["quadruple"] for s in samples)
    audit["evaluation_scope"] = "filtered_subset" if audit["excluded_comment_ids"] else "full_split"
    return samples, audit


def predictions(result, text):
    """Build tuples from predicted span indices, not from gold spans or strings."""
    if result["text"] != text:
        raise ValueError("Pipeline changed the input text")
    ee = [entity_key(e, text, predicted=True) for e in result["entities"]]
    oo = [span_key(o, text) for o in result["opinions"]]
    links, quad = set(), set()
    for rel in result["relations"]:
        if rel["relation"] == "NO_RELATION":
            continue
        if rel["relation"] != "HAS_OPINION":
            raise ValueError(f"Unknown predicted relation: {rel}")
        ei, oi = relation_indices(rel, ee, oo, predicted=True)
        link = (*ee[ei], *oo[oi])
        op = result["opinions"][oi]
        if op["aspect"] not in ASPECTS or op["sentiment"] not in SENTIMENTS:
            raise ValueError(f"Unknown predicted label: {op}")
        links.add(link)
        quad.add((*link, op["aspect"], op["sentiment"]))
    return {"entity": set(ee), "opinion": set(oo), "relation": links, "quadruple": quad}


def counts(gold, pred):
    return Counter(tp=len(gold & pred), fp=len(pred - gold), fn=len(gold - pred))


def metrics(c):
    tp, fp, fn = (c[x] for x in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn, "gold": tp + fn, "predicted": tp + fp,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def explain_tuples(items, text):
    return [dict(zip(FIELDS, q), entity=text[q[0]:q[1]], opinion=text[q[3]:q[4]])
            for q in sorted(items)]


def evaluate(samples, predict, out):
    totals = {task: Counter() for task in ("entity", "opinion", "relation", "quadruple")}
    errors, fallback = [], Counter()
    full_matches = 0
    total_inference_seconds = 0.0
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as jf, \
            (out / "errors.csv").open("w", encoding="utf-8-sig", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=["comment_id", "text", "inference_error",
                                                 "tp", "fp", "fn", "missing", "spurious"])
        writer.writeheader()
        for i, sample in enumerate(samples, 1):
            cid, text = sample["comment_id"], sample["text"]
            trace, error = {}, ""
            start = time.perf_counter()
            try:
                result = predict(text)
                pred = predictions(result, text)
                trace = result.get("model_trace", {})
            except Exception as exc:
                # No output from serving = empty prediction, never drop sample.
                error = f"{type(exc).__name__}: {exc}"
                errors.append({"comment_id": cid, "error": error})
                print(f"[INFERENCE ERROR] {cid}: {error}", flush=True)
                pred = {task: set() for task in totals}
            seconds = time.perf_counter() - start
            total_inference_seconds += seconds
            for task in ("entity", "opinion"):
                if trace.get(task, {}).get("fallback_used") is True:
                    fallback[task] += 1
            for task, total in totals.items():
                total.update(counts(sample[task], pred[task]))
            gold, guess = sample["quadruple"], pred["quadruple"]
            if not error and gold == guess:
                full_matches += 1
            c = counts(gold, guess)
            missing = explain_tuples(gold - guess, text)
            spurious = explain_tuples(guess - gold, text)
            jf.write(json.dumps({"comment_id": cid, "text": text,
                                 "gold": explain_tuples(gold, text),
                                 "predicted": explain_tuples(guess, text),
                                 "inference_error": error, "inference_seconds": seconds,
                                 "model_trace": trace}, ensure_ascii=False) + "\n")
            if error or missing or spurious:
                writer.writerow({"comment_id": cid, "text": text, "inference_error": error,
                                 **c, "missing": json.dumps(missing, ensure_ascii=False),
                                 "spurious": json.dumps(spurious, ensure_ascii=False)})
            if i % 25 == 0 or i == len(samples):
                print(f"Processed {i}/{len(samples)} comments", flush=True)
    return {"status": "completed_with_inference_errors" if errors else "completed",
            "comments": len(samples), "inference_errors": errors,
            "exact_comment_match": full_matches / len(samples) if samples else 0.0,
            "mean_inference_ms": total_inference_seconds * 1000 / len(samples) if samples else 0.0,
            "fallback_comments": dict(fallback),
            "metrics": {task: metrics(c) for task, c in totals.items()}}


def load_pipeline(mode):
    # Import heavy dependencies only after data validation. Strict: no rule-based fallback.
    os.environ["ABSA_PIPELINE_MODE"] = mode
    os.environ["ABSA_STRICT_MODELS"] = "1"
    os.environ["ABSA_OPINION_CASCADE"] = "0"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from serving import app as service
    from serving import entity_predictor, opinion_predictor, relation_predictor
    modules = {"entity": entity_predictor, "opinion": opinion_predictor, "relation": relation_predictor}
    if mode == "phobert":
        from serving import aspect_predictor, sentiment_predictor
        modules.update(aspect=aspect_predictor, sentiment=sentiment_predictor)
    model_files = {}
    def register(name, file):
        if not file.is_file():
            raise FileNotFoundError(f"Required V5 model weight: {file}")
        stat = file.stat()
        model_files[name] = {"path": str(file.resolve()), "bytes": stat.st_size,
                             "modified_ns": stat.st_mtime_ns}
    for name, module in modules.items():
        expected = ROOT / "models" / f"{name}_phobert_v5"
        if Path(module.MODEL_DIR).resolve() != expected.resolve():
            raise ValueError(f"{name} serving points to {module.MODEL_DIR}, expected {expected}. "
                             "Synchronize serving model paths to V5.")
        register(name, expected / "model.safetensors")
    if mode == "hybrid":
        for name in ("entity_crf", "opinion_crf", "aspect_svm", "aspect_lightgbm",
                     "sentiment_svm", "sentiment_lightgbm"):
            if name.endswith("_crf"):
                path = ROOT / "models/baselines" / (name + "_v5") / "model.joblib"
            else:
                head, tail = name.split("_", 1)
                path = ROOT / "models/baselines_v5" / f"{head}_tfidf_{tail}" / "model.joblib"
            env = "ABSA_" + name.upper() + "_MODEL"
            if env in os.environ and Path(os.environ[env]).resolve() != path.resolve():
                raise ValueError(f"{env} points to non-V5 model: {os.environ[env]}")
            os.environ[env] = str(path)
            register(name, path)
    pipeline = service.get_pipeline()
    expected_mode = "phobert" if mode == "phobert" else "hybrid_crf_phobert_tfidf"
    if service._pipeline_mode != expected_mode:
        raise RuntimeError(f"Unexpected actual pipeline: {service._pipeline_mode}")
    relation = pipeline.relation_predictor if mode == "phobert" else pipeline.relation
    config = {"actual_mode": service._pipeline_mode, "model_files": model_files,
              "relation_threshold": relation.threshold, "opinion_cascade": False}
    if mode == "hybrid":
        config.update(entity_crf_threshold=pipeline.entity_threshold,
                      opinion_crf_threshold=pipeline.opinion_threshold,
                      aspect_weights=pipeline.aspect_weights,
                      sentiment_weights=pipeline.sentiment_weights,
                      weights_path=str(pipeline.weights_path.resolve()),
                      weights_config=pipeline.weight_config)
    return pipeline, config


def run(args, run_dir):
    samples, audit = audit_data(args.data_root, args.split, args.leakage_policy, run_dir)
    write_json(run_dir / "gold_audit.json", audit)
    print(f"Gold: {audit['scorable_comments']}/{audit['total_comments']} scorable comments; "
          f"{audit['gold_quadruples']} quadruples; "
          f"{len(audit['leakage_excluded_comment_ids'])} overlap exclusions; "
          f"{len(audit['gold_excluded_comment_ids'])} incomplete/orphan comments.")
    if audit["gold_excluded_comment_ids"] and args.gold_policy == "strict":
        raise ValueError("Incomplete linked labels or orphan labels. Inspect gold_audit.json. "
                         "Correct annotations, or deliberately use --gold-policy exclude-comment "
                         "to exclude the same entire comments from both modes.")
    if not samples or not audit["gold_quadruples"]:
        raise ValueError("No scorable comments or gold quadruples")
    if args.check_data_only:
        return 0
    out = run_dir / args.mode
    out.mkdir()
    pipeline, config = load_pipeline(args.mode)
    result = evaluate(samples, pipeline.predict, out)
    result.update(mode=args.mode, split=args.split, gold_policy=args.gold_policy,
                  leakage_policy=args.leakage_policy, config=config,
                  gold_audit=audit, matching="exact entity typed span + opinion span + positive link + aspect + sentiment")
    write_json(out / "metrics.json", result)
    q = result["metrics"]["quadruple"]
    print(f"{args.mode}: Quadruple P={q['precision']:.6f} R={q['recall']:.6f} F1={q['f1']:.6f}")
    print("Saved:", out)
    return int(result["status"] != "completed")


def run_both(args, run_dir):
    # Separate processes release CUDA memory completely between models (4 GB GPU).
    codes = {}
    for mode in ("phobert", "hybrid"):
        cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
               "--mode", mode, "--split", args.split, "--data-root", str(args.data_root.resolve()),
               "--output-root", str(args.output_root.resolve()), "--run-id", args.run_id,
               "--gold-policy", args.gold_policy, "--leakage-policy", args.leakage_policy, "--child"]
        codes[mode] = subprocess.run(cmd, cwd=ROOT).returncode
    reports = {}
    for mode in codes:
        path = run_dir / mode / "metrics.json"
        if path.is_file():
            reports[mode] = json.loads(path.read_text(encoding="utf-8"))
    if len(reports) != 2:
        print(f"Comparison incomplete; process exit codes: {codes}", file=sys.stderr)
        return 1
    a, b = reports["phobert"], reports["hybrid"]
    if a["gold_audit"] != b["gold_audit"]:
        raise ValueError("Data audit differs between modes; refusing comparison")
    valid = not any(codes.values())
    summary = {"status": "completed" if valid else "comparison_has_inference_errors",
               "split": args.split, "gold_policy": args.gold_policy, "leakage_policy": args.leakage_policy,
               "original_comments": a["gold_audit"]["total_comments"],
               "leakage_excluded_comments": len(a["gold_audit"]["leakage_excluded_comment_ids"]),
               "gold_excluded_comments": len(a["gold_audit"]["gold_excluded_comment_ids"]),
               "evaluation_scope": a["gold_audit"]["evaluation_scope"],
               "dataset_cross_split_duplicate_groups": a["gold_audit"]["split_overlap"]["duplicate_groups"],
               "exit_codes": codes,
               "models": {m: {"comments": r["comments"], "quadruple": r["metrics"]["quadruple"],
                              "inference_errors": len(r["inference_errors"]),
                              "mean_inference_ms": r["mean_inference_ms"]}
                          for m, r in reports.items()}}
    write_json(run_dir / "comparison.json", summary)
    with (run_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["mode", "comments", "original_comments", "leakage_excluded_comments",
                  "gold_excluded_comments", "leakage_policy", "evaluation_scope",
                  "dataset_cross_split_duplicate_groups", "tp", "fp", "fn", "gold", "predicted", "precision",
                  "recall", "f1", "inference_errors", "mean_inference_ms"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, row in summary["models"].items():
            writer.writerow({"mode": mode, **row["quadruple"], "comments": row["comments"],
                             "original_comments": summary["original_comments"],
                             "leakage_excluded_comments": summary["leakage_excluded_comments"],
                             "gold_excluded_comments": summary["gold_excluded_comments"],
                             "leakage_policy": summary["leakage_policy"],
                             "evaluation_scope": summary["evaluation_scope"],
                             "dataset_cross_split_duplicate_groups": summary["dataset_cross_split_duplicate_groups"],
                             "inference_errors": row["inference_errors"],
                             "mean_inference_ms": row["mean_inference_ms"]})
    print("Comparison:", run_dir / "comparison.csv")
    return int(not valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["phobert", "hybrid", "both"], default="both")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/repaired_v4")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/analysis/quadruple_v5")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--gold-policy", choices=["strict", "exclude-comment"], default="strict")
    parser.add_argument("--leakage-policy", choices=["strict", "exclude-eval"], default="strict",
                        help="Strict rejects cross-split duplicates; exclude-eval evaluates only selected-split comments whose normalized text does not occur in any other split.")
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("--run-id may contain only letters, numbers, underscore and hyphen")
    run_dir = args.output_root / args.split / args.run_id
    run_dir.mkdir(parents=True, exist_ok=args.child)
    if args.mode == "both" and not args.check_data_only:
        # Audit before spawning; child runs independently verify the same files.
        samples, audit = audit_data(args.data_root, args.split, args.leakage_policy, run_dir)
        write_json(run_dir / "gold_audit.json", audit)
        if audit["gold_excluded_comment_ids"] and args.gold_policy == "strict":
            raise ValueError(f"Incomplete gold; inspect {run_dir / 'gold_audit.json'}")
        if not samples or not audit["gold_quadruples"]:
            raise ValueError("No scorable comments or gold quadruples")
        return run_both(args, run_dir)
    return run(args, run_dir)


if __name__ == "__main__":
    raise SystemExit(main())

