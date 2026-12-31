"""Evaluate End-to-End Quadruple F1 on Gold multi-entity comments.

A comment is multi-entity when its GOLD relation annotation contains >= 2
distinct entity spans. Predictions are filtered by those Gold comment IDs.
No model inference is rerun; existing predictions.jsonl files are reused.
"""
import argparse
import csv
import json
from pathlib import Path

from evaluate_quadruple import audit_data, counts, metrics

FIELDS = (
    "entity_start", "entity_end", "entity_type",
    "opinion_start", "opinion_end", "aspect", "sentiment",
)


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def tuple_from_dict(item):
    missing = [field for field in FIELDS if field not in item]
    if missing:
        raise ValueError(f"Prediction tuple missing fields {missing}: {item}")
    return tuple(item[field] for field in FIELDS)


def load_predictions(path, expected_ids):
    result = {}
    for row in read_jsonl(path):
        cid = str(row["comment_id"])
        if cid in result:
            raise ValueError(f"Duplicate prediction comment_id in {path}: {cid}")
        if cid not in expected_ids:
            continue
        if row.get("inference_error"):
            # The evaluator counts failed inference as an empty prediction.
            predicted = set()
        else:
            predicted = {
                tuple_from_dict(item) for item in row.get("predicted", [])
            }
        result[cid] = predicted

    missing = expected_ids - set(result)
    if missing:
        raise ValueError(
            f"{path} is missing {len(missing)} selected Gold comments; "
            f"examples: {sorted(missing)[:5]}"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/repaired_v4"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("data/analysis/quadruple_v5/test/final-v5-clean"),
    )
    parser.add_argument("--min-entities", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.min_entities < 2:
        parser.error("--min-entities must be >= 2")

    # Rebuild Gold with the same exact annotation and leakage audit as the main evaluator.
    samples, audit = audit_data(
        args.data_root, "test", leakage_policy="strict", report_dir=None
    )
    selected = [
        sample for sample in samples
        if len(sample["entity"]) >= args.min_entities
    ]
    selected_ids = {sample["comment_id"] for sample in selected}

    if not selected:
        raise SystemExit("No Gold comments satisfy the multi-entity criterion.")

    gold_by_id = {sample["comment_id"]: sample["quadruple"] for sample in selected}
    total_gold = sum(len(x) for x in gold_by_id.values())

    output_dir = args.output_dir or (args.run_dir / "multi_entity")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "split": "test",
        "selection_rule": f"Gold entity span count >= {args.min_entities}",
        "gold_audit_scorable_comments": audit["scorable_comments"],
        "multi_entity_comments": len(selected),
        "multi_entity_gold_quadruples": total_gold,
        "models": {},
    }
    per_comment_rows = []

    for mode in ("phobert", "hybrid"):
        pred_path = args.run_dir / mode / "predictions.jsonl"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction artifact: {pred_path}")

        pred_by_id = load_predictions(pred_path, selected_ids)
        total = {"tp": 0, "fp": 0, "fn": 0}
        for sample in selected:
            cid = sample["comment_id"]
            gold = gold_by_id[cid]
            pred = pred_by_id[cid]
            c = counts(gold, pred)
            for key in total:
                total[key] += c[key]

            missing = gold - pred
            spurious = pred - gold
            per_comment_rows.append({
                "mode": mode,
                "comment_id": cid,
                "entity_count_gold": len(sample["entity"]),
                "gold_quadruples": len(gold),
                "predicted_quadruples": len(pred),
                "tp": c["tp"],
                "fp": c["fp"],
                "fn": c["fn"],
                "exact_comment_match": int(not missing and not spurious),
                "missing_quadruples": json.dumps(
                    [dict(zip(FIELDS, q)) for q in sorted(missing)],
                    ensure_ascii=False,
                ),
                "spurious_quadruples": json.dumps(
                    [dict(zip(FIELDS, q)) for q in sorted(spurious)],
                    ensure_ascii=False,
                ),
            })

        result = metrics(total)
        result["comments"] = len(selected)
        result["gold_quadruples"] = total_gold
        result["prediction_file"] = str(pred_path)
        summary["models"][mode] = result

    with (output_dir / "multi_entity_comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = [
            "mode", "comments", "gold_quadruples", "predicted", "tp", "fp",
            "fn", "precision", "recall", "f1",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, result in summary["models"].items():
            writer.writerow({
                "mode": mode,
                **{key: result[key] for key in fields if key != "mode"},
            })

    with (output_dir / "multi_entity_comment_errors.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = list(per_comment_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_comment_rows)

    (output_dir / "multi_entity_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Gold multi-entity comments: {len(selected)}")
    print(f"Gold quadruples: {total_gold}")
    for mode, result in summary["models"].items():
        print(
            f"{mode}: P={result['precision']:.6f} "
            f"R={result['recall']:.6f} F1={result['f1']:.6f} "
            f"(TP={result['tp']}, FP={result['fp']}, FN={result['fn']})"
        )
    print(f"Reports saved to: {output_dir}")


if __name__ == "__main__":
    main()
