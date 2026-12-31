import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_quadruple import (
    audit_data, counts, evaluate, metrics, predictions,
)


TEXT = "Isaac hát hay, Isaac nhảy đẹp"
E1 = {"text": "Isaac", "start": 0, "end": 5, "type": "ARTIST"}
E2 = {"text": "Isaac", "start": 15, "end": 20, "type": "ARTIST"}
O1 = {"text": "hát hay", "start": 6, "end": 13}
O2 = {"text": "nhảy đẹp", "start": 21, "end": 29}
# Use actual offsets to avoid errors from accented characters.
E2.update(start=TEXT.rindex("Isaac"), end=TEXT.rindex("Isaac") + 5)
O2.update(start=TEXT.index("nhảy đẹp"), end=len(TEXT))
BASE = {"comment_id": "v1", "text": TEXT}
NEG = {"comment_id": "v2", "text": "Đang xem."}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def fixture(root, missing=False, leak=False):
    for split in ("train", "val", "test"):
        rel, entity, opinion, aspect, sentiment = [], [], [], [], []
        if split == "val":
            rel = [
                dict(BASE, entities=[E1, E2], opinions=[O1, O2],
                     relations=[{"entity": 0, "opinion": 0}, {"entity": 1, "opinion": 1},
                                {"entity": 0, "opinion": 1}]),
                dict(NEG, entities=[], opinions=[], relations=[]),
            ]
            entity = [dict(BASE, entities=[E1, E2]), dict(NEG, entities=[])]
            opinion = [dict(BASE, opinions=[O1, O2]), dict(NEG, opinions=[])]
            for op, label in [(O1, "VOCAL"), (O2, "DANCE")]:
                r = dict(BASE, start=op["start"], end=op["end"], opinion=op["text"], aspect=label)
                aspect.append(r)
                if not missing or label == "VOCAL":
                    sentiment.append(dict(r, sentiment="POS"))
        if split == "train" and leak:
            entity = [{"comment_id": "other_id", "text": TEXT.upper(), "entities": []}]
        for p, rows in [(root / f"{split}.jsonl", entity),
                        (root / f"opinion/{split}.jsonl", opinion),
                        (root / f"relation/{split}.jsonl", rel),
                        (root / f"aspect/{split}.jsonl", aspect),
                        (root / f"sentiment/{split}.jsonl", sentiment)]:
            write_rows(p, rows)


def fake_predict(text, wrong=False):
    if text == NEG["text"]:
        return {"text": text, "entities": [], "opinions": [], "relations": []}
    ents = [{"entity": e["text"], "entity_type": e["type"], "start": e["start"], "end": e["end"]}
            for e in (E1, E2)]
    ops = [dict(O1, aspect="VOCAL", sentiment="POS"),
           dict(O2, aspect="DANCE", sentiment="NEG" if wrong else "POS")]
    pairs = [(0, 0), (1, 1), (0, 1)]
    return {"text": text, "entities": ents, "opinions": ops,
            "relations": [{"entity_index": e, "opinion_index": o, "relation": "HAS_OPINION"}
                          for e, o in pairs]}


class QuadrupleTests(unittest.TestCase):
    def test_exact_match_including_multi_entity_and_empty_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            samples, audit = audit_data(root, "val")
            self.assertEqual(audit["gold_quadruples"], 3)
            self.assertEqual(audit["comments_without_gold_quadruples"], 1)
            self.assertEqual(audit["excluded_comment_ids"], [])
            result = evaluate(samples, fake_predict, root)
            self.assertEqual(result["metrics"]["quadruple"]["f1"], 1.0)
            self.assertEqual(result["exact_comment_match"], 1.0)
            self.assertEqual(result["status"], "completed")

    def test_wrong_sentiment_is_fp_and_fn_not_tp(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            samples, _ = audit_data(root, "val")
            predicted = predictions(fake_predict(TEXT, wrong=True), TEXT)
            report = metrics(counts(samples[0]["quadruple"], predicted["quadruple"]))
            self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 2, 2))
            self.assertAlmostEqual(report["f1"], 1 / 3)

    def test_same_entity_text_different_offsets(self):
        output = fake_predict(TEXT)
        output["relations"] = [{"entity_index": 1, "opinion_index": 0, "relation": "HAS_OPINION"}]
        pred = predictions(output, TEXT)["quadruple"]
        self.assertEqual(len(pred), 1)
        self.assertEqual(next(iter(pred))[0], E2["start"])

    def test_incomplete_gold_excludes_whole_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, missing=True)
            samples, audit = audit_data(root, "val")
            self.assertEqual(audit["excluded_comment_ids"], ["v1"])
            self.assertEqual(len(samples), 1)

    def test_leakage_rejected_across_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, leak=True)
            with self.assertRaisesRegex(ValueError, "leakage"):
                audit_data(root, "val", report_dir=root)
            report = json.loads((root / "split_overlap.json").read_text(encoding="utf-8"))
            self.assertEqual(report["duplicate_groups"], 1)
            self.assertEqual(report["affected_comment_ids"]["val"], ["v1"])
            csv = (root / "cross_split_duplicates.csv").read_text(encoding="utf-8-sig")
            self.assertIn("v1", csv)
            self.assertIn("other_id", csv)

    def test_exclude_eval_preserves_clean_gold_and_original_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            # Different ID and case/space variation, from another split/task.
            write_rows(root / "aspect/test.jsonl",
                       [{"comment_id": "test_id", "text": "  ĐANG   XEM.  "}])
            original = (root / "relation/val.jsonl").read_bytes()
            samples, audit = audit_data(root, "val", "exclude-eval", root)
            self.assertEqual([s["comment_id"] for s in samples], ["v1"])
            self.assertEqual(audit["leakage_excluded_comment_ids"], ["v2"])
            self.assertEqual(audit["gold_excluded_comment_ids"], [])
            self.assertEqual(audit["total_comments"], 2)
            self.assertEqual(audit["scorable_comments"], 1)
            self.assertEqual(audit["gold_quadruples"], 3)
            self.assertEqual((root / "relation/val.jsonl").read_bytes(), original)

    def test_exclude_eval_still_rejects_duplicate_ids_across_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            write_rows(root / "train.jsonl", [dict(BASE, entities=[E1, E2])])
            with self.assertRaisesRegex(ValueError, "ID leakage"):
                audit_data(root, "val", "exclude-eval")

    def test_prediction_error_counts_as_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            samples, _ = audit_data(root, "val")
            def error(text):
                if text == TEXT:
                    raise ValueError("too long")
                return fake_predict(text)
            result = evaluate(samples, error, root)
            self.assertEqual(result["metrics"]["quadruple"]["fn"], 3)
            self.assertEqual(result["status"], "completed_with_inference_errors")
            self.assertEqual(len(result["inference_errors"]), 1)

    def test_bad_prediction_offsets_rejected(self):
        result = fake_predict(TEXT)
        result["entities"][0]["end"] = 4
        with self.assertRaisesRegex(ValueError, "Offset/text mismatch"):
            predictions(result, TEXT)


if __name__ == "__main__":
    unittest.main()
