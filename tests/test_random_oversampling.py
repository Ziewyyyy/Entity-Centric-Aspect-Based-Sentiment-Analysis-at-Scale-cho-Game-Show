import json
import tempfile
import unittest
from pathlib import Path

from training.augmentation.oversampling import (
    ASPECTS, TASKS, SPLITS, prepare, read, oversample,
)
from training.baselines.train_aspect_baseline import load_data
from training.augmentation.compare_phobert import compare


def row(cid, text, aspect, sentiment):
    return dict(comment_id=cid, text=text, opinion=text, start=0, end=len(text),
                aspect=aspect, sentiment=sentiment)


def fixture(root):
    # All labels present; two held-out duplicates and a within-train duplicate.
    aspect = [row(f"a{i}", f"aspect {label}", label, "POS")
              for i, label in enumerate(sorted(ASPECTS))]
    aspect += [row(f"general{i}", f"general {i}", "GENERAL", "POS") for i in range(9)]
    sentiment = [row(f"s{i}", f"sentiment {i}", "GENERAL", label)
                 for i, label in enumerate(["POS"] * 9 + ["NEG"] * 2 + ["NEU"])]
    overlap = row("train-leak", "  HELD OUT ", "GENERAL", "POS")
    dup = dict(aspect[0], comment_id="zdup")
    val = row("val1", "held out", "GENERAL", "NEU")
    test = row("test1", "test only", "GENERAL", "NEG")
    for task in TASKS:
        for part in SPLITS:
            data = ([*aspect, dup, overlap] if task == "aspect" else [*sentiment, overlap]) if part == "train" else [val if part == "val" else test]
            if task not in ("aspect", "sentiment"):
                data = [*aspect, *sentiment, dup, overlap] if part == "train" else [val if part == "val" else test]
                data = [{"comment_id": r["comment_id"], "text": r["text"]} for r in data]
            path = root / (f"{part}.jsonl" if task == "entity" else f"{task}/{part}.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")


class RandomOversamplingTest(unittest.TestCase):
    def test_preparation_reproducible_and_heldout_unchanged(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            source = root / "source"
            fixture(source)
            out1, out2 = root / "out1", root / "out2"
            m = prepare(source, out1)
            prepare(source, out2)
            self.assertEqual(m["cleanup"]["heldout_overlap_ids"], ["train-leak"])
            self.assertEqual(m["cleanup"]["within_train_duplicate_ids"], ["zdup"])
            for task in ("aspect", "sentiment"):
                for split in ("val", "test"):
                    original = (source / task / f"{split}.jsonl").read_bytes()
                    for variant in ("control", "oversampled"):
                        self.assertEqual((out1 / variant / task / f"{split}.jsonl").read_bytes(), original)
                orig, rows = read(out1 / "control" / task / "train.jsonl")
                augmented, new = read(out1 / "oversampled" / task / "train.jsonl")
                self.assertEqual(augmented, (out2 / "oversampled" / task / "train.jsonl").read_bytes())
                self.assertGreater(len(new), len(rows))
                self.assertFalse(any(r["comment_id"] == "train-leak" for r in new))
                self.assertTrue(all(r["text"][r["start"]:r["end"]] == r["opinion"] for r in new))
                self.assertEqual(len([r for r in new if "augmentation" in r]), len(new) - len(rows))
                for r in new[len(rows):]:
                    self.assertIn({k: v for k, v in r.items() if k != "augmentation"}, rows)
                for label, before in m["tasks"][task]["before"].items():
                    self.assertLessEqual(m["tasks"][task]["after"][label], before * 3)
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                prepare(source, out1)
            self.assertEqual((source / "sentiment" / "val.jsonl").read_bytes(),
                             (out1 / "control" / "sentiment" / "val.jsonl").read_bytes())

    def test_aspect_loader_accepts_only_explicit_replicas(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            source = root / "source"
            fixture(source)
            out = root / "out"
            prepare(source, out)
            directory = out / "oversampled" / "aspect"
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_data(directory)
            data, _ = load_data(directory, allow_oversampling=True)
            self.assertTrue(any("augmentation" in row for row in data["train"]))
            row = next(r for r in data["train"] if "augmentation" in r)
            row["aspect"] = "GENERAL" if row["aspect"] != "GENERAL" else "VOCAL"
            (directory / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data["train"]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_data(directory, allow_oversampling=True)

    def test_missing_class_refused(self):
        with self.assertRaisesRegex(ValueError, "Missing train classes"):
            oversample([row("one", "one", "GENERAL", "POS")], "sentiment", .35, 3, 42)

    def test_compare_rejects_changed_test_coverage(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            source = root / "source"
            fixture(source)
            out, analysis = root / "out", root / "analysis"
            prepare(source, out)
            _, test = read(out / "control" / "sentiment" / "test.jsonl")
            for variant in ("control", "oversampled"):
                target = analysis / variant / "sentiment"
                target.mkdir(parents=True)
                result = [dict(r, gold_sentiment=r["sentiment"], predicted_sentiment=r["sentiment"])
                          for r in test]
                (target / "test_predictions.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in result), encoding="utf-8")
            self.assertEqual(compare(out, analysis, "sentiment")["oversampled"]["accuracy"], 1.0)
            result[0]["comment_id"] = "changed"
            (analysis / "oversampled/sentiment/test_predictions.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "coverage"):
                compare(out, analysis, "sentiment")


if __name__ == "__main__":
    unittest.main()
