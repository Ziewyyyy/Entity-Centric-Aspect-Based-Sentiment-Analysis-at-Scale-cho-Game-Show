import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from training.baselines.hybrid_features import (
    aspect_inputs, sentiment_input, class_scores, fuse_scores, load_weights,
    sha256, ASPECT_LABELS, SENTIMENT_LABELS, FEATURE_VERSION, SCORE_VERSION,
)
from training.baselines.train_aspect_baseline import make_inputs
from training.baselines.train_sentiment_baseline import build_input
from training.tune_hybrid_weights import select_weights, read_validation
from evaluation.system_benchmark import summarize, fallback_flags, load_comments


class HybridTests(unittest.TestCase):
    def test_preprocessing_exact_and_shared(self):
        row = dict(text="A  hát hay!", start=3, end=10, opinion="hát hay", aspect="VOCAL")
        self.assertEqual(aspect_inputs([row]).iloc[0]["context"], "A   <opinion> hát hay </opinion> !")
        self.assertEqual(sentiment_input(row), "A   OP_START hát hay OP_END ! TARGET_OPINION hát hay ASPECT_VOCAL")
        self.assertIs(make_inputs, aspect_inputs)
        self.assertIs(build_input, sentiment_input)

    def test_class_order_and_selection(self):
        labels = ["NEG", "NEU", "POS"]
        class Fake:
            named_steps = {"classifier": SimpleNamespace(classes_=["POS", "NEG", "NEU"])}
            def predict_proba(self, X):
                return [[.1, .8, .1], [.1, .1, .8], [.8, .1, .1]]
        good = class_scores(Fake(), ["x"] * 3, labels)
        bad = np.roll(good, 1, axis=1)
        best = select_weights(good, bad, labels, labels)
        self.assertEqual(best["val_macro_f1"], 1)
        self.assertTrue(np.array_equal(fuse_scores(good, bad, best["weights"]).argmax(1), [0,1,2]))
        self.assertEqual(len(best["trials"]), 21)

    def test_weights_reject_stale_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            model = base / "m"
            model.write_bytes(b"trained")
            path = base / "weights.json"
            tasks = {t: {"weights": {"svm": .4, "lightgbm": .6}, "labels": labels}
                     for t, labels in (("aspect", ASPECT_LABELS), ("sentiment", SENTIMENT_LABELS))}
            config = dict(selection_split="val", metric="macro_f1",
                          feature_version=FEATURE_VERSION, score_version=SCORE_VERSION,
                          sentiment_aspect_input="predicted_aspect", tasks=tasks,
                          model_sha256={"model": sha256(model)})
            path.write_text(json.dumps(config))
            self.assertEqual(load_weights(path, {"model": model}), config)
            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_weights(path, {"model": model})

    def test_benchmark_summary_and_trace(self):
        rows = [{"latency_ms": v, "entity_fallback": e, "opinion_fallback": o}
                for v,e,o in [(10,True,True),(20,False,True),(30,False,False)]]
        stats = summarize(rows)
        self.assertEqual(stats["mean_ms"], 20)
        self.assertEqual(stats["median_ms"], 20)
        self.assertEqual(stats["p95_ms"], 29)
        self.assertAlmostEqual(stats["p99_ms"], 29.8)
        self.assertEqual(stats["throughput_comments_per_second"], 50)
        self.assertEqual(stats["total_fallback_calls"], 3)
        self.assertEqual(stats["any_fallback_comments"], 2)
        trace = {"model_trace": {"entity": {"fallback_used": True}, "opinion": {"fallback_used": False}}}
        self.assertEqual(fallback_flags(trace, "hybrid"), (True,False))
        self.assertEqual(fallback_flags({}, "phobert"), (False,False))

    def test_raw_text_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.jsonl"
            path.write_text(json.dumps(dict(comment_id="x", text="  A  "))+"\n")
            self.assertEqual(load_comments(path, 0)[0]["text"], "  A  ")


if __name__ == "__main__":
    unittest.main()
