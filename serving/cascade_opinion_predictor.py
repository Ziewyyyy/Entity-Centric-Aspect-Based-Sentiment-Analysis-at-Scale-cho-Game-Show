"""PhoBERT-first opinion cascade; CRF replaces spans on fallback."""
import os
from pathlib import Path

from serving.opinion_predictor import OpinionPredictor

ROOT = Path(__file__).resolve().parents[1]


class ConfidenceBasedOpinionCascade:
    def __init__(self, threshold=None, phobert=None, crf_model=None):
        self.threshold = float(os.getenv("ABSA_OPINION_CASCADE_THRESHOLD", "0.80")
                               if threshold is None else threshold)
        if not 0 <= self.threshold <= 1:
            raise ValueError("Opinion cascade threshold must be in [0, 1]")
        self.phobert = phobert if phobert is not None else OpinionPredictor()
        import joblib
        from training.baselines.train_crf_baseline import tokenize, features
        self.tokenize = tokenize
        self.features = features
        path = Path(os.getenv("ABSA_OPINION_CRF_MODEL",
                              str(ROOT / "models/baselines/opinion_crf/model.joblib")))
        self.crf = crf_model if crf_model is not None else joblib.load(path)

    def predict(self, text):
        result = self.phobert.predict(text, include_confidence=True)
        opinions = result["opinions"]
        minimum = min((o["confidence"] for o in opinions), default=None)
        if minimum is not None and minimum >= self.threshold:
            return {"text": text, "opinions": [
                dict(o, source="phobert") for o in opinions
            ], "cascade": {"selected_model": "phobert", "fallback_used": False,
                           "minimum_span_confidence": minimum}}
        tokens = self.tokenize(text, task="opinion")
        spans = []
        if tokens:
            X = [self.features(tokens, i) for i in range(len(tokens))]
            labels = self.crf.predict_single(X)
            marginals = self.crf.predict_marginals_single(X)
            words = OpinionPredictor.decode_entities(
                text, tokens, labels,
                [float(m.get(label, 0.0)) for m, label in zip(marginals, labels)]
            )
            spans = [dict(o, source="crf_fallback") for o in words]
        return {"text": text, "opinions": spans,
                "cascade": {"selected_model": "crf", "fallback_used": True,
                            "minimum_span_confidence": minimum}}
