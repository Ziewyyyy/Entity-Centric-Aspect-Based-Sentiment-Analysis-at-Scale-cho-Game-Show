"""Hybrid ABSA serving: CRF-first span extraction with PhoBERT fallback,
PhoBERT relation extraction, and TF-IDF SVM/LightGBM soft voting."""
import os
from pathlib import Path

import joblib
import numpy as np

from training.baselines.train_crf_baseline import tokenize, features
from serving.entity_predictor import EntityPredictor
from serving.opinion_predictor import OpinionPredictor
from serving.relation_predictor import RelationPredictor

ROOT = Path(__file__).resolve().parents[1]
from training.baselines.hybrid_features import (
    ASPECT_LABELS, SENTIMENT_LABELS, aspect_inputs, sentiment_input,
    class_scores, fuse_scores, model_paths, weights_path, load_weights,
)


def _decode_crf(text, tokens, tags, marginals, task):
    spans, active = [], None
    for token, tag, marginal in zip(tokens, tags, marginals):
        prefix, _, entity_type = tag.partition("-")
        confidence = float(marginal.get(tag, 0.0))
        if prefix == "B" or (prefix == "I" and active and active["type"] != entity_type):
            if active:
                active["confidence"] = min(active.pop("_token_confidences"))
                spans.append(active)
            active = {"start": token["start"], "end": token["end"],
                      "type": entity_type, "_token_confidences": [confidence]}
        elif prefix == "I" and active:
            active["end"] = token["end"]
            active["_token_confidences"].append(confidence)
        else:
            if active:
                active["confidence"] = min(active.pop("_token_confidences"))
                spans.append(active)
                active = None
    if active:
        active["confidence"] = min(active.pop("_token_confidences"))
        spans.append(active)
    for item in spans:
        item["text"] = text[item["start"]:item["end"]]
        if task == "opinion":
            item.pop("type", None)
            item["type"] = "OPINION"
        else:
            item["type"] = item["type"]
    return spans


class HybridABSAPipeline:
    def __init__(self):
        self.entity_threshold = float(os.getenv("ABSA_ENTITY_CRF_THRESHOLD", "0.80"))
        self.opinion_threshold = float(os.getenv("ABSA_OPINION_CRF_THRESHOLD", "0.80"))
        if not 0 <= self.entity_threshold <= 1 or not 0 <= self.opinion_threshold <= 1:
            raise ValueError("CRF confidence thresholds must be in [0, 1]")

        entity_crf_path = Path(os.getenv("ABSA_ENTITY_CRF_MODEL", ROOT / "models/baselines/entity_crf_v5/model.joblib"))
        opinion_crf_path = Path(os.getenv("ABSA_OPINION_CRF_MODEL", ROOT / "models/baselines/opinion_crf_v5/model.joblib"))
        paths = model_paths()
        for path in (entity_crf_path, opinion_crf_path, *paths.values()):
            if not path.is_file():
                raise FileNotFoundError(f"Required Hybrid model artifact not found: {path}")
        self.weights_path = weights_path()
        self.weight_config = load_weights(self.weights_path, paths)
        self.aspect_weights = self.weight_config["tasks"]["aspect"]["weights"]
        self.sentiment_weights = self.weight_config["tasks"]["sentiment"]["weights"]

        self.entity_crf = joblib.load(entity_crf_path)
        self.opinion_crf = joblib.load(opinion_crf_path)
        self.entity_phobert = EntityPredictor()
        self.opinion_phobert = OpinionPredictor()
        self.relation = RelationPredictor()
        self.aspect_svm = joblib.load(paths["aspect_svm"])
        self.aspect_lgb = joblib.load(paths["aspect_lightgbm"])
        self.sentiment_svm = joblib.load(paths["sentiment_svm"])
        self.sentiment_lgb = joblib.load(paths["sentiment_lightgbm"])
        print("Hybrid ABSA models loaded: CRF-first / PhoBERT fallback / TF-IDF SVM+LightGBM.")

    def _crf_spans(self, text, task):
        model = self.entity_crf if task == "entity" else self.opinion_crf
        tokens = tokenize(text, task=task)
        if not tokens:
            return [], None
        X = [features(tokens, i) for i in range(len(tokens))]
        tags = model.predict_single(X)
        marginals = model.predict_marginals_single(X)
        spans = _decode_crf(text, tokens, tags, marginals, task)
        min_conf = min((s["confidence"] for s in spans), default=None)
        return spans, min_conf

    def _extract(self, text, task):
        spans, min_conf = self._crf_spans(text, task)
        threshold = self.entity_threshold if task == "entity" else self.opinion_threshold
        fallback = min_conf is None or min_conf < threshold
        if fallback:
            predictor = self.entity_phobert if task == "entity" else self.opinion_phobert
            result = predictor.predict(text, **({"include_confidence": True} if task == "opinion" else {}))
            spans = result["entities"] if task == "entity" else result["opinions"]
            for item in spans:
                item["source"] = "phobert_fallback"
        else:
            for item in spans:
                item["source"] = "crf"
        return spans, {"primary": "crf", "fallback": "phobert" if fallback else None,
                       "fallback_used": fallback, "minimum_span_confidence": min_conf,
                       "threshold": threshold}

    def _aspect(self, text, opinion):
        row = {"text": text, "start": opinion["start"], "end": opinion["end"],
               "opinion": opinion["text"]}
        frame = aspect_inputs([row])
        ps = class_scores(self.aspect_svm, frame, ASPECT_LABELS)[0]
        pl = class_scores(self.aspect_lgb, frame, ASPECT_LABELS)[0]
        probs = fuse_scores(ps, pl, self.aspect_weights)
        idx = int(np.argmax(probs))
        return {"aspect": ASPECT_LABELS[idx], "confidence": float(probs[idx]),
                "scores": {label: float(probs[i]) for i, label in enumerate(ASPECT_LABELS)},
                "model": "tfidf_svm_lightgbm_soft_voting"}

    def _sentiment(self, text, opinion, aspect):
        row = {"text": text, "start": opinion["start"], "end": opinion["end"],
               "opinion": opinion["text"], "aspect": aspect}
        model_input = [sentiment_input(row)]
        ps = class_scores(self.sentiment_svm, model_input, SENTIMENT_LABELS)[0]
        pl = class_scores(self.sentiment_lgb, model_input, SENTIMENT_LABELS)[0]
        probs = fuse_scores(ps, pl, self.sentiment_weights)
        idx = int(np.argmax(probs))
        return {"sentiment": SENTIMENT_LABELS[idx], "confidence": float(probs[idx]),
                "scores": {label: float(probs[i]) for i, label in enumerate(SENTIMENT_LABELS)},
                "model": "tfidf_svm_lightgbm_soft_voting"}

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input comment must be a non-empty string")
        entities, entity_cascade = self._extract(text, "entity")
        opinions, opinion_cascade = self._extract(text, "opinion")

        # Normalize predictor outputs to the relation predictor's schema.
        entities = [{"text": e["text"], "start": e["start"], "end": e["end"], "type": e["type"]}
                    for e in entities]
        opinions = [{"text": o["text"], "start": o["start"], "end": o["end"], "type": "OPINION"}
                    for o in opinions]
        relation_result = self.relation.predict(text=text, entities=entities, opinions=opinions)

        enriched = []
        for opinion in opinions:
            aspect = self._aspect(text, opinion)
            sentiment = self._sentiment(text, opinion, aspect["aspect"])
            enriched.append({**opinion, "aspect": aspect["aspect"],
                             "aspect_confidence": aspect["confidence"],
                             "sentiment": sentiment["sentiment"],
                             "sentiment_confidence": sentiment["confidence"],
                             "aspect_model": aspect["model"],
                             "sentiment_model": sentiment["model"]})

        entity_results = []
        for ei, entity in enumerate(entities):
            linked = []
            for pair in relation_result["pairs"]:
                if pair["relation"] == "HAS_OPINION" and pair["entity_index"] == ei:
                    oi = pair["opinion_index"]
                    if oi < len(enriched):
                        op = enriched[oi]
                        linked.append({"text": op["text"], "start": op["start"], "end": op["end"],
                                       "aspect": op["aspect"], "aspect_confidence": op["aspect_confidence"],
                                       "sentiment": op["sentiment"],
                                       "sentiment_confidence": op["sentiment_confidence"],
                                       "relation_confidence": pair["probability"]})
            entity_results.append({"entity": entity["text"], "entity_type": entity["type"],
                                   "start": entity["start"], "end": entity["end"], "opinions": linked})

        return {"text": text, "entities": entity_results, "opinions": enriched,
                "relations": relation_result["relations"],
                "model_trace": {"entity": entity_cascade, "opinion": opinion_cascade,
                                "aspect": "tfidf_svm_lightgbm_soft_voting",
                                "sentiment": "tfidf_svm_lightgbm_soft_voting"}}


