import json
import logging
import os
import sys
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serving.aspect_predictor import AspectPredictor
from serving.entity_predictor import EntityPredictor
from serving.fallback_predictor import FallbackABSAEngine
from serving.opinion_predictor import OpinionPredictor
from serving.relation_predictor import RelationPredictor
from serving.schemas import AnalyzeBatchRequest, AnalyzeRequest, AnalyzeResponse
from serving.sentiment_predictor import SentimentPredictor

LOGGER = logging.getLogger("absa-ai-service")


class SentimentAnalysisPipeline:
    """
    End-to-end Entity-Centric Aspect-Based Sentiment Analysis Pipeline.
    """

    def __init__(self):
        print("Loading Entity Predictor...")
        self.entity_predictor = EntityPredictor()

        print("Loading Opinion Predictor...")
        if os.getenv("ABSA_OPINION_CASCADE", "0") == "1":
            from serving.cascade_opinion_predictor import ConfidenceBasedOpinionCascade
            self.opinion_predictor = ConfidenceBasedOpinionCascade()
        else:
            self.opinion_predictor = OpinionPredictor()

        print("Loading Relation Predictor...")
        self.relation_predictor = RelationPredictor()

        print("Loading Aspect Predictor...")
        self.aspect_predictor = AspectPredictor()

        print("Loading Sentiment Predictor...")
        self.sentiment_predictor = SentimentPredictor()

        print("All models loaded successfully.")

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input comment must be a non-empty string.")
        # Keep full original text; only split when a model rejects its length.
        parts = []
        def analyze(start, end):
            fragment = text[start:end]
            if not fragment.strip():
                return
            try:
                result = self._predict_segment(fragment)
            except ValueError as error:
                message = str(error).lower()
                if not any(key in message for key in (
                    "too long", "lost markers", "maximum allowed",
                )) or end - start <= 1:
                    raise
                middle = len(fragment) // 2
                boundaries = [m.end() for m in re.finditer(r"[.!?;\n]+\s*", fragment)
                              if len(fragment) // 4 <= m.end() <= 3 * len(fragment) // 4]
                if not boundaries:
                    boundaries = [m.end() for m in re.finditer(r"\s+", fragment)
                                  if 0 < m.end() < len(fragment)]
                cut = min(boundaries, key=lambda x: abs(x-middle)) if boundaries else middle
                analyze(start, start + cut)
                analyze(start + cut, end)
                return
            parts.append((start, result))
        analyze(0, len(text))
        merged = {"text": text, "entities": [], "opinions": [], "relations": []}
        for base, result in parts:
            ei, oi = len(merged["entities"]), len(merged["opinions"])
            for entity in result["entities"]:
                entity = dict(entity)
                entity["start"] += base
                entity["end"] += base
                entity["opinions"] = [dict(op, start=op["start"]+base, end=op["end"]+base)
                                      for op in entity["opinions"]]
                merged["entities"].append(entity)
            merged["opinions"].extend(dict(op, start=op["start"]+base, end=op["end"]+base)
                                      for op in result["opinions"])
            merged["relations"].extend(dict(r, entity_index=r["entity_index"]+ei,
                                            opinion_index=r["opinion_index"]+oi)
                                       for r in result["relations"])
        return merged

    def _predict_segment(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input comment must be a non-empty string.")

        # 1. Entity Extraction
        entity_result = self.entity_predictor.predict(text)
        entities = entity_result["entities"]

        # 2. Opinion Extraction
        opinion_result = self.opinion_predictor.predict(text)
        opinions = opinion_result["opinions"]

        # 3. Entity-Opinion Relation Extraction
        relation_result = self.relation_predictor.predict(
            text=text,
            entities=entities,
            opinions=opinions,
        )

        # 4. Aspect and Sentiment Classification
        enriched_opinions = []

        for opinion in opinions:
            aspect_result = self.aspect_predictor.predict(
                text=text,
                opinion=opinion["text"],
                start=opinion["start"],
                end=opinion["end"],
            )

            aspect = aspect_result["aspect"]

            sentiment_result = self.sentiment_predictor.predict(
                text=text,
                opinion=opinion["text"],
                aspect=aspect,
                start=opinion["start"],
                end=opinion["end"],
            )

            enriched_opinions.append({
                **opinion,
                "aspect": aspect,
                "aspect_confidence": aspect_result["confidence"],
                "sentiment": sentiment_result["sentiment"],
                "sentiment_confidence": sentiment_result["confidence"],
            })

        # 5. Group opinions by their linked entities
        entity_results = []

        for entity_index, entity in enumerate(entities):
            linked_opinions = []

            for pair in relation_result["pairs"]:
                if (
                    pair["relation"] == "HAS_OPINION"
                    and pair["entity_index"] == entity_index
                ):
                    opinion_index = pair["opinion_index"]

                    if opinion_index < len(enriched_opinions):
                        opinion_data = enriched_opinions[opinion_index]

                        linked_opinions.append({
                            "text": opinion_data["text"],
                            "start": opinion_data["start"],
                            "end": opinion_data["end"],
                            "aspect": opinion_data["aspect"],
                            "aspect_confidence": opinion_data["aspect_confidence"],
                            "sentiment": opinion_data["sentiment"],
                            "sentiment_confidence": opinion_data["sentiment_confidence"],
                            "relation_confidence": pair["probability"],
                        })

            entity_results.append({
                "entity": entity["text"],
                "entity_type": entity["type"],
                "start": entity["start"],
                "end": entity["end"],
                "opinions": linked_opinions,
            })

        # 6. Return complete result
        return {
            "text": text,
            "entities": entity_results,
            "opinions": enriched_opinions,
            "relations": relation_result["relations"],
        }


_pipeline: Optional[Union[SentimentAnalysisPipeline, FallbackABSAEngine]] = None
_pipeline_mode: str = "uninitialized"
_inference_lock = threading.RLock()


def get_pipeline() -> Union[SentimentAnalysisPipeline, FallbackABSAEngine]:
    global _pipeline, _pipeline_mode
    if _pipeline is None:
        requested_mode = os.getenv("ABSA_PIPELINE_MODE", "hybrid").strip().lower()
        if requested_mode == "hybrid":
            # Hybrid is strict by design: never silently substitute the rule-based engine.
            from serving.hybrid_pipeline import HybridABSAPipeline
            _pipeline = HybridABSAPipeline()
            _pipeline_mode = "hybrid_crf_phobert_tfidf"
        elif requested_mode == "phobert":
            try:
                _pipeline = SentimentAnalysisPipeline()
                _pipeline_mode = "phobert"
            except (FileNotFoundError, OSError) as error:
                if os.getenv("ABSA_STRICT_MODELS", "0") == "1":
                    raise
                LOGGER.warning(
                    "PhoBERT model weights missing (%s); falling back to FallbackABSAEngine",
                    error,
                )
                _pipeline = FallbackABSAEngine()
                _pipeline_mode = "fallback_rule_based"
        else:
            raise ValueError(f"Unknown ABSA_PIPELINE_MODE: {requested_mode}")
    return _pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("ABSA_LAZY_LOAD", "0") != "1":
        get_pipeline()
    yield


app = FastAPI(
    title="ABSA Game Show AI Service",
    version="1.0.0",
    description="Entity-Centric Aspect-Based Sentiment Analysis service for Vietnamese Game Show comments.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": _pipeline is not None,
        "mode": _pipeline_mode,
    }


@app.post("/predict", response_model=AnalyzeResponse)
@app.post("/analyze", response_model=AnalyzeResponse)
def predict_comment(request: AnalyzeRequest):
    try:
        with _inference_lock:
            result = get_pipeline().predict(request.text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return AnalyzeResponse(
        comment_id=request.comment_id,
        video_id=request.video_id,
        **result,
    )


@app.post("/predict/batch")
def predict_batch(request: AnalyzeBatchRequest):
    results = []
    errors = []
    for item in request.items:
        try:
            with _inference_lock:
                result = get_pipeline().predict(item.text)
            results.append(
                AnalyzeResponse(
                    comment_id=item.comment_id,
                    video_id=item.video_id,
                    **result,
                ).model_dump()
            )
        except Exception as error:
            errors.append({
                "comment_id": item.comment_id,
                "video_id": item.video_id,
                "error": str(error),
            })
    return {"results": results, "errors": errors}


def main():
    print("=" * 60)
    print("ENTITY-CENTRIC ASPECT-BASED SENTIMENT ANALYSIS")
    print("=" * 60)

    pipeline = get_pipeline()

    while True:
        print("\nEnter a comment (type 'exit' to quit):")
        text = input("> ").strip()

        if text.lower() in ["exit", "quit"]:
            print("Exiting...")
            break

        if not text:
            print("Please enter a non-empty comment.")
            continue

        try:
            result = pipeline.predict(text)

            print("\nANALYSIS RESULT")
            print("-" * 60)
            print(json.dumps(
                result,
                ensure_ascii=False,
                indent=4,
            ))

        except Exception as error:
            print(f"\nPrediction error: {error}")


if __name__ == "__main__":
    main()

