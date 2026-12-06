"""Pydantic schemas for the ABSA AI Service and Enriched Kafka messages."""

import hashlib
from typing import List, Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    comment_id: Optional[str] = None
    video_id: Optional[str] = None
    text: str = Field(..., min_length=1, description="Preprocessed Vietnamese comment text")


class AnalyzeBatchRequest(BaseModel):
    items: List[AnalyzeRequest] = Field(..., min_length=1)


class LinkedOpinion(BaseModel):
    text: str
    start: int
    end: int
    aspect: str
    aspect_confidence: float
    sentiment: str
    sentiment_confidence: float
    relation_confidence: float


class EnrichedEntity(BaseModel):
    entity: str
    entity_type: str
    start: int
    end: int
    opinions: List[LinkedOpinion] = Field(default_factory=list)


class EnrichedOpinion(BaseModel):
    text: str
    start: int
    end: int
    type: Optional[str] = "OPINION"
    aspect: str
    aspect_confidence: float
    sentiment: str
    sentiment_confidence: float


class RelationPair(BaseModel):
    entity_index: int
    opinion_index: int
    entity: str
    entity_type: str
    opinion: str
    relation: str
    probability: float


class AnalyzeResponse(BaseModel):
    comment_id: Optional[str] = None
    video_id: Optional[str] = None
    text: str
    entities: List[EnrichedEntity] = Field(default_factory=list)
    opinions: List[EnrichedOpinion] = Field(default_factory=list)
    relations: List[RelationPair] = Field(default_factory=list)


class AbsaTriplet(BaseModel):
    record_key: str
    entity: str
    entity_type: str
    entity_start: int
    entity_end: int
    aspect: str
    aspect_confidence: float
    opinion_span: str
    opinion_start: int
    opinion_end: int
    sentiment: str
    sentiment_confidence: float
    relation_confidence: float


class EnrichedCommentMessage(BaseModel):
    schema_version: str = "1.0"
    comment_id: str = Field(..., min_length=1)
    video_id: str = Field(..., min_length=1)
    author: Optional[str] = None
    published_at: str = Field(..., min_length=1)
    raw_text: Optional[str] = None
    cleaned_text: str = Field(..., min_length=1)
    processed_at: str = Field(..., min_length=1)
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    entities: List[EnrichedEntity] = Field(default_factory=list)
    opinions: List[EnrichedOpinion] = Field(default_factory=list)
    relations: List[RelationPair] = Field(default_factory=list)
    absa_triplets: List[AbsaTriplet] = Field(default_factory=list)


def build_triplet_record_key(
    comment_id: str,
    entity_start: int,
    entity_end: int,
    opinion_start: int,
    opinion_end: int,
    aspect: str,
) -> str:
    """Create a deterministic idempotency key for a single Entity-Aspect-Opinion-Sentiment record."""
    raw = f"{comment_id}|{entity_start}:{entity_end}|{opinion_start}:{opinion_end}|{aspect}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{comment_id}:{digest}"


def build_enriched_message(
    *,
    comment_id: str,
    video_id: str,
    author: Optional[str],
    published_at: str,
    raw_text: Optional[str],
    cleaned_text: str,
    processed_at: str,
    ai_result: dict,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
) -> EnrichedCommentMessage:
    """Construct and validate an EnrichedCommentMessage from AI Service output."""
    entities = ai_result.get("entities", [])
    opinions = ai_result.get("opinions", [])
    relations = ai_result.get("relations", [])

    triplets: List[AbsaTriplet] = []
    for entity in entities:
        for opinion in entity.get("opinions", []):
            key = build_triplet_record_key(
                comment_id=comment_id,
                entity_start=entity["start"],
                entity_end=entity["end"],
                opinion_start=opinion["start"],
                opinion_end=opinion["end"],
                aspect=opinion["aspect"],
            )
            triplets.append(
                AbsaTriplet(
                    record_key=key,
                    entity=entity["entity"],
                    entity_type=entity["entity_type"],
                    entity_start=entity["start"],
                    entity_end=entity["end"],
                    aspect=opinion["aspect"],
                    aspect_confidence=opinion["aspect_confidence"],
                    opinion_span=opinion["text"],
                    opinion_start=opinion["start"],
                    opinion_end=opinion["end"],
                    sentiment=opinion["sentiment"],
                    sentiment_confidence=opinion["sentiment_confidence"],
                    relation_confidence=opinion["relation_confidence"],
                )
            )

    return EnrichedCommentMessage(
        comment_id=comment_id,
        video_id=video_id,
        author=author,
        published_at=published_at,
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        processed_at=processed_at,
        window_start=window_start,
        window_end=window_end,
        entities=entities,
        opinions=opinions,
        relations=relations,
        absa_triplets=triplets,
    )

