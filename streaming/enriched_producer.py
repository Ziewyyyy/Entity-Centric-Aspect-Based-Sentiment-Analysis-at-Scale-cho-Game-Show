"""Publish ABSA-enriched comment results to Kafka topic `enriched-comment`."""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import requests
from confluent_kafka import KafkaException, Producer


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serving.schemas import EnrichedCommentMessage, build_enriched_message  # noqa: E402


LOGGER = logging.getLogger("enriched-producer")


class EnrichedCommentProducer:
    """Kafka producer that validates and publishes EnrichedCommentMessage records."""

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "enriched-comment",
        delivery_timeout_ms: int = 60000,
    ):
        self.topic = topic
        self.delivery_timeout_ms = delivery_timeout_ms
        self.stats = {"published": 0, "failed": 0}
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "client.id": "absa-enriched-producer",
                "broker.address.family": "v4",
                "acks": "all",
                "enable.idempotence": True,
                "retries": 10,
                "retry.backoff.ms": 500,
                "delivery.timeout.ms": delivery_timeout_ms,
            },
            logger=LOGGER,
        )

    def _on_delivery(self, error, kafka_message):
        comment_id = (
            kafka_message.key().decode("utf-8", errors="replace")
            if kafka_message.key()
            else None
        )
        if error is not None:
            self.stats["failed"] += 1
            LOGGER.error(
                "ENRICHED_SEND_FAILED comment_id=%r topic=%s error=%s",
                comment_id,
                self.topic,
                error,
            )
        else:
            self.stats["published"] += 1
            LOGGER.info(
                "ENRICHED_SEND_OK comment_id=%r topic=%s partition=%s offset=%s",
                comment_id,
                kafka_message.topic(),
                kafka_message.partition(),
                kafka_message.offset(),
            )

    def publish_message(self, enriched: EnrichedCommentMessage, queue_timeout: float = 10.0):
        """Serialize an EnrichedCommentMessage as UTF-8 JSON and produce to Kafka."""
        key = enriched.comment_id.encode("utf-8")
        value = enriched.model_dump_json().encode("utf-8")
        deadline = time.monotonic() + queue_timeout

        while True:
            try:
                self._producer.produce(
                    self.topic,
                    key=key,
                    value=value,
                    on_delivery=self._on_delivery,
                )
                self._producer.poll(0)
                return
            except BufferError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Enriched producer queue remained full") from None
                self._producer.poll(0.1)

    def publish_from_ai_result(
        self,
        *,
        comment_id: str,
        video_id: str,
        author: Optional[str],
        published_at: str,
        raw_text: Optional[str],
        cleaned_text: str,
        ai_result: Dict,
        processed_at: Optional[str] = None,
        window_start: Optional[str] = None,
        window_end: Optional[str] = None,
    ) -> EnrichedCommentMessage:
        """Build schema-validated EnrichedCommentMessage from AI output and send to Kafka."""
        if not processed_at:
            processed_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        enriched = build_enriched_message(
            comment_id=comment_id,
            video_id=video_id,
            author=author,
            published_at=published_at,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            processed_at=processed_at,
            ai_result=ai_result,
            window_start=window_start,
            window_end=window_end,
        )
        self.publish_message(enriched)
        return enriched

    def publish_confirmed(self, **kwargs):
        before = self.stats.copy()
        enriched = self.publish_from_ai_result(**kwargs)
        pending = self.flush(self.delivery_timeout_ms / 1000 + 5)
        if pending or self.stats["failed"] != before["failed"] or self.stats["published"] != before["published"] + 1:
            raise RuntimeError("Kafka delivery not confirmed")
        return enriched

    def flush(self, timeout_seconds: Optional[float] = None) -> int:
        timeout = timeout_seconds or (self.delivery_timeout_ms / 1000 + 5)
        return self._producer.flush(timeout)


def setup_logging(log_file: Path):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "cleaned" / "streaming_preprocessed.jsonl",
        help="Cleaned JSONL file to analyze via AI Service and publish to enriched-comment",
    )
    parser.add_argument("--ai-url", default="http://127.0.0.1:8001/predict")
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--topic", default="enriched-comment")
    parser.add_argument("--log-file", type=Path, default=ROOT / "logs" / "enriched_producer.log")
    args = parser.parse_args(argv)

    setup_logging(args.log_file)

    if not args.input.is_file():
        LOGGER.error("INPUT_MISSING path=%s", args.input)
        return 1

    producer = EnrichedCommentProducer(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
    )
    session = requests.Session()
    errors = 0

    with args.input.open("r", encoding="utf-8") as source:
        for line_num, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                cleaned_text = record.get("cleaned_text") or record.get("text", "")
                response = session.post(
                    args.ai_url,
                    json={
                        "comment_id": record["comment_id"],
                        "video_id": record["video_id"],
                        "text": cleaned_text,
                    },
                    timeout=30,
                )
                response.raise_for_status()
                ai_result = response.json()
                producer.publish_from_ai_result(
                    comment_id=record["comment_id"],
                    video_id=record["video_id"],
                    author=record.get("author"),
                    published_at=record["published_at"],
                    raw_text=record.get("raw_text"),
                    cleaned_text=cleaned_text,
                    ai_result=ai_result,
                    window_start=record.get("window_start"),
                    window_end=record.get("window_end"),
                )
            except (requests.RequestException, KafkaException, ValueError, KeyError) as error:
                errors += 1
                LOGGER.error("PROCESS_FAILED line=%s error=%s", line_num, error)

    pending = producer.flush()
    LOGGER.info(
        "SUMMARY published=%s failed=%s errors=%s pending=%s",
        producer.stats["published"],
        producer.stats["failed"],
        errors,
        pending,
    )
    return int(bool(errors or producer.stats["failed"] or pending))


if __name__ == "__main__":
    raise SystemExit(main())
