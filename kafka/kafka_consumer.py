"""Consume raw YouTube comments from Kafka, validate schema, and commit offsets."""

import argparse
import json
import logging
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

from confluent_kafka import Consumer, KafkaError, KafkaException


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("raw-comment-consumer")

REQUIRED_STRING_FIELDS = ("comment_id", "video_id", "text", "published_at")


def validate_raw_message(raw_bytes):
    """Deserialize UTF-8 JSON bytes and validate required raw-comment fields."""
    if raw_bytes is None:
        raise ValueError("Message payload is empty (None)")

    text_payload = raw_bytes.decode("utf-8")
    payload = json.loads(text_payload)
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    for field in REQUIRED_STRING_FIELDS:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing or invalid required field: {field}")

    published_at = payload["published_at"].strip().replace("Z", "+00:00")
    parsed_dt = datetime.fromisoformat(published_at)
    if parsed_dt.utcoffset() is None:
        raise ValueError("published_at must include timezone info")

    author = payload.get("author")
    if author is not None and not isinstance(author, str):
        raise ValueError("author must be a string or null")

    return {
        "comment_id": payload["comment_id"].strip(),
        "video_id": payload["video_id"].strip(),
        "text": payload["text"],
        "published_at": payload["published_at"].strip(),
        "author": author,
    }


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
    parser.add_argument("--bootstrap-servers", default="localhost:19092")
    parser.add_argument("--topic", default="raw-comment")
    parser.add_argument("--group-id", default="raw-comment-consumer-group")
    parser.add_argument(
        "--auto-offset-reset",
        choices=("earliest", "latest"),
        default="earliest",
    )
    parser.add_argument(
        "--max-messages",
        type=int,
        default=0,
        help="Stop after consuming N messages (0 = run continuously)",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=0.0,
        help="Stop if no new message arrives within N seconds (0 = wait forever)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=ROOT / "logs" / "raw_consumer.log",
    )
    args = parser.parse_args(argv)

    setup_logging(args.log_file)

    running = True

    def handle_stop(signum, _frame):
        nonlocal running
        LOGGER.info("STOP_SIGNAL received signal=%s, shutting down...", signum)
        running = False

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    config = {
        "bootstrap.servers": args.bootstrap_servers,
        "group.id": args.group_id,
        "auto.offset.reset": args.auto_offset_reset,
        "enable.auto.commit": False,
        "session.timeout.ms": 15000,
        "broker.address.family": "v4",
    }

    last_message_at = time.monotonic()
    assigned = False

    def on_assign(_consumer, partitions):
        nonlocal last_message_at, assigned
        assigned = True
        last_message_at = time.monotonic()
        LOGGER.info("PARTITIONS_ASSIGNED partitions=%s", [(p.topic, p.partition, p.offset) for p in partitions])

    try:
        consumer = Consumer(config)
        consumer.subscribe([args.topic], on_assign=on_assign)
    except (KafkaException, ValueError) as error:
        LOGGER.error("CONSUMER_INIT_FAILED error=%s", error)
        return 1

    LOGGER.info(
        "START topic=%s group_id=%s bootstrap=%s auto_offset_reset=%s",
        args.topic,
        args.group_id,
        args.bootstrap_servers,
        args.auto_offset_reset,
    )

    counts = {"total": 0, "valid": 0, "invalid": 0}
    committed_offsets = {}

    try:
        while running:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                if assigned and args.idle_timeout > 0 and (time.monotonic() - last_message_at) >= args.idle_timeout:
                    LOGGER.info("IDLE_TIMEOUT reached seconds=%.1f", args.idle_timeout)
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                LOGGER.error("KAFKA_ERROR error=%s", msg.error())
                continue

            last_message_at = time.monotonic()
            counts["total"] += 1
            key = msg.key().decode("utf-8", errors="replace") if msg.key() else None

            try:
                record = validate_raw_message(msg.value())
                counts["valid"] += 1
                preview = record["text"].replace("\n", " ")[:120]
                LOGGER.info(
                    "VALID_MSG topic=%s partition=%s offset=%s key=%r comment_id=%r video_id=%r author=%r text=%r",
                    msg.topic(),
                    msg.partition(),
                    msg.offset(),
                    key,
                    record["comment_id"],
                    record["video_id"],
                    record["author"],
                    preview,
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                counts["invalid"] += 1
                raw_preview = (msg.value() or b"")[:200]
                LOGGER.error(
                    "INVALID_MSG topic=%s partition=%s offset=%s key=%r error=%s payload=%r",
                    msg.topic(),
                    msg.partition(),
                    msg.offset(),
                    key,
                    error,
                    raw_preview,
                )

            try:
                consumer.commit(message=msg, asynchronous=False)
                committed_offsets[msg.partition()] = msg.offset() + 1
            except KafkaException as error:
                LOGGER.error(
                    "COMMIT_FAILED partition=%s offset=%s error=%s",
                    msg.partition(),
                    msg.offset(),
                    error,
                )

            if args.max_messages > 0 and counts["total"] >= args.max_messages:
                LOGGER.info("MAX_MESSAGES reached count=%s", counts["total"])
                break
    finally:
        consumer.close()
        LOGGER.info(
            "SUMMARY total=%s valid=%s invalid=%s committed_next_offsets=%s",
            counts["total"],
            counts["valid"],
            counts["invalid"],
            committed_offsets,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
