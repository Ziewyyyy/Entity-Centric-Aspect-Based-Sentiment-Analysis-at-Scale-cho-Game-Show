"""Consume enriched ABSA messages from Kafka and persist idempotently to PostgreSQL and Elasticsearch."""

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import psycopg2
from confluent_kafka import Consumer, KafkaError, KafkaException, TopicPartition
from dotenv import load_dotenv
from elasticsearch import Elasticsearch, exceptions as es_exceptions
from psycopg2.extras import Json


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serving.schemas import EnrichedCommentMessage  # noqa: E402


LOGGER = logging.getLogger("storage-consumer")

ES_INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "schema_version": {"type": "keyword"},
            "comment_id": {"type": "keyword"},
            "video_id": {"type": "keyword"},
            "author": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
            "published_at": {"type": "date"},
            "processed_at": {"type": "date"},
            "window_start": {"type": "date"},
            "window_end": {"type": "date"},
            "raw_text": {"type": "text"},
            "cleaned_text": {"type": "text"},
            "entities": {"type": "object", "enabled": True},
            "opinions": {"type": "object", "enabled": True},
            "relations": {"type": "object", "enabled": True},
            "absa_triplets": {
                "type": "nested",
                "properties": {
                    "record_key": {"type": "keyword"},
                    "entity": {"type": "keyword"},
                    "entity_type": {"type": "keyword"},
                    "aspect": {"type": "keyword"},
                    "opinion_span": {"type": "text"},
                    "sentiment": {"type": "keyword"},
                    "aspect_confidence": {"type": "float"},
                    "sentiment_confidence": {"type": "float"},
                    "relation_confidence": {"type": "float"},
                },
            },
        }
    }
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


def retry_operation(name: str, fn: Callable, max_retries: int = 3, base_delay: float = 0.5):
    """Execute a storage operation with exponential backoff retries."""
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as error:
            last_error = error
            if attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1))
                LOGGER.warning(
                    "RETRY operation=%s attempt=%s/%s delay=%.2fs error=%s",
                    name,
                    attempt,
                    max_retries,
                    delay,
                    error,
                )
                time.sleep(delay)
    raise last_error


def ensure_postgres_schema(conn):
    schema_path = ROOT / "database" / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def ensure_elasticsearch_index(es: Elasticsearch, index_name: str):
    if not es.indices.exists(index=index_name):
        es.indices.create(index=index_name, mappings=ES_INDEX_MAPPING["mappings"])


def upsert_postgres(conn, message: EnrichedCommentMessage, topic: str, partition: int, offset: int):
    """Idempotently upsert enriched comment and ABSA triplets into PostgreSQL."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO enriched_comments (
                comment_id, video_id, author, published_at, raw_text, cleaned_text,
                entities_json, opinions_json, relations_json,
                window_start, window_end, processed_at,
                kafka_topic, kafka_partition, kafka_offset, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s, NOW()
            )
            ON CONFLICT (comment_id) DO UPDATE SET
                video_id = EXCLUDED.video_id,
                author = EXCLUDED.author,
                published_at = EXCLUDED.published_at,
                raw_text = EXCLUDED.raw_text,
                cleaned_text = EXCLUDED.cleaned_text,
                entities_json = EXCLUDED.entities_json,
                opinions_json = EXCLUDED.opinions_json,
                relations_json = EXCLUDED.relations_json,
                window_start = EXCLUDED.window_start,
                window_end = EXCLUDED.window_end,
                processed_at = EXCLUDED.processed_at,
                kafka_topic = EXCLUDED.kafka_topic,
                kafka_partition = EXCLUDED.kafka_partition,
                kafka_offset = EXCLUDED.kafka_offset,
                updated_at = NOW();
            """,
            (
                message.comment_id,
                message.video_id,
                message.author,
                message.published_at,
                message.raw_text,
                message.cleaned_text,
                Json([e.model_dump() for e in message.entities]),
                Json([o.model_dump() for o in message.opinions]),
                Json([r.model_dump() for r in message.relations]),
                message.window_start,
                message.window_end,
                message.processed_at,
                topic,
                partition,
                offset,
            ),
        )

        cur.execute("DELETE FROM absa_aspects WHERE comment_id = %s", (message.comment_id,))
        for triplet in message.absa_triplets:
            cur.execute(
                """
                INSERT INTO absa_aspects (
                    record_key, comment_id, video_id, published_at,
                    entity, entity_type, entity_start, entity_end,
                    aspect, aspect_confidence,
                    opinion_span, opinion_start, opinion_end,
                    sentiment, sentiment_confidence, relation_confidence
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s,
                    %s, %s, %s,
                    %s, %s, %s
                )
                ON CONFLICT (record_key) DO UPDATE SET
                    entity = EXCLUDED.entity,
                    entity_type = EXCLUDED.entity_type,
                    aspect = EXCLUDED.aspect,
                    aspect_confidence = EXCLUDED.aspect_confidence,
                    opinion_span = EXCLUDED.opinion_span,
                    sentiment = EXCLUDED.sentiment,
                    sentiment_confidence = EXCLUDED.sentiment_confidence,
                    relation_confidence = EXCLUDED.relation_confidence;
                """,
                (
                    triplet.record_key,
                    message.comment_id,
                    message.video_id,
                    message.published_at,
                    triplet.entity,
                    triplet.entity_type,
                    triplet.entity_start,
                    triplet.entity_end,
                    triplet.aspect,
                    triplet.aspect_confidence,
                    triplet.opinion_span,
                    triplet.opinion_start,
                    triplet.opinion_end,
                    triplet.sentiment,
                    triplet.sentiment_confidence,
                    triplet.relation_confidence,
                ),
            )
    conn.commit()


def upsert_elasticsearch(es: Elasticsearch, index_name: str, message: EnrichedCommentMessage):
    """Idempotently index enriched comment into Elasticsearch using comment_id as _id."""
    doc = message.model_dump()
    es.index(index=index_name, id=message.comment_id, document=doc)


def count_kafka_topic_messages(bootstrap_servers: str, topic: str) -> int:
    """Sum (high - low) watermark offsets across all partitions of a Kafka topic."""
    probe = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": f"count-probe-{int(time.time())}",
        "enable.auto.commit": False,
    })
    try:
        metadata = probe.list_topics(topic=topic, timeout=10.0)
        topic_meta = metadata.topics.get(topic)
        if not topic_meta or topic_meta.error:
            return 0
        total = 0
        for pid in topic_meta.partitions:
            low, high = probe.get_watermark_offsets(TopicPartition(topic, pid), timeout=5.0)
            total += max(0, high - low)
        return total
    finally:
        probe.close()


def verify_counts(
    bootstrap_servers: str,
    topic: str,
    pg_conn,
    es: Elasticsearch,
    es_index: str,
) -> Dict[str, int]:
    """Compare record counts across Kafka, PostgreSQL, and Elasticsearch."""
    kafka_total = count_kafka_topic_messages(bootstrap_servers, topic)
    with pg_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM enriched_comments;")
        pg_comments = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM absa_aspects;")
        pg_aspects = int(cur.fetchone()[0])

    es.indices.refresh(index=es_index)
    es_comments = int(es.count(index=es_index)["count"])

    report = {
        "kafka_messages": kafka_total,
        "postgres_comments": pg_comments,
        "postgres_aspects": pg_aspects,
        "elasticsearch_comments": es_comments,
    }
    LOGGER.info("RECONCILIATION %s", json.dumps(report))
    return report


def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-servers", default="localhost:19092")
    parser.add_argument("--topic", default="enriched-comment")
    parser.add_argument("--group-id", default="absa-result-group")
    parser.add_argument("--auto-offset-reset", choices=("earliest", "latest"), default="earliest")
    parser.add_argument("--pg-host", default=os.getenv("POSTGRES_HOST", "127.0.0.1"))
    parser.add_argument("--pg-port", type=int, default=int(os.getenv("POSTGRES_PORT", "5435")))
    parser.add_argument("--pg-db", default=os.getenv("POSTGRES_DB", "absa_gameshow"))
    parser.add_argument("--pg-user", default=os.getenv("POSTGRES_USER", "absa"))
    parser.add_argument("--pg-password", default=os.getenv("POSTGRES_PASSWORD", "absa_password"))
    parser.add_argument("--es-url", default=os.getenv("ELASTICSEARCH_URL", "http://127.0.0.1:9200"))
    parser.add_argument("--es-index", default="absa-enriched-comments")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-messages", type=int, default=0)
    parser.add_argument("--idle-timeout", type=float, default=0.0)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--log-file", type=Path, default=ROOT / "logs" / "storage_consumer.log")
    args = parser.parse_args(argv)

    setup_logging(args.log_file)

    pg_conn = psycopg2.connect(
        host=args.pg_host,
        port=args.pg_port,
        dbname=args.pg_db,
        user=args.pg_user,
        password=args.pg_password,
    )
    ensure_postgres_schema(pg_conn)

    es = Elasticsearch(
        args.es_url,
        request_timeout=60,
        max_retries=5,
        retry_on_timeout=True,
    )
    ensure_elasticsearch_index(es, args.es_index)

    if args.verify_only:
        verify_counts(args.bootstrap_servers, args.topic, pg_conn, es, args.es_index)
        pg_conn.close()
        return 0

    running = True

    def handle_stop(signum, _frame):
        nonlocal running
        LOGGER.info("STOP_SIGNAL signal=%s", signum)
        running = False

    signal.signal(signal.SIGINT, handle_stop)
    signal.signal(signal.SIGTERM, handle_stop)

    consumer = Consumer({
        "bootstrap.servers": args.bootstrap_servers,
        "group.id": args.group_id,
        "auto.offset.reset": args.auto_offset_reset,
        "enable.auto.commit": False,
        "session.timeout.ms": 15000,
        "broker.address.family": "v4",
    })
    counts = {"total": 0, "stored": 0, "invalid": 0, "failed": 0}
    last_msg_time = time.monotonic()
    assigned = False

    def on_assign(_consumer, partitions):
        nonlocal last_msg_time, assigned
        assigned = True
        last_msg_time = time.monotonic()
        LOGGER.info("PARTITIONS_ASSIGNED partitions=%s", [(p.topic, p.partition) for p in partitions])

    consumer.subscribe([args.topic], on_assign=on_assign)

    LOGGER.info(
        "START topic=%s group_id=%s pg=%s:%s/%s es=%s index=%s",
        args.topic,
        args.group_id,
        args.pg_host,
        args.pg_port,
        args.pg_db,
        args.es_url,
        args.es_index,
    )

    try:
        while running:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                if assigned and args.idle_timeout > 0 and (time.monotonic() - last_msg_time) >= args.idle_timeout:
                    LOGGER.info("IDLE_TIMEOUT reached seconds=%.1f", args.idle_timeout)
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                LOGGER.error("KAFKA_ERROR error=%s", msg.error())
                continue

            last_msg_time = time.monotonic()
            counts["total"] += 1

            try:
                raw_obj = json.loads(msg.value().decode("utf-8"))
                enriched = EnrichedCommentMessage.model_validate(raw_obj)
            except Exception as error:
                counts["invalid"] += 1
                LOGGER.error(
                    "INVALID_ENRICHED_MSG partition=%s offset=%s error=%s",
                    msg.partition(),
                    msg.offset(),
                    error,
                )
                # Stop before advancing past an invalid record.
                counts["failed"] += 1
                break

            try:
                def write_pg():
                    nonlocal pg_conn
                    try:
                        upsert_postgres(pg_conn, enriched, msg.topic(), msg.partition(), msg.offset())
                    except (psycopg2.InterfaceError, psycopg2.OperationalError):
                        pg_conn.close()
                        pg_conn = psycopg2.connect(
                            host=args.pg_host,
                            port=args.pg_port,
                            dbname=args.pg_db,
                            user=args.pg_user,
                            password=args.pg_password,
                        )
                        upsert_postgres(pg_conn, enriched, msg.topic(), msg.partition(), msg.offset())
                    except psycopg2.Error:
                        pg_conn.rollback()
                        raise

                retry_operation("postgres_upsert", write_pg, max_retries=args.max_retries)
                retry_operation(
                    "elasticsearch_index",
                    lambda: upsert_elasticsearch(es, args.es_index, enriched),
                    max_retries=args.max_retries,
                )
                consumer.commit(message=msg, asynchronous=False)
                counts["stored"] += 1
                LOGGER.info(
                    "STORED comment_id=%r triplets=%s partition=%s offset=%s",
                    enriched.comment_id,
                    len(enriched.absa_triplets),
                    msg.partition(),
                    msg.offset(),
                )
            except Exception as error:
                try:
                    pg_conn.rollback()
                except Exception:
                    pass
                counts["failed"] += 1
                LOGGER.error(
                    "STORAGE_FAILED comment_id=%r partition=%s offset=%s error=%s",
                    enriched.comment_id,
                    msg.partition(),
                    msg.offset(),
                    error,
                )
                break  # Never commit a later offset past this failure.

            if args.max_messages > 0 and counts["total"] >= args.max_messages:
                LOGGER.info("MAX_MESSAGES reached count=%s", counts["total"])
                break
    finally:
        consumer.close()
        verify_counts(args.bootstrap_servers, args.topic, pg_conn, es, args.es_index)
        pg_conn.close()
        LOGGER.info("SUMMARY %s", json.dumps(counts))

    return int(bool(counts["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
