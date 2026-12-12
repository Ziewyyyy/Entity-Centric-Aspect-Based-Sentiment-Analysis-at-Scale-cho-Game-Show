"""Spark Structured Streaming job: Kafka raw-comment -> Clean/Dedup/Window -> AI Service -> Enriched Kafka."""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.clean_comments import clean_text, is_valid_cleaned_text  # noqa: E402
from streaming.enriched_producer import EnrichedCommentProducer  # noqa: E402


LOGGER = logging.getLogger("spark-absa-streaming")

RAW_COMMENT_SCHEMA = StructType([
    StructField("comment_id", StringType(), True),
    StructField("video_id", StringType(), True),
    StructField("text", StringType(), True),
    StructField("published_at", StringType(), True),
    StructField("author", StringType(), True),
])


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


def ensure_python_env_for_spark():
    """Ensure Spark workers use the right Python interpreter and Windows Hadoop native libs."""
    python_exe = sys.executable
    os.environ.setdefault("PYSPARK_PYTHON", python_exe)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", python_exe)

    if os.name == "nt":
        win_hadoop = Path("C:/hadoop")
        win_hadoop_bin = win_hadoop / "bin"
        if (win_hadoop_bin / "hadoop.dll").is_file():
            os.environ["HADOOP_HOME"] = str(win_hadoop)
            os.environ["PATH"] = f"{win_hadoop_bin};{os.environ.get('PATH', '')}"


def create_spark_session(app_name: str, kafka_package: str) -> SparkSession:
    ensure_python_env_for_spark()
    builder = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.jars.packages", kafka_package)
        .config("spark.sql.shuffle.partitions", "3")
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
    )
    if os.name == "nt" and Path("C:/hadoop/bin/hadoop.dll").is_file():
        builder = builder.config("spark.driver.extraJavaOptions", "-Djava.library.path=C:/hadoop/bin")
    return builder.getOrCreate()


def load_seen_comment_ids(preprocessed_output: Path) -> set:
    seen = set()
    if not preprocessed_output.is_file():
        return seen
    with preprocessed_output.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("comment_id")
                if cid:
                    seen.add(cid)
            except json.JSONDecodeError:
                continue
    return seen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--raw-topic", default="raw-comment")
    parser.add_argument("--enriched-topic", default="enriched-comment")
    parser.add_argument("--starting-offsets", default="earliest")
    parser.add_argument("--watermark-delay", default="30 days")
    parser.add_argument("--window-duration", default="5 minutes")
    parser.add_argument("--ai-url", default="http://127.0.0.1:8001/predict")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "state" / "spark_checkpoints" / "raw_comment",
    )
    parser.add_argument(
        "--preprocessed-output",
        type=Path,
        default=ROOT / "data" / "cleaned" / "streaming_preprocessed.jsonl",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=ROOT / "logs" / "spark_streaming.log",
    )
    parser.add_argument(
        "--kafka-package",
        default="org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.0",
    )
    parser.add_argument(
        "--available-now",
        action="store_true",
        help="Process all currently available Kafka messages and exit cleanly",
    )
    parser.add_argument(
        "--skip-ai",
        action="store_true",
        help="Only run Spark preprocessing/windowing without calling AI Service",
    )
    args = parser.parse_args(argv)

    setup_logging(args.log_file)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.preprocessed_output.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "SPARK_START raw_topic=%s enriched_topic=%s bootstrap=%s ai_url=%s watermark=%s window=%s",
        args.raw_topic,
        args.enriched_topic,
        args.bootstrap_servers,
        args.ai_url,
        args.watermark_delay,
        args.window_duration,
    )

    spark = create_spark_session("ABSA-GameShow-Streaming", args.kafka_package)
    spark.sparkContext.setLogLevel("WARN")

    clean_text_udf = F.udf(lambda s: clean_text(s) if s is not None else "", StringType())

    raw_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap_servers)
        .option("subscribe", args.raw_topic)
        .option("startingOffsets", args.starting_offsets)
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed_df = (
        raw_df
        .select(
            F.col("key").cast("string").alias("kafka_key"),
            F.col("partition").alias("kafka_partition"),
            F.col("offset").alias("kafka_offset"),
            F.from_json(F.col("value").cast("string"), RAW_COMMENT_SCHEMA).alias("data"),
        )
        .select("kafka_key", "kafka_partition", "kafka_offset", "data.*")
        .filter(
            F.col("comment_id").isNotNull()
            & (F.length(F.trim(F.col("comment_id"))) > 0)
            & F.col("video_id").isNotNull()
            & F.col("text").isNotNull()
            & F.col("published_at").isNotNull()
        )
        .withColumn("comment_id", F.trim(F.col("comment_id")))
        .withColumn("video_id", F.trim(F.col("video_id")))
        .withColumn("raw_text", F.col("text"))
        .withColumn("cleaned_text", clean_text_udf(F.col("text")))
        .filter(F.length(F.trim(F.col("cleaned_text"))) >= 2)
        .withColumn("event_time", F.to_timestamp(F.col("published_at")))
        .filter(F.col("event_time").isNotNull())
        .withColumn("ingestion_time", F.current_timestamp())
        .withWatermark("ingestion_time", args.watermark_delay)
        .dropDuplicatesWithinWatermark(["comment_id"])
        .withColumn("time_window", F.window(F.col("event_time"), args.window_duration))
        .withColumn("window_start", F.date_format(F.col("time_window.start"), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
        .withColumn("window_end", F.date_format(F.col("time_window.end"), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
        .drop("time_window")
    )

    enriched_producer = None if args.skip_ai else EnrichedCommentProducer(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.enriched_topic,
    )
    http_session = requests.Session()
    seen_ids = load_seen_comment_ids(args.preprocessed_output)
    totals = {"batches": 0, "rows": 0, "preprocessed": 0, "ai_ok": 0, "ai_failed": 0, "skipped_dup": 0}

    def process_micro_batch(batch_df, batch_id):
        rows = batch_df.collect()
        if not rows:
            return

        totals["batches"] += 1
        batch_preprocessed = []
        window_counts = {}

        for row in rows:
            totals["rows"] += 1
            cid = row["comment_id"]
            if cid in seen_ids:
                totals["skipped_dup"] += 1
                LOGGER.info("DEDUP_SKIP batch=%s comment_id=%r", batch_id, cid)
                continue

            cleaned = row["cleaned_text"]
            if not is_valid_cleaned_text(cleaned, min_length=2):
                LOGGER.warning("EMPTY_AFTER_CLEAN batch=%s comment_id=%r", batch_id, cid)
                continue

            seen_ids.add(cid)
            processed_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            record = {
                "comment_id": cid,
                "video_id": row["video_id"],
                "author": row["author"],
                "published_at": row["published_at"],
                "raw_text": row["raw_text"],
                "cleaned_text": cleaned,
                "window_start": row["window_start"],
                "window_end": row["window_end"],
                "processed_at": processed_at,
                "kafka_partition": row["kafka_partition"],
                "kafka_offset": row["kafka_offset"],
            }
            batch_preprocessed.append(record)
            w_key = f"{row['video_id']}@{row['window_start']}..{row['window_end']}"
            window_counts[w_key] = window_counts.get(w_key, 0) + 1

        if batch_preprocessed:
            with args.preprocessed_output.open("a", encoding="utf-8") as out_f:
                for rec in batch_preprocessed:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            totals["preprocessed"] += len(batch_preprocessed)

        LOGGER.info(
            "BATCH_PREPROCESSED batch=%s rows=%s new_valid=%s window_counts=%s",
            batch_id,
            len(rows),
            len(batch_preprocessed),
            window_counts,
        )

        if enriched_producer is not None:
            for rec in batch_preprocessed:
                try:
                    resp = http_session.post(
                        args.ai_url,
                        json={
                            "comment_id": rec["comment_id"],
                            "video_id": rec["video_id"],
                            "text": rec["cleaned_text"],
                        },
                        timeout=60,
                    )
                    if not resp.ok:
                        raise RuntimeError(
                            f"AI HTTP {resp.status_code}: {resp.text}"
                        )
                    ai_result = resp.json()
                    enriched_producer.publish_from_ai_result(
                        comment_id=rec["comment_id"],
                        video_id=rec["video_id"],
                        author=rec["author"],
                        published_at=rec["published_at"],
                        raw_text=rec["raw_text"],
                        cleaned_text=rec["cleaned_text"],
                        ai_result=ai_result,
                        processed_at=rec["processed_at"],
                        window_start=rec["window_start"],
                        window_end=rec["window_end"],
                    )
                    totals["ai_ok"] += 1
                    LOGGER.info(
                        "AI_ENRICHED batch=%s comment_id=%r entities=%s opinions=%s",
                        batch_id,
                        rec["comment_id"],
                        len(ai_result.get("entities", [])),
                        len(ai_result.get("opinions", [])),
                    )
                except Exception as error:
                    totals["ai_failed"] += 1
                    LOGGER.error(
                        "AI_OR_PUBLISH_FAILED batch=%s comment_id=%r error=%s",
                        batch_id,
                        rec["comment_id"],
                        error,
                    )
            enriched_producer.flush(30)

    writer = (
        parsed_df.writeStream
        .foreachBatch(process_micro_batch)
        .option("checkpointLocation", str(args.checkpoint_dir))
    )
    if args.available_now:
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime="5 seconds")

    query = writer.start()
    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        LOGGER.info("SPARK_STOPPING requested via KeyboardInterrupt")
        query.stop()
    finally:
        if enriched_producer is not None:
            enriched_producer.flush(30)
        spark.stop()
        LOGGER.info("SPARK_SUMMARY %s", json.dumps(totals))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

