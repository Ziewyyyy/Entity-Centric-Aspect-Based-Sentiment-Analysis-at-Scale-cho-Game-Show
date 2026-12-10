import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "absa_kafka_consumer", ROOT / "kafka" / "kafka_consumer.py"
)
_kafka_consumer_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kafka_consumer_mod)
validate_raw_message = _kafka_consumer_mod.validate_raw_message

from database.storage_consumer import retry_operation
from preprocessing.clean_comments import (
    clean_text,
    is_valid_cleaned_text,
    normalize_vietnamese,
    remove_emojis,
    remove_invalid_unicode,
)
from serving.schemas import build_enriched_message, build_triplet_record_key


class RawConsumerValidationTests(unittest.TestCase):
    def test_valid_raw_message(self):
        payload = (
            b'{"comment_id": " c1 ", "video_id": "v1", '
            b'"text": "RHYDER h\xc3\xa1t hay", '
            b'"published_at": "2026-11-20T08:00:00Z", "author": "User"}'
        )
        parsed = validate_raw_message(payload)
        self.assertEqual(parsed["comment_id"], "c1")
        self.assertEqual(parsed["author"], "User")

    def test_invalid_raw_messages(self):
        cases = [
            b"not-json",
            b'{"comment_id": "c1"}',
            b'{"comment_id": "c1", "video_id": "v1", "text": "ok", "published_at": "2026-11-20T08:00:00"}',
            b'{"comment_id": "c1", "video_id": "v1", "text": "ok", "published_at": "2026-11-20T08:00:00Z", "author": 123}',
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate_raw_message(raw)


class PreprocessingTests(unittest.TestCase):
    def test_removes_emojis_and_invalid_unicode(self):
        dirty = "RHYDER\u200b hát ❤️🔥🎉 rất hayyyy &amp; đỉnh https://youtu.be/abc\ud800"
        cleaned = clean_text(dirty)
        self.assertNotIn("❤️", cleaned)
        self.assertNotIn("🔥", cleaned)
        self.assertNotIn("🎉", cleaned)
        self.assertNotIn("\u200b", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertEqual(cleaned, "RHYDER hát rất hay & đỉnh")

    def test_vietnamese_normalization(self):
        nfd = "Ho\u0300a a\u0302m qua\u0301 tuye\u0323\u0302t vo\u031b\u0300i o\u0300a"
        norm = normalize_vietnamese(nfd)
        self.assertEqual(norm, "Hòa âm quá tuyệt vời òa")

    def test_emoji_only_becomes_invalid(self):
        cleaned = clean_text("❤️❤️🔥🔥🎉🎉")
        self.assertFalse(is_valid_cleaned_text(cleaned))
        self.assertEqual(remove_emojis("abc 🔥 def"), "abc  def")
        self.assertEqual(remove_invalid_unicode("a\u200db\ufeffc"), "abc")


class EnrichedSchemaAndRetryTests(unittest.TestCase):
    def test_build_enriched_message_and_deterministic_key(self):
        ai_result = {
            "text": "RHYDER hát rất hay",
            "entities": [
                {
                    "entity": "RHYDER",
                    "entity_type": "ARTIST",
                    "start": 0,
                    "end": 6,
                    "opinions": [
                        {
                            "text": "hát rất hay",
                            "start": 7,
                            "end": 18,
                            "aspect": "VOCAL",
                            "aspect_confidence": 0.96,
                            "sentiment": "POS",
                            "sentiment_confidence": 0.99,
                            "relation_confidence": 0.95,
                        }
                    ],
                }
            ],
            "opinions": [
                {
                    "text": "hát rất hay",
                    "start": 7,
                    "end": 18,
                    "aspect": "VOCAL",
                    "aspect_confidence": 0.96,
                    "sentiment": "POS",
                    "sentiment_confidence": 0.99,
                }
            ],
            "relations": [],
        }
        msg = build_enriched_message(
            comment_id="cmt-1",
            video_id="vid-1",
            author="Fan",
            published_at="2026-11-20T08:00:00Z",
            raw_text="RHYDER hát rất hay ❤️",
            cleaned_text="RHYDER hát rất hay",
            processed_at="2026-12-06T09:00:00Z",
            ai_result=ai_result,
        )
        self.assertEqual(len(msg.absa_triplets), 1)
        expected_key = build_triplet_record_key("cmt-1", 0, 6, 7, 18, "VOCAL")
        self.assertEqual(msg.absa_triplets[0].record_key, expected_key)
        self.assertEqual(msg.absa_triplets[0].aspect, "VOCAL")
        self.assertEqual(msg.absa_triplets[0].sentiment, "POS")

    def test_retry_operation_recovers_after_transient_error(self):
        op = Mock(side_effect=[RuntimeError("transient"), "ok"])
        result = retry_operation("test_op", op, max_retries=3, base_delay=0.01)
        self.assertEqual(result, "ok")
        self.assertEqual(op.call_count, 2)


if __name__ == "__main__":
    unittest.main()
