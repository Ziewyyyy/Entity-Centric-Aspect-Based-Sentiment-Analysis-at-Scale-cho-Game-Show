"""Dictionary and rule-based ABSA fallback used when PhoBERT model weights are absent."""

import json
import re
from pathlib import Path
from typing import Dict, List

from serving.text_utils import link_opinion_to_entity


ROOT = Path(__file__).resolve().parents[1]
DICTIONARY_PATH = ROOT / "annotation" / "entity_dictionary.json"

ASPECT_RULES = [
    ("VOCAL", re.compile(r"\b(hát|giọng|vocal|rap|ngân|lên nốt|bắt tai|giọng hát|live)\b[^,.;!?]*", re.IGNORECASE)),
    ("DANCE", re.compile(r"\b(nhảy|vũ đạo|dance|đội hình|đồng đều|bước nhảy)\b[^,.;!?]*", re.IGNORECASE)),
    ("VISUAL", re.compile(r"\b(tạo hình|visual|đẹp trai|xinh|trang phục|outfit|nhan sắc|tóc)\b[^,.;!?]*", re.IGNORECASE)),
    ("CONTENT", re.compile(r"\b(lyrics?|lời bài hát|giai điệu|beat|hòa âm|phối khí|ý tưởng|concept)\b[^,.;!?]*", re.IGNORECASE)),
    ("PRODUCTION", re.compile(r"\b(âm thanh|ánh sáng|sân khấu|hiệu ứng|stage|đạo cụ)\b[^,.;!?]*", re.IGNORECASE)),
    ("EDITING", re.compile(r"\b(quay dựng|góc máy|chuyển cảnh|biên tập|cam|edit)\b[^,.;!?]*", re.IGNORECASE)),
    ("INTERACTION", re.compile(r"\b(tương tác|phối hợp|ăn ý|chemistry|hợp rơ)\b[^,.;!?]*", re.IGNORECASE)),
    ("PERFORMANCE", re.compile(r"\b(trình diễn|biểu diễn|diễn|thần thái|bùng nổ|quá cháy|cháy|làm chủ sân khấu)\b[^,.;!?]*", re.IGNORECASE)),
    ("POPULARITY", re.compile(r"\b(vote|bình chọn|trending|viral|nổi bật|nổi hơn|xứng đáng)\b[^,.;!?]*", re.IGNORECASE)),
    ("GENERAL", re.compile(r"\b(hay|đỉnh|tuyệt vời|xuất sắc|quá đã|ổn|bình thường|thất vọng|tiếc|tệ|dở|không như kỳ vọng|không có điểm nào để chê|phí quá)\b[^,.;!?]*", re.IGNORECASE)),
]

POS_PATTERNS = re.compile(
    r"\b(hay|đỉnh|tuyệt|tuyệt vời|xuất sắc|cháy|bùng nổ|ăn ý|tốt|vui|ngầu|xứng đáng|nổi hơn|không có điểm nào để chê|mê|đã|đẹp|xinh|cuốn)\b",
    re.IGNORECASE,
)
NEG_PATTERNS = re.compile(
    r"\b(chưa đều|thiếu|tiếc|bình thường|không như kỳ vọng|tệ|dở|chán|yếu|lệch|sai|hụt|phí quá|chưa ổn|không hay|không chia)\b",
    re.IGNORECASE,
)


class FallbackABSAEngine:
    """Produces schema-compatible ABSA outputs using entity_dictionary.json and Vietnamese rules."""

    def __init__(self, dictionary_path: Path = DICTIONARY_PATH):
        self.patterns = self._load_entity_patterns(dictionary_path)

    @staticmethod
    def _load_entity_patterns(dictionary_path: Path):
        if not dictionary_path.is_file():
            return []

        data = json.loads(dictionary_path.read_text(encoding="utf-8"))
        section_to_type = {
            "artists": "ARTIST",
            "teams": "TEAM",
            "performances": "PERFORMANCE",
            "shows": "SHOW",
        }
        entries = []
        for section, entity_type in section_to_type.items():
            for item in data.get(section, []):
                names = [item.get("canonical_name", ""), *item.get("aliases", [])]
                for alias in names:
                    alias = alias.strip()
                    if len(alias) >= 2:
                        entries.append((alias, entity_type))

        # Match longer aliases first so multi-word names win over substrings.
        entries.sort(key=lambda pair: (-len(pair[0]), pair[0].casefold()))
        compiled = []
        for alias, entity_type in entries:
            regex = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)
            compiled.append((regex, entity_type))
        return compiled

    def _extract_entities(self, text: str) -> List[Dict]:
        matches = []
        occupied = []

        for regex, entity_type in self.patterns:
            for match in regex.finditer(text):
                start, end = match.start(), match.end()
                if any(max(start, s) < min(end, e) for s, e in occupied):
                    continue
                occupied.append((start, end))
                matches.append({
                    "text": text[start:end],
                    "start": start,
                    "end": end,
                    "type": entity_type,
                })

        # Also catch "team <Name>" / "đội <Name>" patterns if not in dictionary.
        for match in re.finditer(r"\b(?:team|đội)\s+[\w]+(?:\s+[\w]+)?", text, re.IGNORECASE):
            start, end = match.start(), match.end()
            if any(max(start, s) < min(end, e) for s, e in occupied):
                continue
            occupied.append((start, end))
            matches.append({
                "text": text[start:end],
                "start": start,
                "end": end,
                "type": "TEAM",
            })

        matches.sort(key=lambda item: item["start"])
        return matches

    @staticmethod
    def _classify_sentiment(span_text: str) -> str:
        has_neg = bool(NEG_PATTERNS.search(span_text))
        has_pos = bool(POS_PATTERNS.search(span_text))
        if has_neg and not has_pos:
            return "NEG"
        if has_pos and not has_neg:
            return "POS"
        if has_neg and has_pos:
            return "NEG"
        return "NEU"

    def _extract_opinions(self, text: str) -> List[Dict]:
        opinions = []
        occupied = []

        for aspect, pattern in ASPECT_RULES:
            for match in pattern.finditer(text):
                start, end = match.start(), match.end()
                span = text[start:end].strip()
                if not span:
                    continue
                end = start + len(span)
                if any(max(start, s) < min(end, e) for s, e in occupied):
                    continue
                occupied.append((start, end))
                sentiment = self._classify_sentiment(span)
                opinions.append({
                    "text": span,
                    "start": start,
                    "end": end,
                    "type": "OPINION",
                    "aspect": aspect,
                    "aspect_confidence": 0.85,
                    "sentiment": sentiment,
                    "sentiment_confidence": 0.85 if sentiment != "NEU" else 0.70,
                })

        opinions.sort(key=lambda item: item["start"])
        return opinions

    def predict(self, text: str) -> Dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input comment must be a non-empty string.")

        entities = self._extract_entities(text)
        opinions = self._extract_opinions(text)

        entity_results = [
            {
                "entity": ent["text"],
                "entity_type": ent["type"],
                "start": ent["start"],
                "end": ent["end"],
                "opinions": [],
            }
            for ent in entities
        ]

        relations = []
        if entities and opinions:
            for op_idx, opinion in enumerate(opinions):
                linked_entity = link_opinion_to_entity(text, opinion, entities)
                ent_idx = entities.index(linked_entity)
                entity_results[ent_idx]["opinions"].append({
                    "text": opinion["text"],
                    "start": opinion["start"],
                    "end": opinion["end"],
                    "aspect": opinion["aspect"],
                    "aspect_confidence": opinion["aspect_confidence"],
                    "sentiment": opinion["sentiment"],
                    "sentiment_confidence": opinion["sentiment_confidence"],
                    "relation_confidence": 0.85,
                })
                relations.append({
                    "entity_index": ent_idx,
                    "opinion_index": op_idx,
                    "entity": linked_entity["text"],
                    "entity_type": linked_entity["type"],
                    "opinion": opinion["text"],
                    "relation": "HAS_OPINION",
                    "probability": 0.85,
                })

        return {
            "text": text,
            "entities": entity_results,
            "opinions": opinions,
            "relations": relations,
        }

