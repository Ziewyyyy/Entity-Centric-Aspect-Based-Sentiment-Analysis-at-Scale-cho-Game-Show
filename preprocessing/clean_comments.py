"""Text cleaning, emoji/invalid-Unicode stripping, and Vietnamese normalization."""

import html
import json
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "raw" / "performance"
OUTPUT_FILE = ROOT / "data" / "cleaned" / "performance_cleaned.jsonl"

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
ELONGATED_CHAR_PATTERN = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+", re.UNICODE)

# Normalize legacy/mixed Vietnamese tone placement to standard modern orthography.
TONE_REPLACEMENTS = (
    ("oà", "òa"),
    ("oá", "óa"),
    ("oả", "ỏa"),
    ("oã", "õa"),
    ("oạ", "ọa"),
    ("Oà", "Òa"),
    ("Oá", "Óa"),
    ("Oả", "Ỏa"),
    ("Oã", "Õa"),
    ("Oạ", "Ọa"),
    ("oè", "òe"),
    ("oé", "óe"),
    ("oẻ", "ỏe"),
    ("oẽ", "õe"),
    ("oẹ", "ọe"),
    ("Oè", "Òe"),
    ("Oé", "Óe"),
    ("Oẻ", "Ỏe"),
    ("Oẽ", "Õe"),
    ("Oẹ", "Ọe"),
    ("uỳ", "ùy"),
    ("uý", "úy"),
    ("uỷ", "ủy"),
    ("uỹ", "ũy"),
    ("uỵ", "ụy"),
    ("Uỳ", "Ùy"),
    ("Uý", "Úy"),
    ("Uỷ", "Ủy"),
    ("Uỹ", "Ũy"),
    ("Uỵ", "Ụy"),
)

PUNCTUATION_MAP = str.maketrans({
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "–": "-",
    "—": "-",
    "…": "...",
    "\u00a0": " ",
})

# Keep common ASCII symbols that PhoBERT BPE handles safely; drop decorative symbols/emojis.
ALLOWED_ASCII_SYMBOLS = set("+-=*/%$@&#~")


def remove_invalid_unicode(text: str) -> str:
    """Strip surrogates, control/format characters, and variation selectors."""
    if not isinstance(text, str):
        return ""

    cleaned_chars = []
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            continue
        if ch in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
            continue
        if 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF or code == 0x20E3:
            continue

        category = unicodedata.category(ch)
        if category in ("Cc", "Cf", "Cs", "Co", "Cn"):
            continue
        cleaned_chars.append(ch)

    return "".join(cleaned_chars)


def remove_emojis(text: str) -> str:
    """Remove emojis, pictographs, and decorative Unicode symbols unsupported by PhoBERT."""
    if not text:
        return ""

    kept = []
    for ch in text:
        code = ord(ch)
        category = unicodedata.category(ch)

        # Strip supplementary-plane emojis/pictographs/regional indicators/skin-tone modifiers.
        if code >= 0x10000 and not category.startswith("L"):
            continue
        # Strip BMP emoji/dingbat/technical/misc symbol blocks.
        if (
            0x2190 <= code <= 0x2BFF
            or 0x3000 <= code <= 0x303F
            or 0xFE00 <= code <= 0xFE0F
        ):
            continue
        if category == "So":
            continue
        if category in ("Sk", "Sm", "Sc") and ch not in ALLOWED_ASCII_SYMBOLS:
            continue

        kept.append(ch)

    return "".join(kept)


def normalize_vietnamese(text: str) -> str:
    """Normalize Unicode NFC, Vietnamese tone placement, punctuation, and elongated characters."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.translate(PUNCTUATION_MAP)

    for old, new in TONE_REPLACEMENTS:
        normalized = normalized.replace(old, new)

    # Collapse elongated repetitions like "hayyyyy" -> "hay" while preserving normal double letters.
    normalized = ELONGATED_CHAR_PATTERN.sub(r"\1", normalized)
    normalized = WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


def clean_text(text: str) -> str:
    """Apply full preprocessing pipeline: HTML unescape, URL/emoji/Unicode removal, VN normalization."""
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = remove_invalid_unicode(cleaned)
    cleaned = remove_emojis(cleaned)
    cleaned = normalize_vietnamese(cleaned)
    return cleaned


def is_valid_cleaned_text(text: str, min_length: int = 2) -> bool:
    """Ensure cleaned comment still contains meaningful alphanumeric content."""
    if not text or len(text) < min_length:
        return False
    return any(ch.isalnum() for ch in text)


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    total = 0
    valid = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:
        for path in sorted(INPUT_DIR.glob("*.jsonl")):
            with open(path, encoding="utf-8", errors="replace") as file:
                for line in file:
                    if not line.strip():
                        continue
                    total += 1

                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    comment_id = item.get("comment_id")
                    if not isinstance(comment_id, str) or not comment_id.strip():
                        continue
                    comment_id = comment_id.strip()

                    if comment_id in seen:
                        continue

                    raw_text = item.get("text", "")
                    text = clean_text(raw_text)
                    if not is_valid_cleaned_text(text, min_length=3):
                        continue

                    seen.add(comment_id)
                    item["comment_id"] = comment_id
                    item["raw_text"] = raw_text
                    item["text"] = text

                    output.write(json.dumps(item, ensure_ascii=False) + "\n")
                    valid += 1

    print(f"Raw comments: {total}")
    print(f"Cleaned comments: {valid}")
    print(f"Removed: {total - valid}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
