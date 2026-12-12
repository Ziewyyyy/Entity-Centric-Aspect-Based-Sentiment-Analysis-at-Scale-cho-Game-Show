"""Smoke-test the Entity PhoBERT V2 predictor using project-relative paths."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serving.entity_predictor import EntityPredictor

SAMPLES = [
    "RHYDER trình diễn bài Hào Quang rất hay.",
    "Team LAVIEM biểu diễn rất ăn ý.",
    "Chương trình Anh Trai Say Hi rất hấp dẫn.",
    "Bài Hào Quang này hay quá trời.",
]

if __name__ == "__main__":
    predictor = EntityPredictor()
    for text in SAMPLES:
        print("\nTEXT:", text)
        print(json.dumps(predictor.predict(text), ensure_ascii=False, indent=2))
