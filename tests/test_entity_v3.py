import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)

MODEL_DIR = "models/entity_phobert_v3"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    use_fast=False
)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_DIR
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

id2label = {
    int(k): v
    for k, v in model.config.id2label.items()
}

def predict(text):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    encoded = {
        k: v.to(device)
        for k, v in encoded.items()
    }

    with torch.inference_mode():
        logits = model(**encoded).logits[0]

    predictions = logits.argmax(dim=-1).cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0].cpu().tolist()
    )

    print("\nTEXT:", text)

    for token, label_id in zip(tokens, predictions):
        print(token, "->", id2label[label_id])


tests = [
    "RHYDER trình diễn bài Hào Quang rất hay.",
    "Bài Hào Quang này hay quá trời.",
    "Team LAVIEM biểu diễn rất tốt.",
    "Anh Trai Say Hi rất hấp dẫn.",
    "Quang Hùng MasterD hát rất hay.",
    "Tiết mục Ngáo Ngơ quá xuất sắc."
]

for text in tests:
    predict(text)