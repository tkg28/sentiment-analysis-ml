import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "model"
LABEL_NAMES = ["ネガティブ", "ニュートラル", "ポジティブ"]
MAX_LENGTH = 128  # 学習のときと同じ長さで切る


def predict(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]  # 3クラスの確率（足すと 1）
    best = int(torch.argmax(probs))
    return LABEL_NAMES[best], float(probs[best])


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()

    texts = sys.argv[1:] or ["このホテルは最高！"]
    for text in texts:
        label, confidence = predict(text, tokenizer, model)
        print(f"{label}\t{confidence:.3f}\t{text}")


if __name__ == "__main__":
    main()
