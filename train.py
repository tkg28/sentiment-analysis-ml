import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split

MODEL_NAME = "tohoku-nlp/bert-base-japanese"
# 元の重みは古い形式で、いまの PyTorch では読み込めないので、safetensors 版（refs/pr/1）を読む
MODEL_REVISION = "refs/pr/1"
MODEL_SAVE_PATH = "./model"
DATA_PATH = "./data/sentiment_data.csv"
LABEL_NAMES = ["ネガティブ", "ニュートラル", "ポジティブ"]

# ラベルの後ろのタブや途中の見出しの行があるので、ラベルが 0, 1, 2 の行だけを使う
df = pd.read_csv(DATA_PATH, dtype=str).dropna()
df["text"] = df["text"].str.strip()
df["label"] = df["label"].str.strip()
df = df[df["label"].isin(["0", "1", "2"])]
df["label"] = df["label"].astype(int)

# 同じ文が学習用とテスト用の両方に入らないように重複を除き、違うラベルが付いた文も除く
df = df.drop_duplicates(subset=["text", "label"])
df = df[~df["text"].duplicated(keep=False)]

# 学習用 8 割、検証用 1 割（エポックを選ぶ）、テスト用 1 割（最後の評価だけ）
train_df, rest_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
val_df, test_df = train_test_split(rest_df, test_size=0.5, random_state=42, stratify=rest_df["label"])

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(example):
    return tokenizer(example["text"], truncation=True, max_length=128)

train_ds = Dataset.from_pandas(train_df, preserve_index=False).map(tokenize_function)
val_ds = Dataset.from_pandas(val_df, preserve_index=False).map(tokenize_function)
test_ds = Dataset.from_pandas(test_df, preserve_index=False).map(tokenize_function)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1": f1}

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, num_labels=3)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=5,
    learning_rate=5e-6,
    weight_decay=0.4,
    warmup_steps=0.1,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=32,
    load_best_model_at_end=True,
    metric_for_best_model="loss",
    logging_steps=50
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    processing_class=tokenizer
)

trainer.train()
trainer.save_model(MODEL_SAVE_PATH)
tokenizer.save_pretrained(MODEL_SAVE_PATH)

# テスト用で最後に1回だけ評価する
output = trainer.predict(test_ds)
preds = np.argmax(output.predictions, axis=1)
print(classification_report(output.label_ids, preds, target_names=LABEL_NAMES, digits=3))
