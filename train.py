import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

MODEL_NAME = "tohoku-nlp/bert-base-japanese"  # 旧名 cl-tohoku/bert-base-japanese
# 元のモデルの重みは古い形式（pytorch_model.bin）だけで、いまの PyTorch は安全のため読み込まない。
# そこで重みだけは、Hugging Face の変換ボットが作った safetensors 版（refs/pr/1）を読む
MODEL_WEIGHTS_REVISION = "refs/pr/1"
LABEL_NAMES = ["ネガティブ", "ニュートラル", "ポジティブ"]  # ラベル 0, 1, 2 の意味
MAX_LENGTH = 128  # これより長い文は 128 トークンで切る。predict.py と API も同じ値を使う
SEED = 42


def load_data(path):
    df = pd.read_csv(path, dtype=str).dropna()
    df["text"] = df["text"].str.strip()
    df["label"] = df["label"].str.strip()  # ラベルの後ろにタブが付いた行がある

    # 途中に混ざった見出しの行（text,label）などを除き、ラベルが 0, 1, 2 の行だけを使う
    df = df[df["label"].isin(["0", "1", "2"]) & (df["text"] != "")]
    df["label"] = df["label"].astype(int)

    # 同じ文が学習用とテスト用の両方に入らないように、重複を除く
    df = df.drop_duplicates(subset=["text", "label"])
    # 同じ文に違うラベルが付いたものは、どちらが正しいか決められないので除く
    df = df[~df["text"].duplicated(keep=False)]
    return df.reset_index(drop=True)


def split_data(df):
    # 学習用 8 割、検証用 1 割、テスト用 1 割。ラベルの割合がどれも同じになるように分ける
    # 検証用はエポックを選ぶのに使い、テスト用は最後の評価にだけ使う
    train_df, rest_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["label"])
    val_df, test_df = train_test_split(rest_df, test_size=0.5, random_state=SEED, stratify=rest_df["label"])
    return train_df, val_df, test_df


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main():
    parser = argparse.ArgumentParser(description="日本語 BERT を3クラスの感情分析に微調整する")
    parser.add_argument("--data", default="data/sentiment_data.csv", help="学習データの CSV（text, label の2列）")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output", default="model", help="学習したモデルを保存するフォルダ")
    args = parser.parse_args()

    df = load_data(args.data)
    train_df, val_df, test_df = split_data(df)
    print(f"使う行: {len(df)}（学習 {len(train_df)}、検証 {len(val_df)}、テスト {len(test_df)}）")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        # ここでは長さをそろえない。Trainer がまとめるときに、その中の一番長い文に合わせる
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    def to_dataset(part):
        return Dataset.from_pandas(part, preserve_index=False).map(tokenize, batched=True)

    train_ds, val_ds, test_ds = to_dataset(train_df), to_dataset(val_df), to_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_WEIGHTS_REVISION, num_labels=len(LABEL_NAMES)
    )

    # 値は、手元に残っている学習済みモデル（v4）の training_args.bin の設定に合わせた
    training_args = TrainingArguments(
        output_dir="results",
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=args.epochs,
        learning_rate=5e-6,
        weight_decay=0.4,
        lr_scheduler_type="linear",
        warmup_steps=0.1,  # 1 より小さい値は「全体の何割で学習率を上げるか」の意味になる
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=32,
        load_best_model_at_end=True,  # 検証用の loss が一番小さいエポックのモデルを残す
        metric_for_best_model="loss",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),  # fp16 は GPU でだけ使える
        seed=SEED,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    trainer.train()

    # 学習にもエポック選びにも使っていないテスト用で、最後に1回だけ評価する
    output = trainer.predict(test_ds)
    preds = np.argmax(output.predictions, axis=1)
    labels = output.label_ids
    print(classification_report(labels, preds, target_names=LABEL_NAMES, digits=3))
    print("混同行列（行が正解、列が予測）")
    print(confusion_matrix(labels, preds))

    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    metrics = {
        "rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "test_accuracy": accuracy_score(labels, preds),
        "test_macro_f1": f1_score(labels, preds, average="macro"),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }
    with open(os.path.join(args.output, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
