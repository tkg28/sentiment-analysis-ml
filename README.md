# Japanese Sentiment Analysis (BERT)

## 概要
日本語レビューの感情分析を行う機械学習モデルです。  
BERT（cl-tohoku/bert-base-japanese）をファインチューニングしています。
（AIを用いた宿泊施設向けアンケートアプリの機能の一つとして使用）

## 技術スタック
- Python
- PyTorch
- Transformers (HuggingFace)
- Datasets

## データ
独自に作成した日本語レビュー文を使用  
（ポジティブ / ニュートラル / ネガティブの3分類）

## 学習方法
BERTを用いてテキスト分類タスクとして学習

## 実行方法

### 学習
```bash
python train.py
