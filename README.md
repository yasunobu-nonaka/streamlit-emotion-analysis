# 感情分析アプリ

学習済みモデルを使用した多言語対応（日本語・英語）の感情詳細分析アプリケーションです。

## 機能

- **多言語対応**: 日本語・英語の自動検出と分析
- **詳細感情分析**: 6 つの基本感情（喜び、悲しみ、怒り、恐れ、驚き、中立）を分析
- **可視化**: 感情スコアの棒グラフ表示
- **履歴機能**: セッション内での分析履歴を保持

## 使用モデル

- **多言語感情分析**: `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`
- **英語詳細感情**: `j-hartmann/emotion-english-distilroberta-base`
- **日本語詳細感情**: `cl-tohoku/bert-base-japanese-char-v2`

## セットアップ

1. 依存パッケージのインストール:

```bash
pip install -r requirements.txt
```

2. アプリケーションの起動:

```bash
streamlit run app.py
```

## 使用方法

1. テキスト入力エリアに分析したいテキストを入力
2. 「感情分析を実行」ボタンをクリック
3. 分析結果を確認（感情スコア、グラフ、解説）

## 技術スタック

- Streamlit
- Hugging Face Transformers
- PyTorch
- Plotly
- Pandas
