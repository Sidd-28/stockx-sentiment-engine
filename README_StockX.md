# StockX Sentiment Engine

A **dual-model NLP pipeline** for real-time financial sentiment analysis. Combines a custom deep learning architecture with a pre-trained FinBERT transformer to analyze financial headlines — deployed as the **SentimentX Market Intelligence Terminal** in Streamlit.

---

## 🔍 What It Does

### Model 1 — Custom 1D CNN + Multi-Head Self-Attention
- Built from scratch using TensorFlow/Keras
- **1D CNN layers** capture localized keyword trends in financial text
- **Multi-Head Self-Attention** captures global sentence context
- Achieves **93% validation accuracy** on financial headline classification

### Model 2 — FinBERT Transformer
- Pre-trained on 4.9B financial tokens
- Used as a **secondary validation layer**
- Automatically detects when the two models disagree — flagging ambiguous or uncertain statements

### SentimentX Terminal (Streamlit Dashboard)
- Real-time inference on any financial headline input
- Side-by-side probability bars from both models
- Confusion matrices and per-class metric tracking (Precision, Recall, F1-Score)
- Discrepancy alerts when models disagree

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Custom Model | TensorFlow / Keras |
| Transformer | PyTorch, HuggingFace Transformers (FinBERT) |
| Dashboard | Streamlit, Plotly |
| NLP | Tokenization, Embeddings, Attention |

---

## 🚀 Getting Started

```bash
git clone https://github.com/Sidd-28/stockx-sentiment-engine
cd stockx-sentiment-engine
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure

```
stockx-sentiment-engine/
├── train_cnn.py            # 1D CNN + Attention model training
├── finbert_inference.py    # FinBERT inference wrapper
├── app.py                  # SentimentX Streamlit terminal
├── models/
│   ├── cnn_attention.h5    # Saved CNN model
│   └── finbert/            # FinBERT model files
├── data/
│   └── headlines.csv       # Financial headlines dataset
└── utils/
    └── metrics.py          # Precision, Recall, F1 tracking
```

---

## 📌 Key Features

- **93% validation accuracy** on financial sentiment classification
- **Dual-model architecture** — CNN for speed, FinBERT for depth
- **Discrepancy detection** — flags headlines where models disagree
- **Interactive terminal** — real-time inference with full metric visibility
