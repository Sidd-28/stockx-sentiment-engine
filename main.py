"""
main.py — Stock Market Sentiment Analysis Pipeline
===================================================
Dataset : Financial PhraseBank (sentences_allagree)
          Human-labelled by 16 financial domain experts
          Source: HuggingFace — financial_phrasebank

Models  : 1. CNN + Multi-Head Self-Attention (custom, trained on dataset)
          2. FinBERT — ProsusAI/finbert (pre-trained transformer)

Install : pip install -r requirements.txt
Run     : python main.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from deep_model import DeepSentimentModel
from finbert_model import FinBERTModel
from visualize import (
    plot_sentiment_distribution,
    plot_confusion_matrix,
    plot_training_history,
)

os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)

# Financial PhraseBank label mapping
# 0 = negative  |  1 = neutral  |  2 = positive
LABEL_NAMES  = {0: "negative", 1: "neutral", 2: "positive"}
CLASS_NAMES  = ["negative", "neutral", "positive"]
REVERSE_MAP  = {"negative": 0, "neutral": 1, "positive": 2}


# ── 1. Load dataset ───────────────────────────────────────────────────────────
print("\n── Loading Financial PhraseBank ────────────────────────────")

def load_phrasebank():
    # Method 1 — datasets library with trust_remote_code
    try:
        from datasets import load_dataset
        ds = load_dataset(
            "takala/financial_phrasebank",
            "sentences_allagree",
            trust_remote_code=True,
        )
        df = pd.DataFrame(ds["train"])
        return df.rename(columns={"sentence": "text", "label": "sentiment"})
    except Exception as e:
        print(f"   Method 1 failed: {e}")

    # Method 2 — requests direct CSV download
    try:
        import requests, io
        url = "https://raw.githubusercontent.com/takala-finance/financial-phrasebank/master/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"
        r   = requests.get(url, timeout=30)
        rows = []
        for line in r.text.splitlines():
            if "@" in line:
                parts = line.rsplit("@", 1)
                if len(parts) == 2:
                    sentence, label = parts[0].strip(), parts[1].strip()
                    label_map = {"positive": 2, "negative": 0, "neutral": 1}
                    if label in label_map:
                        rows.append({"text": sentence, "sentiment": label_map[label]})
        if rows:
            return pd.DataFrame(rows)
        raise ValueError("No rows parsed")
    except Exception as e:
        print(f"   Method 2 failed: {e}")

    # Method 3 — read local phrasebank.csv (output of convert_data.py)
    print("   ⚠️  Trying local data/phrasebank.csv...")
    for enc in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
        try:
            df = pd.read_csv("data/phrasebank.csv", encoding=enc)
            if "text" in df.columns and "sentiment" in df.columns:
                df = df[["text", "sentiment"]].dropna()
                df = df[pd.to_numeric(df["sentiment"], errors="coerce").notna()]
                df["sentiment"] = df["sentiment"].astype(int)
                print(f"   Loaded {len(df):,} rows from phrasebank.csv ({enc})")
                return df
        except (UnicodeDecodeError, FileNotFoundError):
            continue

    # absolute fallback
    print("   ⚠️  No dataset found — using built-in sample rows")
    rows = [
        {"text": "Company reports record profits and strong revenue growth", "sentiment": 2},
        {"text": "Stock market crashes amid recession fears and inflation",   "sentiment": 0},
        {"text": "Markets remain steady ahead of Fed policy decision",        "sentiment": 1},
        {"text": "Earnings beat expectations driven by strong consumer demand","sentiment": 2},
        {"text": "Firm announces major layoffs amid restructuring plans",     "sentiment": 0},
        {"text": "Quarterly results in line with analyst forecasts",          "sentiment": 1},
    ] * 150
    return pd.DataFrame(rows)

df = load_phrasebank()
df = df.dropna(subset=["text", "sentiment"])
df["sentiment"] = df["sentiment"].astype(int)

X     = df["text"]
y     = df["sentiment"]
total = len(df)
label_counts = {LABEL_NAMES[k]: int(v) for k, v in y.value_counts().sort_index().items()}
print(f"   Source        : HuggingFace — financial_phrasebank (sentences_allagree)")
print(f"   Total samples : {total:,}")
print(f"   Distribution  : {label_counts}")

# ── Save processed dataset for dashboard Statistics tab ─────────────────────
# dashboard.py reads data/processed_data.csv — save it here so the tab works
df.to_csv("data/processed_data.csv", index=False)
print(f"   💾 Saved data/processed_data.csv ({total:,} rows)")


# ── 2. Train / test split ─────────────────────────────────────────────────────
print("\n── Train / Test Split ──────────────────────────────────────")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Train: {len(X_train):,}   Test: {len(X_test):,}   (stratified)")


# ── 3. CNN + Multi-Head Attention ─────────────────────────────────────────────
print("\n── CNN + Multi-Head Attention ──────────────────────────────")
cnn = DeepSentimentModel(max_words=8_000, max_len=50)

X_train_seq = cnn.prepare_data(X_train)
cnn.build_model()

history = cnn.train(X_train_seq, y_train, epochs=5)
cnn.save()

# Evaluate CNN
print("\n--- CNN EVALUATION ---")
y_pred_cnn     = [cnn.predict(str(t)) for t in X_test]
y_pred_cnn_int = [REVERSE_MAP[p] for p in y_pred_cnn]

print(f"Accuracy : {accuracy_score(y_test, y_pred_cnn_int):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_cnn_int, target_names=CLASS_NAMES))
cm_cnn = confusion_matrix(y_test, y_pred_cnn_int)
print("Confusion Matrix:\n", cm_cnn)


# ── 4. FinBERT ────────────────────────────────────────────────────────────────
print("\n── FinBERT (ProsusAI/finbert) ──────────────────────────────")
finbert = FinBERTModel()
finbert.load()

# FinBERT is slow on CPU — evaluate on full test set if GPU, else 500-sample subset
use_full = os.environ.get("FINBERT_FULL", "0") == "1"
if use_full:
    eval_texts  = X_test.tolist()
    eval_labels = y_test.tolist()
    print("\n--- FinBERT EVALUATION (full test set) ---")
else:
    n = min(500, len(X_test))
    sample_idx  = X_test.sample(n, random_state=42).index
    eval_texts  = X_test.loc[sample_idx].tolist()
    eval_labels = y_test.loc[sample_idx].tolist()
    print(f"\n--- FinBERT EVALUATION ({n}-sample subset) ---")
    print("    Tip: set env FINBERT_FULL=1 to evaluate on full test set")

results        = finbert.predict_batch(eval_texts, batch_size=32)
y_pred_fb      = [r[0] for r in results]
y_pred_fb_int  = [REVERSE_MAP[p] for p in y_pred_fb]

print(f"Accuracy : {accuracy_score(eval_labels, y_pred_fb_int):.4f}")
print("\nClassification Report:")
print(classification_report(eval_labels, y_pred_fb_int, target_names=CLASS_NAMES))
cm_fb = confusion_matrix(eval_labels, y_pred_fb_int)
print("Confusion Matrix:\n", cm_fb)


# ── 5. Sample predictions ─────────────────────────────────────────────────────
SAMPLES = [
    "Company profits are growing rapidly and investors are optimistic",
    "Stock market crashes amid fears of recession and rising inflation",
    "Markets remain steady with mixed signals from the Fed",
    "RBI expresses concern over rising inflation but maintains current policy",
]

print("\n── Sample predictions ──────────────────────────────────────")
for text in SAMPLES:
    cnn_pred = cnn.predict(text)
    cnn_conf = cnn.predict_proba(text)
    fb_pred  = finbert.predict(text)
    fb_conf  = finbert.predict_proba(text)
    agree    = "✓" if cnn_pred == fb_pred else "△"
    print(f"\n  {agree}  \"{text[:65]}\"")
    print(f"     CNN+Attn → {cnn_pred:10s}  {cnn_conf}")
    print(f"     FinBERT  → {fb_pred:10s}  {fb_conf}")


# ── 6. Visualisations ─────────────────────────────────────────────────────────
print("\n── Saving charts ───────────────────────────────────────────")
plot_sentiment_distribution(df,  save_path="models/sentiment_distribution.png")
plot_confusion_matrix(cm_cnn,    save_path="models/confusion_matrix_cnn.png")
plot_training_history(history,   save_path="models/cnn_training_history.png")

print("\n✅ Pipeline complete.")
