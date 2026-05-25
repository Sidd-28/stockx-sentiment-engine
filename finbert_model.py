"""
finbert_model.py
----------------
Inference wrapper around ProsusAI/finbert — a BERT model pre-trained on
financial text and fine-tuned for 3-class sentiment (positive/negative/neutral).

No training required. The model is downloaded from HuggingFace on first use
and cached locally under ~/.cache/huggingface/.

Install: pip install transformers torch sentencepiece
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# FinBERT maps its output indices to these labels (fixed by the model card)
FINBERT_LABELS = {0: "positive", 1: "negative", 2: "neutral"}


class FinBERTModel:
    """
    Thin wrapper around ProsusAI/finbert for single-headline inference.

    Usage:
        model = FinBERTModel()
        model.load()
        print(model.predict("Company profits surge to record highs"))
        # → 'positive'
        print(model.predict_proba("Company profits surge to record highs"))
        # → {'positive': 0.982, 'negative': 0.003, 'neutral': 0.015}
    """

    MODEL_NAME = "ProsusAI/finbert"

    def __init__(self):
        self.tokenizer = None
        self.model     = None
        self.device    = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self):
        """Download (first time) or load from HuggingFace cache."""
        print(f"📦 Loading FinBERT from HuggingFace ({self.MODEL_NAME})…")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
            self.MODEL_NAME
        )
        self.model.to(self.device)
        self.model.eval()          # disable dropout at inference time
        print(f"✅ FinBERT loaded on {self.device.upper()}")

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------
    def _forward(self, text: str) -> np.ndarray:
        """
        Tokenise → forward pass → softmax probabilities.
        Returns numpy array of shape (3,) — [positive, negative, neutral].
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits          # shape (1, 3)

        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        return probs   # [positive_prob, negative_prob, neutral_prob]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def predict(self, text: str) -> str:
        """Return the highest-confidence label name."""
        probs     = self._forward(text)
        class_idx = int(np.argmax(probs))
        return FINBERT_LABELS[class_idx]

    def predict_proba(self, text: str) -> dict:
        """Return confidence dict for all three classes."""
        probs = self._forward(text)
        return {
            "positive": round(float(probs[0]), 4),
            "negative": round(float(probs[1]), 4),
            "neutral":  round(float(probs[2]), 4),
        }

    def predict_batch(self, texts: list, batch_size: int = 32) -> list:
        """
        Efficient batch inference — returns list of (label, proba_dict) tuples.
        Useful for evaluating FinBERT on the full test set.
        """
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
            for probs in probs_batch:
                label = FINBERT_LABELS[int(np.argmax(probs))]
                proba = {
                    "positive": round(float(probs[0]), 4),
                    "negative": round(float(probs[1]), 4),
                    "neutral":  round(float(probs[2]), 4),
                }
                results.append((label, proba))
        return results
