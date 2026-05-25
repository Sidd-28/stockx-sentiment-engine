"""
deep_model.py
-------------
1D CNN with Multi-Head Self-Attention for short financial headline classification.

Architecture:
    Embedding → Conv1D × 2 → Multi-Head Attention → GlobalMaxPool
    → Dense (L2) → Dropout → Dense (softmax)

The attention layer lets the model learn which tokens are globally important
across the full headline, complementing the CNN's local trigram detection.
"""

import numpy as np
import pickle

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout,
    Input, MultiHeadAttention, LayerNormalization, Add, Flatten
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

import re
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

# Label mapping — matches Financial PhraseBank: 0=negative 1=neutral 2=positive
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
NUM_CLASSES = 3

_STOP_WORDS = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    """Same cleaning applied at training time — must match at inference."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = [w for w in text.split() if w not in _STOP_WORDS]
    return " ".join(words)


class DeepSentimentModel:
    """
    1D CNN + Multi-Head Self-Attention sentiment classifier.
    """

    def __init__(self, max_words: int = 15_000, max_len: int = 60):
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        self.max_words = max_words
        self.max_len   = max_len
        self.model     = None

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    def prepare_data(self, texts):
        """Fit tokenizer on training texts, return padded sequences."""
        text_list = list(texts)
        self.tokenizer.fit_on_texts(text_list)
        seqs = self.tokenizer.texts_to_sequences(text_list)
        return pad_sequences(
            seqs, maxlen=self.max_len, padding="post", truncating="post"
        )

    def _encode(self, text: str) -> np.ndarray:
        """Clean + encode a single raw string for inference."""
        cleaned = clean_text(text)
        seq = self.tokenizer.texts_to_sequences([cleaned])
        return pad_sequences(
            seq, maxlen=self.max_len, padding="post", truncating="post"
        )

    # ------------------------------------------------------------------
    # Model architecture — CNN + Multi-Head Attention
    # ------------------------------------------------------------------
    def build_model(self):
        inp  = Input(shape=(self.max_len,), name="input_tokens")
        x    = Embedding(self.max_words, 64, name="embedding")(inp)

        x    = Conv1D(128, kernel_size=3, activation="relu",
                      padding="same", name="conv1")(x)
        x    = Conv1D(64,  kernel_size=3, activation="relu",
                      padding="same", name="conv2")(x)

        attn_out = MultiHeadAttention(
            num_heads=2, key_dim=32, name="multi_head_attention"
        )(x, x)
        x = Add(name="residual_add")([x, attn_out])
        x = LayerNormalization(name="layer_norm")(x)

        x   = GlobalMaxPooling1D(name="global_max_pool")(x)
        x   = Dense(64, activation="relu",
                    kernel_regularizer=l2(1e-4), name="dense_1")(x)
        x   = Dropout(0.4, name="dropout_1")(x)
        out = Dense(NUM_CLASSES, activation="softmax", name="output")(x)

        self.model = Model(inputs=inp, outputs=out, name="CNN_Attention")
        self.model.compile(
            loss="sparse_categorical_crossentropy",
            optimizer="adam",
            metrics=["accuracy"],
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, X, y, epochs: int = 10):
        y = np.array(y, dtype="int32")

        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y)
        weights = compute_class_weight("balanced", classes=classes, y=y)
        class_weight = dict(zip(classes.tolist(), weights.tolist()))
        label_names  = {LABEL_NAMES[k]: round(v, 2) for k, v in class_weight.items()}
        print(f"   Class weights: {label_names}")

        callbacks = [
            EarlyStopping(
                monitor="val_loss", patience=3,
                restore_best_weights=True, verbose=1
            ),
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=2, min_lr=1e-6, verbose=0
            ),
        ]
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=64,
            validation_split=0.15,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, text: str) -> str:
        """Return label name for a single raw string."""
        padded    = self._encode(text)
        probs     = self.model.predict(padded, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        return LABEL_NAMES.get(class_idx, "unknown")

    def predict_proba(self, text: str) -> dict:
        """Return confidence dict for all three classes."""
        padded = self._encode(text)
        probs  = self.model.predict(padded, verbose=0)[0]
        return {LABEL_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)}

    # ------------------------------------------------------------------
    # Persistence  ← FIXED: save/load max_len + max_words so dashboard
    #                loads with the exact same sequence length used at
    #                training time (avoids shape mismatch ValueError)
    # ------------------------------------------------------------------
    def save(self, path: str = "models/cnn_attention_model.keras"):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        tok_path = path.replace(".keras", "_tokenizer.pkl")
        # Save tokenizer AND the two length params together
        with open(tok_path, "wb") as f:
            pickle.dump({
                "tokenizer": self.tokenizer,
                "max_len":   self.max_len,
                "max_words": self.max_words,
            }, f)
        print(f"💾 CNN+Attention model saved → {path}")
        print(f"💾 Tokenizer saved           → {tok_path}")

    def load(self, path: str = "models/cnn_attention_model.keras"):
        from tensorflow.keras.models import load_model
        self.model = load_model(path)
        tok_path   = path.replace(".keras", "_tokenizer.pkl")
        with open(tok_path, "rb") as f:
            data = pickle.load(f)
        # Support old format (plain tokenizer) and new format (dict)
        if isinstance(data, dict):
            self.tokenizer = data["tokenizer"]
            self.max_len   = data["max_len"]
            self.max_words = data["max_words"]
        else:
            self.tokenizer = data   # legacy: just the tokenizer object
        print(f"📦 CNN+Attention model + tokenizer loaded from {path}")
        print(f"   max_len={self.max_len}  max_words={self.max_words}")