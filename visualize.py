import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

# Consistent palette — must match label mapping: 0=negative  1=neutral  2=positive
SENTIMENT_PALETTE = {0: "#e05252", 1: "#5b9bd5", 2: "#52c07a"}
CLASS_NAMES       = ["Negative", "Neutral", "Positive"]   # ← fixed: was ["Negative","Positive","Neutral"]

sns.set_theme(style="whitegrid", font_scale=1.1)


# ---------------------------------------------------------------------------
# 1. Sentiment distribution bar chart
# ---------------------------------------------------------------------------
def plot_sentiment_distribution(df, save_path: str = None):
    counts  = df['sentiment'].value_counts().sort_index()
    labels  = [CLASS_NAMES[i] for i in counts.index]
    colors  = [SENTIMENT_PALETTE[i] for i in counts.index]
    total   = counts.sum()

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor='white', linewidth=1.2, width=0.55)

    # Percentage annotations
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{val:,}\n({pct:.1f}%)",
            ha='center', va='bottom', fontsize=10, color='#333333'
        )

    ax.set_title("Sentiment Distribution", fontsize=14, fontweight='bold', pad=14)
    ax.set_xlabel("Sentiment Class", labelpad=8)
    ax.set_ylabel("Count", labelpad=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 2. Confusion matrix heatmap
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 6))

    # Normalised matrix for colour intensity; raw counts as annotations
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    annot   = np.array([[f"{v}\n({p:.0%})" for v, p in zip(row_v, row_p)]
                        for row_v, row_p in zip(cm, cm_norm)])

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt='',
        cmap='Blues',
        linewidths=0.5,
        linecolor='white',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar_kws={'label': 'Normalised frequency'},
    )

    ax.set_title("Confusion Matrix — CNN + Attention", fontsize=14, fontweight='bold', pad=14)
    ax.set_xlabel("Predicted Label", labelpad=8)
    ax.set_ylabel("True Label", labelpad=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 3. CNN + Attention training history   ← fixed title (was "LSTM Training History")
# ---------------------------------------------------------------------------
def plot_training_history(history, save_path: str = None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric, title, color in zip(
        axes,
        ['accuracy', 'loss'],
        ['Accuracy over Epochs', 'Loss over Epochs'],
        ['#5b9bd5', '#e05252'],
    ):
        ax.plot(history.history[metric],          label='Train',      color=color, linewidth=2)
        ax.plot(history.history[f'val_{metric}'], label='Validation', color=color, linewidth=2,
                linestyle='--', alpha=0.75)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel("Epoch"); ax.set_ylabel(metric.capitalize())
        ax.legend(); ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle("CNN + Attention Training History", fontsize=15, fontweight='bold', y=1.02)  # ← fixed
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 4. Per-class confidence histogram
# ---------------------------------------------------------------------------
def plot_confidence_histogram(probas: np.ndarray, save_path: str = None):
    """probas: shape (n_samples, 3)"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for i, (ax, name) in enumerate(zip(axes, CLASS_NAMES)):
        ax.hist(probas[:, i], bins=30, color=list(SENTIMENT_PALETTE.values())[i],
                edgecolor='white', linewidth=0.6)
        ax.set_title(f"{name} Confidence", fontsize=12, fontweight='bold')
        ax.set_xlabel("Probability"); ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel("Count")
    plt.suptitle("Per-Class Confidence Distribution", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    try:
        df = pd.read_csv("data/processed_data.csv")
        plot_sentiment_distribution(df)
    except FileNotFoundError:
        print("⚠️  processed_data.csv not found. Run main.py first.")
