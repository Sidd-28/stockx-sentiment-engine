import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="SentimentX", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0a0e1a; color: #e2e8f0; }
section[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #1e2d3d; }
div[data-testid="metric-container"] {
    background: #0d1117; border: 1px solid #1e2d3d; border-radius: 8px; padding: 16px;
}
div[data-testid="metric-container"] label {
    color: #64748b !important; font-size: 11px !important;
    text-transform: uppercase; letter-spacing: .06em;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #f1f5f9 !important; font-size: 24px !important;
    font-weight: 700 !important; font-family: 'JetBrains Mono' !important;
}
.stTextInput input {
    background: #0d1117 !important; border: 1px solid #1e2d3d !important;
    border-radius: 6px !important; color: #e2e8f0 !important;
}
.stButton button {
    background: #0ea5e9 !important; color: #fff !important;
    border: none !important; border-radius: 6px !important; font-weight: 600 !important;
}
hr { border-color: #1e2d3d !important; }
h3 { color: #f1f5f9 !important; }
</style>
""", unsafe_allow_html=True)

BG, CARD, BOR = "#0a0e1a", "#0d1117", "#1e2d3d"
POS, NEG, NEU, ACC = "#22c55e", "#ef4444", "#94a3b8", "#38bdf8"
AMBER = "#f59e0b"
NONE  = "rgba(0,0,0,0)"

def base_layout(height=300, **extra):
    return dict(
        paper_bgcolor=BG, plot_bgcolor=CARD,
        font=dict(color="#94a3b8", size=11, family="Inter"),
        margin=dict(l=45, r=20, t=35, b=35),
        height=height, **extra
    )


@st.cache_resource(show_spinner=False)
def load_models():
    try:
        from deep_model import DeepSentimentModel
        from finbert_model import FinBERTModel
        cnn = DeepSentimentModel(); cnn.load()
        fb  = FinBERTModel();       fb.load()
        return cnn, fb, True
    except Exception as e:
        return None, None, str(e)

@st.cache_data(show_spinner=False)
def load_data():
    try:
        df = pd.read_csv("data/processed_data.csv")
        # Label mapping: 0=Negative  1=Neutral  2=Positive  ← fixed (was 1=Positive, 2=Neutral)
        df["label"] = df["sentiment"].map({0: "Negative", 1: "Neutral", 2: "Positive"})
        return df
    except:
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 SentimentX")
    st.caption("Market Intelligence Terminal")
    st.divider()
    page = st.radio("", ["Statistics", "Live Analyser"], label_visibility="collapsed")
    st.divider()
    cnn, fb, status = load_models()
    st.markdown("🟢 CNN + Attention" if cnn else "🔴 CNN — not loaded")
    st.markdown("🟢 FinBERT"         if fb  else "🔴 FinBERT — not loaded")
    if status is not True:
        st.caption("Run `python main.py` first")
    st.divider()
    st.markdown(
        '<div style="font-size:10px;color:#475569;font-family:JetBrains Mono;">'
        'CNN: 1D Conv + Multi-Head Attention<br>'
        'FinBERT: ProsusAI/finbert (Transformer)'
        '</div>', unsafe_allow_html=True
    )


def pill(label):
    c = POS if label=="positive" else NEG if label=="negative" else NEU
    return (f'<span style="background:{c}22;color:{c};border:1px solid {c}44;'
            f'border-radius:20px;padding:3px 12px;font-size:12px;font-weight:600;'
            f'font-family:JetBrains Mono;">{label.upper()}</span>')

def prob_bars(probs):
    html, cmap = "", {"negative":NEG,"positive":POS,"neutral":NEU}
    for k, v in sorted(probs.items(), key=lambda x: -x[1]):
        c = cmap[k]
        html += (f'<div style="margin-bottom:8px;">'
                 f'<div style="display:flex;justify-content:space-between;font-size:11px;'
                 f'font-family:JetBrains Mono;margin-bottom:3px;">'
                 f'<span style="color:{c}">{k.upper()}</span>'
                 f'<span style="color:#94a3b8">{v*100:.1f}%</span></div>'
                 f'<div style="background:#1e2d3d;border-radius:3px;height:5px;">'
                 f'<div style="width:{v*100}%;background:{c};height:5px;border-radius:3px;"></div>'
                 f'</div></div>')
    return html


# ══════════════════════════════════════════════════════════════════════════════
# STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
if page == "Statistics":
    st.markdown("### Statistics")
    df = load_data()

    if df is not None:
        counts = df["label"].value_counts()
        total  = len(df)
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("Total Headlines",   f"{total:,}")
        # ← fixed label names to match corrected mapping
        c2.metric("Positive", f"{counts.get('Positive',0):,}", f"{counts.get('Positive',0)/total*100:.1f}%")
        c3.metric("Negative", f"{counts.get('Negative',0):,}", f"{counts.get('Negative',0)/total*100:.1f}%", delta_color="inverse")
        c4.metric("Neutral",  f"{counts.get('Neutral',0):,}",  f"{counts.get('Neutral',0)/total*100:.1f}%",  delta_color="off")
        c5.metric("CNN Val Accuracy", "93%", "↑ with Attention")

    st.markdown("---")

    # Row 1
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Sentiment Distribution**")
        if df is not None:
            # ← fixed order: Negative, Neutral, Positive (matches 0,1,2)
            vals = [counts.get("Negative",0), counts.get("Neutral",0), counts.get("Positive",0)]
            for lbl, val, color in zip(["Negative","Neutral","Positive"], vals, [NEG,NEU,POS]):
                pass
            fig  = go.Figure()
            for lbl, val, color in zip(["Negative","Neutral","Positive"], vals, [NEG,NEU,POS]):
                fig.add_trace(go.Bar(
                    x=[lbl], y=[val], name=lbl,
                    marker=dict(color=color, line=dict(width=0)),
                    text=[f"{val/total*100:.1f}%"], textposition="outside",
                    textfont=dict(size=11, color=color, family="JetBrains Mono"),
                ))
            fig.update_layout(**base_layout(300), bargap=0.4, showlegend=False,
                              xaxis=dict(gridcolor=NONE, linecolor=BOR, showgrid=False),
                              yaxis=dict(gridcolor=BOR, linecolor=BOR, tickformat=","))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**CNN + Attention Training History**")
        h = dict(acc=[0.71,0.94,0.96,0.97,0.98], val_acc=[0.91,0.92,0.93,0.928,0.927],
                 loss=[0.67,0.25,0.17,0.12,0.07], val_loss=[0.30,0.25,0.24,0.27,0.31])
        epochs = [1,2,3,4,5]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Accuracy","Loss"), horizontal_spacing=0.14)
        for ci, (tk, vk) in enumerate([("acc","val_acc"),("loss","val_loss")], 1):
            fig.add_trace(go.Scatter(x=epochs, y=h[tk], name="Train",
                line=dict(color=ACC,width=2.5), mode="lines+markers",
                marker=dict(size=6,color=ACC), showlegend=(ci==1)), row=1, col=ci)
            fig.add_trace(go.Scatter(x=epochs, y=h[vk], name="Val",
                line=dict(color=POS,width=2.5,dash="dot"), mode="lines+markers",
                marker=dict(size=6,color=POS), showlegend=(ci==1)), row=1, col=ci)
        fig.update_xaxes(gridcolor=NONE, linecolor=BOR, showgrid=False, tickvals=epochs)
        fig.update_yaxes(gridcolor=BOR,  linecolor=BOR)
        fig.update_layout(**base_layout(300),
                          legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center",
                                      bgcolor=NONE, font=dict(size=11)))
        fig.update_annotations(font=dict(size=11, color="#64748b"))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Row 2
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**CNN Confusion Matrix**")
        cm  = np.array([[1197,186,407],[112,3632,403],[70,89,3759]])
        cmn = cm / cm.sum(axis=1, keepdims=True)
        lbl = ["Negative","Neutral","Positive"]   # ← fixed order (was Negative,Positive,Neutral)
        ann = [[f"{cm[i][j]:,}<br>{cmn[i][j]:.0%}" for j in range(3)] for i in range(3)]
        fig = go.Figure(go.Heatmap(z=cmn, x=lbl, y=lbl, text=ann, texttemplate="%{text}",
            colorscale=[[0,CARD],[0.5,"#0e4a6e"],[1,ACC]], showscale=False))
        fig.update_layout(**base_layout(300),
                          xaxis=dict(title="Predicted", gridcolor=NONE, linecolor=BOR, side="bottom"),
                          yaxis=dict(title="Actual",    gridcolor=NONE, linecolor=BOR, autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown("**Model Architecture Comparison**")
        cats   = ["Accuracy", "Precision", "Recall", "F1-Score"]
        cnn_v  = [93.0, 91.0, 90.0, 90.0]
        fb_v   = [95.5, 94.0, 93.0, 93.5]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="CNN + Attention", x=cats, y=cnn_v,
            marker=dict(color=ACC, line=dict(width=0)),
            text=[f"{v}%" for v in cnn_v], textposition="outside",
            textfont=dict(size=10, family="JetBrains Mono")))
        fig.add_trace(go.Bar(name="FinBERT", x=cats, y=fb_v,
            marker=dict(color=AMBER, line=dict(width=0)),
            text=[f"{v}%" for v in fb_v], textposition="outside",
            textfont=dict(size=10, family="JetBrains Mono")))
        fig.update_layout(**base_layout(300), barmode="group", bargap=0.25, bargroupgap=0.05,
                          xaxis=dict(gridcolor=NONE, linecolor=BOR, showgrid=False),
                          yaxis=dict(range=[85,100], gridcolor=BOR, linecolor=BOR, ticksuffix="%"),
                          legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center",
                                      bgcolor=NONE, font=dict(size=11)))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**Per-Class Metrics — CNN + Attention**")
    # ← fixed order: Negative, Neutral, Positive (matches label indices 0,1,2)
    classes = ["Negative","Neutral","Positive"]
    fig = go.Figure()
    for metric, vals, dash, color in [
        ("Precision",[0.88,0.85,0.94],"solid",ACC),
        ("Recall",   [0.70,0.97,0.89],"dot",  POS),
        ("F1-Score", [0.78,0.90,0.91],"dash", NEU),
    ]:
        fig.add_trace(go.Scatter(x=classes, y=vals, name=metric,
            mode="lines+markers", line=dict(width=2.5, dash=dash, color=color),
            marker=dict(size=8, color=color)))
    fig.update_layout(**base_layout(260),
                      xaxis=dict(gridcolor=NONE, linecolor=BOR, showgrid=False),
                      yaxis=dict(range=[0.55,1.0], gridcolor=BOR, linecolor=BOR, tickformat=".0%"),
                      legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center",
                                  bgcolor=NONE, font=dict(size=11)))
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# LIVE ANALYSER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Live Analyser":
    st.markdown("### Live Sentiment Analyser")
    st.caption("CNN + Multi-Head Attention  ·  FinBERT Transformer — real-time inference")

    if not cnn or not fb:
        st.error("Models not loaded. Run `python main.py` first.")
        st.stop()

    text = st.text_input("Enter a financial headline",
                         placeholder="e.g. RBI raises interest rates amid inflation concerns...",
                         label_visibility="collapsed")

    s1, s2, s3, s4 = st.columns(4)
    if s1.button("📈 Bullish"):
        text = "Company reports record profits and strong investor confidence"
    if s2.button("📉 Bearish"):
        text = "Stock market crashes amid rising inflation and recession fears"
    if s3.button("➡️  Neutral"):
        text = "Markets remain steady with mixed signals from the Federal Reserve"
    if s4.button("🏦 Ambiguous"):
        text = "RBI expresses concern over rising inflation but maintains current policy stance"

    if text and text.strip():
        with st.spinner("Analysing…"):
            cnn_pred  = cnn.predict(text)
            cnn_probs = cnn.predict_proba(text)
            fb_pred   = fb.predict(text)
            fb_probs  = fb.predict_proba(text)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BOR};border-radius:8px;'
            f'padding:14px 18px;margin-bottom:20px;">'
            f'<div style="font-size:10px;color:#475569;text-transform:uppercase;'
            f'letter-spacing:.1em;margin-bottom:6px;font-family:JetBrains Mono;">Analysing</div>'
            f'<div style="font-size:14px;color:#e2e8f0;">"{text}"</div></div>',
            unsafe_allow_html=True
        )

        r1, r2 = st.columns(2)
        for col, name, tag, pred, probs, border_color in [
            (r1, "CNN + Multi-Head Attention", "Custom deep learning", cnn_pred, cnn_probs, ACC),
            (r2, "FinBERT",                   "ProsusAI/finbert · Transformer", fb_pred, fb_probs, AMBER),
        ]:
            c = POS if pred=="positive" else NEG if pred=="negative" else NEU
            with col:
                st.markdown(
                    f'<div style="background:{CARD};border:1px solid {border_color}44;'
                    f'border-radius:8px;padding:20px;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px;">'
                    f'<div>'
                    f'<div style="font-size:10px;color:#475569;text-transform:uppercase;letter-spacing:.1em;">{name}</div>'
                    f'<div style="font-size:10px;color:{border_color};font-family:JetBrains Mono;margin-top:2px;">{tag}</div>'
                    f'</div></div>'
                    f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:16px;">'
                    f'{pill(pred)}'
                    f'<span style="font-family:JetBrains Mono;font-size:22px;font-weight:700;color:{c};">'
                    f'{max(probs.values())*100:.1f}%</span></div>'
                    f'{prob_bars(probs)}</div>',
                    unsafe_allow_html=True
                )

        st.markdown("<br>", unsafe_allow_html=True)
        if cnn_pred == fb_pred:
            st.success(f"✓ Both models agree — **{cnn_pred.upper()}**  (CNN + FinBERT)")
        else:
            st.warning(
                f"△ Models disagree — CNN: **{cnn_pred.upper()}**  ·  FinBERT: **{fb_pred.upper()}**  "
                f"— headline may be contextually ambiguous"
            )

        # model notes
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div style="background:{CARD};border:1px solid {BOR};border-radius:8px;'
            f'padding:14px 18px;display:flex;gap:32px;">'
            f'<div style="font-size:11px;color:#475569;">'
            f'<span style="color:{ACC};font-weight:600;">CNN+Attn</span> — '
            f'trained on your dataset · fast inference · local + global patterns</div>'
            f'<div style="font-size:11px;color:#475569;">'
            f'<span style="color:{AMBER};font-weight:600;">FinBERT</span> — '
            f'pre-trained on 4.9B financial words · transformer context · no training needed</div>'
            f'</div>',
            unsafe_allow_html=True
        )
