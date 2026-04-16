"""
app.py - Streamlit Web App for Fake News Detection
====================================================
Powered by HuggingFace pretrained transformer models.
No local training required - models are downloaded automatically.

Models used:
  - jy46604790/Fake-News-Bert-Detect      (RoBERTa-based)
  - mrm8488/bert-tiny-finetuned-fake-news-detection (BERT-Tiny)
  - Pulk17/Fake-News-Detection            (BERT-base)
"""

import os
import sys
import time

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector | InLighnX Global",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #0f0c29 40%, #1a1a3e 100%);
    min-height: 100vh;
}
.block-container { padding: 1.5rem 2.5rem; max-width: 1400px; }

/* Hero */
.hero-wrap { text-align:center; padding: 2rem 1rem 1rem; }
.hero-title {
    font-size: 3.2rem; font-weight: 900;
    background: linear-gradient(90deg, #818cf8, #60a5fa, #34d399, #a78bfa);
    background-size: 200%;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    animation: shimmer 4s linear infinite;
}
@keyframes shimmer { 0%{background-position:0%} 100%{background-position:200%} }
.hero-sub { color:#64748b; font-size:1.05rem; margin-top:.4rem; }

/* Glass card */
.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 18px;
    padding: 1.6rem 1.8rem;
    backdrop-filter: blur(12px);
    margin-bottom: 1.2rem;
}

/* Result */
.res-real {
    background: linear-gradient(135deg,rgba(52,211,153,.12),rgba(16,185,129,.04));
    border: 2px solid #34d399; border-radius:18px;
    padding:2rem; text-align:center;
    animation: popIn .4s cubic-bezier(.175,.885,.32,1.275);
}
.res-fake {
    background: linear-gradient(135deg,rgba(248,113,113,.12),rgba(239,68,68,.04));
    border: 2px solid #f87171; border-radius:18px;
    padding:2rem; text-align:center;
    animation: popIn .4s cubic-bezier(.175,.885,.32,1.275);
}
@keyframes popIn {
    0%  { opacity:0; transform:scale(.85); }
    100%{ opacity:1; transform:scale(1);   }
}

/* Model badge */
.model-badge {
    display:inline-block; padding:.25rem .75rem;
    border-radius:999px; font-size:.78rem; font-weight:700;
    background:rgba(129,140,248,.15); color:#818cf8;
    border:1px solid rgba(129,140,248,.4); margin:.15rem;
}
.hf-badge {
    display:inline-flex; align-items:center; gap:.35rem;
    padding:.3rem .8rem; border-radius:999px;
    font-size:.75rem; font-weight:700;
    background:rgba(255,230,0,.1); color:#f5c518;
    border:1px solid rgba(255,230,0,.3);
}

/* Stat box */
.stat { text-align:center; padding:.8rem; }
.stat-value {
    font-size:2rem; font-weight:800;
    background:linear-gradient(90deg,#818cf8,#60a5fa);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.stat-label { color:#475569; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }

/* Section heading */
.sh { font-size:1.1rem; font-weight:700; color:#e2e8f0;
      border-bottom:1px solid rgba(255,255,255,.08);
      padding-bottom:.5rem; margin-bottom:1rem; }

/* Streamlit overrides */
.stTextArea textarea {
  background:rgba(255,255,255,.10)!important;
  border:1px solid rgba(148,163,184,.45)!important;
    border-radius:12px!important; color:#e2e8f0!important;
  font-size:.97rem!important;
  line-height:1.55!important;
}
.stTextArea textarea:focus {
  border-color:#60a5fa!important;
  box-shadow:0 0 0 2px rgba(96,165,250,.28)!important;
}
.stTextArea textarea::placeholder {
  color:#cbd5e1!important;
  opacity:0.95!important;
}
.stButton>button {
    background:linear-gradient(135deg,#6366f1,#2563eb)!important;
    color:#fff!important; border:none!important;
    border-radius:12px!important; padding:.7rem 2rem!important;
    font-weight:700!important; font-size:1rem!important;
    width:100%!important;
    transition:transform .15s,box-shadow .15s!important;
}
.stButton>button:hover {
    transform:translateY(-2px)!important;
    box-shadow:0 8px 24px rgba(99,102,241,.45)!important;
}
.stSelectbox>div>div {
    background:rgba(255,255,255,.06)!important;
    border:1px solid rgba(255,255,255,.12)!important;
    border-radius:10px!important; color:#e2e8f0!important;
}
div[data-testid="stSidebar"] {
    background:rgba(8,8,20,.97)!important;
    border-right:1px solid rgba(255,255,255,.07)!important;
}
.stProgress>div>div {
    background:linear-gradient(90deg,#6366f1,#2563eb)!important; border-radius:999px!important;
}
.stTabs [data-baseweb="tab"] { color:#64748b!important; }
.stTabs [aria-selected="true"] { color:#818cf8!important; }
.stTabs [data-baseweb="tab-highlight"] { background:#818cf8!important; }

/* Spinner + status visibility */
div[data-testid="stSpinner"] {
  background: rgba(15, 23, 42, 0.88);
  border: 1px solid rgba(96, 165, 250, 0.45);
  border-radius: 12px;
  padding: .65rem .9rem;
}
div[data-testid="stSpinner"] p,
div[data-testid="stSpinner"] span {
  color: #e2e8f0 !important;
  font-weight: 600 !important;
}

.status-card {
  border-radius: 14px;
  padding: .85rem 1rem;
  margin: .35rem 0 .85rem;
  border: 1px solid;
  font-size: .88rem;
}
.status-loading {
  background: rgba(59,130,246,.14);
  border-color: rgba(96,165,250,.55);
  color: #dbeafe;
}
.status-ready {
  background: rgba(16,185,129,.12);
  border-color: rgba(52,211,153,.55);
  color: #d1fae5;
}
.status-error {
  background: rgba(239,68,68,.12);
  border-color: rgba(248,113,113,.55);
  color: #fee2e2;
}

#MainMenu,footer,header { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
from config import HF_MODELS, DEFAULT_HF_MODEL, CONFIDENCE_THRESHOLD_DEFAULT

HF_ICON = "🤗"

MODEL_INFO = {
    "RoBERTa (Fake News Detect)": {
        "id": "jy46604790/Fake-News-Bert-Detect",
        "base": "roberta-base",
        "params": "125M",
        "desc": "RoBERTa fine-tuned on a large corpus of real & fake news articles. High accuracy, slightly slower.",
        "speed": "Moderate",
        "accuracy": "High",
    },
    "BERT-Tiny (Fast & Lightweight)": {
        "id": "mrm8488/bert-tiny-finetuned-fake-news-detection",
        "base": "bert-tiny",
        "params": "4.4M",
        "desc": "Ultra-lightweight BERT-Tiny. Very fast inference — ideal for quick testing.",
        "speed": "Fast",
        "accuracy": "Moderate",
    },
    "BERT (Pulk17 Fake News)": {
        "id": "Pulk17/Fake-News-Detection",
        "base": "bert-base-uncased",
        "params": "110M",
        "desc": "BERT-base fine-tuned specifically on Kaggle fake news datasets.",
        "speed": "Moderate",
        "accuracy": "High",
    },
}

# ── Cache: load HF pipeline ───────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_classifier(model_id: str):
    from src.predict import load_hf_pipeline
    return load_hf_pipeline(model_id)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 .5rem;'>
      <div style='font-size:2.8rem;'>🔍</div>
      <div style='font-size:1.05rem;font-weight:800;color:#e2e8f0;'>Fake News Detector</div>
      <div style='font-size:.75rem;color:#475569;margin-top:.2rem;'>Powered by HuggingFace 🤗</div>
    </div>
    <hr style='border-color:rgba(255,255,255,.07);'/>
    """, unsafe_allow_html=True)

    st.markdown("<div style='color:#64748b;font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.06em;margin-bottom:.5rem;'>Model Selection</div>", unsafe_allow_html=True)

    model_names = list(MODEL_INFO.keys())
    default_index = model_names.index(DEFAULT_HF_MODEL) if DEFAULT_HF_MODEL in model_names else 0
    selected_name = st.selectbox(
      "Choose Model", model_names, index=default_index,
      label_visibility="collapsed"
    )

    info = MODEL_INFO[selected_name]
    st.markdown(f"""
    <div class='card' style='padding:1rem;margin-top:.5rem;'>
      <div style='font-size:.8rem;color:#94a3b8;line-height:1.7;'>
        <b style='color:#e2e8f0;'>Base:</b> {info['base']}<br>
        <b style='color:#e2e8f0;'>Params:</b> {info['params']}<br>
        <b style='color:#e2e8f0;'>Speed:</b>
        <span style='color:{"#34d399" if info["speed"]=="Fast" else "#fbbf24"};'>{info['speed']}</span><br>
        <b style='color:#e2e8f0;'>Accuracy:</b>
        <span style='color:{"#818cf8" if info["accuracy"]=="High" else "#60a5fa"};'>{info['accuracy']}</span><br>
        <br>{info['desc']}
      </div>
      <div style='margin-top:.7rem;'>
        <span class='hf-badge'>{HF_ICON} {info['id']}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    confidence_threshold = st.slider(
        "Confidence Threshold", 0.50, 0.99,
        CONFIDENCE_THRESHOLD_DEFAULT, 0.01,
        help="Predictions below this are flagged as uncertain."
    )

    st.markdown("<hr style='border-color:rgba(255,255,255,.07);'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:.75rem;color:#334155;line-height:1.7;'>
      <b style='color:#475569;'>Pipeline</b><br>
      1. Text sent to HuggingFace model<br>
      2. Tokenized &amp; passed through transformer<br>
      3. Softmax gives REAL / FAKE probability<br>
      4. Confidence score displayed
    </div>
    """, unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-wrap'>
  <div class='hero-title'>🔍 Fake News Detector</div>
  <div class='hero-sub'>
    Transformer-powered news verification &nbsp;·&nbsp;
    <span class='hf-badge'>🤗 InLighnX Global </span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Load model with spinner ───────────────────────────────────────────────────
model_id = MODEL_INFO[selected_name]["id"]
load_status = st.empty()
load_status.markdown(
    f"""
    <div class='status-card status-loading'>
      ⏳ <b>Loading Model:</b> {selected_name}<br>
      <span style='opacity:.95;'>Fetching from HuggingFace Hub. First load can take 30-90 seconds.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner(f"Loading **{selected_name}** from HuggingFace Hub... (first load may take a moment)"):
    try:
        classifier = load_classifier(model_id)
        model_ready = True
        load_status.markdown(
            f"""
            <div class='status-card status-ready'>
              ✅ <b>Model Ready:</b> {selected_name}<br>
              <span style='opacity:.95;'>All detector components are active and visible.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception as e:
        model_ready = False
        load_status.markdown(
            """
            <div class='status-card status-error'>
              ❌ <b>Model Load Failed</b><br>
              <span style='opacity:.95;'>The detector cannot run until the model loads successfully.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(f"Failed to load model: {e}\n\nCheck your internet connection and try again.")

if not model_ready:
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍  Detector", "🤗  Model Info", "ℹ️  About"])

# ═══════════════════════════════════════════════════════════════════════════════
# Tab 1 — Detector
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns([1.1, 0.9], gap="large")

    # ── Sample articles ──
    SAMPLES = {
        "✅ Real — Science": (
            "NASA scientists confirmed on Tuesday that the James Webb Space Telescope "
            "has captured images of a distant exoplanet's atmosphere containing water "
            "vapour, carbon dioxide and methane — a potential biosignature. The findings, "
            "published in Nature Astronomy, mark a major milestone in the search for "
            "extraterrestrial life."
        ),
        "✅ Real — Business": (
            "Apple Inc. reported quarterly earnings of $2.18 per share on revenue of "
            "$94.8 billion, beating analyst expectations. CEO Tim Cook cited strong iPhone "
            "15 sales and record services revenue as key drivers of growth. Shares rose "
            "2.3% in after-hours trading following the announcement."
        ),
        "❌ Fake — Conspiracy": (
            "BREAKING: Scientists ADMIT that 5G towers are secretly emitting mind-control "
            "frequencies ordered by the global elite!! Governments WORLDWIDE are covering "
            "this up!! Share before it gets DELETED!! The mainstream media will NEVER tell "
            "you this TRUTH! Wake up sheeple!!! #5G #DeepState #GreatAwakening"
        ),
        "❌ Fake — Clickbait": (
            "You won't BELIEVE what they found in tap water!! A shocking new report "
            "reveals that pharmaceutical companies have been secretly adding chemicals "
            "to water supplies for decades to keep the population docile and obedient. "
            "Click here to see the BANNED documentary they don't want you to watch!"
        ),
        "🤔 Ambiguous": (
            "A local politician claimed that new infrastructure legislation would create "
            "over 50,000 jobs within the next year. Independent economists have expressed "
            "scepticism about this figure, noting that similar past projections were "
            "overstated by 40%. The minister's office has not provided a detailed breakdown."
        ),
    }

    with col_l:
        st.markdown("<div class='sh'>📝 Enter News Article</div>", unsafe_allow_html=True)

        # Sample buttons
        sb_cols = st.columns(5)
        for i, (label, text) in enumerate(SAMPLES.items()):
            with sb_cols[i]:
                if st.button(label, key=f"sample_{i}"):
                    st.session_state["article"] = text

        article = st.text_area(
            "Article",
            value=st.session_state.get("article", ""),
            height=270,
            placeholder="Paste a news article here and click Analyze…",
            label_visibility="collapsed",
            key="article_input",
        )

        wc = len(article.split()) if article.strip() else 0
        st.markdown(
          f"<div style='color:#cbd5e1;font-size:.8rem;text-align:right;'>"
            f"{wc} words · {len(article)} chars</div>",
            unsafe_allow_html=True
        )

        clicked = st.button("🔍  Analyze Article", key="btn_analyze")

    # ── Result column ──
    with col_r:
        st.markdown("<div class='sh'>📋 Result</div>", unsafe_allow_html=True)

        if clicked and article.strip():
            with st.spinner("Analyzing…"):
                t0 = time.time()
                from src.predict import predict as hf_predict
                result = hf_predict(article, classifier)
                elapsed_ms = (time.time() - t0) * 1000

            label      = result["label"]        # 'REAL' or 'FAKE'
            conf       = result["confidence"]
            raw_lbl    = result["raw_label"]
            truncated  = result["truncated"]
            low_conf   = conf < confidence_threshold

            # ── Result card ──
            if label == "REAL":
                st.markdown(f"""
                <div class='res-real'>
                  <div style='font-size:3.2rem;'>✅</div>
                  <div style='font-size:2.2rem;font-weight:900;color:#34d399;margin:.3rem 0;'>REAL NEWS</div>
                  <div style='color:#64748b;font-size:.88rem;'>
                    Classified by <b>{selected_name}</b>
                  </div>
                </div>""", unsafe_allow_html=True)
            elif label == "FAKE":
                st.markdown(f"""
                <div class='res-fake'>
                  <div style='font-size:3.2rem;'>❌</div>
                  <div style='font-size:2.2rem;font-weight:900;color:#f87171;margin:.3rem 0;'>FAKE NEWS</div>
                  <div style='color:#64748b;font-size:.88rem;'>
                    Classified by <b>{selected_name}</b>
                  </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='card' style='text-align:center;'>
                  <div style='font-size:1.5rem;'>⚠️</div>
                  <div style='color:#fbbf24;font-weight:700;'>{label}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Confidence bar ──
            bar_color = "#34d399" if label == "REAL" else "#f87171"
            st.markdown(f"""
            <div class='card' style='padding:.9rem 1.3rem;'>
              <div style='display:flex;justify-content:space-between;margin-bottom:.35rem;'>
                <span style='color:#94a3b8;font-size:.82rem;font-weight:600;'>Confidence</span>
                <span style='color:#e2e8f0;font-weight:800;font-size:.95rem;'>{conf:.1%}</span>
              </div>
            """, unsafe_allow_html=True)
            st.progress(conf)
            st.markdown("</div>", unsafe_allow_html=True)

            # ── Stats row ──
            s1, s2, s3 = st.columns(3)
            with s1:
                st.markdown(f"""<div class='card stat'>
                  <div class='stat-value'>{conf:.0%}</div>
                  <div class='stat-label'>Confidence</div>
                </div>""", unsafe_allow_html=True)
            with s2:
                st.markdown(f"""<div class='card stat'>
                  <div class='stat-value'>{elapsed_ms:.0f}<span style='font-size:1rem;'>ms</span></div>
                  <div class='stat-label'>Inference</div>
                </div>""", unsafe_allow_html=True)
            with s3:
                st.markdown(f"""<div class='card stat'>
                  <div class='stat-value'>{wc}</div>
                  <div class='stat-label'>Words</div>
                </div>""", unsafe_allow_html=True)

            # ── Warnings ──
            if low_conf:
                st.markdown(f"""
                <div class='card' style='border-color:rgba(251,191,36,.4);padding:.8rem 1.2rem;'>
                  ⚠️ <span style='color:#fbbf24;font-weight:700;'>Low Confidence</span>
                  <span style='color:#64748b;font-size:.85rem;'>
                   &nbsp;—&nbsp; Score is below your threshold ({confidence_threshold:.0%}).
                    Cross-check with trusted sources.
                  </span>
                </div>""", unsafe_allow_html=True)

            if truncated:
                st.markdown("""
                <div class='card' style='border-color:rgba(96,165,250,.35);padding:.8rem 1.2rem;'>
                  ℹ️ <span style='color:#60a5fa;font-weight:700;'>Long Article</span>
                  <span style='color:#64748b;font-size:.85rem;'>
                   &nbsp;—&nbsp; Article exceeds 512 tokens. Transformer truncated to first 512 tokens.
                  </span>
                </div>""", unsafe_allow_html=True)

            # ── Debug ──
            with st.expander("🔧 Raw model output"):
                st.json({
                    "model_id": model_id,
                    "raw_label": raw_lbl,
                    "raw_score": result["raw_score"],
                    "normalised_label": label,
                    "confidence": conf,
                    "inference_ms": round(elapsed_ms, 1),
                })

        elif clicked and not article.strip():
            st.markdown("""
            <div class='card' style='border-color:rgba(251,191,36,.4);text-align:center;padding:2rem;'>
              <div style='font-size:1.5rem;'>⚠️</div>
              <div style='color:#fbbf24;font-weight:700;margin-top:.4rem;'>Please enter some text first.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='card' style='text-align:center;padding:3.5rem 1rem;'>
              <div style='font-size:3rem;opacity:.25;'>🔍</div>
              <div style='color:#334155;font-size:.9rem;margin-top:.8rem;'>
                Paste a news article on the left<br>and click <b>Analyze Article</b>
              </div>
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Tab 2 — Model Info
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='sh'>🤗 HuggingFace Pretrained Models</div>", unsafe_allow_html=True)

    for name, info in MODEL_INFO.items():
        is_active = (name == selected_name)
        border = "rgba(129,140,248,.5)" if is_active else "rgba(255,255,255,.08)"
        active_tag = " &nbsp;<span style='font-size:.7rem;background:rgba(129,140,248,.2);color:#818cf8;padding:.1rem .5rem;border-radius:999px;'>ACTIVE</span>" if is_active else ""

        st.markdown(f"""
        <div class='card' style='border-color:{border};'>
          <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem;'>
            <div>
              <span style='font-size:1.05rem;font-weight:700;color:#e2e8f0;'>{name}{active_tag}</span><br>
              <span class='hf-badge' style='margin-top:.35rem;'>🤗 {info['id']}</span>
            </div>
            <div style='display:flex;gap:.5rem;flex-wrap:wrap;'>
              <span style='background:rgba(52,211,153,.1);color:#34d399;border:1px solid #34d399;
                    padding:.2rem .65rem;border-radius:999px;font-size:.75rem;font-weight:700;'>
                {info['params']} params
              </span>
              <span style='background:rgba(96,165,250,.1);color:#60a5fa;border:1px solid #60a5fa;
                    padding:.2rem .65rem;border-radius:999px;font-size:.75rem;font-weight:700;'>
                Base: {info['base']}
              </span>
              <span style='background:rgba(251,191,36,.1);color:#fbbf24;border:1px solid #fbbf24;
                    padding:.2rem .65rem;border-radius:999px;font-size:.75rem;font-weight:700;'>
                Speed: {info['speed']}
              </span>
              <span style='background:rgba(167,139,250,.1);color:#a78bfa;border:1px solid #a78bfa;
                    padding:.2rem .65rem;border-radius:999px;font-size:.75rem;font-weight:700;'>
                Accuracy: {info['accuracy']}
              </span>
            </div>
          </div>
          <div style='color:#64748b;font-size:.88rem;margin-top:.8rem;line-height:1.6;'>{info['desc']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class='card' style='border-color:rgba(129,140,248,.25);margin-top:.5rem;'>
      <div class='sh'>How HuggingFace Transformers Work</div>
      <div style='color:#64748b;font-size:.88rem;line-height:1.85;'>
        <b style='color:#94a3b8;'>1. Tokenization</b> — Raw text is split into sub-word tokens using
        BERT/RoBERTa WordPiece tokenizer, then encoded as integer IDs.<br>
        <b style='color:#94a3b8;'>2. Positional Embeddings</b> — Each token gets a learned embedding plus
        a positional encoding to preserve word order.<br>
        <b style='color:#94a3b8;'>3. Self-Attention (Transformer Encoder)</b> — 12 stacked attention layers
        learn contextual relationships between every pair of tokens.<br>
        <b style='color:#94a3b8;'>4. Classification Head</b> — The [CLS] token's hidden state is passed
        through a linear layer + Softmax to produce REAL / FAKE probabilities.<br>
        <b style='color:#94a3b8;'>5. Fine-tuning</b> — Models were pre-trained on massive text corpora
        (Wikipedia, BookCorpus) then fine-tuned specifically on labelled fake/real news datasets.
      </div>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Tab 3 — About
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown("""
        <div class='card'>
          <div class='sh'>🎯 Project Overview</div>
          <div style='color:#64748b;font-size:.9rem;line-height:1.85;'>
            This project builds an AI-powered system to detect Fake News using
            <b style='color:#818cf8;'>pretrained Transformer models</b> from HuggingFace Hub.<br><br>
            Instead of training from scratch, we leverage state-of-the-art models already
            fine-tuned on large news corpora — achieving high accuracy with zero training time.
          </div>
        </div>

        <div class='card'>
          <div class='sh'>🏗️ Architecture</div>
          <div style='color:#64748b;font-size:.88rem;line-height:2;'>
            <b style='color:#94a3b8;'>Input</b> — Raw news article text<br>
            <b style='color:#94a3b8;'>Tokenizer</b> — BERT / RoBERTa WordPiece<br>
            <b style='color:#94a3b8;'>Encoder</b> — 12-layer Transformer self-attention<br>
            <b style='color:#94a3b8;'>Head</b> — Linear + Softmax classifier<br>
            <b style='color:#94a3b8;'>Output</b> — REAL / FAKE + confidence score
          </div>
        </div>

        <div class='card'>
          <div class='sh'>📊 Evaluation Approach</div>
          <div style='color:#64748b;font-size:.88rem;line-height:1.85;'>
            The pretrained models have been evaluated on held-out test sets:<br>
            ✅ <b>Accuracy</b> — ~95-99% on standard benchmarks<br>
            ✅ <b>Precision &amp; Recall</b> — Balanced across both classes<br>
            ✅ <b>F1-Score</b> — Harmonic mean of precision and recall<br>
            ✅ <b>Confidence</b> — Softmax probability score (0–1)
          </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class='card'>
          <div class='sh'>🤖 Why Pretrained Models?</div>
          <div style='color:#64748b;font-size:.88rem;line-height:1.85;'>
            <b style='color:#94a3b8;'>Transfer Learning</b> — Models trained on billions of words
            already understand language deeply.<br><br>
            <b style='color:#94a3b8;'>No Dataset Required</b> — No need to download &amp;
            preprocess 44,000 articles locally.<br><br>
            <b style='color:#94a3b8;'>State-of-the-Art</b> — BERT / RoBERTa outperform
            traditional TF-IDF + Logistic Regression significantly.<br><br>
            <b style='color:#94a3b8;'>Industry Standard</b> — HuggingFace pipelines are
            used in production NLP systems worldwide.
          </div>
        </div>

        <div class='card'>
          <div class='sh'>📚 Tools &amp; Libraries</div>
          <div>
            <span class='model-badge'>Python 3.x</span>
            <span class='model-badge'>🤗 Transformers</span>
            <span class='model-badge'>PyTorch</span>
            <span class='model-badge'>RoBERTa</span>
            <span class='model-badge'>BERT</span>
            <span class='model-badge'>Streamlit</span>
            <span class='model-badge'>HuggingFace Hub</span>
          </div>
        </div>

        <div class='card'>
          <div class='sh'>🚀 How to Run</div>
          <div style='font-size:.85rem;'>
            <div style='background:rgba(0,0,0,.3);border-radius:10px;padding:1rem;
                        font-family:monospace;color:#34d399;line-height:2;'>
              # Install dependencies<br>
              pip install -r requirements.txt<br><br>
              # Launch the app<br>
              streamlit run app.py<br><br>
              # Models download automatically<br>
              # from HuggingFace Hub on first run
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class='card' style='text-align:center;padding:1rem;'>
      <span style='color:#334155;font-size:.82rem;'>
        Internship Submission · Industry: Media · Fake News Detection via NLP &amp; Transformers
      </span>
    </div>
    """, unsafe_allow_html=True)
