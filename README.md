# 🔍 Fake News Detection using HuggingFace Transformers

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Transformers-yellow)](https://huggingface.co)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit)](https://streamlit.io)

> An AI-powered Fake News Detection system using **pretrained BERT / RoBERTa models** from HuggingFace Hub. No local training required — models are downloaded automatically and deliver state-of-the-art accuracy out of the box.

---

## Project Structure

```
Fake News Detection/
├── src/
│   ├── __init__.py        # Package init
│   └── predict.py         # HuggingFace pipeline + label normalisation
├── app.py                 # Streamlit web application
├── config.py              # Model registry & configuration
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Pretrained Models

| Model | HuggingFace ID | Base Architecture | Params | Speed |
|-------|---------------|-------------------|--------|-------|
| RoBERTa (Default) | `jy46604790/Fake-News-Bert-Detect` | roberta-base | 125M | Moderate |
| BERT-Tiny (Fast) | `mrm8488/bert-tiny-finetuned-fake-news-detection` | bert-tiny | 4.4M | Fast |
| BERT (Pulk17) | `Pulk17/Fake-News-Detection` | bert-base-uncased | 110M | Moderate |

All models are fine-tuned on large fake/real news corpora and downloaded automatically from HuggingFace Hub on first run.

---

## Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the web app
python -m streamlit run app.py
```

> Models are downloaded automatically from HuggingFace Hub on first launch (~500MB for RoBERTa).

---

## How It Works

```
Raw Text
   │
   ▼
HuggingFace Tokenizer (WordPiece)
   │
   ▼
Transformer Encoder (BERT / RoBERTa)
  12 layers of self-attention
   │
   ▼
[CLS] token → Linear + Softmax
   │
   ▼
REAL ✅ / FAKE ❌  +  Confidence Score
```

### Why Pretrained Transformers?

- **Transfer Learning** — Models already understand language from billions of training words  
- **No Dataset Required** — No need to download or preprocess local data  
- **State-of-the-Art** — Far outperform traditional TF-IDF + Logistic Regression  
- **Industry Standard** — HuggingFace pipelines used in production NLP worldwide  

---

## Web Application Features

| Tab | Description |
|-----|-------------|
| 🔍 **Detector** | Paste any news article → get Real/Fake prediction + confidence score |
| 🤗 **Model Info** | Detailed info on each pretrained model and how transformers work |
| ℹ️ **About** | Project methodology, architecture diagram, and how to run |

**App features:**
- Choose between 3 pretrained models via sidebar
- Adjustable confidence threshold
- 5 preloaded sample articles (real, fake, ambiguous)
- Inference time display
- Raw model output debug panel
- Truncation warning for long articles (>512 tokens)

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| 🤗 Transformers | BERT / RoBERTa pipeline |
| PyTorch | Deep learning backend |
| Streamlit | Web interface |
| Python 3.8+ | Core language |

---

## Submission Details

- **Industry:** Media  
- **Task:** Fake News Detection using NLP  
- **Approach:** Pretrained HuggingFace Transformer models (Transfer Learning)  
- **Interface:** Professional Streamlit web dashboard  
- **Tools:** Python, HuggingFace Transformers, PyTorch, Streamlit
