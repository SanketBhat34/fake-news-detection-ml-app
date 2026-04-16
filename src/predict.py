"""
predict.py - HuggingFace Pretrained Model Prediction Module
=============================================================
Uses pretrained transformer models from HuggingFace Hub to classify
news articles as Real or Fake - no local training required.

Supported models:
  - jy46604790/Fake-News-Bert-Detect      (RoBERTa-based, accurate)
  - mrm8488/bert-tiny-finetuned-fake-news-detection  (fast, lightweight)
  - Pulk17/Fake-News-Detection            (BERT-base)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import FAKE_KEYWORDS, REAL_KEYWORDS, MAX_TOKEN_LENGTH


# ---------------------------------------------------------------------------
# Label normalisation
# ---------------------------------------------------------------------------

def normalise_label(raw_label: str) -> str:
    """
    Convert a HuggingFace raw label (e.g. 'LABEL_1', 'fake', '1') to
    a clean 'REAL' or 'FAKE' string.

    Parameters:
        raw_label (str): The label returned by the HF pipeline.

    Returns:
        str: 'REAL', 'FAKE', or 'UNKNOWN'
    """
    label_lower = str(raw_label).strip().lower()

    if any(k in label_lower for k in FAKE_KEYWORDS):
        return "FAKE"
    if any(k in label_lower for k in REAL_KEYWORDS):
        return "REAL"

    # Fallback: LABEL_0 = REAL, LABEL_1 = FAKE for most binary classifiers
    if label_lower == "label_0":
        return "REAL"
    if label_lower == "label_1":
        return "FAKE"

    # Unknown labels should not be forced into FAKE.
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Load pipeline (cached by caller via @st.cache_resource or manual caching)
# ---------------------------------------------------------------------------

def load_hf_pipeline(model_id: str):
    """
    Load a HuggingFace text-classification pipeline.

    Parameters:
        model_id (str): HuggingFace model identifier, e.g.
                        'jy46604790/Fake-News-Bert-Detect'

    Returns:
        transformers.Pipeline: Ready-to-use classification pipeline.
    """
    from transformers import pipeline as hf_pipeline

    print(f"[INFO] Loading HuggingFace model: {model_id}")
    classifier = hf_pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        truncation=True,
        max_length=MAX_TOKEN_LENGTH,
    )
    print(f"[INFO] Model loaded successfully: {model_id}")
    return classifier


# ---------------------------------------------------------------------------
# Single prediction
# ---------------------------------------------------------------------------

def predict(text: str, classifier) -> dict:
    """
    Classify a single news article as Real or Fake.

    Parameters:
        text (str): Raw news article text.
        classifier: Loaded HuggingFace pipeline.

    Returns:
        dict:
            label       (str)   - 'REAL' or 'FAKE'
            confidence  (float) - 0.0 – 1.0
            raw_label   (str)   - original label from the model
            raw_score   (float) - original score from the model
            truncated   (bool)  - True if text was longer than MAX_TOKEN_LENGTH tokens
    """
    if not text or not text.strip():
        return {
            "label": "UNKNOWN",
            "confidence": 0.0,
            "raw_label": "N/A",
            "raw_score": 0.0,
            "truncated": False,
        }

    try:
        result = classifier(text[:3000])[0]   # hard char cap for speed
        raw_label = result["label"]
        raw_score = float(result["score"])
        normalised = normalise_label(raw_label)

        # Estimate if text was truncated by tokenizer
        word_count = len(text.split())
        truncated = word_count > 350  # rough proxy for 512 tokens

        return {
            "label": normalised,
            "confidence": raw_score,
            "raw_label": raw_label,
            "raw_score": raw_score,
            "truncated": truncated,
        }

    except Exception as e:
        return {
            "label": "ERROR",
            "confidence": 0.0,
            "raw_label": str(e),
            "raw_score": 0.0,
            "truncated": False,
        }


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------

def predict_batch(texts: list, classifier) -> list:
    """
    Classify a list of news articles.

    Parameters:
        texts (list[str]): List of raw article strings.
        classifier: Loaded HuggingFace pipeline.

    Returns:
        list[dict]: List of prediction dicts (same format as predict()).
    """
    return [predict(text, classifier) for text in texts]


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from config import HF_MODELS, DEFAULT_HF_MODEL

    model_id = HF_MODELS[DEFAULT_HF_MODEL]
    classifier = load_hf_pipeline(model_id)

    samples = [
        "Scientists have confirmed the discovery of water ice on the Moon's south pole, "
        "opening new possibilities for future lunar missions, NASA announced Tuesday.",

        "SHOCKING: Bill Gates ADMITS vaccines contain microchips to track you!! "
        "Share this before the deep state deletes it!! The mainstream media is LYING to you!!!",
    ]

    print("\n=== SAMPLE PREDICTIONS ===")
    for text in samples:
        r = predict(text, classifier)
        print(f"\nText   : {text[:90]}...")
        print(f"Label  : {r['label']}")
        print(f"Confidence: {r['confidence']:.2%}")
        print(f"Raw    : {r['raw_label']} ({r['raw_score']:.4f})")
