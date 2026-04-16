"""
Configuration file for Fake News Detection Project.
Contains all constants, paths, and HuggingFace model settings.
"""

import os

# ============================================================
# PATH CONFIGURATION
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

for directory in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    os.makedirs(directory, exist_ok=True)

# ============================================================
# HUGGINGFACE PRETRAINED MODELS
# ============================================================
# Each entry: display_name -> HuggingFace model ID
HF_MODELS = {
    "RoBERTa (Fake News Detect)": "jy46604790/Fake-News-Bert-Detect",
    "BERT-Tiny (Fast & Lightweight)": "mrm8488/bert-tiny-finetuned-fake-news-detection",
    "BERT (Pulk17 Fake News)": "Pulk17/Fake-News-Detection",
}

# Default model
DEFAULT_HF_MODEL = "RoBERTa (Fake News Detect)"

# Max token length for transformer input
MAX_TOKEN_LENGTH = 512

# ============================================================
# LABEL MAPPING
# (HuggingFace models return LABEL_0 / LABEL_1 or REAL / FAKE)
# ============================================================
# Normalised label interpretation
FAKE_KEYWORDS = ["fake", "label_1", "1", "false", "unreliable"]
REAL_KEYWORDS = ["real", "label_0", "0", "true", "reliable"]

# ============================================================
# DISPLAY
# ============================================================
LABEL_COLORS = {"REAL": "#2ecc71", "FAKE": "#e74c3c"}
CONFIDENCE_THRESHOLD_DEFAULT = 0.70
