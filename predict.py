"""NewsLens - prediction helper for the saved model.

Usage from the Streamlit app (or any Python code):

    from predict import predict_category, predict_with_probabilities

    predict_category("raw news article text")                 # -> "Business"
    predict_with_probabilities("raw news article text")       # -> {"category": ..., "confidence": ..., "probabilities": {...}}

Needs only `joblib` and `scikit-learn` (same version as in models/model_info.json).
Raw text goes straight in - no preprocessing, no NLTK.

Quick test from a terminal:
    python predict.py "Global markets rise as investor confidence improves."
"""
import sys
from pathlib import Path

import joblib

# The model file is looked up relative to this file, so it works from any working directory.
MODEL_PATH = Path(__file__).resolve().parent / "models" / "news_classifier.joblib"

_model = None  # loaded once, then reused


def load_model(path=MODEL_PATH):
    """Load the saved scikit-learn Pipeline (TF-IDF + classifier) the first time it is needed."""
    global _model
    if _model is None:
        _model = joblib.load(path)
    return _model


def _check_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a non-empty text string.")


def predict_category(text):
    """Return the predicted category (str) for one raw news article text."""
    _check_text(text)
    return str(load_model().predict([text])[0])


def predict_with_probabilities(text):
    """Return the predicted category, its confidence and the probability of every category.

    Example result:
        {"category": "Business",
         "confidence": 0.9945,
         "probabilities": {"Business": 0.9945, "Health": 0.0008, ...}}   # sorted, highest first
    """
    _check_text(text)
    model = load_model()
    probs = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda pair: pair[1], reverse=True)
    return {
        "category": str(ranked[0][0]),
        "confidence": float(ranked[0][1]),
        "probabilities": {str(label): float(p) for label, p in ranked},
    }


if __name__ == "__main__":
    article = " ".join(sys.argv[1:]) or "Global markets rise as investor confidence improves."
    result = predict_with_probabilities(article)
    print("Text      :", article)
    print("Category  :", result["category"])
    print("Confidence:", round(result["confidence"], 4))
