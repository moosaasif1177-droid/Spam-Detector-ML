"""Load the saved pipeline and classify messages."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_FILE = Path(__file__).parent / "model" / "spam_pipeline.joblib"


def load_model():
    """Load the saved model; if it can't be loaded (e.g. different scikit-learn
    version on the server) train a fresh one so the app always works."""
    try:
        return joblib.load(MODEL_FILE)
    except Exception:
        from train import fit_best_model
        from data_loader import load_data

        search, *_ = fit_best_model(load_data())
        return search.best_estimator_


def spam_probability(model, message):
    """Return a spam probability between 0 and 1 for one message."""
    X = pd.DataFrame({"message": [message]})
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X)[0, 1])
    score = float(model.decision_function(X)[0])  # e.g. LinearSVC
    return float(1 / (1 + np.exp(-2 * score)))


def classify(model, message):
    prob = spam_probability(model, message)
    return ("spam" if prob >= 0.5 else "ham"), prob


if __name__ == "__main__":
    m = load_model()
    for text in [
        "WINNER!! You have won a £1000 prize. Call 09061701461 now to claim!",
        "Hey, are we still meeting for lunch tomorrow?",
    ]:
        label, p = classify(m, text)
        print(f"{label.upper():5} ({p:.1%})  {text}")
