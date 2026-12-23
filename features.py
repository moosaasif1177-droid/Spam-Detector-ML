"""Custom feature code used inside the scikit-learn Pipeline.

Kept in its own module so the saved model (joblib) can always be loaded again.
"""

import re

import numpy as np

URL_RE = re.compile(r"(http\S+|www\.\S+)", re.IGNORECASE)
MONEY_RE = re.compile(r"[$£€]\s?\d+|\d+\s?(?:p|pounds|usd)\b", re.IGNORECASE)
PHONE_RE = re.compile(r"\b\d{5,}\b")

STAT_NAMES = [
    "length",
    "word_count",
    "digit_ratio",
    "upper_ratio",
    "exclamations",
    "has_url",
    "has_money",
    "has_long_number",
]


def text_stats(texts):
    """Turn a list of messages into a small numeric table (one row per message)."""
    rows = []
    for text in texts:
        text = str(text)
        n = max(len(text), 1)
        rows.append(
            [
                len(text),
                len(text.split()),
                sum(c.isdigit() for c in text) / n,
                sum(c.isupper() for c in text) / n,
                text.count("!"),
                int(bool(URL_RE.search(text))),
                int(bool(MONEY_RE.search(text))),
                int(bool(PHONE_RE.search(text))),
            ]
        )
    return np.array(rows, dtype=float)
