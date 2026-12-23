"""Load and clean the SMS Spam Collection dataset."""

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "sms.tsv"


def load_data():
    """Return a DataFrame with columns: label (ham/spam), message, is_spam (0/1)."""
    df = pd.read_csv(DATA_FILE, sep="\t", header=None, names=["label", "message"])
    df = df.dropna()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"] != ""]
    # Exact duplicates would leak between train and test, so keep only one copy.
    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    df["is_spam"] = (df["label"] == "spam").astype(int)
    return df
