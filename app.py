"""AI-powered spam detector - Streamlit web app."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import classify, load_model

OUTPUT = Path(__file__).parent / "output"

st.set_page_config(page_title="AI Spam Detector", page_icon="🛡️", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


model = get_model()
metrics = json.loads((OUTPUT / "metrics.json").read_text())

st.title("🛡️ AI-Powered Spam Detector")
st.write(
    "A scikit-learn Pipeline (TF-IDF + message statistics + a tuned classifier) "
    "trained on the SMS Spam Collection. Type or paste a message to check it."
)

tab_try, tab_results, tab_about = st.tabs(["Try it", "Model results", "About the pipeline"])

EXAMPLES = {
    "Prize scam": "WINNER!! You have been selected for a £1000 cash prize. Call 09061701461 now to claim. Claim code KL341.",
    "Friendly message": "Hey, are we still meeting for lunch tomorrow? Let me know what time works.",
    "Free offer": "FREE entry in our weekly competition! Text WIN to 80086 to receive your reward. T&Cs apply.",
    "Normal reminder": "Don't forget to submit the lab report before midnight tonight.",
}

with tab_try:
    choice = st.selectbox("Load an example (optional)", ["—"] + list(EXAMPLES))
    default = EXAMPLES.get(choice, "")
    message = st.text_area("Message", value=default, height=140, key=f"msg_{choice}")

    if st.button("Check message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            label, prob = classify(model, message)
            if label == "spam":
                st.error(f"🚨 SPAM  —  {prob:.1%} spam probability")
            else:
                st.success(f"✅ Not spam (ham)  —  {1 - prob:.1%} confidence")
            st.progress(min(max(prob, 0.0), 1.0), text=f"Spam probability: {prob:.1%}")

    st.subheader("Check many messages at once")
    uploaded = st.file_uploader("Upload a CSV with a 'message' column", type="csv")
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        if "message" not in batch.columns:
            st.error("The CSV needs a column named 'message'.")
        else:
            results = [classify(model, str(m)) for m in batch["message"]]
            batch["prediction"] = [r[0] for r in results]
            batch["spam_probability"] = [round(r[1], 4) for r in results]
            st.dataframe(batch, hide_index=True, use_container_width=True)
            st.download_button(
                "Download predictions",
                batch.to_csv(index=False),
                file_name="predictions.csv",
                mime="text/csv",
            )

with tab_results:
    st.subheader("Held-out test set performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['test_accuracy']:.2%}")
    c2.metric("Precision", f"{metrics['test_precision']:.2%}")
    c3.metric("Recall", f"{metrics['test_recall']:.2%}")
    c4.metric("F1 (spam)", f"{metrics['test_f1']:.3f}")
    st.caption(
        f"Best model: **{metrics['best_model']}** · mean 5-fold CV F1 = {metrics['cv_f1_mean']} · "
        f"trained on {metrics['n_train']} messages, tested on {metrics['n_test']} unseen messages."
    )
    st.write("**Best hyperparameters:**", metrics["best_params"])

    charts = [
        ("Confusion matrix", "confusion_matrix.png"),
        ("ROC and Precision-Recall curves", "roc_pr_curves.png"),
        ("Model comparison", "model_comparison.png"),
        ("Strongest features", "top_features.png"),
        ("Class distribution", "class_distribution.png"),
    ]
    for title, name in charts:
        if (OUTPUT / name).exists():
            st.subheader(title)
            st.image(str(OUTPUT / name))

    with st.expander("Full cross-validation results"):
        st.dataframe(pd.read_csv(OUTPUT / "cv_results.csv"), hide_index=True)

with tab_about:
    st.markdown(
        """
**Pipeline**

1. `ColumnTransformer` preprocessing
   - `TfidfVectorizer` on the message words
   - message statistics (length, digits, capitals, `!`, URL, money, long numbers) → `MaxAbsScaler`
2. Classifier (chosen by the search): Logistic Regression, Linear SVM or Multinomial Naive Bayes

**Training**

- 80/20 stratified train/test split; the test set is used **once** at the end
- `GridSearchCV` with 5-fold stratified cross-validation on the training set
- Scored with F1 on the spam class (the data is imbalanced, so accuracy alone misleads)
- Exact duplicate messages removed before splitting to avoid leakage
"""
    )
