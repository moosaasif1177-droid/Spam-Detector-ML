"""Train, tune and evaluate the spam detector.

Steps
1. Load + clean data
2. Hold out 20% as a TEST set (never touched during tuning)
3. GridSearchCV (5-fold stratified cross-validation) on the training part only
4. Evaluate the best pipeline once on the held-out test set
5. Save the model, metrics and charts
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from data_loader import load_data
from features import STAT_NAMES
from pipeline import build_param_grid, build_pipeline

BASE = Path(__file__).parent
OUTPUT = BASE / "output"
MODEL_FILE = BASE / "model" / "spam_pipeline.joblib"
RANDOM_STATE = 42


def spam_score(model, texts):
    """Spam score for ROC/PR curves (probability if available, else decision value)."""
    X = pd.DataFrame({"message": list(texts)})
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def fit_best_model(df):
    """Split, run the cross-validated search and return everything we need."""
    X = df[["message"]]
    y = df["is_spam"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        build_pipeline(),
        build_param_grid(),
        scoring="f1",  # spam is the minority class, so accuracy alone would mislead
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    return search, X_train, X_test, y_train, y_test


def make_charts(df, search, X_test, y_test, y_pred):
    OUTPUT.mkdir(exist_ok=True)
    model = search.best_estimator_

    # 1. class balance
    counts = df["label"].value_counts()
    plt.figure(figsize=(5, 4))
    bars = plt.bar(counts.index, counts.values, color=["#4c78a8", "#e45756"])
    plt.bar_label(bars)
    plt.title("Messages per class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT / "class_distribution.png", dpi=150)
    plt.close()

    # 2. confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["ham", "spam"], cmap="Blues", ax=ax
    )
    ax.set_title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(OUTPUT / "confusion_matrix.png", dpi=150)
    plt.close()

    # 3. ROC + precision-recall
    scores = spam_score(model, X_test["message"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_test, scores, ax=axes[0])
    axes[0].set_title("ROC curve (test set)")
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axes[1])
    axes[1].set_title("Precision-Recall curve (test set)")
    plt.tight_layout()
    plt.savefig(OUTPUT / "roc_pr_curves.png", dpi=150)
    plt.close()

    # 4. model comparison (best CV F1 per algorithm)
    res = pd.DataFrame(search.cv_results_)
    res["model"] = res["param_clf"].apply(lambda m: type(m).__name__)
    best_per_model = res.groupby("model")["mean_test_score"].max().sort_values()
    plt.figure(figsize=(7, 3.5))
    bars = plt.barh(best_per_model.index, best_per_model.values, color="#72b7b2")
    plt.bar_label(bars, fmt="%.4f", padding=3)
    plt.xlim(max(0, best_per_model.min() - 0.05), 1.0)
    plt.xlabel("Best mean cross-validated F1")
    plt.title("Model comparison (5-fold CV)")
    plt.tight_layout()
    plt.savefig(OUTPUT / "model_comparison.png", dpi=150)
    plt.close()

    # 5. most influential words (linear models and Naive Bayes)
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_") or hasattr(clf, "feature_log_prob_"):
        pre = model.named_steps["preprocess"]
        words = list(pre.named_transformers_["tfidf"].get_feature_names_out())
        names = words + STAT_NAMES
        if hasattr(clf, "coef_"):
            coefs = clf.coef_.ravel()
        else:  # Naive Bayes: how much more likely is the feature in spam than ham
            coefs = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        top_spam = np.argsort(coefs)[-12:]
        top_ham = np.argsort(coefs)[:12]
        idx = np.concatenate([top_ham, top_spam])
        plt.figure(figsize=(7, 6))
        plt.barh(
            [names[i] for i in idx],
            coefs[idx],
            color=["#4c78a8"] * 12 + ["#e45756"] * 12,
        )
        plt.title("Strongest features (red = spam, blue = ham)")
        plt.tight_layout()
        plt.savefig(OUTPUT / "top_features.png", dpi=150)
        plt.close()


def main():
    OUTPUT.mkdir(exist_ok=True)
    MODEL_FILE.parent.mkdir(exist_ok=True)

    print("1. Loading data...")
    df = load_data()
    print(f"   {len(df)} unique messages ({int(df['is_spam'].sum())} spam)")

    print("2-3. Splitting and running cross-validated grid search...")
    search, X_train, X_test, y_train, y_test = fit_best_model(df)
    model = search.best_estimator_
    best_name = type(model.named_steps["clf"]).__name__
    print(f"   Best model: {best_name}")
    print(f"   Best params: { {k: v for k, v in search.best_params_.items() if k != 'clf'} }")
    print(f"   Best CV F1: {search.best_score_:.4f}")

    print("4. Evaluating on the held-out test set...")
    y_pred = model.predict(X_test)
    scores = spam_score(model, X_test["message"])
    metrics = {
        "best_model": best_name,
        "best_params": {k: str(v) for k, v in search.best_params_.items() if k != "clf"},
        "cv_f1_mean": round(float(search.best_score_), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_recall": round(recall_score(y_test, y_pred), 4),
        "test_f1": round(f1_score(y_test, y_pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, scores), 4),
        "test_avg_precision": round(average_precision_score(y_test, scores), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    print(json.dumps(metrics, indent=2))

    print("5. Saving model, results and charts...")
    joblib.dump(model, MODEL_FILE)
    with open(OUTPUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    cv = pd.DataFrame(search.cv_results_)
    cv["model"] = cv["param_clf"].apply(lambda m: type(m).__name__)
    cv = cv[["model", "params", "mean_test_score", "std_test_score", "rank_test_score"]]
    cv["params"] = cv["params"].apply(
        lambda p: {k: v for k, v in p.items() if k != "clf"}
    )
    cv.sort_values("rank_test_score").to_csv(OUTPUT / "cv_results.csv", index=False)

    with open(OUTPUT / "evaluation_report.txt", "w") as f:
        f.write("SPAM DETECTOR - EVALUATION REPORT\n" + "=" * 40 + "\n\n")
        f.write(f"Messages: train={len(X_train)}, test={len(X_test)}\n")
        f.write(f"Best model: {best_name}\n")
        f.write(f"Best parameters: {metrics['best_params']}\n")
        f.write(f"Mean 5-fold CV F1 (train only): {metrics['cv_f1_mean']}\n\n")
        f.write("Held-out test set results\n" + "-" * 40 + "\n")
        f.write(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4))
        f.write(f"\nROC-AUC: {metrics['test_roc_auc']}\n")
        f.write(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}\n")

    make_charts(df, search, X_test, y_test, y_pred)

    # a few wrongly classified messages are useful for the report / viva
    wrong = X_test.assign(actual=y_test.values, predicted=y_pred)
    wrong = wrong[wrong["actual"] != wrong["predicted"]]
    wrong.to_csv(OUTPUT / "misclassified_examples.csv", index=False)
    print("Done. Run:  python -m streamlit run app.py")


if __name__ == "__main__":
    main()
