"""Builds the scikit-learn Pipeline and the hyperparameter search grid."""

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC

from features import text_stats


def build_pipeline():
    """Preprocessing (TF-IDF text + scaled message statistics) followed by a model."""
    preprocessing = ColumnTransformer(
        transformers=[
            # 1) the words of the message
            ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode"), "message"),
            # 2) simple numeric clues (length, digits, '!' ...) scaled to [-1, 1]
            (
                "stats",
                Pipeline(
                    [
                        ("extract", FunctionTransformer(text_stats)),
                        ("scale", MaxAbsScaler()),
                    ]
                ),
                "message",
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessing),
            ("clf", LogisticRegression(max_iter=2000)),  # replaced by the grid search
        ]
    )


def build_param_grid():
    """Grid searched with cross-validation: TF-IDF settings AND which model to use."""
    tfidf_grid = {
        "preprocess__tfidf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__tfidf__min_df": [1, 2],
        "preprocess__tfidf__sublinear_tf": [True],
    }
    return [
        {
            **tfidf_grid,
            "clf": [LogisticRegression(max_iter=2000, class_weight="balanced")],
            "clf__C": [1, 10, 100],
        },
        {
            **tfidf_grid,
            "clf": [LinearSVC(class_weight="balanced")],
            "clf__C": [0.1, 1, 10],
        },
        {
            **tfidf_grid,
            "clf": [MultinomialNB()],
            "clf__alpha": [0.01, 0.1, 1.0],
        },
    ]
