# AI-Powered Spam Detector

**Programming for AI (PAI) – Project 2: scikit-learn ML Pipeline**

> **Project statement:** Build an end-to-end scikit-learn Pipeline combining preprocessing and a model, with cross-validated hyperparameter search, evaluated on a held-out test set.

## Introduction
Spam messages waste time and are often scams. This project builds an AI-powered spam detector that classifies SMS messages as **spam** or **ham** (not spam). Everything — preprocessing, feature creation and the classifier — lives inside one scikit-learn `Pipeline`, tuned with cross-validated grid search and finally evaluated once on a held-out test set. A Streamlit web app lets anyone try the model.

## Data
SMS Spam Collection (5,574 labelled messages; 5,158 unique after removing duplicates, 642 of them spam).
Source: https://github.com/justmarkham/pycon-2016-tutorial (file `data/sms.tsv`, originally from the UCI repository).

## How the requirements are met

| Requirement | Where |
|---|---|
| End-to-end `Pipeline` | `pipeline.py` → `Pipeline([preprocess, clf])` |
| Preprocessing | `ColumnTransformer`: `TfidfVectorizer` on text + message statistics (`FunctionTransformer` → `MaxAbsScaler`) |
| Model | Logistic Regression / Linear SVM / Multinomial Naive Bayes (chosen by the search) |
| Cross-validated hyperparameter search | `GridSearchCV`, 5-fold `StratifiedKFold`, scoring = F1 on spam (`train.py`) |
| Held-out test set | 80/20 stratified split; test set used once, after tuning (`train.py`) |
| Web app | `app.py` (Streamlit) |

## Project Steps
1. **Load & clean** (`data_loader.py`): drop empty rows and exact duplicates (avoids train/test leakage).
2. **Split**: 80% train / 20% test, stratified, `random_state=42`.
3. **Pipeline** (`pipeline.py`, `features.py`): TF-IDF words + 8 numeric clues (length, word count, digit ratio, capital ratio, `!` count, has URL, has money, has long number) → classifier.
4. **Tune** (`train.py`): `GridSearchCV` searches TF-IDF settings (`ngram_range`, `min_df`) **and** the model type with its own hyperparameters (`C` or `alpha`) — 36 combinations × 5 folds.
5. **Evaluate**: classification report, confusion matrix, ROC and Precision-Recall curves on the unseen test set.
6. **Save & serve**: model saved with `joblib`; `app.py` loads it for live predictions.

## Results (held-out test set, 1,032 messages)

| Metric | Score |
|---|---|
| Accuracy | 99.03% |
| Precision (spam) | 97.58% |
| Recall (spam) | 94.53% |
| F1 (spam) | 0.960 |
| ROC-AUC | 0.996 |

Best model: **Multinomial Naive Bayes** (`alpha=0.01`, `min_df=2`, unigrams), mean 5-fold CV F1 = 0.960 — very close to the test F1, so the model is not overfitted.
Only 3 normal messages were flagged as spam and 7 spam messages were missed.

## Files

| File | Purpose |
|---|---|
| `data_loader.py` | Loads and cleans the dataset |
| `features.py` | Custom numeric text features |
| `pipeline.py` | Pipeline + hyperparameter grid |
| `train.py` | Split, cross-validated search, evaluation, charts, saving |
| `predict.py` | Loads the model and classifies messages |
| `app.py` | Streamlit web app |
| `data/sms.tsv` | Dataset |
| `model/spam_pipeline.joblib` | Trained pipeline |
| `output/` | Metrics, report, CV results, charts, misclassified examples |

## Run it

```bash
python -m pip install -r requirements.txt
python train.py                  # optional: retrains and rewrites model/ and output/
python predict.py                # quick command-line demo
python -m streamlit run app.py   # web app at http://localhost:8501
```

## GitHub and Deployment
1. Upload all files (including `model/`, `data/` and `output/`) to a public GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect the repository.
3. Choose branch `main` and main file `app.py`, then deploy and copy the URL.

If the server's scikit-learn version cannot open the saved model, `predict.py` automatically retrains it, so the app still works.

## Limitations
- Trained on English SMS from ~2005; modern spam (crypto, delivery scams) may be missed.
- Recall (94.5%) is lower than precision, so some spam still gets through.

## Libraries Used
scikit-learn, pandas, NumPy, Matplotlib, joblib, Streamlit
