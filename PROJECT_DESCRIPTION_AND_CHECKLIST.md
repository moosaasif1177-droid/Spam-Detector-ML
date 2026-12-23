# Submission text (paste into box 1: "Project description & checklist")

**Project 2: AI-Powered Spam Detector (scikit-learn ML Pipeline)**

**Problem:** Spam and scam text messages waste time and can cause fraud. We want a model that automatically classifies an SMS as spam or ham.

**Data:** SMS Spam Collection — 5,574 labelled messages (5,158 unique after removing duplicates; 642 spam, ~12%).

**What we built:** One end-to-end scikit-learn `Pipeline` with a `ColumnTransformer` for preprocessing (TF-IDF on the words + 8 scaled numeric message statistics such as length, digit ratio, capitals, "!" count, URL/money/long-number flags) followed by a classifier. A `GridSearchCV` with 5-fold stratified cross-validation (scored by F1 on the spam class) searched TF-IDF settings and three model families (Logistic Regression, Linear SVM, Multinomial Naive Bayes) with their hyperparameters. The best pipeline (Multinomial Naive Bayes) was evaluated once on a held-out 20% test set: accuracy 99.0%, spam precision 97.6%, recall 94.5%, F1 0.960, ROC-AUC 0.996. The model is served in a Streamlit web app that classifies single messages or uploaded CSV files.

**Checklist**
- [x] End-to-end scikit-learn Pipeline (preprocessing + model in one object)
- [x] Preprocessing inside the pipeline (TF-IDF, custom features, scaling)
- [x] Cross-validated hyperparameter search (GridSearchCV, 5-fold stratified)
- [x] Held-out test set used only once for final evaluation
- [x] Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- [x] Duplicate removal to avoid data leakage
- [x] Trained model saved with joblib
- [x] Web app (Streamlit) with live predictions
- [x] README with run instructions
- [x] Code on GitHub
