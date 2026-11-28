"""Train the soft-voting ensemble on the Credit Card Fraud Detection Dataset 2023.

    python train_model.py path/to/creditcard_2023.csv

Fixes compared with the original notebook:
  * the `id` column is dropped - it is a row number, and on its own it predicts the label
    with ~99.9% accuracy, so a model using it learns row order instead of fraud patterns
  * the test split is made FIRST; the scaler is fitted on the training split only
  * no SMOTE: this dataset is already balanced 50/50
Writes voting_classifier_model.pkl, scaler.pkl, metrics.json and docs/images/*.png
"""
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

path = sys.argv[1] if len(sys.argv) > 1 else "creditcard_2023.csv"
df = pd.read_csv(path)
X, y = df[FEATURES], df["Class"]
print(f"{len(df):,} transactions, fraud share {y.mean():.1%}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = MinMaxScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

members = {
    "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random forest": RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1, random_state=42),
    "Gradient boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
}
ensemble = VotingClassifier(estimators=[(k, v) for k, v in members.items()], voting="soft", n_jobs=-1)
ensemble.fit(X_train_s, y_train)


def scores(model):
    pred = model.predict(X_test_s)
    prob = model.predict_proba(X_test_s)[:, 1]
    return {"accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred), "roc_auc": roc_auc_score(y_test, prob)}


results = {name: scores(est) for name, est in zip(members, ensemble.estimators_)}
results["Soft-voting ensemble"] = scores(ensemble)
for name, s in results.items():
    print(f"{name:22s} " + "  ".join(f"{k} {v:.4f}" for k, v in s.items()))

os.makedirs("docs/images", exist_ok=True)
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_estimator(ensemble, X_test_s, y_test, display_labels=["Genuine", "Fraud"],
                                      cmap="Blues", colorbar=False, values_format=",", ax=ax)
ax.set_title(f"Ensemble on {len(y_test):,} held-out transactions")
fig.tight_layout(); fig.savefig("docs/images/confusion_matrix.png", dpi=150)

names = list(results)
fig, ax = plt.subplots(figsize=(7, 3.2))
vals = [results[n]["f1"] for n in names]
ax.barh(names, vals, color=["#999999"] * (len(names) - 1) + ["#2a6fdb"])
lo = min(vals) - 0.02
ax.set_xlim(lo, 1.0)
for i, v in enumerate(vals):
    ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9)
ax.set_xlabel("F1 score on held-out test set (axis does not start at 0)")
fig.tight_layout(); fig.savefig("docs/images/model_comparison.png", dpi=150)

with open("voting_classifier_model.pkl", "wb") as f:
    pickle.dump(ensemble, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("metrics.json", "w") as f:
    json.dump({"features": FEATURES, "test_rows": int(len(y_test)),
               "results": {k: {m: round(v, 4) for m, v in s.items()} for k, s in results.items()}}, f, indent=2)
print("Saved voting_classifier_model.pkl, scaler.pkl, metrics.json")
