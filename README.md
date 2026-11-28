# Credit Card Fraud Detection — Ensemble Learning

A soft-voting ensemble (Logistic Regression + Random Forest + Gradient Boosting + AdaBoost) that flags fraudulent card transactions, trained on **568,630 transactions** from the *Credit Card Fraud Detection Dataset 2023*, served as a Streamlit app.

**Live app:** https://creditcardfrauddetection-gt54t8vn9oqk8vzc3egmwj.streamlit.app/

| Check one transaction | Check a whole CSV |
|---|---|
| ![Single](docs/images/app_single.jpg) | ![Batch](docs/images/app_batch.jpg) |

---

## Results

Held-out test set: **113,726 transactions** (20%, stratified), never seen in training.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Soft-voting ensemble** (used by the app) | **0.9861** | **0.9945** | **0.9775** | **0.9859** | **0.9996** |
| Random forest | 0.9996 | 0.9994 | 0.9997 | 0.9996 | 1.0000 |
| Gradient boosting | 0.9792 | 0.9885 | 0.9697 | 0.9790 | 0.9986 |
| AdaBoost | 0.9630 | 0.9746 | 0.9508 | 0.9625 | 0.9944 |
| Logistic regression | 0.9616 | 0.9808 | 0.9417 | 0.9608 | 0.9925 |

| Model comparison (F1) | Ensemble confusion matrix |
|---|---|
| ![Comparison](docs/images/model_comparison.png) | ![Confusion matrix](docs/images/confusion_matrix.png) |

**Reading the results:** the random forest alone is the strongest model. Soft voting averages its near-certain probabilities with three weaker models, which pulls the ensemble down slightly. For production, the random forest on its own (or a weighted vote) would be the better choice. The ensemble is kept here because comparing ensemble learning against single models is the point of the project.

---

## How it works

```mermaid
flowchart LR
    A[creditcard_2023.csv<br/>568,630 rows, 50% fraud] --> B[Keep V1-V28 + Amount<br/>drop id]
    B --> C[Stratified split<br/>80% train / 20% test]
    C -->|train| D[MinMaxScaler fit]
    D --> E[Train 4 models]
    E --> F[Soft voting<br/>average probabilities]
    C -->|test| G[Scale with train scaler]
    G --> H[Evaluate every model]
    F --> H
    F --> I[(voting_classifier_model.pkl<br/>scaler.pkl)]
```

```mermaid
flowchart LR
    U[User] -->|29 values or CSV| V{Valid?}
    V -- no --> E[Clear error message]
    V -- yes --> S[Scale] --> M[Ensemble predict_proba]
    M --> R[Fraudulent / Genuine<br/>+ probability]
    R -->|CSV| T[Table, counts,<br/>accuracy if Class given,<br/>download]
```

### Why the `id` column is dropped

The dataset's `id` is just a row number, yet on its own it predicts the label with **99.9% accuracy**, because of how the rows are ordered in the file. A model that uses it learns row order, not fraud patterns, and cannot work on a real transaction that has no such id. The first version used `id` as one of its 30 inputs. This version uses only the 28 anonymised PCA features and the amount.

### Other corrections
- The train/test split now happens **before** any fitting, so the scaler never sees test rows.
- **No SMOTE:** this dataset is already balanced 50/50, so oversampling only added synthetic rows that leaked into the test set.

---

## Run it

```bash
git clone https://github.com/Abhinaycs/Credit_card_fraud_detection.git
cd Credit_card_fraud_detection
pip install -r requirements.txt
streamlit run app1.py
```

Try the **Example: fraud / Example: genuine** buttons, or upload `sample_data/sample_transactions.csv` (10 fraud + 10 genuine rows; they come from the same public dataset, so they are a demo, not an independent test).

### Retrain

Download `creditcard_2023.csv` from [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023), then:

```bash
python train_model.py path/to/creditcard_2023.csv
```

This writes the model, scaler, `metrics.json` and the charts in `docs/images/`. It takes about 30–40 minutes on a laptop CPU, mostly for gradient boosting.

---

## Project structure

```
├── app1.py                       # Streamlit app: single transaction + CSV batch
├── train_model.py                # Reproducible training and evaluation
├── voting_classifier_model.pkl   # Trained ensemble
├── scaler.pkl                    # MinMaxScaler fitted on the training split
├── metrics.json                  # Test-set scores for every model
├── sample_data/                  # 20 example transactions
├── Major_project_D1.ipynb        # Original exploration notebook (ensemble + neural network)
├── Major_project[F].ipynb
└── docs/images/                  # Charts and screenshots
```

## Tech stack

Python · scikit-learn · pandas · NumPy · Streamlit · Matplotlib
