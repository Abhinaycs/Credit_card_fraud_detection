"""Streamlit app: credit card fraud detection with a soft-voting ensemble.

Input features: V1-V28 (anonymised PCA components) and Amount - 29 values per transaction.
"""
import pickle

import numpy as np
import pandas as pd
import streamlit as st

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")


@st.cache_resource
def load_artifacts():
    with open("voting_classifier_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


@st.cache_data
def load_examples():
    return pd.read_csv("sample_data/sample_transactions.csv")


model, scaler = load_artifacts()
examples = load_examples()


def predict(df: pd.DataFrame) -> pd.DataFrame:
    X = scaler.transform(df[FEATURES])
    prob = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["fraud_probability"] = prob.round(4)
    out["prediction"] = np.where(prob >= 0.5, "Fraudulent", "Genuine")
    return out


st.title("💳 Credit Card Fraud Detection")
st.caption("Soft-voting ensemble of Logistic Regression, Random Forest, Gradient Boosting and AdaBoost "
           "trained on 454,904 transactions.")

single, batch = st.tabs(["Check one transaction", "Check a CSV file"])

with single:
    st.write("Paste the **29 values** in order `V1, V2, …, V28, Amount`, or load an example.")
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Example: genuine"):
        st.session_state.values = ", ".join(map(str, examples[examples.Class == 0].iloc[0][FEATURES].tolist()))
    if c2.button("Example: fraud"):
        st.session_state.values = ", ".join(map(str, examples[examples.Class == 1].iloc[0][FEATURES].tolist()))
    text = st.text_area("Feature values", key="values", height=110)

    if text.strip():
        try:
            values = [float(v) for v in text.replace("\n", ",").split(",") if v.strip()]
        except ValueError:
            st.error("Every value must be a number, separated by commas.")
        else:
            if len(values) != len(FEATURES):
                st.error(f"Expected {len(FEATURES)} values (V1-V28 and Amount), got {len(values)}.")
            else:
                res = predict(pd.DataFrame([values], columns=FEATURES)).iloc[0]
                m1, m2 = st.columns(2)
                m1.metric("Prediction", res["prediction"])
                m2.metric("Fraud probability", f"{res['fraud_probability']:.1%}")
                if res["prediction"] == "Fraudulent":
                    st.error("This transaction looks fraudulent.")
                else:
                    st.success("This transaction looks genuine.")

with batch:
    st.write("Upload a CSV with columns `V1`–`V28` and `Amount` (a `Class` column is optional and used for scoring).")
    st.download_button("Download a sample CSV", examples.to_csv(index=False), "sample_transactions.csv", "text/csv")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        df = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            out = predict(df)
            k1, k2, k3 = st.columns(3)
            k1.metric("Transactions", f"{len(out):,}")
            k2.metric("Flagged as fraud", f"{(out.prediction == 'Fraudulent').sum():,}")
            if "Class" in out.columns:
                acc = ((out.prediction == "Fraudulent").astype(int) == out["Class"]).mean()
                k3.metric("Accuracy vs. Class column", f"{acc:.1%}")
            st.dataframe(out[["prediction", "fraud_probability", "Amount"] + (["Class"] if "Class" in out else [])],
                         use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False), "fraud_predictions.csv", "text/csv")
