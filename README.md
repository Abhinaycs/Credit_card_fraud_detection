to access the app:https://creditcardfrauddetection-gt54t8vn9oqk8vzc3egmwj.streamlit.app/

````markdown
# 💳 Credit Card Fraud Detection

This project is a machine learning-based solution to detect fraudulent credit card transactions. It leverages a trained classification model to analyze transaction features and predict whether a transaction is legitimate or fraudulent.

## 🚀 Features

- Detects credit card fraud based on anonymized transaction data
- Uses a trained classification model (Logistic Regression / Decision Tree / etc.)
- Provides prediction result: Fraud or Not Fraud
- Can be integrated with a web UI (Streamlit / FastAPI + Vercel)

---

## 🧠 Model Input Format

The model expects **30 numerical features** as input, representing anonymized transaction variables from the original dataset.

### ✅ Sample Input for Testing

Use the following sample input to test your model manually or through a UI:

```plaintext
568472, -2.500645054494477, 4.117837621664271, -2.311121756279336, 2.284608455717046, -2.831977016933178,
3.0256128909721483, -4.137325184367113, -5.750089430283393, -3.48851608360109, -3.1023149712514684,
0.7808360627314328, -1.347063831116345, -2.8665702924608065, 0.17516381281764404, -2.9027627774348894,
-1.2088200289914413, -1.471347385298446, -1.6281138722088138, -1.184114736366959, 8.128054553876417,
-10.592991570463676, 8.139666944376438, 5.37531303204067, 0.10978399737293391, -1.8220363397316537,
-0.40009897375640696, -4.000998731863809, -1.177034725247462, 3055.98
````

> ℹ️ This represents a **single transaction record**, where the last value (`3055.98`) is the `Amount`.

---

## ⚙️ Installation

```bash
git clone https://github.com/Abhinaycs/Credit_card_fraud_detection.git
cd Credit_card_fraud_detection
pip install -r requirements.txt
```

---

## ▶️ How to Run

### 🧪 Run the model script

```bash
python fraud_detection.py
```

### 🖥️ (Optional) Run with Streamlit

If the project has a `streamlit_app.py`:

```bash
streamlit run streamlit_app.py
```

---

## 📦 Project Structure

```plaintext
Credit_card_fraud_detection/
│
├── model/                  # Trained models (pickle files)
├── dataset/                # Input dataset (CSV)
├── fraud_detection.py      # Main model script
├── streamlit_app.py        # (Optional) Streamlit frontend
├── requirements.txt        # Dependencies
└── README.md               # Project overview
```

---

## 🧰 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Streamlit (optional frontend)
* Pickle (for model serialization)

---

## 📫 Contact

For queries or suggestions, feel free to contact:

**Abhinay C S**
📧 Email: Abhinaycs01@gmail.com
📂 GitHub: [https://github.com/Abhinaycs](https://github.com/Abhinaycs)

---

## 📄 License

This project is open-source and available under the MIT License.

```

