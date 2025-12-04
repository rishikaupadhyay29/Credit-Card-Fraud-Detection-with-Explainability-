# 🛡️ Credit Card Fraud Detection with Explainability (XAI)

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![Model](https://img.shields.io/badge/Model-XGBoost-success.svg)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-purple.svg)
![Status](https://img.shields.io/badge/Status-Active-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

A complete end-to-end machine learning project focused on detecting fraudulent credit card transactions while ensuring interpretability using **Explainable AI (SHAP)**.  
The system simulates real-world financial fraud behavior using a highly imbalanced synthetic dataset and progressively evolves through multiple modeling phases: baseline → advanced models → imbalance strategies → explainability → deployment.

---

## 📚 Table of Contents

- Overview
- Dataset Strategy
- Project Pipeline
- Modeling Approach
- Explainability (XAI)
- Results
- Installation
- Folder Structure
- Future Enhancements
- License
- Author

---

## 🔍 Overview

Fraud detection is challenging because fraudulent transactions represent less than **1% of real data**, making typical accuracy metrics meaningless.

This project focuses on:

✔ Handling severe class imbalance  
✔ Comparing baseline and advanced ML models  
✔ Applying proper ML evaluation strategies  
✔ Making predictions explainable for compliance and trust  
✔ Building toward real-world deployability  

---

## 🧪 Dataset Strategy

Instead of starting with real Kaggle financial data, the project uses a **synthetic dataset** generated using `make_classification()` with a **0.5% fraud rate.**

This allowed:

- Controlled experimentation  
- Pipeline development  
- Faster iteration  
- Avoiding premature model bias  

Eventually, the project will benchmark with the Kaggle Fraud dataset.

Synthetic data generation snippet:

```python
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=150000,
    n_features=30,
    n_informative=5,
    n_redundant=2,
    weights=[0.995],  # approximately 0.5% fraud
    random_state=42
)
```
---

## 🛠 Project Phases
| Phase   | Objective                                                   | Status      |
| ------- | ----------------------------------------------------------- | ----------- |
| Phase 1 | Data generation + Baseline Logistic Regression              | ✅ Completed |
| Phase 2 | XGBoost / LightGBM experimentation                          | ✅ Completed |
| Phase 3 | Imbalance handling (SMOTE, class weights, threshold tuning) | ✅ Completed |
| Phase 4 | Explainability with SHAP                                    | ✅ Completed |
| Phase 5 | Deployment (Streamlit UI for Predict + Explain)             | 🚧 Upcoming |

---
## ⚙️ Modeling Approach

This project evaluates multiple models to determine the most effective algorithm for detecting rare fraud cases in an imbalanced dataset.

### 🔹 Baseline Model
- Logistic Regression  
- Used as the starting point to establish a performance benchmark  
- Applied class weighting to handle imbalance  
- Results used to compare improvements from advanced models

### 🔹 Advanced Models Tested
- Random Forest  
- LightGBM  
- **XGBoost (Best Performing Model)**  
These models were selected because tree-based algorithms typically perform well on structured financial data.

### 🔹 Imbalance Handling Strategies

Imbalanced data is the main challenge in fraud detection. The following strategies were tested:

| Technique | Purpose | Notes |
|----------|---------|-------|
| Class Weights | Penalize misclassification of fraud class | Best for first model attempts |
| SMOTE Oversampling | Create synthetic fraud samples | Applied **only to training split** |
| Threshold Tuning | Adjust decision cutoff instead of using 0.5 | Optimized using Precision-Recall curve |
| Ensemble Voting *(optional)* | Combine multiple models | Future work |

### 🔹 Evaluation Metrics

Accuracy is misleading due to dataset imbalance. Instead, these metrics were used:

- Precision
- Recall
- F1-Score
- Precision-Recall AUC (Primary Metric)
- Recall @ Fixed False Positive Rate

> 📌 Key Insight:  
> A classifier predicting everything as "Not Fraud" can achieve >99% accuracy, so accuracy is not meaningful for this problem.

---

## 📈 Explainability (XAI with SHAP)
SHAP was used for transparency, compliance, and debugging model behavior.

Types of explanations generated:

| Plot Type       | Purpose                       |
| --------------- | ----------------------------- |
| Summary Plot    | Global feature contribution   |
| Dependence Plot | Feature interaction discovery |
| Waterfall Plot  | Per-transaction breakdown     |
| Force Plot      | Analyst-friendly reasoning    |

---
## 📊 Results (Example Formatting)
| Model               | Technique                        | F1 (Fraud) | PR-AUC   | Notes            |
| ------------------- | -------------------------------- | ---------- | -------- | ---------------- |
| Logistic Regression | Class Weights                    | 0.xx       | 0.xx     | Baseline         |
| Random Forest       | Tuning + SMOTE                   | 0.xx       | 0.xx     | Improved recall  |
| XGBoost             | Class Weights + Threshold Tuning | **0.xx**   | **0.xx** | Best performance |

---
## 📂 Folder Structure
credit-card-fraud-xai/
│
├── app.py                        # Streamlit UI (optional)
├── requirements.txt
├── images/                       # SHAP + metrics screenshots
├── notebooks/                    # Experiments + iterations
├── models/                       # Saved models (ignored in repo)
├── src/                          # Pipeline scripts
└── README.md

---
## 🚀 Installation & Running

### 1️⃣ Create and activate environment

```sh
python -m venv venv
venv\Scripts\activate  # Windows
```

### 2️⃣ Install dependencies

```sh
pip install -r requirements.txt
```

### 3️⃣ (Optional) Run Streamlit App

```sh
streamlit run app.py
```

---

## 🌍 Deployment Plans

- Create lightweight Streamlit UI for prediction + SHAP visualization  
- Deploy API version using **FastAPI**
- Optional: containerize using **Docker**
- Optional cloud deployment options:
  - **Render**
  - **Railway**
  - **HuggingFace Spaces**
  - **AWS Lambda + API Gateway (later)**

---

---

## 🔮 Future Enhancements

Planned improvements to extend the project:

- 📌 Benchmark with the **Kaggle Credit Card Fraud Dataset**
- 🏗️ Build a **FastAPI endpoint** for real-time inference
- 🧠 Add **AutoML experiments** (Optuna tuning, feature selection)
- 🌐 Deploy the model using:
  - Streamlit Cloud
  - HuggingFace Spaces
  - Render / Railway
- 📊 Add **model drift monitoring**
- 🧾 Generate **human-readable SHAP explanations** (compliance reports)
- 🧪 Experiment with anomaly detection models:
  - Isolation Forest
  - Autoencoders
  - One-Class SVM

---

## 🧾 License

This project is licensed under the **MIT License**.

You are free to use, modify, and distribute this work for personal or commercial purposes as long as the original license is included.

---

## 👤 Author

**Rishika Upadhyay**  
📍 Machine Learning & Data Science Enthusiast  
📩 Open for Collaboration & Internship Opportunities  

⭐ If you found this helpful or interesting, please consider giving the repository a **star!**

---
