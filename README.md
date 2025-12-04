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

- [Overview](#-overview)
- [Dataset Strategy](#-dataset-strategy)
- [Project Pipeline](#-project-pipeline)
- [Modeling Approach](#-modeling-approach)
- [Explainability (XAI)](#-explainability-xai)
- [Results](#-results)
- [Installation](#-installation)
- [Folder Structure](#-folder-structure)
- [Future Enhancements](#-future-enhancements)
- [License](#-license)
- [Author](#-author)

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

---

## **🧱 Project Pipeline**
| Phase       | Description                                                  | Status         |
| ----------- | ------------------------------------------------------------ | -------------- |
| **Phase 1** | Baseline model (Logistic Regression)                         | ✅ Done         |
| **Phase 2** | Advanced modeling (XGBoost, LightGBM)                        | ✅ Done         |
| **Phase 3** | Imbalanced learning (SMOTE, class weights, threshold tuning) | ✅ Done         |
| **Phase 4** | Explainability using SHAP                                    | ✅ Done         |
| **Phase 5** | Streamlit deployment                                         | 🚧 In progress |
