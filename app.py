"""
Credit Card Fraud Detection - Interactive Dashboard
====================================================
Streamlit web application for real-time fraud detection with
SHAP-based explanations and performance visualization.

Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import shap
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

st.set_page_config(page_title="Fraud Detection System", page_icon="🔍", layout="wide")

# Load artifacts
@st.cache_resource
def load_artifacts():
    with open('phase2_artifacts.pkl', 'rb') as f:
        phase2 = pickle.load(f)
    with open('phase3_artifacts.pkl', 'rb') as f:
        phase3 = pickle.load(f)
    return phase2, phase3

try:
    phase2, phase3 = load_artifacts()
    model = phase2['best_model']
    scaler = phase2['scaler']
    feature_names = list(phase2['feature_names'])
    explainer = phase3['explainer']
except FileNotFoundError as e:
    st.error(f"Missing artifact file: {e}. Run Phase 2 and 3 first.")
    st.stop()

# Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", 
                       ["Home", "Single Prediction", "Batch Analysis", 
                        "Model Performance", "About"])

# HOME PAGE
if page == "Home":
    st.title("Credit Card Fraud Detection System")
    
    y_test = phase2['y_test']
    y_proba = phase2['y_proba_best']
    predictions = (y_proba >= 0.5).astype(int)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Model", "LightGBM", "Best Performance")
    col2.metric("Recall", f"{recall_score(y_test, predictions):.2%}", "Detection Rate")
    col3.metric("Precision", f"{precision_score(y_test, predictions):.2%}", "Alert Accuracy")
    
    st.markdown("---")
    st.subheader("Features")
    st.write("**Single Prediction:** Analyze individual transactions with SHAP explanations")
    st.write("**Batch Analysis:** Upload CSV files for bulk processing")
    st.write("**Model Performance:** Comprehensive metrics and visualizations")

# SINGLE PREDICTION PAGE
elif page == "Single Prediction":
    st.title("Single Transaction Analysis")
    
    with st.form("transaction_form"):
        input_data = {}
        
        col1, col2 = st.columns(2)
        if 'Time' in feature_names:
            input_data['Time'] = col1.number_input("Time (seconds)", min_value=0.0, value=0.0)
        if 'Amount' in feature_names:
            input_data['Amount'] = col2.number_input("Amount ($)", min_value=0.0, value=100.0)
        
        st.subheader("Features (V1-V28)")
        v_features = [f for f in feature_names if f.startswith('V')]
        
        cols_per_row = 4
        for i in range(0, len(v_features), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                if i + j < len(v_features):
                    feat = v_features[i + j]
                    input_data[feat] = col.number_input(feat, value=0.0, format="%.4f")
        
        submitted = st.form_submit_button("Analyze Transaction")
    
    if submitted:
        input_df = pd.DataFrame([input_data])[feature_names]
        input_scaled = scaler.transform(input_df)
        
        fraud_prob = model.predict_proba(input_scaled)[0, 1]
        prediction = "FRAUD" if fraud_prob >= 0.5 else "NORMAL"
        
        st.markdown("---")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            if prediction == "FRAUD":
                st.error(f"⚠️ FRAUD DETECTED\n\nProbability: {fraud_prob:.1%}")
            else:
                st.success(f"✅ NORMAL TRANSACTION\n\nFraud Probability: {fraud_prob:.1%}")
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 2))
            color = '#ff4444' if fraud_prob >= 0.5 else '#44ff44'
            ax.barh([0], [fraud_prob], color=color)
            ax.set_xlim([0, 1])
            ax.set_xlabel('Fraud Probability')
            ax.set_yticks([])
            ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig)
        
        st.markdown("---")
        st.subheader("Feature Contributions (SHAP)")
        
        with st.spinner("Computing explanations..."):
            shap_values = explainer.shap_values(input_scaled)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            contrib = pd.DataFrame({
                'Feature': feature_names,
                'Value': input_scaled[0],
                'SHAP': shap_values[0]
            })
            contrib['Abs_SHAP'] = np.abs(contrib['SHAP'])
            contrib = contrib.sort_values('Abs_SHAP', ascending=False)
            
            st.write("**Top 10 Contributing Features:**")
            for _, row in contrib.head(10).iterrows():
                direction = "↑" if row['SHAP'] > 0 else "↓"
                st.write(f"{direction} **{row['Feature']}**: {row['Value']:.4f} "
                        f"(impact: {abs(row['SHAP']):.4f})")
            
            st.write("**SHAP Waterfall Plot:**")
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) 
                                else explainer.expected_value,
                    data=input_scaled[0],
                    feature_names=feature_names
                ),
                max_display=15,
                show=False
            )
            st.pyplot(fig)

# BATCH ANALYSIS PAGE
elif page == "Batch Analysis":
    st.title("Batch Transaction Analysis")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df)} transactions")
        
        st.subheader("Data Preview")
        st.dataframe(df.head())
        
        missing = [col for col in feature_names if col not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            if st.button("Analyze All Transactions"):
                with st.spinner("Processing..."):
                    X = df[feature_names]
                    X_scaled = scaler.transform(X)
                    
                    probabilities = model.predict_proba(X_scaled)[:, 1]
                    predictions = (probabilities >= 0.5).astype(int)
                    
                    df['Fraud_Probability'] = probabilities
                    df['Prediction'] = predictions.map({0: 'Normal', 1: 'Fraud'})
                    
                    st.subheader("Results")
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total", len(df))
                    fraud_count = (predictions == 1).sum()
                    col2.metric("Flagged", fraud_count, f"{fraud_count/len(df)*100:.1f}%")
                    col3.metric("Normal", len(df) - fraud_count)
                    
                    st.subheader("Flagged Transactions")
                    fraud_df = df[df['Prediction'] == 'Fraud'].sort_values(
                        'Fraud_Probability', ascending=False)
                    if len(fraud_df) > 0:
                        st.dataframe(fraud_df)
                    else:
                        st.info("No fraudulent transactions detected")
                    
                    csv = df.to_csv(index=False)
                    st.download_button("Download Results", csv, 
                                      "fraud_results.csv", "text/csv")
                    
                    st.subheader("Distribution")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.hist(probabilities, bins=50, color='#1f77b4', alpha=0.7, edgecolor='black')
                    ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Threshold')
                    ax.set_xlabel('Fraud Probability')
                    ax.set_ylabel('Count')
                    ax.legend()
                    plt.tight_layout()
                    st.pyplot(fig)

# MODEL PERFORMANCE PAGE
elif page == "Model Performance":
    st.title("Model Performance")
    
    y_test = phase2['y_test']
    y_proba = phase2['y_proba_best']
    predictions = (y_proba >= 0.5).astype(int)
    
    cm = confusion_matrix(y_test, predictions)
    tn, fp, fn, tp = cm.ravel()
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision", f"{precision_score(y_test, predictions):.2%}")
    col2.metric("Recall", f"{recall_score(y_test, predictions):.2%}")
    col3.metric("F1-Score", f"{f1_score(y_test, predictions):.2%}")
    col4.metric("FPR", f"{fp/(fp+tn):.2%}")
    
    st.subheader("Confusion Matrix")
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(6, 5))
        cm_display = [[tn, fp], [fn, tp]]
        ax.imshow(cm_display, cmap='Blues')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Normal', 'Fraud'])
        ax.set_yticklabels(['Normal', 'Fraud'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm_display[i][j]:,}', 
                       ha='center', va='center', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### Breakdown")
        st.write(f"**True Negatives:** {tn:,}")
        st.write(f"**False Positives:** {fp:,}")
        st.write(f"**False Negatives:** {fn:,}")
        st.write(f"**True Positives:** {tp:,}")
    
    st.markdown("---")
    st.subheader("Feature Importance")
    
    importance = model.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False).head(15)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(feat_imp)), feat_imp['Importance'], color='#1f77b4')
    ax.set_yticks(range(len(feat_imp)))
    ax.set_yticklabels(feat_imp['Feature'])
    ax.set_xlabel('Importance')
    ax.set_title('Top 15 Features')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

# ABOUT PAGE
elif page == "About":
    st.title("About")
    
    st.markdown("""
    ### Fraud Detection System
    
    Machine learning system for credit card fraud detection with explainable AI.
    
    **Technical Stack:**
    - Model: LightGBM with SMOTE and class weighting
    - Explainability: SHAP values
    - Framework: Streamlit
    - Libraries: scikit-learn, imbalanced-learn
    
    **Features:**
    - Real-time fraud detection
    - SHAP explanations for compliance
    - Batch processing
    - Performance metrics
    
    **Model:**
    Optimized for high recall to minimize missed fraud cases while
    maintaining acceptable precision.
    """)

st.sidebar.markdown("---")
st.sidebar.info("Fraud Detection v1.0")