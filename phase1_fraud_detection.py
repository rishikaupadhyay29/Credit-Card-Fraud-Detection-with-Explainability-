"""
Credit Card Fraud Detection - Phase 1: Data Preparation & Baseline Model
==========================================================================
This notebook covers:
1. Data loading and exploration
2. Proper train-test splitting (time-based)
3. Feature scaling and preprocessing
4. Baseline logistic regression model
5. Comprehensive evaluation with proper metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to import seaborn, but continue if not available
try:
    import seaborn as sns
    sns.set_style('whitegrid')
    SEABORN_AVAILABLE = True
except ImportError:
    print("⚠ Seaborn not available, using matplotlib defaults")
    SEABORN_AVAILABLE = False

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    precision_recall_curve, roc_curve, auc,
    precision_score, recall_score, f1_score
)

# Set style
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("PHASE 1: DATA PREPARATION & BASELINE MODEL")
print("=" * 70)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[1/6] Loading Data...")

# Option 1: Load Kaggle Credit Card Fraud Dataset
# Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
try:
    df = pd.read_csv('creditcard.csv')
    print(f"✓ Dataset loaded successfully!")
except FileNotFoundError:
    print("⚠ creditcard.csv not found. Generating synthetic dataset...")
    # Generate synthetic fraud dataset
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=100000,
        n_features=28,
        n_informative=20,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[0.998, 0.002],  # 0.2% fraud rate
        flip_y=0.01,
        random_state=42
    )
    
    # Create DataFrame similar to Kaggle dataset structure
    feature_cols = [f'V{i}' for i in range(1, 29)]
    df = pd.DataFrame(X, columns=feature_cols)
    df['Time'] = np.arange(len(df)) + np.random.normal(0, 100, len(df))
    df['Amount'] = np.random.exponential(scale=88, size=len(df))
    df['Class'] = y
    
    print(f"✓ Synthetic dataset generated!")

print(f"\nDataset shape: {df.shape}")
print(f"Features: {df.columns.tolist()}")

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n[2/6] Exploratory Data Analysis...")

print("\n--- Basic Statistics ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum().sum(), "missing values found")

print("\n--- Class Distribution ---")
class_dist = df['Class'].value_counts()
fraud_rate = (class_dist[1] / len(df)) * 100
print(f"Normal transactions: {class_dist[0]:,} ({100-fraud_rate:.3f}%)")
print(f"Fraudulent transactions: {class_dist[1]:,} ({fraud_rate:.3f}%)")
print(f"Imbalance ratio: 1:{class_dist[0]/class_dist[1]:.0f}")

# Visualize class distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Class distribution
axes[0].bar(['Normal', 'Fraud'], class_dist.values, color=['#2ecc71', '#e74c3c'])
axes[0].set_ylabel('Count')
axes[0].set_title('Class Distribution')
axes[0].set_yscale('log')

# Transaction amount distribution
axes[1].hist(df[df['Class']==0]['Amount'], bins=50, alpha=0.5, label='Normal', color='#2ecc71')
axes[1].hist(df[df['Class']==1]['Amount'], bins=50, alpha=0.5, label='Fraud', color='#e74c3c')
axes[1].set_xlabel('Transaction Amount')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Amount Distribution by Class')
axes[1].legend()
axes[1].set_xlim([0, 500])

# Time distribution
axes[2].hist(df[df['Class']==0]['Time'], bins=50, alpha=0.5, label='Normal', color='#2ecc71')
axes[2].hist(df[df['Class']==1]['Time'], bins=50, alpha=0.5, label='Fraud', color='#e74c3c')
axes[2].set_xlabel('Time (seconds)')
axes[2].set_ylabel('Frequency')
axes[2].set_title('Time Distribution by Class')
axes[2].legend()

plt.tight_layout()
plt.savefig('eda_distributions.png', dpi=150, bbox_inches='tight')
print("✓ Saved: eda_distributions.png")

# ============================================================================
# STEP 3: FEATURE ENGINEERING & PREPROCESSING
# ============================================================================
print("\n[3/6] Feature Engineering & Preprocessing...")

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT (TIME-BASED)
# ============================================================================
print("\n[4/6] Creating Train-Test Split...")

# CRITICAL: Use time-based split, not random split
# Fraudsters adapt over time, so we need temporal validation
# Sort by time first
df_sorted = df.sort_values('Time').reset_index(drop=True)
X_sorted = df_sorted.drop('Class', axis=1)
y_sorted = df_sorted['Class']

# Split: 70% train, 30% test (last 30% chronologically)
split_idx = int(len(df_sorted) * 0.7)
X_train = X_sorted.iloc[:split_idx]
X_test = X_sorted.iloc[split_idx:]
y_train = y_sorted.iloc[:split_idx]
y_test = y_sorted.iloc[split_idx:]

print(f"Training set: {X_train.shape[0]:,} samples")
print(f"  - Normal: {(y_train==0).sum():,}")
print(f"  - Fraud: {(y_train==1).sum():,} ({(y_train==1).sum()/len(y_train)*100:.3f}%)")
print(f"\nTest set: {X_test.shape[0]:,} samples")
print(f"  - Normal: {(y_test==0).sum():,}")
print(f"  - Fraud: {(y_test==1).sum():,} ({(y_test==1).sum()/len(y_test)*100:.3f}%)")

# Feature Scaling (fit on train only!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame to preserve column names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

print("✓ Features scaled using StandardScaler")

# ============================================================================
# STEP 5: BASELINE MODEL - LOGISTIC REGRESSION
# ============================================================================
print("\n[5/6] Training Baseline Model (Logistic Regression)...")

# Model 1: Standard Logistic Regression
print("\n--- Model 1: Standard Logistic Regression ---")
lr_base = LogisticRegression(random_state=42, max_iter=1000)
lr_base.fit(X_train_scaled, y_train)
y_pred_base = lr_base.predict(X_test_scaled)
y_proba_base = lr_base.predict_proba(X_test_scaled)[:, 1]

print("✓ Training complete")

# Model 2: Logistic Regression with Class Weights
print("\n--- Model 2: Logistic Regression with Class Weights ---")
lr_weighted = LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)
lr_weighted.fit(X_train_scaled, y_train)
y_pred_weighted = lr_weighted.predict(X_test_scaled)
y_proba_weighted = lr_weighted.predict_proba(X_test_scaled)[:, 1]

print("✓ Training complete")
print(f"Class weights: {lr_weighted.class_weight}")

# ============================================================================
# STEP 6: MODEL EVALUATION
# ============================================================================
print("\n[6/6] Model Evaluation...")

def evaluate_model(y_true, y_pred, y_proba, model_name):
    """Comprehensive model evaluation"""
    print(f"\n{'='*60}")
    print(f"{model_name}")
    print(f"{'='*60}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print("\nConfusion Matrix:")
    print(f"                Predicted Negative  Predicted Positive")
    print(f"Actual Negative        {tn:6,}              {fp:6,}")
    print(f"Actual Positive        {fn:6,}              {tp:6,}")
    
    # Metrics
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"\nMetrics:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    # Additional metrics
    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)
    print(f"  FPR:       {fpr:.4f} (False Positive Rate)")
    print(f"  FNR:       {fnr:.4f} (False Negative Rate)")
    
    # PR-AUC and ROC-AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall_curve, precision_curve)
    
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr_curve, tpr_curve)
    
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'fpr': fpr,
        'precision_curve': precision_curve,
        'recall_curve': recall_curve,
        'fpr_curve': fpr_curve,
        'tpr_curve': tpr_curve
    }

# Evaluate both models
results_base = evaluate_model(y_test, y_pred_base, y_proba_base, 
                               "Baseline Logistic Regression")
results_weighted = evaluate_model(y_test, y_pred_weighted, y_proba_weighted, 
                                   "Weighted Logistic Regression")

# ============================================================================
# VISUALIZATION: PR CURVE AND ROC CURVE
# ============================================================================
print("\n[Bonus] Creating Performance Visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Precision-Recall Curve
axes[0].plot(results_base['recall_curve'], results_base['precision_curve'], 
             label=f"Baseline (PR-AUC={results_base['pr_auc']:.3f})", linewidth=2)
axes[0].plot(results_weighted['recall_curve'], results_weighted['precision_curve'], 
             label=f"Weighted (PR-AUC={results_weighted['pr_auc']:.3f})", linewidth=2)
axes[0].set_xlabel('Recall')
axes[0].set_ylabel('Precision')
axes[0].set_title('Precision-Recall Curve')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# ROC Curve
axes[1].plot(results_base['fpr_curve'], results_base['tpr_curve'], 
             label=f"Baseline (ROC-AUC={results_base['roc_auc']:.3f})", linewidth=2)
axes[1].plot(results_weighted['fpr_curve'], results_weighted['tpr_curve'], 
             label=f"Weighted (ROC-AUC={results_weighted['roc_auc']:.3f})", linewidth=2)
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random Classifier')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate (Recall)')
axes[1].set_title('ROC Curve')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('baseline_model_curves.png', dpi=150, bbox_inches='tight')
print("✓ Saved: baseline_model_curves.png")

# ============================================================================
# THRESHOLD TUNING PREVIEW
# ============================================================================
print("\n[Bonus] Threshold Tuning Analysis...")
print("Finding optimal threshold at 1% FPR constraint...")

# Find threshold that gives approximately 1% FPR
target_fpr = 0.01
thresholds = np.linspace(0, 1, 1000)
best_threshold = 0.5
best_recall = 0

for threshold in thresholds:
    y_pred_thresh = (y_proba_weighted >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thresh).ravel()
    fpr = fp / (fp + tn)
    recall = tp / (tp + fn)
    
    if fpr <= target_fpr and recall > best_recall:
        best_threshold = threshold
        best_recall = recall

print(f"Optimal threshold: {best_threshold:.4f}")
print(f"Recall at 1% FPR: {best_recall:.2%}")

# ============================================================================
# SUMMARY & NEXT STEPS
# ============================================================================
print("\n" + "="*70)
print("PHASE 1 COMPLETE - SUMMARY")
print("="*70)
print(f"✓ Dataset loaded and explored")
print(f"✓ Time-based train-test split created")
print(f"✓ Baseline models trained and evaluated")
print(f"\nKey Findings:")
print(f"  - Fraud rate: {fraud_rate:.3f}%")
print(f"  - Baseline recall: {results_base['recall']:.2%}")
print(f"  - Weighted recall: {results_weighted['recall']:.2%}")
print(f"  - PR-AUC improvement: {results_weighted['pr_auc']-results_base['pr_auc']:.3f}")
print(f"\n⚠ Important Observation:")
print(f"  ROC-AUC looks great ({results_weighted['roc_auc']:.3f}) but can be misleading")
print(f"  with imbalanced data. PR-AUC ({results_weighted['pr_auc']:.3f}) is more informative.")
print(f"\nNext Steps (Phase 2):")
print(f"  → Implement tree-based models (LightGBM, XGBoost)")
print(f"  → Advanced imbalance handling (SMOTE, threshold tuning)")
print(f"  → Hyperparameter optimization")
print("="*70)

# Save models and preprocessor for next phase
import pickle
with open('phase1_artifacts.pkl', 'wb') as f:
    pickle.dump({
        'scaler': scaler,
        'lr_baseline': lr_base,
        'lr_weighted': lr_weighted,
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test
    }, f)
print("\n✓ Saved models and data to 'phase1_artifacts.pkl'")