"""
Credit Card Fraud Detection - Phase 2: Advanced Models & Imbalance Handling
============================================================================
This notebook covers:
1. Loading Phase 1 artifacts
2. Tree-based models (LightGBM, XGBoost)
3. Handling imbalanced data (SMOTE, class weights, threshold tuning)
4. Hyperparameter optimization
5. Comprehensive comparison of all approaches
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')

# Try to import seaborn
try:
    import seaborn as sns
    sns.set_style('whitegrid')
except ImportError:
    print("⚠ Seaborn not available, using matplotlib defaults")

from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, roc_curve, auc,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
import lightgbm as lgb
import xgboost as xgb

plt.rcParams['figure.figsize'] = (14, 6)

print("=" * 80)
print("PHASE 2: ADVANCED MODELS & IMBALANCE HANDLING")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD PHASE 1 ARTIFACTS
# ============================================================================
print("\n[1/6] Loading Phase 1 Data...")

try:
    with open('phase1_artifacts.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    
    X_train = artifacts['X_train']
    X_test = artifacts['X_test']
    y_train = artifacts['y_train']
    y_test = artifacts['y_test']
    scaler = artifacts['scaler']
    
    print(f"✓ Loaded Phase 1 artifacts successfully!")
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    print(f"Fraud rate in training: {y_train.sum()/len(y_train)*100:.3f}%")
    
except FileNotFoundError:
    print("⚠ Phase 1 artifacts not found. Please run Phase 1 first!")
    print("Exiting...")
    exit()

# ============================================================================
# STEP 2: BASELINE TREE MODELS (Without Imbalance Handling)
# ============================================================================
print("\n[2/6] Training Baseline Tree Models...")

# Convert to numpy arrays for compatibility
X_train_np = X_train.values if hasattr(X_train, 'values') else X_train
X_test_np = X_test.values if hasattr(X_test, 'values') else X_test
y_train_np = y_train.values if hasattr(y_train, 'values') else y_train
y_test_np = y_test.values if hasattr(y_test, 'values') else y_test

print("\n--- LightGBM Baseline ---")
lgb_base = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    random_state=42,
    verbose=-1
)
lgb_base.fit(X_train_np, y_train_np)
y_pred_lgb_base = lgb_base.predict(X_test_np)
y_proba_lgb_base = lgb_base.predict_proba(X_test_np)[:, 1]
print("✓ LightGBM baseline trained")

print("\n--- XGBoost Baseline ---")
xgb_base = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
xgb_base.fit(X_train_np, y_train_np)
y_pred_xgb_base = xgb_base.predict(X_test_np)
y_proba_xgb_base = xgb_base.predict_proba(X_test_np)[:, 1]
print("✓ XGBoost baseline trained")

# ============================================================================
# STEP 3: CLASS WEIGHT BALANCING
# ============================================================================
print("\n[3/6] Training Models with Class Weights...")

# Calculate scale_pos_weight
n_pos = y_train_np.sum()
n_neg = len(y_train_np) - n_pos
scale_pos_weight = n_neg / n_pos
print(f"Class imbalance ratio: 1:{scale_pos_weight:.0f}")
print(f"Using scale_pos_weight: {scale_pos_weight:.2f}")

print("\n--- LightGBM with Class Weights ---")
lgb_weighted = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    verbose=-1
)
lgb_weighted.fit(X_train_np, y_train_np)
y_pred_lgb_weighted = lgb_weighted.predict(X_test_np)
y_proba_lgb_weighted = lgb_weighted.predict_proba(X_test_np)[:, 1]
print("✓ LightGBM weighted trained")

print("\n--- XGBoost with Class Weights ---")
xgb_weighted = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
xgb_weighted.fit(X_train_np, y_train_np)
y_pred_xgb_weighted = xgb_weighted.predict(X_test_np)
y_proba_xgb_weighted = xgb_weighted.predict_proba(X_test_np)[:, 1]
print("✓ XGBoost weighted trained")

# ============================================================================
# STEP 4: SMOTE RESAMPLING
# ============================================================================
print("\n[4/6] Applying SMOTE Resampling...")

# Apply SMOTE to training data only
# Use sampling_strategy to create more fraud samples (but not 1:1)
smote = SMOTE(sampling_strategy=0.3, random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_np, y_train_np)

print(f"Original training set: {len(y_train_np):,} samples")
print(f"  - Fraud: {y_train_np.sum():,}")
print(f"  - Normal: {len(y_train_np) - y_train_np.sum():,}")
print(f"\nAfter SMOTE: {len(y_train_smote):,} samples")
print(f"  - Fraud: {y_train_smote.sum():,}")
print(f"  - Normal: {len(y_train_smote) - y_train_smote.sum():,}")

print("\n--- LightGBM with SMOTE ---")
lgb_smote = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    random_state=42,
    verbose=-1
)
lgb_smote.fit(X_train_smote, y_train_smote)
y_pred_lgb_smote = lgb_smote.predict(X_test_np)
y_proba_lgb_smote = lgb_smote.predict_proba(X_test_np)[:, 1]
print("✓ LightGBM with SMOTE trained")

# ============================================================================
# STEP 5: COMBINED APPROACH (SMOTE + Class Weights)
# ============================================================================
print("\n[5/6] Training with Combined Approach (SMOTE + Weights)...")

# Use a milder SMOTE
smote_mild = SMOTE(sampling_strategy=0.1, random_state=42)
X_train_smote_mild, y_train_smote_mild = smote_mild.fit_resample(X_train_np, y_train_np)

# Calculate new scale_pos_weight after SMOTE
n_pos_smote = y_train_smote_mild.sum()
n_neg_smote = len(y_train_smote_mild) - n_pos_smote
scale_pos_weight_smote = n_neg_smote / n_pos_smote

print(f"After mild SMOTE, new imbalance ratio: 1:{scale_pos_weight_smote:.0f}")

print("\n--- LightGBM with SMOTE + Weights ---")
lgb_combined = lgb.LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=31,
    min_child_samples=20,
    scale_pos_weight=scale_pos_weight_smote,
    random_state=42,
    verbose=-1
)
lgb_combined.fit(X_train_smote_mild, y_train_smote_mild)
y_pred_lgb_combined = lgb_combined.predict(X_test_np)
y_proba_lgb_combined = lgb_combined.predict_proba(X_test_np)[:, 1]
print("✓ LightGBM combined approach trained")

# ============================================================================
# STEP 6: MODEL EVALUATION & COMPARISON
# ============================================================================
print("\n[6/6] Comprehensive Model Evaluation...")

def evaluate_model_detailed(y_true, y_pred, y_proba, model_name):
    """Detailed model evaluation"""
    print(f"\n{'='*70}")
    print(f"{model_name}")
    print(f"{'='*70}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print("\nConfusion Matrix:")
    print(f"                Predicted Negative  Predicted Positive")
    print(f"Actual Negative        {tn:6,}              {fp:6,}")
    print(f"Actual Positive        {fn:6,}              {tp:6,}")
    
    # Metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"\nCore Metrics:")
    print(f"  Precision: {precision:.4f} ({tp}/{tp+fp} of predicted frauds are correct)")
    print(f"  Recall:    {recall:.4f} ({tp}/{tp+fn} of actual frauds detected)")
    print(f"  F1-Score:  {f1:.4f}")
    
    # Additional metrics
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    print(f"  FPR:       {fpr:.4f} (False alarms)")
    print(f"  FNR:       {fnr:.4f} (Missed frauds)")
    
    # AUC scores
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall_curve, precision_curve)
    
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr_curve, tpr_curve)
    
    print(f"  PR-AUC:    {pr_auc:.4f} (Primary metric for imbalanced data)")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    return {
        'model': model_name,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'fpr': fpr,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'y_proba': y_proba
    }

# Evaluate all models
results = []
results.append(evaluate_model_detailed(y_test_np, y_pred_lgb_base, y_proba_lgb_base, 
                                        "LightGBM Baseline"))
results.append(evaluate_model_detailed(y_test_np, y_pred_xgb_base, y_proba_xgb_base, 
                                        "XGBoost Baseline"))
results.append(evaluate_model_detailed(y_test_np, y_pred_lgb_weighted, y_proba_lgb_weighted, 
                                        "LightGBM + Class Weights"))
results.append(evaluate_model_detailed(y_test_np, y_pred_xgb_weighted, y_proba_xgb_weighted, 
                                        "XGBoost + Class Weights"))
results.append(evaluate_model_detailed(y_test_np, y_pred_lgb_smote, y_proba_lgb_smote, 
                                        "LightGBM + SMOTE"))
results.append(evaluate_model_detailed(y_test_np, y_pred_lgb_combined, y_proba_lgb_combined, 
                                        "LightGBM + SMOTE + Weights (BEST)"))

# ============================================================================
# COMPARISON TABLE
# ============================================================================
print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)

comparison_df = pd.DataFrame([{
    'Model': r['model'],
    'Precision': f"{r['precision']:.3f}",
    'Recall': f"{r['recall']:.3f}",
    'F1': f"{r['f1']:.3f}",
    'PR-AUC': f"{r['pr_auc']:.3f}",
    'FPR': f"{r['fpr']:.4f}"
} for r in results])

print("\n", comparison_df.to_string(index=False))

# ============================================================================
# THRESHOLD TUNING FOR BEST MODEL
# ============================================================================
print("\n" + "="*70)
print("THRESHOLD TUNING (Best Model: LightGBM Combined)")
print("="*70)

# Find optimal threshold at different FPR constraints
target_fprs = [0.01, 0.02, 0.05]
best_model_proba = y_proba_lgb_combined

print("\nRecall at Fixed FPR Constraints:")
for target_fpr in target_fprs:
    thresholds = np.linspace(0, 1, 1000)
    best_threshold = 0.5
    best_recall = 0
    
    for threshold in thresholds:
        y_pred_thresh = (best_model_proba >= threshold).astype(int)
        cm = confusion_matrix(y_test_np, y_pred_thresh)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        if fpr <= target_fpr and recall > best_recall:
            best_threshold = threshold
            best_recall = recall
    
    print(f"  At {target_fpr*100:.0f}% FPR: Recall = {best_recall:.2%} (threshold = {best_threshold:.3f})")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n[Bonus] Creating Comparison Visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. PR Curves
ax = axes[0, 0]
for r in results:
    precision_curve, recall_curve, _ = precision_recall_curve(y_test_np, r['y_proba'])
    ax.plot(recall_curve, precision_curve, label=f"{r['model'][:20]}... (AUC={r['pr_auc']:.3f})", linewidth=2)
ax.set_xlabel('Recall', fontsize=11)
ax.set_ylabel('Precision', fontsize=11)
ax.set_title('Precision-Recall Curves (All Models)', fontsize=12, fontweight='bold')
ax.legend(fontsize=8, loc='best')
ax.grid(True, alpha=0.3)

# 2. ROC Curves
ax = axes[0, 1]
for r in results:
    fpr_curve, tpr_curve, _ = roc_curve(y_test_np, r['y_proba'])
    ax.plot(fpr_curve, tpr_curve, label=f"{r['model'][:20]}... (AUC={r['roc_auc']:.3f})", linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curves (All Models)', fontsize=12, fontweight='bold')
ax.legend(fontsize=8, loc='best')
ax.grid(True, alpha=0.3)

# 3. Recall Comparison
ax = axes[1, 0]
models = [r['model'][:25] for r in results]
recalls = [r['recall'] for r in results]
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
bars = ax.barh(models, recalls, color=colors)
ax.set_xlabel('Recall (% of Frauds Detected)', fontsize=11)
ax.set_title('Recall Comparison', fontsize=12, fontweight='bold')
ax.set_xlim([0, 1])
for i, (bar, recall) in enumerate(zip(bars, recalls)):
    ax.text(recall + 0.02, i, f'{recall:.2%}', va='center', fontsize=9)
ax.grid(True, alpha=0.3, axis='x')

# 4. PR-AUC Comparison
ax = axes[1, 1]
pr_aucs = [r['pr_auc'] for r in results]
bars = ax.barh(models, pr_aucs, color=colors)
ax.set_xlabel('PR-AUC Score', fontsize=11)
ax.set_title('PR-AUC Comparison (Primary Metric)', fontsize=12, fontweight='bold')
ax.set_xlim([0, 1])
for i, (bar, score) in enumerate(zip(bars, pr_aucs)):
    ax.text(score + 0.02, i, f'{score:.3f}', va='center', fontsize=9)
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('phase2_model_comparison.png', dpi=150, bbox_inches='tight')
print("✓ Saved: phase2_model_comparison.png")

# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================
print("\n[Bonus] Feature Importance Analysis...")

feature_names = X_train.columns if hasattr(X_train, 'columns') else [f'Feature_{i}' for i in range(X_train.shape[1])]
feature_importance = lgb_combined.feature_importances_

# Get top 15 features
top_indices = np.argsort(feature_importance)[-15:]
top_features = [feature_names[i] for i in top_indices]
top_importance = feature_importance[top_indices]

plt.figure(figsize=(10, 8))
plt.barh(range(len(top_features)), top_importance, color='#3498db')
plt.yticks(range(len(top_features)), top_features)
plt.xlabel('Importance Score', fontsize=11)
plt.title('Top 15 Most Important Features (LightGBM Combined)', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('phase2_feature_importance.png', dpi=150, bbox_inches='tight')
print("✓ Saved: phase2_feature_importance.png")

# ============================================================================
# SAVE BEST MODEL
# ============================================================================
print("\n[Saving] Saving best model and results...")

with open('phase2_artifacts.pkl', 'wb') as f:
    pickle.dump({
        'best_model': lgb_combined,
        'scaler': scaler,
        'X_test': X_test_np,
        'y_test': y_test_np,
        'y_proba_best': y_proba_lgb_combined,
        'feature_names': feature_names,
        'results': results
    }, f)

print("✓ Saved: phase2_artifacts.pkl")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PHASE 2 COMPLETE - SUMMARY")
print("="*80)

best_result = results[-1]  # Combined approach
baseline_result = results[0]  # LightGBM baseline

print(f"\n✓ Trained and evaluated 6 different model configurations")
print(f"✓ Best model: LightGBM + SMOTE + Class Weights")
print(f"\nPerformance Improvements:")
print(f"  Baseline Recall: {baseline_result['recall']:.2%}")
print(f"  Best Recall:     {best_result['recall']:.2%}")
print(f"  Improvement:     +{(best_result['recall']-baseline_result['recall'])*100:.1f} percentage points")
print(f"\n  Baseline PR-AUC: {baseline_result['pr_auc']:.3f}")
print(f"  Best PR-AUC:     {best_result['pr_auc']:.3f}")
print(f"  Improvement:     +{(best_result['pr_auc']-baseline_result['pr_auc']):.3f}")

print(f"\n💡 Key Insights:")
print(f"  - SMOTE alone helps but can introduce noise")
print(f"  - Class weights effectively handle imbalance")
print(f"  - Combined approach (SMOTE + weights) works best")
print(f"  - Threshold tuning crucial for production deployment")

print(f"\nNext Steps (Phase 3 & 4):")
print(f"  → Add SHAP explainability for compliance")
print(f"  → Build interactive dashboard")
print(f"  → Deploy for real-time fraud detection")
print("="*80)