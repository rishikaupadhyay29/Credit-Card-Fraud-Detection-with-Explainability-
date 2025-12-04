"""
Credit Card Fraud Detection - Phase 3: SHAP Explainability
===========================================================
Implements model interpretability using SHAP (SHapley Additive exPlanations)
for fraud detection compliance and transparency.

Features:
- Global feature importance analysis
- Individual transaction explanations
- Interactive visualizations
- Compliance-ready reporting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')

try:
    import seaborn as sns
    sns.set_style('whitegrid')
except ImportError:
    pass

import shap
from sklearn.metrics import confusion_matrix

plt.rcParams['figure.figsize'] = (14, 6)

print("="*80)
print("PHASE 3: SHAP EXPLAINABILITY")
print("="*80)

# Load Phase 2 artifacts
print("\n[1/7] Loading model and data...")
try:
    with open('phase2_artifacts.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    
    best_model = artifacts['best_model']
    X_test = artifacts['X_test']
    y_test = artifacts['y_test']
    y_proba_best = artifacts['y_proba_best']
    feature_names = artifacts['feature_names']
    
    print(f"✓ Model loaded - Test samples: {len(X_test):,}")
    
except FileNotFoundError:
    print("Error: phase2_artifacts.pkl not found. Run Phase 2 first.")
    exit()

X_test_df = pd.DataFrame(X_test, columns=feature_names)
fraud_indices = np.where(y_test == 1)[0]
normal_indices = np.where(y_test == 0)[0]

# Initialize SHAP explainer
print("\n[2/7] Computing SHAP values...")
explainer = shap.TreeExplainer(best_model)

n_samples = min(1000, len(X_test))
X_sample = X_test[:n_samples]
y_sample = y_test[:n_samples]

shap_values = explainer.shap_values(X_sample)
if isinstance(shap_values, list):
    shap_values = shap_values[1]  # Binary classification: use fraud class

print(f"✓ SHAP values computed for {n_samples:,} samples")

# Global feature importance
print("\n[3/7] Creating global feature importance plots...")

plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                  show=False, max_display=20)
plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('phase3_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                  plot_type="bar", show=False, max_display=20)
plt.title('Mean Absolute SHAP Values', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('phase3_shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()

print("✓ Saved: phase3_shap_summary.png, phase3_shap_bar.png")

# Individual transaction explanations
print("\n[4/7] Generating individual explanations...")

predictions = (y_proba_best[:n_samples] >= 0.5).astype(int)
tp_idx = np.where((y_sample == 1) & (predictions == 1))[0]
fn_idx = np.where((y_sample == 1) & (predictions == 0))[0]
fp_idx = np.where((y_sample == 0) & (predictions == 1))[0]
tn_idx = np.where((y_sample == 0) & (predictions == 0))[0]

examples = [
    ('True Positive - Detected Fraud', tp_idx[0] if len(tp_idx) > 0 else None),
    ('False Negative - Missed Fraud', fn_idx[0] if len(fn_idx) > 0 else None),
    ('False Positive - False Alarm', fp_idx[0] if len(fp_idx) > 0 else None),
    ('True Negative - Normal Transaction', tn_idx[0] if len(tn_idx) > 0 else None)
]

for i, (title, idx) in enumerate(examples):
    if idx is None:
        continue
    
    pred_proba = y_proba_best[idx]
    actual = "FRAUD" if y_sample[idx] == 1 else "NORMAL"
    
    plt.figure(figsize=(12, 6))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) 
                        else explainer.expected_value,
            data=X_sample[idx],
            feature_names=feature_names
        ),
        show=False,
        max_display=15
    )
    plt.title(f'{title}\nActual: {actual} | Predicted Probability: {pred_proba:.2%}',
              fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'phase3_waterfall_{i+1}.png', dpi=150, bbox_inches='tight')
    plt.close()

print("✓ Saved: phase3_waterfall_*.png")

# Interactive force plot
print("\n[5/7] Creating interactive force plot...")
n_force = min(5, len(tp_idx))
if n_force > 0:
    shap.initjs()
    force_plot = shap.force_plot(
        explainer.expected_value[1] if isinstance(explainer.expected_value, list) 
                                    else explainer.expected_value,
        shap_values[tp_idx[:n_force]],
        X_sample[tp_idx[:n_force]],
        feature_names=feature_names
    )
    shap.save_html('phase3_force_plot.html', force_plot)
    print("✓ Saved: phase3_force_plot.html")

# Feature dependence plots
print("\n[6/7] Creating feature dependence plots...")
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_features = np.argsort(mean_abs_shap)[-4:][::-1]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for i, feat_idx in enumerate(top_features):
    shap.dependence_plot(feat_idx, shap_values, X_sample, 
                        feature_names=feature_names, ax=axes[i], show=False)
    axes[i].set_title(f'Dependence: {feature_names[feat_idx]}', 
                     fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('phase3_dependence_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: phase3_dependence_plots.png")

# Generate explainability report
print("\n[7/7] Generating explainability report...")

predictions_all = (y_proba_best >= 0.5).astype(int)
cm = confusion_matrix(y_test, predictions_all)
tn, fp, fn, tp = cm.ravel()

report = []
report.append("="*80)
report.append("FRAUD DETECTION MODEL - EXPLAINABILITY REPORT")
report.append("="*80)
report.append(f"\nModel Performance:")
report.append(f"  Test Set: {len(y_test):,} transactions")
report.append(f"  Fraudulent: {y_test.sum():,} ({y_test.sum()/len(y_test)*100:.2f}%)")
report.append(f"\nDetection Results:")
report.append(f"  True Positives: {tp:,}")
report.append(f"  False Negatives: {fn:,}")
report.append(f"  False Positives: {fp:,}")
report.append(f"  True Negatives: {tn:,}")
report.append(f"\nMetrics:")
report.append(f"  Recall: {tp/(tp+fn)*100:.2f}%")
report.append(f"  Precision: {tp/(tp+fp)*100:.2f}%")
report.append(f"  FPR: {fp/(fp+tn)*100:.2f}%")

report.append(f"\n{'='*80}")
report.append("TOP 10 FEATURES BY SHAP IMPORTANCE")
report.append("="*80)
top_10 = np.argsort(mean_abs_shap)[-10:][::-1]
for rank, idx in enumerate(top_10, 1):
    report.append(f"{rank:2d}. {feature_names[idx]:25s} {mean_abs_shap[idx]:.4f}")

report.append(f"\n{'='*80}")
report.append("SHAP INTERPRETATION GUIDE")
report.append("="*80)
report.append("\nSHAP values represent feature contributions to predictions:")
report.append("  • Positive SHAP → increases fraud probability")
report.append("  • Negative SHAP → decreases fraud probability")
report.append("  • Magnitude → strength of contribution")
report.append("\nFor compliance, use waterfall plots to explain flagged transactions.")
report.append("="*80)

report_text = "\n".join(report)
with open('phase3_explainability_report.txt', 'w') as f:
    f.write(report_text)

print(report_text)
print("\n✓ Saved: phase3_explainability_report.txt")

# Save artifacts
with open('phase3_artifacts.pkl', 'wb') as f:
    pickle.dump({
        'explainer': explainer,
        'shap_values': shap_values,
        'X_test_sample': X_sample,
        'y_test_sample': y_sample,
        'feature_names': feature_names,
        'best_model': best_model,
        'y_proba': y_proba_best[:n_samples]
    }, f)

print("✓ Saved: phase3_artifacts.pkl")
print("\n" + "="*80)
print("PHASE 3 COMPLETE")
print("="*80)
print("\nGenerated files:")
print("  • phase3_shap_summary.png - Global feature importance")
print("  • phase3_shap_bar.png - Feature ranking")
print("  • phase3_waterfall_*.png - Individual explanations")
print("  • phase3_dependence_plots.png - Feature interactions")
print("  • phase3_force_plot.html - Interactive visualization")
print("  • phase3_explainability_report.txt - Compliance report")
print("="*80)