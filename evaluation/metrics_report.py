"""
BOI Mule Account Detection — Evaluation & Metrics Report
==========================================================
Generates comprehensive evaluation metrics + SHAP explainability.
"""

import pandas as pd
import numpy as np
import os
import warnings
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, roc_auc_score, precision_recall_curve, auc,
    classification_report, confusion_matrix, f1_score, recall_score
)

warnings.filterwarnings('ignore')

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-darkgrid')


def plot_roc_curves(models, X_test, y_test):
    """Plot ROC curves for all models."""
    print("\n[EVAL] Plotting ROC curves...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    for i, (name, model) in enumerate(models.items()):
        if name == 'isolation_forest':
            raw_scores = model.decision_function(X_test)
            y_prob = -raw_scores
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-8)
        else:
            y_prob = model.predict_proba(X_test)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_val = roc_auc_score(y_test, y_prob)
        
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2.5,
                label=f'{name} (AUC = {roc_val:.4f})')
    
    # Add ensemble if available
    ensemble_path = os.path.join(OUTPUT_DIR, 'ensemble_results.csv')
    if os.path.exists(ensemble_path):
        results = pd.read_csv(ensemble_path)
        fpr, tpr, _ = roc_curve(results['y_true'], results['y_prob'])
        roc_val = roc_auc_score(results['y_true'], results['y_prob'])
        ax.plot(fpr, tpr, color='#9b59b6', linewidth=3, linestyle='--',
                label=f'Stacking Ensemble (AUC = {roc_val:.4f})')
    
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
    ax.set_xlabel('False Positive Rate', fontsize=14)
    ax.set_ylabel('True Positive Rate', fontsize=14)
    ax.set_title('ROC Curves — Model Comparison', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved roc_curves.png")


def plot_pr_curves(models, X_test, y_test):
    """Plot Precision-Recall curves."""
    print("[EVAL] Plotting Precision-Recall curves...")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    for i, (name, model) in enumerate(models.items()):
        if name == 'isolation_forest':
            continue  # Skip for PR curve
        
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        pr_auc_val = auc(recall, precision)
        
        ax.plot(recall, precision, color=colors[i % len(colors)], linewidth=2.5,
                label=f'{name} (PR-AUC = {pr_auc_val:.4f})')
    
    # Baseline
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='k', linestyle='--', alpha=0.5, label=f'Baseline ({baseline:.3f})')
    
    ax.set_xlabel('Recall', fontsize=14)
    ax.set_ylabel('Precision', fontsize=14)
    ax.set_title('Precision-Recall Curves', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'pr_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved pr_curves.png")


def plot_confusion_matrix(models, X_test, y_test):
    """Plot confusion matrices for all models."""
    print("[EVAL] Plotting confusion matrices...")
    
    model_list = [(n, m) for n, m in models.items() if n != 'isolation_forest']
    n_models = len(model_list)
    
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]
    
    for i, (name, model) in enumerate(model_list):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['Non-Mule', 'Mule'],
                    yticklabels=['Non-Mule', 'Mule'])
        axes[i].set_title(f'{name}', fontsize=13, fontweight='bold')
        axes[i].set_ylabel('Actual', fontsize=11)
        axes[i].set_xlabel('Predicted', fontsize=11)
    
    plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved confusion_matrices.png")


def plot_risk_distribution():
    """Plot risk score distribution from ensemble."""
    print("[EVAL] Plotting risk score distribution...")
    
    ensemble_path = os.path.join(OUTPUT_DIR, 'ensemble_results.csv')
    if not os.path.exists(ensemble_path):
        print("  Skipping — ensemble results not found")
        return
    
    results = pd.read_csv(ensemble_path)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Distribution by actual class
    mule_scores = results[results['y_true'] == 1]['risk_score']
    non_mule_scores = results[results['y_true'] == 0]['risk_score']
    
    axes[0].hist(non_mule_scores, bins=50, alpha=0.6, color='#2ecc71', label='Non-Mule', density=True)
    axes[0].hist(mule_scores, bins=50, alpha=0.6, color='#e74c3c', label='Mule', density=True)
    axes[0].set_title('Risk Score Distribution by Class', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Risk Score (0–100)', fontsize=12)
    axes[0].set_ylabel('Density', fontsize=12)
    axes[0].legend(fontsize=12)
    axes[0].axvline(x=30, color='#f39c12', linestyle='--', alpha=0.7, label='Medium threshold')
    axes[0].axvline(x=60, color='#e67e22', linestyle='--', alpha=0.7, label='High threshold')
    axes[0].axvline(x=80, color='#e74c3c', linestyle='--', alpha=0.7, label='Critical threshold')
    
    # Tier distribution
    tiers = ['Low\n(0-30)', 'Medium\n(30-60)', 'High\n(60-80)', 'Critical\n(80-100)']
    tier_counts = [
        ((results['risk_score'] >= 0) & (results['risk_score'] < 30)).sum(),
        ((results['risk_score'] >= 30) & (results['risk_score'] < 60)).sum(),
        ((results['risk_score'] >= 60) & (results['risk_score'] < 80)).sum(),
        (results['risk_score'] >= 80).sum(),
    ]
    tier_colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']
    
    bars = axes[1].bar(tiers, tier_counts, color=tier_colors, edgecolor='white', linewidth=2)
    axes[1].set_title('Alert Tier Distribution', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Number of Accounts', fontsize=12)
    for bar, count in zip(bars, tier_counts):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                     str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'risk_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved risk_distribution.png")


def generate_shap_plots(models, X_test, feature_names=None):
    """Generate SHAP explainability plots."""
    print("\n[EVAL] Generating SHAP explainability plots...")
    
    try:
        import shap
    except ImportError:
        print("  SHAP not installed — skipping")
        return
    
    # Use LightGBM for SHAP (fastest with TreeExplainer)
    model = models.get('lightgbm')
    if model is None:
        print("  LightGBM model not found — skipping SHAP")
        return
    
    # Subsample for speed
    if len(X_test) > 500:
        sample_idx = np.random.RandomState(42).choice(len(X_test), 500, replace=False)
        X_shap = X_test.iloc[sample_idx] if hasattr(X_test, 'iloc') else X_test[sample_idx]
    else:
        X_shap = X_test
    
    print("  Computing SHAP values (this may take a moment)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)
    
    # Handle binary classification SHAP output
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]  # Use positive class
    
    # 1. Summary plot (bar)
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False,
                      max_display=20, plot_size=None)
    plt.title('SHAP Feature Importance (Top 20)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'shap_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved shap_importance.png")
    
    # 2. Summary plot (dot)
    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_values, X_shap, show=False, max_display=20, plot_size=None)
    plt.title('SHAP Value Distribution (Top 20 Features)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved shap_summary.png")
    
    # 3. Waterfall plot for a single mule account
    try:
        # Find a mule prediction
        y_prob = model.predict_proba(X_shap)[:, 1]
        high_risk_idx = np.argmax(y_prob)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        shap_explanation = shap.Explanation(
            values=shap_values[high_risk_idx],
            base_values=explainer.expected_value if not isinstance(explainer.expected_value, list) 
                        else explainer.expected_value[1],
            data=X_shap.iloc[high_risk_idx] if hasattr(X_shap, 'iloc') else X_shap[high_risk_idx],
            feature_names=list(X_shap.columns) if hasattr(X_shap, 'columns') else None
        )
        shap.waterfall_plot(shap_explanation, max_display=15, show=False)
        plt.title('SHAP Waterfall — Highest Risk Account', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, 'shap_waterfall.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  → Saved shap_waterfall.png")
    except Exception as e:
        print(f"  Waterfall plot skipped: {e}")
    
    # Save SHAP values for dashboard
    joblib.dump({
        'shap_values': shap_values,
        'X_shap': X_shap,
        'expected_value': explainer.expected_value
    }, os.path.join(MODEL_DIR, 'shap_data.joblib'))
    print(f"  → Saved shap_data.joblib")


def generate_classification_report(models, X_test, y_test):
    """Generate full classification report."""
    print("\n[EVAL] Classification Reports:")
    
    reports = {}
    for name, model in models.items():
        if name == 'isolation_forest':
            continue
        
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, 
                                       target_names=['Non-Mule', 'Mule'],
                                       output_dict=True)
        reports[name] = report
        
        print(f"\n  {name}:")
        print(classification_report(y_test, y_pred, 
                                    target_names=['Non-Mule', 'Mule']))
    
    return reports


def run_evaluation(models=None, test_data=None):
    """Run the complete evaluation pipeline."""
    print("\n" + "="*60)
    print("  BOI MULE ACCOUNT DETECTION — EVALUATION")
    print("="*60)
    
    if models is None:
        print("[EVAL] Loading pre-trained models...")
        models = {
            'lightgbm': joblib.load(os.path.join(MODEL_DIR, 'lightgbm_model.joblib')),
            'xgboost': joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.joblib')),
            'random_forest': joblib.load(os.path.join(MODEL_DIR, 'random_forest_model.joblib')),
            'isolation_forest': joblib.load(os.path.join(MODEL_DIR, 'isolation_forest_model.joblib')),
        }
    
    if test_data is None:
        test_data = joblib.load(os.path.join(MODEL_DIR, 'test_data.joblib'))
    
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    # Generate all plots and reports
    plot_roc_curves(models, X_test, y_test)
    plot_pr_curves(models, X_test, y_test)
    plot_confusion_matrix(models, X_test, y_test)
    plot_risk_distribution()
    generate_shap_plots(models, X_test)
    reports = generate_classification_report(models, X_test, y_test)
    
    print("\n" + "="*60)
    print("  EVALUATION COMPLETE — All plots saved to outputs/plots/")
    print("="*60)
    
    return reports


if __name__ == '__main__':
    run_evaluation()
