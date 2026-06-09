"""
BOI Mule Account Detection — Stacking Ensemble
================================================
Combines LightGBM + XGBoost + RF + Isolation Forest into a meta-classifier.
Outputs risk scores (0–100) with tiered alerts.
"""

import pandas as pd
import numpy as np
import os
import warnings
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, recall_score
from sklearn.ensemble import IsolationForest

warnings.filterwarnings('ignore')

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')

# Risk tiers
RISK_TIERS = {
    'Low':      (0, 30,  '🟢', 'No action required'),
    'Medium':   (30, 60, '🟡', 'Enhanced monitoring'),
    'High':     (60, 80, '🟠', 'Manual review required'),
    'Critical': (80, 100,'🔴', 'Immediate investigation + account freeze'),
}


def get_base_predictions(models, X, is_train=False):
    """Get predictions from all base models."""
    preds = {}
    
    for name, model in models.items():
        if name == 'isolation_forest':
            raw_scores = model.decision_function(X)
            scores = -raw_scores
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            preds[name] = scores
        else:
            preds[name] = model.predict_proba(X)[:, 1]
    
    return pd.DataFrame(preds)


def build_stacking_ensemble(models, X_train, y_train, X_test, y_test):
    """Build a stacking ensemble with Logistic Regression meta-classifier."""
    print("\n" + "="*60)
    print("  BUILDING STACKING ENSEMBLE")
    print("="*60)
    
    # Step 1: Get cross-validated predictions for training set (avoid leakage)
    print("\n[ENSEMBLE] Generating CV predictions for meta-features...")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    meta_train = np.zeros((len(X_train), len(models)))
    model_names = list(models.keys())
    
    for i, (name, model) in enumerate(models.items()):
        print(f"  Processing {name}...")
        
        if name == 'isolation_forest':
            # Isolation Forest doesn't support CV prediction natively
            raw_scores = model.decision_function(X_train)
            scores = -raw_scores
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            meta_train[:, i] = scores
        else:
            # Use cross_val_predict for supervised models
            cv_preds = cross_val_predict(
                model, X_train, y_train, cv=cv, method='predict_proba', n_jobs=-1
            )
            meta_train[:, i] = cv_preds[:, 1]
    
    # Step 2: Get predictions for test set
    print("\n[ENSEMBLE] Generating test set meta-features...")
    meta_test = np.zeros((len(X_test), len(models)))
    
    for i, (name, model) in enumerate(models.items()):
        if name == 'isolation_forest':
            raw_scores = model.decision_function(X_test)
            scores = -raw_scores
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            meta_test[:, i] = scores
        else:
            meta_test[:, i] = model.predict_proba(X_test)[:, 1]
    
    # Step 3: Train meta-classifier
    print("\n[ENSEMBLE] Training meta-classifier (Logistic Regression)...")
    meta_model = LogisticRegression(
        C=1.0, max_iter=1000, class_weight='balanced', random_state=42
    )
    meta_model.fit(meta_train, y_train)
    
    # Step 4: Evaluate ensemble
    y_prob_ensemble = meta_model.predict_proba(meta_test)[:, 1]
    y_pred_ensemble = meta_model.predict(meta_test)
    
    roc = roc_auc_score(y_test, y_prob_ensemble)
    f1 = f1_score(y_test, y_pred_ensemble, average='macro')
    recall_mule = recall_score(y_test, y_pred_ensemble, pos_label=1)
    
    print(f"\n  STACKING ENSEMBLE Results:")
    print(f"    ROC-AUC:      {roc:.4f}")
    print(f"    F1 (macro):   {f1:.4f}")
    print(f"    Recall (Mule):{recall_mule:.4f}")
    
    # Step 5: Generate risk scores
    risk_scores = y_prob_ensemble * 100
    
    # Step 6: Tier distribution
    print(f"\n  Risk Score Distribution (Test Set):")
    for tier, (low, high, icon, action) in RISK_TIERS.items():
        count = ((risk_scores >= low) & (risk_scores < high)).sum()
        pct = count / len(risk_scores) * 100
        print(f"    {icon} {tier:>10s}: {count:>4d} ({pct:.1f}%)")
    
    # Show meta-model weights
    print(f"\n  Meta-model coefficients:")
    for name, coef in zip(model_names, meta_model.coef_[0]):
        print(f"    {name:>20s}: {coef:.4f}")
    
    # Save everything
    ensemble_data = {
        'meta_model': meta_model,
        'model_names': model_names,
        'risk_tiers': RISK_TIERS,
    }
    joblib.dump(ensemble_data, os.path.join(MODEL_DIR, 'ensemble_meta.joblib'))
    print(f"\n  → Saved ensemble_meta.joblib")
    
    ensemble_metrics = {
        'model': 'Stacking Ensemble',
        'roc_auc': round(roc, 4),
        'pr_auc': 0.0,
        'f1_macro': round(f1, 4),
        'recall_mule': round(recall_mule, 4),
    }
    
    return meta_model, ensemble_metrics, risk_scores, y_prob_ensemble


def score_account(models, meta_model, account_features):
    """Score a single account and return risk tier."""
    if isinstance(account_features, pd.Series):
        account_features = account_features.to_frame().T
    
    # Get base model predictions
    meta_features = []
    for name, model in models.items():
        if name == 'isolation_forest':
            raw = model.decision_function(account_features)
            score = -raw
            meta_features.append(score[0])
        else:
            prob = model.predict_proba(account_features)[:, 1]
            meta_features.append(prob[0])
    
    # Meta-classifier prediction
    meta_input = np.array(meta_features).reshape(1, -1)
    risk_score = meta_model.predict_proba(meta_input)[:, 1][0] * 100
    
    # Determine tier
    tier_name = 'Low'
    tier_icon = '🟢'
    tier_action = 'No action required'
    for name, (low, high, icon, action) in RISK_TIERS.items():
        if low <= risk_score < high:
            tier_name = name
            tier_icon = icon
            tier_action = action
            break
    if risk_score >= 80:
        tier_name = 'Critical'
        tier_icon = '🔴'
        tier_action = 'Immediate investigation + account freeze'
    
    return {
        'risk_score': round(risk_score, 2),
        'tier': tier_name,
        'tier_icon': tier_icon,
        'action': tier_action,
        'base_scores': dict(zip(models.keys(), meta_features))
    }


def run_ensemble(models=None, test_data=None):
    """Run the ensemble building pipeline."""
    print("\n" + "="*60)
    print("  BOI MULE ACCOUNT DETECTION — STACKING ENSEMBLE")
    print("="*60)
    
    if models is None:
        print("[ENSEMBLE] Loading pre-trained models...")
        models = {
            'lightgbm': joblib.load(os.path.join(MODEL_DIR, 'lightgbm_model.joblib')),
            'xgboost': joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.joblib')),
            'random_forest': joblib.load(os.path.join(MODEL_DIR, 'random_forest_model.joblib')),
            'isolation_forest': joblib.load(os.path.join(MODEL_DIR, 'isolation_forest_model.joblib')),
        }
    
    if test_data is None:
        test_data = joblib.load(os.path.join(MODEL_DIR, 'test_data.joblib'))
    
    X_train = test_data['X_train']
    X_test = test_data['X_test']
    y_train = test_data['y_train']
    y_test = test_data['y_test']
    
    meta_model, metrics, risk_scores, y_prob = build_stacking_ensemble(
        models, X_train, y_train, X_test, y_test
    )
    
    # Save risk scores for evaluation
    results = pd.DataFrame({
        'y_true': y_test.values,
        'risk_score': risk_scores,
        'y_prob': y_prob
    })
    results.to_csv(os.path.join(OUTPUT_DIR, 'ensemble_results.csv'), index=False)
    
    print("\n" + "="*60)
    print("  ENSEMBLE COMPLETE")
    print("="*60)
    
    return meta_model, metrics, risk_scores


if __name__ == '__main__':
    run_ensemble()
