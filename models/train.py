"""
BOI Mule Account Detection — Model Training
=============================================
Trains individual models: LightGBM, XGBoost, Random Forest, Isolation Forest.
"""

import pandas as pd
import numpy as np
import os
import warnings
import joblib
import json
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (roc_auc_score, f1_score, precision_recall_curve,
                             auc, classification_report, recall_score)
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET_COL = 'target'


def prepare_data(df=None, feature_cols=None, test_size=0.2, random_state=42):
    """Prepare train/test split."""
    print("[TRAIN] Preparing data split...")
    
    if df is None:
        processed_path = os.path.join(OUTPUT_DIR, 'processed_data.csv')
        df = pd.read_csv(processed_path, low_memory=False)
        feature_cols = [c for c in df.columns if c not in ['target', 'F3890']]
    
    X = df[feature_cols].fillna(0)
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"  Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
    print(f"  Train class balance: {y_train.value_counts().to_dict()}")
    print(f"  Test class balance: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, method='smote', random_state=42):
    """Apply oversampling to training data."""
    print(f"\n[TRAIN] Applying {method.upper()} oversampling...")
    
    if method == 'smote':
        sampler = SMOTE(random_state=random_state, k_neighbors=5)
    elif method == 'adasyn':
        sampler = ADASYN(random_state=random_state)
    elif method == 'undersample':
        sampler = RandomUnderSampler(random_state=random_state)
    else:
        print("  No resampling applied")
        return X_train, y_train
    
    X_res, y_res = sampler.fit_resample(X_train, y_train)
    print(f"  Before: {dict(pd.Series(y_train).value_counts())}")
    print(f"  After:  {dict(pd.Series(y_res).value_counts())}")
    
    return X_res, y_res


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluate a single model."""
    y_pred = model.predict(X_test)
    
    # Handle predict_proba
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_prob = model.decision_function(X_test)
        # Normalize to [0, 1]
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-8)
    else:
        y_prob = y_pred.astype(float)
    
    roc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred, average='macro')
    recall_mule = recall_score(y_test, y_pred, pos_label=1)
    
    precision, recall_curve, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall_curve, precision)
    
    metrics = {
        'model': model_name,
        'roc_auc': round(roc, 4),
        'pr_auc': round(pr_auc, 4),
        'f1_macro': round(f1, 4),
        'recall_mule': round(recall_mule, 4),
    }
    
    print(f"\n  {model_name} Results:")
    print(f"    ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"    PR-AUC:       {metrics['pr_auc']:.4f}")
    print(f"    F1 (macro):   {metrics['f1_macro']:.4f}")
    print(f"    Recall (Mule):{metrics['recall_mule']:.4f}")
    
    return metrics, y_prob


def train_lightgbm(X_train, y_train, X_test, y_test):
    """Train LightGBM classifier."""
    print("\n" + "-"*50)
    print("[TRAIN] Training LightGBM...")
    
    # Calculate scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos = n_neg / max(n_pos, 1)
    
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    
    metrics, y_prob = evaluate_model(model, X_test, y_test, "LightGBM")
    
    # Save
    joblib.dump(model, os.path.join(MODEL_DIR, 'lightgbm_model.joblib'))
    print(f"  → Saved lightgbm_model.joblib")
    
    return model, metrics, y_prob


def train_xgboost(X_train, y_train, X_test, y_test):
    """Train XGBoost classifier."""
    print("\n" + "-"*50)
    print("[TRAIN] Training XGBoost...")
    
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos = n_neg / max(n_pos, 1)
    
    model = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    metrics, y_prob = evaluate_model(model, X_test, y_test, "XGBoost")
    
    joblib.dump(model, os.path.join(MODEL_DIR, 'xgboost_model.joblib'))
    print(f"  → Saved xgboost_model.joblib")
    
    return model, metrics, y_prob


def train_random_forest(X_train, y_train, X_test, y_test):
    """Train Random Forest classifier."""
    print("\n" + "-"*50)
    print("[TRAIN] Training Random Forest...")
    
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    metrics, y_prob = evaluate_model(model, X_test, y_test, "Random Forest")
    
    joblib.dump(model, os.path.join(MODEL_DIR, 'random_forest_model.joblib'))
    print(f"  → Saved random_forest_model.joblib")
    
    return model, metrics, y_prob


def train_isolation_forest(X_train, y_train, X_test, y_test):
    """Train Isolation Forest (unsupervised anomaly detection)."""
    print("\n" + "-"*50)
    print("[TRAIN] Training Isolation Forest...")
    
    # Estimate contamination from training data
    contamination = y_train.mean()
    
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples='auto',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train)
    
    # Get anomaly scores (-1 for anomaly, 1 for normal)
    raw_scores = model.decision_function(X_test)
    # Invert so anomalies have HIGH scores (for consistency with classification)
    anomaly_scores = -raw_scores
    # Normalize to [0, 1]
    anomaly_scores = (anomaly_scores - anomaly_scores.min()) / (anomaly_scores.max() - anomaly_scores.min() + 1e-8)
    
    # Convert to binary predictions using threshold
    y_pred = (anomaly_scores > 0.5).astype(int)
    
    roc = roc_auc_score(y_test, anomaly_scores)
    f1 = f1_score(y_test, y_pred, average='macro')
    recall_mule = recall_score(y_test, y_pred, pos_label=1)
    
    metrics = {
        'model': 'Isolation Forest',
        'roc_auc': round(roc, 4),
        'pr_auc': 0.0,  # Not applicable in same way
        'f1_macro': round(f1, 4),
        'recall_mule': round(recall_mule, 4),
    }
    
    print(f"\n  Isolation Forest Results:")
    print(f"    ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"    F1 (macro):   {metrics['f1_macro']:.4f}")
    print(f"    Recall (Mule):{metrics['recall_mule']:.4f}")
    
    joblib.dump(model, os.path.join(MODEL_DIR, 'isolation_forest_model.joblib'))
    print(f"  → Saved isolation_forest_model.joblib")
    
    return model, metrics, anomaly_scores


def run_training(df=None, feature_cols=None):
    """Run the complete training pipeline."""
    print("\n" + "="*60)
    print("  BOI MULE ACCOUNT DETECTION — MODEL TRAINING")
    print("="*60)
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df, feature_cols)
    
    # Apply SMOTE
    X_train_res, y_train_res = apply_smote(X_train, y_train, method='smote')
    
    # Train models
    all_metrics = []
    models = {}
    probas = {}
    
    # 1. LightGBM
    lgbm_model, lgbm_metrics, lgbm_prob = train_lightgbm(X_train_res, y_train_res, X_test, y_test)
    all_metrics.append(lgbm_metrics)
    models['lightgbm'] = lgbm_model
    probas['lightgbm'] = lgbm_prob
    
    # 2. XGBoost
    xgb_model, xgb_metrics, xgb_prob = train_xgboost(X_train_res, y_train_res, X_test, y_test)
    all_metrics.append(xgb_metrics)
    models['xgboost'] = xgb_model
    probas['xgboost'] = xgb_prob
    
    # 3. Random Forest
    rf_model, rf_metrics, rf_prob = train_random_forest(X_train_res, y_train_res, X_test, y_test)
    all_metrics.append(rf_metrics)
    models['random_forest'] = rf_model
    probas['random_forest'] = rf_prob
    
    # 4. Isolation Forest (trained on original data, not SMOTE)
    iso_model, iso_metrics, iso_prob = train_isolation_forest(X_train, y_train, X_test, y_test)
    all_metrics.append(iso_metrics)
    models['isolation_forest'] = iso_model
    probas['isolation_forest'] = iso_prob
    
    # Summary table
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    metrics_df = pd.DataFrame(all_metrics)
    print(metrics_df.to_string(index=False))
    
    # Save metrics
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'model_metrics.csv'), index=False)
    
    # Save test data for ensemble
    test_data = {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'X_train_res': X_train_res, 'y_train_res': y_train_res,
        'probas': probas
    }
    joblib.dump(test_data, os.path.join(MODEL_DIR, 'test_data.joblib'))
    
    print("\n" + "="*60)
    print("  MODEL TRAINING COMPLETE")
    print("="*60)
    
    return models, all_metrics, test_data


if __name__ == '__main__':
    run_training()
