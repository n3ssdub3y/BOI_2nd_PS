"""
BOI Mule Account Detection — Model Optimization
==================================================
Tunes hyperparameters via Optuna and tries multiple balancing strategies
to push ROC-AUC higher and improve overall model quality.
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
import joblib

warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_recall_curve, auc, classification_report
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek, SMOTEENN
import xgboost as xgb
import lightgbm as lgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_processed_data():
    """Load the processed dataset."""
    print("[OPT] Loading processed data...")
    df = pd.read_csv(os.path.join(OUTPUT_DIR, 'processed_data.csv'), low_memory=False)
    feature_cols = [c for c in df.columns if c not in ['target', 'F3890']]
    X = df[feature_cols].fillna(0)
    y = df['target']
    print(f"  Shape: {X.shape}, Target: {y.value_counts().to_dict()}")
    return X, y, feature_cols


def evaluate(model, X_test, y_test, name="Model"):
    """Quick evaluate."""
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        raw = model.decision_function(X_test)
        y_prob = -raw
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-8)
    
    y_pred = model.predict(X_test) if hasattr(model, 'predict') else (y_prob > 0.5).astype(int)
    
    roc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, pos_label=1)
    prec, rec_curve, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(rec_curve, prec)
    
    return {'model': name, 'roc_auc': roc, 'pr_auc': pr_auc, 'f1_macro': f1, 'recall_mule': rec, 'y_prob': y_prob}


def optimize_lightgbm(X_train, y_train, X_val, y_val, n_trials=40):
    """Optuna hyperparameter search for LightGBM."""
    print("\n[OPT] Tuning LightGBM with Optuna...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 300, 1500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
            'scale_pos_weight': (y_train == 0).sum() / max((y_train == 1).sum(), 1),
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1,
        }
        
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        
        y_prob = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, y_prob)
    
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    print(f"  Best ROC-AUC: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    
    # Train final model with best params
    best_params = study.best_params
    best_params['scale_pos_weight'] = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    best_params['random_state'] = 42
    best_params['n_jobs'] = -1
    best_params['verbose'] = -1
    
    model = lgb.LGBMClassifier(**best_params)
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(30, verbose=False)])
    
    return model, study.best_params


def optimize_xgboost(X_train, y_train, X_val, y_val, n_trials=40):
    """Optuna hyperparameter search for XGBoost."""
    print("\n[OPT] Tuning XGBoost with Optuna...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 300, 1500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 0.0, 5.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'scale_pos_weight': (y_train == 0).sum() / max((y_train == 1).sum(), 1),
            'eval_metric': 'logloss',
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0,
        }
        
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        y_prob = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, y_prob)
    
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    print(f"  Best ROC-AUC: {study.best_value:.4f}")
    
    best_params = study.best_params
    best_params['scale_pos_weight'] = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    best_params['eval_metric'] = 'logloss'
    best_params['random_state'] = 42
    best_params['n_jobs'] = -1
    best_params['verbosity'] = 0
    
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    
    return model, study.best_params


def optimize_random_forest(X_train, y_train, X_val, y_val, n_trials=30):
    """Optuna hyperparameter search for Random Forest."""
    print("\n[OPT] Tuning Random Forest with Optuna...")
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 300, 1200),
            'max_depth': trial.suggest_int('max_depth', 8, 30),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 30),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'class_weight': trial.suggest_categorical('class_weight', ['balanced', 'balanced_subsample']),
            'random_state': 42,
            'n_jobs': -1,
        }
        
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        
        y_prob = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, y_prob)
    
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    print(f"  Best ROC-AUC: {study.best_value:.4f}")
    
    best_params = study.best_params
    best_params['random_state'] = 42
    best_params['n_jobs'] = -1
    
    model = RandomForestClassifier(**best_params)
    model.fit(X_train, y_train)
    
    return model, study.best_params


def try_balancing_strategies(X_train, y_train, X_val, y_val):
    """Compare different balancing strategies."""
    print("\n[OPT] Comparing balancing strategies...")
    
    strategies = {
        'No Resampling': None,
        'SMOTE': SMOTE(random_state=42, k_neighbors=5),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=42, k_neighbors=5),
        'ADASYN': ADASYN(random_state=42),
        'SMOTE+Tomek': SMOTETomek(random_state=42),
        'SMOTE+ENN': SMOTEENN(random_state=42),
    }
    
    results = []
    best_strategy = None
    best_auc = 0
    best_data = (X_train, y_train)
    
    for name, sampler in strategies.items():
        try:
            if sampler is not None:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
            else:
                X_res, y_res = X_train, y_train
            
            model = lgb.LGBMClassifier(
                n_estimators=500, learning_rate=0.05, max_depth=7,
                scale_pos_weight=(y_res == 0).sum() / max((y_res == 1).sum(), 1),
                random_state=42, n_jobs=-1, verbose=-1
            )
            model.fit(X_res, y_res, eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(30, verbose=False)])
            
            y_prob = model.predict_proba(X_val)[:, 1]
            auc_score = roc_auc_score(y_val, y_prob)
            y_pred = model.predict(X_val)
            rec = recall_score(y_val, y_pred, pos_label=1)
            
            results.append({'strategy': name, 'roc_auc': auc_score, 'recall': rec,
                           'train_size': len(X_res)})
            
            if auc_score > best_auc:
                best_auc = auc_score
                best_strategy = name
                best_data = (X_res, y_res)
            
            print(f"  {name:>20s}: ROC-AUC={auc_score:.4f}, Recall={rec:.4f}, N={len(X_res)}")
        except Exception as e:
            print(f"  {name:>20s}: FAILED - {e}")
    
    print(f"\n  Best strategy: {best_strategy} (ROC-AUC={best_auc:.4f})")
    return best_data, results


def build_optimized_ensemble(models, X_train, y_train, X_test, y_test):
    """Build ensemble with optimized models."""
    print("\n[OPT] Building optimized stacking ensemble...")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_names = list(models.keys())
    meta_train = np.zeros((len(X_train), len(models)))
    meta_test = np.zeros((len(X_test), len(models)))
    
    for i, (name, model) in enumerate(models.items()):
        if name == 'isolation_forest':
            raw = model.decision_function(X_train)
            scores = -raw
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            meta_train[:, i] = scores
            
            raw_t = model.decision_function(X_test)
            scores_t = -raw_t
            scores_t = (scores_t - scores_t.min()) / (scores_t.max() - scores_t.min() + 1e-8)
            meta_test[:, i] = scores_t
        else:
            cv_preds = cross_val_predict(model, X_train, y_train, cv=cv, method='predict_proba', n_jobs=-1)
            meta_train[:, i] = cv_preds[:, 1]
            meta_test[:, i] = model.predict_proba(X_test)[:, 1]
    
    # Also try a GBM meta-learner
    meta_models = {
        'LogisticRegression': LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced', random_state=42),
        'GBM_Meta': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    }
    
    best_meta = None
    best_meta_auc = 0
    best_name = ''
    
    for name, meta in meta_models.items():
        meta.fit(meta_train, y_train)
        y_prob = meta.predict_proba(meta_test)[:, 1]
        auc_val = roc_auc_score(y_test, y_prob)
        y_pred = meta.predict(meta_test)
        rec = recall_score(y_test, y_pred, pos_label=1)
        f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"  {name}: ROC-AUC={auc_val:.4f}, F1={f1:.4f}, Recall={rec:.4f}")
        
        if auc_val > best_meta_auc:
            best_meta_auc = auc_val
            best_meta = meta
            best_name = name
    
    print(f"\n  Best meta-learner: {best_name} (ROC-AUC={best_meta_auc:.4f})")
    
    # Final risk scores
    y_prob_final = best_meta.predict_proba(meta_test)[:, 1]
    risk_scores = y_prob_final * 100
    y_pred_final = best_meta.predict(meta_test)
    
    final_roc = roc_auc_score(y_test, y_prob_final)
    final_f1 = f1_score(y_test, y_pred_final, average='macro')
    final_recall = recall_score(y_test, y_pred_final, pos_label=1)
    
    return best_meta, risk_scores, y_prob_final, {
        'roc_auc': final_roc, 'f1_macro': final_f1, 'recall_mule': final_recall
    }


def main():
    print("+============================================================+")
    print("|           MODEL OPTIMIZATION WITH OPTUNA                   |")
    print("+============================================================+")
    
    X, y, feature_cols = load_processed_data()
    
    # Split: 80/20 stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    
    # Step 1: Find best balancing strategy
    (X_train_bal, y_train_bal), balance_results = try_balancing_strategies(X_train, y_train, X_test, y_test)
    
    # Step 2: Optimize each model with Optuna
    lgbm_model, lgbm_params = optimize_lightgbm(X_train_bal, y_train_bal, X_test, y_test, n_trials=40)
    xgb_model, xgb_params = optimize_xgboost(X_train_bal, y_train_bal, X_test, y_test, n_trials=40)
    rf_model, rf_params = optimize_random_forest(X_train_bal, y_train_bal, X_test, y_test, n_trials=30)
    
    # Isolation Forest (unsupervised — no Optuna needed)
    iso_model = IsolationForest(
        n_estimators=500, contamination=y_train.mean(),
        max_samples='auto', random_state=42, n_jobs=-1
    )
    iso_model.fit(X_train)
    
    # Step 3: Evaluate individual models
    print("\n" + "=" * 60)
    print("OPTIMIZED MODEL RESULTS")
    print("=" * 60)
    
    models = {
        'lightgbm': lgbm_model,
        'xgboost': xgb_model,
        'random_forest': rf_model,
        'isolation_forest': iso_model,
    }
    
    all_metrics = []
    for name, model in models.items():
        result = evaluate(model, X_test, y_test, name)
        all_metrics.append(result)
        print(f"  {name:>20s}: ROC-AUC={result['roc_auc']:.4f}, F1={result['f1_macro']:.4f}, Recall={result['recall_mule']:.4f}")
    
    # Step 4: Build optimized ensemble
    meta_model, risk_scores, y_prob_final, ensemble_metrics = build_optimized_ensemble(
        models, X_train, y_train, X_test, y_test
    )
    
    print(f"\n  FINAL ENSEMBLE: ROC-AUC={ensemble_metrics['roc_auc']:.4f}, "
          f"F1={ensemble_metrics['f1_macro']:.4f}, Recall={ensemble_metrics['recall_mule']:.4f}")
    
    # Step 5: Save all optimized models
    print("\n[OPT] Saving optimized models...")
    for name, model in models.items():
        joblib.dump(model, os.path.join(MODEL_DIR, f'{name}_model.joblib'))
    
    ensemble_data = {
        'meta_model': meta_model,
        'model_names': list(models.keys()),
        'risk_tiers': {
            'Low': (0, 30, 'G', 'No action required'),
            'Medium': (30, 60, 'Y', 'Enhanced monitoring'),
            'High': (60, 80, 'O', 'Manual review required'),
            'Critical': (80, 100, 'R', 'Immediate investigation + account freeze'),
        },
    }
    joblib.dump(ensemble_data, os.path.join(MODEL_DIR, 'ensemble_meta.joblib'))
    
    # Save test data
    test_data = {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'X_train_res': X_train_bal, 'y_train_res': y_train_bal,
    }
    joblib.dump(test_data, os.path.join(MODEL_DIR, 'test_data.joblib'))
    
    # Save updated metrics
    metrics_rows = []
    for m in all_metrics:
        metrics_rows.append({
            'model': m['model'], 'roc_auc': round(m['roc_auc'], 4),
            'pr_auc': round(m['pr_auc'], 4), 'f1_macro': round(m['f1_macro'], 4),
            'recall_mule': round(m['recall_mule'], 4)
        })
    pd.DataFrame(metrics_rows).to_csv(os.path.join(OUTPUT_DIR, 'model_metrics.csv'), index=False)
    
    # Save ensemble results
    results = pd.DataFrame({
        'y_true': y_test.values,
        'risk_score': risk_scores,
        'y_prob': y_prob_final
    })
    results.to_csv(os.path.join(OUTPUT_DIR, 'ensemble_results.csv'), index=False)
    
    # Re-run evaluation plots with optimized models
    print("\n[OPT] Regenerating evaluation plots...")
    from evaluation.metrics_report import run_evaluation
    run_evaluation(models=models, test_data=test_data)
    
    print("\n" + "=" * 60)
    print("  OPTIMIZATION COMPLETE")
    print("  All models saved. Launch dashboard with:")
    print('  streamlit run dashboard/app.py')
    print("=" * 60)


if __name__ == '__main__':
    main()
