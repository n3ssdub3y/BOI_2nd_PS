"""
BOI Mule Account Detection — Full Pipeline Orchestrator
=========================================================
Runs the complete pipeline: EDA → Feature Engineering → Training → Ensemble → Evaluation
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

DATA_PATH = os.path.join(PROJECT_ROOT, 'DataSet.csv')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
os.makedirs(os.path.join(OUTPUT_DIR, 'plots'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'models'), exist_ok=True)


def print_banner(text):
    """Print a banner message."""
    print("\n" + "+" + "=" * 60 + "+")
    print("|" + text.center(60) + "|")
    print("+" + "=" * 60 + "+")


def main():
    """Run the complete pipeline."""
    start_time = time.time()
    
    print_banner("BOI MULE ACCOUNT DETECTION PIPELINE")
    print(f"  Data: {DATA_PATH}")
    print(f"  Output: {OUTPUT_DIR}")
    
    # ── Phase 1: EDA ────────────────────────────────────────────────────────
    print_banner("PHASE 1: EXPLORATORY DATA ANALYSIS")
    from eda.exploratory_analysis import run_eda
    df = run_eda(DATA_PATH)
    
    # ── Phase 2: Feature Engineering ────────────────────────────────────────
    print_banner("PHASE 2: FEATURE ENGINEERING")
    from features.feature_engineering import run_feature_engineering
    df_processed, feature_cols = run_feature_engineering(df=df, n_features=300)
    
    # ── Phase 3: Model Training ─────────────────────────────────────────────
    print_banner("PHASE 3: MODEL TRAINING")
    from models.train import run_training
    models, all_metrics, test_data = run_training(df=df_processed, feature_cols=feature_cols)
    
    # ── Phase 4: Stacking Ensemble ──────────────────────────────────────────
    print_banner("PHASE 4: STACKING ENSEMBLE")
    from models.ensemble import run_ensemble
    meta_model, ensemble_metrics, risk_scores = run_ensemble(models=models, test_data=test_data)
    
    # ── Phase 5: Evaluation & SHAP ──────────────────────────────────────────
    print_banner("PHASE 5: EVALUATION & EXPLAINABILITY")
    from evaluation.metrics_report import run_evaluation
    reports = run_evaluation(models=models, test_data=test_data)
    
    # ── Summary ─────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print_banner("PIPELINE COMPLETE")
    
    print(f"\n  ⏱  Total time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    print(f"  📊 EDA plots saved to: outputs/plots/")
    print(f"  🤖 Models saved to: outputs/models/")
    print(f"  📈 Metrics saved to: outputs/model_metrics.csv")
    print(f"  🎯 Risk scores saved to: outputs/ensemble_results.csv")
    
    print(f"\n  Model Performance Summary:")
    print(f"  {'Model':<22s} {'ROC-AUC':>10s} {'F1':>10s} {'Recall':>10s}")
    print(f"  {'-'*52}")
    for m in all_metrics:
        print(f"  {m['model']:<22s} {m['roc_auc']:>10.4f} {m['f1_macro']:>10.4f} {m['recall_mule']:>10.4f}")
    print(f"  {ensemble_metrics['model']:<22s} {ensemble_metrics['roc_auc']:>10.4f} "
          f"{ensemble_metrics['f1_macro']:>10.4f} {ensemble_metrics['recall_mule']:>10.4f}")
    
    print(f"\n  🚀 To launch the dashboard:")
    print(f"     cd \"{PROJECT_ROOT}\"")
    print(f"     streamlit run dashboard/app.py")
    print()


if __name__ == '__main__':
    main()
