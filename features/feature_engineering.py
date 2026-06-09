"""
BOI Mule Account Detection — Feature Engineering
==================================================
Handles missing values, encoding, feature selection, and new feature creation.
"""

import pandas as pd
import numpy as np
import os
import warnings
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')

TARGET_COL = 'F3890'
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Columns known to be categorical / metadata
CATEGORICAL_COLS = ['F2230', 'F3886', 'F3888', 'F3889', 'F3891', 'F3892', 'F3893']
DROP_COLS_STATIC = ['F2230', 'F3889', 'F3892', 'F3893']  # Single-value or irrelevant


def create_binary_target(df):
    """Convert multi-class target to binary: Mule (1) vs Non-Mule (0)."""
    print("[FE] Creating binary target: M=1, R/SU/U=0")
    df = df.copy()
    df['target'] = (df[TARGET_COL] == 'M').astype(int)
    print(f"  Mule (1): {df['target'].sum()}  |  Non-Mule (0): {(df['target'] == 0).sum()}")
    return df


def drop_bad_columns(df, missing_threshold=70):
    """Drop columns with too many missing values or zero variance."""
    print(f"\n[FE] Dropping columns with >{missing_threshold}% missing or zero variance...")
    
    n_before = df.shape[1]
    
    # Drop static metadata columns
    drop_existing = [c for c in DROP_COLS_STATIC if c in df.columns]
    df = df.drop(columns=drop_existing)
    print(f"  Dropped {len(drop_existing)} static/irrelevant columns: {drop_existing}")
    
    # Drop target and original target
    feature_cols = [c for c in df.columns if c not in [TARGET_COL, 'target', 'Unnamed: 0']]
    
    # Calculate missing percentage
    missing_pct = df[feature_cols].isnull().sum() / len(df) * 100
    cols_to_drop = missing_pct[missing_pct > missing_threshold].index.tolist()
    df = df.drop(columns=cols_to_drop)
    print(f"  Dropped {len(cols_to_drop)} columns with >{missing_threshold}% missing")
    
    # Remove zero-variance numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ['target']]
    zero_var = [c for c in numeric_cols if df[c].var() == 0 or df[c].nunique() <= 1]
    df = df.drop(columns=zero_var)
    print(f"  Dropped {len(zero_var)} zero-variance columns")
    
    print(f"  Columns: {n_before} → {df.shape[1]}")
    return df


def impute_missing(df):
    """Impute remaining missing values."""
    print("\n[FE] Imputing missing values...")
    
    # Separate target
    target = df['target'].copy() if 'target' in df.columns else None
    target_orig = df[TARGET_COL].copy() if TARGET_COL in df.columns else None
    
    # Numeric imputation (median)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != 'target']
    
    if numeric_cols:
        imputer = SimpleImputer(strategy='median')
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        joblib.dump(imputer, os.path.join(MODEL_DIR, 'imputer.joblib'))
        print(f"  Imputed {len(numeric_cols)} numeric columns (median)")
    
    # Categorical imputation (mode)
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    cat_cols = [c for c in cat_cols if c != TARGET_COL]
    
    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])
    
    if cat_cols:
        print(f"  Imputed {len(cat_cols)} categorical columns (mode)")
    
    # Restore target
    if target is not None:
        df['target'] = target
    if target_orig is not None:
        df[TARGET_COL] = target_orig
    
    remaining_missing = df.isnull().sum().sum()
    print(f"  Remaining missing values: {remaining_missing}")
    return df


def encode_categoricals(df):
    """Encode categorical features."""
    print("\n[FE] Encoding categorical features...")
    
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    cat_cols = [c for c in cat_cols if c != TARGET_COL]
    
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"  Encoded {col}: {len(le.classes_)} classes → {list(le.classes_)[:5]}")
    
    if encoders:
        joblib.dump(encoders, os.path.join(MODEL_DIR, 'label_encoders.joblib'))
    
    return df


def remove_high_correlation(df, threshold=0.95):
    """Remove one feature from highly correlated pairs."""
    print(f"\n[FE] Removing features with |r| > {threshold}...")
    
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c not in ['target']]
    
    if len(feature_cols) > 1000:
        # Subsample for speed
        print(f"  Too many features ({len(feature_cols)}), using variance-based selection first...")
        variances = df[feature_cols].var().sort_values(ascending=False)
        feature_cols = variances.head(1000).index.tolist()
    
    corr_matrix = df[feature_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col] > threshold].tolist()
        if high_corr:
            to_drop.add(col)
    
    df = df.drop(columns=list(to_drop), errors='ignore')
    print(f"  Removed {len(to_drop)} highly correlated features")
    return df


def engineer_features(df):
    """Create new features from existing ones."""
    print("\n[FE] Engineering new features...")
    
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c not in ['target']]
    
    n_before = df.shape[1]
    
    # 1. Row-level statistical features across all numeric features
    numeric_data = df[feature_cols]
    df['feat_row_mean'] = numeric_data.mean(axis=1)
    df['feat_row_std'] = numeric_data.std(axis=1)
    df['feat_row_max'] = numeric_data.max(axis=1)
    df['feat_row_min'] = numeric_data.min(axis=1)
    df['feat_row_range'] = df['feat_row_max'] - df['feat_row_min']
    df['feat_row_skew'] = numeric_data.skew(axis=1)
    df['feat_row_kurtosis'] = numeric_data.kurtosis(axis=1)
    
    # 2. Count of zeros per row (indicator of dormancy/inactivity)
    df['feat_zero_count'] = (numeric_data == 0).sum(axis=1)
    df['feat_zero_pct'] = df['feat_zero_count'] / len(feature_cols) * 100
    
    # 3. Count of negative values (potential anomaly indicator)
    df['feat_neg_count'] = (numeric_data < 0).sum(axis=1)
    
    # 4. Non-zero feature count (activity level)
    df['feat_nonzero_count'] = (numeric_data != 0).sum(axis=1)
    
    # 5. Block-level statistics — divide features into blocks of ~50 and compute stats
    block_size = 50
    for i in range(0, min(len(feature_cols), 500), block_size):
        block = feature_cols[i:i + block_size]
        if len(block) >= 10:
            block_name = f'block_{i//block_size}'
            df[f'feat_{block_name}_mean'] = df[block].mean(axis=1)
            df[f'feat_{block_name}_std'] = df[block].std(axis=1)
            df[f'feat_{block_name}_max'] = df[block].max(axis=1)
    
    n_new = df.shape[1] - n_before
    print(f"  Created {n_new} new engineered features")
    
    return df


def select_features_mi(df, n_features=300):
    """Select top features using Mutual Information."""
    print(f"\n[FE] Selecting top {n_features} features via Mutual Information...")
    
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c not in ['target']]
    
    if len(feature_cols) <= n_features:
        print(f"  Only {len(feature_cols)} features — keeping all")
        return df, feature_cols
    
    X = df[feature_cols].fillna(0)
    y = df['target']
    
    # Use a subsample for MI calculation if dataset is large
    if len(X) > 5000:
        sample_idx = np.random.RandomState(42).choice(len(X), 5000, replace=False)
        X_sample = X.iloc[sample_idx]
        y_sample = y.iloc[sample_idx]
    else:
        X_sample = X
        y_sample = y
    
    mi_scores = mutual_info_classif(X_sample, y_sample, random_state=42, n_neighbors=5)
    mi_series = pd.Series(mi_scores, index=feature_cols).sort_values(ascending=False)
    
    selected = mi_series.head(n_features).index.tolist()
    
    # Keep target and original target columns
    keep_cols = selected + ['target']
    if TARGET_COL in df.columns:
        keep_cols.append(TARGET_COL)
    keep_cols = [c for c in keep_cols if c in df.columns]
    
    df_selected = df[keep_cols]
    
    print(f"  Selected {len(selected)} features from {len(feature_cols)}")
    print(f"  Top 10 MI features: {selected[:10]}")
    
    # Save feature list
    joblib.dump(selected, os.path.join(MODEL_DIR, 'selected_features.joblib'))
    
    return df_selected, selected


def scale_features(df, feature_cols):
    """Standardize numeric features."""
    print("\n[FE] Scaling features (StandardScaler)...")
    
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))
    
    print(f"  Scaled {len(feature_cols)} features")
    return df, scaler


def run_feature_engineering(df=None, data_path=None, n_features=300):
    """Run the complete feature engineering pipeline."""
    print("\n" + "="*60)
    print("  BOI MULE ACCOUNT DETECTION — FEATURE ENGINEERING")
    print("="*60)
    
    if df is None:
        if data_path is None:
            data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'DataSet.csv')
        df = pd.read_csv(data_path, low_memory=False)
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
    
    # Step 1: Create binary target
    df = create_binary_target(df)
    
    # Step 2: Drop bad columns
    df = drop_bad_columns(df, missing_threshold=70)
    
    # Step 3: Impute missing values
    df = impute_missing(df)
    
    # Step 4: Encode categoricals
    df = encode_categoricals(df)
    
    # Step 5: Remove high correlation
    df = remove_high_correlation(df, threshold=0.95)
    
    # Step 6: Engineer new features
    df = engineer_features(df)
    
    # Step 7: Feature selection via Mutual Information
    df, selected_features = select_features_mi(df, n_features=n_features)
    
    # Step 8: Scale features
    feature_cols = [c for c in selected_features if c in df.columns]
    df_scaled = df.copy()
    df_scaled, scaler = scale_features(df_scaled, feature_cols)
    
    # Save processed dataset
    processed_path = os.path.join(OUTPUT_DIR, 'processed_data.csv')
    df.to_csv(processed_path, index=False)
    print(f"\n[FE] Saved processed dataset to {processed_path}")
    print(f"[FE] Final shape: {df.shape}")
    
    print("\n" + "="*60)
    print("  FEATURE ENGINEERING COMPLETE")
    print("="*60)
    
    return df, feature_cols


if __name__ == '__main__':
    run_feature_engineering()
