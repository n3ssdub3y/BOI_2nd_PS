"""
BOI Mule Account Detection — Exploratory Data Analysis
========================================================
Generates comprehensive EDA plots and statistics.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# ── Plot style ──────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
PLOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

TARGET_COL = 'F3890'
TARGET_MAP = {'M': 'Mule', 'SU': 'Suspect', 'R': 'Regular', 'U': 'Unknown'}


def load_data(path=None):
    """Load the dataset."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'DataSet.csv')
    print(f"[EDA] Loading dataset from {path}...")
    df = pd.read_csv(path, low_memory=False)
    # Drop unnamed index column
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    print(f"[EDA] Dataset shape: {df.shape}")
    return df


def basic_info(df):
    """Print basic dataset info."""
    print("\n" + "="*60)
    print("BASIC DATASET INFO")
    print("="*60)
    print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nDtype distribution:")
    print(df.dtypes.value_counts().to_string())
    print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    return {
        'n_rows': df.shape[0],
        'n_cols': df.shape[1],
        'dtypes': df.dtypes.value_counts().to_dict()
    }


def class_distribution(df):
    """Analyze and plot target class distribution."""
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION")
    print("="*60)
    
    dist = df[TARGET_COL].value_counts()
    dist_pct = df[TARGET_COL].value_counts(normalize=True) * 100
    
    for cls in dist.index:
        label = TARGET_MAP.get(cls, cls)
        print(f"  {label:>10s} ({cls}): {dist[cls]:>5d}  ({dist_pct[cls]:.1f}%)")
    
    # Binary split info
    n_mule = dist.get('M', 0)
    n_non_mule = dist.sum() - n_mule
    print(f"\n  Binary split: Mule={n_mule} ({n_mule/dist.sum()*100:.1f}%) | Non-Mule={n_non_mule} ({n_non_mule/dist.sum()*100:.1f}%)")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart — multi-class
    colors = ['#e74c3c', '#f39c12', '#2ecc71', '#3498db']
    labels = [f"{TARGET_MAP.get(c, c)} ({c})" for c in dist.index]
    bars = axes[0].bar(labels, dist.values, color=colors[:len(dist)], edgecolor='white', linewidth=1.5)
    axes[0].set_title('Target Class Distribution (Multi-class)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12)
    for bar, val in zip(bars, dist.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
                     f'{val}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Pie chart — binary
    binary_dist = pd.Series({'Mule (M)': n_mule, 'Non-Mule': n_non_mule})
    axes[1].pie(binary_dist.values, labels=binary_dist.index, autopct='%1.1f%%',
                colors=['#e74c3c', '#2ecc71'], startangle=90,
                textprops={'fontsize': 12, 'fontweight': 'bold'},
                wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    axes[1].set_title('Binary Split (Mule vs Non-Mule)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'class_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved class_distribution.png")
    
    return dist


def missing_value_analysis(df):
    """Analyze missing values."""
    print("\n" + "="*60)
    print("MISSING VALUE ANALYSIS")
    print("="*60)
    
    missing_pct = df.isnull().sum() / len(df) * 100
    
    bins = [
        ('100% missing', (missing_pct == 100).sum()),
        ('90–99% missing', ((missing_pct >= 90) & (missing_pct < 100)).sum()),
        ('50–90% missing', ((missing_pct >= 50) & (missing_pct < 90)).sum()),
        ('10–50% missing', ((missing_pct >= 10) & (missing_pct < 50)).sum()),
        ('1–10% missing', ((missing_pct >= 1) & (missing_pct < 10)).sum()),
        ('< 1% missing', ((missing_pct > 0) & (missing_pct < 1)).sum()),
        ('0% missing', (missing_pct == 0).sum()),
    ]
    
    for label, count in bins:
        print(f"  {label:>20s}: {count:>5d} columns")
    
    # Plot missing value distribution
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Histogram of missing percentages
    axes[0].hist(missing_pct[missing_pct > 0], bins=50, color='#e74c3c', edgecolor='white', alpha=0.8)
    axes[0].set_title('Distribution of Missing Values (%)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Missing %', fontsize=12)
    axes[0].set_ylabel('Number of Columns', fontsize=12)
    axes[0].axvline(x=70, color='black', linestyle='--', linewidth=2, label='70% threshold')
    axes[0].legend(fontsize=11)
    
    # Bar chart of bins
    bin_labels = [b[0] for b in bins]
    bin_counts = [b[1] for b in bins]
    bar_colors = ['#c0392b', '#e74c3c', '#f39c12', '#f1c40f', '#2ecc71', '#27ae60', '#1abc9c']
    axes[1].barh(bin_labels[::-1], bin_counts[::-1], color=bar_colors[::-1], edgecolor='white')
    axes[1].set_title('Missing Value Summary by Bucket', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Number of Columns', fontsize=12)
    for i, (label, count) in enumerate(zip(bin_labels[::-1], bin_counts[::-1])):
        axes[1].text(count + 10, i, str(count), va='center', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'missing_values.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved missing_values.png")
    
    return missing_pct


def correlation_analysis(df, top_n=30):
    """Analyze correlations among numeric features (sampled for speed)."""
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS")
    print("="*60)
    
    # Select numeric columns with < 50% missing
    numeric_df = df.select_dtypes(include=[np.number])
    missing_pct = numeric_df.isnull().sum() / len(numeric_df) * 100
    good_cols = missing_pct[missing_pct < 50].index.tolist()
    
    if len(good_cols) > 500:
        # Sample columns by variance for manageable correlation matrix
        variances = numeric_df[good_cols].var().dropna().sort_values(ascending=False)
        good_cols = variances.head(200).index.tolist()
    
    print(f"  Analyzing {len(good_cols)} numeric columns")
    
    corr_matrix = numeric_df[good_cols].corr()
    
    # Find highly correlated pairs
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr = []
    for col in upper.columns:
        for row in upper.index:
            val = upper.loc[row, col]
            if pd.notna(val) and abs(val) > 0.95:
                high_corr.append((row, col, val))
    
    high_corr.sort(key=lambda x: abs(x[2]), reverse=True)
    print(f"  Found {len(high_corr)} pairs with |r| > 0.95")
    if high_corr:
        print(f"  Top 5 correlated pairs:")
        for f1, f2, r in high_corr[:5]:
            print(f"    {f1} ↔ {f2}: r={r:.4f}")
    
    # Plot top N features correlation heatmap
    if len(good_cols) >= top_n:
        subset = good_cols[:top_n]
    else:
        subset = good_cols
    
    fig, ax = plt.subplots(figsize=(14, 12))
    corr_sub = numeric_df[subset].corr()
    mask = np.triu(np.ones_like(corr_sub, dtype=bool))
    sns.heatmap(corr_sub, mask=mask, cmap='RdBu_r', center=0, 
                square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Correlation"})
    ax.set_title(f'Correlation Heatmap (Top {len(subset)} Features by Variance)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved correlation_heatmap.png")
    
    return len(high_corr)


def distribution_plots(df, top_n=12):
    """Plot distributions of top features by variance."""
    print("\n" + "="*60)
    print("FEATURE DISTRIBUTIONS")
    print("="*60)
    
    numeric_df = df.select_dtypes(include=[np.number])
    missing_pct = numeric_df.isnull().sum() / len(numeric_df) * 100
    good_cols = missing_pct[missing_pct < 30].index.tolist()
    
    variances = numeric_df[good_cols].var().dropna().sort_values(ascending=False)
    top_features = variances.head(top_n).index.tolist()
    
    print(f"  Plotting distributions for top {len(top_features)} features by variance")
    
    n_cols = 3
    n_rows = (len(top_features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()
    
    for i, feat in enumerate(top_features):
        ax = axes[i]
        data = df[feat].dropna()
        
        # Split by target
        for cls, color, label in [('M', '#e74c3c', 'Mule'), ('R', '#2ecc71', 'Regular')]:
            subset = df[df[TARGET_COL] == cls][feat].dropna()
            if len(subset) > 0:
                ax.hist(subset, bins=30, alpha=0.5, color=color, label=label, density=True)
        
        ax.set_title(feat, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
    
    # Hide unused axes
    for j in range(len(top_features), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('Feature Distributions: Mule vs Regular', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'feature_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved feature_distributions.png")


def outlier_detection(df, top_n=20):
    """Detect outliers using IQR method."""
    print("\n" + "="*60)
    print("OUTLIER DETECTION")
    print("="*60)
    
    numeric_df = df.select_dtypes(include=[np.number])
    missing_pct = numeric_df.isnull().sum() / len(numeric_df) * 100
    good_cols = missing_pct[missing_pct < 30].index.tolist()
    
    outlier_counts = {}
    for col in good_cols:
        data = numeric_df[col].dropna()
        if len(data) == 0:
            continue
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:
            continue
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((data < lower) | (data > upper)).sum()
        outlier_counts[col] = n_outliers
    
    outlier_series = pd.Series(outlier_counts).sort_values(ascending=False)
    print(f"  Columns with outliers: {(outlier_series > 0).sum()} / {len(good_cols)}")
    print(f"\n  Top {top_n} columns by outlier count:")
    for col, count in outlier_series.head(top_n).items():
        pct = count / len(df) * 100
        print(f"    {col}: {count} outliers ({pct:.1f}%)")
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))
    top = outlier_series.head(top_n)
    bars = ax.bar(range(len(top)), top.values, color='#e74c3c', edgecolor='white', alpha=0.8)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(top.index, rotation=45, ha='right', fontsize=9)
    ax.set_title(f'Top {top_n} Features by Outlier Count (IQR Method)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Outliers', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'outlier_detection.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved outlier_detection.png")


def categorical_analysis(df):
    """Analyze categorical features."""
    print("\n" + "="*60)
    print("CATEGORICAL FEATURE ANALYSIS")
    print("="*60)
    
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    if TARGET_COL in cat_cols:
        cat_cols.remove(TARGET_COL)
    
    print(f"  Found {len(cat_cols)} categorical columns (excl. target)")
    
    plot_cols = [c for c in cat_cols if df[c].nunique() <= 10 and df[c].nunique() > 1]
    
    if not plot_cols:
        print("  No suitable categorical columns for plotting")
        return
    
    n_cols = min(3, len(plot_cols))
    n_rows = (len(plot_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_rows * n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, col in enumerate(plot_cols):
        ax = axes[i]
        ct = pd.crosstab(df[col], df[TARGET_COL], normalize='index') * 100
        ct.plot(kind='bar', stacked=True, ax=ax, 
                color=['#e74c3c', '#2ecc71', '#f39c12', '#3498db'][:ct.shape[1]],
                edgecolor='white', linewidth=1)
        ax.set_title(f'{col} vs Target', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage', fontsize=10)
        ax.legend(title='Target', fontsize=8, title_fontsize=9)
        ax.tick_params(labelsize=9)
        plt.setp(ax.get_xticklabels(), rotation=0)
    
    for j in range(len(plot_cols), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('Categorical Features vs Target Class', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'categorical_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved categorical_analysis.png")


def run_eda(data_path=None):
    """Run the complete EDA pipeline."""
    print("\n" + "="*60)
    print("  BOI MULE ACCOUNT DETECTION — EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    df = load_data(data_path)
    info = basic_info(df)
    dist = class_distribution(df)
    missing = missing_value_analysis(df)
    n_high_corr = correlation_analysis(df)
    distribution_plots(df)
    outlier_detection(df)
    categorical_analysis(df)
    
    print("\n" + "="*60)
    print("  EDA COMPLETE — All plots saved to outputs/plots/")
    print("="*60)
    
    return df


if __name__ == '__main__':
    run_eda()
