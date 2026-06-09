"""
BOI Mule Account Detection — Streamlit Dashboard
==================================================
Real-time risk scoring, alert dashboard, and model insights.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BOI Mule Account Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main { background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%); }
    
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
        color: #e8e8f0;
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(30, 30, 70, 0.8), rgba(40, 40, 90, 0.6));
        border: 1px solid rgba(100, 100, 255, 0.2);
        border-radius: 16px;
        padding: 20px 24px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        margin-bottom: 12px;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6c63ff, #00d4ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #8888aa;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }
    
    .risk-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.5px;
    }
    
    .risk-low { background: rgba(46, 204, 113, 0.2); color: #2ecc71; border: 1px solid #2ecc71; }
    .risk-medium { background: rgba(241, 196, 15, 0.2); color: #f1c40f; border: 1px solid #f1c40f; }
    .risk-high { background: rgba(230, 126, 34, 0.2); color: #e67e22; border: 1px solid #e67e22; }
    .risk-critical { background: rgba(231, 76, 60, 0.2); color: #e74c3c; border: 1px solid #e74c3c; }
    
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6c63ff 0%, #00d4ff 50%, #00ff88 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        line-height: 1.2;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: #8888cc;
        text-align: center;
        margin-top: 8px;
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12122e 0%, #1a1a40 100%);
        border-right: 1px solid rgba(100, 100, 255, 0.15);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(20, 20, 50, 0.5);
        border-radius: 12px;
        padding: 4px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #8888cc;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6c63ff, #00d4ff) !important;
        color: white !important;
    }
    
    .separator {
        border: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(100, 100, 255, 0.3), transparent);
        margin: 24px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load all trained models."""
    try:
        models = {
            'lightgbm': joblib.load(os.path.join(MODEL_DIR, 'lightgbm_model.joblib')),
            'xgboost': joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.joblib')),
            'random_forest': joblib.load(os.path.join(MODEL_DIR, 'random_forest_model.joblib')),
            'isolation_forest': joblib.load(os.path.join(MODEL_DIR, 'isolation_forest_model.joblib')),
        }
        ensemble_data = joblib.load(os.path.join(MODEL_DIR, 'ensemble_meta.joblib'))
        return models, ensemble_data
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None


@st.cache_data
def load_results():
    """Load evaluation results."""
    try:
        metrics = pd.read_csv(os.path.join(OUTPUT_DIR, 'model_metrics.csv'))
        ensemble = pd.read_csv(os.path.join(OUTPUT_DIR, 'ensemble_results.csv'))
        test_data = joblib.load(os.path.join(MODEL_DIR, 'test_data.joblib'))
        return metrics, ensemble, test_data
    except Exception as e:
        st.error(f"Error loading results: {e}")
        return None, None, None


def get_risk_tier(score):
    """Get risk tier from score."""
    if score >= 80:
        return 'Critical', '🔴', 'risk-critical', 'Immediate investigation + account freeze'
    elif score >= 60:
        return 'High', '🟠', 'risk-high', 'Manual review required'
    elif score >= 30:
        return 'Medium', '🟡', 'risk-medium', 'Enhanced monitoring'
    else:
        return 'Low', '🟢', 'risk-low', 'No action required'


def score_single_account(models, ensemble_data, features):
    """Score a single account."""
    meta_model = ensemble_data['meta_model']
    model_names = ensemble_data['model_names']
    
    meta_features = []
    for name in model_names:
        model = models[name]
        if name == 'isolation_forest':
            raw = model.decision_function(features)
            score = -raw
            score = (score - score.min()) / (score.max() - score.min() + 1e-8)
            meta_features.append(score[0] if hasattr(score, '__len__') else score)
        else:
            prob = model.predict_proba(features)[:, 1]
            meta_features.append(prob[0])
    
    meta_input = np.array(meta_features).reshape(1, -1)
    risk_score = meta_model.predict_proba(meta_input)[:, 1][0] * 100
    
    return risk_score, dict(zip(model_names, meta_features))


def render_overview(metrics_df, ensemble_df):
    """Render overview page."""
    st.markdown('<p class="hero-title">🛡️ Mule Account Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Bank of India — AI-Powered Anti-Money Laundering</p>', unsafe_allow_html=True)
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    if metrics_df is not None and len(metrics_df) > 0:
        best_roc = metrics_df['roc_auc'].max()
        best_f1 = metrics_df['f1_macro'].max()
        best_recall = metrics_df['recall_mule'].max()
    else:
        best_roc = best_f1 = best_recall = 0.0
    
    n_accounts = len(ensemble_df) if ensemble_df is not None else 0
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{best_roc:.4f}</p>
            <p class="metric-label">Best ROC-AUC</p>
        </div>""", unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{best_recall:.4f}</p>
            <p class="metric-label">Mule Recall</p>
        </div>""", unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{best_f1:.4f}</p>
            <p class="metric-label">Best F1-Score</p>
        </div>""", unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{n_accounts:,}</p>
            <p class="metric-label">Accounts Scored</p>
        </div>""", unsafe_allow_html=True)
    
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    
    # Charts row
    col_left, col_right = st.columns(2)
    
    with col_left:
        if metrics_df is not None:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=metrics_df['model'],
                y=metrics_df['roc_auc'],
                marker_color=['#6c63ff', '#00d4ff', '#00ff88', '#ff6b6b'],
                text=metrics_df['roc_auc'].round(4),
                textposition='outside',
                textfont=dict(size=14, color='#e8e8f0')
            ))
            fig.update_layout(
                title=dict(text='ROC-AUC by Model', font=dict(size=18, color='#e8e8f0')),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(20,20,50,0.3)',
                font=dict(color='#8888cc'),
                yaxis=dict(range=[0, 1.1], gridcolor='rgba(100,100,255,0.1)'),
                xaxis=dict(gridcolor='rgba(100,100,255,0.1)'),
                height=400
            )
            st.plotly_chart(fig, width="stretch")
    
    with col_right:
        if ensemble_df is not None:
            tier_data = []
            for tier, color in [('Low', '#2ecc71'), ('Medium', '#f1c40f'), 
                                ('High', '#e67e22'), ('Critical', '#e74c3c')]:
                bounds = {'Low': (0,30), 'Medium': (30,60), 'High': (60,80), 'Critical': (80,100)}
                lo, hi = bounds[tier]
                count = ((ensemble_df['risk_score'] >= lo) & (ensemble_df['risk_score'] < hi)).sum()
                tier_data.append({'Tier': tier, 'Count': count, 'Color': color})
            
            td = pd.DataFrame(tier_data)
            fig = go.Figure(go.Pie(
                labels=td['Tier'],
                values=td['Count'],
                marker=dict(colors=td['Color'].tolist()),
                hole=0.5,
                textinfo='label+value+percent',
                textfont=dict(size=13, color='#e8e8f0')
            ))
            fig.update_layout(
                title=dict(text='Risk Tier Distribution', font=dict(size=18, color='#e8e8f0')),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(20,20,50,0.3)',
                font=dict(color='#8888cc'),
                height=400,
                showlegend=False
            )
            st.plotly_chart(fig, width="stretch")


def render_risk_scorer(models, ensemble_data, test_data):
    """Render real-time risk scorer."""
    st.markdown("### 🎯 Real-Time Account Risk Scorer")
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    
    if test_data is None or models is None:
        st.warning("Models not loaded. Please run the pipeline first.")
        return
    
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    feature_names = list(X_test.columns) if hasattr(X_test, 'columns') else []
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("**Select an account to score:**")
        account_idx = st.slider("Account Index", 0, len(X_test) - 1, 0, key="scorer_slider")
        
        st.markdown(f"**Actual Label:** {'🔴 Mule' if y_test.iloc[account_idx] == 1 else '🟢 Non-Mule'}")
        
        if st.button("🔍 Score This Account", use_container_width=True, type="primary"):
            st.session_state['score_account'] = True
            st.session_state['account_idx'] = account_idx
    
    with col2:
        if st.session_state.get('score_account', False):
            idx = st.session_state['account_idx']
            features = X_test.iloc[[idx]]
            risk_score, base_scores = score_single_account(models, ensemble_data, features)
            tier, icon, css_class, action = get_risk_tier(risk_score)
            
            # Big risk score display
            st.markdown(f"""
            <div class="metric-card" style="text-align: center;">
                <p class="metric-value" style="font-size: 4rem;">{risk_score:.1f}</p>
                <p class="metric-label" style="font-size: 1rem;">Risk Score</p>
                <p><span class="risk-badge {css_class}">{icon} {tier}</span></p>
                <p style="color: #8888cc; margin-top: 12px; font-size: 0.95rem;">
                    <strong>Recommended Action:</strong> {action}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Base model scores
            st.markdown("**Base Model Confidence:**")
            score_df = pd.DataFrame([
                {'Model': k.replace('_', ' ').title(), 'Score': f"{v:.4f}"}
                for k, v in base_scores.items()
            ])
            st.dataframe(score_df, width="stretch", hide_index=True)


def render_alerts(ensemble_df, test_data):
    """Render alert dashboard."""
    st.markdown("### 🚨 Alert Dashboard")
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    
    if ensemble_df is None:
        st.warning("No results available.")
        return
    
    # Filters
    col1, col2 = st.columns(2)
    with col1:
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            ['Critical', 'High', 'Medium', 'Low'],
            default=['Critical', 'High']
        )
    with col2:
        sort_order = st.selectbox("Sort by", ['Risk Score (High → Low)', 'Risk Score (Low → High)'])
    
    # Build alert table
    df = ensemble_df.copy()
    df['tier'] = df['risk_score'].apply(lambda x: get_risk_tier(x)[0])
    df['icon'] = df['risk_score'].apply(lambda x: get_risk_tier(x)[1])
    df['action'] = df['risk_score'].apply(lambda x: get_risk_tier(x)[3])
    df['account_id'] = [f'ACC-{i:05d}' for i in range(len(df))]
    df['actual'] = df['y_true'].map({1: '🔴 Mule', 0: '🟢 Non-Mule'})
    
    # Apply filters
    df = df[df['tier'].isin(tier_filter)]
    
    ascending = 'Low → High' in sort_order
    df = df.sort_values('risk_score', ascending=ascending)
    
    # Summary cards
    c1, c2, c3, c4 = st.columns(4)
    
    total_critical = (ensemble_df['risk_score'] >= 80).sum()
    total_high = ((ensemble_df['risk_score'] >= 60) & (ensemble_df['risk_score'] < 80)).sum()
    total_medium = ((ensemble_df['risk_score'] >= 30) & (ensemble_df['risk_score'] < 60)).sum()
    total_low = (ensemble_df['risk_score'] < 30).sum()
    
    with c1:
        st.metric("🔴 Critical", total_critical)
    with c2:
        st.metric("🟠 High", total_high)
    with c3:
        st.metric("🟡 Medium", total_medium)
    with c4:
        st.metric("🟢 Low", total_low)
    
    # Alert table
    display_cols = ['account_id', 'icon', 'tier', 'risk_score', 'actual', 'action']
    display_df = df[display_cols].head(100).copy()
    display_df.columns = ['Account ID', 'Status', 'Tier', 'Risk Score', 'Actual', 'Recommended Action']
    display_df['Risk Score'] = display_df['Risk Score'].round(2)
    
    st.dataframe(display_df, width="stretch", hide_index=True, height=500)
    
    st.caption(f"Showing {len(display_df)} of {len(df)} filtered accounts")


def render_model_insights(metrics_df, ensemble_df):
    """Render model insights with plots."""
    st.markdown("### 📊 Model Insights")
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 ROC Curves", "📉 Risk Distribution", "🔬 SHAP Analysis", "📋 Metrics"])
    
    with tab1:
        roc_path = os.path.join(PLOT_DIR, 'roc_curves.png')
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curves — All Models", width="stretch")
        else:
            st.info("ROC curve plot not found. Run the evaluation pipeline first.")
        
        pr_path = os.path.join(PLOT_DIR, 'pr_curves.png')
        if os.path.exists(pr_path):
            st.image(pr_path, caption="Precision-Recall Curves", width="stretch")
    
    with tab2:
        if ensemble_df is not None:
            fig = make_subplots(rows=1, cols=2, subplot_titles=['By Actual Class', 'Score Histogram'])
            
            mule = ensemble_df[ensemble_df['y_true'] == 1]['risk_score']
            non_mule = ensemble_df[ensemble_df['y_true'] == 0]['risk_score']
            
            fig.add_trace(go.Histogram(x=non_mule, name='Non-Mule', marker_color='#2ecc71',
                                       opacity=0.7, nbinsx=50), row=1, col=1)
            fig.add_trace(go.Histogram(x=mule, name='Mule', marker_color='#e74c3c',
                                       opacity=0.7, nbinsx=50), row=1, col=1)
            
            fig.add_trace(go.Histogram(x=ensemble_df['risk_score'], name='All',
                                       marker_color='#6c63ff', nbinsx=50), row=1, col=2)
            
            for threshold, color in [(30, '#f1c40f'), (60, '#e67e22'), (80, '#e74c3c')]:
                fig.add_vline(x=threshold, line_dash="dash", line_color=color, row=1, col=1)
                fig.add_vline(x=threshold, line_dash="dash", line_color=color, row=1, col=2)
            
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(20,20,50,0.3)',
                font=dict(color='#8888cc'),
                height=450,
                barmode='overlay'
            )
            st.plotly_chart(fig, width="stretch")
        
        risk_path = os.path.join(PLOT_DIR, 'risk_distribution.png')
        if os.path.exists(risk_path):
            st.image(risk_path, caption="Risk Score Distribution", width="stretch")
    
    with tab3:
        shap_importance = os.path.join(PLOT_DIR, 'shap_importance.png')
        shap_summary = os.path.join(PLOT_DIR, 'shap_summary.png')
        shap_waterfall = os.path.join(PLOT_DIR, 'shap_waterfall.png')
        
        if os.path.exists(shap_importance):
            st.image(shap_importance, caption="SHAP Feature Importance (Top 20)", width="stretch")
        if os.path.exists(shap_summary):
            st.image(shap_summary, caption="SHAP Value Distribution", width="stretch")
        if os.path.exists(shap_waterfall):
            st.image(shap_waterfall, caption="SHAP Waterfall — Highest Risk Account", width="stretch")
        
        if not any(os.path.exists(p) for p in [shap_importance, shap_summary, shap_waterfall]):
            st.info("SHAP plots not found. Run the evaluation pipeline first.")
    
    with tab4:
        if metrics_df is not None:
            st.markdown("**Individual Model Metrics:**")
            styled = metrics_df.style.format({
                'roc_auc': '{:.4f}', 'pr_auc': '{:.4f}',
                'f1_macro': '{:.4f}', 'recall_mule': '{:.4f}'
            })
            st.dataframe(metrics_df, width="stretch", hide_index=True)
        
        cm_path = os.path.join(PLOT_DIR, 'confusion_matrices.png')
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrices", width="stretch")


def render_drift_monitor():
    """Render concept drift monitoring placeholder."""
    st.markdown("### 🔄 Concept Drift Monitor")
    st.markdown('<hr class="separator">', unsafe_allow_html=True)
    
    st.info("""
    **Concept Drift Detection** monitors whether fraud patterns have evolved since the model was trained.
    
    In production, this module would track:
    - **Population Stability Index (PSI)** — measures feature distribution shifts
    - **Model Performance Degradation** — tracks ROC-AUC over time
    - **Feature Drift** — Kolmogorov-Smirnov test on input features
    - **Prediction Drift** — monitors shifts in risk score distributions
    
    🔧 **Implementation Note:** This requires a live data pipeline. Currently showing a placeholder.
    """)
    
    # Simulated PSI chart
    dates = pd.date_range('2025-01-01', periods=12, freq='M')
    psi_values = np.random.uniform(0.01, 0.15, 12)
    psi_values[9:] = np.random.uniform(0.15, 0.3, 3)  # Simulated drift
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=psi_values, mode='lines+markers',
        line=dict(color='#6c63ff', width=3),
        marker=dict(size=8, color=['#2ecc71' if v < 0.1 else '#f39c12' if v < 0.2 else '#e74c3c' for v in psi_values])
    ))
    fig.add_hline(y=0.1, line_dash="dash", line_color="#f39c12", annotation_text="Warning (PSI=0.1)")
    fig.add_hline(y=0.2, line_dash="dash", line_color="#e74c3c", annotation_text="Alert (PSI=0.2)")
    fig.update_layout(
        title=dict(text='Population Stability Index (PSI) Over Time', font=dict(size=16, color='#e8e8f0')),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,50,0.3)',
        font=dict(color='#8888cc'), height=400,
        xaxis_title='Month', yaxis_title='PSI Value'
    )
    st.plotly_chart(fig, width="stretch")


def main():
    """Main dashboard entry point."""
    # Sidebar
    with st.sidebar:
        st.markdown("## 🛡️ Navigation")
        st.markdown('<hr class="separator">', unsafe_allow_html=True)
        
        page = st.radio(
            "Select Page",
            ["🏠 Overview", "🎯 Risk Scorer", "🚨 Alerts", "📊 Model Insights", "🔄 Drift Monitor"],
            index=0,
            label_visibility="collapsed"
        )
        
        st.markdown('<hr class="separator">', unsafe_allow_html=True)
        st.markdown("""
        <div style="padding: 12px; background: rgba(30,30,70,0.5); border-radius: 12px; border: 1px solid rgba(100,100,255,0.15);">
            <p style="font-size: 0.8rem; color: #8888cc; margin: 0;">
                <strong>Model Stack:</strong><br>
                LightGBM + XGBoost + RF + IF<br>
                → Stacking Meta-Classifier<br><br>
                <strong>Target:</strong> Mule Account Detection<br>
                <strong>Method:</strong> Binary Classification<br>
                <strong>Balancing:</strong> SMOTE
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Load data
    models, ensemble_data = load_models()
    metrics_df, ensemble_df, test_data = load_results()
    
    # Route pages
    if "Overview" in page:
        render_overview(metrics_df, ensemble_df)
    elif "Risk Scorer" in page:
        render_risk_scorer(models, ensemble_data, test_data)
    elif "Alerts" in page:
        render_alerts(ensemble_df, test_data)
    elif "Model Insights" in page:
        render_model_insights(metrics_df, ensemble_df)
    elif "Drift Monitor" in page:
        render_drift_monitor()


if __name__ == '__main__':
    main()
