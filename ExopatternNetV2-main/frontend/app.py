"""
Streamlit frontend for Stellar Light Curve Anomaly Detection.
Research-grade UI with dark science theme.
"""
import math

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import io

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.data import LightCurveLoader
from backend.ml import LightCurvePreprocessor, AnomalyDetector, ModelTrainer
from backend.ml.models import map_window_predictions_to_points
from backend.ml.model_registry import list_models, get_model, get_display_name, load_pretrained, MODEL_DISPLAY_NAMES, CLASSICAL_MODELS, DEEP_MODELS
from backend.ml.evaluation import AnomalyEvaluator
from backend.ml.feature_names import FEATURE_GROUPS, get_feature_names

# Path to pre-trained model artifacts
ARTIFACTS_DIR = str(Path(__file__).parent.parent / 'artifacts' / 'models')

# --- Design system constants ---
COLORS = {
    'bg_deep': 'rgba(13, 17, 23, 0.6)',
    'bg_surface': 'rgba(22, 27, 34, 0.4)',
    'bg_raised': 'rgba(33, 38, 45, 0.5)',
    'border': 'rgba(88, 166, 255, 0.15)',
    'accent_blue': '#58a6ff',
    'accent_green': '#3fb950',
    'accent_amber': '#d29922',
    'accent_red': '#f85149',
    'text_primary': '#f0f6fc',
    'text_secondary': '#8b949e',
    'purple': '#bc8cff',
}

# Page configuration
st.set_page_config(
    page_title="ExoPattern -- Stellar Anomaly Detection",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': 'ExoPattern v3.0 -- Stellar Light Curve Anomaly Detection System'
    }
)

# --- CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

/* Global font */
html, body, [class*="css"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Animated gradient background targeting the main Streamlit app container */
.stApp {
    background: linear-gradient(-45deg, #090b10, #161b22, #0d121c, #050a14);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}

@keyframes gradientBG {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Container padding */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */
.exo-header {
    font-size: 2.8rem;
    font-weight: 700;
    background: -webkit-linear-gradient(45deg, #58a6ff, #bc8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.15rem;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 0.8rem;
}
.exo-header .version-badge {
    font-size: 0.8rem;
    font-weight: 600;
    background: rgba(33, 38, 45, 0.6);
    backdrop-filter: blur(8px);
    -webkit-text-fill-color: #58a6ff;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    border: 1px solid rgba(88, 166, 255, 0.3);
    vertical-align: middle;
    position: relative;
    top: -4px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}
.exo-tagline {
    font-size: 1.05rem;
    color: #8b949e;
    margin-bottom: 0.5rem;
    font-weight: 300;
    letter-spacing: 0.02em;
}
.exo-rule {
    border: none;
    border-top: 1px solid rgba(88, 166, 255, 0.2);
    margin: 1rem 0 1.5rem 0;
}

/* ===== SIDEBAR STYLES ===== */
/* Sidebar background */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(13,17,23,0.97) 0%, rgba(10,14,20,0.99) 100%) !important;
    border-right: 1px solid rgba(88, 166, 255, 0.1) !important;
}
section[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #58a6ff, #bc8cff, #58a6ff);
    background-size: 200% 100%;
    animation: sidebarTopGlow 3s linear infinite;
    z-index: 10;
}
@keyframes sidebarTopGlow {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}

/* Sidebar branding block */
.sidebar-brand {
    text-align: center;
    padding: 1.2rem 0.5rem 1rem;
    margin-bottom: 0.5rem;
    position: relative;
}
.sidebar-brand .brand-icon {
    font-size: 2.2rem;
    display: block;
    margin-bottom: 0.4rem;
    filter: drop-shadow(0 0 12px rgba(88,166,255,0.4));
    animation: floatIcon 4s ease-in-out infinite;
}
@keyframes floatIcon {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
}
.sidebar-brand .brand-title {
    font-size: 1.3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #58a6ff, #bc8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.01em;
}
.sidebar-brand .brand-sub {
    font-size: 0.7rem;
    color: #8b949e;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.15rem;
}

/* Sidebar divider */
.sidebar-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(88,166,255,0.25), transparent);
    margin: 1rem 0;
}

/* Sidebar section titles */
.sidebar-section {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #6e7681;
    padding-bottom: 0.4rem;
    margin-top: 1.2rem;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}
.sidebar-section::before {
    content: '';
    width: 3px;
    height: 12px;
    background: linear-gradient(180deg, #58a6ff, #bc8cff);
    border-radius: 2px;
    flex-shrink: 0;
}

/* Status badge pills */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.3rem 0.85rem;
    border-radius: 20px;
    margin: 0.3rem 0;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}
.status-badge.ready {
    background: rgba(63, 185, 80, 0.12);
    color: #3fb950;
    border: 1px solid rgba(63, 185, 80, 0.35);
    box-shadow: 0 0 10px rgba(63, 185, 80, 0.15);
    animation: pulseGlow 2.5s ease-in-out infinite;
}
.status-badge.ready::before {
    content: '';
    width: 6px; height: 6px;
    background: #3fb950;
    border-radius: 50%;
    box-shadow: 0 0 6px #3fb950;
    animation: dotPulse 2s infinite;
}
@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 5px rgba(63, 185, 80, 0.15); }
    50% { box-shadow: 0 0 18px rgba(63, 185, 80, 0.4); }
}
@keyframes dotPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.5; transform: scale(0.7); }
}
.status-badge.pending {
    background: rgba(210, 153, 34, 0.12);
    color: #d29922;
    border: 1px solid rgba(210, 153, 34, 0.3);
}
.status-badge.pending::before {
    content: '';
    width: 6px; height: 6px;
    background: #d29922;
    border-radius: 50%;
}
.status-badge.model-type {
    background: rgba(88, 166, 255, 0.1);
    color: #58a6ff;
    border: 1px solid rgba(88, 166, 255, 0.25);
    font-size: 0.72rem;
    font-weight: 600;
}
.status-badge.model-type::before {
    content: '';
    width: 5px; height: 5px;
    background: #58a6ff;
    border-radius: 50%;
}

/* Sidebar mini stat card */
.sidebar-stat-card {
    background: rgba(22, 27, 34, 0.5);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.7rem;
    transition: all 0.25s ease;
}
.sidebar-stat-card:hover {
    background: rgba(33, 38, 45, 0.6);
    border-color: rgba(88, 166, 255, 0.15);
    transform: translateX(2px);
}
.sidebar-stat-card .stat-icon {
    font-size: 1.3rem;
    width: 36px; height: 36px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 8px;
    flex-shrink: 0;
}
.sidebar-stat-card .stat-icon.blue { background: rgba(88,166,255,0.12); }
.sidebar-stat-card .stat-icon.green { background: rgba(63,185,80,0.12); }
.sidebar-stat-card .stat-icon.purple { background: rgba(188,140,255,0.12); }
.sidebar-stat-card .stat-icon.amber { background: rgba(210,153,34,0.12); }
.sidebar-stat-card .stat-info {
    flex: 1;
    min-width: 0;
}
.sidebar-stat-card .stat-label {
    font-size: 0.65rem;
    color: #6e7681;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
}
.sidebar-stat-card .stat-value {
    font-size: 1rem;
    font-weight: 700;
    color: #e6edf3;
    line-height: 1.3;
}

/* Sidebar model info card */
.sidebar-model-card {
    background: linear-gradient(135deg, rgba(88,166,255,0.06), rgba(188,140,255,0.06));
    border: 1px solid rgba(88,166,255,0.12);
    border-radius: 10px;
    padding: 0.8rem;
    margin-top: 0.5rem;
}
.sidebar-model-card .model-name {
    font-size: 0.85rem;
    font-weight: 600;
    color: #e6edf3;
    margin-bottom: 0.3rem;
}
.sidebar-model-card .model-desc {
    font-size: 0.72rem;
    color: #8b949e;
    line-height: 1.4;
}

/* Sidebar config row */
.sidebar-config-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.35rem 0;
    font-size: 0.78rem;
}
.sidebar-config-row .cfg-label {
    color: #6e7681;
    font-weight: 500;
}
.sidebar-config-row .cfg-value {
    color: #e6edf3;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    background: rgba(88,166,255,0.08);
    padding: 0.1rem 0.5rem;
    border-radius: 4px;
}

/* Metric cards - Glassmorphism */
.metric-card {
    background: rgba(22, 27, 34, 0.35);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 0.8rem;
    transition: transform 0.2s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.2s ease;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
}
.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4), inset 0 0 0 1px rgba(255, 255, 255, 0.1);
}
.metric-card.blue { border-top: 3px solid #58a6ff; border-left: none; }
.metric-card.green { border-top: 3px solid #3fb950; border-left: none; }
.metric-card.amber { border-top: 3px solid #d29922; border-left: none; }
.metric-card.red { border-top: 3px solid #f85149; border-left: none; }
.metric-card.purple { border-top: 3px solid #bc8cff; border-left: none; }

.metric-label {
    font-size: 0.75rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: rgba(255,255,255,0.6);
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #fff;
    line-height: 1.2;
    text-shadow: 0 2px 10px rgba(0,0,0,0.5);
}
.metric-subtext {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.5);
    margin-top: 0.2rem;
}

/* Tab overrides */
.stTabs [data-baseweb="tab-list"] {
    gap: 1rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Outfit', sans-serif;
    font-size: 0.95rem;
    font-weight: 500;
    color: #8b949e;
    padding: 0.8rem 1.2rem;
    border-bottom: 2px solid transparent;
    background: transparent;
    transition: color 0.2s, border-color 0.2s;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #c9d1d9;
}
.stTabs [aria-selected="true"] {
    color: #fff;
    border-bottom: 2px solid #58a6ff;
    background: transparent;
    text-shadow: 0 0 10px rgba(88,166,255,0.5);
}

/* Section headers */
.section-header {
    font-size: 1.2rem;
    font-weight: 600;
    color: #fff;
    padding-left: 0.8rem;
    border-left: 4px solid #bc8cff;
    margin: 2rem 0 1rem 0;
    letter-spacing: 0.02em;
}

/* Expander/Accordion */
.streamlit-expanderHeader {
    font-size: 0.95rem;
    font-weight: 500;
    color: #e6edf3;
    background: rgba(22, 27, 34, 0.4);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px;
    transition: background 0.2s;
}
.streamlit-expanderHeader:hover {
    background: rgba(33, 38, 45, 0.6);
}

/* Custom banners/alerts */
.success-banner {
    background: rgba(63, 185, 80, 0.1);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(63, 185, 80, 0.3);
    border-radius: 8px;
    padding: 0.8rem 1.2rem;
    color: #3fb950;
    font-size: 0.9rem;
    font-weight: 500;
    margin: 1rem 0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

/* Empty state */
.empty-state {
    text-align: center;
    padding: 4rem 1rem;
    color: #8b949e;
    background: rgba(22, 27, 34, 0.2);
    border-radius: 16px;
    border: 1px dashed rgba(255,255,255,0.1);
    backdrop-filter: blur(5px);
}
.empty-state .icon {
    font-size: 2.5rem;
    margin-bottom: 0.8rem;
    opacity: 0.7;
    filter: drop-shadow(0 0 10px rgba(255,255,255,0.1));
}
.empty-state .message {
    font-size: 1rem;
    font-weight: 400;
}

/* Eval metrics panel */
.eval-panel {
    background: rgba(22, 27, 34, 0.4);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1.5rem 0;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
}
.eval-panel .panel-title {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8b949e;
    margin-bottom: 1rem;
}
.eval-metric-row {
    display: flex;
    gap: 2rem;
    flex-wrap: wrap;
}
.eval-metric {
    text-align: center;
    min-width: 90px;
}
.eval-metric .label {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
}
.eval-metric .value {
    font-size: 1.5rem;
    font-weight: 700;
    line-height: 1.4;
    text-shadow: 0 2px 5px rgba(0,0,0,0.5);
}
.eval-metric .value.good { color: #3fb950; }
.eval-metric .value.ok { color: #d29922; }
.eval-metric .value.poor { color: #f85149; }
.eval-metric .value.na { color: #8b949e; }

/* Styled data tables */
.data-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.9rem;
}
.data-table th {
    text-align: left;
    font-weight: 600;
    color: #8b949e;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 0.8rem 1rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}
.data-table td {
    padding: 0.6rem 1rem;
    color: #e6edf3;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    background: rgba(22, 27, 34, 0.2);
}
.data-table tr:hover td {
    background: rgba(88, 166, 255, 0.1);
}

/* Callout box */
.callout-box {
    background: rgba(88, 166, 255, 0.05);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(88, 166, 255, 0.2);
    border-left: 4px solid #58a6ff;
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin: 1.5rem 0;
    font-size: 0.95rem;
    line-height: 1.6;
    color: #e6edf3;
}

/* Sidebar footer */
.sidebar-footer {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.35);
    border-top: 1px solid rgba(255,255,255,0.06);
    padding-top: 1rem;
    margin-top: 2rem;
    line-height: 1.7;
    text-align: center;
}
.sidebar-footer .footer-logo {
    font-size: 0.85rem;
    font-weight: 700;
    background: linear-gradient(135deg, #58a6ff, #bc8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.sidebar-footer .footer-links {
    display: flex;
    justify-content: center;
    gap: 1rem;
    margin-top: 0.5rem;
}
.sidebar-footer .footer-link {
    color: rgba(255,255,255,0.3);
    font-size: 0.68rem;
    text-decoration: none;
    transition: color 0.2s;
    cursor: default;
}
.sidebar-footer .footer-link:hover {
    color: #58a6ff;
}

/* Streamlit buttons */
.stButton>button {
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s ease;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(88, 166, 255, 0.3);
}

/* Hide hamburger menu icon for cleaner look */
#MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --- Chart theme helper ---
def apply_chart_theme(fig, height=500):
    """Apply unified dark science theme to a plotly figure with transparent background."""
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Outfit, sans-serif', color=COLORS['text_primary'], size=12),
        title_font=dict(size=16, color=COLORS['text_primary'], family='Outfit, sans-serif'),
        legend=dict(
            bgcolor='rgba(22, 27, 34, 0.6)',
            bordercolor='rgba(255,255,255,0.1)',
            borderwidth=1,
            font=dict(size=11, color=COLORS['text_primary']),
        ),
        height=height,
        margin=dict(l=50, r=20, t=60, b=50),
        hovermode='closest',
        hoverlabel=dict(
            bgcolor="rgba(22, 27, 34, 0.9)",
            font_size=12,
            font_family="Outfit"
        )
    )
    fig.update_xaxes(
        gridcolor='rgba(255,255,255,0.05)',
        zerolinecolor='rgba(255,255,255,0.1)',
        title_font=dict(size=13, color=COLORS['text_secondary']),
        tickfont=dict(size=11, color=COLORS['text_secondary']),
    )
    fig.update_yaxes(
        gridcolor='rgba(255,255,255,0.05)',
        zerolinecolor='rgba(255,255,255,0.1)',
        title_font=dict(size=13, color=COLORS['text_secondary']),
        tickfont=dict(size=11, color=COLORS['text_secondary']),
    )
    return fig


def metric_card(label, value, subtext="", accent="blue"):
    """Render a styled metric card."""
    return f"""
    <div class="metric-card {accent}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {'<div class="metric-subtext">' + subtext + '</div>' if subtext else ''}
    </div>
    """


def eval_score_class(val):
    """Return CSS class based on score quality."""
    if val is None or np.isnan(val):
        return 'na'
    if val >= 0.7:
        return 'good'
    if val >= 0.4:
        return 'ok'
    return 'poor'


def section_header(text):
    """Render a section header with left accent bar."""
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)


def empty_state(message):
    """Render a styled empty state."""
    st.markdown(f"""
    <div class="empty-state">
        <div class="icon">&#9734;</div>
        <div class="message">{message}</div>
    </div>
    """, unsafe_allow_html=True)


# --- Initialize session state ---
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
if 'results' not in st.session_state:
    st.session_state.results = None


def load_model():
    """Load or create anomaly detection model."""
    try:
        trainer = ModelTrainer()
        detector = trainer.load_model('default_model')
        st.session_state.model_loaded = True
        return detector, trainer.preprocessor
    except:
        with st.spinner('No pre-trained model found. Creating baseline model with synthetic data...'):
            trainer = ModelTrainer()
            detector = trainer.train_with_synthetic_data(n_samples=100, contamination=0.1)
            st.session_state.model_loaded = True
        return detector, trainer.preprocessor


def create_lightcurve_plot(df, anomaly_mask=None, title="Stellar Light Curve"):
    """Create interactive light curve plot with anomaly highlighting."""
    fig = go.Figure()

    if anomaly_mask is not None:
        normal_mask = ~anomaly_mask
        fig.add_trace(go.Scatter(
            x=df['time'][normal_mask],
            y=df['flux'][normal_mask],
            mode='markers',
            name='Normal',
            marker=dict(color=COLORS['accent_blue'], size=4, opacity=0.6),
            hovertemplate='Time: %{x:.2f}<br>Flux: %{y:.2f}<extra></extra>'
        ))
        fig.add_trace(go.Scatter(
            x=df['time'][anomaly_mask],
            y=df['flux'][anomaly_mask],
            mode='markers',
            name='Anomaly',
            marker=dict(color=COLORS['accent_red'], size=6, symbol='circle'),
            hovertemplate='Time: %{x:.2f}<br>Flux: %{y:.2f}<br><b>ANOMALY</b><extra></extra>'
        ))
    else:
        fig.add_trace(go.Scatter(
            x=df['time'],
            y=df['flux'],
            mode='markers',
            name='Flux',
            marker=dict(color=COLORS['accent_blue'], size=4, opacity=0.6),
            hovertemplate='Time: %{x:.2f}<br>Flux: %{y:.2f}<extra></extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title='Time',
        yaxis_title='Flux',
        showlegend=True,
    )
    apply_chart_theme(fig, height=500)

    return fig


def create_analysis_dashboard(df, results):
    """Create comprehensive analysis dashboard."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Light Curve with Anomalies',
            'Anomaly Score Distribution',
            'Flux Distribution',
            'Time Series Decomposition'
        ),
        specs=[
            [{"type": "scatter"}, {"type": "histogram"}],
            [{"type": "histogram"}, {"type": "scatter"}]
        ]
    )

    anomaly_mask = np.array(results['anomaly_mask'])

    # 1. Light curve with anomalies
    fig.add_trace(
        go.Scatter(
            x=df['time'][~anomaly_mask], y=df['flux'][~anomaly_mask],
            mode='markers', name='Normal',
            marker=dict(color=COLORS['accent_blue'], size=3),
            showlegend=True
        ), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=df['time'][anomaly_mask], y=df['flux'][anomaly_mask],
            mode='markers', name='Anomaly',
            marker=dict(color=COLORS['accent_red'], size=5, symbol='circle'),
            showlegend=True
        ), row=1, col=1
    )

    # 2. Anomaly scores
    if 'anomaly_scores' in results:
        scores = np.array(results['anomaly_scores'])
        fig.add_trace(
            go.Histogram(
                x=scores, name='Anomaly Scores',
                marker_color=COLORS['purple'], showlegend=False
            ), row=1, col=2
        )

    # 3. Flux distribution
    fig.add_trace(
        go.Histogram(
            x=df['flux'][~anomaly_mask], name='Normal Flux',
            marker_color=COLORS['accent_blue'], opacity=0.7, showlegend=False
        ), row=2, col=1
    )
    fig.add_trace(
        go.Histogram(
            x=df['flux'][anomaly_mask], name='Anomalous Flux',
            marker_color=COLORS['accent_red'], opacity=0.7, showlegend=False
        ), row=2, col=1
    )

    # 4. Running average
    window_size = min(50, len(df) // 10)
    running_avg = df['flux'].rolling(window=window_size, center=True).mean()
    fig.add_trace(
        go.Scatter(
            x=df['time'], y=running_avg,
            mode='lines', name='Running Average',
            line=dict(color=COLORS['accent_green'], width=2),
            showlegend=False
        ), row=2, col=2
    )

    fig.update_xaxes(title_text="Time", row=1, col=1)
    fig.update_xaxes(title_text="Anomaly Score", row=1, col=2)
    fig.update_xaxes(title_text="Flux", row=2, col=1)
    fig.update_xaxes(title_text="Time", row=2, col=2)
    fig.update_yaxes(title_text="Flux", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=2, col=1)
    fig.update_yaxes(title_text="Flux", row=2, col=2)

    fig.update_layout(showlegend=True)
    apply_chart_theme(fig, height=800)

    return fig


def analyze_lightcurve(uploaded_file, detector, preprocessor, contamination, window_size,
                       model_name='ensemble', feature_groups=None):
    """Analyze uploaded light curve."""
    try:
        loader = LightCurveLoader()

        temp_path = Path(f"/tmp/{uploaded_file.name}")
        with open(temp_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())

        df = loader.load_file(str(temp_path))
        stats = loader.get_summary_stats(df)

        has_labels = 'label' in df.columns
        true_labels = df['label'].values if has_labels else None

        df_processed = preprocessor.preprocess(df.copy(), normalize=True)
        features = preprocessor.extract_features(df_processed, window_size, feature_groups)

        if model_name != 'legacy' and model_name is not None:
            pretrained = load_pretrained(model_name, ARTIFACTS_DIR)
            if pretrained is not None:
                predictions = pretrained.predict(features)
                scores = pretrained.score_samples(features) if hasattr(pretrained, 'score_samples') else np.zeros(len(features))
            else:
                model = get_model(model_name, contamination=contamination)
                model.fit(features)
                predictions = model.predict(features)
                scores = model.score_samples(features) if hasattr(model, 'score_samples') else np.zeros(len(features))
        else:
            predictions, scores = detector.predict_with_scores(features)

        stride = max(1, window_size // 4)
        anomaly_mask, point_scores = map_window_predictions_to_points(
            predictions, scores, len(df_processed), window_size, stride, method='vote'
        )

        point_anomalies = detector.detect_point_anomalies(df_processed, threshold=3.0)
        transit_events = detector.detect_transit_events(df_processed, depth_threshold=0.01, duration_min=3)

        eval_metrics = None
        if has_labels and true_labels is not None:
            evaluator = AnomalyEvaluator()
            y_pred = anomaly_mask.astype(int)[:len(true_labels)]
            y_true = true_labels[:len(y_pred)]
            y_scores = -point_scores[:len(y_pred)]
            eval_metrics = evaluator.compute_metrics(y_true, y_pred, y_scores)

        temp_path.unlink()

        return {
            'df': df_processed,
            'stats': stats,
            'anomaly_mask': anomaly_mask,
            'anomaly_scores': scores,
            'point_anomalies': point_anomalies,
            'transit_events': transit_events,
            'n_anomalies': int(np.sum(anomaly_mask)),
            'anomaly_rate': float(np.sum(anomaly_mask) / len(anomaly_mask)),
            'eval_metrics': eval_metrics,
            'has_labels': has_labels,
        }

    except Exception as e:
        st.error(f"Error analyzing light curve: {str(e)}")
        return None


# --- Main application ---
def main():
    # Header
    st.markdown("""
    <div class="exo-header">ExoPattern <span class="version-badge">v3.0</span></div>
    <div class="exo-tagline">Stellar light curve anomaly detection across 8 models and 38 engineered features</div>
    <hr class="exo-rule">
    """, unsafe_allow_html=True)

    # --- Sidebar ---
    # Brand header
    st.sidebar.markdown("""
    <div class="sidebar-brand">
        <span class="brand-icon">&#x1F52D;</span>
        <div class="brand-title">ExoPattern</div>
        <div class="brand-sub">Anomaly Detection Suite</div>
    </div>
    <hr class="sidebar-divider">
    """, unsafe_allow_html=True)

    # System Status
    st.sidebar.markdown('<div class="sidebar-section">System Status</div>', unsafe_allow_html=True)

    if st.session_state.model_loaded:
        st.sidebar.markdown('<span class="status-badge ready">Online &mdash; Model Ready</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="status-badge pending">Offline &mdash; Model Not Loaded</span>', unsafe_allow_html=True)

    if st.sidebar.button("⚡ Initialize / Reload Model", use_container_width=True):
        with st.spinner("Loading model..."):
            detector, preprocessor = load_model()
            st.session_state.detector = detector
            st.session_state.preprocessor = preprocessor

    st.sidebar.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Model selection
    st.sidebar.markdown('<div class="sidebar-section">Model Selection</div>', unsafe_allow_html=True)
    available_models = list_models(include_deep=True)
    model_display = {name: get_display_name(name) for name in available_models}
    selected_model = st.sidebar.selectbox(
        "Detection Model",
        options=available_models,
        format_func=lambda x: model_display[x],
        index=available_models.index('ensemble') if 'ensemble' in available_models else 0,
        help="Choose the anomaly detection algorithm",
        label_visibility="collapsed",
    )

    # Model type indicator
    deep_models = {'cnn_autoencoder', 'lstm_autoencoder'}
    model_type = "Deep Learning" if selected_model in deep_models else "Classical"
    st.sidebar.markdown(f'<span class="status-badge model-type">{model_type}</span>', unsafe_allow_html=True)

    # Model info card with descriptions
    model_descriptions = {
        'isolation_forest': 'Tree-based outlier detection — isolates anomalies via random partitioning.',
        'lof': 'Density-based method — compares local density of a point with its neighbors.',
        'ocsvm': 'Kernel method — learns a decision boundary around normal data.',
        'dbscan': 'Clustering-based — labels points in low-density regions as anomalous.',
        'ensemble': 'Combines Isolation Forest + LOF for robust consensus detection.',
        'bls': 'Searches for periodic box-shaped transit signals in the light curve.',
        'cnn_autoencoder': 'Conv1D autoencoder — learns to reconstruct normal patterns.',
        'lstm_autoencoder': 'LSTM autoencoder — captures temporal anomalies in sequences.',
    }
    desc = model_descriptions.get(selected_model, '')
    st.sidebar.markdown(f"""
    <div class="sidebar-model-card">
        <div class="model-name">{model_display.get(selected_model, selected_model)}</div>
        <div class="model-desc">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Pipeline Configuration
    st.sidebar.markdown('<div class="sidebar-section">Pipeline Config</div>', unsafe_allow_html=True)

    # Fixed parameters matching pre-trained models
    contamination = 0.1
    window_size = 50
    feature_groups = None  # all groups

    st.sidebar.markdown(f"""
    <div class="sidebar-config-row">
        <span class="cfg-label">Contamination</span>
        <span class="cfg-value">{contamination}</span>
    </div>
    <div class="sidebar-config-row">
        <span class="cfg-label">Window Size</span>
        <span class="cfg-value">{window_size}</span>
    </div>
    <div class="sidebar-config-row">
        <span class="cfg-label">Feature Groups</span>
        <span class="cfg-value">All (38)</span>
    </div>
    <div class="sidebar-config-row">
        <span class="cfg-label">Cross-Validation</span>
        <span class="cfg-value">5-fold</span>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Quick Stats
    st.sidebar.markdown('<div class="sidebar-section">Platform Stats</div>', unsafe_allow_html=True)

    st.sidebar.markdown("""
    <div class="sidebar-stat-card">
        <div class="stat-icon blue">&#x1F916;</div>
        <div class="stat-info">
            <div class="stat-label">Models Available</div>
            <div class="stat-value">8</div>
        </div>
    </div>
    <div class="sidebar-stat-card">
        <div class="stat-icon purple">&#x2728;</div>
        <div class="stat-info">
            <div class="stat-label">Engineered Features</div>
            <div class="stat-value">38</div>
        </div>
    </div>
    <div class="sidebar-stat-card">
        <div class="stat-icon green">&#x1F30C;</div>
        <div class="stat-info">
            <div class="stat-label">Training Targets</div>
            <div class="stat-value">150 Kepler</div>
        </div>
    </div>
    <div class="sidebar-stat-card">
        <div class="stat-icon amber">&#x1F6F0;</div>
        <div class="stat-info">
            <div class="stat-label">Live Data Sources</div>
            <div class="stat-value">MAST / Kepler / TESS</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar footer
    st.sidebar.markdown("""
    <div class="sidebar-footer">
        <div class="footer-logo">ExoPattern v3.0</div>
        scikit-learn &bull; TensorFlow/Keras &bull; Lightkurve<br>
        <div class="footer-links">
            <span class="footer-link">&#x1F4C4; Docs</span>
            <span class="footer-link">&#x2699;&#xFE0F; Settings</span>
            <span class="footer-link">&#x1F4AC; Feedback</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Tabs ---
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Analysis", "Comparison", "Periodogram", "Model Inspector", "Reference",
        "\U0001f6f0 Live Data", "\U0001f30d 3D Orbit"
    ])

    # === Tab 1: Analysis ===
    with tab1:
        section_header("Upload and Analyze Light Curve")

        uploaded_file = st.file_uploader(
            "Choose a light curve file (FITS or CSV)",
            type=['fits', 'fit', 'csv'],
            help="Upload a stellar light curve file in FITS or CSV format"
        )

        if uploaded_file is not None:
            st.markdown(f'<div class="success-banner">File loaded: {uploaded_file.name}</div>',
                        unsafe_allow_html=True)

            if st.button("Analyze Light Curve", type="primary"):
                if not st.session_state.model_loaded:
                    detector, preprocessor = load_model()
                    st.session_state.detector = detector
                    st.session_state.preprocessor = preprocessor

                with st.spinner("Analyzing light curve..."):
                    results = analyze_lightcurve(
                        uploaded_file,
                        st.session_state.detector,
                        st.session_state.preprocessor,
                        contamination,
                        window_size,
                        model_name=selected_model,
                        feature_groups=feature_groups,
                    )

                if results:
                    st.session_state.analysis_done = True
                    st.session_state.results = results
                    st.session_state.uploaded_file = uploaded_file

            # Display results
            if st.session_state.analysis_done and st.session_state.results:
                results = st.session_state.results
                df = results['df']

                st.markdown('<div class="success-banner">Analysis complete</div>',
                            unsafe_allow_html=True)

                # Summary metric cards
                section_header("Summary")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(metric_card(
                        "Observations", f"{results['stats']['n_points']:,}", accent="blue"
                    ), unsafe_allow_html=True)
                with col2:
                    st.markdown(metric_card(
                        "Anomalies", str(results['n_anomalies']), accent="red"
                    ), unsafe_allow_html=True)
                with col3:
                    st.markdown(metric_card(
                        "Anomaly Rate", f"{results['anomaly_rate']*100:.2f}%", accent="amber"
                    ), unsafe_allow_html=True)
                with col4:
                    st.markdown(metric_card(
                        "Transit Events", str(len(results['transit_events'])), accent="green"
                    ), unsafe_allow_html=True)

                # Evaluation metrics panel
                if results.get('eval_metrics'):
                    m = results['eval_metrics']
                    prec = m['precision']
                    rec = m['recall']
                    f1 = m['f1']
                    roc = m.get('roc_auc', float('nan'))
                    pr = m.get('pr_auc', float('nan'))

                    def fmt(v):
                        return f"{v:.3f}" if not np.isnan(v) else "N/A"

                    metrics_html = '<div class="eval-panel">'
                    metrics_html += '<div class="panel-title">Evaluation Metrics (Ground Truth Available)</div>'
                    metrics_html += '<div class="eval-metric-row">'
                    for label, val in [("Precision", prec), ("Recall", rec), ("F1 Score", f1),
                                       ("ROC-AUC", roc), ("PR-AUC", pr)]:
                        cls = eval_score_class(val)
                        metrics_html += f"""
                        <div class="eval-metric">
                            <div class="label">{label}</div>
                            <div class="value {cls}">{fmt(val)}</div>
                        </div>"""
                    metrics_html += '</div>'

                    # Mini confusion matrix
                    tn, fp, fn, tp = m.get('tn', 0), m.get('fp', 0), m.get('fn', 0), m.get('tp', 0)
                    metrics_html += f"""
                    <div style="margin-top: 1rem;">
                        <div class="panel-title">Confusion Matrix</div>
                        <table class="data-table" style="max-width: 300px;">
                            <tr><th></th><th>Pred Normal</th><th>Pred Anomaly</th></tr>
                            <tr><td style="font-weight:600;color:#8b949e;">True Normal</td>
                                <td>{tn}</td><td>{fp}</td></tr>
                            <tr><td style="font-weight:600;color:#8b949e;">True Anomaly</td>
                                <td>{fn}</td><td>{tp}</td></tr>
                        </table>
                    </div>"""

                    metrics_html += '</div>'
                    st.markdown(metrics_html, unsafe_allow_html=True)

                # Main plot
                section_header("Light Curve Visualization")
                fig = create_lightcurve_plot(df, results['anomaly_mask'])
                st.plotly_chart(fig, use_container_width=True)

                # Detailed dashboard
                section_header("Detailed Analysis Dashboard")
                dashboard_fig = create_analysis_dashboard(df, results)
                st.plotly_chart(dashboard_fig, use_container_width=True)

                # Anomaly details
                col1, col2 = st.columns(2)

                with col1:
                    section_header("Point Anomalies")
                    point_anom = results['point_anomalies']
                    pa_cols = st.columns(3)
                    with pa_cols[0]:
                        st.markdown(metric_card("Total", str(point_anom['n_anomalies']), accent="blue"),
                                    unsafe_allow_html=True)
                    with pa_cols[1]:
                        st.markdown(metric_card("Dips", str(point_anom['n_dips']), accent="red"),
                                    unsafe_allow_html=True)
                    with pa_cols[2]:
                        st.markdown(metric_card("Spikes", str(point_anom['n_spikes']), accent="amber"),
                                    unsafe_allow_html=True)

                with col2:
                    section_header("Transit Events")
                    if results['transit_events']:
                        events_data = []
                        for event in results['transit_events'][:10]:
                            events_data.append({
                                'Start': f"{event['start_time']:.2f}",
                                'End': f"{event['end_time']:.2f}",
                                'Duration': f"{event['time_duration']:.2f}",
                                'Depth (%)': f"{event['depth']*100:.2f}",
                            })
                        st.dataframe(pd.DataFrame(events_data), use_container_width=True, hide_index=True)
                    else:
                        empty_state("No transit events detected")

                # Light curve statistics (folded in from old Statistics tab)
                with st.expander("Light Curve Statistics"):
                    stats = results['stats']
                    stat_col1, stat_col2 = st.columns(2)
                    with stat_col1:
                        time_html = """
                        <table class="data-table">
                            <tr><th colspan="2">Time Information</th></tr>
                            <tr><td>Start Time</td><td>{:.2f}</td></tr>
                            <tr><td>End Time</td><td>{:.2f}</td></tr>
                            <tr><td>Time Span</td><td>{:.2f}</td></tr>
                            <tr><td>Number of Points</td><td>{:,}</td></tr>
                        </table>
                        """.format(stats['time_start'], stats['time_end'],
                                   stats['time_span'], stats['n_points'])
                        st.markdown(time_html, unsafe_allow_html=True)
                    with stat_col2:
                        flux_html = """
                        <table class="data-table">
                            <tr><th colspan="2">Flux Statistics</th></tr>
                            <tr><td>Mean</td><td>{:.4f}</td></tr>
                            <tr><td>Median</td><td>{:.4f}</td></tr>
                            <tr><td>Std Dev</td><td>{:.4f}</td></tr>
                            <tr><td>Min</td><td>{:.4f}</td></tr>
                            <tr><td>Max</td><td>{:.4f}</td></tr>
                        </table>
                        """.format(stats['flux_mean'], stats['flux_median'],
                                   stats['flux_std'], stats['flux_min'], stats['flux_max'])
                        st.markdown(flux_html, unsafe_allow_html=True)

                    # Flux distribution mini-chart
                    fig_flux = go.Figure()
                    fig_flux.add_trace(go.Histogram(
                        x=df['flux'], nbinsx=80,
                        marker_color=COLORS['accent_blue'], opacity=0.8, name='Flux'
                    ))
                    fig_flux.update_layout(xaxis_title='Flux', yaxis_title='Count', showlegend=False)
                    apply_chart_theme(fig_flux, height=250)
                    st.plotly_chart(fig_flux, use_container_width=True)

                # Export
                section_header("Export Results")
                export_df = df.copy()
                export_df['is_anomaly'] = results['anomaly_mask']
                csv = export_df.to_csv(index=False)
                st.download_button(
                    label="Download Results (CSV)",
                    data=csv,
                    file_name=f"anomaly_results_{uploaded_file.name}.csv",
                    mime="text/csv"
                )

    # === Tab 2: Model Comparison ===
    with tab2:
        section_header("Multi-Model Comparison")
        st.markdown(
            '<div class="callout-box">Run the same light curve through multiple models to compare '
            'their anomaly detection performance side by side. Requires an analyzed light curve from '
            'the Analysis tab.</div>',
            unsafe_allow_html=True
        )

        if not (st.session_state.analysis_done and st.session_state.results):
            empty_state("Analyze a light curve in the Analysis tab first")
        else:
            results = st.session_state.results
            df = results['df']
            has_labels = results.get('has_labels', False)

            # Model selection for comparison
            all_models = list_models(include_deep=True)
            model_names_display = {name: get_display_name(name) for name in all_models}

            compare_models = st.multiselect(
                "Select models to compare",
                options=all_models,
                default=['isolation_forest', 'lof', 'ensemble'],
                format_func=lambda x: model_names_display[x],
                help="Choose 2 or more models to compare on the same data"
            )

            if len(compare_models) < 2:
                st.warning("Select at least 2 models to compare.")
            elif st.button("Run Comparison", type="primary"):
                if not st.session_state.model_loaded:
                    detector, preprocessor = load_model()
                    st.session_state.detector = detector
                    st.session_state.preprocessor = preprocessor

                preprocessor = st.session_state.preprocessor
                detector = st.session_state.detector

                comparison_results = {}
                progress_bar = st.progress(0)

                for i, model_name in enumerate(compare_models):
                    progress_bar.progress((i) / len(compare_models),
                                         text=f"Running {model_names_display[model_name]}...")

                    # Extract features (reuse from analysis)
                    features = preprocessor.extract_features(df.copy(), window_size, feature_groups)

                    # Get predictions
                    pretrained = load_pretrained(model_name, ARTIFACTS_DIR)
                    if pretrained is not None:
                        preds = pretrained.predict(features)
                        scores = pretrained.score_samples(features) if hasattr(pretrained, 'score_samples') else np.zeros(len(features))
                    else:
                        model = get_model(model_name, contamination=contamination)
                        model.fit(features)
                        preds = model.predict(features)
                        scores = model.score_samples(features) if hasattr(model, 'score_samples') else np.zeros(len(features))

                    stride = max(1, window_size // 4)
                    anomaly_mask, point_scores = map_window_predictions_to_points(
                        preds, scores, len(df), window_size, stride, method='vote'
                    )

                    result_entry = {
                        'anomaly_mask': anomaly_mask,
                        'n_anomalies': int(np.sum(anomaly_mask)),
                        'anomaly_rate': float(np.mean(anomaly_mask)),
                    }

                    # Eval metrics if labels available
                    if has_labels and 'label' in df.columns:
                        evaluator = AnomalyEvaluator()
                        true_labels = df['label'].values
                        y_pred = anomaly_mask.astype(int)[:len(true_labels)]
                        y_true = true_labels[:len(y_pred)]
                        y_scores = -point_scores[:len(y_pred)]
                        result_entry['metrics'] = evaluator.compute_metrics(y_true, y_pred, y_scores)

                    comparison_results[model_name] = result_entry

                progress_bar.progress(1.0, text="Comparison complete")
                st.session_state.comparison_results = comparison_results

            # Display comparison results
            if 'comparison_results' in st.session_state and st.session_state.comparison_results:
                comp = st.session_state.comparison_results

                # Metrics comparison table
                section_header("Metrics Comparison")

                if has_labels and any('metrics' in v for v in comp.values()):
                    table_data = []
                    for model_name, res in comp.items():
                        m = res.get('metrics', {})
                        table_data.append({
                            'Model': model_names_display.get(model_name, model_name),
                            'Precision': f"{m.get('precision', 0):.3f}",
                            'Recall': f"{m.get('recall', 0):.3f}",
                            'F1': f"{m.get('f1', 0):.3f}",
                            'ROC-AUC': f"{m.get('roc_auc', float('nan')):.3f}" if not np.isnan(m.get('roc_auc', float('nan'))) else "N/A",
                            'PR-AUC': f"{m.get('pr_auc', float('nan')):.3f}" if not np.isnan(m.get('pr_auc', float('nan'))) else "N/A",
                            'Anomalies': res['n_anomalies'],
                            'Rate (%)': f"{res['anomaly_rate']*100:.2f}",
                        })
                    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

                    # F1 score bar chart
                    section_header("F1 Score Comparison")
                    f1_fig = go.Figure()
                    model_labels = [model_names_display.get(n, n) for n in comp.keys()]
                    f1_values = [comp[n].get('metrics', {}).get('f1', 0) for n in comp.keys()]

                    colors = [COLORS['accent_green'] if v == max(f1_values) else COLORS['accent_blue']
                              for v in f1_values]

                    f1_fig.add_trace(go.Bar(
                        x=model_labels, y=f1_values,
                        marker_color=colors,
                        text=[f"{v:.3f}" for v in f1_values],
                        textposition='outside',
                        textfont=dict(color=COLORS['text_primary']),
                    ))
                    f1_fig.update_layout(
                        yaxis_title='F1 Score', xaxis_title='',
                        yaxis_range=[0, min(1.0, max(f1_values) * 1.3 + 0.05)],
                        showlegend=False,
                    )
                    apply_chart_theme(f1_fig, height=350)
                    st.plotly_chart(f1_fig, use_container_width=True)

                else:
                    # No labels — just show detection counts
                    table_data = []
                    for model_name, res in comp.items():
                        table_data.append({
                            'Model': model_names_display.get(model_name, model_name),
                            'Anomalies Detected': res['n_anomalies'],
                            'Anomaly Rate (%)': f"{res['anomaly_rate']*100:.2f}",
                        })
                    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

                # Overlaid light curve comparison
                section_header("Anomaly Overlay")
                st.caption("Each model's detected anomalies shown on the same light curve")

                overlay_fig = go.Figure()
                # Base light curve
                overlay_fig.add_trace(go.Scatter(
                    x=df['time'], y=df['flux'],
                    mode='markers', name='Light Curve',
                    marker=dict(color=COLORS['text_secondary'], size=2, opacity=0.3),
                    hovertemplate='Time: %{x:.2f}<br>Flux: %{y:.2f}<extra></extra>'
                ))

                # Each model's anomalies in a different color
                overlay_colors = [COLORS['accent_red'], COLORS['accent_blue'],
                                  COLORS['accent_green'], COLORS['accent_amber'],
                                  COLORS['purple'], '#e0e0e0', '#ff79c6', '#8be9fd']
                for idx, (model_name, res) in enumerate(comp.items()):
                    mask = res['anomaly_mask']
                    color = overlay_colors[idx % len(overlay_colors)]
                    overlay_fig.add_trace(go.Scatter(
                        x=df['time'][mask], y=df['flux'][mask],
                        mode='markers',
                        name=model_names_display.get(model_name, model_name),
                        marker=dict(color=color, size=5, symbol='circle', opacity=0.7),
                        hovertemplate=f'{model_names_display.get(model_name, model_name)}<br>'
                                      'Time: %{x:.2f}<br>Flux: %{y:.2f}<extra></extra>'
                    ))

                overlay_fig.update_layout(
                    xaxis_title='Time', yaxis_title='Flux', showlegend=True,
                )
                apply_chart_theme(overlay_fig, height=500)
                st.plotly_chart(overlay_fig, use_container_width=True)

                # Agreement analysis
                section_header("Model Agreement")
                st.caption("How many models flag each point as anomalous")

                all_masks = np.array([comp[n]['anomaly_mask'] for n in comp.keys()])
                agreement_count = all_masks.sum(axis=0)
                n_models = len(comp)

                agreement_fig = go.Figure()
                agreement_fig.add_trace(go.Scatter(
                    x=df['time'], y=df['flux'],
                    mode='markers',
                    marker=dict(
                        color=agreement_count,
                        colorscale=[[0, COLORS['text_secondary']],
                                    [0.5, COLORS['accent_amber']],
                                    [1, COLORS['accent_red']]],
                        cmin=0, cmax=n_models,
                        size=np.where(agreement_count > 0, 5, 2),
                        opacity=np.where(agreement_count > 0, 0.9, 0.2),
                        colorbar=dict(
                            title=dict(text="Models<br>Agreeing", font=dict(size=11)),
                            tickfont=dict(size=10),
                            thickness=12,
                        ),
                    ),
                    hovertemplate='Time: %{x:.2f}<br>Flux: %{y:.2f}<br>'
                                  'Models flagging: %{marker.color}/' + str(n_models) + '<extra></extra>'
                ))
                agreement_fig.update_layout(
                    xaxis_title='Time', yaxis_title='Flux', showlegend=False,
                )
                apply_chart_theme(agreement_fig, height=400)
                st.plotly_chart(agreement_fig, use_container_width=True)

                # Consensus metrics
                unanimous = int(np.sum(agreement_count == n_models))
                majority = int(np.sum(agreement_count > n_models / 2))
                any_flag = int(np.sum(agreement_count > 0))

                cons_cols = st.columns(3)
                with cons_cols[0]:
                    st.markdown(metric_card(
                        "Unanimous", str(unanimous),
                        f"All {n_models} models agree", accent="red"
                    ), unsafe_allow_html=True)
                with cons_cols[1]:
                    st.markdown(metric_card(
                        "Majority", str(majority),
                        f">{n_models//2} models agree", accent="amber"
                    ), unsafe_allow_html=True)
                with cons_cols[2]:
                    st.markdown(metric_card(
                        "Any Model", str(any_flag),
                        "At least 1 model flags", accent="blue"
                    ), unsafe_allow_html=True)

    # === Tab 3: Periodogram ===
    with tab3:
        if st.session_state.analysis_done and st.session_state.results:
            results = st.session_state.results
            df = results['df']

            preprocessor = st.session_state.preprocessor
            time_arr = df['time'].values
            flux_arr = df['flux'].values

            try:
                frequencies, power = preprocessor.compute_periodogram(time_arr, flux_arr)
                periods = 1.0 / (frequencies + 1e-12)

                section_header("Lomb-Scargle Periodogram")
                fig_pg = go.Figure()
                fig_pg.add_trace(go.Scatter(
                    x=periods, y=power, mode='lines',
                    name='Lomb-Scargle Power',
                    line=dict(color=COLORS['accent_blue'], width=1.5),
                    fill='tozeroy',
                    fillcolor='rgba(88, 166, 255, 0.08)',
                ))
                fig_pg.update_layout(
                    xaxis_title='Period (days)',
                    yaxis_title='Power',
                    xaxis_type='log',
                    showlegend=False,
                )
                apply_chart_theme(fig_pg, height=400)
                st.plotly_chart(fig_pg, use_container_width=True)

                # Dominant periods as table
                section_header("Top Detected Periods")
                top_idx = np.argsort(power)[::-1][:5]
                periods_data = []
                for rank, idx in enumerate(top_idx):
                    periods_data.append({
                        'Rank': f"#{rank+1}",
                        'Period (days)': f"{periods[idx]:.3f}",
                        'Power': f"{power[idx]:.4f}",
                    })
                st.dataframe(pd.DataFrame(periods_data), use_container_width=True, hide_index=True)

                # Periodogram features as table
                section_header("Periodogram Features")
                pg_features = preprocessor.extract_global_periodogram_features(time_arr, flux_arr)
                feat_names = ['LS Max Power', 'LS Dominant Period', 'LS Second Power',
                              'LS Power Ratio', 'BLS Power', 'BLS Period', 'BLS Duration']
                feat_data = [{'Feature': name, 'Value': f"{val:.4f}"}
                             for name, val in zip(feat_names, pg_features)]
                st.dataframe(pd.DataFrame(feat_data), use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Periodogram computation failed: {e}")
        else:
            empty_state("Upload and analyze a light curve first to see periodogram analysis")

    # === Tab 4: Model Inspector ===
    with tab4:
        section_header("Available Models")

        # Check which models have pre-trained artifacts
        import os
        import json

        artifacts_path = Path(ARTIFACTS_DIR)
        training_meta = {}
        meta_file = artifacts_path / 'training_metadata.json'
        if meta_file.exists():
            with open(meta_file) as f:
                training_meta = json.load(f)

        # Build model inventory
        all_models = list_models(include_deep=True)
        inventory_data = []
        for name in all_models:
            display = get_display_name(name)
            mtype = "Deep Learning" if name in DEEP_MODELS else "Classical"

            # Check artifact availability
            has_artifact = False
            artifact_size = ""
            if name in CLASSICAL_MODELS and name != 'bls':
                pkl = artifacts_path / f"{name}.pkl"
                if pkl.exists():
                    has_artifact = True
                    size_mb = pkl.stat().st_size / (1024 * 1024)
                    artifact_size = f"{size_mb:.1f} MB"
            elif name in DEEP_MODELS:
                h5 = artifacts_path / f"{name}.h5"
                if h5.exists():
                    has_artifact = True
                    size_mb = h5.stat().st_size / (1024 * 1024)
                    artifact_size = f"{size_mb:.1f} MB"

            inventory_data.append({
                'Model': display,
                'Type': mtype,
                'Pre-trained': 'Yes' if has_artifact else 'No',
                'Artifact Size': artifact_size if has_artifact else '--',
            })

        st.dataframe(pd.DataFrame(inventory_data), use_container_width=True, hide_index=True)

        # Training metadata
        if training_meta:
            section_header("Training Data Summary")
            meta_cols = st.columns(4)
            with meta_cols[0]:
                st.markdown(metric_card(
                    "Kepler Targets", str(training_meta.get('n_targets', '?')), accent="blue"
                ), unsafe_allow_html=True)
            with meta_cols[1]:
                st.markdown(metric_card(
                    "Windows", f"{training_meta.get('n_windows', 0):,}", accent="green"
                ), unsafe_allow_html=True)
            with meta_cols[2]:
                st.markdown(metric_card(
                    "Features", str(training_meta.get('n_features', '?')), accent="purple"
                ), unsafe_allow_html=True)
            with meta_cols[3]:
                st.markdown(metric_card(
                    "Anomaly Fraction",
                    f"{training_meta.get('anomaly_fraction', 0)*100:.1f}%",
                    accent="amber"
                ), unsafe_allow_html=True)

            # Training config details
            with st.expander("Training Configuration"):
                config_data = {
                    'Window Size': training_meta.get('window_size', '?'),
                    'Contamination': training_meta.get('contamination', '?'),
                    'Random Seed': training_meta.get('random_seed', '?'),
                    'Feature Groups': ', '.join(training_meta.get('feature_groups', [])),
                    'Models Trained': ', '.join(training_meta.get('models_trained', [])),
                }
                config_df = pd.DataFrame([{'Parameter': k, 'Value': str(v)}
                                          for k, v in config_data.items()])
                st.dataframe(config_df, use_container_width=True, hide_index=True)

        # Currently selected model details
        section_header(f"Selected Model: {model_display[selected_model]}")

        # Model-specific details
        model_details = {
            'isolation_forest': {
                'Algorithm': 'Isolation Forest',
                'Strategy': 'Isolates anomalies by randomly partitioning feature space via trees',
                'Key Params': 'n_estimators=100, contamination=0.1',
                'Strengths': 'Fast, scales well, handles high-dimensional data',
                'Limitations': 'Assumes anomalies are few and different',
            },
            'lof': {
                'Algorithm': 'Local Outlier Factor',
                'Strategy': 'Measures local density deviation compared to k-nearest neighbors',
                'Key Params': 'n_neighbors=20, contamination=0.1, novelty=True',
                'Strengths': 'Detects local outliers in varying density regions',
                'Limitations': 'Sensitive to n_neighbors choice, slower on large datasets',
            },
            'ocsvm': {
                'Algorithm': 'One-Class SVM',
                'Strategy': 'Learns a decision boundary around normal data in kernel space',
                'Key Params': 'kernel=rbf, nu=contamination, gamma=scale',
                'Strengths': 'Effective in high-dimensional spaces, robust boundary',
                'Limitations': 'Computationally expensive for large datasets, sensitive to kernel choice',
            },
            'dbscan': {
                'Algorithm': 'DBSCAN',
                'Strategy': 'Density-based clustering; points not in any cluster are anomalies',
                'Key Params': 'eps=0.5, min_samples=5',
                'Strengths': 'No assumption on cluster shape, naturally identifies outliers',
                'Limitations': 'Sensitive to eps/min_samples, struggles with varying densities',
            },
            'ensemble': {
                'Algorithm': 'Ensemble (IF+LOF)',
                'Strategy': 'AND-logic: both Isolation Forest and LOF must agree a point is anomalous',
                'Key Params': 'Inherits IF and LOF params, AND combination',
                'Strengths': 'Reduces false positives by requiring model agreement',
                'Limitations': 'May miss anomalies that only one model catches',
            },
            'bls': {
                'Algorithm': 'Box Least Squares',
                'Strategy': 'Searches for periodic box-shaped transit signals in time-domain',
                'Key Params': 'Period search range, duration grid',
                'Strengths': 'Domain-specific for transit detection, physically motivated',
                'Limitations': 'Only detects periodic transits, no pre-trained artifact',
            },
            'cnn_autoencoder': {
                'Algorithm': 'CNN Autoencoder',
                'Strategy': 'Learns to reconstruct normal patterns; high reconstruction error = anomaly',
                'Architecture': 'Conv1D(32) -> Conv1D(16) -> Conv1D(8) -> Dense(8) -> Decoder',
                'Key Params': 'latent_dim=8, threshold from training',
                'Strengths': 'Captures spatial patterns in feature windows',
                'Limitations': 'Requires GPU for training, threshold-sensitive',
            },
            'lstm_autoencoder': {
                'Algorithm': 'LSTM Autoencoder',
                'Strategy': 'Sequence-based reconstruction; captures temporal dependencies',
                'Architecture': 'LSTM(64) -> LSTM(32) -> Dense(32) -> RepeatVector -> LSTM(32) -> LSTM(64)',
                'Key Params': 'latent_dim=32, seq_length=10',
                'Strengths': 'Models temporal patterns across window sequences',
                'Limitations': 'Requires GPU, longer training time, sequence padding needed',
            },
        }

        details = model_details.get(selected_model, {})
        if details:
            detail_html = '<table class="data-table">'
            for key, val in details.items():
                detail_html += f'<tr><td style="font-weight:600;color:#8b949e;width:140px;">{key}</td><td>{val}</td></tr>'
            detail_html += '</table>'
            st.markdown(detail_html, unsafe_allow_html=True)

        # Deep model metadata
        if selected_model in DEEP_MODELS:
            deep_meta_file = artifacts_path / f"{selected_model}_meta.json"
            if deep_meta_file.exists():
                with open(deep_meta_file) as f:
                    deep_meta = json.load(f)
                section_header("Model Metadata")
                deep_meta_df = pd.DataFrame([{'Parameter': k, 'Value': str(v)}
                                              for k, v in deep_meta.items()])
                st.dataframe(deep_meta_df, use_container_width=True, hide_index=True)

        # Feature groups detail
        section_header("Feature Groups (38 total)")
        for group_name, feature_list in FEATURE_GROUPS.items():
            with st.expander(f"{group_name.capitalize()} ({len(feature_list)} features)"):
                feat_df = pd.DataFrame([{'Feature': f} for f in feature_list])
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # === Tab 5: Reference ===
    with tab5:
        # Abstract-style overview
        st.markdown("""
        <div class="callout-box">
            <strong>ExoPattern</strong> is a conference-paper-quality ML system for detecting exoplanet transits
            in Kepler/TESS light curves. It compares <strong>8 anomaly detection models</strong> with
            <strong>38 engineered features</strong> across 5 feature groups, evaluated via 5-fold
            cross-validation with ground truth labels from NASA Exoplanet Archive ephemerides.
        </div>
        """, unsafe_allow_html=True)

        # Detection targets
        section_header("Detection Targets")
        targets_html = """
        <table class="data-table">
            <tr><th>Target</th><th>Description</th></tr>
            <tr><td>Exoplanet Transits</td><td>Periodic dips in brightness caused by planets passing in front of stars</td></tr>
            <tr><td>Stellar Flares</td><td>Sudden brightness increases from stellar activity</td></tr>
            <tr><td>Noise Artifacts</td><td>Instrumental or environmental anomalies</td></tr>
            <tr><td>Other Patterns</td><td>Any deviation from normal stellar behavior</td></tr>
        </table>
        """
        st.markdown(targets_html, unsafe_allow_html=True)

        # Design decisions
        section_header("Key Design Decisions")
        decisions_html = """
        <table class="data-table">
            <tr><th>Decision</th><th>Details</th></tr>
            <tr><td>Window-to-point mapping</td><td>Majority voting (&gt;50% of overlapping windows must flag a point)</td></tr>
            <tr><td>Ensemble logic</td><td>AND (both IF and LOF must agree) to reduce false positives</td></tr>
            <tr><td>Pre-trained models</td><td>Classical models trained on 150 Kepler planet hosts (181k windows)</td></tr>
            <tr><td>Ground truth</td><td>NASA Exoplanet Archive ephemerides for transit labels</td></tr>
            <tr><td>Window labels</td><td>max &gt; 0 (any transit point in window = anomalous)</td></tr>
        </table>
        """
        st.markdown(decisions_html, unsafe_allow_html=True)

        # Usage guide
        section_header("Quick Start")
        guide_html = """
        <table class="data-table">
            <tr><th>Step</th><th>Action</th></tr>
            <tr><td>1</td><td>Upload a Kepler/TESS light curve file (FITS or CSV) in the Analysis tab</td></tr>
            <tr><td>2</td><td>Select a detection model from the sidebar (Ensemble recommended)</td></tr>
            <tr><td>3</td><td>Click "Analyze Light Curve" — pre-trained models give instant results</td></tr>
            <tr><td>4</td><td>Compare models in the Comparison tab to see agreement across methods</td></tr>
            <tr><td>5</td><td>Upload files with a <code>label</code> column to see evaluation metrics</td></tr>
        </table>
        """
        st.markdown(guide_html, unsafe_allow_html=True)

        # Version/citation footer
        st.markdown("""
        <div class="sidebar-footer" style="margin-top: 2rem; text-align: center;">
            ExoPattern v3.0 &middot; Built with Streamlit, scikit-learn, TensorFlow/Keras, astropy, plotly
        </div>
        """, unsafe_allow_html=True)

    # === Tab 6: Live MAST Data Pipeline ===
    with tab6:
        section_header("\U0001f6f0\ufe0f Live MAST Data Pipeline")
        st.markdown(
            '<div class="callout-box">Fetch real stellar light curves directly from the '
            'MAST (Mikulski Archive for Space Telescopes) archive. Enter a star name and '
            'download Kepler or TESS data for instant analysis.</div>',
            unsafe_allow_html=True
        )

        live_col1, live_col2, live_col3 = st.columns([2, 1, 1])
        with live_col1:
            star_name = st.text_input(
                "Star Name / ID",
                placeholder="e.g. Kepler-10, KIC 11904151, TIC 261136679",
                help="Enter a Kepler or TESS target identifier"
            )
        with live_col2:
            live_mission = st.selectbox("Mission", ["Kepler", "TESS"], index=0)
        with live_col3:
            quarter_label = "Max Sectors" if live_mission == "TESS" else "Max Quarters"
            max_quarters = st.slider(quarter_label, min_value=1, max_value=18, value=1,
                                     help="Start with 1 for speed, increase for more data")

        # TESS uses short cadence (2-min); Kepler uses long cadence
        live_cadence = "short" if live_mission == "TESS" else "long"

        if star_name:
            # Search for available data
            if st.button("\U0001f50d Search MAST", type="secondary"):
                with st.spinner(f"Searching MAST for {star_name}..."):
                    try:
                        import lightkurve as lk
                        search = lk.search_lightcurve(star_name, mission=live_mission, cadence=live_cadence)
                        if len(search) > 0:
                            st.session_state.live_search = search
                            st.session_state.live_star = star_name
                            st.session_state.live_mission = live_mission
                            st.session_state.live_cadence = live_cadence
                            st.success(f"Found {len(search)} light curve(s) for {star_name}")
                            search_df = search.table.to_pandas()
                            display_cols = [c for c in ['mission', 'target_name', 'exptime', 't_min', 't_max']
                                            if c in search_df.columns]
                            if display_cols:
                                st.dataframe(search_df[display_cols].head(18), use_container_width=True, hide_index=True)
                        else:
                            st.warning(f"No light curves found for '{star_name}' in {live_mission}.")
                            st.session_state.live_search = None
                    except Exception as e:
                        st.error(f"Search failed: {e}")
                        st.session_state.live_search = None

            # Download & Analyze button
            if st.button("\U0001f680 Fetch & Analyze", type="primary"):
                if not st.session_state.model_loaded:
                    detector, preprocessor = load_model()
                    st.session_state.detector = detector
                    st.session_state.preprocessor = preprocessor

                try:
                    progress = st.progress(0, text="Initializing...")

                    # Step 1: Reuse cached search or do a fresh one
                    progress.progress(5, text="🔍 Searching MAST archive...")
                    cached_search = st.session_state.get('live_search')
                    cached_star = st.session_state.get('live_star', '')
                    cached_mission = st.session_state.get('live_mission', '')
                    cached_cadence = st.session_state.get('live_cadence', '')

                    if (cached_search is not None
                            and cached_star == star_name
                            and cached_mission == live_mission
                            and cached_cadence == live_cadence):
                        search = cached_search
                    else:
                        import lightkurve as lk
                        search = lk.search_lightcurve(star_name, mission=live_mission, cadence=live_cadence)
                        st.session_state.live_search = search
                        st.session_state.live_star = star_name
                        st.session_state.live_mission = live_mission
                        st.session_state.live_cadence = live_cadence

                    if len(search) == 0:
                        progress.empty()
                        st.error(f"No data found for '{star_name}'.")
                    else:
                        n_to_download = min(max_quarters, len(search))

                        # Step 2: Download light curves
                        progress.progress(15, text=f"⬇️ Downloading {n_to_download} of {len(search)} quarter(s)...")
                        import lightkurve as lk
                        lc_collection = search[:n_to_download].download_all()

                        if lc_collection is None or len(lc_collection) == 0:
                            progress.empty()
                            st.error("Download failed. Try a different target or fewer quarters.")
                        else:
                            # Step 3: Process light curve
                            progress.progress(50, text="🔧 Stitching & normalizing light curve...")
                            lc = lc_collection.stitch().remove_nans().normalize()

                            live_df = pd.DataFrame({
                                'time': lc.time.value,
                                'flux': lc.flux.value,
                                'flux_err': lc.flux_err.value if lc.flux_err is not None else np.full(len(lc), np.nan),
                            })
                            live_df = live_df.replace([np.inf, -np.inf], np.nan).dropna()

                            # Step 4: Feature extraction
                            progress.progress(65, text="⚙️ Extracting 38 features...")
                            preprocessor = st.session_state.preprocessor
                            detector = st.session_state.detector

                            loader = LightCurveLoader()
                            stats = loader.get_summary_stats(live_df)

                            df_processed = preprocessor.preprocess(live_df.copy(), normalize=True)
                            features = preprocessor.extract_features(df_processed, window_size, feature_groups)

                            # Step 5: Run model prediction
                            progress.progress(80, text=f"🤖 Running {model_display.get(selected_model, selected_model)}...")
                            pretrained = load_pretrained(selected_model, ARTIFACTS_DIR)
                            if pretrained is not None:
                                predictions = pretrained.predict(features)
                                scores = pretrained.score_samples(features) if hasattr(pretrained, 'score_samples') else np.zeros(len(features))
                            else:
                                model_inst = get_model(selected_model, contamination=contamination)
                                model_inst.fit(features)
                                predictions = model_inst.predict(features)
                                scores = model_inst.score_samples(features) if hasattr(model_inst, 'score_samples') else np.zeros(len(features))

                            # Step 6: Map predictions & detect events
                            progress.progress(90, text="🔬 Detecting anomalies & transit events...")
                            stride = max(1, window_size // 4)
                            anomaly_mask, point_scores = map_window_predictions_to_points(
                                predictions, scores, len(df_processed), window_size, stride, method='vote'
                            )

                            point_anomalies = detector.detect_point_anomalies(df_processed, threshold=3.0)
                            transit_events = detector.detect_transit_events(df_processed, depth_threshold=0.01, duration_min=3)

                            live_results = {
                                'df': df_processed,
                                'stats': stats,
                                'anomaly_mask': anomaly_mask,
                                'anomaly_scores': scores,
                                'point_anomalies': point_anomalies,
                                'transit_events': transit_events,
                                'n_anomalies': int(np.sum(anomaly_mask)),
                                'anomaly_rate': float(np.sum(anomaly_mask) / len(anomaly_mask)),
                                'star_name': star_name,
                                'mission': live_mission,
                            }

                            st.session_state.analysis_done = True
                            st.session_state.results = live_results
                            st.session_state.live_results = live_results

                            progress.progress(100, text="✅ Analysis complete!")

                except Exception as e:
                    st.error(f"Error: {e}")

            # Display live results
            if 'live_results' in st.session_state and st.session_state.live_results:
                lr = st.session_state.live_results
                df_live = lr['df']

                st.markdown(
                    f'<div class="success-banner">\U00002705 Analysis complete for {lr.get("star_name", "Unknown")} ({lr.get("mission", "")})</div>',
                    unsafe_allow_html=True
                )

                # Summary cards
                section_header("Live Analysis Summary")
                lc1, lc2, lc3, lc4 = st.columns(4)
                with lc1:
                    st.markdown(metric_card("Observations", f"{lr['stats']['n_points']:,}", accent="blue"), unsafe_allow_html=True)
                with lc2:
                    st.markdown(metric_card("Anomalies", str(lr['n_anomalies']), accent="red"), unsafe_allow_html=True)
                with lc3:
                    st.markdown(metric_card("Anomaly Rate", f"{lr['anomaly_rate']*100:.2f}%", accent="amber"), unsafe_allow_html=True)
                with lc4:
                    st.markdown(metric_card("Transit Events", str(len(lr['transit_events'])), accent="green"), unsafe_allow_html=True)

                # Light curve plot
                section_header("Light Curve")
                fig_live = create_lightcurve_plot(df_live, lr['anomaly_mask'], title=f"{lr.get('star_name', '')} Light Curve")
                st.plotly_chart(fig_live, use_container_width=True)

                # Transit events table
                if lr['transit_events']:
                    section_header("Detected Transit Events")
                    tevt = []
                    for ev in lr['transit_events'][:15]:
                        tevt.append({
                            'Start': f"{ev['start_time']:.2f}",
                            'End': f"{ev['end_time']:.2f}",
                            'Duration': f"{ev['time_duration']:.2f}",
                            'Depth (%)': f"{ev['depth']*100:.3f}",
                        })
                    st.dataframe(pd.DataFrame(tevt), use_container_width=True, hide_index=True)

                # Export
                export_live = df_live.copy()
                export_live['is_anomaly'] = lr['anomaly_mask']
                csv_live = export_live.to_csv(index=False)
                st.download_button(
                    label="Download Live Results (CSV)",
                    data=csv_live,
                    file_name=f"live_{lr.get('star_name', 'data').replace(' ', '_')}.csv",
                    mime="text/csv"
                )

    # === Tab 7: 3D Orbit Visualization ===
    with tab7:
        section_header("\U0001f30d Exoplanet Orbit Visualization")
        st.markdown(
            '<div class="callout-box">When transit events are detected, ExoPattern estimates '
            'physical properties of the candidate exoplanet (radius, orbital distance) and '
            'renders an interactive 3D visualization of the orbit system.</div>',
            unsafe_allow_html=True
        )

        if not (st.session_state.analysis_done and st.session_state.results):
            empty_state("Analyze a light curve first (Analysis or Live Data tab) to see orbit visualization")
        else:
            orbit_results = st.session_state.results
            transit_events = orbit_results.get('transit_events', [])
            orbit_df = orbit_results['df']

            if not transit_events:
                empty_state("No transit events detected. Try a different model or light curve with known transits.")
            else:
                # --- Physics estimation ---
                # Use deepest transit event
                depths = [ev['depth'] for ev in transit_events]
                best_event = transit_events[np.argmax(depths)]
                transit_depth = best_event['depth']
                transit_duration_days = best_event['time_duration']

                # Try to get orbital period from periodogram
                try:
                    preprocessor = st.session_state.preprocessor
                    time_arr = orbit_df['time'].values
                    flux_arr = orbit_df['flux'].values
                    frequencies, power = preprocessor.compute_periodogram(time_arr, flux_arr)
                    periods_arr = 1.0 / (frequencies + 1e-12)
                    # Filter to reasonable planet orbital periods (0.5 - 500 days)
                    mask_reasonable = (periods_arr > 0.5) & (periods_arr < 500)
                    if np.any(mask_reasonable):
                        best_period_idx = np.argmax(power[mask_reasonable])
                        orbital_period = periods_arr[mask_reasonable][best_period_idx]
                    else:
                        orbital_period = 5.0  # fallback
                except Exception:
                    orbital_period = 5.0

                # Physical constants (SI)
                R_SUN = 6.957e8      # meters
                R_EARTH = 6.371e6    # meters
                M_SUN = 1.989e30     # kg
                G = 6.674e-11        # m^3 kg^-1 s^-2
                AU = 1.496e11        # meters
                SIGMA = 5.670e-8     # Stefan-Boltzmann constant
                T_SUN = 5778         # Kelvin

                # Assume host star is Sun-like
                R_star = R_SUN
                M_star = M_SUN
                L_star = 1.0  # in solar luminosities

                # Planet radius from transit depth: R_p = R_star * sqrt(depth)
                R_planet_m = R_star * math.sqrt(abs(transit_depth))
                R_planet_earth = R_planet_m / R_EARTH

                # Semi-major axis from Kepler's third law
                P_seconds = orbital_period * 86400.0
                a_meters = (G * M_star * P_seconds**2 / (4 * math.pi**2))**(1.0/3.0)
                a_AU = a_meters / AU

                # Equilibrium temperature
                T_eq = T_SUN * math.sqrt(R_SUN / (2 * a_meters)) * (1 - 0.3)**0.25

                # Planet classification
                if R_planet_earth < 1.25:
                    planet_class = "Terrestrial (Earth-like)"
                elif R_planet_earth < 2.0:
                    planet_class = "Super-Earth"
                elif R_planet_earth < 4.0:
                    planet_class = "Mini-Neptune"
                elif R_planet_earth < 10.0:
                    planet_class = "Neptune-like"
                else:
                    planet_class = "Gas Giant"

                # Habitable zone (conservative, Sun-like star)
                hz_inner_AU = 0.95 * math.sqrt(L_star)
                hz_outer_AU = 1.37 * math.sqrt(L_star)
                in_hz = hz_inner_AU <= a_AU <= hz_outer_AU

                # --- Parameter cards ---
                section_header("Estimated Planet Parameters")

                pc1, pc2, pc3, pc4 = st.columns(4)
                with pc1:
                    st.markdown(metric_card(
                        "Planet Radius", f"{R_planet_earth:.2f} R\u2295",
                        planet_class, accent="blue"
                    ), unsafe_allow_html=True)
                with pc2:
                    st.markdown(metric_card(
                        "Orbital Distance", f"{a_AU:.3f} AU",
                        f"{a_meters/1e9:.1f} million km", accent="green"
                    ), unsafe_allow_html=True)
                with pc3:
                    st.markdown(metric_card(
                        "Orbital Period", f"{orbital_period:.2f} days",
                        f"{orbital_period/365.25:.3f} years", accent="purple"
                    ), unsafe_allow_html=True)
                with pc4:
                    st.markdown(metric_card(
                        "Eq. Temperature", f"{T_eq:.0f} K",
                        f"{T_eq - 273.15:.0f} \u00b0C", accent="amber" if not in_hz else "green"
                    ), unsafe_allow_html=True)

                # Extra info
                extra_c1, extra_c2 = st.columns(2)
                with extra_c1:
                    st.markdown(metric_card(
                        "Transit Depth", f"{transit_depth*100:.3f}%",
                        f"{transit_depth*1e6:.0f} ppm", accent="red"
                    ), unsafe_allow_html=True)
                with extra_c2:
                    hz_text = "\u2705 In Habitable Zone" if in_hz else "\u274c Outside Habitable Zone"
                    st.markdown(metric_card(
                        "Habitability", hz_text,
                        f"HZ: {hz_inner_AU:.2f} - {hz_outer_AU:.2f} AU", accent="green" if in_hz else "red"
                    ), unsafe_allow_html=True)

                # --- 3D Orbit Visualization ---
                section_header("Interactive 3D Orbit")

                # Orbital parameter controls
                st.markdown(
                    '<div class="callout-box">Adjust orbital parameters below to explore different orbit configurations. '
                    'Eccentricity controls how elliptical the orbit is (0 = circular, closer to 1 = highly elliptical). '
                    'Inclination tilts the orbital plane relative to the reference plane.</div>',
                    unsafe_allow_html=True
                )

                orbit_col1, orbit_col2, orbit_col3 = st.columns(3)
                with orbit_col1:
                    eccentricity = st.slider(
                        "Orbital Eccentricity (e)",
                        min_value=0.0,
                        max_value=0.95,
                        value=0.0,
                        step=0.01,
                        help="0 = circular orbit, higher values = more elliptical"
                    )
                with orbit_col2:
                    inclination_deg = st.slider(
                        "Orbital Inclination (°)",
                        min_value=0.0,
                        max_value=90.0,
                        value=0.0,
                        step=1.0,
                        help="Tilt of orbital plane (0° = face-on, 90° = edge-on)"
                    )
                with orbit_col3:
                    arg_periapsis_deg = st.slider(
                        "Argument of Periapsis (ω°)",
                        min_value=0.0,
                        max_value=360.0,
                        value=0.0,
                        step=5.0,
                        help="Rotation of the orbit within its plane"
                    )

                # Convert angles to radians
                inclination = math.radians(inclination_deg)
                arg_periapsis = math.radians(arg_periapsis_deg)

                # Scale: star at center, orbit ring, planet position animated via frames
                n_orbit_pts = 200
                theta = np.linspace(0, 2 * np.pi, n_orbit_pts)

                # Semi-major axis in visualization units
                a_vis = max(3.0, a_AU * 5)

                # Calculate elliptical orbit points using orbital mechanics
                # r = a(1-e²) / (1 + e*cos(θ)) - polar equation of ellipse
                r_orbit = a_vis * (1 - eccentricity**2) / (1 + eccentricity * np.cos(theta))

                # Orbit in orbital plane (before inclination)
                orbit_x_flat = r_orbit * np.cos(theta + arg_periapsis)
                orbit_y_flat = r_orbit * np.sin(theta + arg_periapsis)

                # Apply inclination rotation (rotate around x-axis)
                orbit_x = orbit_x_flat
                orbit_y = orbit_y_flat * np.cos(inclination)
                orbit_z = orbit_y_flat * np.sin(inclination)

                # Calculate orbital parameters for display
                periapsis_dist = a_vis * (1 - eccentricity)
                apoapsis_dist = a_vis * (1 + eccentricity)
                periapsis_AU = a_AU * (1 - eccentricity)
                apoapsis_AU = a_AU * (1 + eccentricity)

                # Display orbital characteristics
                if eccentricity > 0.01:
                    orb_info_c1, orb_info_c2, orb_info_c3 = st.columns(3)
                    with orb_info_c1:
                        st.markdown(metric_card(
                            "Periapsis", f"{periapsis_AU:.3f} AU",
                            "Closest approach", accent="green"
                        ), unsafe_allow_html=True)
                    with orb_info_c2:
                        st.markdown(metric_card(
                            "Apoapsis", f"{apoapsis_AU:.3f} AU",
                            "Farthest distance", accent="red"
                        ), unsafe_allow_html=True)
                    with orb_info_c3:
                        orbit_type = "Circular" if eccentricity < 0.01 else "Elliptical" if eccentricity < 0.5 else "Highly Elliptical"
                        st.markdown(metric_card(
                            "Orbit Type", orbit_type,
                            f"e = {eccentricity:.2f}", accent="purple"
                        ), unsafe_allow_html=True)

                # Habitable zone rings (stay in reference plane)
                hz_inner_r = max(2.0, hz_inner_AU * 5)
                hz_outer_r = max(4.0, hz_outer_AU * 5)
                hz_inner_x = hz_inner_r * np.cos(theta)
                hz_inner_y = hz_inner_r * np.sin(theta)
                hz_outer_x = hz_outer_r * np.cos(theta)
                hz_outer_y = hz_outer_r * np.sin(theta)

                # Star size proportional (but capped)
                star_size = 25
                planet_size = max(6, min(20, R_planet_earth * 4))

                # Create animation frames with elliptical orbit and inclination
                n_frames = 60
                frames = []
                for i in range(n_frames):
                    # True anomaly for this frame
                    true_anomaly = 2 * np.pi * i / n_frames
                    
                    # Calculate radial distance at this angle (ellipse equation)
                    r_planet = a_vis * (1 - eccentricity**2) / (1 + eccentricity * math.cos(true_anomaly))
                    
                    # Position in orbital plane
                    px_flat = r_planet * math.cos(true_anomaly + arg_periapsis)
                    py_flat = r_planet * math.sin(true_anomaly + arg_periapsis)
                    
                    # Apply inclination
                    px = px_flat
                    py = py_flat * math.cos(inclination)
                    pz = py_flat * math.sin(inclination)
                    
                    frames.append(go.Frame(
                        data=[
                            go.Scatter3d(x=[0], y=[0], z=[0], mode='markers',
                                         marker=dict(size=star_size, color='#FFD700',
                                                     symbol='circle',
                                                     line=dict(width=0)),
                                         name='Host Star', showlegend=False),
                            go.Scatter3d(x=orbit_x, y=orbit_y, z=orbit_z, mode='lines',
                                         line=dict(color='rgba(88,166,255,0.6)', width=3),
                                         name='Orbit Path', showlegend=False),
                            go.Scatter3d(x=[px], y=[py], z=[pz], mode='markers',
                                         marker=dict(size=planet_size, color=COLORS['accent_blue'],
                                                     symbol='circle',
                                                     line=dict(width=1, color='white')),
                                         name='Planet', showlegend=False),
                            go.Scatter3d(x=hz_inner_x, y=hz_inner_y, z=np.zeros(n_orbit_pts),
                                         mode='lines',
                                         line=dict(color='rgba(63,185,80,0.25)', width=1, dash='dot'),
                                         name='HZ Inner', showlegend=False),
                            go.Scatter3d(x=hz_outer_x, y=hz_outer_y, z=np.zeros(n_orbit_pts),
                                         mode='lines',
                                         line=dict(color='rgba(63,185,80,0.25)', width=1, dash='dot'),
                                         name='HZ Outer', showlegend=False),
                        ],
                        name=str(i)
                    ))

                # Initial planet position (at periapsis, true anomaly = 0)
                r_init = a_vis * (1 - eccentricity**2) / (1 + eccentricity)
                px_init_flat = r_init * math.cos(arg_periapsis)
                py_init_flat = r_init * math.sin(arg_periapsis)
                px_init = px_init_flat
                py_init = py_init_flat * math.cos(inclination)
                pz_init = py_init_flat * math.sin(inclination)

                # Initial view (planet at periapsis)
                fig_3d = go.Figure(
                    data=[
                        go.Scatter3d(x=[0], y=[0], z=[0], mode='markers+text',
                                     marker=dict(size=star_size, color='#FFD700',
                                                 symbol='circle',
                                                 line=dict(width=0)),
                                     text=['★ Host Star'], textposition='top center',
                                     textfont=dict(color='#FFD700', size=11),
                                     name='Host Star'),
                        go.Scatter3d(x=orbit_x, y=orbit_y, z=orbit_z, mode='lines',
                                     line=dict(color='rgba(88,166,255,0.6)', width=3),
                                     name='Orbit Path'),
                        go.Scatter3d(x=[px_init], y=[py_init], z=[pz_init], mode='markers+text',
                                     marker=dict(size=planet_size, color=COLORS['accent_blue'],
                                                 symbol='circle',
                                                 line=dict(width=1, color='white')),
                                     text=[f'Planet ({R_planet_earth:.1f} R⊕)'],
                                     textposition='top center',
                                     textfont=dict(color=COLORS['accent_blue'], size=10),
                                     name='Planet'),
                        go.Scatter3d(x=hz_inner_x, y=hz_inner_y, z=np.zeros(n_orbit_pts),
                                     mode='lines',
                                     line=dict(color='rgba(63,185,80,0.3)', width=1, dash='dot'),
                                     name='Habitable Zone (inner)'),
                        go.Scatter3d(x=hz_outer_x, y=hz_outer_y, z=np.zeros(n_orbit_pts),
                                     mode='lines',
                                     line=dict(color='rgba(63,185,80,0.3)', width=1, dash='dot'),
                                     name='Habitable Zone (outer)'),
                    ],
                    frames=frames,
                )

                # Camera and layout - adjust for inclination
                cam_dist = apoapsis_dist * 2.5
                fig_3d.update_layout(
                    scene=dict(
                        xaxis=dict(visible=False, range=[-cam_dist, cam_dist]),
                        yaxis=dict(visible=False, range=[-cam_dist, cam_dist]),
                        zaxis=dict(visible=False, range=[-cam_dist, cam_dist]),
                        bgcolor='rgba(0,0,0,0)',
                        camera=dict(
                            eye=dict(x=1.4, y=1.0, z=0.8 + inclination_deg/90),
                            up=dict(x=0, y=0, z=1),
                        ),
                        aspectmode='cube',
                    ),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='Outfit, sans-serif', color=COLORS['text_primary']),
                    showlegend=True,
                    legend=dict(
                        bgcolor='rgba(22, 27, 34, 0.6)',
                        bordercolor='rgba(255,255,255,0.1)',
                        borderwidth=1,
                        font=dict(size=10, color=COLORS['text_primary']),
                    ),
                    height=600,
                    margin=dict(l=0, r=0, t=30, b=0),
                    updatemenus=[dict(
                        type='buttons',
                        showactive=False,
                        y=0,
                        x=0.5,
                        xanchor='center',
                        buttons=[
                            dict(label='\u25b6 Animate Orbit',
                                 method='animate',
                                 args=[None, dict(
                                     frame=dict(duration=80, redraw=True),
                                     fromcurrent=True,
                                     transition=dict(duration=0),
                                 )]),
                            dict(label='\u23f8 Pause',
                                 method='animate',
                                 args=[[None], dict(
                                     frame=dict(duration=0, redraw=False),
                                     mode='immediate',
                                     transition=dict(duration=0),
                                 )]),
                        ],
                    )],
                )

                st.plotly_chart(fig_3d, use_container_width=True)

                # Physical parameters table
                section_header("Derived Physical Parameters")
                params_data = [
                    {'Parameter': 'Transit Depth', 'Value': f'{transit_depth*100:.4f} %', 'Notes': f'{transit_depth*1e6:.0f} ppm'},
                    {'Parameter': 'Transit Duration', 'Value': f'{transit_duration_days:.3f} days', 'Notes': f'{transit_duration_days*24:.1f} hours'},
                    {'Parameter': 'Planet Radius', 'Value': f'{R_planet_earth:.2f} R⊕', 'Notes': planet_class},
                    {'Parameter': 'Orbital Period', 'Value': f'{orbital_period:.3f} days', 'Notes': f'{orbital_period/365.25:.4f} years'},
                    {'Parameter': 'Semi-major Axis', 'Value': f'{a_AU:.4f} AU', 'Notes': f'{a_meters/1e9:.2f} × 10⁹ m'},
                    {'Parameter': 'Eccentricity', 'Value': f'{eccentricity:.2f}', 'Notes': 'User-adjusted parameter'},
                    {'Parameter': 'Inclination', 'Value': f'{inclination_deg:.1f}°', 'Notes': 'User-adjusted parameter'},
                    {'Parameter': 'Periapsis Distance', 'Value': f'{periapsis_AU:.4f} AU', 'Notes': 'Closest approach to star'},
                    {'Parameter': 'Apoapsis Distance', 'Value': f'{apoapsis_AU:.4f} AU', 'Notes': 'Farthest from star'},
                    {'Parameter': 'Eq. Temperature', 'Value': f'{T_eq:.0f} K', 'Notes': f'{T_eq-273.15:.0f} °C'},
                    {'Parameter': 'Habitable Zone', 'Value': f'{hz_inner_AU:.2f} - {hz_outer_AU:.2f} AU',
                     'Notes': 'In HZ' if in_hz else 'Outside HZ'},
                ]
                st.dataframe(pd.DataFrame(params_data), use_container_width=True, hide_index=True)

                st.markdown(
                    '<div class="callout-box"><strong>Note:</strong> These estimates assume a '
                    'Sun-like host star (1 M☉, 1 R☉, 5778 K). Actual values depend '
                    'on the host star\'s true mass, radius, and luminosity. The orbital period '
                    'is derived from the periodogram\'s dominant frequency. Eccentricity and inclination '
                    'are user-adjustable parameters for visualization purposes.</div>',
                    unsafe_allow_html=True
                )


if __name__ == '__main__':
    main()
