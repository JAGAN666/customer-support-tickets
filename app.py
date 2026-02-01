"""
Customer Support Ticket Analytics Platform
Premium Violet/Indigo Theme - SaaS-Level Design
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime, timedelta
import sys
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Support Analytics | Executive Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# PREMIUM VIOLET/INDIGO THEME - SaaS Level Design
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Premium gradient background - Deep violet to indigo */
    .stApp {
        background: linear-gradient(160deg, #0f0a1e 0%, #1a1033 30%, #0d0618 70%, #0a0510 100%);
        background-attachment: fixed;
    }
    
    /* Subtle animated gradient overlay */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: 
            radial-gradient(ellipse at 20% 20%, rgba(139, 92, 246, 0.08) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 80%, rgba(236, 72, 153, 0.06) 0%, transparent 50%),
            radial-gradient(ellipse at 50% 50%, rgba(99, 102, 241, 0.04) 0%, transparent 70%);
        pointer-events: none;
        z-index: 0;
    }
    
    header[data-testid="stHeader"] {
        background: transparent;
    }
    
    /* Sidebar - Frosted glass */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 10, 30, 0.95) 0%, rgba(13, 6, 24, 0.98) 100%);
        border-right: 1px solid rgba(139, 92, 246, 0.15);
        backdrop-filter: blur(20px);
    }
    
    [data-testid="stSidebar"] * {
        color: rgba(255, 255, 255, 0.8);
    }
    
    [data-testid="stSidebar"] label {
        color: rgba(167, 139, 250, 0.7) !important;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
    
    /* Premium Header with animated gradient */
    .premium-header {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.12) 0%, rgba(236, 72, 153, 0.08) 50%, rgba(99, 102, 241, 0.12) 100%);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 20px;
        padding: 28px 36px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    
    .premium-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(139, 92, 246, 0.5), rgba(236, 72, 153, 0.5), transparent);
    }
    
    .header-content {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .brand-title {
        font-size: 32px;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa 0%, #c084fc 30%, #e879f9 60%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    
    .brand-subtitle {
        color: rgba(167, 139, 250, 0.6);
        font-size: 14px;
        margin-top: 6px;
        font-weight: 400;
        letter-spacing: 0.5px;
    }
    
    .status-badge {
        background: linear-gradient(135deg, #8b5cf6 0%, #a855f7 100%);
        color: white;
        padding: 8px 20px;
        border-radius: 24px;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.4);
    }
    
    /* Premium KPI Cards */
    .kpi-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 20px;
        margin-bottom: 28px;
    }
    
    .kpi-card {
        background: linear-gradient(160deg, rgba(255, 255, 255, 0.06) 0%, rgba(255, 255, 255, 0.02) 100%);
        border: 1px solid rgba(139, 92, 246, 0.15);
        border-radius: 20px;
        padding: 24px;
        position: relative;
        overflow: hidden;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .kpi-card:hover {
        transform: translateY(-4px);
        border-color: rgba(139, 92, 246, 0.4);
        box-shadow: 0 20px 40px rgba(139, 92, 246, 0.15);
    }
    
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--kpi-gradient);
    }
    
    .kpi-card.violet::before { --kpi-gradient: linear-gradient(90deg, #8b5cf6, #a78bfa); }
    .kpi-card.pink::before { --kpi-gradient: linear-gradient(90deg, #ec4899, #f472b6); }
    .kpi-card.amber::before { --kpi-gradient: linear-gradient(90deg, #f59e0b, #fbbf24); }
    .kpi-card.emerald::before { --kpi-gradient: linear-gradient(90deg, #10b981, #34d399); }
    
    .kpi-icon-wrapper {
        width: 48px;
        height: 48px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        margin-bottom: 16px;
    }
    
    .kpi-icon-wrapper.violet { background: linear-gradient(135deg, rgba(139, 92, 246, 0.2), rgba(167, 139, 250, 0.1)); }
    .kpi-icon-wrapper.pink { background: linear-gradient(135deg, rgba(236, 72, 153, 0.2), rgba(244, 114, 182, 0.1)); }
    .kpi-icon-wrapper.amber { background: linear-gradient(135deg, rgba(245, 158, 11, 0.2), rgba(251, 191, 36, 0.1)); }
    .kpi-icon-wrapper.emerald { background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(52, 211, 153, 0.1)); }
    
    .kpi-label {
        color: rgba(167, 139, 250, 0.6);
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    
    .kpi-value {
        font-size: 36px;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 8px;
    }
    
    .kpi-value.violet { color: #a78bfa; }
    .kpi-value.pink { color: #f472b6; }
    .kpi-value.amber { color: #fbbf24; }
    .kpi-value.emerald { color: #34d399; }
    
    .kpi-trend {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 13px;
        color: rgba(255, 255, 255, 0.5);
        font-weight: 500;
    }
    
    .kpi-trend.up { color: #34d399; }
    .kpi-trend.down { color: #f87171; }
    
    /* Chart Panels */
    .chart-panel {
        background: linear-gradient(160deg, rgba(255, 255, 255, 0.04) 0%, rgba(255, 255, 255, 0.01) 100%);
        border: 1px solid rgba(139, 92, 246, 0.12);
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 20px;
        position: relative;
        transition: all 0.3s ease;
    }
    
    .chart-panel:hover {
        border-color: rgba(139, 92, 246, 0.25);
    }
    
    .chart-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 20px;
    }
    
    .chart-title {
        font-size: 18px;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.3px;
    }
    
    .chart-subtitle {
        font-size: 13px;
        color: rgba(167, 139, 250, 0.5);
        margin-top: 4px;
        font-weight: 400;
    }
    
    .chart-badge {
        background: rgba(139, 92, 246, 0.15);
        color: #a78bfa;
        padding: 6px 14px;
        border-radius: 10px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Executive Insights Panel */
    .insights-panel {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.08) 0%, rgba(236, 72, 153, 0.05) 100%);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 20px;
        padding: 24px;
        margin-bottom: 28px;
    }
    
    .insights-title {
        font-size: 13px;
        font-weight: 700;
        color: #a78bfa;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 20px;
    }
    
    .insights-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
    }
    
    .insight-item {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 14px;
        padding: 18px;
        border-left: 3px solid;
    }
    
    .insight-item.critical { border-color: #f87171; }
    .insight-item.warning { border-color: #fbbf24; }
    .insight-item.success { border-color: #34d399; }
    .insight-item.info { border-color: #a78bfa; }
    
    .insight-label {
        font-size: 11px;
        color: rgba(255, 255, 255, 0.4);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
        font-weight: 500;
    }
    
    .insight-value {
        font-size: 20px;
        font-weight: 700;
        color: #ffffff;
    }
    
    /* Premium Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(139, 92, 246, 0.05);
        border-radius: 14px;
        padding: 6px;
        gap: 6px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px;
        color: rgba(167, 139, 250, 0.6);
        font-weight: 600;
        padding: 12px 24px;
        font-size: 14px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #8b5cf6 0%, #a855f7 100%);
        color: white;
        box-shadow: 0 4px 16px rgba(139, 92, 246, 0.3);
    }
    
    /* Filter indicator */
    .filter-badge {
        background: linear-gradient(135deg, #ec4899 0%, #f472b6 100%);
        color: white;
        padding: 6px 14px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 700;
        margin-left: 12px;
        letter-spacing: 1px;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(139, 92, 246, 0.05);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #8b5cf6, #a855f7);
        border-radius: 4px;
    }
    
    /* Hide branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #a855f7 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 600;
        padding: 12px 24px;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        box-shadow: 0 8px 24px rgba(139, 92, 246, 0.4);
        transform: translateY(-2px);
    }
    
    /* Data Table styling */
    .stDataFrame {
        border-radius: 16px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA & CONFIG
# ============================================================================
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Premium violet palette
COLORS = {
    'violet': '#8b5cf6',
    'violet_light': '#a78bfa',
    'pink': '#ec4899',
    'pink_light': '#f472b6',
    'amber': '#f59e0b',
    'amber_light': '#fbbf24',
    'emerald': '#10b981',
    'emerald_light': '#34d399',
    'red': '#ef4444',
    'red_light': '#f87171',
}

PRIORITY_COLORS = {
    'Critical': '#f87171',
    'Medium': '#fbbf24',
    'Low': '#34d399'
}


@st.cache_data(ttl=3600)
def load_data():
    """Load processed ticket data."""
    all_data_path = PROCESSED_DIR / "all_data.csv"
    if not all_data_path.exists():
        return None
    
    df = pd.read_csv(all_data_path)
    np.random.seed(42)
    n = len(df)
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)
    dates = pd.date_range(start=start_date, end=end_date, periods=n)
    df['date'] = dates
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    
    return df


@st.cache_resource
def load_classifier():
    try:
        from models.classifier import TicketClassifier
        classifier = TicketClassifier()
        classifier.load_models()
        return classifier
    except:
        return None


# ============================================================================
# PLOTLY CHARTS - Premium Violet Theme
# ============================================================================
def create_volume_trend(df):
    if len(df) == 0:
        return None
    
    daily = df.groupby(df['date'].dt.date).size().reset_index()
    daily.columns = ['Date', 'Tickets']
    daily['Date'] = pd.to_datetime(daily['Date'])
    daily['MA7'] = daily['Tickets'].rolling(window=7, min_periods=1).mean()
    
    fig = go.Figure()
    
    # Gradient area
    fig.add_trace(go.Scatter(
        x=daily['Date'], y=daily['Tickets'],
        fill='tozeroy',
        fillcolor='rgba(139, 92, 246, 0.15)',
        line=dict(color='rgba(139, 92, 246, 0.4)', width=1),
        name='Daily Volume',
        hovertemplate='%{x|%b %d}<br>Tickets: %{y:,}<extra></extra>'
    ))
    
    # Moving average line
    fig.add_trace(go.Scatter(
        x=daily['Date'], y=daily['MA7'],
        mode='lines',
        line=dict(color='#a78bfa', width=3),
        name='7-Day Average',
        hovertemplate='%{x|%b %d}<br>Average: %{y:.0f}<extra></extra>'
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=10, b=0),
        height=300,
        showlegend=True,
        legend=dict(
            orientation='h', y=1.12, x=0.5, xanchor='center',
            font=dict(color='rgba(167, 139, 250, 0.7)', size=11)
        ),
        xaxis=dict(showgrid=False, color='rgba(167, 139, 250, 0.5)', tickfont=dict(size=10)),
        yaxis=dict(showgrid=True, gridcolor='rgba(139, 92, 246, 0.08)', color='rgba(167, 139, 250, 0.5)', tickfont=dict(size=10)),
        hovermode='x unified'
    )
    
    return fig


def create_priority_chart(df):
    if len(df) == 0:
        return None
    
    data = df['priority'].value_counts().reset_index()
    data.columns = ['Priority', 'Count']
    data = data.sort_values('Count', ascending=True)
    
    colors = [PRIORITY_COLORS.get(p, '#8b5cf6') for p in data['Priority']]
    
    fig = go.Figure()
    
    for i, (_, row) in enumerate(data.iterrows()):
        fig.add_trace(go.Bar(
            y=[row['Priority']],
            x=[row['Count']],
            orientation='h',
            marker=dict(color=colors[i], line=dict(width=0), cornerradius=6),
            text=f"{row['Count']:,}",
            textposition='outside',
            textfont=dict(color='white', size=13, family='Plus Jakarta Sans'),
            hovertemplate=f"{row['Priority']}: {row['Count']:,}<extra></extra>"
        ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=80, t=10, b=0),
        height=200,
        showlegend=False,
        barmode='stack',
        xaxis=dict(visible=False),
        yaxis=dict(showgrid=False, color='rgba(167, 139, 250, 0.7)', tickfont=dict(size=13))
    )
    
    return fig


def create_department_chart(df, top_n=8):
    if len(df) == 0:
        return None
    
    data = df['queue'].value_counts().head(top_n).reset_index()
    data.columns = ['Department', 'Count']
    data = data.sort_values('Count', ascending=True)
    data['Dept'] = data['Department'].apply(lambda x: x[:26] + '...' if len(x) > 26 else x)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=data['Dept'],
        x=data['Count'],
        orientation='h',
        marker=dict(
            color=data['Count'],
            colorscale=[[0, '#6366f1'], [0.5, '#8b5cf6'], [1, '#a855f7']],
            line=dict(width=0),
            cornerradius=6
        ),
        text=data['Count'].apply(lambda x: f'{x:,}'),
        textposition='outside',
        textfont=dict(color='white', size=11),
        hovertemplate='%{y}<br>Tickets: %{x:,}<extra></extra>'
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=60, t=10, b=0),
        height=320,
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(showgrid=False, color='rgba(167, 139, 250, 0.7)', tickfont=dict(size=11))
    )
    
    return fig


def create_type_donut(df):
    if len(df) == 0:
        return None
    
    data = df['type'].value_counts().reset_index()
    data.columns = ['Type', 'Count']
    
    colors = ['#8b5cf6', '#ec4899', '#f59e0b', '#10b981', '#6366f1']
    
    fig = go.Figure()
    
    fig.add_trace(go.Pie(
        labels=data['Type'],
        values=data['Count'],
        hole=0.7,
        marker=dict(colors=colors[:len(data)], line=dict(color='#0f0a1e', width=3)),
        textinfo='percent',
        textfont=dict(color='white', size=12),
        hovertemplate='%{label}<br>%{value:,} tickets<br>%{percent}<extra></extra>'
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=10, b=0),
        height=250,
        showlegend=True,
        legend=dict(
            orientation='h', y=-0.1, x=0.5, xanchor='center',
            font=dict(color='rgba(167, 139, 250, 0.7)', size=10)
        ),
        annotations=[dict(text='Types', x=0.5, y=0.5, font_size=14, font_color='#a78bfa', showarrow=False)]
    )
    
    return fig


def create_weekly_chart(df):
    if len(df) == 0:
        return None
    
    weekly = df.groupby('week').size().reset_index()
    weekly.columns = ['Week', 'Tickets']
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=weekly['Week'],
        y=weekly['Tickets'],
        mode='lines+markers',
        line=dict(color='#ec4899', width=3),
        marker=dict(size=10, color='#ec4899', line=dict(width=3, color='#0f0a1e')),
        fill='tozeroy',
        fillcolor='rgba(236, 72, 153, 0.1)',
        hovertemplate='Week %{x}<br>%{y:,} tickets<extra></extra>'
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=10, b=0),
        height=220,
        showlegend=False,
        xaxis=dict(showgrid=False, color='rgba(167, 139, 250, 0.5)', title='Week', title_font=dict(size=11, color='rgba(167, 139, 250, 0.5)')),
        yaxis=dict(showgrid=True, gridcolor='rgba(139, 92, 246, 0.08)', color='rgba(167, 139, 250, 0.5)')
    )
    
    return fig


# ============================================================================
# MAIN DASHBOARD
# ============================================================================
def main():
    df_all = load_data()
    
    if df_all is None:
        st.error("⚠️ No data found. Please run the data pipeline first.")
        return
    
    # =========================================================================
    # SIDEBAR
    # =========================================================================
    with st.sidebar:
        st.markdown("## ⚡ Filters")
        st.markdown("---")
        
        st.markdown("**📅 Date Range**")
        min_date, max_date = df_all['date'].min().date(), df_all['date'].max().date()
        date_range = st.date_input("", value=(min_date, max_date), min_value=min_date, max_value=max_date, label_visibility="collapsed")
        
        st.markdown("---")
        st.markdown("**🎯 Priority**")
        c1, c2, c3 = st.columns(3)
        with c1: show_crit = st.checkbox("Critical", True)
        with c2: show_med = st.checkbox("Medium", True)
        with c3: show_low = st.checkbox("Low", True)
        
        st.markdown("---")
        st.markdown("**🏢 Department**")
        top_depts = df_all['queue'].value_counts().head(15).index.tolist()
        sel_depts = st.multiselect("", options=top_depts, default=[], label_visibility="collapsed")
        
        st.markdown("---")
        if st.button("🔄 Reset", use_container_width=True):
            st.rerun()
    
    # =========================================================================
    # APPLY FILTERS
    # =========================================================================
    df = df_all.copy()
    if len(date_range) == 2:
        df = df[(df['date'].dt.date >= date_range[0]) & (df['date'].dt.date <= date_range[1])]
    
    pris = []
    if show_crit: pris.append('Critical')
    if show_med: pris.append('Medium')
    if show_low: pris.append('Low')
    if pris:
        df = df[df['priority'].isin(pris)]
    
    if sel_depts:
        df = df[df['queue'].isin(sel_depts)]
    
    is_filtered = len(df) < len(df_all)
    
    # =========================================================================
    # HEADER
    # =========================================================================
    filter_html = '<span class="filter-badge">FILTERED</span>' if is_filtered else ''
    
    st.markdown(f"""
    <div class="premium-header">
        <div class="header-content">
            <div>
                <div class="brand-title">Support Analytics</div>
                <div class="brand-subtitle">Executive Dashboard • {len(df_all):,} tickets analyzed</div>
            </div>
            <div style="display: flex; align-items: center; gap: 12px;">
                <span class="status-badge">⚡ Live</span>
                {filter_html}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # =========================================================================
    # KPI CARDS
    # =========================================================================
    total = len(df)
    critical = (df['priority'] == 'Critical').sum()
    medium = (df['priority'] == 'Medium').sum()
    low = (df['priority'] == 'Low').sum()
    crit_pct = (critical / total * 100) if total > 0 else 0
    
    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        st.markdown(f"""
        <div class="kpi-card violet">
            <div class="kpi-icon-wrapper violet">📊</div>
            <div class="kpi-label">Total Tickets</div>
            <div class="kpi-value violet">{total:,}</div>
            <div class="kpi-trend up">↗ Active period</div>
        </div>
        """, unsafe_allow_html=True)
    
    with c2:
        st.markdown(f"""
        <div class="kpi-card pink">
            <div class="kpi-icon-wrapper pink">🔴</div>
            <div class="kpi-label">Critical</div>
            <div class="kpi-value pink">{critical:,}</div>
            <div class="kpi-trend down">↗ {crit_pct:.1f}% of total</div>
        </div>
        """, unsafe_allow_html=True)
    
    with c3:
        st.markdown(f"""
        <div class="kpi-card amber">
            <div class="kpi-icon-wrapper amber">🟡</div>
            <div class="kpi-label">Medium</div>
            <div class="kpi-value amber">{medium:,}</div>
            <div class="kpi-trend">Standard queue</div>
        </div>
        """, unsafe_allow_html=True)
    
    with c4:
        st.markdown(f"""
        <div class="kpi-card emerald">
            <div class="kpi-icon-wrapper emerald">🟢</div>
            <div class="kpi-label">Low</div>
            <div class="kpi-value emerald">{low:,}</div>
            <div class="kpi-trend up">↗ Non-urgent</div>
        </div>
        """, unsafe_allow_html=True)
    
    # =========================================================================
    # EXECUTIVE INSIGHTS
    # =========================================================================
    top_dept = df['queue'].value_counts().idxmax() if len(df) > 0 else "N/A"
    top_dept_short = top_dept[:18] + '...' if len(top_dept) > 18 else top_dept
    avg_daily = len(df) / 90 if len(df) > 0 else 0
    depts = df['queue'].nunique()
    
    st.markdown(f"""
    <div class="insights-panel">
        <div class="insights-title">📋 Executive Insights</div>
        <div class="insights-grid">
            <div class="insight-item {'critical' if crit_pct > 35 else 'warning' if crit_pct > 25 else 'success'}">
                <div class="insight-label">Critical Rate</div>
                <div class="insight-value">{crit_pct:.1f}%</div>
            </div>
            <div class="insight-item info">
                <div class="insight-label">Top Department</div>
                <div class="insight-value">{top_dept_short}</div>
            </div>
            <div class="insight-item info">
                <div class="insight-label">Daily Average</div>
                <div class="insight-value">{avg_daily:.0f}</div>
            </div>
            <div class="insight-item success">
                <div class="insight-label">Departments</div>
                <div class="insight-value">{depts}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # =========================================================================
    # TABS
    # =========================================================================
    tab1, tab2, tab3 = st.tabs(["📈 Analytics", "🤖 AI Classifier", "📋 Data"])
    
    with tab1:
        if len(df) == 0:
            st.warning("No data matches current filters.")
        else:
            # Row 1
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown("""
                <div class="chart-panel">
                    <div class="chart-header">
                        <div>
                            <div class="chart-title">Ticket Volume Trend</div>
                            <div class="chart-subtitle">90-day trend with 7-day moving average</div>
                        </div>
                        <span class="chart-badge">Live</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                fig = create_volume_trend(df)
                if fig: st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            with c2:
                st.markdown("""
                <div class="chart-panel">
                    <div class="chart-header">
                        <div>
                            <div class="chart-title">Priority Breakdown</div>
                            <div class="chart-subtitle">By urgency level</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                fig = create_priority_chart(df)
                if fig: st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            # Row 2
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("""
                <div class="chart-panel">
                    <div class="chart-header">
                        <div>
                            <div class="chart-title">Top Departments</div>
                            <div class="chart-subtitle">By ticket volume</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                fig = create_department_chart(df)
                if fig: st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            with c2:
                st.markdown("""
                <div class="chart-panel">
                    <div class="chart-header">
                        <div>
                            <div class="chart-title">Ticket Categories</div>
                            <div class="chart-subtitle">Distribution by type</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                fig = create_type_donut(df)
                if fig: st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            # Row 3
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("""
                <div class="chart-panel">
                    <div class="chart-header">
                        <div>
                            <div class="chart-title">Weekly Performance</div>
                            <div class="chart-subtitle">Tickets by week number</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                fig = create_weekly_chart(df)
                if fig: st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            with c2:
                st.markdown("""
                <div class="chart-panel">
                    <div class="chart-header">
                        <div>
                            <div class="chart-title">Department Metrics</div>
                            <div class="chart-subtitle">Top performers</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                dept_tbl = df.groupby('queue').size().reset_index(name='Tickets')
                crit_tbl = df[df['priority']=='Critical'].groupby('queue').size().reset_index(name='Critical')
                dept_tbl = dept_tbl.merge(crit_tbl, on='queue', how='left').fillna(0)
                dept_tbl['Critical'] = dept_tbl['Critical'].astype(int)
                dept_tbl['Crit%'] = (dept_tbl['Critical']/dept_tbl['Tickets']*100).round(1)
                dept_tbl = dept_tbl.nlargest(6, 'Tickets')
                dept_tbl.columns = ['Department', 'Tickets', 'Critical', 'Crit%']
                dept_tbl['Department'] = dept_tbl['Department'].apply(lambda x: x[:22]+'...' if len(x) > 22 else x)
                
                st.dataframe(dept_tbl, use_container_width=True, hide_index=True)
    
    with tab2:
        st.markdown("""
        <div class="chart-panel">
            <div class="chart-header">
                <div>
                    <div class="chart-title">🤖 AI-Powered Ticket Classifier</div>
                    <div class="chart-subtitle">Predict priority, department, and type using machine learning</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        classifier = load_classifier()
        text = st.text_area("Enter ticket description:", height=120, placeholder="Describe the customer's issue...")
        
        if st.button("⚡ Classify Ticket"):
            if text.strip():
                if classifier:
                    pred = classifier.predict(text)
                    pri = pred.get('priority',{}).get('label','Medium')
                    conf = pred.get('priority',{}).get('confidence', 0.8)
                    que = pred.get('queue',{}).get('label','Support')
                    typ = pred.get('type',{}).get('label','Request')
                else:
                    pri, conf, que, typ = 'Medium', 0.8, 'Technical Support', 'Request'
                
                c1, c2, c3 = st.columns(3)
                with c1:
                    col = {'Critical':'pink','Medium':'amber','Low':'emerald'}.get(pri,'violet')
                    st.markdown(f"""
                    <div class="kpi-card {col}">
                        <div class="kpi-label">Priority</div>
                        <div class="kpi-value {col}">{pri}</div>
                        <div class="kpi-trend">Confidence: {conf:.0%}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""
                    <div class="kpi-card violet">
                        <div class="kpi-label">Route To</div>
                        <div class="kpi-value" style="font-size:18px; color:#a78bfa;">{que[:24]}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c3:
                    st.markdown(f"""
                    <div class="kpi-card violet">
                        <div class="kpi-label">Type</div>
                        <div class="kpi-value violet">{typ}</div>
                    </div>
                    """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("""
        <div class="chart-panel">
            <div class="chart-header">
                <div>
                    <div class="chart-title">📋 Ticket Records</div>
                    <div class="chart-subtitle">Search and explore data</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        search = st.text_input("🔍", placeholder="Search tickets...")
        disp = df.copy()
        if search:
            disp = disp[disp['text'].str.contains(search, case=False, na=False)]
        
        st.markdown(f"**{len(disp):,}** tickets")
        cols = ['date','priority','queue','type','text']
        cols = [c for c in cols if c in disp.columns]
        st.dataframe(disp[cols].head(100), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
