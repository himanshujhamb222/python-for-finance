"""AI Finance Workflows — Live Classroom Dashboard (LBSIM).

Run from the LBSIM repository root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_DASHBOARD_DIR = Path(__file__).resolve().parent
if str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

st.set_page_config(
    page_title="AI Finance Workflows — LBSIM",
    layout="wide",
)

# Projector-friendly typography
st.markdown(
    """
<style>
    html, body, [class*="css"] { font-size: 1.05rem; }
    .stApp { font-size: 1.08rem; }
    h1 { font-size: 2.05rem !important; }
    h2, h3 { font-size: 1.38rem !important; }
    p, li, label, .stMarkdown, .stCaption, .stText, .stAlert {
        font-size: 1.08rem !important;
        line-height: 1.55;
    }
    .stMetric label { font-size: 1.0rem !important; }
    .stMetric [data-testid="stMetricValue"] { font-size: 1.55rem !important; }
    .stTabs [data-baseweb="tab"] { font-size: 1.05rem !important; padding: 0.55rem 1.0rem; }
    .stButton button { font-size: 1.05rem !important; }
    .stSlider label { font-size: 1.05rem !important; }
</style>
""",
    unsafe_allow_html=True,
)

st.sidebar.title("AI Finance Lab")
st.sidebar.caption("LBSIM Workshop\nProduction AI Use Cases")

try:
    from pages_ai_reporting import render as render_ai

    render_ai()
except ModuleNotFoundError as exc:
    st.error(f"Missing package: `{exc.name}`.\nInstall demo requirements first.")
    st.code(
        "pip install -r requirements-demo.txt\nstreamlit run dashboard/app.py",
        language="bash",
    )
