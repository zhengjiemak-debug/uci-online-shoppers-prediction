import importlib
import textwrap
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.colors import ListedColormap
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = str(ROOT_DIR / "data" / "raw" / "online_shoppers_intention.csv")
PROCESSED_DIR = str(ROOT_DIR / "data" / "processed")
MODELS_DIR = str(ROOT_DIR / "models")

PRIMARY = "#1E7A5C"
PRIMARY_DARK = "#14543F"
INK = "#16302A"
MUTED = "#5E7269"
GRID = "#E3EAE6"
NEUTRAL_BAR = "#C9D6D0"
ORANGE = "#F08A24"
PURPLE = "#7B2D8E"
PERIWINKLE = "#7C83C8"
SKY = "#3B82C4"
CRIMSON_HIGHLIGHT = ORANGE
BOUNDARY_CMAP = ListedColormap(["#FBE3CC", "#CFE8DC"])
POINT_CMAP = ListedColormap(["#B7C4BD", PRIMARY])
MONTH_LIST = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_LIST = ["Returning_Visitor", "New_Visitor", "Other"]

PAGES = {
    "01 · Live Predictor": "predictor",
    "02 · Model Comparison": "compare",
    "03 · Hypothesis Testing": "hypothesis",
}

VIEW_MODULES = {
    "benchmarks": "benchmarks",
    "data_audit": "data_audit",
    "conversion_overview": "conversion_overview",
}

CSS_HTML = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html { font-size: 10px !important; }

    :root {
        --primary: #1E7A5C;
        --primary-dark: #14543F;
        --primary-soft: #E4F2EB;
        --ink: #16302A;
        --muted: #5E7269;
        --line: #DCE6E1;
        --orange: #F08A24;

        --fs-body: 1.65rem;
        --fs-caption: 1.5rem;
        --fs-label: 1.4rem;
        --fs-note: 1.75rem;
        --fs-note-title: 1.9rem;
        --fs-alert: 1.85rem;
        --fs-table: 1.5rem;
        --fs-table-head: 1.35rem;
        --fs-metric-label: 1.4rem;
        --fs-metric-delta: 1.35rem;
    }

    .stApp { background-color: #EFF3F1; color: var(--ink); }
    .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp button, .stApp input, .stApp textarea,
    .stApp div[data-testid="stMetricValue"], .stApp div[data-testid="stMetricLabel"] {
        font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    header[data-testid="stHeader"] { background: transparent; }

    .block-container {
        max-width: 1560px;
        padding: 4.2rem 2.5rem 4rem 2.5rem !important;
    }
    div[data-testid="stVerticalBlock"] { gap: 1.25rem; }

    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li { font-size: var(--fs-body); line-height: 1.7; }
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p { font-size: var(--fs-caption) !important; line-height: 1.6; color: var(--muted); }
    div[data-testid="stWidgetLabel"] p { font-size: var(--fs-label) !important; font-weight: 600 !important; color: var(--ink) !important; }
    div[data-testid="stRadio"] label p { font-size: var(--fs-label) !important; }

    section[data-testid="stSidebar"][aria-expanded="true"] { min-width: 390px; max-width: 390px; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1F7F60 0%, #14543F 100%) !important;
        border-right: none !important;
    }
    section[data-testid="stSidebar"] > div:first-child,
    section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] { background: transparent !important; }
    section[data-testid="stSidebar"] p { color: #EAF4EF; font-size: 1.45rem; }
    section[data-testid="stSidebar"] [data-testid="CaptionContainer"] { color: #BFE3D3; }
    div[data-testid="stSidebarCollapseButton"] *,
    button[data-testid="stExpandSidebarButton"] * { color: #FFFFFF !important; }

    .brand { display: flex; align-items: center; gap: 14px; margin: 6px 0 6px 0; }
    .brand-mark {
        width: 54px; height: 54px; border-radius: 14px; background: #FFFFFF; color: var(--primary);
        display: flex; align-items: center; justify-content: center; font-weight: 900; font-size: 1.65rem;
        flex-shrink: 0;
    }
    .brand-name { font-size: 1.75rem; font-weight: 800; color: #FFFFFF; line-height: 1.2; }
    .brand-sub { font-size: 1.22rem; color: #BFE3D3; margin-top: 3px; }
    .menu-label { font-size: 1.1rem; font-weight: 800; letter-spacing: 0.16em; color: #9FD2BC; margin: 28px 0 12px 4px; }

    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 12px; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        width: 100%;
        border-radius: 14px;
        padding: 16px 20px !important;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-left: 4px solid transparent;
        cursor: pointer;
        transition: all 0.2s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.20);
        border-color: rgba(255, 255, 255, 0.38);
        border-left: 4px solid #F08A24;
        transform: translateX(3px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.14);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 1.45rem !important;
        font-weight: 600 !important;
        color: #FFFFFF !important;
        letter-spacing: 0.01em;
        white-space: nowrap;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: #FFFFFF;
        border-color: #FFFFFF;
        border-left: 5px solid #F08A24;
        box-shadow: 0 10px 22px rgba(0, 0, 0, 0.22);
        transform: translateX(2px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: var(--primary-dark) !important;
        font-weight: 800 !important;
    }

    .hero-banner {
        position: relative; overflow: hidden;
        background: linear-gradient(120deg, #1E7A5C 0%, #14543F 100%);
        border-radius: 22px; padding: 30px 38px; margin-bottom: 22px;
        box-shadow: 0 12px 30px rgba(20, 84, 63, 0.22);
    }
    .hero-banner::before {
        content: ""; position: absolute; right: -60px; top: -90px; width: 280px; height: 280px;
        border-radius: 50%; background: rgba(255,255,255,0.08);
    }
    .hero-banner::after {
        content: ""; position: absolute; right: 150px; bottom: -120px; width: 210px; height: 210px;
        border-radius: 50%; background: rgba(240,138,36,0.25);
    }
    .hero-banner > div { position: relative; z-index: 1; }
    .hero-eyebrow { font-size: 1.1rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: #BFE3D3; margin-bottom: 10px; }
    .hero-banner .hero-title { font-size: 2.5rem !important; font-weight: 800 !important; color: #FFFFFF !important; line-height: 1.2 !important; margin: 0 !important; }
    .hero-banner .hero-sub { font-size: 1.55rem !important; color: #D6EBE2 !important; margin: 12px 0 0 0 !important; max-width: 1100px; line-height: 1.55; }

    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-bottom: 6px; }
    .kpi-card {
        background: #FFFFFF; border: 1px solid var(--line); border-top: 4px solid var(--accent, var(--primary));
        border-radius: 18px; padding: 18px 24px 18px 24px; box-shadow: 0 2px 12px rgba(22,48,42,0.05);
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }
    .kpi-card.accent-primary { --accent: #1E7A5C; }
    .kpi-card.accent-orange { --accent: #F08A24; }
    .kpi-card.accent-purple { --accent: #7B2D8E; }
    .kpi-card.accent-periwinkle { --accent: #7C83C8; }
    .kpi-card.active-kpi {
        background: linear-gradient(180deg, #FFFFFF 0%, #F3FAF6 100%);
        box-shadow: 0 8px 22px rgba(30,122,92,0.14);
        transform: translateY(-2px);
    }
    .kpi-label { font-size: 1.4rem; font-weight: 600; color: var(--muted); }
    .kpi-value { font-size: 2.7rem; font-weight: 800; color: var(--primary-dark); line-height: 1.15; margin: 8px 0 4px 0; }
    .kpi-sub { font-size: 1.3rem; color: var(--muted); line-height: 1.4; }
    @media (max-width: 1100px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }

    a.kpi-card { display: block; position: relative; text-decoration: none !important; color: inherit !important; cursor: pointer; }
    a.kpi-card:hover {
        transform: translateY(-3px); box-shadow: 0 12px 26px rgba(30,122,92,0.18);
        border-color: var(--accent, var(--primary));
    }
    a.kpi-card::after {
        content: "↗"; position: absolute; top: 14px; right: 18px; font-size: 1.3rem; font-weight: 800;
        color: var(--muted); transition: color 0.18s ease, transform 0.18s ease;
    }
    a.kpi-card[href*="jump="]::after { content: "↓"; }
    a.kpi-card:hover::after { color: var(--accent, var(--primary)); transform: translate(2px, -2px); }
    a.kpi-card[href*="jump="]:hover::after { transform: translateY(3px); }
    .kpi-cta { margin-top: 10px; font-size: 1.28rem; font-weight: 700; color: var(--accent, var(--primary)); }
    .kpi-hint { font-size: 1.35rem; color: var(--muted); margin: 6px 0 4px 4px; }

    .audit-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
    .audit-box {
        background: #F7FAF8; border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px;
    }
    .audit-box b { display: block; font-size: 1.5rem; font-weight: 800; color: var(--primary-dark); }
    .audit-box span { font-size: 1.15rem; color: var(--muted); font-weight: 600; }

    .block-container div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 18px !important;
        padding: 18px 22px 24px 22px !important;
        box-shadow: 0 2px 12px rgba(22,48,42,0.05);
    }

    h2.sec-title {
        font-size: 2.1rem !important; font-weight: 800 !important; color: var(--ink) !important;
        letter-spacing: -0.01em; margin: 0 0 14px 0 !important; padding: 0 !important; line-height: 1.25 !important;
    }
    h3.chart-title {
        font-size: 1.7rem !important; font-weight: 700 !important; color: var(--ink) !important;
        margin: 40px 0 14px 0 !important; padding: 0 0 0 14px !important; line-height: 1.3 !important;
        border-left: 5px solid var(--primary);
    }
    .group-title {
        font-size: 1.15rem; font-weight: 800; color: var(--primary); text-transform: uppercase;
        letter-spacing: 0.1em; margin: 26px 0 12px 0; padding-bottom: 8px; border-bottom: 1px solid var(--line);
    }
    .field-label { font-size: 1.3rem; font-weight: 600; color: var(--ink); margin: 12px 0 6px 0; }

    .eda-note {
        background: linear-gradient(135deg, #F6FAF8 0%, #EDF6F1 100%);
        border: 1px solid #D3E4DC;
        border-left: 6px solid var(--primary);
        border-radius: 14px;
        padding: 24px 30px;
        margin-top: 14px;
        margin-bottom: 6px;
    }
    .eda-note-title {
        font-size: var(--fs-note-title);
        font-weight: 800;
        color: var(--primary-dark);
        margin-bottom: 14px;
        letter-spacing: -0.01em;
    }
    .eda-note ul { margin: 0; padding-left: 1.5rem; }
    .eda-note li {
        font-size: var(--fs-note) !important;
        line-height: 1.75 !important;
        color: var(--ink) !important;
        margin-bottom: 12px;
    }
    .eda-note li:last-child { margin-bottom: 0; }
    .eda-note p {
        margin: 0;
        font-size: var(--fs-note) !important;
        line-height: 1.75 !important;
        color: var(--ink) !important;
    }
    .eda-note code {
        background-color: #DCECE4 !important;
        color: #114735 !important;
        padding: 2px 8px !important;
        border-radius: 6px !important;
        font-size: 0.85em !important;
        font-weight: 600 !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background-color: #F5F8F6 !important; border: 1px solid #D5E0DA !important;
        border-radius: 12px !important; min-height: 60px !important; color: var(--ink) !important;
        font-size: 1.65rem !important; font-weight: 700 !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    span[data-baseweb="tag"] span {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        line-height: 1.4 !important;
    }
    .stApp div[data-testid="stNumberInput"] input,
    .stApp div[data-baseweb="input"] input {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="popover"] ul[data-baseweb="menu"] li,
    div[data-baseweb="popover"] ul[data-baseweb="menu"] li div,
    div[data-baseweb="popover"] ul[data-baseweb="menu"] li span,
    ul[data-baseweb="menu"] li,
    ul[data-baseweb="menu"] li div,
    ul[data-baseweb="menu"] li span,
    div[role="listbox"] [role="option"] {
        font-size: 1.6rem !important;
        padding: 12px 16px !important;
        line-height: 1.45 !important;
    }
    div[data-baseweb="input"]:focus-within > div,
    div[data-baseweb="select"]:focus-within > div {
        border-color: var(--primary) !important; box-shadow: 0 0 0 3px rgba(30,122,92,0.15);
    }
    div[data-testid="stSlider"] div[role="slider"] {
        background-color: var(--primary) !important; box-shadow: 0 0 0 4px rgba(30,122,92,0.18) !important;
    }
    div[data-testid="stSliderThumbValue"] { color: var(--primary-dark) !important; font-size: 1.35rem !important; font-weight: 700; }
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] div[role="radiogroup"] label div,
    div[data-testid="stCheckbox"] label p {
        font-size: 1.5rem !important;
        font-weight: 600 !important;
        line-height: 1.5 !important;
    }

    /* ---------- Tabs ---------- */
    div[data-baseweb="tab-list"] { gap: 8px; }
    button[data-baseweb="tab"] { padding: 12px 20px !important; height: auto !important; }
    button[data-baseweb="tab"] p { font-size: 1.45rem !important; font-weight: 700 !important; color: var(--muted); }
    button[data-baseweb="tab"][aria-selected="true"] p { color: var(--primary) !important; }
    div[data-baseweb="tab-highlight"] { background-color: var(--primary) !important; height: 3px !important; }
    div[data-baseweb="tab-border"] { background-color: var(--line) !important; }

    /* ---------- Alert / Table ---------- */
    div[data-testid="stAlert"] { border-radius: 14px !important; border: none !important; padding: 10px 14px; }
    div[data-testid="stAlert"] p, div[data-testid="stAlert"] li { font-size: var(--fs-alert) !important; line-height: 1.7; }

    div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }

    /* ---------- st.metric ---------- */
    div[data-testid="stMetric"] { padding: 4px 6px; }
    div[data-testid="stMetricLabel"] p { font-size: var(--fs-metric-label) !important; font-weight: 600 !important; color: var(--muted) !important; }
    div[data-testid="stMetricValue"] { font-size: 2.5rem !important; font-weight: 800 !important; color: var(--primary-dark) !important; }
    div[data-testid="stMetricDelta"], div[data-testid="stMetricDelta"] div { font-size: var(--fs-metric-delta) !important; }

    div[data-testid="stButton"] button p { font-size: 1.3rem; }

    .pred-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F2F8F5 100%);
        border: 1px solid var(--line); border-left: 6px solid var(--card-accent, var(--primary));
        border-radius: 16px; padding: 20px 26px; margin-bottom: 12px;
    }
    .pred-label { font-size: 1.15rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 10px; line-height: 1.5; }
    .pred-row { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
    .pred-prob { font-size: 3.8rem; font-weight: 800; color: var(--ink); line-height: 1; }
    .badge-true {
        display: inline-block; background-color: #DCFCE7; color: #047857; border: 1.5px solid #34D399;
        font-size: 1.4rem; font-weight: 800; padding: 6px 16px; border-radius: 10px;
    }
    .badge-false {
        display: inline-block; background-color: #FEE2E2; color: #B91C1C; border: 1.5px solid #F87171;
        font-size: 1.4rem; font-weight: 800; padding: 6px 16px; border-radius: 10px;
    }
    div[data-testid="stProgress"] > div > div > div > div { background-color: var(--primary) !important; }
    .table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; background: #FFFFFF; }
    table.data-table { width: 100%; border-collapse: collapse; font-size: var(--fs-table); }
    table.data-table thead th {
        background: var(--primary-soft); color: var(--primary-dark); font-weight: 800; font-size: var(--fs-table-head);
        text-align: left; padding: 14px 16px; border-bottom: 2px solid #BFDACE; white-space: nowrap;
    }
    table.data-table tbody td { padding: 13px 16px; border-bottom: 1px solid #EDF2EF; color: var(--ink); line-height: 1.45; }
    table.data-table tbody tr:nth-child(even) td { background: #F7FAF8; }
    table.data-table tbody tr:hover td { background: #EAF4EE; }
    table.data-table tbody tr:last-child td { border-bottom: none; }
    table.data-table td:first-child { font-weight: 700; }
    table.data-table th.num, table.data-table td.num { text-align: right; font-variant-numeric: tabular-nums; }
    table.data-table td.best { color: var(--primary-dark); font-weight: 800; }
    table.data-table td.pass { color: #047857; font-weight: 800; background: #E3F5EC !important; }
    table.data-table td.warn { color: #B45309; font-weight: 800; background: #FFF4E0 !important; }

    :root {
        --space-xs: 0.5rem;
        --space-sm: 0.875rem;
        --space-md: 1.5rem;
        --space-lg: 2.25rem;
        --space-xl: 3.25rem;
        --lh-body: 1.9;
        --lh-note: 2.0;
        --lh-tight: 1.35;
        --ctl-h: 68px;
        --card-pad-y: 30px;
        --card-pad-x: 36px;
    }

    .block-container { padding: 4.2rem 3.25rem 6rem 3.25rem !important; }
    div[data-testid="stVerticalBlock"] { gap: var(--space-md); }
    div[data-testid="stHorizontalBlock"] { row-gap: var(--space-md); }

    .block-container div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: var(--card-pad-y) var(--card-pad-x) calc(var(--card-pad-y) + 6px) var(--card-pad-x) !important;
        border-radius: 20px !important;
    }

    .block-container div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        border-radius: 0 !important;
    }

    h2.sec-title { margin: 0 0 var(--space-md) 0 !important; line-height: 1.3 !important; }
    h3.chart-title { margin: 3.5rem 0 1.4rem 0 !important; line-height: 1.4 !important; }
    .group-title { margin: 2.25rem 0 1.1rem 0; padding-bottom: 12px; line-height: 1.5; }
    .field-label { margin: 1.1rem 0 0.65rem 0; line-height: 1.5; }
    .menu-label { margin: 2.25rem 0 1.1rem 4px; }

    .hero-banner { padding: 36px 46px !important; margin-bottom: var(--space-lg) !important; }
    .hero-eyebrow { margin-bottom: 14px; }
    .hero-banner .hero-sub { line-height: 1.8 !important; margin-top: 18px !important; }

    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li { line-height: var(--lh-body); }
    div[data-testid="stMarkdownContainer"] p { margin-bottom: 1rem; }
    div[data-testid="stMarkdownContainer"] ul,
    div[data-testid="stMarkdownContainer"] ol { margin: 0.5rem 0 1.1rem 0; padding-left: 1.9rem; }
    div[data-testid="stMarkdownContainer"] li { margin-bottom: 0.55rem; }
    div[data-testid="stMarkdownContainer"] li:last-child { margin-bottom: 0; }
    div[data-testid="stCaptionContainer"],
    div[data-testid="stCaptionContainer"] p { line-height: 1.85 !important; }
    div[data-testid="stCaptionContainer"] { margin-top: 0.6rem; }

    div[data-testid="stMarkdownContainer"] div[style*="line-height:1.55"],
    div[data-testid="stMarkdownContainer"] div[style*="line-height: 1.55"],
    div[data-testid="stMarkdownContainer"] div[style*="line-height:1.6"],
    div[data-testid="stMarkdownContainer"] div[style*="line-height:1.65"],
    div[data-testid="stMarkdownContainer"] ul[style*="line-height"] { line-height: var(--lh-body) !important; }
    div[data-testid="stMarkdownContainer"] ul[style*="line-height"] li { margin-bottom: 0.7rem !important; }
    div[data-testid="stMarkdownContainer"] ul[style*="line-height"] li:last-child { margin-bottom: 0 !important; }

    .eda-note {
        padding: 32px 38px;
        margin-top: var(--space-md);
        margin-bottom: var(--space-xs);
    }
    .eda-note-title { margin-bottom: 20px; line-height: 1.4; }
    .eda-note li { line-height: var(--lh-note) !important; margin-bottom: 18px; }
    .eda-note li:last-child { margin-bottom: 0; }
    .eda-note p { line-height: var(--lh-note) !important; margin-bottom: 14px; }
    .eda-note p:last-child { margin-bottom: 0; }
    .eda-note ul { padding-left: 1.75rem; }

    div[data-testid="stAlert"] { padding: 6px 8px !important; }
    div[data-testid="stAlert"] [data-testid="stAlertContainer"] { padding: 1.15rem 1.5rem !important; }
    div[data-testid="stAlert"] p, div[data-testid="stAlert"] li { line-height: 1.9 !important; margin-bottom: 0.4rem; }
    div[data-testid="stAlert"] p:last-child { margin-bottom: 0; }

    /* ---- Expander ---- */
    div[data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid var(--line) !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 10px rgba(22,48,42,0.04);
        overflow: hidden;
    }
    div[data-testid="stExpander"] details > summary {
        background-color: #FAFBFB !important;
        border-bottom: 1px solid var(--line) !important;
        padding: 20px 28px !important;
        flex-direction: row-reverse !important;
        justify-content: flex-end !important;
        gap: 10px !important;
    }
    div[data-testid="stExpander"] details:not([open]) > summary {
        border-bottom: none !important;
    }
    div[data-testid="stExpander"] summary p {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: var(--ink) !important;
    }
    div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
        padding: 22px 28px 28px 28px !important;
        background: #FFFFFF !important;
    }
    div[data-testid="stMarkdownContainer"] code {
        background-color: #F2F4F3 !important;
        color: var(--ink) !important;
        padding: 2px 7px !important;
        border-radius: 5px !important;
        font-size: 0.85em !important;
    }

    div[data-testid="stWidgetLabel"] { margin-bottom: 0.65rem; }
    div[data-testid="stWidgetLabel"] p { font-size: 1.55rem !important; line-height: 1.5 !important; }
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        min-height: var(--ctl-h) !important;
        padding-left: 8px !important;
        font-size: 1.75rem !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    span[data-baseweb="tag"] span { font-size: 1.75rem !important; }
    .stApp div[data-testid="stNumberInput"] input,
    .stApp div[data-baseweb="input"] input { font-size: 1.75rem !important; }
    div[data-testid="stNumberInput"] button { min-width: 52px; }
    div[data-baseweb="popover"] ul[data-baseweb="menu"] li,
    div[data-baseweb="popover"] ul[data-baseweb="menu"] li div,
    div[data-baseweb="popover"] ul[data-baseweb="menu"] li span,
    ul[data-baseweb="menu"] li,
    ul[data-baseweb="menu"] li div,
    ul[data-baseweb="menu"] li span,
    div[role="listbox"] [role="option"] {
        font-size: 1.7rem !important;
        padding: 16px 20px !important;
        line-height: 1.5 !important;
    }

    .block-container div[data-testid="stRadio"] div[role="radiogroup"] { gap: 14px 18px; padding: 6px 0 10px 0; }
    .block-container div[data-testid="stRadio"] div[role="radiogroup"] label {
        padding: 14px 26px !important;
        min-height: 62px;
        align-items: center;
        background: #F7FAF8;
        border: 1.5px solid var(--line);
        border-radius: 14px;
        cursor: pointer;
        transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .block-container div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background: #EAF4EE; border-color: var(--primary);
    }
    .block-container div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background: var(--primary-soft); border-color: var(--primary);
        box-shadow: 0 0 0 3px rgba(30,122,92,0.12);
    }
    .block-container div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
        transform: scale(1.3); margin-right: 14px;
    }
    .block-container div[data-testid="stRadio"] label p { font-size: 1.6rem !important; line-height: 1.4 !important; margin: 0; }

    /* ---- Checkbox ---- */
    div[data-testid="stCheckbox"] { padding: 10px 0; }
    div[data-testid="stCheckbox"] label { gap: 16px; align-items: center; }
    div[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > span:first-of-type {
        transform: scale(1.4); transform-origin: left center; margin-right: 12px;
    }
    div[data-testid="stCheckbox"] label p { font-size: 1.6rem !important; line-height: 1.5 !important; }

    div[data-testid="stSlider"] { padding: 14px 12px 22px 12px; }
    div[data-testid="stSlider"] div[role="slider"] { box-shadow: 0 0 0 7px rgba(30,122,92,0.20) !important; }
    div[data-testid="stSliderThumbValue"] { font-size: 1.5rem !important; }
    div[data-testid="stSliderTickBarMin"], div[data-testid="stSliderTickBarMax"] { font-size: 1.3rem !important; }

    /* ---- Tabs ---------- */
    div[data-baseweb="tab-list"] { gap: 14px; margin-bottom: var(--space-md); }
    button[data-baseweb="tab"] { padding: 16px 30px !important; }
    button[data-baseweb="tab"] p { font-size: 1.65rem !important; }

    div[data-testid="stButton"] button {
        min-height: 62px; padding: 12px 30px; border-radius: 14px;
    }
    div[data-testid="stButton"] button p { font-size: 1.5rem !important; font-weight: 700; line-height: 1.4; }

    /* ---- Metric ---- */
    div[data-testid="stMetric"] { padding: 12px 10px 16px 10px; }
    div[data-testid="stMetricDelta"] { margin-top: 4px; }

    .kpi-grid { gap: 26px; margin-bottom: var(--space-sm); }
    .kpi-card { padding: 26px 30px; }
    .kpi-value { margin: 12px 0 8px 0; }
    .kpi-sub { line-height: 1.65; }
    .kpi-cta { margin-top: 16px; }
    .kpi-hint { margin: 10px 0 8px 4px; line-height: 1.6; }
    .audit-grid { gap: 18px; margin-bottom: 20px; }
    .audit-box { padding: 16px 18px; }
    .pred-card { padding: 28px 34px; margin-bottom: 22px; }
    .pred-label { margin-bottom: 14px; }
    .pred-row { gap: 22px; }

    .table-wrap { margin-bottom: 0.75rem; }
    table.data-table thead th { padding: 18px 22px; }
    table.data-table tbody td { padding: 17px 22px; line-height: 1.65; }

    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 16px; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label { padding: 20px 24px !important; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 1.5rem !important; }
    .brand { margin: 10px 0 14px 0; }

    @media (max-width: 1100px) {
        .block-container { padding: 3.5rem 1.5rem 4rem 1.5rem !important; }
        :root { --card-pad-x: 24px; --card-pad-y: 24px; }
    }
</style>
"""


def inject_css():
    st.markdown(CSS_HTML, unsafe_allow_html=True)


def apply_plot_style():
    sns.set_theme(style="white")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 180,
        "text.color": INK,
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 18,
        "axes.labelsize": 15,
        "axes.labelcolor": INK,
        "axes.labelpad": 10,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
        "axes.edgecolor": "#CBD8D1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "legend.fontsize": 13.5,
        "legend.frameon": False,
        "legend.labelspacing": 0.6,
    })


def legend_below(ax, ncol=2, offset=-0.2):
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, offset), ncol=ncol,
        frameon=False, columnspacing=2.0, handlelength=1.8,
    )
    ax._legend_below_args = (ncol, offset)


def _overlap_px(a, b) -> float:
    x0, x1 = max(a.x0, b.x0), min(a.x1, b.x1)
    y0, y1 = max(a.y0, b.y0), min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0) / max(min(a.width * a.height, b.width * b.height), 1.0)


def _visible_ticklabels(ax, axis: str):
    if axis == "x":
        ticks, lim, labels = ax.get_xticks(), ax.get_xlim(), ax.get_xticklabels()
    else:
        ticks, lim, labels = ax.get_yticks(), ax.get_ylim(), ax.get_yticklabels()
    lo, hi = min(lim), max(lim)
    return [
        t for tick, t in zip(ticks, labels)
        if lo - 1e-9 <= tick <= hi + 1e-9 and t.get_visible() and t.get_text().strip()
    ]


def _wrap_middle(text: str) -> str:
    if "\n" in text or " " not in text:
        return text
    mid = len(text) / 2
    cut = min((i for i, ch in enumerate(text) if ch == " "), key=lambda i: abs(i - mid))
    return text[:cut] + "\n" + text[cut + 1:]


def _declutter(fig, max_rounds: int = 8):
    for _ in range(max_rounds):
        changed = False
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        for ax in fig.axes:
            ax_w = ax.get_window_extent(renderer).width

            for t in (ax._left_title, ax.title):
                if t.get_text().strip() and t.get_window_extent(renderer).width > ax_w * 1.02:
                    flat = t.get_text().replace("\n", " ")
                    n_lines = t.get_text().count("\n") + 1
                    if n_lines == 1:
                        t.set_text(textwrap.fill(flat, width=max(8, -(-len(flat) // 2) + 2)))
                    elif t.get_fontsize() > 14.5:
                        t.set_fontsize(max(14.5, t.get_fontsize() * 0.93))
                    elif n_lines == 2:
                        t.set_text(textwrap.fill(flat, width=max(8, -(-len(flat) // 3) + 2)))
                    else:
                        continue
                    changed = True

            yl = ax.yaxis.label
            if yl.get_text().strip() and yl.get_window_extent(renderer).height > ax.get_window_extent(renderer).height * 1.0:
                flat = yl.get_text().replace("\n", " ")
                if yl.get_text().count("\n") == 0:
                    yl.set_text(textwrap.fill(flat, width=max(8, -(-len(flat) // 2) + 2)))
                    changed = True
                elif yl.get_fontsize() > 11.5:
                    yl.set_fontsize(max(11.5, yl.get_fontsize() * 0.93))
                    changed = True

            xt = _visible_ticklabels(ax, "x")
            boxes = [t.get_window_extent(renderer) for t in xt]
            if any(_overlap_px(boxes[i], boxes[j]) > 0.02 for i in range(len(boxes)) for j in range(i + 1, len(boxes))):
                if any((" " in t.get_text()) and ("\n" not in t.get_text()) for t in xt):
                    for t in xt:
                        t.set_text(_wrap_middle(t.get_text()))
                    ax.set_xticklabels([t.get_text() for t in ax.get_xticklabels()])
                elif not getattr(ax, "_declutter_rotated", False):
                    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", rotation_mode="anchor")
                    ax._declutter_rotated = True
                else:
                    continue
                changed = True

            texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
            tb = [t.get_window_extent(renderer) for t in texts]
            for i in range(len(texts)):
                for j in range(i + 1, len(texts)):
                    if _overlap_px(tb[i], tb[j]) > 0.02:
                        for t in (texts[i], texts[j]):
                            if t.get_fontsize() > 10:
                                t.set_fontsize(max(10.0, t.get_fontsize() * 0.9))
                                changed = True

            args = getattr(ax, "_legend_below_args", None)
            leg = ax.get_legend()
            if args and leg is not None:
                guards = _visible_ticklabels(ax, "x") + ([ax.xaxis.label] if ax.xaxis.label.get_text().strip() else [])
                lowest = min((g.get_window_extent(renderer).y0 for g in guards), default=None)
                top = leg.get_window_extent(renderer).y1
                if lowest is not None and top > lowest - 8:
                    ncol, offset = args
                    shift = (top - (lowest - 14)) / max(ax.get_window_extent(renderer).height, 1.0)
                    legend_below(ax, ncol=ncol, offset=offset - shift)
                    changed = True

        if not changed:
            break
        try:
            fig.tight_layout(pad=1.4, w_pad=4.0, h_pad=2.5)
        except Exception:
            pass


def render_fig(fig):
    try:
        fig.tight_layout(pad=1.4, w_pad=4.0, h_pad=2.5)
        _declutter(fig)
    except Exception:
        pass
    with st.container(border=True):
        st.pyplot(fig)
    plt.close(fig)


def render_table(
    df,
    fmt=None,
    right_cols=None,
    best_cols=None,
    targets=None,
    status_cols=None,
):
    import html as _html

    fmt = fmt or {}
    targets = targets or {}
    status_cols = set(status_cols or [])
    numeric = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    right = set(right_cols or []) | numeric
    best_val = {c: df[c].max() for c in (best_cols or []) if c in df.columns}

    head = "".join(
        f'<th class="{"num" if c in right else ""}">{_html.escape(str(c))}</th>' for c in df.columns
    )
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            txt = fmt[c].format(v) if c in fmt else str(v)
            cls = ["num"] if c in right else []
            if c in best_val and v == best_val[c]:
                cls.append("best")
            if c in targets and pd.notna(v) and v >= targets[c]:
                cls.append("pass")
            if c in status_cols:
                if str(v).startswith("PASS"):
                    cls.append("pass")
                elif str(v).startswith("REVIEW"):
                    cls.append("warn")
            cells.append(f'<td class="{" ".join(cls)}">{_html.escape(txt)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")

    st.markdown(
        '<div class="table-wrap"><table class="data-table"><thead><tr>' + head + "</tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>",
        unsafe_allow_html=True,
    )


def derive_policy_thresholds(probs: np.ndarray, y_arr: np.ndarray) -> dict:
    y_arr = np.asarray(y_arr)

    grid = np.linspace(0.15, 0.75, 601)
    best_f1, t_low = -1.0, 0.40
    for t in grid:
        preds = probs >= t
        tp = int((preds & (y_arr == 1)).sum())
        fp = int((preds & (y_arr == 0)).sum())
        fn = int((~preds & (y_arr == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            t_low = float(t)

    t_high = max(0.65, t_low + 0.15)
    rule_met = False
    for t in np.linspace(t_low + 0.05, 0.92, 175):
        mask = probs >= t
        if mask.sum() >= 30 and y_arr[mask].mean() >= 0.75:
            t_high = float(t)
            rule_met = True
            break
    t_high = max(t_high, t_low + 0.15)

    low_mask = probs < t_low
    mid_mask = (probs >= t_low) & (probs < t_high)
    high_mask = probs >= t_high

    return {
        "t_low": round(t_low, 3),
        "t_high": round(t_high, 3),
        "oof_best_f1": float(best_f1),
        "t_high_rule_met": rule_met,
        "low_conv": float(y_arr[low_mask].mean() * 100) if low_mask.any() else 0.0,
        "low_share": float(low_mask.mean() * 100),
        "mid_conv": float(y_arr[mid_mask].mean() * 100) if mid_mask.any() else 0.0,
        "mid_share": float(mid_mask.mean() * 100),
        "high_conv": float(y_arr[high_mask].mean() * 100) if high_mask.any() else 0.0,
        "high_share": float(high_mask.mean() * 100),
    }


def compute_oof_policy_thresholds(estimator, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        clone(estimator), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    result = derive_policy_thresholds(oof_probs, y_train.to_numpy())
    result["oof_probs"] = oof_probs
    return result


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_joblib_load(path: str):
    real = Path(path).resolve()
    if Path(MODELS_DIR).resolve() not in real.parents:
        raise ValueError(f"Refusing to load model outside models/: {real}")
    manifest = Path(MODELS_DIR) / "model_hashes.json"
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8")).get(real.name)
        if expected is not None and expected.lower() != _sha256(str(real)):
            raise ValueError(f"Checksum mismatch for {real.name}; refusing to load.")
    return joblib.load(real)


def compute_plugin_oof_policy(clf, X_train: pd.DataFrame, y_train: pd.Series, model_path: str) -> dict:
    mtime = round(os.path.getmtime(model_path), 2)
    cache_path = model_path + ".policy.joblib"
    sig = (len(X_train), X_train.shape[1], int(y_train.sum()), mtime)
    if os.path.isfile(cache_path):
        try:
            bundle = joblib.load(cache_path)
            if bundle.get("sig") == sig:
                return bundle["data"]
        except Exception:
            pass

    base_est = getattr(clf, "estimator_", getattr(clf, "estimator", clf))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(base_est), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    y_arr = y_train.to_numpy()
    pol = derive_policy_thresholds(oof, y_arr)

    custom_t = getattr(clf, "best_threshold_", None)
    if custom_t is not None and np.isfinite(custom_t):
        t_low = round(float(custom_t), 4)
        t_high, rule_met = round(t_low + 0.15, 4), False
        for t in np.linspace(round(t_low + 0.15, 4), 0.95, 161):
            m = oof >= t
            if m.sum() >= 30 and y_arr[m].mean() >= 0.75:
                t_high, rule_met = round(float(t), 4), True
                break
        pred = oof >= t_low
        tp = int((pred & (y_arr == 1)).sum()); fp = int((pred & (y_arr == 0)).sum()); fn = int((~pred & (y_arr == 1)).sum())
        low_m, mid_m, high_m = oof < t_low, (oof >= t_low) & (oof < t_high), oof >= t_high
        pol.update({
            "t_low": t_low, "t_high": t_high, "t_high_rule_met": rule_met,
            "oof_best_f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
            "low_share": float(low_m.mean() * 100), "mid_share": float(mid_m.mean() * 100), "high_share": float(high_m.mean() * 100),
            "low_conv": float(y_arr[low_m].mean() * 100) if low_m.any() else 0.0,
            "mid_conv": float(y_arr[mid_m].mean() * 100) if mid_m.any() else 0.0,
            "high_conv": float(y_arr[high_m].mean() * 100) if high_m.any() else 0.0,
        })
    pol["oof_probs"] = oof
    try:
        joblib.dump({"sig": sig, "data": pol}, cache_path, compress=3)
    except Exception:
        pass
    return pol


@st.cache_resource
def load_all_assets():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze().astype(int)
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze().astype(int)
    feature_cols = X_train.columns.tolist()

    raw_uncleaned = pd.read_csv(RAW_DATA_PATH)
    raw_total_rows = len(raw_uncleaned)
    raw_dup_rows = int(raw_uncleaned.duplicated().sum())
    raw_missing_vals = int(raw_uncleaned.isna().sum().sum())

    raw_df = raw_uncleaned.drop_duplicates().reset_index(drop=True)
    raw_df["Month"] = raw_df["Month"].astype(str).str.strip()
    raw_df["VisitorType"] = raw_df["VisitorType"].astype(str).str.strip()
    raw_df["Weekend_Int"] = raw_df["Weekend"].astype(int)
    raw_df["Revenue_Int"] = raw_df["Revenue"].astype(int)
    raw_df["Outcome"] = raw_df["Revenue"].map({False: "No Purchase (0)", True: "Purchase (1)"})
    raw_df["Log_PageValues"] = np.log1p(raw_df["PageValues"])
    raw_df["Log_Product_Duration"] = np.log1p(raw_df["ProductRelated_Duration"])
    raw_df["SpecialDay_Group"] = np.where(
        raw_df["SpecialDay"] > 0, "Near Special Day (>0)", "Normal Day (=0)"
    )
    raw_df["Weekend_Group"] = np.where(
        raw_df["Weekend"], "Weekend (True)", "Weekday (False)"
    )

    cat_cols = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
    raw_for_split = raw_df[
        [
            "Administrative", "Administrative_Duration", "Informational",
            "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
            "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Month",
            "OperatingSystems", "Browser", "Region", "TrafficType",
            "VisitorType", "Weekend", "Revenue",
        ]
    ].copy()
    raw_for_split["Weekend"] = raw_for_split["Weekend"].astype(int)
    for c in cat_cols:
        raw_for_split[c] = raw_for_split[c].astype(str)

    X_raw = raw_for_split.drop(columns=["Revenue"])
    y_raw = raw_for_split["Revenue"].astype(int)
    X_train_raw, _, y_train_raw, _ = train_test_split(
        X_raw, y_raw, test_size=0.20, stratify=y_raw, random_state=42
    )

    skewed_cols = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues",
    ]
    scaler_stats = {}
    for col in skewed_cols:
        log_vals = np.log1p(X_train_raw[col])
        med = log_vals.median()
        q75, q25 = np.percentile(log_vals, [75, 25])
        iqr = q75 - q25
        scaler_stats[col] = (med, iqr if iqr > 0 else 1.0)

    sd_min, sd_max = X_train_raw["SpecialDay"].min(), X_train_raw["SpecialDay"].max()

    tot_pages_log = np.log1p(
        X_train_raw["Administrative"] + X_train_raw["Informational"] + X_train_raw["ProductRelated"]
    )
    tp_med = tot_pages_log.median()
    tp_iqr = np.percentile(tot_pages_log, 75) - np.percentile(tot_pages_log, 25)
    tp_iqr = tp_iqr if tp_iqr > 0 else 1.0

    tot_dur_raw = (
        X_train_raw["Administrative_Duration"]
        + X_train_raw["Informational_Duration"]
        + X_train_raw["ProductRelated_Duration"]
    )
    tot_dur_log = np.log1p(tot_dur_raw)
    td_med = tot_dur_log.median()
    td_iqr = np.percentile(tot_dur_log, 75) - np.percentile(tot_dur_log, 25)
    td_iqr = td_iqr if td_iqr > 0 else 1.0

    prod_ratio = X_train_raw["ProductRelated_Duration"] / (tot_dur_raw + 1e-5)
    pr_min, pr_max = prod_ratio.min(), prod_ratio.max()

    stats = {
        "skewed": scaler_stats,
        "special_day": (sd_min, sd_max),
        "total_pages": (tp_med, tp_iqr),
        "total_duration": (td_med, td_iqr),
        "prod_ratio": (pr_min, pr_max),
    }

    zero_var_cols = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    audit_meta = {
        "raw_total_rows": raw_total_rows,
        "raw_dup_rows": raw_dup_rows,
        "clean_rows": len(raw_df),
        "raw_missing_vals": raw_missing_vals,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_pos_rate": float(y_train.mean() * 100),
        "test_pos_rate": float(y_test.mean() * 100),
        "n_features": len(feature_cols),
        "nan_inf_count": int(X_train.isna().sum().sum() + np.isinf(X_train.to_numpy()).sum()
                             + X_test.isna().sum().sum() + np.isinf(X_test.to_numpy()).sum()),
        "zero_var_count": len(zero_var_cols),
        "col_aligned": list(X_train.columns) == list(X_test.columns),
        "fast_exit_prod": int(((raw_df["ProductRelated"] > 0) & (raw_df["ProductRelated_Duration"] == 0)).sum()),
    }

    dt_model = DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42
    )
    dt_model.fit(X_train, y_train)

    dummy_model = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy_model.fit(X_train, y_train)

    os.makedirs(MODELS_DIR, exist_ok=True)

    svm_prob_path = os.path.join(MODELS_DIR, "svm_best_prob_model.pkl")
    svm_base_path = os.path.join(MODELS_DIR, "svm_best_model.pkl")
    svm_prob_model = safe_joblib_load(svm_prob_path) if os.path.exists(svm_prob_path) else None
    svm_base_model = safe_joblib_load(svm_base_path) if os.path.exists(svm_base_path) else None

    X_2d = X_train[["PageValues", "ExitRates"]].values
    svm_2d = SVC(kernel="linear", C=0.1, class_weight="balanced", random_state=42)
    svm_2d.fit(X_2d, y_train.values)

    svm_mtime = os.path.getmtime(svm_prob_path) if os.path.exists(svm_prob_path) else 0.0
    cache_sig = (len(X_train), len(feature_cols), int(y_train.sum()), round(svm_mtime, 2))
    policy_cache_path = os.path.join(MODELS_DIR, "oof_policy_cache.joblib")

    policy_thresholds = None
    if os.path.exists(policy_cache_path):
        try:
            cached_bundle = joblib.load(policy_cache_path)
            if cached_bundle.get("sig") == cache_sig:
                policy_thresholds = cached_bundle["data"]
        except Exception:
            policy_thresholds = None

    if policy_thresholds is None:
        policy_thresholds = {
            "dt_bal": compute_oof_policy_thresholds(dt_model, X_train, y_train),
        }
        if svm_prob_model is not None:
            try:
                policy_thresholds["svm_cal"] = compute_oof_policy_thresholds(svm_prob_model, X_train, y_train)
            except Exception as exc:
                print(f"[load_all_assets] SVM OOF thresholds skipped: {exc}")
        try:
            joblib.dump({"sig": cache_sig, "data": policy_thresholds}, policy_cache_path, compress=3)
        except Exception:
            pass

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "stats": stats,
        "audit_meta": audit_meta,
        "raw_df": raw_df,
        "dummy_model": dummy_model,
        "dt_model": dt_model,
        "svm_prob_model": svm_prob_model,
        "svm_base_model": svm_base_model,
        "X_2d": X_2d,
        "y_2d": y_train.values,
        "svm_2d": svm_2d,
        "policy_thresholds": policy_thresholds,
    }


def build_context() -> dict:
    required_files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    if (
        not all(os.path.exists(os.path.join(PROCESSED_DIR, f)) for f in required_files)
        or not os.path.exists(RAW_DATA_PATH)
    ):
        st.error(
            "Missing dataset files. Ensure `data/raw/online_shoppers_intention.csv` "
            "and `data/processed/*.csv` exist (relative to the project root)."
        )
        st.stop()
    return load_all_assets()


SIDEBAR_BRAND_HTML = """
<div class="brand">
    <div class="brand-mark">PI</div>
    <div>
        <div class="brand-name">Purchase Intention</div>
        <div class="brand-sub">Visual Analytics Simulator</div>
    </div>
</div>
<div class="menu-label">MODULES</div>
"""

HERO_HTML = """
<div class="hero-banner">
    <div class="hero-eyebrow">Online Shoppers Intention · Analytics Dashboard</div>
    <div class="hero-title">E-Commerce Purchase Intention &amp; Visual Decision Simulator</div>
    <div class="hero-sub">Real-time Behavioral Prediction, Seasonal Feature Balance Scale, Multi-Model Benchmarking &amp; Statistical Inference</div>
</div>
"""


def _clear_benchmark_view():
    for k in ("view", "focus", "jump"):
        if k in st.query_params:
            del st.query_params[k]
    st.session_state["active_lab"] = None


def render_sidebar() -> str:
    st.sidebar.markdown(SIDEBAR_BRAND_HTML, unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Select Module:",
        list(PAGES.keys()),
        label_visibility="collapsed",
        on_change=_clear_benchmark_view,
    )
    return page


JUMP_TARGETS = {
    "eda_1": "Figure 1.",
    "eda_3": "Figure 2.",
}

_JUMP_HANDLER_HTML = """
<script>
(function () {
    var p = window.parent;
    p.__kpiJumpMap = __JUMP_MAP__;
    if (p.document.getElementById("kpi-jump-handler")) { return; }
    function handler() {
        document.addEventListener("click", function (e) {
            var a = e.target && e.target.closest ? e.target.closest('a[href*="jump="]') : null;
            if (!a) { return; }
            var key = (a.getAttribute("href").split("jump=")[1] || "").split("&")[0];
            var label = (window.__kpiJumpMap || {})[key];
            if (!label) { return; }
            var exps = Array.prototype.slice.call(document.querySelectorAll('div[data-testid="stExpander"]'));
            var target = exps.find(function (x) {
                var s = x.querySelector("summary");
                return s && s.innerText.indexOf(label) !== -1;
            });
            if (!target) { return; }
            e.preventDefault();
            var det = target.querySelector("details");
            if (det && !det.open) { target.querySelector("summary").click(); }
            target.style.scrollMarginTop = "90px";
            setTimeout(function () { target.scrollIntoView({ behavior: "smooth", block: "start" }); }, 220);
        }, true);
    }
    var s = p.document.createElement("script");
    s.id = "kpi-jump-handler";
    s.textContent = "(" + handler.toString() + ")();";
    p.document.head.appendChild(s);
})();
</script>
"""


def render_hero(raw_df: pd.DataFrame, audit_meta: dict):
    st.markdown(HERO_HTML, unsafe_allow_html=True)

    total_sessions = len(raw_df)
    buyers = int(raw_df["Revenue_Int"].sum())
    conv_rate = buyers / total_sessions * 100
    month_rates = raw_df.groupby("Month")["Revenue_Int"].mean() * 100
    peak_month, peak_rate = month_rates.idxmax(), float(month_rates.max())

    current_view = st.query_params.get("view", "")
    kpis = [
        ("sessions", "Sessions Analysed", f"{total_sessions:,}",
         f"Deduplicated from {audit_meta['raw_total_rows']:,} raw records", PRIMARY,
         "?view=data_audit", "Open dataset audit →"),
        ("buyers", "Buyers (Revenue = 1)", f"{buyers:,}", "Sessions ending in a purchase", ORANGE,
         "?jump=eda_1", "Jump to buyer vs. non-buyer profile ↓"),
        ("conversion", "Overall Conversion", f"{conv_rate:.1f}%", "Share of sessions that buy", PURPLE,
         "?view=conversion_overview", "Open conversion overview →"),
        ("peak_month", "Peak Month", f"{peak_month}", f"{peak_rate:.1f}% conversion rate", PERIWINKLE,
         "?jump=eda_3", "Jump to visitor & holiday chart ↓"),
    ]
    open_view = {"sessions": "data_audit", "conversion": "conversion_overview"}
    accent_map = {
        PRIMARY: "accent-primary",
        ORANGE: "accent-orange",
        PURPLE: "accent-purple",
        PERIWINKLE: "accent-periwinkle",
    }

    cards = []
    for k_id, label, value, sub, color, href, cta in kpis:
        accent_cls = accent_map.get(color, "accent-primary")
        cls = f"kpi-card {accent_cls}" + (" active-kpi" if open_view.get(k_id) == current_view else "")
        cards.append(
            f'<a class="{cls}" href="{href}" target="_self">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            f'<div class="kpi-cta">{cta}</div></a>'
        )
    st.markdown('<div class="kpi-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="kpi-hint">Click a card: ↗ opens a descriptive-analysis page, '
        '↓ jumps to the matching chart on Live Predictor.</div>',
        unsafe_allow_html=True,
    )
    components.html(_JUMP_HANDLER_HTML.replace("__JUMP_MAP__", json.dumps(JUMP_TARGETS)), height=0)


def main():
    st.set_page_config(
        page_title="Purchase Intention & Visual Analytics Simulator",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    apply_plot_style()

    assets = build_context()
    page = render_sidebar()
    render_hero(assets["raw_df"], assets["audit_meta"])

    view_mode = st.query_params.get("view", "")
    active_lab = st.session_state.get("active_lab")

    if view_mode in VIEW_MODULES:
        importlib.import_module(VIEW_MODULES[view_mode]).render(assets)
    elif active_lab == "voucher":
        importlib.import_module("voucher_lab").render(assets)
    else:
        importlib.import_module(PAGES[page]).render(assets)


if __name__ == "__main__":
    main()
