import streamlit as st
from main_ui import render_main_ui
from cve.ui import render_cve_tab
from phishing.ui import render_phishing_tab

# --- 1. Page Configuration ---
st.set_page_config(page_title="Dual-Threat Triage System", page_icon="🛡️", layout="wide")

# --- 2. Session State Initialization ---
if 'current_module' not in st.session_state:
    st.session_state.current_module = "main"

# --- 3. Routing Logic ---

# VIEW 1: Main Landing Page
if st.session_state.current_module == "main":
    render_main_ui()

# VIEW 2: CVE Prioritization Module
# (The sidebar with SHAP is handled inside cve/ui.py)
elif st.session_state.current_module == "cve":
    render_cve_tab()

# VIEW 3: Phishing URL Detector Module
# (The sidebar with Metrics is handled inside phishing/ui.py)
elif st.session_state.current_module == "phishing":
    render_phishing_tab()