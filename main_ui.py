import streamlit as st


def render_main_ui():
    """Renders the main landing page for the Dual-Threat Triage System."""

    st.title("🛡️ Dual-Threat Triage System")
    st.markdown("### An Explainable ML System for Cybersecurity Threat Analysis")
    st.write("Welcome to the centralized triage hub. Select a module below to begin your analysis.")
    st.markdown("---")

    # Create two columns for the module selection buttons
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### 🔍 CVE Prioritization")
        st.caption(
            "Analyze software vulnerability descriptions to predict criticality and explain the semantic triggers using LIME and SHAP.")
        if st.button("Launch CVE Module", use_container_width=True, type="primary"):
            st.session_state.current_module = "cve"
            st.rerun()

    with col2:
        st.markdown("#### 🎣 Phishing URL Detector")
        st.caption(
            "Analyze URL structures and lexical features to detect zero-day phishing attempts and visualize feature attribution.")
        if st.button("Launch Phishing Module", use_container_width=True, type="primary"):
            st.session_state.current_module = "phishing"
            st.rerun()

    st.markdown("---")

    # Project Info Section
    st.markdown("### ℹ️ About the System")
    with st.expander("Read more about our methodology"):
        st.markdown("""
        This system is designed to assist security analysts in triaging incoming threats using Explainable AI (XAI).

        * **CVE Module:** Uses a HistGradientBoosting model trained on the Vinokour dataset. It features local interpretability (LIME) to highlight specific keywords, and global interpretability (SHAP) in the navigation bar.
        * **Phishing Module:** Uses a Balanced Random Forest classifier trained on lexical URL features. It features a custom risk gauge and full SHAP feature attribution.
        """)