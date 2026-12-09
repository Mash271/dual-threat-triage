import json
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from .phishing_model import predict, explainer, rf_model
    from .features import extract_features
except ImportError:
    from phishing_model import predict, explainer, rf_model
    from features import extract_features

BASE = Path(__file__).resolve().parent
METRICS_PATH = BASE / "models" / "metrics_v1.json"

DEMO_URLS = {
    "Select a demo URL...": "",
    "✅ Benign Search Deep Link (Google)": "https://www.google.com/search?q=cats&oq=cats&sourceid=chrome&ie=UTF-8",
    "✅ University Portal (NSU)": "https://www.northsouth.edu/academic/",
    "🚨 Raw IP Credential Phishing": "http://192.168.1.1/login-secure/verify.php?user=admin",
    "🚨 Spoofed Brand Subdomain": "http://google.com-security-alert.xyz/signin/verify",
    "🚨 Shortener Redirect Phish": "http://bit.ly/3x9secure-bank-update",
}


def _load_metrics() -> dict:
    """Loads saved evaluation metrics from metrics_v1.json if available."""
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _render_sidebar():
    """Renders the Model Card & Governance Sidebar."""
    with st.sidebar:
        st.markdown("### 🛡️ Model Card & Metrics")
        st.caption("Model ID: `phishing_rf_v1` | Decision Threshold: `0.38`")
        metrics = _load_metrics()
        rf_m = metrics.get("random_forest", {})
        if rf_m:
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{rf_m.get('accuracy', 0) * 100:.2f}%")
            c2.metric("Recall", f"{rf_m.get('recall_phishing', 0) * 100:.2f}%")
            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{rf_m.get('precision_phishing', 0) * 100:.2f}%")
            c4.metric("ROC-AUC", f"{rf_m.get('roc_auc', 0):.4f}")
            st.caption(
                f"Trained on {metrics.get('train_rows', 24000):,} URLs | "
                f"Tested on {metrics.get('test_rows', 6000):,} URLs | "
                f"{len(metrics.get('features', []))} Lexical Features"
            )
        else:
            st.info("Run `train.py` to populate live model metrics.")

        st.divider()
        st.markdown("### ⚙️ Defense Layers")
        st.markdown(
            "- **Layer 1:** URL Normalization & Bracket Sanitization\n"
            "- **Layer 2:** Exact-Suffix Domain Reputation Guard\n"
            "- **Layer 3:** Balanced Random Forest Classifier\n"
            "- **Layer 4:** SHAP TreeExplainer Attribution"
        )


def _render_gauge(risk_score: float):
    """Renders the 0-100 Risk Score Plotly gauge."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"font": {"size": 52}},
            title={"text": "Risk Score (0-100)", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#1f2937", "thickness": 0.22},
                "steps": [
                    {"range": [0, 38], "color": "#86efac"},
                    {"range": [38, 70], "color": "#facc15"},
                    {"range": [70, 100], "color": "#ef4444"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 3},
                    "thickness": 0.8,
                    "value": 38,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f9fafb"},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_shap_chart(raw_url: str):
    """Computes and plots a horizontal SHAP bar chart for all 13 features."""
    feats = extract_features(raw_url)
    feature_names = list(feats.keys())
    X_single = pd.DataFrame([list(feats.values())], columns=feature_names)
    shap_values = explainer.shap_values(X_single)

    if isinstance(shap_values, list):
        vals = shap_values[1][0]
    else:
        arr = shap_values
        vals = arr[0, :, 1] if arr.ndim == 3 else arr.flatten()

    df_shap = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Impact": vals,
        "Value": list(feats.values()),
    }).sort_values(by="SHAP Impact", key=abs, ascending=True)

    colors = ["#ef4444" if v > 0 else "#22c55e" for v in df_shap["SHAP Impact"]]

    fig = go.Figure(
        go.Bar(
            x=df_shap["SHAP Impact"],
            y=df_shap["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in df_shap["SHAP Impact"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Full Feature Attribution (Red = Increases Phishing Risk, Green = Decreases Risk)",
        xaxis_title="SHAP Value (Impact on Phishing Probability)",
        height=390,
        margin=dict(l=10, r=40, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font={"color": "#f9fafb"},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_url_anatomy(raw_url: str):
    """Displays parsed URL components and all 13 extracted lexical features."""
    with st.expander("🧬 Inspect Extracted URL Anatomy & 13 Lexical Features"):
        target = raw_url.strip()
        if "://" not in target:
            target = f"http://{target}"
        try:
            parsed = urlparse(target)
        except ValueError:
            parsed = urlparse(target.replace("[", "").replace("]", ""))

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"**Scheme:** `{parsed.scheme or 'none'}`")
        c2.markdown(f"**Host / Netloc:** `{parsed.netloc or 'none'}`")
        c3.markdown(f"**Path:** `{parsed.path or '/'}`")
        c4.markdown(f"**Query:** `{parsed.query or 'none'}`")

        feats = extract_features(raw_url)
        feat_df = pd.DataFrame(
            [{"Feature": k, "Extracted Value": v} for k, v in feats.items()]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)


def render_phishing_tab():
    """Main entry point called by app.py to render the Phishing URL Detector tab."""
    _render_sidebar()

    if "scan_history" not in st.session_state:
        st.session_state["scan_history"] = []

    st.markdown("## 🎣 Phishing! URL Detector")
    st.write("Paste a URL below to analyze its structural risk and detect zero-day phishing attempts.")

    mode = st.radio(
        "Scan Mode:",
        ["Single URL Scan", "Batch CSV / TXT Scan"],
        horizontal=True,
    )

    # --- MODE 1: SINGLE URL SCAN ---
    if mode == "Single URL Scan":
        col_input, col_demo = st.columns([3, 1.3])
        with col_demo:
            selected_demo = st.selectbox("Or try a demo:", list(DEMO_URLS.keys()))
        with col_input:
            default_val = DEMO_URLS[selected_demo] if DEMO_URLS[selected_demo] else ""
            url_input = st.text_input(
                "Enter URL to scan:",
                value=default_val,
                placeholder="https://example.com",
            )

        if st.button("Analyze URL", type="primary", use_container_width=True):
            clean_url = url_input.strip()
            if not clean_url:
                st.warning("Please enter a valid URL or choose a demo URL first.")
            else:
                try:
                    result = predict(clean_url)

                    # Log to session scan history
                    st.session_state["scan_history"].insert(
                        0,
                        {
                            "Time": datetime.now().strftime("%H:%M:%S"),
                            "URL": clean_url,
                            "Risk Score": result["risk_score"],
                            "Verdict": result["verdict"],
                            "Top Reason": result["reasons"][0] if result["reasons"] else "",
                        },
                    )

                    g_col, v_col = st.columns([1.4, 1])
                    with g_col:
                        _render_gauge(result["risk_score"])
                    with v_col:
                        st.markdown("### Verdict")
                        if result["verdict"] == "BLOCK":
                            st.error("🚨 **BLOCK**")
                            st.caption("High confidence phishing or untrusted threat pattern detected.")
                        else:
                            st.success("✅ **PASS**")
                            st.caption("URL passed reputation and structural lexical checks.")
                        st.caption(f"Model: `{result['model_version']}`")

                    st.divider()
                    st.markdown("### 🔍 Why did the model flag or pass this?")
                    st.write("Top structural and reputation drivers for this prediction:")
                    for idx, reason in enumerate(result["reasons"], start=1):
                        st.markdown(f"**{idx}.** {reason}")

                    # Visual SHAP bar chart + URL anatomy inspector
                    _render_shap_chart(clean_url)
                    _render_url_anatomy(clean_url)

                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    # --- MODE 2: BATCH CSV / TXT SCAN ---
    else:
        st.info("Upload a `.csv` file (with a `url` column) or a `.txt` file (one URL per line).")
        uploaded = st.file_uploader("Upload URL list", type=["csv", "txt"])
        if uploaded is not None:
            try:
                if uploaded.name.endswith(".csv"):
                    batch_df = pd.read_csv(uploaded)
                    url_col = next((c for c in batch_df.columns if c.lower() == "url"), batch_df.columns[0])
                    urls = batch_df[url_col].dropna().astype(str).str.strip().tolist()
                else:
                    content = uploaded.read().decode("utf-8", errors="ignore")
                    urls = [line.strip() for line in content.splitlines() if line.strip()]

                urls = urls[:500]  # Safety cap for responsive browser rendering
                if not urls:
                    st.warning("No URLs found in the uploaded file.")
                elif st.button(f"Run Batch Triage ({len(urls)} URLs)", type="primary", use_container_width=True):
                    progress = st.progress(0)
                    rows = []
                    for i, u in enumerate(urls):
                        res = predict(u)
                        rows.append({
                            "URL": u,
                            "Risk Score": res["risk_score"],
                            "Verdict": res["verdict"],
                            "Primary Driver": res["reasons"][0] if res["reasons"] else "",
                        })
                        progress.progress((i + 1) / len(urls))

                    res_df = pd.DataFrame(rows)
                    blocked_cnt = int((res_df["Verdict"] == "BLOCK").sum())
                    passed_cnt = int((res_df["Verdict"] == "PASS").sum())

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Scanned", len(res_df))
                    m2.metric("Blocked (Phishing)", blocked_cnt)
                    m3.metric("Passed (Benign)", passed_cnt)

                    st.dataframe(res_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        label="⬇️ Download Triage Report (.csv)",
                        data=res_df.to_csv(index=False).encode("utf-8"),
                        file_name="phishing_triage_report.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as exc:
                st.error(f"Batch scan failed: {exc}")

    # --- SESSION SCAN HISTORY ---
    if st.session_state["scan_history"]:
        st.divider()
        h_col1, h_col2 = st.columns([4, 1])
        with h_col1:
            st.markdown("### 🕒 Recent Session Scans")
        with h_col2:
            if st.button("Clear History"):
                st.session_state["scan_history"] = []
                st.rerun()
        st.dataframe(
            pd.DataFrame(st.session_state["scan_history"]),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    st.set_page_config(page_title="Dual-Threat Triage System", page_icon="🛡️", layout="wide")
    render_phishing_tab()