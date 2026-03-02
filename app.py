import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import json
from datetime import timedelta

# --- Page Config & Styling ---
st.set_page_config(
    page_title="FinaceAI | High-Frequency Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Bloomberg/Terminal Aesthetic CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'JetBrains+Mono', monospace;
    }
    
    .main {
        background-color: #050505;
    }
    
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #111;
        border: 1px solid #333;
        padding: 15px;
        border-radius: 4px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    /* Professional Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0a0a0a;
        border-right: 1px solid #222;
    }
    
    /* Terminal Header */
    .terminal-header {
        color: #00ff41;
        font-size: 1.5rem;
        font-weight: bold;
        border-bottom: 2px solid #00ff41;
        margin-bottom: 20px;
        padding-bottom: 10px;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #111;
        border-radius: 4px 4px 0 0;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #888;
    }

    .stTabs [aria-selected="true"] {
        background-color: #222;
        color: #00ff41 !important;
        border-bottom: 2px solid #00ff41 !important;
    }
    </style>
    """, unsafe_allow_html=True)

API_BASE = "http://localhost:8000"

# --- Sidebar ---
with st.sidebar:
    st.markdown('<div class="terminal-header">FINACE_AI_v2.1</div>', unsafe_allow_html=True)
    st.markdown("### `INPUT_PARAMETERS`")
    ticker = st.text_input("QUERY_TICKER", value="NVDA")
    video_path = st.text_input("SOURCE_BIN", value="data/nvda_q4.mp4")
    slides_path = st.text_input("SOURCE_DOC", value="data/nvda_deck.pdf")
    
    st.markdown("---")
    if st.button("RUN_DIAGNOSTIC", use_container_width=True, type="primary"):
        # Trigger Job
        try:
            resp = requests.post(f"{API_BASE}/analyze", json={
                "video_path": video_path,
                "slide_pdf_path": slides_path,
                "company_ticker": ticker
            })
            if resp.status_code == 200:
                st.session_state.job_id = resp.json()["job_id"]
                st.toast("ORCH_START: Sequence Initiated", icon="⚡")
            else:
                st.error(f"ERR: {resp.text}")
        except Exception:
            st.error("ERR_CONNECTION: Backend Offline")

# --- Main Dashboard ---
if "job_id" not in st.session_state:
    st.title("Multimodal Financial Terminal")
    st.info("SYSTEM_IDLE: Waiting for session input in the command sidebar.")
    st.stop()

job_id = st.session_state.job_id
status_col, prog_col = st.columns([1, 4])

# Polling Loop
with status_col:
    status_text = st.empty()
with prog_col:
    progress_bar = st.progress(0)

@st.cache_data(ttl=2)
def fetch_status(jid):
    try:
        r = requests.get(f"{API_BASE}/status/{jid}")
        return r.json()
    except:
        return None

data = fetch_status(job_id)
if data:
    status = data.get("status", "unknown")
    progress_str = data.get("progress", "0%")
    # Parse progress percentage
    try:
        progress_val = int(progress_str.split("%")[0]) / 100.0
    except:
        progress_val = 0.0
        
    status_text.markdown(f"**SEQ_ID:** `{job_id}` | **STATE:** `{status.upper()}`")
    progress_bar.progress(progress_val)
    
    if status not in ["done", "failed"]:
        st.rerun()
else:
    st.error("SIGNAL_LOSS: Backend unreachable.")
    st.stop()

if data.get("status") == "failed":
    st.error(f"FATAL_ERROR: {data.get('error')}")
    st.stop()

# --- Result Processing ---
res = data.get("result", {})
sentiment_data = res.get("sentiment_data", [])
df_sent = pd.DataFrame(sentiment_data) if sentiment_data else pd.DataFrame()

# --- TABS ---
tab_overview, tab_signals, tab_audit, tab_chat, tab_portfolio = st.tabs(["[OVERVIEW]", "[SIGNALS]", "[AUDIT_TRAIL]", "[CHAT]", "[PORTFOLIO]"])

with tab_overview:
    # Top Row: Prediction Gauge & Metrics
    col_gauge, col_metrics = st.columns([1, 2])
    
    with col_gauge:
        # Confidence Gauge
        conf = res.get("confidence_score", 0.5)
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = conf * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Confidence %", 'font': {'color': '#00ff41'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickcolor': "#444"},
                'bar': {'color': "#00ff41"},
                'bgcolor': "#111",
                'borderwidth': 2,
                'bordercolor': "#333",
                'steps': [
                    {'range': [0, 40], 'color': '#300'},
                    {'range': [40, 60], 'color': '#222'},
                    {'range': [60, 100], 'color': '#030'}
                ],
            }
        ))
        fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white", 'family': "JetBrains Mono"})
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_metrics:
        m1, m2 = st.columns(2)
        with m1:
            st.metric("PRED_DIRECTION", res.get("direction", "N/A").upper())
            st.metric("SEC_COMPLIANCE", "PASS" if res.get("is_compliant") else "WARNING", delta=None, delta_color="inverse")
        with m2:
            m_perf = res.get("market_performance", {})
            pct = m_perf.get("pct_change", 0)
            st.metric("MARKET_MOVE", f"{pct:+.2f}%", delta=f"{pct:.2f}%")
            
            # Sector Benchmark (Phase 4.2)
            sector_val = res.get("sector_benchmark", 0.0)
            st.metric("SECTOR_SENTIMENT", f"{sector_val:+.2f}", delta=f"{(res.get('confidence_score', 0) - sector_val):+.2f} vs Peer Avg")

    st.markdown("---")
    # PDF Report Download
    if st.button("📄 GENERATE_INTERNAL_REPORT", use_container_width=True):
        try:
            report_url = f"{API_BASE}/report/{job_id}"
            report_resp = requests.get(report_url)
            if report_resp.status_code == 200:
                st.download_button(
                    label="💾 DOWNLOAD_PDF_REPORT",
                    data=report_resp.content,
                    file_name=f"FinaceAI_Report_{res.get('ticker')}_{job_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            else:
                st.error(f"ERR_REPORT: {report_resp.text}")
        except Exception as e:
            st.error(f"ERR_REPORT_CONNECTION: {e}")

    st.markdown("### `KEY_DRIVERS`")
    drivers = res.get("key_drivers", [])
    for d in drivers:
        st.markdown(f"🟢 `{d}`")

with tab_signals:
    col_chart, col_video = st.columns([2, 1])
    
    with col_chart:
        st.markdown("### `MULTIMODAL_TIME_SERIES`")
        if not df_sent.empty:
            # Multi-layer sentiment plot
            fig_sig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.8, 0.2])
            
            # Row 1: Sentiment Curves
            fig_sig.add_trace(go.Scatter(y=df_sent["text_sentiment_smooth"], name="TEXT_SENT", line=dict(color="#00d4ff")), row=1, col=1)
            fig_sig.add_trace(go.Scatter(y=df_sent["video_sentiment_smooth"], name="FACE_SENT", line=dict(color="#ff4b4b")), row=1, col=1)
            fig_sig.add_trace(go.Scatter(y=df_sent["audio_tension_smooth"], name="VOCAL_TENS", line=dict(color="orange")), row=1, col=1)
            fig_sig.add_trace(go.Scatter(y=df_sent["composite_sentiment"], name="COMPOSITE", line=dict(color="#00ff41", width=3)), row=1, col=1)
            
            # Row 2: Speaker ID
            if "diarization_speaker_id" in df_sent.columns:
                fig_sig.add_trace(go.Scatter(y=df_sent["diarization_speaker_id"], name="SPEAKER", mode='markers+lines', line=dict(color="#888")), row=2, col=1)
            
            # Phase 5.2: Anomaly Overlays
            anomalies = res.get("anomalies", [])
            for a in anomalies:
                fig_sig.add_vline(x=a['timestamp_s'], line_width=2, line_dash="dash", line_color="yellow", row='all', col=1)
                fig_sig.add_annotation(x=a['timestamp_s'], y=1, text="⚠️ DISSONANCE", showarrow=True, arrowhead=1, row=1, col=1)

            fig_sig.update_layout(template="plotly_dark", height=500, hovermode="x unified", dragmode="select")
            
            # Capture Click Event (using selectbox for prototype since st.plotly_chart selection is complex)
            st.plotly_chart(fig_sig, use_container_width=True)
            
            # Interactive Seek Slider (Synchronicity)
            seek_time = st.slider("SEEK_TO_TIMESTAMP (seconds)", 0, int(len(df_sent)-1), 0)
            st.session_state.video_start_s = seek_time
        else:
            st.warning("DATA_VOID: No temporal signals found.")

    with col_video:
        st.markdown("### `AUDIO_VISUAL_FEED`")
        v_start = st.session_state.get("video_start_s", 0)
        # Using a default sample video for demonstration
        st.video(res.get("video_path", video_path), start_time=v_start)
        st.info(f"Synchronized with timeline. Current offset: `{v_start}`s")

with tab_audit:
    col_audit_left, col_audit_right = st.columns(2)
    
    with col_audit_left:
        st.markdown("### `FACT_CHECK_CONTRADICTIONS`")
        alerts = res.get("fact_check_alerts", [])
        if alerts:
            for a in alerts:
                if a.get("entailment") == "contradicted":
                    st.error(f"**CONTRADICTION** @ {a.get('timestamp_s')}s")
                    st.markdown(f"> *Claim:* \"{a.get('claim')}\"")
                    st.markdown(f"> *Reason:* {a.get('reasoning')}")
        else:
            st.success("AUDIT_CLEAN: No factual discrepancies found.")

    with col_audit_right:
        st.markdown("### `SEC_COMPLIANCE_FLAGS`")
        if res.get("is_compliant"):
            st.success("SEC_SAFE: Standard disclaimers applied.")
        else:
            st.warning("REQ_REVIEW: Potential Safe Harbor violation in forward-looking statements.")
        
with tab_portfolio:
    st.markdown("### `PORTFOLIO_SENTIMENT_AGGREGATOR`")
    st.info("Compare historical analysis results across different companies.")
    
    try:
        resp_jobs = requests.get(f"{API_BASE}/jobs")
        if resp_jobs.status_code == 200:
            hist_jobs = resp_jobs.json()
            if hist_jobs:
                df_hist = pd.DataFrame(hist_jobs)
                
                st.markdown("#### `SENTIMENT_BY_ASSET`")
                df_done = df_hist[df_hist['status'] == 'done']
                if not df_done.empty:
                    fig_comp = px.bar(
                        df_done, 
                        x='ticker', 
                        y='confidence_score', 
                        color='direction',
                        title="AI Confidence Score by Ticker",
                        template="plotly_dark",
                        color_discrete_map={"bullish": "#00ff41", "bearish": "#ff4b4b", "neutral": "#888"}
                    )
                    st.plotly_chart(fig_comp, use_container_width=True)
                    
                    st.markdown("#### `HISTORICAL_AUDIT_LOG`")
                    st.dataframe(df_done[['ticker', 'direction', 'confidence_score', 'is_compliant', 'created_at']], use_container_width=True)
                else:
                    st.warning("No completed analysis jobs found.")
            else:
                st.warning("No jobs found in database.")
    except Exception as e:
        st.error(f"ERR_PORTFOLIO_SYNC: {e}")

st.markdown("---")
st.markdown("### `RAW_DIAGNOSTICS`")
st.json(res, expanded=False)

with tab_chat:
    st.markdown("### `MULTIMODAL_CONVERSATIONAL_AGENT`")
    st.info("Ask specific questions about the earnings call. The AI has access to the transcript, facial emotion data, and slide facts.")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if query := st.chat_input("Ask a question about this call (e.g. 'Why was the CEO hesitant?')"):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                chat_resp = requests.post(f"{API_BASE}/chat/{job_id}", json={"query": query})
                if chat_resp.status_code == 200:
                    answer = chat_resp.json().get("answer", "No answer received.")
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    st.error(f"ERR_CHAT: {chat_resp.text}")
            except Exception as e:
                st.error(f"ERR_CHAT_CONNECTION: {e}")

st.markdown("---")
st.caption("FINACE_AI // KERNEL v2.5.1 // TERMINAL_ALPHA")
