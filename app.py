import logging
import streamlit as st
from services.gemini_service import (
    GeminiVideoService,
    PROMPT_TEMPLATES,
    VideoRestrictedError,
)
from utils.validators import extract_video_id, build_watch_url
from utils.exporters import generate_txt_report, generate_docx_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

st.set_page_config(
    page_title="Gemini Video Intelligence",
    page_icon="🎬",
    layout="wide",
)

# Initialize session state
if "result" not in st.session_state:
    st.session_state.result = None
if "last_source" not in st.session_state:
    st.session_state.last_source = ""
if "last_task" not in st.session_state:
    st.session_state.last_task = ""
if "history" not in st.session_state:
    st.session_state.history = []

# --- Sidebar Configuration ---
with st.sidebar:
    st.title("⚙️ Configuration")

    secret_key = st.secrets.get("GOOGLE_API_KEY", "") if hasattr(st, "secrets") else ""
    if secret_key:
        st.success("API Key loaded from workspace secrets.")
        api_key = secret_key
    else:
        api_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            placeholder="AIza...",
            help="Stored only in your current browser session.",
        )

    st.divider()

    model_choice = st.selectbox(
        "Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
        help="Flash is optimized for speed and cost; Pro is best for complex reasoning.",
    )

    task = st.selectbox(
        "Analysis Mode",
        options=list(PROMPT_TEMPLATES.keys()) + ["Custom Prompt"],
    )

    custom_prompt = ""
    if task == "Custom Prompt":
        custom_prompt = st.text_area(
            "Custom Instruction",
            placeholder="e.g., Extract all product names and timestamps mentioned in this video.",
            height=100,
        )

    if st.session_state.history:
        st.divider()
        st.subheader("🕘 Session History")
        for idx, item in enumerate(reversed(st.session_state.history[-5:]), 1):
            st.caption(f"{idx}. **{item['task']}** — `{item['source']}` ({item['mode']})")

# --- Main Workspace ---
st.title("🎬 Gemini Video Intelligence")
st.caption("Enterprise YouTube summarization, transcription, and structured reporting.")

col_input, col_preview = st.columns([3, 2], gap="large")

with col_input:
    raw_url = st.text_input(
        "YouTube URL or Video ID",
        placeholder="https://youtube.com... or 11-character ID",
    )

    with st.expander("📝 Fallback: Paste Transcript Manually (for restricted videos)"):
        manual_transcript = st.text_area(
            "Transcript Text",
            height=140,
            placeholder="Paste transcript here if both direct video fetching and caption extraction are unavailable...",
            label_visibility="collapsed",
        )

    run_btn = st.button("🚀 Analyze Video", type="primary", use_container_width=True)

import streamlit.components.v1 as components

# Replace the col_preview block in app.py with this:
with col_preview:
    video_id = extract_video_id(raw_url)
    if video_id:
        components.iframe(
            f"https://youtube.com{video_id}",
            height=240,
        )
    else:
        st.info("Enter a valid YouTube URL or ID on the left to preview the video.")

# --- Execution ---
if run_btn:
    if not api_key:
        st.error("Authentication required: Provide a Google Gemini API key in the sidebar.")
    elif not video_id and not manual_transcript.strip():
        st.warning("Input required: Enter a valid YouTube URL/ID or paste a transcript.")
    elif task == "Custom Prompt" and not custom_prompt.strip():
        st.warning("Please enter your custom prompt in the sidebar.")
    else:
        service = GeminiVideoService(api_key=api_key)
        watch_url = build_watch_url(video_id) if video_id else None
        source_label = watch_url if watch_url else "Manual Transcript"

        with st.spinner(f"Analyzing with {model_choice}..."):
            try:
                analysis = service.analyze(
                    task=task,
                    model=model_choice,
                    video_url=watch_url,
                    transcript_text=manual_transcript,
                    custom_prompt=custom_prompt,
                )
                st.session_state.result = analysis
                st.session_state.last_source = source_label
                st.session_state.last_task = task
                st.session_state.history.append(
                    {
                        "task": task,
                        "source": video_id or "Transcript",
                        "mode": analysis.source_mode,
                    }
                )
            except VideoRestrictedError as vre:
                st.error(
                    f"**Access Restricted:** {vre} "
                    "Expand the **Fallback: Paste Transcript Manually** section above to analyze it via text."
                )
            except Exception as exc:
                st.error(f"**Processing Error:** {exc}")

# --- Persistent Output & Telemetry ---
if st.session_state.result:
    res = st.session_state.result
    st.divider()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Ingestion", res.source_mode)
    m2.metric("Model", res.model)
    m3.metric("Latency", f"{res.latency_sec}s")
    m4.metric("Input Tokens", f"{res.prompt_tokens:,}")
    m5.metric("Output Tokens", f"{res.output_tokens:,}")

    st.subheader(f"📋 {st.session_state.last_task}")
    st.markdown(res.text)

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="📄 Download TXT Report",
            data=generate_txt_report(st.session_state.last_task, st.session_state.last_source, res.text),
            file_name="video_intelligence_report.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📘 Download DOCX Report",
            data=generate_docx_report(st.session_state.last_task, st.session_state.last_source, res.text),
            file_name="video_intelligence_report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
