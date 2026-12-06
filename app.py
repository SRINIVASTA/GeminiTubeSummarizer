import re
import logging
import streamlit as st
from services.gemini_service import (
    GeminiVideoService,
    PROMPT_TEMPLATES,
    VideoRestrictedError,
    fetch_timestamped_captions,
)
from services.rag_service import YouTubeRAGService
from utils.validators import (
    extract_video_id,
    extract_multiple_video_ids,
    build_watch_url,
)
from utils.chunker import chunk_transcript_segments
from utils.exporters import (
    generate_txt_report,
    generate_docx_report,
    clean_chat_history,
)
import io
import re
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud

STOP_WORDS = {
    "the", "and", "to", "of", "a", "in", "that", "is", "it", "for", "on", "with",
    "as", "are", "this", "be", "at", "or", "from", "by", "an", "not", "but", "what",
    "all", "were", "we", "when", "your", "can", "said", "there", "use", "each",
    "which", "she", "do", "how", "their", "if", "will", "up", "other", "about",
    "out", "many", "then", "them", "these", "so", "some", "her", "would", "make",
    "like", "him", "into", "time", "has", "look", "two", "more", "go", "see", "no",
    "way", "could", "my", "than", "first", "been", "call", "who", "its", "now",
    "find", "long", "down", "day", "did", "get", "come", "made", "may", "part",
    "you", "have", "they", "one", "just", "here", "also", "going", "very", "really"
}

def _create_youtube_mask(width: int = 800, height: int = 450) -> np.ndarray:
    """Creates a black-and-white outline mask shaped like a rounded YouTube screen."""
    mask = np.full((height, width), 255, dtype=np.uint8)  # 255 = white (ignored)
    y, x = np.ogrid[:height, :width]
    
    # Create a rounded rectangle / pill shape in the center (0 = black = filled with words)
    pad_x, pad_y = 60, 40
    rx, ry = (width - 2 * pad_x) / 2, (height - 2 * pad_y) / 2
    cx, cy = width / 2, height / 2
    
    # Superellipse formula (n=4 gives a sleek YouTube-style rounded rectangle)
    inside = ((np.abs(x - cx) / rx) ** 4 + (np.abs(y - cy) / ry) ** 4) <= 1.0
    mask[inside] = 0
    return mask

def render_keyword_chart(chunks):
    all_text = " ".join(
        re.sub(r"\[.*?\]", "", doc.page_content).lower() for doc in chunks
    )
    words = [
        w for w in re.findall(r"\b[a-z]{4,}\b", all_text) if w not in STOP_WORDS
    ]
    if not words:
        return

    clean_corpus = " ".join(words)
    mask = _create_youtube_mask()

    wc = WordCloud(
        width=800,
        height=450,
        background_color="#0E1117",
        mask=mask,
        colormap="cool",          # Vibrant cyan-to-purple gradient on dark theme
        contour_width=2,
        contour_color="#FF4B4B",  # Streamlit / YouTube accent red outline
        max_words=60,
        prefer_horizontal=0.85,
        random_state=42,
    ).generate(clean_corpus)

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_alpha(0.0)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(
        "☁️ Video Topic Word Cloud (Suggested Search Terms)",
        color="#FAFAFA",
        fontsize=11,
        fontweight="bold",
        pad=8,
        loc="left",
    )

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    buf.seek(0)

    st.image(buf, use_container_width=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

st.set_page_config(
    page_title="Gemini YouTube Video Intelligence & RAG",
    page_icon="🎬",
    layout="wide",
)

from utils.ui_components import inject_app_css, render_brand_footer

st.set_page_config(
    page_title="Gemini YouTube Video Intelligence & RAG",
    page_icon="🎬",
    layout="wide",
)
inject_app_css()

# --- Initialize Session State ---
if "rag_service" not in st.session_state:
    st.session_state.rag_service = None
if "indexed_videos" not in st.session_state:
    st.session_state.indexed_videos = []
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "last_rag_telemetry" not in st.session_state:
    st.session_state.last_rag_telemetry = None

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
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
        help="Flash is optimized for low-latency RAG & summaries; Pro excels at deep reasoning.",
    )

    if st.session_state.last_rag_telemetry:
        st.divider()
        st.subheader("📊 Last RAG Turn Telemetry")
        tel = st.session_state.last_rag_telemetry
        c1, c2 = st.columns(2)
        c1.metric("Latency", f"{tel['latency_sec']}s")
        c2.metric("Chunks Used", len(tel["sources"]))
        c3, c4 = st.columns(2)
        c3.metric("Input Tokens", f"{tel['prompt_tokens']:,}")
        c4.metric("Output Tokens", f"{tel['output_tokens']:,}")
        if tel.get("rewritten_query"):
            st.caption(f"🔍 **Search Query:** `{tel['rewritten_query']}`")

    if st.session_state.history:
        st.divider()
        st.subheader("🕘 Summary History")
        for idx, item in enumerate(reversed(st.session_state.history[-5:]), 1):
            st.caption(f"{idx}. **{item['task']}** — `{item['source']}` ({item['mode']})")

# --- Main Workspace ---
st.title("🎬 Gemini YouTube Video Intelligence & RAG")
st.caption(
    "Grounded multi-video RAG chatbot with clickable timestamps, hybrid search (FAISS + BM25), "
    "cross-encoder re-ranking, and executive reporting."
)

tab_rag, tab_summary = st.tabs(["💬 Multi-Video RAG Chatbot", "📋 Executive Summarizer"])

# =====================================================================
# TAB 1: ADVANCED MULTI-VIDEO RAG CHATBOT
# =====================================================================
with tab_rag:
    with st.expander("📥 Step 1: Load YouTube Videos into Knowledge Base", expanded=not bool(st.session_state.rag_service)):
        raw_urls = st.text_area(
            "YouTube URLs or 11-Character Video IDs (one per line or comma-separated)",
            placeholder="https://youtube.com...",
            height=100,
        )

        col_build, col_clear = st.columns([3, 1])
        with col_build:
            build_btn = st.button("⚡ Build Hybrid RAG Index", type="primary", use_container_width=True)
        with col_clear:
            clear_chat_btn = st.button("🗑️ Reset Chat", use_container_width=True)

        if clear_chat_btn:
            st.session_state.chat_messages = []
            st.session_state.last_rag_telemetry = None
            st.rerun()

        if build_btn:
            video_ids = extract_multiple_video_ids(raw_urls)
            if not api_key:
                st.error("Authentication required: Enter your Google Gemini API key in the sidebar.")
            elif not video_ids:
                st.warning("Please enter at least one valid YouTube URL or 11-character video ID.")
            else:
                all_chunks = []
                loaded_ids = []
                errors = []

                with st.status("Extracting timestamped transcripts & building hybrid index...", expanded=True) as status:
                    for vid in video_ids:
                        st.write(f"Fetching zero-dependency captions for `{vid}`...")
                        try:
                            segments = fetch_timestamped_captions(vid, api_key=api_key)
                            chunks = chunk_transcript_segments(video_id=vid, segments=segments)
                            all_chunks.extend(chunks)
                            loaded_ids.append(vid)
                            st.write(f"✅ `{vid}`: {len(chunks)} timestamped chunks created.")
                        except VideoRestrictedError as vre:
                            errors.append(f"`{vid}`: {vre}")

                    if all_chunks:
                        st.write("Embedding with BGE & indexing into FAISS + BM25 + Cross-Encoder...")
                        st.session_state.rag_service = YouTubeRAGService(
                            documents=all_chunks,
                            gemini_api_key=api_key,
                            model_name=model_choice,
                        )
                        st.session_state.indexed_videos = loaded_ids
                        st.session_state.all_chunks = all_chunks
                        st.session_state.chat_messages = []
                        st.session_state.last_rag_telemetry = None
                        status.update(
                            label=f"Knowledge Base Ready ({len(loaded_ids)} video(s), {len(all_chunks)} chunks)",
                            state="complete",
                            expanded=True,
                        )
                    else:
                        status.update(label="Indexing failed", state="error", expanded=True)

                for err in errors:
                    st.error(err)

    # Display active video badges & chunk inspector
    if st.session_state.rag_service and st.session_state.indexed_videos:
        st.info(
            "**Active Knowledge Base:** "
            + ", ".join(f"[`{vid}`]({build_watch_url(vid)})" for vid in st.session_state.indexed_videos)
        )

        if st.session_state.all_chunks:
            with st.expander(f"📄 View All {len(st.session_state.all_chunks)} Timestamped Chunks"):
                render_keyword_chart(st.session_state.all_chunks)
                st.divider()
                for idx, doc in enumerate(st.session_state.all_chunks, 1):
                    st.markdown(
                        f"**{idx}. [▶ {doc.metadata['timestamp']}]({doc.metadata['url']})** — {doc.page_content}"
                    )
        # Render existing conversation
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    links = " • ".join(
                        f"[▶ {src['timestamp']} (`{src['video_id']}`)]({src['url']})"
                        for src in msg["sources"]
                    )
                    st.caption(f"**Jump to moment:** {links}")

        # Chat input
        user_question = st.chat_input("Ask a question grounded in the loaded video(s)...")
        if user_question:
            st.session_state.chat_messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving, re-ranking, and verifying with Gemini..."):
                    try:
                        st.session_state.rag_service.model_name = model_choice
                        rag_response = st.session_state.rag_service.ask(
                            question=user_question,
                            chat_history=st.session_state.chat_messages[:-1],
                        )
                        answer_text = rag_response["answer"]
                        sources = rag_response["sources"]

                        st.markdown(answer_text)
                        if sources:
                            links = " • ".join(
                                f"[▶ {src['timestamp']} (`{src['video_id']}`)]({src['url']})"
                                for src in sources
                            )
                            st.caption(f"**Jump to moment:** {links}")

                        st.session_state.chat_messages.append(
                            {
                                "role": "assistant",
                                "content": answer_text,
                                "sources": sources,
                            }
                        )
                        st.session_state.last_rag_telemetry = rag_response
                        st.rerun()
                    except Exception as exc:
                        st.error(f"**RAG Error:** {exc}")

        # Export Chat Session & Knowledge Base Chunks as TXT / DOCX
        if st.session_state.chat_messages:
            st.divider()
            transcript_dump = clean_chat_history(st.session_state.chat_messages)
            source_ids = ", ".join(st.session_state.indexed_videos)
            kb_chunks = st.session_state.all_chunks

            c_txt, c_docx = st.columns(2)
            with c_txt:
                st.download_button(
                    label="📄 Export Chat & Chunks (.TXT)",
                    data=generate_txt_report(
                        "Multi-Video RAG Q&A",
                        source_ids,
                        transcript_dump,
                        chunks=kb_chunks,
                    ),
                    file_name="youtube_rag_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with c_docx:
                st.download_button(
                    label="📘 Export Chat & Chunks (.DOCX)",
                    data=generate_docx_report(
                        "Multi-Video RAG Q&A",
                        source_ids,
                        transcript_dump,
                        chunks=kb_chunks,
                    ),
                    file_name="youtube_rag_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
# =====================================================================
# TAB 2: EXISTING EXECUTIVE SUMMARIZER & DIRECT VIDEO ANALYSIS
# =====================================================================
with tab_summary:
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

    raw_url = st.text_input(
        "Single YouTube URL or Video ID",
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

    if run_btn:
        video_id = extract_video_id(raw_url)

        if not api_key:
            st.error("Authentication required: Provide a Google Gemini API key in the sidebar.")
        elif not video_id and not manual_transcript.strip():
            st.warning("Input required: Enter a valid YouTube URL/ID or paste a transcript.")
        elif task == "Custom Prompt" and not custom_prompt.strip():
            st.warning("Please enter your custom prompt above.")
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

    if st.session_state.result:
        res = st.session_state.result
        st.divider()

        r1_c1, r1_c2 = st.columns(2)
        r1_c1.metric("Ingestion Mode", res.source_mode, border=True)
        r1_c2.metric("Model", res.model, border=True)

        r2_c1, r2_c2, r2_c3 = st.columns(3)
        r2_c1.metric("Latency", f"{res.latency_sec}s", border=True)
        r2_c2.metric("Input Tokens", f"{res.prompt_tokens:,}", border=True)
        r2_c3.metric("Output Tokens", f"{res.output_tokens:,}", border=True)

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
render_brand_footer()
