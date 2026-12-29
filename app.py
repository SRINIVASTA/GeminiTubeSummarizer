import io
import os
import re
import logging
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from wordcloud import WordCloud

from services.gemini_service import (
    GeminiVideoService,
    VideoRestrictedError,
    fetch_timestamped_captions,
)
from services.facebook_service import (
    extract_facebook_urls,
    fetch_facebook_transcript,
    summarize_facebook_video,
    download_facebook_video_bytes,
)

from services.rag_service import YouTubeRAGService
from utils.validators import extract_video_id, extract_multiple_video_ids

def build_youtube_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"

def build_facebook_url(fb_url: str) -> str:
    return fb_url.strip()

from utils.chunker import chunk_transcript_segments
from utils.exporters import (
    generate_txt_report,
    generate_docx_report,
    clean_chat_history,
)
from utils.ui_components import inject_app_css, render_brand_footer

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
    mask = np.full((height, width), 255, dtype=np.uint8)
    y, x = np.ogrid[:height, :width]
    pad_x, pad_y = 60, 40
    rx, ry = (width - 2 * pad_x) / 2, (height - 2 * pad_y) / 2
    cx, cy = width / 2, height / 2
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
        colormap="cool",
        contour_width=2,
        contour_color="#FF4B4B",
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
inject_app_css()

# --- Initialize Session State ---
for key, default in {
    "rag_service": None,
    "indexed_videos": [],
    "all_chunks": [],
    "chat_messages": [],
    "rag_telemetry": None,
    "summary_history": [],
    "summary_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --- Cached Single-Video Summary Execution (TTL = 1 hour) ---
@st.cache_data(ttl=3600, show_spinner=False)
def run_cached_analysis(
    api_key: str,
    model_name: str,
    video_id: str,
    mode: str,
    custom_prompt: str,
    manual_transcript: str,
):
    service = GeminiVideoService(api_key=api_key)
    video_url = build_youtube_url(video_id) if video_id != "manual_transcript" else None
    res = service.analyze(
        task=mode,
        model=model_name,
        video_url=video_url,
        transcript_text=manual_transcript,
        custom_prompt=custom_prompt,
    )
    return {
        "video_id": video_id,
        "mode": mode,
        "text": res.text,
        "model": res.model,
        "latency_sec": res.latency_sec,
        "prompt_tokens": res.prompt_tokens,
        "output_tokens": res.output_tokens,
        "ingestion_mode": res.source_mode,
    }
# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    default_key = st.secrets.get("GOOGLE_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
    api_key = st.text_input(
        "Google Gemini API Key",
        value=default_key,
        type="password",
        placeholder="AIzaSy...",
        help="Required for Gemini 2.5 inference and query rewriting.",
    )
    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )
    
    st.divider()
    st.subheader("🎯 Sample Video to Test")
    st.caption("Copy and paste this demo URL into either tab:")
    st.code("https://www.youtube.com/watch?v=liY5yB89iN4", language=None)

    # Always-visible RAG Telemetry (updates dynamically on each chat turn)
    st.divider()
    st.subheader("📊 Last RAG Turn Telemetry")
    tel = st.session_state.get("rag_telemetry") or {}
    c1, c2 = st.columns(2)
    c1.metric("Latency", f"{tel.get('latency_sec', 0.0):.2f}s")
    c2.metric("Chunks Used", tel.get("chunks_used", 0))
    c3, c4 = st.columns(2)
    c3.metric("Input Tokens", f"{tel.get('prompt_tokens', 0):,}")
    c4.metric("Output Tokens", f"{tel.get('output_tokens', 0):,}")
    if tel.get("rewritten_query"):
        st.caption(f"🔍 **Search Query:** `{tel['rewritten_query']}`")
    else:
        st.caption("🔍 **Search Query:** *Waiting for first question...*")

    if st.session_state.summary_history:
        st.divider()
        st.subheader("🕘 Summary History")
        for item in reversed(st.session_state.summary_history[-5:]):
            st.caption(f"**{item['mode']}** — `{item['video_id']}` ({item['ingestion']})")

# --- Main Workspace ---
st.title("🎬 Gemini Video Intelligence & RAG (YouTube & Facebook)")
st.markdown(
    "Grounded multi-video RAG chatbot across **YouTube** and **Facebook Reels/Videos** with clickable timestamps, "
    "inline `.MP4` preview & download, hybrid search (FAISS + BM25), cross-encoder re-ranking, and executive reporting."
)

tab_rag, tab_summary = st.tabs(["💬 Multi-Video RAG Chatbot", "📋 Executive Summarizer"])

# ==============================================================================
# TAB 1: MULTI-VIDEO HYBRID RAG CHATBOT
# ==============================================================================
with tab_rag:
    with st.expander("📥 Step 1: Load Videos into Knowledge Base", expanded=not bool(st.session_state.indexed_videos)):
        rag_platform = st.radio(
            "Select Video Platform:",
            options=["YouTube", "Facebook"],
            horizontal=True,
            key="rag_platform_selector",
        )

        if rag_platform == "YouTube":
            raw_urls = st.text_area(
                "YouTube URLs or 11-Character Video IDs (one per line or comma-separated)",
                placeholder=(
                    "https://youtube.com"
                    "https://youtu.be"
                    "lw3skqIQPZA"
                ),
                height=100,
                key="yt_rag_urls",
            )
        else:
            fb_rag_urls = st.text_area(
                "Facebook Video or Reel URLs (one per line or comma-separated)",
                placeholder="https://facebook.com",
                height=100,
                key="fb_rag_urls",
            )

            if st.button("⬇️ Fetch Facebook Video (.MP4)", key="fetch_fb_mp4_btn"):
                fb_urls = extract_facebook_urls(fb_rag_urls)
                if not fb_urls:
                    st.error("Please enter a valid Facebook Video or Reel URL.")
                else:
                    target_url = build_facebook_url(fb_urls[0])
                    fb_id = target_url.rstrip("/").split("/")[-1] or "facebook_reel"
                    with st.spinner("Downloading Facebook video..."):
                        try:
                            video_bytes = download_facebook_video_bytes(target_url)
                            st.session_state["fb_video_bytes"] = video_bytes
                            st.session_state["fb_video_name"] = f"{fb_id}.mp4"
                        except Exception as exc:
                            st.error(f"Download failed (Facebook may require login on cloud servers): {exc}")

            if st.session_state.get("fb_video_bytes"):
                st.video(st.session_state["fb_video_bytes"])
                st.download_button(
                    label="💾 Save Video to Computer (.MP4)",
                    data=st.session_state["fb_video_bytes"],
                    file_name=st.session_state.get("fb_video_name", "facebook_video.mp4"),
                    mime="video/mp4",
                    use_container_width=True,
                )

        col_build, col_clear = st.columns([3, 1])
        with col_build:
            build_btn = st.button("⚡ Build Hybrid RAG Index", type="primary", use_container_width=True)
        with col_clear:
            if st.button("🗑️ Clear KB", use_container_width=True):
                st.session_state.rag_service = None
                st.session_state.indexed_videos = []
                st.session_state.all_chunks = []
                st.session_state.chat_messages = []
                st.session_state.rag_telemetry = None
                st.session_state.pop("fb_video_bytes", None)
                st.session_state.pop("fb_video_name", None)
                st.rerun()

        if build_btn:
            if not api_key.strip():
                st.error("Please enter your Google Gemini API Key in the sidebar first.")
            elif rag_platform == "YouTube":
                video_ids = extract_multiple_video_ids(raw_urls)
                if not video_ids:
                    st.error("No valid YouTube URLs or 11-character video IDs found.")
                else:
                    all_docs = []
                    loaded_ids = []
                    with st.status("Ingesting YouTube transcripts & building FAISS + BM25 index...", expanded=True) as status:
                        for vid in video_ids:
                            st.write(f"Fetching zero-dependency captions for `{vid}`...")
                            try:
                                segments = fetch_timestamped_captions(vid, api_key=api_key)
                            except VideoRestrictedError as err:
                                st.warning(f"⚠️ {err}")
                                continue
                            if not segments:
                                st.warning(f"⚠️ Could not extract captions for `{vid}`.")
                                continue
                            docs = chunk_transcript_segments(vid, segments)
                            all_docs.extend(docs)
                            loaded_ids.append(vid)
                            st.write(f"✅ `{vid}`: {len(docs)} timestamped chunks created.")

                        if not all_docs:
                            status.update(label="Failed to extract captions from any provided video.", state="error")
                        else:
                            st.write("Embedding with BGE & indexing into FAISS + BM25 + Cross-Encoder...")
                            st.session_state.rag_service = YouTubeRAGService(
                                documents=all_docs,
                                gemini_api_key=api_key,
                                model_name=model_name,
                            )
                            st.session_state.indexed_videos = loaded_ids
                            st.session_state.all_chunks = all_docs
                            st.session_state.chat_messages = []
                            st.session_state.rag_telemetry = None
                            status.update(
                                label=f"Knowledge Base Ready ({len(loaded_ids)} video(s), {len(all_docs)} chunks)",
                                state="complete",
                            )
            else:
                fb_urls = extract_facebook_urls(fb_rag_urls)
                if not fb_urls:
                    st.error("No valid Facebook Video or Reel URLs found.")
                else:
                    all_docs = []
                    loaded_ids = []
                    with st.status("Downloading Facebook video(s) & building FAISS + BM25 index...", expanded=True) as status:
                        for url in fb_urls:
                            clean_url = build_facebook_url(url)
                            fb_label = clean_url.rstrip("/").split("/")[-1] or "facebook_video"
                            st.write(f"Downloading & transcribing `{fb_label}` via Gemini...")
                            try:
                                segments = fetch_facebook_transcript(
                                    clean_url, api_key=api_key, model_name=model_name
                                )
                            except Exception as err:
                                st.warning(f"⚠️ Could not process `{clean_url}`: {err}")
                                continue
                            if not segments:
                                st.warning(f"⚠️ No speech/text segments extracted for `{clean_url}`.")
                                continue
                            docs = chunk_transcript_segments(fb_label, segments)
                            for d in docs:
                                d.metadata["url"] = clean_url
                            all_docs.extend(docs)
                            loaded_ids.append(fb_label)
                            st.write(f"✅ `{fb_label}`: {len(docs)} timestamped chunks created.")

                        if not all_docs:
                            status.update(label="Failed to extract content from any provided Facebook video.", state="error")
                        else:
                            st.write("Embedding with BGE & indexing into FAISS + BM25 + Cross-Encoder...")
                            st.session_state.rag_service = YouTubeRAGService(
                                documents=all_docs,
                                gemini_api_key=api_key,
                                model_name=model_name,
                            )
                            st.session_state.indexed_videos = loaded_ids
                            st.session_state.all_chunks = all_docs
                            st.session_state.chat_messages = []
                            st.session_state.rag_telemetry = None
                            status.update(
                                label=f"Knowledge Base Ready ({len(loaded_ids)} video(s), {len(all_docs)} chunks)",
                                state="complete",
                            )
    if st.session_state.rag_service is not None:
        st.info(f"**Active Knowledge Base:** {', '.join(f'`{v}`' for v in st.session_state.indexed_videos)}")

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
        if user_q := st.chat_input("Ask a question grounded in the loaded video(s)..."):
            st.session_state.chat_messages.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            with st.chat_message("assistant"):
                with st.spinner("Searching hybrid index & re-ranking passages..."):
                    result = st.session_state.rag_service.ask(
                        question=user_q,
                        chat_history=st.session_state.chat_messages[:-1],
                    )
                st.markdown(result["answer"])
                if result["sources"]:
                    links = " • ".join(
                        f"[▶ {src['timestamp']} (`{src['video_id']}`)]({src['url']})"
                        for src in result["sources"]
                    )
                    st.caption(f"**Jump to moment:** {links}")

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
            st.session_state.rag_telemetry = {
                "latency_sec": result["latency_sec"],
                "chunks_used": len(result["sources"]),
                "prompt_tokens": result["prompt_tokens"],
                "output_tokens": result["output_tokens"],
                "rewritten_query": result["rewritten_query"],
            }
            st.rerun()

        # Export Knowledge Base Chunks & Chat Session immediately after loading videos
        if st.session_state.all_chunks:
            st.divider()
            transcript_dump = (
                clean_chat_history(st.session_state.chat_messages)
                if st.session_state.chat_messages
                else "No Q&A turns recorded yet. Full timestamped knowledge base chunks are attached below."
            )
            source_ids = ", ".join(st.session_state.indexed_videos)
            kb_chunks = st.session_state.all_chunks

            c_txt, c_docx = st.columns(2)
            with c_txt:
                st.download_button(
                    label="📄 Export Report & Chunks (.TXT)",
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
                    label="📘 Export Report & Chunks (.DOCX)",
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
# ==============================================================================
# TAB 2: EXECUTIVE SINGLE-VIDEO SUMMARIZER
# ==============================================================================
with tab_summary:
    mode = st.selectbox(
        "Analysis Mode",
        options=[
            "Executive Summary (3 sentences)",
            "Key Takeaways & Action Items",
            "Detailed Brief",
            "Full Transcription",
            "Custom Prompt",
        ],
    )

    custom_prompt = ""
    if mode == "Custom Prompt":
        custom_prompt = st.text_area(
            "Custom Instruction",
            placeholder="e.g., Extract all technical architecture decisions and tools mentioned.",
        )

    sum_platform = st.radio(
        "Select Video Platform:",
        options=["YouTube", "Facebook"],
        horizontal=True,
        key="summary_platform_selector",
    )

    if sum_platform == "YouTube":
        raw_url = st.text_input(
            "Single YouTube URL or Video ID",
            placeholder="e.g., https://youtube.com or wjZofJX0v4M",
        )
    else:
        fb_sum_url = st.text_input(
            "Single Facebook Video or Reel URL",
            placeholder="e.g., https://facebook.com",
        )

    with st.expander("📝 Fallback: Paste Transcript Manually (for restricted videos)"):
        manual_transcript = st.text_area(
            "Raw Video Transcript",
            placeholder="Paste transcript text here if direct video ingestion is blocked...",
            height=130,
        )

    if st.button("🚀 Run Executive Analysis", type="primary", use_container_width=True):
        if not api_key.strip():
            st.error("Please enter your Google Gemini API Key in the sidebar first.")
        elif mode == "Custom Prompt" and not custom_prompt.strip():
            st.error("Please enter a custom instruction.")
        elif sum_platform == "Facebook":
            fb_urls = extract_facebook_urls(fb_sum_url)
            if not fb_urls and not manual_transcript.strip():
                st.error("Please provide a valid Facebook Video/Reel URL or paste a manual transcript.")
            elif manual_transcript.strip():
                with st.spinner(f"Analyzing manual transcript with {model_name}..."):
                    try:
                        res = run_cached_analysis(
                            api_key=api_key,
                            model_name=model_name,
                            video_id="manual_transcript",
                            mode=mode,
                            custom_prompt=custom_prompt,
                            manual_transcript=manual_transcript,
                        )
                        st.session_state.summary_result = res
                        st.session_state.summary_history.append(
                            {
                                "video_id": "manual_transcript",
                                "mode": mode,
                                "ingestion": res["ingestion_mode"],
                            }
                        )
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")
            else:
                target_fb = build_facebook_url(fb_urls[0])
                fb_label = target_fb.rstrip("/").split("/")[-1] or "facebook_video"
                task_prompt = custom_prompt if mode == "Custom Prompt" else f"Provide a {mode} of this video."
                with st.spinner(f"Downloading & analyzing Facebook video with {model_name}..."):
                    try:
                        import time as _time
                        t0 = _time.time()
                        fb_resp = summarize_facebook_video(
                            target_fb, api_key=api_key, prompt=task_prompt, model_name=model_name
                        )
                        latency = round(_time.time() - t0, 2)
                        usage = getattr(fb_resp, "usage_metadata", None)
                        res = {
                            "video_id": fb_label,
                            "source_url": target_fb,
                            "mode": mode,
                            "text": fb_resp.text,
                            "model": model_name,
                            "latency_sec": latency,
                            "prompt_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                            "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                            "ingestion_mode": "Facebook Download + File API",
                        }
                        st.session_state.summary_result = res
                        st.session_state.summary_history.append(
                            {
                                "video_id": fb_label,
                                "mode": mode,
                                "ingestion": res["ingestion_mode"],
                            }
                        )
                    except Exception as exc:
                        st.error(f"Facebook analysis failed: {exc}")
        else:
            video_id = extract_video_id(raw_url)
            if not video_id and not manual_transcript.strip():
                st.error("Please provide a valid YouTube URL/ID or paste a manual transcript.")
            else:
                target_id = video_id or "manual_transcript"
                with st.spinner(f"Analyzing with {model_name}..."):
                    try:
                        res = run_cached_analysis(
                            api_key=api_key,
                            model_name=model_name,
                            video_id=target_id,
                            mode=mode,
                            custom_prompt=custom_prompt,
                            manual_transcript=manual_transcript,
                        )
                        st.session_state.summary_result = res
                        st.session_state.summary_history.append(
                            {
                                "video_id": target_id,
                                "mode": mode,
                                "ingestion": res["ingestion_mode"],
                            }
                        )
                    except VideoRestrictedError as err:
                        st.error(f"Restricted Video: {err}")
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")

    if st.session_state.summary_result:
        res = st.session_state.summary_result
        st.divider()

        # Row 1: Wide cards so long strings like "Direct Video Stream" never overlap
        r1_c1, r1_c2 = st.columns(2)
        r1_c1.metric("Ingestion Mode", res["ingestion_mode"])
        r1_c2.metric("Model", res["model"])

        # Row 2: Numeric telemetry
        r2_c1, r2_c2, r2_c3 = st.columns(3)
        r2_c1.metric("Latency", f"{res['latency_sec']}s")
        r2_c2.metric("Input Tokens", f"{res['prompt_tokens']:,}")
        r2_c3.metric("Output Tokens", f"{res['output_tokens']:,}")

        st.subheader(f"📋 {res['mode']}")
        st.markdown(res["text"])

        if res.get("source_url"):
            source_label = res["source_url"]
        elif res["video_id"] != "manual_transcript":
            source_label = build_youtube_url(res["video_id"])
        else:
            source_label = "Manual Transcript"

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="📄 Download Report (.TXT)",
                data=generate_txt_report(res["mode"], source_label, res["text"]),
                file_name=f"{res['video_id']}_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label="📘 Download Report (.DOCX)",
                data=generate_docx_report(res["mode"], source_label, res["text"]),
                file_name=f"{res['video_id']}_summary.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )

# --- Fixed Dark Branding Footer ---
render_brand_footer()
