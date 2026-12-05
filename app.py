import streamlit as st
import io
import re
from google import genai
from google.genai import types
from google.api_core import retry
from docx import Document

# 1. Must be the very first Streamlit command
st.set_page_config(page_title="🎬 Gemini YouTube Summarizer", layout="wide")

# --- Dark theme CSS + Centered Title ---
st.markdown(
    """
    <style>
    h1 {
        text-align: center;
        color: #e0e0e0;
        margin-bottom: 40px;
    }
    .stButton>button {
        background-color: #333 !important;
        color: #ddd !important;
        border: none !important;
    }
    .stButton>button:hover {
        background-color: #555 !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎥 Gemini YouTube Video Summarizer")

# Sidebar inputs with collapsed accessible labels
with st.sidebar:
    st.header("Settings")

    st.markdown("#### 🔑 Enter your Google API Key")
    api_key = st.text_input(
        "Google API Key",
        type="password",
        label_visibility="collapsed"
    )

    if not api_key and "GOOGLE_API_KEY" in st.secrets:
        api_key = st.secrets["GOOGLE_API_KEY"]

    st.markdown("#### 📺 Enter YouTube video URL or ID")
    youtube_url = st.text_input(
        "YouTube video URL or ID",
        placeholder="e.g. https://youtube.com or aAznmTycQyM",
        label_visibility="collapsed"
    )

    st.markdown("#### 🤖 Choose what you want to do:")
    task = st.radio(
        "Choose task",
        ["Summary (3 sentences)", "Full transcription", "Main points", "Brief explanation"],
        label_visibility="collapsed"
    )

    st.caption("ℹ️ Example test URL: [https://youtube.com](https://youtube.com)")

# Fetch button
fetch = st.button("🚀 Fetch")

# Helper functions
def normalize_youtube_url(user_input: str) -> str | None:
    """Extracts the 11-character video ID and returns a clean YouTube watch URL."""
    user_input = user_input.strip()
    match = re.search(r'(?:v=|\/shorts\/|youtu\.be\/|^)([a-zA-Z0-9_-]{11})(?:[&?\/]|$)', user_input)
    if match:
        return f"https://youtube.com{match.group(1)}"
    return None

def create_txt_file(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode('utf-8'))

def create_docx_file(text: str) -> io.BytesIO:
    doc = Document()
    doc.add_paragraph(text)
    f = io.BytesIO()
    doc.save(f)
    f.seek(0)
    return f

# Main logic
if api_key:
    client = genai.Client(api_key=api_key)

    # Retry logic for quota errors
    is_retriable = lambda e: (isinstance(e, genai.errors.APIError) and e.code in {429, 503})
    if not hasattr(genai.models.Models.generate_content, '__wrapped__'):
        genai.models.Models.generate_content = retry.Retry(predicate=is_retriable)(
            genai.models.Models.generate_content
        )

    if fetch:
        if not youtube_url:
            st.sidebar.warning("Please enter a YouTube URL or Video ID.")
        else:
            clean_url = normalize_youtube_url(youtube_url)
            if not clean_url:
                st.error("❌ Invalid YouTube URL or Video ID. Please check the link and try again.")
                st.stop()

            with st.spinner("Processing..."):
                prompt_map = {
                    "Summary (3 sentences)": "Please summarize the video in 3 sentences.",
                    "Full transcription": "Provide a full transcription of the video.",
                    "Main points": "What are the key points or takeaways from this video?",
                    "Brief explanation": "Briefly explain what this video is about."
                }

                user_prompt = prompt_map.get(task, "Please summarize the video.")

                try:
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=types.Content(
                            parts=[
                                types.Part(file_data=types.FileData(file_uri=clean_url)),
                                types.Part(text=user_prompt)
                            ]
                        )
                    )
                    text = response.text

                    st.success("✅ Done!")
                    st.markdown(f"### 📋 {task}")
                    st.write(text)

                    # Downloads
                    txt_file = create_txt_file(text)
                    docx_file = create_docx_file(text)

                    col1, col2 = st.columns(2)
                    with col1:
                        st.download_button(
                            label="📄 Download as TXT",
                            data=txt_file,
                            file_name="output.txt",
                            mime="text/plain"
                        )
                    with col2:
                        st.download_button(
                            label="📄 Download as DOCX",
                            data=docx_file,
                            file_name="output.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        )

                except Exception as e:
                    err_msg = str(e)
                    if "Cannot fetch content from the provided URL" in err_msg:
                        st.error(
                            "❌ Gemini could not access this YouTube video. "
                            "The creator may have disabled external access/embedding, "
                            "or the video is private, age-restricted, or too long for your API tier."
                        )
                    else:
                        st.error(f"❌ Error: {err_msg}")
else:
    st.sidebar.warning("⚠️ Please enter your Google API key to continue.")
