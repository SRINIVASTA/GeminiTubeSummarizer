import os
import re
import time
import tempfile
import yt_dlp
from google import genai


def extract_facebook_urls(raw_text: str) -> list[str]:
    """Extracts valid Facebook Reel, Watch, or Video URLs from user input."""
    if not raw_text:
        return []
    fb_pattern = r"https?://(?:www\.|m\.)?(?:facebook\.com/(?:reel/|watch/?\?v=|[^/\s]+/videos/)|fb\.watch/)[^\s,]+"
    return list(dict.fromkeys(re.findall(fb_pattern, raw_text.strip())))


def _download_and_upload_fb(fb_url: str, api_key: str):
    """Downloads a public Facebook video via yt-dlp and uploads it to Gemini File API."""
    client = genai.Client(api_key=api_key)
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, "fb_video.mp4")

    ydl_opts = {
        "format": "best[ext=mp4]/best",
        "outtmpl": temp_path,
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([fb_url])

        uploaded_file = client.files.upload(file=temp_path)
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)

        return client, uploaded_file
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def fetch_facebook_transcript(fb_url: str, api_key: str, model_name: str = "gemini-2.5-flash") -> list[dict]:
    """
    Returns timestamped transcript segments in the exact format expected by utils/chunker.py:
    [{'start': float, 'duration': float, 'text': str}, ...]
    """
    client, uploaded_file = _download_and_upload_fb(fb_url, api_key)
    try:
        prompt = (
            "Transcribe all spoken dialogue and key on-screen text from this video accurately. "
            "Format every segment on a new line strictly as: [SECONDS] Spoken text "
            "(for example: [0] Welcome to the demo. [6] Here is how the score works.). "
            "Output ONLY the timestamped lines."
        )
        response = client.models.generate_content(
            model=model_name,
            contents=[uploaded_file, prompt]
        )
    finally:
        client.files.delete(name=uploaded_file.name)

    segments = []
    for line in (response.text or "").splitlines():
        match = re.match(r"^\[(\d+(?:\.\d+)?)\]\s*(.+)$", line.strip())
        if match:
            segments.append({
                "start": float(match.group(1)),
                "duration": 5.0,
                "text": match.group(2).strip()
            })
    return segments


def summarize_facebook_video(fb_url: str, api_key: str, prompt: str, model_name: str = "gemini-2.5-flash"):
    """Runs direct multimodal Executive Summarization on a Facebook video."""
    client, uploaded_file = _download_and_upload_fb(fb_url, api_key)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=[uploaded_file, prompt]
        )
        return response
    finally:
        client.files.delete(name=uploaded_file.name)

def download_facebook_video_bytes(fb_url: str) -> bytes:
    """Downloads a Facebook Reel/Video via yt-dlp and returns the MP4 bytes."""
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, "fb_video.mp4")

    ydl_opts = {
        "format": "best[ext=mp4]/best",
        "outtmpl": temp_path,
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([fb_url])

        with open(temp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

