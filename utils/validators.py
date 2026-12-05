import re
from typing import Optional

YOUTUBE_ID_PATTERN = re.compile(
    r"(?:v=|\/shorts\/|youtu\.be\/|\/embed\/|^)([a-zA-Z0-9_-]{11})(?:[&?\/]|$)"
)

def extract_video_id(raw_input: str) -> Optional[str]:
    """Extracts and validates an 11-character YouTube video ID."""
    if not raw_input or not raw_input.strip():
        return None
    match = YOUTUBE_ID_PATTERN.search(raw_input.strip())
    return match.group(1) if match else None

def build_watch_url(video_id: str) -> str:
    return "https://www.youtube.com/watch?v=" + video_id
