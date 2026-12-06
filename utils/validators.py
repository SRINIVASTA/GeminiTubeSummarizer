import re
from typing import Optional, List

YOUTUBE_ID_PATTERN = re.compile(
    r"(?:v=|\/shorts\/|youtu\.be\/|\/embed\/|^)([a-zA-Z0-9_-]{11})(?:[&?\/]|$)"
)


def extract_video_id(raw_input: str) -> Optional[str]:
    """Extracts and validates a single 11-character YouTube video ID."""
    if not raw_input or not raw_input.strip():
        return None
    match = YOUTUBE_ID_PATTERN.search(raw_input.strip())
    return match.group(1) if match else None


def extract_multiple_video_ids(raw_text: str) -> List[str]:
    """Extracts unique 11-character YouTube video IDs from multiline/comma-separated input."""
    if not raw_text or not raw_text.strip():
        return []
    tokens = re.split(r"[\s,]+", raw_text.strip())
    seen = set()
    video_ids = []
    for token in tokens:
        vid = extract_video_id(token)
        if vid and vid not in seen:
            seen.add(vid)
            video_ids.append(vid)
    return video_ids


def build_watch_url(video_id: str, start_sec: Optional[int] = None) -> str:
    url = f"https://www.youtube.com/watch?v={video_id}"
    if start_sec is not None:
        url += f"&t={int(start_sec)}s"
    return url
