from typing import List, Dict, Any
from langchain_core.documents import Document


def format_timestamp(seconds: float) -> str:
    total_sec = int(seconds)
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours}:{mins:02d}:{secs:02d}" if hours else f"{mins}:{secs:02d}"


def chunk_transcript_segments(
    video_id: str,
    segments: List[Dict[str, Any]],
    window_sec: float = 45.0,
    overlap_sec: float = 10.0,
) -> List[Document]:
    """Groups caption segments into time-bounded LangChain Documents with timestamp metadata."""
    if not segments:
        return []

    total_duration = segments[-1]["start"] - segments[0]["start"]
    if total_duration < 120.0:
        window_sec = 15.0
        overlap_sec = 3.0

    chunks: List[Document] = []
    i = 0
    n = len(segments)

    while i < n:
        start_time = segments[i]["start"]
        end_limit = start_time + window_sec
        texts = []
        j = i

        while j < n and segments[j]["start"] < end_limit:
            texts.append(segments[j]["text"])
            j += 1

        ts_label = format_timestamp(start_time)
        watch_link = f"https://www.youtube.com/watch?v={video_id}&t={int(start_time)}s"
        chunk_text = f"[{video_id} | ▶ {ts_label}] " + " ".join(texts)

        chunks.append(
            Document(
                page_content=chunk_text,
                metadata={
                    "video_id": video_id,
                    "start_sec": int(start_time),
                    "timestamp": ts_label,
                    "url": watch_link,
                },
            )
        )

        if j >= n:
            break

        next_start = max(start_time + 1.0, end_limit - overlap_sec)
        while i < n and segments[i]["start"] < next_start:
            i += 1

    return chunks
