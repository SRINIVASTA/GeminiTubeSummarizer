from langchain_core.documents import Document
from utils.chunker import chunk_transcript_segments
from utils.exporters import clean_chat_history, generate_txt_report


def test_chunk_transcript_segments_creates_timestamped_docs():
    segments = [
        {"text": "Welcome to AeroGuard.", "start": 0.0, "duration": 5.0},
        {"text": "Live air quality for Visakhapatnam.", "start": 12.0, "duration": 6.0},
        {"text": "Download single page PDF report.", "start": 65.0, "duration": 5.0},
    ]
    docs = chunk_transcript_segments("lw3skqIQPZA", segments)

    assert len(docs) >= 1
    assert isinstance(docs[0], Document)
    assert docs[0].metadata["video_id"] == "lw3skqIQPZA"
    assert "timestamp" in docs[0].metadata
    assert "https://youtube.com" in docs[0].metadata["url"]


def test_clean_chat_history_filters_failed_turns():
    messages = [
        {"role": "user", "content": "random unrelated question"},
        {"role": "assistant", "content": "I couldn't find that in this video."},
        {"role": "user", "content": "What is AeroGuard?"},
        {"role": "assistant", "content": "A global air quality app [▶ 0:00](https://youtube.com)."},
    ]
    cleaned = clean_chat_history(messages)

    assert "random unrelated question" not in cleaned
    assert "I couldn't find that in this video." not in cleaned
    assert "What is AeroGuard?" in cleaned
    assert "A global air quality app" in cleaned


def test_generate_txt_report_includes_kb_chunks():
    docs = [
        Document(
            page_content="[lw3skqIQPZA | ▶ 0:00] Welcome to AeroGuard.",
            metadata={"video_id": "lw3skqIQPZA", "timestamp": "0:00", "url": "https://youtube.com"},
        )
    ]
    buf = generate_txt_report("Multi-Video RAG Q&A", "lw3skqIQPZA", "USER:\nHi\n\nASSISTANT:\nHello", chunks=docs)
    content = buf.getvalue().decode("utf-8")

    assert "KNOWLEDGE BASE CHUNKS (1 Total)" in content
    assert "Welcome to AeroGuard." in content
