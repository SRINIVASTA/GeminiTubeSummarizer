import io
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
from docx import Document

def _format_chunks_section(chunks: Optional[List[Any]]) -> str:
    if not chunks:
        return ""
    lines = [
        "\n" + "=" * 40,
        f"KNOWLEDGE BASE CHUNKS ({len(chunks)} Total)",
        "=" * 40,
    ]
    for i, doc in enumerate(chunks, start=1):
        meta = getattr(doc, "metadata", {}) or {}
        vid = meta.get("video_id", "")
        ts = meta.get("timestamp", "0:00")
        text = getattr(doc, "page_content", str(doc)).strip()
        lines.append(f"{i}. [{vid} | {ts}] {text}")
    return "\n\n".join(lines) + "\n"

def clean_chat_history(messages: List[Dict]) -> str:
    """Filters out failed RAG turns where no answer was found in the video."""
    cleaned_blocks = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "user" and i + 1 < len(messages):
            reply = messages[i + 1]
            if "I couldn't find that in this video." in reply.get("content", ""):
                i += 2
                continue
            cleaned_blocks.append(
                f"USER:\n{msg['content'].strip()}\n\nASSISTANT:\n{reply['content'].strip()}"
            )
            i += 2
        else:
            cleaned_blocks.append(
                f"{msg.get('role', 'INFO').upper()}:\n{msg.get('content', '').strip()}"
            )
            i += 1
    return "\n\n".join(cleaned_blocks)

def generate_txt_report(
    task: str,
    source: str,
    content: str,
    chunks: Optional[List[Any]] = None,
) -> io.BytesIO:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    chunks_appendix = _format_chunks_section(chunks)
    report = (
        f"GEMINI VIDEO INTELLIGENCE REPORT\n"
        f"{'=' * 40}\n"
        f"Task:      {task}\n"
        f"Source:    {source}\n"
        f"Generated: {timestamp}\n"
        f"{'=' * 40}\n\n"
        f"{content}\n"
        f"{chunks_appendix}"
    )
    return io.BytesIO(report.encode("utf-8"))

def generate_docx_report(
    task: str,
    source: str,
    content: str,
    chunks: Optional[List[Any]] = None,
) -> io.BytesIO:
    doc = Document()
    doc.add_heading("Video Intelligence Report", level=1)

    meta = doc.add_paragraph()
    meta.add_run("Analysis Type: ").bold = True
    meta.add_run(f"{task}\n")
    meta.add_run("Source: ").bold = True
    meta.add_run(f"{source}\n")
    meta.add_run("Generated (UTC): ").bold = True
    meta.add_run(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))

    doc.add_heading("Output", level=2)
    doc.add_paragraph(content)

    if chunks:
        doc.add_heading(f"Knowledge Base Chunks ({len(chunks)} Total)", level=2)
        for i, chunk_doc in enumerate(chunks, start=1):
            meta_info = getattr(chunk_doc, "metadata", {}) or {}
            vid = meta_info.get("video_id", "")
            ts = meta_info.get("timestamp", "0:00")
            text = getattr(chunk_doc, "page_content", str(chunk_doc)).strip()
            p = doc.add_paragraph()
            p.add_run(f"{i}. [{vid} | {ts}] ").bold = True
            p.add_run(text)

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
