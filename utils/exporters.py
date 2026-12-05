import io
from datetime import datetime, timezone
from docx import Document

def generate_txt_report(task: str, source: str, content: str) -> io.BytesIO:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report = (
        f"GEMINI VIDEO INTELLIGENCE REPORT\n"
        f"{'=' * 40}\n"
        f"Task:      {task}\n"
        f"Source:    {source}\n"
        f"Generated: {timestamp}\n"
        f"{'=' * 40}\n\n"
        f"{content}\n"
    )
    return io.BytesIO(report.encode("utf-8"))

def generate_docx_report(task: str, source: str, content: str) -> io.BytesIO:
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

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
