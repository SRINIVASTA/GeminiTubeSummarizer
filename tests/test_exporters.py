from docx import Document
from utils.exporters import generate_txt_report, generate_docx_report


def test_generate_txt_report():
    buf = generate_txt_report("Executive Summary", "https://www.youtube.com/watch?v=hIQKfGRkKDQ", "Sample summary.")
    text = buf.read().decode("utf-8")
    assert "GEMINI VIDEO INTELLIGENCE REPORT" in text
    assert "Executive Summary" in text
    assert "Sample summary." in text


def test_generate_docx_report():
    buf = generate_docx_report("Executive Summary", "Manual Transcript", "Sample DOCX body.")
    doc = Document(buf)
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Video Intelligence Report" in full_text
    assert "Sample DOCX body." in full_text
