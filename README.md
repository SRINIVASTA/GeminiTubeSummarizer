# 🎬 Gemini YouTube Video Intelligence & Multi-Video RAG

A cloud-ready Streamlit web application for **Multi-Video Hybrid RAG Q&A**, **Executive YouTube Video Summarization**, **YouTube-Masked Word Cloud Topic Analytics**, and structured **TXT/DOCX Intelligence Reporting** powered by **Google Gemini 2.5 Flash & Pro**.

## About

**Gemini YouTube Video Intelligence & RAG** provides an enterprise-grade, dual-mode workspace for turning single or multiple YouTube videos, YouTube Shorts, or raw video transcripts into a searchable knowledge base and executive report suite with live token and latency telemetry.

Built and maintained by [@SRINIVASTA](https://github.com/SRINIVASTA), this repository combines **FAISS + BM25 Hybrid Search**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Re-Ranking (`ms-marco-MiniLM-L-6-v2`)**, **Conversational Query Rewriting**, and **Direct Multimodal Video Streaming**.

<img src="assets/desktop.png">

## Modules in this repo

| Module | Description |
| :--- | :--- |
| `app.py` | Stateful dual-tab Streamlit web interface featuring the **Multi-Video RAG Chatbot**, **Executive Summarizer**, **YouTube-Masked Word Cloud** visualizer, live sidebar telemetry, and instant report downloads. |
| `services/rag_service.py` | Hybrid retrieval & re-ranking engine combining **BGE (`BAAI/bge-small-en-v1.5`) FAISS** vector search, **BM25** lexical search, **Reciprocal Rank Fusion**, **Cross-Encoder** scoring, conversational query rewriting, and cited-only timestamp filtering. |
| `services/gemini_service.py` | Core Gemini 2.5 API client (`gemini-2.5-flash` / `gemini-2.5-pro`) with exponential backoff retries (`429`/`503`), direct YouTube `FileData` streaming, and zero-dependency caption extraction. |
| `utils/chunker.py` | Sliding-window transcript segmenter that groups captions into timestamped LangChain `Document` chunks with deep-linked YouTube URLs (`&t=Xs`). |
| `utils/validators.py` | Regex-based single and multi-video YouTube URL and 11-character ID extractor (`watch?v=`, `shorts/`, `youtu.be/`, `embed/`, or bare IDs) with canonical URL normalization. |
| `utils/exporters.py` | Structured report generator that filters out empty/failed turns, bundles all indexed knowledge base chunks, and builds timestamped `.txt` and formatted `.docx` Word intelligence reports. |

### Architecture & Workflow

```mermaid
flowchart TD
    subgraph User_Interface_Layer["User Interface Layer - Streamlit"]
        A["app.py<br>Dual-Tab Web Gateway"] e1@-->|"URLs / IDs / Transcript"| B["utils/validators.py<br>Single & Multi-Video ID Parser"]
        B e2@-->|"Tab 1: Multi-Video RAG"| C["utils/chunker.py<br>Timestamped Sliding-Window Chunker"]
        B e3@-->|"Tab 2: Executive Summarizer"| G["services/gemini_service.py<br>Gemini 2.5 Flash / Pro"]
    end

    subgraph Hybrid_RAG_Layer["Multi-Video Hybrid RAG Engine (services/rag_service.py)"]
        C e4@-->|"Embed & Index"| D["FAISS (BGE-Small) + BM25<br>Reciprocal Rank Fusion"]
        C e5@-->|"Topic Visualization"| V["YouTube-Masked Word Cloud<br>& Timestamp Inspector"]
        D e6@-->|"Query Rewrite + Re-Rank"| E["Cross-Encoder (MiniLM-L-6)<br>& Cited Timestamp Filter"]
        E e7@-->|"Grounded Excerpts + Telemetry"| H["Session State & Sidebar Telemetry<br>Latency, Chunks & Token Metrics"]
    end

    subgraph Direct_Ingestion_Layer["Direct Video Intelligence Service"]
        G e8@-->|"Primary / Fallback Stream"| F["Multimodal Video Stream<br>or Caption Fallback"]
        F e9@-->|"Summary + Usage Metadata"| H
    end

    subgraph Report_Export_Layer["Structured Report Export Layer"]
        H e10@-->|"Clean History + All Chunks"| I["utils/exporters.py<br>Timestamped Report Builder"]
        I e11@-->|"UTF-8 Plain Text"| J["Download .TXT Report"]
        I e12@-->|"Formatted Headings & Metadata"| K["Download .DOCX Report"]
    end

    e1@{ animate: true }
    e2@{ animate: true }
    e3@{ animate: true }
    e4@{ animate: true }
    e5@{ animate: true }
    e6@{ animate: true }
    e7@{ animate: true }
    e8@{ animate: true }
    e9@{ animate: true }
    e10@{ animate: true }
    e11@{ animate: true }
    e12@{ animate: true }
```

### Key Capabilities

* **Grounded Multi-Video RAG Chatbot:** Index one or multiple YouTube videos simultaneously, ask follow-up questions with **conversational query rewriting**, and jump directly to exact video moments via verified clickable timestamps (`[▶ MM:SS](URL)`).
* **Hybrid Retrieval & Cross-Encoder Re-Ranking:** Blends semantic dense retrieval (**FAISS + `BAAI/bge-small-en-v1.5`**) with keyword sparse retrieval (**BM25**), merges rankings via **Reciprocal Rank Fusion**, and scores top passages with **`cross-encoder/ms-marco-MiniLM-L-6-v2`**.
* **Visual Topic Analytics & Chunk Inspector:** Generates a dark-themed, **YouTube-masked Word Cloud** alongside an interactive timestamped chunk viewer so users can spot key themes and suggested search terms at a glance.
* **Multi-Mode Executive Summarizer:** Supports *Executive Summary (3 sentences)*, *Key Takeaways & Action Items*, *Detailed Brief*, *Full Transcription*, and *Custom Prompt* modes using direct multimodal video streaming or automatic caption fallback.
* **Clean Intelligence Exports & Live Telemetry:** Tracks turn-by-turn **Latency**, **Chunks Used**, **Input/Output Tokens**, and **Rewritten Search Queries**, while exporting cleaned Q&A logs plus full knowledge base chunks to `.txt` and `.docx`.

## Repository Structure

```text
GeminiTubeSummarizer/
├── .streamlit/
│   └── config.toml             # Production dark theme & XSRF protection settings
├── assets/
│   └── desktop.png             # Application screenshot preview
├── services/
│   ├── __init__.py
│   ├── gemini_service.py       # Gemini 2.5 client, retries, telemetry & caption fallback
│   └── rag_service.py          # Hybrid search (FAISS + BM25), RRF, Cross-Encoder & query rewriter
├── utils/
│   ├── __init__.py
│   ├── chunker.py              # Timestamped transcript chunker with deep-link metadata
│   ├── validators.py           # Single & multi-video YouTube URL / Video ID parser
│   └── exporters.py            # Cleaned chat + knowledge base TXT and DOCX report builders
├── app.py                      # Main dual-tab Streamlit web interface & Word Cloud visualizer
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md
```

## Installation & Local Setup

You can clone and run **Gemini YouTube Video Intelligence & RAG** locally across Windows, macOS, and Linux:

### 1. Clone the repository

```bash
git clone https://github.com
cd GeminiTubeSummarizer
```

### 2. Set up Python environment

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API key

You can either enter your **Google Gemini API Key** directly in the app sidebar at runtime, or configure it in `.streamlit/secrets.toml` for automatic workspace authentication:

```toml
GOOGLE_API_KEY = "AIzaSy_your_actual_gemini_api_key_here"
```

### 4. Launch the application

```bash
streamlit run app.py
```

Open your browser and navigate to `http://localhost:8501`.

## License

This repository is licensed under the MIT License — Copyright (c) 2026 [SRINIVASTA](https://github.com/SRINIVASTA).

## Disclaimer

This project is intended for personal productivity, research, and content summarization. Users are responsible for complying with YouTube's Terms of Service, Google's Generative AI API policies, and applicable copyright guidelines when processing or distributing video transcripts and summaries.

## ⭐ Support & Contribution

If you clone, test, or build upon this repository, please consider giving it a **Star (⭐)** on GitHub—it helps others discover the project and supports continued development.

* **Found a bug or have an idea?** Open an [Issue](https://github.com).
* **Want to improve the code?** Feel free to **Fork** this repository and submit a Pull Request.

* **Lead Architect & Developer:** [Srinivasta](https://github.com/SRINIVASTA)

### 🌐 Let’s Connect

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/srinivas-t-a-557637119/)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/srinivasta)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:tasrinivass@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/SRINIVASTA)
[![Website](https://img.shields.io/badge/Website-000000?style=for-the-badge&logo=website&logoColor=white)](https://srinivasta.github.io)

💡 *“Bridging two decades of financial wisdom with modern AI to deliver real-world, data-powered solutions.”*
