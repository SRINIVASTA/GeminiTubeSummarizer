# 🎬 Gemini Video Intelligence & Multi-Video RAG (YouTube & Facebook)

A cloud-ready Streamlit web application for **Multi-Video Hybrid RAG Q&A**, **Executive Video Summarization** across **YouTube and Facebook**, **Inline Facebook `.MP4` Preview & Local Download**, **Word Cloud Topic Analytics**, and structured **TXT/DOCX Intelligence Reporting** powered by **Google Gemini 2.5 Flash & Pro**.

## About

**Gemini Video Intelligence & RAG** provides an enterprise-grade, dual-mode workspace for turning single or multiple YouTube videos, YouTube Shorts, Facebook Reels/Videos, or raw video transcripts into a searchable knowledge base and executive report suite with live token and latency telemetry.

Built and maintained by [@SRINIVASTA](https://github.com/SRINIVASTA), this repository combines **FAISS + BM25 Hybrid Search**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Re-Ranking (`ms-marco-MiniLM-L-6-v2`)**, **Conversational Query Rewriting**, **Direct YouTube Multimodal Video Streaming**, and **Automated Facebook Video Ingestion, Preview & `.MP4` Download (`yt-dlp` + Gemini File API)**.

<img src="assets/desktop.png">

## Modules in this repo



| Module | Description |
| :--- | :--- |
| `app.py` | Stateful dual-tab Streamlit web interface featuring separate **YouTube** and **Facebook** platform selectors, inline Facebook `.MP4` video preview and download, the **Multi-Video RAG Chatbot**, **Executive Summarizer**, **Word Cloud** visualizer, live sidebar telemetry, and instant report downloads. |
| `services/rag_service.py` | Hybrid retrieval & re-ranking engine combining **BGE (`BAAI/bge-small-en-v1.5`) FAISS** vector search, **BM25** lexical search, **Reciprocal Rank Fusion**, **Cross-Encoder** scoring, conversational query rewriting, and cited-only timestamp filtering. |
| `services/gemini_service.py` | Core Gemini 2.5 API client (`gemini-2.5-flash` / `gemini-2.5-pro`) with exponential backoff retries (`429`/`503`), direct YouTube `FileData` streaming, and zero-dependency caption extraction. |
| `services/facebook_service.py` | Dedicated Facebook video and Reel ingestion module using `yt-dlp` extraction (`download_facebook_video_bytes`) and the **Gemini File API** to generate timestamped transcript segments for RAG indexing, direct multimodal summaries, and local `.MP4` downloads. |
| `utils/chunker.py` | Sliding-window transcript segmenter that groups captions into timestamped LangChain `Document` chunks with deep-linked source URLs (`&t=Xs` for YouTube and canonical links for Facebook). |
| `utils/validators.py` | Regex-based single and multi-video YouTube URL and 11-character ID extractor (`watch?v=`, `shorts/`, `youtu.be/`, `embed/`, or bare IDs) with canonical URL normalization. |
| `utils/exporters.py` | Structured report generator that filters out empty/failed turns, bundles all indexed knowledge base chunks, and builds timestamped `.txt` and formatted `.docx` Word intelligence reports. |

### Architecture & Workflow

```mermaid
flowchart TD
  %% Interfaces
  node_video_analyst(("Video Analyst"))
  node_geminitube_workspace["GeminiTube Workspace<br/>[app.py]"]
  node_legacy_summarizer["Legacy Summarizer<br/>[p.py]"]

  %% Internal Modules
  subgraph Core_Services ["Services & Utilities"]
    direction LR
    node_video_id_validator["Video ID Validator<br/>[validators.py]"]
    node_caption_and_gemini_service["YouTube & Gemini Service<br/>[gemini_service.py]"]
    node_facebook_video_service["Facebook Video Service<br/>[facebook_service.py]"]
    node_timestamped_chunker["Timestamped Chunker<br/>[chunker.py]"]
    node_hybrid_rag_engine["Hybrid RAG Engine<br/>[rag_service.py]"]
    node_ui_components["UI Components<br/>[ui_components.py]"]
    node_txt_and_docx_exporters["TXT & DOCX Exporters<br/>[exporters.py]"]
  end

  %% External Services
  subgraph External_APIs ["External Platforms & AI"]
    direction LR
    node_youtube{{"YouTube"}}
    node_facebook{{"Facebook"}}
    node_google_gemini{{"Google Gemini 2.5"}}
  end

  %% Animated Live Data Flows
  node_video_analyst e1@==>|"Submits URLs & Queries"| node_geminitube_workspace
  e1@{ animate: true }

  node_geminitube_workspace e2@-->|"Validates YouTube IDs"| node_video_id_validator
  e2@{ animate: true }

  node_geminitube_workspace e3@-->|"YT Captions / Stream"| node_caption_and_gemini_service
  e3@{ animate: true }

  node_geminitube_workspace e4@-->|"FB .MP4 / Transcript"| node_facebook_video_service
  e4@{ animate: true }

  node_facebook_video_service e5@-.->|"Inline .MP4 & Download"| node_geminitube_workspace
  e5@{ animate: true }

  node_geminitube_workspace e6@-->|"Segments Transcripts"| node_timestamped_chunker
  e6@{ animate: true }

  node_timestamped_chunker e7@==>|"Indexes Chunks"| node_hybrid_rag_engine
  e7@{ animate: true }

  node_geminitube_workspace e8@==>|"Hybrid Search & Re-Rank"| node_hybrid_rag_engine
  e8@{ animate: true }

  node_geminitube_workspace e9@-->|"Word Cloud & Telemetry"| node_ui_components
  e9@{ animate: true }

  node_geminitube_workspace e10@-->|"Exports .TXT / .DOCX"| node_txt_and_docx_exporters
  e10@{ animate: true }

  %% External Service Connections
  node_caption_and_gemini_service e11@<-->|"Captions & Stream"| node_youtube
  e11@{ animate: true }

  node_caption_and_gemini_service e12@<-->|"Multimodal Inference"| node_google_gemini
  e12@{ animate: true }

  node_facebook_video_service e13@<-->|"yt-dlp .MP4 Extract"| node_facebook
  e13@{ animate: true }

  node_facebook_video_service e14@<-->|"File API & Summary"| node_google_gemini
  e14@{ animate: true }

  node_hybrid_rag_engine e15@<-->|"Query Rewrite & RAG"| node_google_gemini
  e15@{ animate: true }

  node_legacy_summarizer e16@<-->|"Direct Summary"| node_google_gemini
  e16@{ animate: true }
```

### Key Capabilities

* **Dual-Platform Video Ingestion & Local Save (YouTube & Facebook):** Switch seamlessly between **YouTube** (via direct multimodal `FileData` streaming and zero-dependency caption extraction) and **Facebook Reels/Videos** (via automated `yt-dlp` extraction, inline video preview, one-click `.MP4` download, and Gemini File API processing).
* **Grounded Multi-Video RAG Chatbot:** Index one or multiple YouTube or Facebook videos simultaneously, ask follow-up questions with **conversational query rewriting**, and jump directly to exact video moments via verified clickable timestamps (`[▶ MM:SS](URL)`).
* **Hybrid Retrieval & Cross-Encoder Re-Ranking:** Blends semantic dense retrieval (**FAISS + `BAAI/bge-small-en-v1.5`**) with keyword sparse retrieval (**BM25**), merges rankings via **Reciprocal Rank Fusion**, and scores top passages with **`cross-encoder/ms-marco-MiniLM-L-6-v2`**.
* **Visual Topic Analytics & Chunk Inspector:** Generates a dark-themed **Word Cloud** alongside an interactive timestamped chunk viewer so users can spot key themes and suggested search terms at a glance.
* **Multi-Mode Executive Summarizer:** Supports *Executive Summary (3 sentences)*, *Key Takeaways & Action Items*, *Detailed Brief*, *Full Transcription*, and *Custom Prompt* modes using direct multimodal video streaming, Facebook File API ingestion, or manual transcript fallback.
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
│   ├── gemini_service.py       # Gemini 2.5 YouTube client, retries, telemetry & caption fallback
│   ├── facebook_service.py     # Facebook Reel/Video yt-dlp extractor & Gemini File API ingestion
│   └── rag_service.py          # Hybrid search (FAISS + BM25), RRF, Cross-Encoder & query rewriter
├── utils/
│   ├── __init__.py
│   ├── chunker.py              # Timestamped transcript chunker with deep-link metadata
│   ├── validators.py           # Single & multi-video YouTube URL / Video ID parser
│   └── exporters.py            # Cleaned chat + knowledge base TXT and DOCX report builders
├── app.py                      # Main dual-tab Streamlit web interface & Word Cloud visualizer
├── requirements.txt            # Python dependencies (including yt-dlp)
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

This project is intended for personal productivity, research, and content summarization. Users are responsible for complying with YouTube's Terms of Service, Meta/Facebook's Terms of Service, Google's Generative AI API policies, and applicable copyright guidelines when downloading, processing, or distributing video files, transcripts, and summaries.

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
