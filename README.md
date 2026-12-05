# 🎬 Gemini YouTube Video Intelligence

A cloud-ready Streamlit web application for executive YouTube video summarization, full transcription, custom prompt analysis, and structured TXT/DOCX reporting powered by **Google Gemini 2.5 Flash & Pro**.

## About

**Gemini YouTube Video Intelligence** provides an enterprise-grade pipeline for turning any YouTube video, YouTube Short, or raw video transcript into structured executive summaries, actionable takeaways, and downloadable reports with real-time token and latency telemetry.

Built and maintained by [@SRINIVASTA](https://github.com/SRINIVASTA), this repository features a stateful Streamlit workspace, a resilient Gemini ingestion service with automatic InnerTube/timedtext caption fallback, 1-hour `@st.cache_data` response caching, and formatted DOCX/TXT report generators.

<img src="assets/desktop.png">

## Modules in this repo

| Module | Description |
| :--- | :--- |
| `app.py` | Thin, stateful Streamlit web interface featuring session history, custom prompt mode, 1-hour response caching (`@st.cache_data`), 2-row telemetry cards, and instant report downloads. |
| `services/gemini_service.py` | Core Gemini 2.5 API client (`gemini-2.5-flash` / `gemini-2.5-pro`) with exponential backoff retries (`429`/`503`), direct YouTube `FileData` streaming, and zero-dependency caption fallback. |
| `utils/validators.py` | Regex-based YouTube URL and 11-character video ID extractor (`watch?v=`, `shorts/`, `youtu.be/`, `embed/`, or bare IDs) with canonical URL normalization. |
| `utils/exporters.py` | Structured report generator building timestamped `.txt` summaries and formatted `.docx` Word intelligence reports via `python-docx`. |

### Architecture & Workflow

```mermaid
flowchart TD
    subgraph User_Interface_Layer["User Interface Layer - Streamlit"]
        A["app.py<br>Streamlit Web Gateway"] e1@-->|"YouTube URL / ID or Transcript"| B["utils/validators.py<br>Video ID Extractor & URL Normalizer"]
        B e2@-->|"Check Cache Key (TTL 1h)"| C{"@st.cache_data<br>Cache Hit?"}
        C e3@-->|"Cache Hit"| H["Telemetry & Session State<br>2-Row Metrics + History"]
    end

    subgraph Gemini_Ingestion_Layer["Gemini Video Intelligence Service"]
        C e4@-->|"Cache Miss"| D["services/gemini_service.py<br>Gemini 2.5 Flash / Pro"]
        D e5@-->|"Primary Mode"| E["Direct YouTube FileData Stream"]
        E e6@-->|"Restricted / Blocked Video"| F["Zero-Dependency Caption Fallback<br>InnerTube & TimedText"]
        D e7@-->|"Manual Paste Mode"| G["Direct Transcript Prompting"]
        E e8@-->|"Response + Usage Metadata"| H
        F e9@-->|"Response + Usage Metadata"| H
        G e10@-->|"Response + Usage Metadata"| H
    end

    subgraph Report_Export_Layer["Structured Report Export Layer"]
        H e11@-->|"Render Output"| I["utils/exporters.py<br>Timestamped Report Builder"]
        I e12@-->|"UTF-8 Plain Text"| J["Download .TXT Report"]
        I e13@-->|"Formatted Headings & Metadata"| K["Download .DOCX Report"]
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
    e13@{ animate: true }
```

### Key Capabilities

* **Multi-Mode Video Analysis & Telemetry:** Choose between *Executive Summary (3 sentences)*, *Key Takeaways & Action Items*, *Detailed Brief*, *Full Transcription*, or *Custom Prompt*, with live **Ingestion Mode**, **Model**, **Latency**, **Input Tokens**, and **Output Tokens** metrics.
* **Three-Tier Resilient Ingestion:** Processes videos directly via Gemini's multimodal YouTube `FileData` stream, automatically falls back to YouTube's public caption tracks when creator restrictions apply, and supports manual transcript pasting.
* **Smart Caching & Persistent Exports:** Caches repeated queries for 1 hour (`@st.cache_data`) to eliminate redundant API token spend and preserves session history alongside one-click `.txt` and `.docx` report downloads.

## Repository Structure

```text
GeminiTubeSummarizer/
├── .streamlit/
│   └── config.toml             # Production dark theme & XSRF protection settings
├── assets/
│   └── desktop.png             # Application screenshot preview
├── services/
│   ├── __init__.py
│   └── gemini_service.py       # Gemini 2.5 client, retries, telemetry & caption fallback
├── utils/
│   ├── __init__.py
│   ├── validators.py           # YouTube URL / Video ID parser and normalizer
│   └── exporters.py            # Timestamped TXT and formatted DOCX report builders
├── app.py                      # Main stateful Streamlit web interface
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md
```

## Installation & Local Setup

You can clone and run **Gemini YouTube Video Intelligence** locally across Windows, macOS, and Linux:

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
