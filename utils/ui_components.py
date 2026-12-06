import streamlit as st


def inject_app_css() -> None:
    """Injects sleek dark-mode CSS, hides default Streamlit chrome, and styles the fixed footer."""
    st.markdown(
        """
        <style>
        /* --- BASE DARK THEME & CHROME CLEANUP --- */
        .stApp {
            background-color: #0b0f19;
            color: #f8fafc;
        }
        /* Keep sidebar toggle accessible while hiding top bar background and menu */
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        #MainMenu, footer {
            visibility: hidden;
            height: 0;
        }
        .block-container {
            padding-top: clamp(1rem, 2.5vh, 2rem) !important;
            padding-bottom: clamp(3.5rem, 7vh, 5rem) !important;
            padding-left: clamp(0.75rem, 2.5vw, 2.5rem) !important;
            padding-right: clamp(0.75rem, 2.5vw, 2.5rem) !important;
            max-width: 1400px !important;
        }

        /* --- RESPONSIVE BUTTONS --- */
        div.stButton > button, div.stDownloadButton > button {
            border-radius: 10px !important;
            border: 1px solid #334155 !important;
            font-weight: 600 !important;
            transition: transform 0.1s ease, border-color 0.15s ease !important;
        }
        div.stButton > button:hover, div.stDownloadButton > button:hover {
            border-color: #38bdf8 !important;
        }
        div.stButton > button:active, div.stDownloadButton > button:active {
            transform: scale(0.98) !important;
        }

        /* --- MOBILE SPECIFIC (< 640px) --- */
        @media (max-width: 640px) {
            .brand-footer {
                font-size: 0.72rem !important;
                padding: 5px 8px !important;
            }
        }

        /* --- LAPTOP / DESKTOP (> 640px) --- */
        @media (min-width: 641px) {
            .brand-footer {
                font-size: 0.85rem !important;
                padding: 7px 16px !important;
            }
        }

        /* --- FIXED BOTTOM BRANDING BAR --- */
        .brand-footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background: rgba(15, 23, 42, 0.95);
            border-top: 1px solid #1e293b;
            color: #94a3b8;
            text-align: center;
            z-index: 9999;
            backdrop-filter: blur(6px);
        }
        .brand-footer a {
            color: #38bdf8;
            text-decoration: none;
            font-weight: 600;
        }
        .brand-footer a:hover {
            text-decoration: underline;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_footer() -> None:
    """Renders the fixed bottom branding bar."""
    st.markdown(
        """
        <div class="brand-footer">
            🎬 <strong>Gemini YouTube Video Intelligence & RAG</strong> &nbsp;|&nbsp;
            Built by <a href="https://github.com" target="_blank">T A Srinivas (SRINIVASTA)</a>
            &nbsp;•&nbsp; Powered by Google Gemini 2.5
        </div>
        """,
        unsafe_allow_html=True,
    )
