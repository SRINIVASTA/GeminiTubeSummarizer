mport streamlit as st


def inject_app_css() -> None:
    """Injects sleek dark-mode CSS, hides Streamlit Cloud toolbar chrome, and styles the fixed footer."""
    st.markdown(
        """
        <style>
        /* --- BASE DARK THEME & CHROME CLEANUP --- */
        .stApp {
            background-color: #0b0f19;
            color: #f8fafc;
        }
        /* Keep top header transparent so the left sidebar toggle arrow (>) stays accessible */
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        /* Hide Share, Star, Edit, GitHub icon, Deploy button, Hamburger menu & default footer */
        [data-testid="stToolbar"],
        [data-testid="stActionButton"],
        [data-testid="stDecoration"],
        .stAppDeployButton,
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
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
        .footer-separator {
            margin: 0 8px;
            color: #475569;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_brand_footer() -> None:
    """Renders the fixed bottom branding bar."""
    footer_html = """
    <div class="brand-footer">
        <span>🎬 <strong>Gemini YouTube Video Intelligence &amp; RAG</strong> • Built by <strong>T A Srinivas (Srinivasta)</strong> • Tanakala AI Solutions</span>
        <span class="footer-separator">|</span>
        <a href="https://www.linkedin.com/in/srinivas-t-a-557637119/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
        <span class="footer-separator">•</span>
        <a href="https://srinivasta.github.io" target="_blank" rel="noopener noreferrer">Website</a>
        <span class="footer-separator">•</span>
        <a href="mailto:tasrinivass@gmail.com">Email</a>
    </div>
    """
    st.markdown(footer_html, unsafe_allow_html=True)
