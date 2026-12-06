import time
import re
import json
import html
import logging
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from google import genai
from google.genai import types
from google.api_core import retry

logger = logging.getLogger(__name__)

PROMPT_TEMPLATES = {
    "Executive Summary (3 sentences)": "Please summarize the video in 3 sentences.",
    "Key Takeaways & Action Items": "What are the key points or takeaways from this video?",
    "Detailed Brief": "Briefly explain what this video is about.",
    "Full Transcription": "Provide a full transcription of the video.",
}


@dataclass
class AnalysisResult:
    text: str
    model: str
    latency_sec: float
    prompt_tokens: int
    output_tokens: int
    source_mode: str = "Direct Video Stream"


class VideoRestrictedError(Exception):
    """Raised when both direct video ingestion and automated caption extraction fail."""


def _gemini_timestamped_fallback(video_id: str, api_key: str) -> List[Dict[str, Any]]:
    """Uses Gemini 2.5 Flash multimodal video understanding when public captions don't exist."""
    client = genai.Client(api_key=api_key.strip())
    watch_url = f"https://youtube.com{video_id}"
    prompt = (
        "Provide a detailed chronological log of all spoken dialogue and visual scenes in this video with timestamps. "
        "Start every line with [MM:SS] followed by what is said or shown.\n"
        "Example:\n"
        "[00:00] Jack asks Rose if she wants to go to a real party.\n"
        "[00:08] They walk down to the third-class deck."
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=types.Content(
            parts=[
                types.Part(file_data=types.FileData(file_uri=watch_url)),
                types.Part(text=prompt),
            ]
        ),
    )

    segments: List[Dict[str, Any]] = []
    raw_text = (response.text or "").strip()

    for line in raw_text.splitlines():
        # Matches [00:12], **[00:12]**, 00:12 -, or (00:12)
        m = re.match(
            r"^[\*\-\s\[\(]*(\d{1,2}):(\d{2})(?::(\d{2}))?[\]\)\*\:\-\s]+(.+)$",
            line.strip(),
        )
        if m:
            if m.group(3) is not None:
                start_sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            else:
                start_sec = int(m.group(1)) * 60 + int(m.group(2))
            segments.append({"text": m.group(4).strip(), "start": float(start_sec), "duration": 5.0})

    # Safety fallback: if Gemini returned paragraphs without timestamps, index as 00:00
    if not segments and raw_text:
        segments.append({"text": raw_text, "start": 0.0, "duration": 10.0})

    return segments

def fetch_timestamped_captions(video_id: str, api_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Zero-dependency timestamped caption fetcher using YouTube InnerTube API & watch page XML,
    with automatic Gemini 2.5 multimodal fallback for captionless videos/Shorts.
    """
    tracks = []

    # 1. Try YouTube InnerTube Player API
    try:
        innertube_url = "https://youtube.com"
        payload = json.dumps(
            {
                "context": {
                    "client": {
                        "clientName": "ANDROID",
                        "clientVersion": "19.09.37",
                        "androidSdkVersion": 30,
                    }
                },
                "videoId": video_id,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            innertube_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "com.google.android.youtube/19.09.37 (Linux; U; Android 11) gzip",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        tracks = (
            data.get("captions", {})
            .get("playerCaptionsTracklistRenderer", {})
            .get("captionTracks", [])
        )
    except Exception as exc:
        logger.info("InnerTube player fetch failed for %s: %s", video_id, exc)

    # 2. Fallback to standard watch page HTML scrape
    if not tracks:
        try:
            watch_url = f"https://youtube.com{video_id}&bpctr=9999999999&has_verified=1"
            req = urllib.request.Request(
                watch_url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept-Language": "en-US,en;q=0.9",
                    "Cookie": "CONSENT=YES+cb.20210328-17-p0.en+FX+999",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                page_html = resp.read().decode("utf-8", errors="ignore")

            match = re.search(r'"captionTracks":(\[.*?\])', page_html)
            if match:
                tracks = json.loads(match.group(1))
        except Exception as exc:
            logger.warning("Watch page HTML scrape failed for %s: %s", video_id, exc)

    # 3. Parse public XML caption track if found
    if tracks:
        selected = next(
            (t for t in tracks if t.get("languageCode", "").startswith("en") and t.get("kind") != "asr"),
            next((t for t in tracks if t.get("languageCode", "").startswith("en")), tracks[0]),
        )
        base_url = selected.get("baseUrl")
        if base_url:
            try:
                with urllib.request.urlopen(base_url, timeout=10) as cap_resp:
                    raw_data = cap_resp.read().decode("utf-8", errors="ignore")

                segments: List[Dict[str, Any]] = []
                root = ET.fromstring(raw_data)
                for elem in root.findall(".//text"):
                    clean_text = html.unescape("".join(elem.itertext())).replace("\n", " ").strip()
                    if clean_text:
                        segments.append(
                            {
                                "text": clean_text,
                                "start": float(elem.attrib.get("start", 0.0)),
                                "duration": float(elem.attrib.get("dur", 0.0)),
                            }
                        )
                if segments:
                    return segments
            except Exception as exc:
                logger.warning("Failed to parse XML captions for %s: %s", video_id, exc)

    # 4. Multimodal Gemini fallback when a video/Short has NO public captions
    if api_key:
        try:
            logger.info("No public captions for %s; falling back to Gemini multimodal transcription.", video_id)
            gemini_segments = _gemini_timestamped_fallback(video_id, api_key)
            if gemini_segments:
                return gemini_segments
        except Exception as exc:
            logger.warning("Gemini multimodal fallback failed for %s: %s", video_id, exc)

    raise VideoRestrictedError(f"No public captions or spoken dialogue found for video `{video_id}`.")


class GeminiVideoService:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key.strip())

        is_retriable = lambda e: (isinstance(e, genai.errors.APIError) and e.code in {429, 503})
        if not hasattr(genai.models.Models.generate_content, "__wrapped__"):
            genai.models.Models.generate_content = retry.Retry(predicate=is_retriable)(
                genai.models.Models.generate_content
            )

    @staticmethod
    def _fetch_youtube_captions(video_url: str) -> Optional[str]:
        """Fallback flat-text caption fetcher for single-shot summarization."""
        id_match = re.search(r"(?:v=|\/shorts\/|youtu\.be\/|\/embed\/)([a-zA-Z0-9_-]{11})", video_url)
        if not id_match:
            return None
        try:
            segments = fetch_timestamped_captions(id_match.group(1))
            return " ".join(seg["text"] for seg in segments)
        except Exception as exc:
            logger.warning("Caption extraction failed: %s", exc)
            return None

    def analyze(
        self,
        task: str,
        model: str = "gemini-2.5-flash",
        video_url: Optional[str] = None,
        transcript_text: Optional[str] = None,
        custom_prompt: Optional[str] = None,
    ) -> AnalysisResult:
        user_prompt = (
            custom_prompt.strip()
            if custom_prompt and custom_prompt.strip()
            else PROMPT_TEMPLATES.get(task, "Please summarize the video.")
        )
        start_time = time.perf_counter()

        # Mode 1: Manual transcript provided
        if transcript_text and transcript_text.strip():
            response = self.client.models.generate_content(
                model=model,
                contents=f"{user_prompt}\n\nTranscript:\n{transcript_text.strip()}",
            )
            source_mode = "Manual Transcript"

        # Mode 2: YouTube URL
        elif video_url:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=types.Content(
                        parts=[
                            types.Part(file_data=types.FileData(file_uri=video_url)),
                            types.Part(text=user_prompt),
                        ]
                    ),
                )
                source_mode = "Direct Video Stream"
            except Exception as exc:
                err_str = str(exc)
                if "Cannot fetch content from the provided URL" not in err_str:
                    raise

                captions = self._fetch_youtube_captions(video_url)
                if not captions:
                    raise VideoRestrictedError(
                        f"Gemini API could not fetch `{video_url}` ({err_str}) and automated captions were unavailable."
                    ) from exc

                response = self.client.models.generate_content(
                    model=model,
                    contents=f"{user_prompt}\n\nTranscript:\n{captions}",
                )
                source_mode = "Caption Fallback"
        else:
            raise ValueError("Either a valid YouTube URL or manual transcript must be provided.")

        latency = round(time.perf_counter() - start_time, 2)
        usage = getattr(response, "usage_metadata", None)

        return AnalysisResult(
            text=response.text or "",
            model=model,
            latency_sec=latency,
            prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            source_mode=source_mode,
        )
