import time
import logging
from dataclasses import dataclass
from typing import Optional
from google import genai
from google.genai import types
from google.api_core import retry

logger = logging.getLogger(__name__)

PROMPT_TEMPLATES = {
    "Executive Summary (3 sentences)": (
        "Provide a crisp, executive 3-sentence summary capturing the core thesis and conclusion of the video."
    ),
    "Key Takeaways & Action Items": (
        "Extract the main points, key arguments, and actionable takeaways as structured bullet points."
    ),
    "Detailed Brief": (
        "Provide a structured, comprehensive overview of the video including context, main topics, and conclusion."
    ),
    "Full Transcription": (
        "Provide an accurate, clean, punctuated transcription of all spoken content in the video."
    ),
}

SYSTEM_INSTRUCTION = (
    "You are an enterprise media intelligence analyst. Deliver accurate, well-structured, "
    "objective outputs grounded strictly in the provided video or transcript content."
)

@dataclass
class AnalysisResult:
    text: str
    model: str
    latency_sec: float
    prompt_tokens: int
    output_tokens: int

class VideoRestrictedError(Exception):
    """Raised when YouTube/creator settings block Gemini from fetching the URL."""

class GeminiVideoService:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _is_retriable(exc: Exception) -> bool:
        return isinstance(exc, genai.errors.APIError) and exc.code in {429, 500, 503}

    def analyze(
        self,
        task: str,
        model: str = "gemini-2.5-flash",
        video_url: Optional[str] = None,
        transcript_text: Optional[str] = None,
        custom_prompt: Optional[str] = None,
    ) -> AnalysisResult:
        prompt = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else PROMPT_TEMPLATES[task]

        if transcript_text and transcript_text.strip():
            contents = f"{prompt}\n\n--- SOURCE TRANSCRIPT ---\n{transcript_text.strip()}"
        elif video_url:
            contents = types.Content(
                parts=[
                    types.Part(file_data=types.FileData(file_uri=video_url)),
                    types.Part(text=prompt),
                ]
            )
        else:
            raise ValueError("Either a valid YouTube URL or manual transcript must be provided.")

        start_time = time.perf_counter()
        retrying_call = retry.Retry(predicate=self._is_retriable, initial=1.0, maximum=10.0)(
            self.client.models.generate_content
        )

        try:
            response = retrying_call(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                ),
            )
        except Exception as exc:
            logger.exception("Gemini API call failed")
            if "Cannot fetch content from the provided URL" in str(exc):
                raise VideoRestrictedError(
                    "YouTube or the content creator has restricted direct API access to this video."
                ) from exc
            raise

        latency = round(time.perf_counter() - start_time, 2)
        usage = getattr(response, "usage_metadata", None)

        return AnalysisResult(
            text=response.text or "",
            model=model,
            latency_sec=latency,
            prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
        )
