from unittest.mock import MagicMock, patch
import pytest
from services.gemini_service import GeminiVideoService, VideoRestrictedError


@patch("services.gemini_service.genai.Client")
def test_analyze_direct_video_success(mock_client_cls):
    mock_response = MagicMock()
    mock_response.text = "Three-sentence executive summary."
    mock_response.usage_metadata.prompt_token_count = 1200
    mock_response.usage_metadata.candidates_token_count = 45

    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = mock_response

    service = GeminiVideoService(api_key="fake-key")
    result = service.analyze(
        task="Executive Summary (3 sentences)",
        video_url="https://www.youtube.com/watch?v=hIQKfGRkKDQ",
    )

    assert result.text == "Three-sentence executive summary."
    assert result.source_mode == "Direct Video Stream"
    assert result.prompt_tokens == 1200
    assert result.output_tokens == 45


@patch("services.gemini_service.genai.Client")
@patch.object(GeminiVideoService, "_fetch_youtube_captions", return_value=None)
def test_analyze_restricted_video_raises(mock_captions, mock_client_cls):
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = Exception("Cannot fetch content from the provided URL")

    service = GeminiVideoService(api_key="fake-key")
    with pytest.raises(VideoRestrictedError):
        service.analyze(
            task="Executive Summary (3 sentences)",
            video_url="https://youtube.com",
        )
