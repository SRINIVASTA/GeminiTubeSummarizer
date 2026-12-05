from utils.validators import extract_video_id, build_watch_url


def test_extract_video_id_formats():
    assert extract_video_id("https://www.youtube.com/watch?v=hIQKfGRkKDQ") == "hIQKfGRkKDQ"
    assert extract_video_id("https://youtube.com") == "aAznmTycQyM"
    assert extract_video_id("https://youtu.be") == "2R1nEefGieo"
    assert extract_video_id("hIQKfGRkKDQ") == "hIQKfGRkKDQ"


def test_extract_video_id_invalid():
    assert extract_video_id("") is None
    assert extract_video_id("not-a-valid-url") is None


def test_build_watch_url():
    assert build_watch_url("hIQKfGRkKDQ") == "https://www.youtube.com/watch?v=hIQKfGRkKDQ"
