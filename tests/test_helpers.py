"""Tests for app.utils.helpers module."""

import json
from unittest.mock import patch, MagicMock

import pytest

from app.utils.helpers import (
    extract_mime_type_and_data,
    format_json_response,
    parse_prompt_parameters,
    extract_image_urls_from_markdown,
    is_valid_api_key,
    get_current_version,
    convert_image_to_base64,
)


class TestExtractMimeTypeAndData:
    def test_data_url_with_png(self):
        data_url = "data:image/png;base64,iVBORw0KGgo="
        mime_type, data = extract_mime_type_and_data(data_url)
        assert mime_type == "image/png"
        assert data == "iVBORw0KGgo="

    def test_data_url_with_jpeg(self):
        data_url = "data:image/jpeg;base64,/9j/4AAQ="
        mime_type, data = extract_mime_type_and_data(data_url)
        assert mime_type == "image/jpeg"
        assert data == "/9j/4AAQ="

    def test_data_url_with_jpg_normalized_to_jpeg(self):
        data_url = "data:image/jpg;base64,/9j/4AAQ="
        mime_type, data = extract_mime_type_and_data(data_url)
        assert mime_type == "image/jpeg"
        assert data == "/9j/4AAQ="

    def test_data_url_with_gif(self):
        data_url = "data:image/gif;base64,R0lGODlh"
        mime_type, data = extract_mime_type_and_data(data_url)
        assert mime_type == "image/gif"
        assert data == "R0lGODlh"

    def test_plain_base64_string(self):
        raw_data = "iVBORw0KGgoAAAANSUhEUg=="
        mime_type, data = extract_mime_type_and_data(raw_data)
        assert mime_type is None
        assert data == raw_data

    def test_empty_string(self):
        mime_type, data = extract_mime_type_and_data("")
        assert mime_type is None
        assert data == ""

    def test_data_prefix_but_invalid_format(self):
        invalid = "data:nobase64here"
        mime_type, data = extract_mime_type_and_data(invalid)
        assert mime_type is None
        assert data == invalid


class TestFormatJsonResponse:
    def test_simple_dict(self):
        data = {"key": "value", "number": 42}
        result = format_json_response(data)
        parsed = json.loads(result)
        assert parsed == data

    def test_custom_indent(self):
        data = {"a": 1}
        result = format_json_response(data, indent=4)
        assert "    " in result

    def test_unicode_preserved(self):
        data = {"message": "你好世界"}
        result = format_json_response(data)
        assert "你好世界" in result

    def test_nested_dict(self):
        data = {"outer": {"inner": [1, 2, 3]}}
        result = format_json_response(data)
        parsed = json.loads(result)
        assert parsed["outer"]["inner"] == [1, 2, 3]


class TestParsePromptParameters:
    def test_no_params(self):
        prompt, n, ratio = parse_prompt_parameters("Draw a cat")
        assert prompt == "Draw a cat"
        assert n == 1
        assert ratio == "1:1"

    def test_n_param(self):
        prompt, n, ratio = parse_prompt_parameters("Draw a cat {n:3}")
        assert prompt == "Draw a cat"
        assert n == 3
        assert ratio == "1:1"

    def test_ratio_param(self):
        prompt, n, ratio = parse_prompt_parameters("Draw a cat {ratio:16:9}")
        assert prompt == "Draw a cat"
        assert n == 1
        assert ratio == "16:9"

    def test_both_params(self):
        prompt, n, ratio = parse_prompt_parameters("Draw cats {n:2} {ratio:4:3}")
        assert prompt == "Draw cats"
        assert n == 2
        assert ratio == "4:3"

    def test_invalid_n_too_high(self):
        with pytest.raises(ValueError, match="Invalid n value"):
            parse_prompt_parameters("Draw a cat {n:5}")

    def test_invalid_n_zero(self):
        with pytest.raises(ValueError, match="Invalid n value"):
            parse_prompt_parameters("Draw a cat {n:0}")

    def test_invalid_ratio(self):
        with pytest.raises(ValueError, match="Invalid ratio"):
            parse_prompt_parameters("Draw a cat {ratio:5:7}")

    def test_valid_ratios(self):
        for ratio_str in ["1:1", "3:4", "4:3", "9:16", "16:9"]:
            prompt, n, ratio = parse_prompt_parameters(f"test {{ratio:{ratio_str}}}")
            assert ratio == ratio_str

    def test_custom_default_ratio(self):
        prompt, n, ratio = parse_prompt_parameters("Draw a cat", default_ratio="16:9")
        assert ratio == "16:9"


class TestExtractImageUrlsFromMarkdown:
    def test_single_image(self):
        text = "Hello ![alt](https://example.com/img.png) world"
        urls = extract_image_urls_from_markdown(text)
        assert urls == ["https://example.com/img.png"]

    def test_multiple_images(self):
        text = "![a](https://a.com/1.png) ![b](https://b.com/2.jpg)"
        urls = extract_image_urls_from_markdown(text)
        assert len(urls) == 2
        assert "https://a.com/1.png" in urls
        assert "https://b.com/2.jpg" in urls

    def test_no_images(self):
        text = "Just plain text without any images"
        urls = extract_image_urls_from_markdown(text)
        assert urls == []

    def test_empty_text(self):
        urls = extract_image_urls_from_markdown("")
        assert urls == []

    def test_empty_alt_text(self):
        text = "![](https://example.com/img.png)"
        urls = extract_image_urls_from_markdown(text)
        assert urls == ["https://example.com/img.png"]


class TestIsValidApiKey:
    def test_valid_gemini_key(self):
        key = "AIza" + "x" * 35
        assert is_valid_api_key(key) is True

    def test_valid_openai_key(self):
        key = "sk-" + "x" * 40
        assert is_valid_api_key(key) is True

    def test_gemini_key_too_short(self):
        key = "AIza" + "x" * 10
        assert is_valid_api_key(key) is False

    def test_openai_key_too_short(self):
        key = "sk-" + "x" * 10
        assert is_valid_api_key(key) is False

    def test_unknown_prefix(self):
        key = "unknown-" + "x" * 50
        assert is_valid_api_key(key) is False

    def test_empty_string(self):
        assert is_valid_api_key("") is False

    def test_gemini_key_exact_boundary(self):
        key = "AIza" + "x" * 26  # total 30
        assert is_valid_api_key(key) is True


class TestGetCurrentVersion:
    def test_reads_version_file(self, tmp_path):
        version_file = tmp_path / "VERSION"
        version_file.write_text("1.2.3\n")
        with patch("app.utils.helpers.VERSION_FILE_PATH", version_file):
            assert get_current_version() == "1.2.3"

    def test_missing_file_returns_default(self, tmp_path):
        missing_file = tmp_path / "NONEXISTENT"
        with patch("app.utils.helpers.VERSION_FILE_PATH", missing_file):
            assert get_current_version() == "0.0.0"

    def test_empty_file_returns_default(self, tmp_path):
        version_file = tmp_path / "VERSION"
        version_file.write_text("")
        with patch("app.utils.helpers.VERSION_FILE_PATH", version_file):
            assert get_current_version() == "0.0.0"

    def test_custom_default(self, tmp_path):
        missing_file = tmp_path / "NONEXISTENT"
        with patch("app.utils.helpers.VERSION_FILE_PATH", missing_file):
            assert get_current_version(default_version="9.9.9") == "9.9.9"


class TestConvertImageToBase64:
    def test_successful_conversion(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"fake image data"

        with patch("app.utils.helpers.requests.get", return_value=mock_response):
            result = convert_image_to_base64("https://example.com/img.png")
            import base64
            assert result == base64.b64encode(b"fake image data").decode("utf-8")

    def test_failed_fetch_raises(self):
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch("app.utils.helpers.requests.get", return_value=mock_response):
            with pytest.raises(Exception, match="Failed to fetch image"):
                convert_image_to_base64("https://example.com/missing.png")
