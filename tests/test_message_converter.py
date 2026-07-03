"""Tests for app.handler.message_converter module."""

import base64
from unittest.mock import patch, MagicMock

import pytest

from app.handler.message_converter import (
    _get_mime_type_and_data,
    _convert_image,
    _process_text_with_image,
    OpenAIMessageConverter,
)


class TestGetMimeTypeAndData:
    def test_png_data_url(self):
        data_url = "data:image/png;base64,iVBORw0KGgo="
        mime_type, data = _get_mime_type_and_data(data_url)
        assert mime_type == "image/png"
        assert data == "iVBORw0KGgo="

    def test_jpg_normalized_to_jpeg(self):
        data_url = "data:image/jpg;base64,/9j/4AAQ="
        mime_type, data = _get_mime_type_and_data(data_url)
        assert mime_type == "image/jpeg"

    def test_plain_base64(self):
        raw = "iVBORw0KGgoAAAANSUhEUg=="
        mime_type, data = _get_mime_type_and_data(raw)
        assert mime_type is None
        assert data == raw


class TestConvertImage:
    def test_data_url_image(self):
        data_url = "data:image/png;base64,iVBORw0KGgo="
        result = _convert_image(data_url)
        assert result["inline_data"]["mime_type"] == "image/png"
        assert result["inline_data"]["data"] == "iVBORw0KGgo="

    def test_url_image(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"image_bytes"
        with patch(
            "app.handler.message_converter.requests.get", return_value=mock_response
        ):
            result = _convert_image("https://example.com/img.png")
            assert result["inline_data"]["mime_type"] == "image/png"
            expected_data = base64.b64encode(b"image_bytes").decode("utf-8")
            assert result["inline_data"]["data"] == expected_data


class TestProcessTextWithImage:
    def test_text_with_image_url(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"img"
        with patch(
            "app.handler.message_converter.requests.get", return_value=mock_response
        ):
            parts = _process_text_with_image("![alt](https://example.com/img.png)")
            assert len(parts) == 1
            assert "inline_data" in parts[0]

    def test_plain_text(self):
        parts = _process_text_with_image("Just some text")
        assert len(parts) == 1
        assert parts[0] == {"text": "Just some text"}

    def test_failed_image_falls_back_to_text(self):
        with patch(
            "app.handler.message_converter.requests.get",
            side_effect=Exception("network error"),
        ):
            text = "![alt](https://bad.url/img.png)"
            parts = _process_text_with_image(text)
            assert len(parts) == 1
            assert parts[0] == {"text": text}


class TestOpenAIMessageConverter:
    def setup_method(self):
        self.converter = OpenAIMessageConverter()

    def test_simple_user_message(self):
        messages = [{"role": "user", "content": "Hello"}]
        converted, sys_instr = self.converter.convert(messages)
        assert len(converted) == 1
        assert converted[0]["role"] == "user"
        assert converted[0]["parts"] == [{"text": "Hello"}]
        assert sys_instr is None

    def test_system_message_extracted(self):
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hi"},
        ]
        converted, sys_instr = self.converter.convert(messages)
        assert len(converted) == 1
        assert converted[0]["role"] == "user"
        assert sys_instr is not None
        assert sys_instr["role"] == "system"
        assert sys_instr["parts"] == [{"text": "You are helpful"}]

    def test_model_role_preserved(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "model", "content": "Hello!"},
        ]
        converted, _ = self.converter.convert(messages)
        assert converted[1]["role"] == "model"

    def test_tool_role_mapped_to_user(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "tool", "content": "Tool response"},
        ]
        converted, _ = self.converter.convert(messages)
        assert converted[1]["role"] == "user"

    def test_unknown_role_last_message_becomes_user(self):
        messages = [{"role": "custom_role", "content": "test"}]
        converted, _ = self.converter.convert(messages)
        assert converted[0]["role"] == "user"

    def test_unknown_role_non_last_becomes_model(self):
        messages = [
            {"role": "custom_role", "content": "test"},
            {"role": "user", "content": "hi"},
        ]
        converted, _ = self.converter.convert(messages)
        assert converted[0]["role"] == "model"

    def test_structured_text_content(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        assert converted[0]["parts"] == [{"text": "What is this?"}]

    def test_structured_image_content(self):
        data_url = "data:image/png;base64,iVBORw0KGgo="
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this:"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        parts = converted[0]["parts"]
        assert len(parts) == 2
        assert parts[0] == {"text": "Describe this:"}
        assert parts[1]["inline_data"]["mime_type"] == "image/png"

    def test_tool_calls_message(self):
        messages = [
            {
                "role": "model",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Tokyo"}',
                        }
                    }
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        parts = converted[0]["parts"]
        assert len(parts) == 1
        assert "functionCall" in parts[0]
        assert parts[0]["functionCall"]["name"] == "get_weather"
        assert parts[0]["functionCall"]["args"] == {"location": "Tokyo"}

    def test_tool_calls_invalid_json_arguments(self):
        messages = [
            {
                "role": "model",
                "tool_calls": [
                    {
                        "function": {
                            "name": "fn",
                            "arguments": "not json",
                        }
                    }
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        parts = converted[0]["parts"]
        assert parts[0]["functionCall"]["args"] == {}

    def test_empty_content_skipped(self):
        messages = [{"role": "user", "content": ""}]
        converted, _ = self.converter.convert(messages)
        assert len(converted) == 0

    def test_multiple_system_messages_combined(self):
        messages = [
            {"role": "system", "content": "Rule 1"},
            {"role": "system", "content": "Rule 2"},
            {"role": "user", "content": "Hi"},
        ]
        converted, sys_instr = self.converter.convert(messages)
        assert len(converted) == 1
        assert sys_instr is not None
        assert len(sys_instr["parts"]) == 2

    def test_audio_content(self):
        audio_data = base64.b64encode(b"fake audio data").decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_data, "format": "wav"},
                    }
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        parts = converted[0]["parts"]
        assert len(parts) == 1
        assert parts[0]["inline_data"]["mimeType"] == "audio/wav"

    def test_audio_unsupported_format(self):
        audio_data = base64.b64encode(b"fake audio").decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_data, "format": "xyz"},
                    }
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        parts = converted[0]["parts"]
        assert len(parts) == 1
        assert "text" in parts[0]
        assert "Error" in parts[0]["text"]

    def test_audio_missing_data_skipped(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "", "format": "wav"},
                    }
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        assert len(converted) == 0

    def test_video_content(self):
        video_data = base64.b64encode(b"fake video data").decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_video",
                        "input_video": {"data": video_data, "format": "mp4"},
                    }
                ],
            }
        ]
        converted, _ = self.converter.convert(messages)
        parts = converted[0]["parts"]
        assert len(parts) == 1
        assert parts[0]["inline_data"]["mimeType"] == "video/mp4"

    def test_validate_media_data_invalid_base64(self):
        with pytest.raises(ValueError, match="Invalid Base64 data"):
            self.converter._validate_media_data(
                "wav", "not-valid-base64!!!", ["wav"], 50 * 1024 * 1024
            )

    def test_validate_media_data_exceeds_size(self):
        large_data = base64.b64encode(b"x" * 100).decode("utf-8")
        with pytest.raises(ValueError, match="exceeds limit"):
            self.converter._validate_media_data("wav", large_data, ["wav"], 10)
