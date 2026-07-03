"""Tests for app.handler.response_handler module."""

import json
from unittest.mock import patch

import pytest

from app.handler.response_handler import (
    _format_code_block,
    _format_execution_result,
    _create_search_link,
    _extract_tool_calls,
    _handle_openai_stream_response,
    _handle_openai_normal_response,
    _handle_openai_stream_image_response,
    _handle_openai_normal_image_response,
    _add_search_link_text,
)


class TestFormatCodeBlock:
    def test_python_code(self):
        code_data = {"language": "PYTHON", "code": "print('hello')"}
        result = _format_code_block(code_data)
        assert "```python" in result
        assert "print('hello')" in result
        assert "代码执行" in result

    def test_empty_language(self):
        code_data = {"language": "", "code": "x = 1"}
        result = _format_code_block(code_data)
        assert "```\n" in result
        assert "x = 1" in result

    def test_missing_fields(self):
        code_data = {}
        result = _format_code_block(code_data)
        assert "```" in result


class TestFormatExecutionResult:
    def test_success_outcome(self):
        result_data = {"outcome": "OUTCOME_OK", "output": "42"}
        result = _format_execution_result(result_data)
        assert "OUTCOME_OK" in result
        assert "42" in result
        assert "执行结果" in result

    def test_empty_output(self):
        result_data = {"outcome": "OUTCOME_OK", "output": ""}
        result = _format_execution_result(result_data)
        assert "OUTCOME_OK" in result

    def test_missing_fields(self):
        result = _format_execution_result({})
        assert "执行结果" in result


class TestCreateSearchLink:
    def test_basic_link(self):
        chunk = {"title": "Example", "uri": "https://example.com"}
        result = _create_search_link(chunk)
        assert "[Example](https://example.com)" in result

    def test_special_characters_in_title(self):
        chunk = {"title": "Test & Demo", "uri": "https://test.com"}
        result = _create_search_link(chunk)
        assert "[Test & Demo]" in result


class TestExtractToolCalls:
    def test_empty_parts(self):
        assert _extract_tool_calls([], False) == []
        assert _extract_tool_calls(None, False) == []

    def test_no_function_calls(self):
        parts = [{"text": "hello"}, {"text": "world"}]
        assert _extract_tool_calls(parts, False) == []

    def test_openai_format(self):
        parts = [
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"location": "Tokyo"},
                }
            }
        ]
        result = _extract_tool_calls(parts, gemini_format=False)
        assert len(result) == 1
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "get_weather"
        args = json.loads(result[0]["function"]["arguments"])
        assert args["location"] == "Tokyo"
        assert result[0]["id"].startswith("call_")

    def test_gemini_format(self):
        parts = [
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"location": "Tokyo"},
                }
            }
        ]
        result = _extract_tool_calls(parts, gemini_format=True)
        assert len(result) == 1
        assert result[0] == parts[0]

    def test_mixed_parts(self):
        parts = [
            {"text": "Some text"},
            {
                "functionCall": {
                    "name": "fn1",
                    "args": {},
                }
            },
            {"text": "More text"},
        ]
        result = _extract_tool_calls(parts, gemini_format=False)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "fn1"

    def test_null_args_defaults_to_empty_dict(self):
        parts = [{"functionCall": {"name": "fn1", "args": None}}]
        result = _extract_tool_calls(parts, gemini_format=False)
        assert json.loads(result[0]["function"]["arguments"]) == {}

    def test_invalid_part_types_skipped(self):
        parts = [None, "string", {"text": "hello"}]
        result = _extract_tool_calls(parts, gemini_format=False)
        assert result == []


class TestHandleOpenAIStreamResponse:
    def test_with_text(self):
        response = {
            "candidates": [
                {"content": {"parts": [{"text": "Hello world"}]}}
            ]
        }
        result = _handle_openai_stream_response(response, "gemini-pro", None)
        assert result["object"] == "chat.completion.chunk"
        assert result["model"] == "gemini-pro"
        assert result["choices"][0]["delta"]["content"] == "Hello world"
        assert result["choices"][0]["delta"]["role"] == "assistant"

    def test_empty_response(self):
        response = {"candidates": [{"content": {"parts": []}}]}
        result = _handle_openai_stream_response(response, "gemini-pro", "stop")
        assert result["choices"][0]["delta"] == {}

    def test_finish_reason(self):
        response = {
            "candidates": [
                {"content": {"parts": [{"text": "Done"}]}}
            ]
        }
        result = _handle_openai_stream_response(response, "gemini-pro", "stop")
        assert result["choices"][0]["finish_reason"] == "stop"


class TestHandleOpenAINormalResponse:
    def test_with_text(self):
        response = {
            "candidates": [
                {"content": {"parts": [{"text": "Hello world"}]}}
            ]
        }
        result = _handle_openai_normal_response(response, "gemini-pro", "stop")
        assert result["object"] == "chat.completion"
        assert result["model"] == "gemini-pro"
        assert result["choices"][0]["message"]["content"] == "Hello world"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert "usage" in result

    def test_no_candidates(self):
        response = {}
        result = _handle_openai_normal_response(response, "gemini-pro", "stop")
        assert result["choices"][0]["message"]["content"] == "暂无返回"


class TestHandleOpenAIImageResponses:
    def test_stream_image_response(self):
        result = _handle_openai_stream_image_response(
            "![image](https://img.url)", "gemini-pro", None
        )
        assert result["object"] == "chat.completion.chunk"
        assert result["choices"][0]["delta"]["content"] == "![image](https://img.url)"

    def test_stream_image_response_empty(self):
        result = _handle_openai_stream_image_response("", "gemini-pro", "stop")
        assert result["choices"][0]["delta"] == {}

    def test_normal_image_response(self):
        result = _handle_openai_normal_image_response(
            "![image](https://img.url)", "gemini-pro", "stop"
        )
        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["content"] == "![image](https://img.url)"
        assert "usage" in result


class TestAddSearchLinkText:
    def test_search_model_with_grounding(self):
        candidate = {
            "groundingMetadata": {
                "groundingChunks": [
                    {"web": {"title": "Source 1", "uri": "https://source1.com"}},
                    {"web": {"title": "Source 2", "uri": "https://source2.com"}},
                ]
            }
        }
        with patch("app.handler.response_handler.settings") as mock_settings:
            mock_settings.SHOW_SEARCH_LINK = True
            result = _add_search_link_text("model-search", candidate, "Base text")
            assert "引用来源" in result
            assert "[Source 1](https://source1.com)" in result
            assert "[Source 2](https://source2.com)" in result

    def test_non_search_model(self):
        candidate = {}
        with patch("app.handler.response_handler.settings") as mock_settings:
            mock_settings.SHOW_SEARCH_LINK = True
            result = _add_search_link_text("gemini-pro", candidate, "Base text")
            assert result == "Base text"

    def test_search_link_disabled(self):
        candidate = {
            "groundingMetadata": {
                "groundingChunks": [
                    {"web": {"title": "Source", "uri": "https://src.com"}}
                ]
            }
        }
        with patch("app.handler.response_handler.settings") as mock_settings:
            mock_settings.SHOW_SEARCH_LINK = False
            result = _add_search_link_text("model-search", candidate, "Base text")
            assert result == "Base text"

    def test_no_grounding_metadata(self):
        candidate = {}
        with patch("app.handler.response_handler.settings") as mock_settings:
            mock_settings.SHOW_SEARCH_LINK = True
            result = _add_search_link_text("model-search", candidate, "text")
            assert result == "text"
