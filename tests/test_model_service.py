"""Tests for app.service.model.model_service module."""

from unittest.mock import patch, MagicMock

import pytest

from app.service.model.model_service import ModelService


@pytest.fixture
def model_service():
    return ModelService()


class TestConvertToOpenAIModelsFormat:
    def test_basic_conversion(self, model_service):
        gemini_models = {
            "models": [
                {"name": "models/gemini-1.5-flash"},
                {"name": "models/gemini-2.0-pro"},
            ]
        }
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = []
            mock_settings.THINKING_MODELS = []
            mock_settings.CREATE_IMAGE_MODEL = ""
            result = model_service.convert_to_openai_models_format(gemini_models)

        assert result["object"] == "list"
        assert result["success"] is True
        ids = [m["id"] for m in result["data"]]
        assert "gemini-1.5-flash" in ids
        assert "gemini-2.0-pro" in ids
        for model in result["data"]:
            assert model["object"] == "model"
            assert model["owned_by"] == "google"

    def test_search_model_variants(self, model_service):
        gemini_models = {"models": [{"name": "models/gemini-2.0-flash-exp"}]}
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = ["gemini-2.0-flash-exp"]
            mock_settings.IMAGE_MODELS = []
            mock_settings.THINKING_MODELS = []
            mock_settings.CREATE_IMAGE_MODEL = ""
            result = model_service.convert_to_openai_models_format(gemini_models)

        ids = [m["id"] for m in result["data"]]
        assert "gemini-2.0-flash-exp" in ids
        assert "gemini-2.0-flash-exp-search" in ids

    def test_image_model_variants(self, model_service):
        gemini_models = {"models": [{"name": "models/gemini-2.0-flash-exp"}]}
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = ["gemini-2.0-flash-exp"]
            mock_settings.THINKING_MODELS = []
            mock_settings.CREATE_IMAGE_MODEL = ""
            result = model_service.convert_to_openai_models_format(gemini_models)

        ids = [m["id"] for m in result["data"]]
        assert "gemini-2.0-flash-exp-image" in ids

    def test_thinking_model_variants(self, model_service):
        gemini_models = {"models": [{"name": "models/gemini-2.0-flash-exp"}]}
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = []
            mock_settings.THINKING_MODELS = ["gemini-2.0-flash-exp"]
            mock_settings.CREATE_IMAGE_MODEL = ""
            result = model_service.convert_to_openai_models_format(gemini_models)

        ids = [m["id"] for m in result["data"]]
        assert "gemini-2.0-flash-exp-non-thinking" in ids

    def test_create_image_model_added(self, model_service):
        gemini_models = {"models": [{"name": "models/gemini-pro"}]}
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = []
            mock_settings.THINKING_MODELS = []
            mock_settings.CREATE_IMAGE_MODEL = "imagen-3.0-generate-002"
            result = model_service.convert_to_openai_models_format(gemini_models)

        ids = [m["id"] for m in result["data"]]
        assert "imagen-3.0-generate-002-chat" in ids

    def test_empty_models(self, model_service):
        gemini_models = {"models": []}
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = []
            mock_settings.THINKING_MODELS = []
            mock_settings.CREATE_IMAGE_MODEL = ""
            result = model_service.convert_to_openai_models_format(gemini_models)
        assert result["data"] == []


class TestCheckModelSupport:
    def test_supported_model(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.FILTERED_MODELS = ["blocked-model"]
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = []
            assert model_service.check_model_support("gemini-pro") is True

    def test_filtered_model(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.FILTERED_MODELS = ["blocked-model"]
            assert model_service.check_model_support("blocked-model") is False

    def test_search_model_suffix(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = ["gemini-2.0-flash-exp"]
            assert model_service.check_model_support("gemini-2.0-flash-exp-search") is True

    def test_search_model_suffix_not_in_list(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.SEARCH_MODELS = ["gemini-pro"]
            assert model_service.check_model_support("gemini-flash-search") is False

    def test_image_model_suffix(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.IMAGE_MODELS = ["gemini-2.0-flash-exp"]
            assert model_service.check_model_support("gemini-2.0-flash-exp-image") is True

    def test_image_model_suffix_not_in_list(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.IMAGE_MODELS = ["gemini-pro"]
            assert model_service.check_model_support("gemini-flash-image") is False

    def test_empty_string(self, model_service):
        assert model_service.check_model_support("") is False

    def test_none_input(self, model_service):
        assert model_service.check_model_support(None) is False

    def test_whitespace_stripped(self, model_service):
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.FILTERED_MODELS = []
            mock_settings.SEARCH_MODELS = []
            mock_settings.IMAGE_MODELS = []
            assert model_service.check_model_support("  gemini-pro  ") is True


class TestGetGeminiModels:
    def test_successful_fetch(self, model_service):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [
                {"name": "models/gemini-pro"},
                {"name": "models/blocked-model"},
            ]
        }
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.BASE_URL = "https://api.example.com/v1beta"
            mock_settings.FILTERED_MODELS = ["blocked-model"]
            with patch(
                "app.service.model.model_service.requests.get",
                return_value=mock_response,
            ):
                result = model_service.get_gemini_models("test-key")

        assert result is not None
        model_ids = [m["name"].split("/")[-1] for m in result["models"]]
        assert "gemini-pro" in model_ids
        assert "blocked-model" not in model_ids

    def test_api_error(self, model_service):
        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.text = "Forbidden"
        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.BASE_URL = "https://api.example.com/v1beta"
            with patch(
                "app.service.model.model_service.requests.get",
                return_value=mock_response,
            ):
                result = model_service.get_gemini_models("bad-key")
        assert result is None

    def test_network_error(self, model_service):
        import requests as req_lib

        with patch("app.service.model.model_service.settings") as mock_settings:
            mock_settings.BASE_URL = "https://api.example.com/v1beta"
            with patch(
                "app.service.model.model_service.requests.get",
                side_effect=req_lib.ConnectionError("timeout"),
            ):
                result = model_service.get_gemini_models("key")
        assert result is None
