"""Tests for app.domain models."""

import pytest

from app.domain.openai_models import ChatRequest, EmbeddingRequest, ImageGenerationRequest
from app.domain.gemini_models import (
    SafetySetting,
    GenerationConfig,
    SystemInstruction,
    GeminiContent,
    GeminiRequest,
    ResetSelectedKeysRequest,
    VerifySelectedKeysRequest,
)
from app.domain.image_models import ImageMetadata, UploadResponse, ImageUploader


class TestChatRequest:
    def test_defaults(self):
        req = ChatRequest(messages=[{"role": "user", "content": "Hi"}])
        assert req.model == "gemini-1.5-flash"
        assert req.temperature == 0.7
        assert req.stream is False
        assert req.tools == []
        assert req.max_tokens is None
        assert req.top_p == 0.9
        assert req.top_k == 40

    def test_custom_values(self):
        req = ChatRequest(
            messages=[{"role": "user", "content": "Hi"}],
            model="gemini-pro",
            temperature=0.5,
            stream=True,
            max_tokens=1000,
        )
        assert req.model == "gemini-pro"
        assert req.temperature == 0.5
        assert req.stream is True
        assert req.max_tokens == 1000


class TestEmbeddingRequest:
    def test_defaults(self):
        req = EmbeddingRequest(input="hello")
        assert req.model == "text-embedding-004"
        assert req.encoding_format == "float"

    def test_list_input(self):
        req = EmbeddingRequest(input=["hello", "world"])
        assert len(req.input) == 2

    def test_custom_model(self):
        req = EmbeddingRequest(input="test", model="custom-model")
        assert req.model == "custom-model"


class TestImageGenerationRequest:
    def test_defaults(self):
        req = ImageGenerationRequest()
        assert req.model == "DALL-E-3"
        assert req.prompt == ""
        assert req.n == 1
        assert req.size == "1024x1024"
        assert req.response_format == "url"

    def test_custom_values(self):
        req = ImageGenerationRequest(
            prompt="A cat", n=2, size="512x512", response_format="b64_json"
        )
        assert req.prompt == "A cat"
        assert req.n == 2
        assert req.response_format == "b64_json"


class TestSafetySetting:
    def test_defaults(self):
        ss = SafetySetting()
        assert ss.category is None
        assert ss.threshold is None

    def test_valid_values(self):
        ss = SafetySetting(
            category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"
        )
        assert ss.category == "HARM_CATEGORY_HATE_SPEECH"
        assert ss.threshold == "BLOCK_NONE"


class TestGenerationConfig:
    def test_defaults(self):
        gc = GenerationConfig()
        assert gc.candidateCount == 1
        assert gc.temperature == 0.7
        assert gc.topP == 0.9
        assert gc.topK == 40
        assert gc.maxOutputTokens is None

    def test_custom_values(self):
        gc = GenerationConfig(
            temperature=0.3, maxOutputTokens=4096, stopSequences=["STOP"]
        )
        assert gc.temperature == 0.3
        assert gc.maxOutputTokens == 4096
        assert gc.stopSequences == ["STOP"]


class TestGeminiRequest:
    def test_minimal(self):
        req = GeminiRequest()
        assert req.contents == []
        assert req.tools == []

    def test_with_contents(self):
        content = GeminiContent(role="user", parts=[{"text": "Hello"}])
        req = GeminiRequest(contents=[content])
        assert len(req.contents) == 1
        assert req.contents[0].role == "user"

    def test_alias_fields(self):
        req = GeminiRequest(
            safety_settings=[SafetySetting(category="HARM_CATEGORY_HATE_SPEECH")],
            generation_config=GenerationConfig(temperature=0.5),
            system_instruction=SystemInstruction(parts=[{"text": "Be helpful"}]),
        )
        assert req.safetySettings is not None
        assert req.generationConfig.temperature == 0.5
        assert req.systemInstruction is not None


class TestResetSelectedKeysRequest:
    def test_model(self):
        req = ResetSelectedKeysRequest(keys=["k1", "k2"], key_type="api")
        assert req.keys == ["k1", "k2"]
        assert req.key_type == "api"


class TestVerifySelectedKeysRequest:
    def test_model(self):
        req = VerifySelectedKeysRequest(keys=["k1"])
        assert req.keys == ["k1"]


class TestImageMetadata:
    def test_creation(self):
        meta = ImageMetadata(
            width=100, height=200, filename="test.png", size=5000,
            url="https://example.com/test.png", delete_url="https://example.com/del"
        )
        assert meta.width == 100
        assert meta.height == 200
        assert meta.filename == "test.png"
        assert meta.url == "https://example.com/test.png"
        assert meta.delete_url == "https://example.com/del"

    def test_optional_delete_url(self):
        meta = ImageMetadata(
            width=0, height=0, filename="f.png", size=0, url="http://u"
        )
        assert meta.delete_url is None


class TestUploadResponse:
    def test_creation(self):
        meta = ImageMetadata(width=1, height=1, filename="f", size=1, url="u")
        resp = UploadResponse(success=True, code="ok", message="done", data=meta)
        assert resp.success is True
        assert resp.data.url == "u"


class TestImageUploader:
    def test_base_class_raises(self):
        uploader = ImageUploader()
        with pytest.raises(NotImplementedError):
            uploader.upload(b"data", "file.png")
