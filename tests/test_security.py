"""Tests for app.core.security module."""

from unittest.mock import patch

import pytest
from fastapi import HTTPException

from app.core.security import SecurityService, verify_auth_token


@pytest.fixture
def security_service():
    return SecurityService()


class TestVerifyAuthToken:
    def test_valid_token(self):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.AUTH_TOKEN = "admin-token"
            assert verify_auth_token("admin-token") is True

    def test_invalid_token(self):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.AUTH_TOKEN = "admin-token"
            assert verify_auth_token("wrong-token") is False


class TestSecurityServiceVerifyKey:
    @pytest.mark.asyncio
    async def test_valid_allowed_token(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["token-1", "token-2"]
            mock_settings.AUTH_TOKEN = "admin"
            result = await security_service.verify_key("token-1")
            assert result == "token-1"

    @pytest.mark.asyncio
    async def test_valid_auth_token(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["token-1"]
            mock_settings.AUTH_TOKEN = "admin"
            result = await security_service.verify_key("admin")
            assert result == "admin"

    @pytest.mark.asyncio
    async def test_invalid_key_raises(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["token-1"]
            mock_settings.AUTH_TOKEN = "admin"
            with pytest.raises(HTTPException) as exc_info:
                await security_service.verify_key("invalid-key")
            assert exc_info.value.status_code == 401


class TestSecurityServiceVerifyAuthorization:
    @pytest.mark.asyncio
    async def test_valid_bearer_token(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["valid-token"]
            mock_settings.AUTH_TOKEN = "admin"
            result = await security_service.verify_authorization("Bearer valid-token")
            assert result == "valid-token"

    @pytest.mark.asyncio
    async def test_missing_authorization(self, security_service):
        with pytest.raises(HTTPException) as exc_info:
            await security_service.verify_authorization(None)
        assert exc_info.value.status_code == 401
        assert "Missing" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_invalid_format(self, security_service):
        with pytest.raises(HTTPException) as exc_info:
            await security_service.verify_authorization("Basic token123")
        assert exc_info.value.status_code == 401
        assert "format" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_invalid_token(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["valid-token"]
            mock_settings.AUTH_TOKEN = "admin"
            with pytest.raises(HTTPException) as exc_info:
                await security_service.verify_authorization("Bearer invalid-token")
            assert exc_info.value.status_code == 401


class TestSecurityServiceVerifyGoogApiKey:
    @pytest.mark.asyncio
    async def test_valid_goog_key(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["goog-key"]
            mock_settings.AUTH_TOKEN = "admin"
            result = await security_service.verify_goog_api_key("goog-key")
            assert result == "goog-key"

    @pytest.mark.asyncio
    async def test_missing_goog_key(self, security_service):
        with pytest.raises(HTTPException) as exc_info:
            await security_service.verify_goog_api_key(None)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_goog_key(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["valid"]
            mock_settings.AUTH_TOKEN = "admin"
            with pytest.raises(HTTPException) as exc_info:
                await security_service.verify_goog_api_key("invalid")
            assert exc_info.value.status_code == 401


class TestSecurityServiceVerifyAuthToken:
    @pytest.mark.asyncio
    async def test_valid_auth_token(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.AUTH_TOKEN = "admin-token"
            result = await security_service.verify_auth_token("Bearer admin-token")
            assert result == "admin-token"

    @pytest.mark.asyncio
    async def test_missing_auth_header(self, security_service):
        with pytest.raises(HTTPException) as exc_info:
            await security_service.verify_auth_token(None)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_auth_token(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.AUTH_TOKEN = "admin-token"
            with pytest.raises(HTTPException) as exc_info:
                await security_service.verify_auth_token("Bearer wrong-token")
            assert exc_info.value.status_code == 401


class TestSecurityServiceVerifyKeyOrGoogApiKey:
    @pytest.mark.asyncio
    async def test_valid_url_key(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["url-key"]
            mock_settings.AUTH_TOKEN = "admin"
            result = await security_service.verify_key_or_goog_api_key(
                key="url-key", x_goog_api_key=None
            )
            assert result == "url-key"

    @pytest.mark.asyncio
    async def test_valid_goog_key_fallback(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["goog-key"]
            mock_settings.AUTH_TOKEN = "admin"
            result = await security_service.verify_key_or_goog_api_key(
                key="invalid", x_goog_api_key="goog-key"
            )
            assert result == "goog-key"

    @pytest.mark.asyncio
    async def test_both_invalid(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = ["valid"]
            mock_settings.AUTH_TOKEN = "admin"
            with pytest.raises(HTTPException) as exc_info:
                await security_service.verify_key_or_goog_api_key(
                    key="bad", x_goog_api_key="also-bad"
                )
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_no_key_no_goog(self, security_service):
        with patch("app.core.security.settings") as mock_settings:
            mock_settings.ALLOWED_TOKENS = []
            mock_settings.AUTH_TOKEN = "admin"
            with pytest.raises(HTTPException):
                await security_service.verify_key_or_goog_api_key(
                    key=None, x_goog_api_key=None
                )
