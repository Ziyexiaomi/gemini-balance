"""Tests for app.utils.uploader module."""

from unittest.mock import patch, MagicMock

import pytest

from app.utils.uploader import (
    UploadError,
    UploadErrorType,
    ImageUploaderFactory,
    SmMsUploader,
    PicGoUploader,
    CloudFlareImgBedUploader,
)


class TestUploadError:
    def test_basic_error(self):
        err = UploadError("test error")
        assert "test error" in str(err)
        assert err.error_type == UploadErrorType.UNKNOWN
        assert err.status_code is None
        assert err.details == {}

    def test_error_with_all_fields(self):
        err = UploadError(
            "upload failed",
            error_type=UploadErrorType.SERVER_ERROR,
            status_code=500,
            details={"reason": "internal"},
        )
        assert err.error_type == UploadErrorType.SERVER_ERROR
        assert err.status_code == 500
        assert err.details == {"reason": "internal"}
        assert "server_error" in str(err)
        assert "500" in str(err)

    def test_error_with_original_exception(self):
        original = ValueError("original cause")
        err = UploadError("wrapped", original_error=original)
        assert err.original_error is original

    def test_from_response_json(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.json.return_value = {
            "message": "Bad request",
            "data": {"field": "invalid"},
        }
        err = UploadError.from_response(mock_resp)
        assert err.error_type == UploadErrorType.SERVER_ERROR
        assert err.status_code == 400
        assert "Bad request" in err.message

    def test_from_response_custom_message(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.json.return_value = {"message": "Forbidden"}
        err = UploadError.from_response(mock_resp, message="Custom message")
        assert err.message == "Custom message"

    def test_from_response_json_parse_failure(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.json.side_effect = ValueError("not json")
        err = UploadError.from_response(mock_resp)
        assert err.error_type == UploadErrorType.PARSE_ERROR
        assert err.status_code == 500


class TestUploadErrorType:
    def test_enum_values(self):
        assert UploadErrorType.NETWORK_ERROR.value == "network_error"
        assert UploadErrorType.AUTH_ERROR.value == "auth_error"
        assert UploadErrorType.INVALID_FILE.value == "invalid_file"
        assert UploadErrorType.SERVER_ERROR.value == "server_error"
        assert UploadErrorType.PARSE_ERROR.value == "parse_error"
        assert UploadErrorType.UNKNOWN.value == "unknown"


class TestImageUploaderFactory:
    def test_create_smms(self):
        uploader = ImageUploaderFactory.create("smms", api_key="test-key")
        assert isinstance(uploader, SmMsUploader)
        assert uploader.api_key == "test-key"

    def test_create_picgo(self):
        uploader = ImageUploaderFactory.create("picgo", api_key="picgo-key")
        assert isinstance(uploader, PicGoUploader)
        assert uploader.api_key == "picgo-key"

    def test_create_picgo_custom_url(self):
        uploader = ImageUploaderFactory.create(
            "picgo", api_key="key", api_url="https://custom.api/upload"
        )
        assert uploader.api_url == "https://custom.api/upload"

    def test_create_cloudflare(self):
        uploader = ImageUploaderFactory.create(
            "cloudflare_imgbed",
            auth_code="auth123",
            base_url="https://cf.example.com/upload",
        )
        assert isinstance(uploader, CloudFlareImgBedUploader)
        assert uploader.auth_code == "auth123"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            ImageUploaderFactory.create("unknown_provider", api_key="key")


class TestSmMsUploader:
    def test_successful_upload(self):
        uploader = SmMsUploader(api_key="test-key")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "success": True,
            "data": {
                "width": 100,
                "height": 200,
                "filename": "test.png",
                "size": 5000,
                "url": "https://smms.app/test.png",
                "delete": "https://smms.app/delete/test",
            },
        }
        with patch("app.utils.uploader.requests.post", return_value=mock_response):
            result = uploader.upload(b"fake image", "test.png")
            assert result.success is True
            assert result.data.url == "https://smms.app/test.png"
            assert result.data.width == 100

    def test_upload_failure(self):
        uploader = SmMsUploader(api_key="test-key")
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "success": False,
            "message": "Image upload repeated limit",
        }
        with patch("app.utils.uploader.requests.post", return_value=mock_response):
            with pytest.raises(UploadError):
                uploader.upload(b"fake image", "test.png")

    def test_network_error(self):
        uploader = SmMsUploader(api_key="test-key")
        import requests as req_lib

        with patch(
            "app.utils.uploader.requests.post",
            side_effect=req_lib.ConnectionError("timeout"),
        ):
            with pytest.raises(UploadError):
                uploader.upload(b"fake image", "test.png")


class TestCloudFlareImgBedUploader:
    def test_successful_upload_relative_path(self):
        uploader = CloudFlareImgBedUploader(
            auth_code="auth123", api_url="https://cf.example.com/upload"
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = [{"src": "/images/test.png"}]

        with patch("app.utils.uploader.requests.post", return_value=mock_response):
            result = uploader.upload(b"img", "test.png")
            assert result.success is True
            assert result.data.url == "https://cf.example.com/images/test.png"

    def test_successful_upload_absolute_url(self):
        uploader = CloudFlareImgBedUploader(
            auth_code="", api_url="https://cf.example.com/upload"
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = [
            {"src": "https://cdn.example.com/test.png"}
        ]

        with patch("app.utils.uploader.requests.post", return_value=mock_response):
            result = uploader.upload(b"img", "test.png")
            assert result.data.url == "https://cdn.example.com/test.png"

    def test_empty_response_raises(self):
        uploader = CloudFlareImgBedUploader(
            auth_code="auth", api_url="https://cf.example.com/upload"
        )
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = []

        with patch("app.utils.uploader.requests.post", return_value=mock_response):
            with pytest.raises(UploadError):
                uploader.upload(b"img", "test.png")

    def test_missing_src_raises(self):
        uploader = CloudFlareImgBedUploader(
            auth_code="auth", api_url="https://cf.example.com/upload"
        )
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = [{"no_src": "value"}]

        with patch("app.utils.uploader.requests.post", return_value=mock_response):
            with pytest.raises(UploadError):
                uploader.upload(b"img", "test.png")

    def test_url_with_auth_code(self):
        uploader = CloudFlareImgBedUploader(
            auth_code="secret", api_url="https://cf.example.com/upload"
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = [{"src": "/img.png"}]

        with patch("app.utils.uploader.requests.post", return_value=mock_response) as mock_post:
            uploader.upload(b"img", "test.png")
            call_url = mock_post.call_args[0][0]
            assert "authCode=secret" in call_url

    def test_url_without_auth_code(self):
        uploader = CloudFlareImgBedUploader(
            auth_code="", api_url="https://cf.example.com/upload"
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = [{"src": "/img.png"}]

        with patch("app.utils.uploader.requests.post", return_value=mock_response) as mock_post:
            uploader.upload(b"img", "test.png")
            call_url = mock_post.call_args[0][0]
            assert "authCode" not in call_url
