"""Tests for app.exception.exceptions module."""

import pytest

from app.exception.exceptions import (
    APIError,
    AuthenticationError,
    AuthorizationError,
    ResourceNotFoundError,
    ModelNotSupportedError,
    APIKeyError,
    ServiceUnavailableError,
)


class TestAPIError:
    def test_basic_api_error(self):
        err = APIError(status_code=500, detail="Something went wrong")
        assert err.status_code == 500
        assert err.detail == "Something went wrong"
        assert err.error_code == "api_error"

    def test_custom_error_code(self):
        err = APIError(status_code=400, detail="Bad", error_code="bad_request")
        assert err.error_code == "bad_request"

    def test_str_representation(self):
        err = APIError(status_code=500, detail="fail")
        assert str(err) == "fail"


class TestAuthenticationError:
    def test_defaults(self):
        err = AuthenticationError()
        assert err.status_code == 401
        assert err.error_code == "authentication_error"
        assert "Authentication failed" in err.detail

    def test_custom_message(self):
        err = AuthenticationError(detail="Token expired")
        assert err.detail == "Token expired"


class TestAuthorizationError:
    def test_defaults(self):
        err = AuthorizationError()
        assert err.status_code == 403
        assert err.error_code == "authorization_error"

    def test_custom_message(self):
        err = AuthorizationError(detail="Insufficient permissions")
        assert err.detail == "Insufficient permissions"


class TestResourceNotFoundError:
    def test_defaults(self):
        err = ResourceNotFoundError()
        assert err.status_code == 404
        assert err.error_code == "resource_not_found"

    def test_custom_message(self):
        err = ResourceNotFoundError(detail="User not found")
        assert err.detail == "User not found"


class TestModelNotSupportedError:
    def test_includes_model_name(self):
        err = ModelNotSupportedError("gpt-5")
        assert err.status_code == 400
        assert "gpt-5" in err.detail
        assert err.error_code == "model_not_supported"


class TestAPIKeyError:
    def test_defaults(self):
        err = APIKeyError()
        assert err.status_code == 401
        assert err.error_code == "api_key_error"

    def test_custom_message(self):
        err = APIKeyError(detail="Key revoked")
        assert err.detail == "Key revoked"


class TestServiceUnavailableError:
    def test_defaults(self):
        err = ServiceUnavailableError()
        assert err.status_code == 503
        assert err.error_code == "service_unavailable"


class TestExceptionInheritance:
    def test_all_inherit_from_api_error(self):
        assert issubclass(AuthenticationError, APIError)
        assert issubclass(AuthorizationError, APIError)
        assert issubclass(ResourceNotFoundError, APIError)
        assert issubclass(ModelNotSupportedError, APIError)
        assert issubclass(APIKeyError, APIError)
        assert issubclass(ServiceUnavailableError, APIError)

    def test_all_inherit_from_exception(self):
        assert issubclass(APIError, Exception)
