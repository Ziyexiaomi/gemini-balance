"""Tests for app.service.key.key_manager module."""

from unittest.mock import patch

import pytest

from app.service.key.key_manager import KeyManager


@pytest.fixture
def key_manager():
    with patch("app.service.key.key_manager.settings") as mock_settings:
        mock_settings.MAX_FAILURES = 3
        mock_settings.PAID_KEY = "paid-key-123"
        mock_settings.MAX_RETRIES = 3
        km = KeyManager(["key-1", "key-2", "key-3"])
    return km


class TestKeyManager:
    @pytest.mark.asyncio
    async def test_get_next_key_round_robin(self, key_manager):
        k1 = await key_manager.get_next_key()
        k2 = await key_manager.get_next_key()
        k3 = await key_manager.get_next_key()
        k4 = await key_manager.get_next_key()
        assert k1 == "key-1"
        assert k2 == "key-2"
        assert k3 == "key-3"
        assert k4 == "key-1"

    @pytest.mark.asyncio
    async def test_get_paid_key(self, key_manager):
        result = await key_manager.get_paid_key()
        assert result == "paid-key-123"

    @pytest.mark.asyncio
    async def test_is_key_valid_initially(self, key_manager):
        assert await key_manager.is_key_valid("key-1") is True
        assert await key_manager.is_key_valid("key-2") is True

    @pytest.mark.asyncio
    async def test_key_becomes_invalid_after_max_failures(self, key_manager):
        key_manager.key_failure_counts["key-1"] = 3
        assert await key_manager.is_key_valid("key-1") is False

    @pytest.mark.asyncio
    async def test_reset_failure_counts(self, key_manager):
        key_manager.key_failure_counts["key-1"] = 5
        key_manager.key_failure_counts["key-2"] = 3
        await key_manager.reset_failure_counts()
        assert key_manager.key_failure_counts["key-1"] == 0
        assert key_manager.key_failure_counts["key-2"] == 0

    @pytest.mark.asyncio
    async def test_reset_key_failure_count_existing(self, key_manager):
        key_manager.key_failure_counts["key-1"] = 5
        result = await key_manager.reset_key_failure_count("key-1")
        assert result is True
        assert key_manager.key_failure_counts["key-1"] == 0

    @pytest.mark.asyncio
    async def test_reset_key_failure_count_nonexistent(self, key_manager):
        result = await key_manager.reset_key_failure_count("nonexistent-key")
        assert result is False

    @pytest.mark.asyncio
    async def test_get_next_working_key_all_valid(self, key_manager):
        key = await key_manager.get_next_working_key()
        assert key in ["key-1", "key-2", "key-3"]

    @pytest.mark.asyncio
    async def test_get_next_working_key_skips_invalid(self, key_manager):
        key_manager.key_failure_counts["key-1"] = 5
        # Consume key-1 from cycle
        await key_manager.get_next_key()  # returns key-1
        # Put cycle back by getting key-2
        # Now get_next_working_key starts from key-2
        key_manager.key_cycle.__next__  # just ensure cycle position
        key = await key_manager.get_next_working_key()
        assert key in ["key-2", "key-3"]

    @pytest.mark.asyncio
    async def test_handle_api_failure_increments_count(self, key_manager):
        with patch.object(key_manager, "MAX_FAILURES", 3):
            with patch(
                "app.service.key.key_manager.settings"
            ) as mock_settings:
                mock_settings.MAX_RETRIES = 3
                await key_manager.handle_api_failure("key-1", 1)
                assert key_manager.key_failure_counts["key-1"] == 1

    @pytest.mark.asyncio
    async def test_handle_api_failure_returns_new_key(self, key_manager):
        with patch(
            "app.service.key.key_manager.settings"
        ) as mock_settings:
            mock_settings.MAX_RETRIES = 3
            new_key = await key_manager.handle_api_failure("key-1", 1)
            assert new_key != ""

    @pytest.mark.asyncio
    async def test_handle_api_failure_max_retries_returns_empty(self, key_manager):
        with patch(
            "app.service.key.key_manager.settings"
        ) as mock_settings:
            mock_settings.MAX_RETRIES = 3
            result = await key_manager.handle_api_failure("key-1", 3)
            assert result == ""

    def test_get_fail_count(self, key_manager):
        assert key_manager.get_fail_count("key-1") == 0
        key_manager.key_failure_counts["key-1"] = 7
        assert key_manager.get_fail_count("key-1") == 7

    def test_get_fail_count_unknown_key(self, key_manager):
        assert key_manager.get_fail_count("unknown-key") == 0

    @pytest.mark.asyncio
    async def test_get_keys_by_status(self, key_manager):
        key_manager.key_failure_counts["key-1"] = 5
        key_manager.key_failure_counts["key-2"] = 0
        key_manager.key_failure_counts["key-3"] = 2

        result = await key_manager.get_keys_by_status()
        assert "key-1" in result["invalid_keys"]
        assert "key-2" in result["valid_keys"]
        assert "key-3" in result["valid_keys"]
        assert result["invalid_keys"]["key-1"] == 5

    @pytest.mark.asyncio
    async def test_get_first_valid_key(self, key_manager):
        key = await key_manager.get_first_valid_key()
        assert key == "key-1"

    @pytest.mark.asyncio
    async def test_get_first_valid_key_first_invalid(self, key_manager):
        key_manager.key_failure_counts["key-1"] = 5
        key = await key_manager.get_first_valid_key()
        assert key == "key-2"

    @pytest.mark.asyncio
    async def test_get_first_valid_key_all_invalid(self, key_manager):
        for k in key_manager.api_keys:
            key_manager.key_failure_counts[k] = 5
        key = await key_manager.get_first_valid_key()
        assert key == "key-1"  # falls back to first key
