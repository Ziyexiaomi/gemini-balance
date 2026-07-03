"""Tests for app.config.config module (_parse_db_value function)."""

import json

import pytest

from app.config.config import _parse_db_value
from typing import List, Dict


class TestParseDbValueListStr:
    def test_json_array(self):
        result = _parse_db_value("API_KEYS", '["key1", "key2"]', List[str])
        assert result == ["key1", "key2"]

    def test_comma_separated(self):
        result = _parse_db_value("API_KEYS", "key1, key2, key3", List[str])
        assert result == ["key1", "key2", "key3"]

    def test_empty_json_array(self):
        result = _parse_db_value("API_KEYS", "[]", List[str])
        assert result == []

    def test_single_item(self):
        result = _parse_db_value("API_KEYS", '["single"]', List[str])
        assert result == ["single"]

    def test_numeric_values_stringified(self):
        result = _parse_db_value("ITEMS", "[1, 2, 3]", List[str])
        assert result == ["1", "2", "3"]


class TestParseDbValueDictStrFloat:
    def test_json_dict(self):
        result = _parse_db_value(
            "BUDGET", '{"model1": 0.5, "model2": 1.0}', Dict[str, float]
        )
        assert result == {"model1": 0.5, "model2": 1.0}

    def test_single_quoted_dict(self):
        result = _parse_db_value(
            "BUDGET", "{'model1': 0.5}", Dict[str, float]
        )
        assert result == {"model1": 0.5}

    def test_empty_dict(self):
        result = _parse_db_value("BUDGET", "{}", Dict[str, float])
        assert result == {}

    def test_invalid_json_returns_empty(self):
        result = _parse_db_value("BUDGET", "not json", Dict[str, float])
        assert result == {}


class TestParseDbValueBool:
    def test_true_values(self):
        for val in ["true", "True", "TRUE", "1", "yes", "on"]:
            assert _parse_db_value("FLAG", val, bool) is True

    def test_false_values(self):
        for val in ["false", "False", "0", "no", "off", "random"]:
            assert _parse_db_value("FLAG", val, bool) is False


class TestParseDbValueInt:
    def test_integer(self):
        assert _parse_db_value("PORT", "3306", int) == 3306

    def test_negative(self):
        assert _parse_db_value("VAL", "-5", int) == -5


class TestParseDbValueFloat:
    def test_float(self):
        assert _parse_db_value("DELAY", "0.016", float) == 0.016

    def test_integer_as_float(self):
        assert _parse_db_value("DELAY", "5", float) == 5.0


class TestParseDbValueStr:
    def test_string_passthrough(self):
        assert _parse_db_value("HOST", "localhost", str) == "localhost"

    def test_empty_string(self):
        assert _parse_db_value("HOST", "", str) == ""
