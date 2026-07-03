"""Tests for app.handler.stream_optimizer module."""

import pytest

from app.handler.stream_optimizer import StreamOptimizer


class TestStreamOptimizer:
    def setup_method(self):
        self.optimizer = StreamOptimizer(
            min_delay=0.016,
            max_delay=0.024,
            short_text_threshold=10,
            long_text_threshold=50,
            chunk_size=5,
        )

    def test_short_text_gets_max_delay(self):
        delay = self.optimizer.calculate_delay(5)
        assert delay == 0.024

    def test_exact_short_threshold_gets_max_delay(self):
        delay = self.optimizer.calculate_delay(10)
        assert delay == 0.024

    def test_long_text_gets_min_delay(self):
        delay = self.optimizer.calculate_delay(100)
        assert delay == 0.016

    def test_exact_long_threshold_gets_min_delay(self):
        delay = self.optimizer.calculate_delay(50)
        assert delay == 0.016

    def test_medium_text_interpolated(self):
        delay = self.optimizer.calculate_delay(25)
        assert 0.016 < delay < 0.024

    def test_zero_length_gets_max_delay(self):
        delay = self.optimizer.calculate_delay(0)
        assert delay == 0.024

    def test_split_text_into_chunks(self):
        chunks = self.optimizer.split_text_into_chunks("HelloWorld!")
        assert chunks == ["Hello", "World", "!"]

    def test_split_empty_text(self):
        chunks = self.optimizer.split_text_into_chunks("")
        assert chunks == []

    def test_split_text_exact_chunk_size(self):
        chunks = self.optimizer.split_text_into_chunks("ABCDE")
        assert chunks == ["ABCDE"]

    def test_split_text_shorter_than_chunk(self):
        chunks = self.optimizer.split_text_into_chunks("Hi")
        assert chunks == ["Hi"]

    def test_custom_parameters(self):
        custom = StreamOptimizer(
            min_delay=0.01,
            max_delay=0.1,
            short_text_threshold=5,
            long_text_threshold=100,
            chunk_size=10,
        )
        assert custom.calculate_delay(1) == 0.1
        assert custom.calculate_delay(200) == 0.01
        chunks = custom.split_text_into_chunks("A" * 25)
        assert len(chunks) == 3

    @pytest.mark.asyncio
    async def test_optimize_stream_output_long_text(self):
        long_text = "A" * 50
        results = []
        async for chunk in self.optimizer.optimize_stream_output(
            long_text,
            create_response_chunk=lambda t: t,
            format_chunk=lambda c: c,
        ):
            results.append(chunk)
        joined = "".join(results)
        assert joined == long_text

    @pytest.mark.asyncio
    async def test_optimize_stream_output_short_text(self):
        short_text = "Hi"
        results = []
        async for chunk in self.optimizer.optimize_stream_output(
            short_text,
            create_response_chunk=lambda t: t,
            format_chunk=lambda c: c,
        ):
            results.append(chunk)
        assert "".join(results) == short_text
        assert len(results) == 2  # character-by-character

    @pytest.mark.asyncio
    async def test_optimize_stream_output_empty(self):
        results = []
        async for chunk in self.optimizer.optimize_stream_output(
            "",
            create_response_chunk=lambda t: t,
            format_chunk=lambda c: c,
        ):
            results.append(chunk)
        assert results == []
