"""Tests for benchmark HTTP client and SSE parsing."""

import tempfile
from pathlib import Path

import pytest
import pytest_asyncio

from llm_benchkit.benchmark import (
    CompletionRequest,
    LlamaCppClient,
    SSEParser,
)
from tests.fixtures.fake_llama_server import create_fake_binary_script, run_fake_server


def create_test_fake_binary(scenario: str = "completion_success") -> tuple[str, str]:
    """Create fake binary and model for testing."""
    fake_binary = create_fake_binary_script(scenario)
    model_dir = tempfile.mkdtemp()
    model_path = Path(model_dir) / "model.gguf"
    with model_path.open("w") as f:
        f.write("fake model")
    return fake_binary, str(model_path)


@pytest_asyncio.fixture
async def fake_server():
    """Start a fake server for testing."""
    # Start the fake server directly on a known port

    server, thread, port = run_fake_server(host="127.0.0.1", port=0, scenario="completion_success")

    yield f"http://127.0.0.1:{port}"

    server.shutdown()
    thread.join(timeout=1)


class TestSSEParser:
    """Tests for SSE parser."""

    def test_parse_simple_event(self) -> None:
        """Test parsing a simple SSE event."""
        parser = SSEParser()
        chunk = 'data: {"content": "hello"}\n\n'
        events = parser.feed(chunk)
        assert len(events) == 1
        assert events[0].data == '{"content": "hello"}'
        assert events[0].event is None

    def test_parse_event_with_event_type(self) -> None:
        """Test parsing SSE event with event type."""
        parser = SSEParser()
        chunk = 'event: message\ndata: {"content": "hello"}\n\n'
        events = parser.feed(chunk)
        assert len(events) == 1
        assert events[0].event == "message"
        assert events[0].data == '{"content": "hello"}'

    def test_parse_multiple_events(self) -> None:
        """Test parsing multiple SSE events in one chunk."""
        parser = SSEParser()
        chunk = 'data: {"content": "hello"}\n\ndata: {"content": "world"}\n\n'
        events = parser.feed(chunk)
        assert len(events) == 2
        assert events[0].data == '{"content": "hello"}'
        assert events[1].data == '{"content": "world"}'

    def test_parse_fragmented_events(self) -> None:
        """Test parsing events split across chunks."""
        parser = SSEParser()
        chunk1 = 'data: {"content": "hel'
        chunk2 = 'lo"}\n\ndata: {"content": "wor'
        chunk3 = 'ld"}\n\n'

        events1 = parser.feed(chunk1)
        assert len(events1) == 0

        events2 = parser.feed(chunk2)
        # Second chunk completes first event
        assert len(events2) == 1
        assert events2[0].data == '{"content": "hello"}'

        events3 = parser.feed(chunk3)
        assert len(events3) == 1
        assert events3[0].data == '{"content": "world"}'

    def test_ignore_empty_lines_and_comments(self) -> None:
        """Test that empty lines and comments are ignored."""
        parser = SSEParser()
        chunk = ': heartbeat\n\ndata: {"content": "test"}\n\n'
        events = parser.feed(chunk)
        assert len(events) == 1
        assert events[0].data == '{"content": "test"}'

    def test_flush_remaining_buffer(self) -> None:
        """Test flushing remaining buffer."""
        parser = SSEParser()
        chunk = 'data: {"content": "test"}'
        events = parser.feed(chunk)
        assert len(events) == 0

        flushed = parser.flush()
        assert len(flushed) == 1
        assert flushed[0].data == '{"content": "test"}'


class TestCompletionRequest:
    """Tests for CompletionRequest model."""

    def test_to_dict(self) -> None:
        """Test conversion to dictionary."""
        request = CompletionRequest(
            prompt="Test prompt",
            n_predict=100,
            temperature=0.2,
            top_p=0.95,
            top_k=20,
            repeat_penalty=1.0,
            seed=42,
            cache_prompt=False,
            ignore_eos=True,
        )
        data = request.to_dict()
        assert data["prompt"] == "Test prompt"
        assert data["n_predict"] == 100
        assert data["temperature"] == 0.2
        assert data["top_p"] == 0.95
        assert data["top_k"] == 20
        assert data["repeat_penalty"] == 1.0
        assert data["seed"] == 42
        assert data["cache_prompt"] is False
        assert data["ignore_eos"] is True
        assert data["stream"] is True


class TestLlamaCppClient:
    """Tests for LlamaCppClient."""

    @pytest.mark.asyncio
    async def test_successful_completion(self, fake_server) -> None:
        """Test successful streaming completion."""
        # Parse host and port from fixture URL
        from urllib.parse import urlparse

        parsed = urlparse(fake_server)
        client = LlamaCppClient(host=parsed.hostname, port=parsed.port, request_timeout=30.0)
        try:
            request = CompletionRequest(
                prompt="Test prompt",
                n_predict=50,
                temperature=0.2,
                top_p=0.95,
                top_k=20,
                repeat_penalty=1.0,
                seed=42,
                cache_prompt=False,
                ignore_eos=True,
            )
            result = await client.completion(request)

            assert result.success is True
            assert result.generated_text == "x" * 50
            assert result.prompt_tokens == 20
            assert result.generated_tokens == 50
            assert result.prefill_tps is not None
            assert result.decode_tps is not None
            assert result.ttft_ms is not None
            assert result.end_to_end_ms is not None
            assert result.stop_reason == "length"
            assert result.native_timings is not None
            assert result.native_timings.prompt_n == 20
            assert result.native_timings.predicted_n == 50
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_completion_missing_timings(self) -> None:
        """Test completion without timing fields."""
        fake_binary, model_path = create_test_fake_binary("completion_missing_timings")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19998, scenario="completion_missing_timings"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            request = CompletionRequest(
                prompt="Test prompt",
                n_predict=50,
                temperature=0.2,
                top_p=0.95,
                top_k=20,
                repeat_penalty=1.0,
                seed=42,
                cache_prompt=False,
                ignore_eos=True,
            )
            result = await client.completion(request)

            assert result.success is True
            assert result.native_timings is None
            assert result.prefill_tps is None
            assert result.decode_tps is None
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()

    @pytest.mark.asyncio
    async def test_completion_early_eos(self) -> None:
        """Test completion that ends early (before n_predict)."""
        fake_binary, model_path = create_test_fake_binary("completion_early_eos")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19997, scenario="completion_early_eos"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            request = CompletionRequest(
                prompt="Test prompt",
                n_predict=100,
                temperature=0.2,
                top_p=0.95,
                top_k=20,
                repeat_penalty=1.0,
                seed=42,
                cache_prompt=False,
                ignore_eos=True,
            )
            result = await client.completion(request)

            assert result.success is True
            assert result.generated_tokens == 5  # Early EOS limits to 5 tokens
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()

    @pytest.mark.asyncio
    async def test_completion_error(self) -> None:
        """Test completion with HTTP error."""
        fake_binary, model_path = create_test_fake_binary("completion_error")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19996, scenario="completion_error"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            request = CompletionRequest(
                prompt="Test prompt",
                n_predict=50,
                temperature=0.2,
                top_p=0.95,
                top_k=20,
                repeat_penalty=1.0,
                seed=42,
                cache_prompt=False,
                ignore_eos=True,
            )
            result = await client.completion(request)

            assert result.success is False
            assert result.error is not None
            assert result.status_code == 500
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()

    @pytest.mark.asyncio
    async def test_completion_malformed_json(self) -> None:
        """Test completion with malformed JSON in stream."""
        fake_binary, model_path = create_test_fake_binary("completion_malformed_json")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19995, scenario="completion_malformed_json"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            request = CompletionRequest(
                prompt="Test prompt",
                n_predict=50,
                temperature=0.2,
                top_p=0.95,
                top_k=20,
                repeat_penalty=1.0,
                seed=42,
                cache_prompt=False,
                ignore_eos=True,
            )
            result = await client.completion(request)

            assert result.success is True  # Parser handles malformed JSON gracefully
            assert result.generated_text == ""
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()

    @pytest.mark.asyncio
    async def test_tokenize(self) -> None:
        """Test tokenize endpoint."""
        fake_binary, model_path = create_test_fake_binary("completion_success")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19994, scenario="completion_success"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            tokens = await client.tokenize("Test prompt for tokenization")

            assert tokens is not None
            assert isinstance(tokens, list)
            assert len(tokens) > 0
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()

    @pytest.mark.asyncio
    async def test_get_context_size(self) -> None:
        """Test getting context size from /props."""
        fake_binary, model_path = create_test_fake_binary("completion_success")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19993, scenario="completion_success"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            context_size = await client.get_context_size()

            assert context_size == 4096
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()

    @pytest.mark.asyncio
    async def test_health_check(self) -> None:
        """Test health check."""
        fake_binary, model_path = create_test_fake_binary("completion_success")

        from tests.fixtures.fake_llama_server import run_fake_server

        server, thread, port = run_fake_server(
            host="127.0.0.1", port=19992, scenario="completion_success"
        )

        try:
            client = LlamaCppClient(host="127.0.0.1", port=port, request_timeout=30.0)
            healthy = await client.health_check()

            assert healthy is True
        finally:
            await client.close()
            server.shutdown()
            thread.join(timeout=1)
            Path(fake_binary).unlink()
            Path(model_path).unlink()
            Path(Path(model_path).parent).rmdir()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
