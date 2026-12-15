"""HTTP client for llama.cpp inference with SSE streaming support."""

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from llm_benchkit.benchmark.models import NativeTimings

HTTP_OK = 200


class InferenceError(Exception):
    """Base exception for inference errors."""

    def __init__(
        self, message: str, status_code: int | None = None, response_body: str | None = None
    ):
        self.status_code = status_code
        self.response_body = response_body
        super().__init__(message)


class ConnectionError(InferenceError):
    """Connection failed."""


class RequestTimeoutError(InferenceError):
    """Overall request deadline exceeded."""


class ReadTimeoutError(InferenceError):
    """Read timeout during streaming."""


class MalformedResponseError(InferenceError):
    """Malformed or unexpected response."""


class ServerTerminatedError(InferenceError):
    """Server terminated during request."""


@dataclass
class CompletionRequest:
    """Native llama.cpp completion request."""

    prompt: str
    n_predict: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    seed: int
    cache_prompt: bool
    ignore_eos: bool
    stream: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "n_predict": self.n_predict,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "seed": self.seed,
            "cache_prompt": self.cache_prompt,
            "ignore_eos": self.ignore_eos,
            "stream": self.stream,
        }


@dataclass
class SSEEvent:
    """Parsed SSE event."""

    event: str | None
    data: str
    raw: str


class SSEParser:
    """Minimal SSE parser for llama.cpp streaming responses."""

    def __init__(self):
        self.buffer = ""

    def feed(self, chunk: str) -> list[SSEEvent]:
        """Feed a chunk of data and return parsed events."""
        self.buffer += chunk
        events = []

        while "\n\n" in self.buffer:
            event_text, self.buffer = self.buffer.split("\n\n", 1)
            event = self._parse_event(event_text)
            if event:
                events.append(event)

        return events

    @staticmethod
    def _parse_event(event_text: str) -> SSEEvent | None:
        """Parse a single SSE event."""
        lines = event_text.split("\n")
        event_type = None
        data_parts = []

        for line in lines:
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                data_parts.append(line[5:].strip())
            elif line.startswith(":"):
                # Comment/heartbeat - ignore
                continue
            elif not line:
                continue

        if not data_parts:
            return None

        data = "\n".join(data_parts)
        return SSEEvent(event=event_type, data=data, raw=event_text)

    def flush(self) -> list[SSEEvent]:
        """Flush remaining buffer and return any final events."""
        events = []
        if self.buffer.strip():
            event = self._parse_event(self.buffer)
            if event:
                events.append(event)
            self.buffer = ""
        return events


@dataclass
class InferenceResult:
    """Result of a single inference request."""

    success: bool
    generated_text: str = ""
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    prompt_processing_ms: float | None = None
    generation_ms: float | None = None
    prefill_tps: float | None = None
    decode_tps: float | None = None
    native_decode_tps: float | None = None
    ttft_ms: float | None = None
    end_to_end_ms: float | None = None
    stop_reason: str | None = None
    cache_information: dict[str, Any] | None = None
    native_timings: NativeTimings | None = None
    error: str | None = None
    status_code: int | None = None
    raw_events: list[SSEEvent] = None

    def __post_init__(self):
        if self.raw_events is None:
            self.raw_events = []


class LlamaCppClient:
    """Native llama.cpp inference client with SSE streaming."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18060,
        request_timeout: float = 600.0,
    ):
        self.base_url = f"http://{host}:{port}"
        self.request_timeout = request_timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.request_timeout))
        return self._client

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def completion(self, request: CompletionRequest) -> InferenceResult:
        """Execute a streaming completion request."""
        url = f"{self.base_url}/completion"
        client = await self._get_client()
        request_start = time.monotonic()

        state = self._init_completion_state()
        status_code, error = await self._stream_completion(
            client, url, request, state, request_start
        )

        if error:
            return error

        return self._build_result(state, request_start, status_code)

    @staticmethod
    def _init_completion_state() -> dict[str, Any]:
        """Initialize state for completion streaming."""
        return {
            "first_content_time": None,
            "generated_text": "",
            "raw_events": [],
            "parser": SSEParser(),
            "native_timings": None,
            "stop_reason": None,
            "cache_info": None,
        }

    async def _stream_completion(
        self,
        client: httpx.AsyncClient,
        url: str,
        request: CompletionRequest,
        state: dict[str, Any],
        request_start: float,
    ) -> tuple[int | None, InferenceResult | None]:
        """Stream completion and process events. Returns (status_code, error_result or None)."""
        try:
            return await self._execute_stream(client, url, request, state, request_start)
        except httpx.ConnectError as e:
            return self._connection_error(e)
        except httpx.ReadTimeout as e:
            return self._timeout_error("Read timeout", e)
        except httpx.TimeoutException as e:
            return self._timeout_error("Request timeout", e)
        except Exception as e:
            return self._unexpected_error(e)

    async def _execute_stream(
        self,
        client: httpx.AsyncClient,
        url: str,
        request: CompletionRequest,
        state: dict[str, Any],
        request_start: float,
    ) -> tuple[int | None, InferenceResult | None]:
        """Execute the streaming request."""
        async with client.stream(
            "POST",
            url,
            json=request.to_dict(),
            headers={"Accept": "text/event-stream"},
            timeout=httpx.Timeout(self.request_timeout),
        ) as response:
            status_code = response.status_code

            if response.status_code != HTTP_OK:
                body = await response.aread()
                error_text = body.decode("utf-8", errors="replace")
                return status_code, InferenceResult(
                    success=False,
                    error=f"HTTP {status_code}: {error_text}",
                    status_code=status_code,
                )

            await self._process_stream(response, state, request_start)
            return status_code, None

    @staticmethod
    def _connection_error(e: Exception) -> tuple[None, InferenceResult]:
        """Handle connection error."""
        return None, InferenceResult(
            success=False, error=f"Connection failed: {e}", status_code=None
        )

    @staticmethod
    def _timeout_error(prefix: str, e: Exception) -> tuple[None, InferenceResult]:
        """Handle timeout error."""
        return None, InferenceResult(success=False, error=f"{prefix}: {e}", status_code=None)

    @staticmethod
    def _unexpected_error(e: Exception) -> tuple[None, InferenceResult]:
        """Handle unexpected error."""
        return None, InferenceResult(
            success=False, error=f"Unexpected error: {e}", status_code=None
        )

    async def _process_stream(
        self,
        response: httpx.Response,
        state: dict[str, Any],
        request_start: float,
    ) -> None:
        """Process streaming response chunks."""
        async for chunk in response.aiter_text():
            chunk_start = time.monotonic()
            events = state["parser"].feed(chunk)
            for event in events:
                state["raw_events"].append(event)
                self._update_state_from_event(state, event, chunk_start, request_start)

        # Flush any remaining events
        for event in state["parser"].flush():
            state["raw_events"].append(event)
            self._update_state_from_event(state, event, time.monotonic(), request_start)

    def _update_state_from_event(
        self,
        state: dict[str, Any],
        event: SSEEvent,
        chunk_time: float,
        request_start: float,
    ) -> None:
        """Update state from processed event."""
        result = self._process_event(
            event,
            state["generated_text"],
            state["first_content_time"],
            chunk_time,
            request_start,
        )
        if result:
            (
                state["generated_text"],
                state["first_content_time"],
                state["native_timings"],
                state["stop_reason"],
                state["cache_info"],
            ) = result

    @staticmethod
    def _build_result(
        state: dict[str, Any],
        request_start: float,
        status_code: int | None,
    ) -> InferenceResult:
        """Build InferenceResult from accumulated state."""
        request_end = time.monotonic()
        end_to_end_ms = (request_end - request_start) * 1000

        # Calculate client-side TTFT
        ttft_ms = None
        if state["first_content_time"] is not None:
            ttft_ms = (state["first_content_time"] - request_start) * 1000

        # Extract token counts and timing from native timings if available
        native = state["native_timings"]
        prompt_tokens = native.prompt_n if native else None
        generated_tokens = native.predicted_n if native else None
        prompt_processing_ms = native.prompt_ms if native else None
        generation_ms = native.predicted_ms if native else None

        # Calculate throughput from native timings
        prefill_tps = None
        decode_tps = None
        native_decode_tps = None
        if native:
            if (
                native.prompt_n is not None
                and native.prompt_ms is not None
                and native.prompt_ms > 0
            ):
                prefill_tps = native.prompt_n / (native.prompt_ms / 1000)
            if (
                native.predicted_n is not None
                and native.predicted_ms is not None
                and native.predicted_ms > 0
            ):
                decode_tps = native.predicted_n / (native.predicted_ms / 1000)
                if native.predicted_per_second is not None:
                    native_decode_tps = native.predicted_per_second
                elif native.predicted_n > 1:
                    native_decode_tps = (native.predicted_n - 1) / (native.predicted_ms / 1000)

        return InferenceResult(
            success=True,
            generated_text=state["generated_text"],
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            prompt_processing_ms=prompt_processing_ms,
            generation_ms=generation_ms,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            native_decode_tps=native_decode_tps,
            ttft_ms=ttft_ms,
            end_to_end_ms=end_to_end_ms,
            stop_reason=state["stop_reason"],
            cache_information=state["cache_info"],
            native_timings=native,
            status_code=status_code,
            raw_events=state["raw_events"],
        )

    @staticmethod
    def _process_event(
        event: SSEEvent,
        current_text: str,
        first_content_time: float | None,
        chunk_time: float,
        request_start: float,
    ) -> tuple[str, float | None, NativeTimings | None, str | None, dict[str, Any] | None] | None:
        """Process a single SSE event. Returns updated state if event was meaningful."""
        # Skip empty data
        if not event.data or not event.data.strip():
            return None

        # Handle [DONE] marker
        if event.data.strip() == "[DONE]":
            return None

        try:
            data = json.loads(event.data)
        except json.JSONDecodeError:
            # Malformed JSON - ignore but preserve raw
            return None

        # Check for timing information in the response (final event)
        if "timings" in data:
            return LlamaCppClient._process_timings_event(data, current_text, first_content_time)

        # Handle content events
        content = data.get("content") or data.get("token") or ""
        if content:
            return LlamaCppClient._process_content_event(
                current_text, first_content_time, chunk_time, content
            )

        # Other event types (metadata, etc.) - preserve but don't update content
        return None

    @staticmethod
    def _process_timings_event(
        data: dict[str, Any],
        current_text: str,
        first_content_time: float | None,
    ) -> tuple[str, float | None, NativeTimings | None, str | None, dict[str, Any] | None]:
        """Process timings event and return updated state."""
        timings = data["timings"]
        native = NativeTimings(
            prompt_n=timings.get("prompt_n"),
            prompt_ms=timings.get("prompt_ms"),
            prompt_per_second=timings.get("prompt_per_second"),
            predicted_n=timings.get("predicted_n"),
            predicted_ms=timings.get("predicted_ms"),
            predicted_per_second=timings.get("predicted_per_second"),
        )
        # Also check for cache info
        cache_info = {}
        if "cache_hit" in timings:
            cache_info["cache_hit"] = timings["cache_hit"]
        if "cache_miss" in timings:
            cache_info["cache_miss"] = timings["cache_miss"]
        if "cache_n" in timings:
            cache_info["tokens_cached"] = timings["cache_n"]

        # Check for stop reason (llama.cpp uses stop_type in final event)
        stop_reason = None
        if "stop_reason" in data:
            stop_reason = data["stop_reason"]
        elif "stop_type" in data:
            stop_reason = data["stop_type"]

        # Check for tokens_cached at top level
        if "tokens_cached" in data:
            cache_info["tokens_cached"] = data["tokens_cached"]

        if "truncated" in data:
            native.truncated = data["truncated"]
        return (
            current_text,
            first_content_time,
            native,
            stop_reason,
            cache_info if cache_info else None,
        )

    @staticmethod
    def _process_content_event(
        current_text: str,
        first_content_time: float | None,
        chunk_time: float,
        content: str,
    ) -> tuple[str, float | None, NativeTimings | None, str | None, dict[str, Any] | None]:
        """Process content event and return updated state."""
        new_text = current_text + content
        new_first_content = first_content_time
        if first_content_time is None and content.strip():
            new_first_content = chunk_time
        return new_text, new_first_content, None, None, None

    async def tokenize(self, text: str) -> list[int] | None:
        """Tokenize text using llama-server /tokenize endpoint."""
        url = f"{self.base_url}/tokenize"
        client = await self._get_client()

        try:
            response = await client.post(
                url,
                json={"content": text},
                timeout=httpx.Timeout(30.0),
            )
            if response.status_code == HTTP_OK:
                data = response.json()
                return data.get("tokens", [])
        except Exception:
            pass
        return None

    async def get_context_size(self) -> int | None:
        """Get context size from /props endpoint."""
        url = f"{self.base_url}/props"
        client = await self._get_client()

        try:
            response = await client.get(url, timeout=httpx.Timeout(10.0))
            if response.status_code == HTTP_OK:
                data = response.json()
                return data.get("n_ctx") or data.get("context_size")
        except Exception:
            pass
        return None

    async def health_check(self) -> bool:
        """Check if server is healthy."""
        url = f"{self.base_url}/health"
        client = await self._get_client()

        try:
            response = await client.get(url, timeout=httpx.Timeout(5.0))
            if response.status_code == HTTP_OK:
                data = response.json()
                return data.get("status") == "ok"
        except Exception:
            pass
        return False
