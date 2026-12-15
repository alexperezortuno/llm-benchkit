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
        first_content_time: float | None = None
        generated_text = ""
        raw_events: list[SSEEvent] = []

        parser = SSEParser()
        native_timings: NativeTimings | None = None
        stop_reason: str | None = None
        cache_info: dict[str, Any] | None = None
        status_code: int | None = None

        try:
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
                    return InferenceResult(
                        success=False,
                        error=f"HTTP {status_code}: {error_text}",
                        status_code=status_code,
                    )

                async for chunk in response.aiter_text():
                    chunk_start = time.monotonic()

                    events = parser.feed(chunk)
                    for event in events:
                        raw_events.append(event)
                        result = self._process_event(
                            event,
                            generated_text,
                            first_content_time,
                            chunk_start,
                            request_start,
                        )
                        if result:
                            (
                                generated_text,
                                first_content_time,
                                native_timings,
                                stop_reason,
                                cache_info,
                            ) = result

                # Flush any remaining events
                for event in parser.flush():
                    raw_events.append(event)
                    result = self._process_event(
                        event,
                        generated_text,
                        first_content_time,
                        time.monotonic(),
                        request_start,
                    )
                    if result:
                        (
                            generated_text,
                            first_content_time,
                            native_timings,
                            stop_reason,
                            cache_info,
                        ) = result

        except httpx.ConnectError as e:
            return InferenceResult(
                success=False,
                error=f"Connection failed: {e}",
                status_code=None,
            )
        except httpx.ReadTimeout as e:
            return InferenceResult(
                success=False,
                error=f"Read timeout: {e}",
                status_code=None,
            )
        except httpx.TimeoutException as e:
            return InferenceResult(
                success=False,
                error=f"Request timeout: {e}",
                status_code=None,
            )
        except Exception as e:
            return InferenceResult(
                success=False,
                error=f"Unexpected error: {e}",
                status_code=None,
            )

        request_end = time.monotonic()
        end_to_end_ms = (request_end - request_start) * 1000

        # Calculate client-side TTFT
        ttft_ms = None
        if first_content_time is not None:
            ttft_ms = (first_content_time - request_start) * 1000

        # Extract token counts and timing from native timings if available
        prompt_tokens = native_timings.prompt_n if native_timings else None
        generated_tokens = native_timings.predicted_n if native_timings else None
        prompt_processing_ms = native_timings.prompt_ms if native_timings else None
        generation_ms = native_timings.predicted_ms if native_timings else None

        # Calculate throughput from native timings
        prefill_tps = None
        if (
            native_timings
            and native_timings.prompt_n is not None
            and native_timings.prompt_ms is not None
        ):
            if native_timings.prompt_ms > 0:
                prefill_tps = native_timings.prompt_n / (native_timings.prompt_ms / 1000)

        decode_tps = None
        if (
            native_timings
            and native_timings.predicted_n is not None
            and native_timings.predicted_ms is not None
        ):
            if native_timings.predicted_ms > 0:
                decode_tps = native_timings.predicted_n / (native_timings.predicted_ms / 1000)

        # Determine if generation completed

        return InferenceResult(
            success=True,
            generated_text=generated_text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            prompt_processing_ms=prompt_processing_ms,
            generation_ms=generation_ms,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            ttft_ms=ttft_ms,
            end_to_end_ms=end_to_end_ms,
            stop_reason=stop_reason,
            cache_information=cache_info,
            native_timings=native_timings,
            status_code=status_code,
            raw_events=raw_events,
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

        # Check for timing information in the response
        if "timings" in data:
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
            if "stop_reason" in data:
                stop_reason = data["stop_reason"]
            else:
                stop_reason = None
            if "truncated" in data:
                native.truncated = data["truncated"]
            return (
                current_text,
                first_content_time,
                native,
                stop_reason,
                cache_info if cache_info else None,
            )

        # Handle content events
        content = data.get("content") or data.get("token") or ""
        if content:
            new_text = current_text + content
            new_first_content = first_content_time
            if first_content_time is None and content.strip():
                new_first_content = chunk_time
            return new_text, new_first_content, None, None, None

        # Other event types (metadata, etc.) - preserve but don't update content
        return None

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
