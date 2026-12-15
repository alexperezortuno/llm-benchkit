"""Fake llama-server for testing runtime lifecycle and benchmark."""

import asyncio
import json
import pathlib
import signal
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import Any, Self
from urllib.parse import urlparse


class FakeLlamaServerHandler(BaseHTTPRequestHandler):
    """HTTP handler for fake llama-server."""

    def __init__(self, *args, scenario: str = "immediate_ready", **kwargs):
        self.scenario = scenario
        self.start_time = time.monotonic()
        self.ready_after = 2.0 if scenario == "delayed_ready" else 0.0
        self.never_ready = scenario == "never_ready"
        self.loading_responses = scenario == "loading_responses"
        self.invalid_health = scenario == "invalid_health"
        self.http_error = scenario == "http_error"
        self.props_data = {
            "version": "fake-llama-server-1.0",
            "model": "fake-model",
            "context": 4096,
            "n_gpu_layers": 0,
            "n_ctx": 4096,
        }
        self.models_data = {
            "object": "list",
            "data": [
                {
                    "id": "fake-model",
                    "object": "model",
                    "owned_by": "fake",
                }
            ],
        }
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            self.handle_health()
        elif path == "/props":
            self.handle_props()
        elif path == "/v1/models":
            self.handle_models()
        elif path == "/tokenize":
            self.handle_tokenize_get()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"

        if path == "/completion":
            self.handle_completion(body)
        elif path == "/tokenize":
            self.handle_tokenize_post(body)
        else:
            self.send_response(404)
            self.end_headers()

    def handle_health(self) -> None:
        elapsed = time.monotonic() - self.start_time

        if self.never_ready:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "loading"}')
            return

        if self.http_error:
            self.send_response(500)
            self.end_headers()
            return

        if self.loading_responses:
            if elapsed < self.ready_after:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "loading"}')
                return

        if self.invalid_health:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "unknown"}')
            return

        if elapsed >= self.ready_after:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "loading"}')

    def handle_props(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.props_data).encode())

    def handle_models(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.models_data).encode())

    def handle_tokenize_get(self) -> None:
        self.send_response(405)
        self.end_headers()

    def handle_tokenize_post(self, body: str) -> None:
        try:
            data = json.loads(body)
            content = data.get("content", "")
            # Simple tokenization: split by whitespace, ~4 chars per token
            tokens = list(range(len(content) // 4 + 1))
            response = {"tokens": tokens}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
        except Exception:
            self.send_response(400)
            self.end_headers()

    def handle_completion(self, body: str) -> None:
        """Handle POST /completion with SSE streaming."""
        try:
            request = json.loads(body)
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return

        request.get("stream", True)
        n_predict = request.get("n_predict", 100)

        if self.scenario == "completion_error":
            self.send_response(500)
            self.end_headers()
            return

        if self.scenario == "completion_malformed_json":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: not valid json\n\n")
            return

        if self.scenario == "completion_incomplete_stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"content": "partial"}\n\n')
            # Don't send completion - simulate dropped connection
            return

        if self.scenario == "completion_early_eos":
            # Send only a few tokens then stop
            n_predict = min(n_predict, 5)

        if self.scenario == "completion_missing_timings":
            # Send completion without timing fields
            self._send_sse_completion(n_predict, include_timings=False)
            return

        if self.scenario == "completion_context_exceeded":
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": "Context length exceeded"}')
            return

        # Normal completion with timings
        self._send_sse_completion(n_predict, include_timings=True)

    def _send_sse_completion(self, n_predict: int, include_timings: bool = True) -> None:
        """Send SSE streaming completion response."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        # Don't send Connection: keep-alive, let the server close the connection
        self.end_headers()

        # Simulate prompt tokens
        prompt_tokens = 20
        prompt_ms = 100.0

        # Generate tokens in chunks
        tokens_per_chunk = 10
        generated = 0
        generation_start = time.monotonic()

        while generated < n_predict:
            chunk_size = min(tokens_per_chunk, n_predict - generated)
            content = "x" * chunk_size  # Simple token representation

            event_data = {"content": content}
            data = f"data: {json.dumps(event_data)}\n\n".encode()
            self.request.sendall(data)

            generated += chunk_size
            time.sleep(0.01)  # Small delay to simulate generation

        generation_ms = (time.monotonic() - generation_start) * 1000

        # Final event with timings
        if include_timings:
            timings = {
                "prompt_n": prompt_tokens,
                "prompt_ms": prompt_ms,
                "prompt_per_second": prompt_tokens / (prompt_ms / 1000) if prompt_ms > 0 else 0,
                "predicted_n": generated,
                "predicted_ms": generation_ms,
                "predicted_per_second": generated / (generation_ms / 1000)
                if generation_ms > 0
                else 0,
            }
            final_data = {"timings": timings, "stop_reason": "length"}
            self.request.sendall(f"data: {json.dumps(final_data)}\n\n".encode())
        else:
            final_data = {"stop_reason": "length"}
            self.request.sendall(f"data: {json.dumps(final_data)}\n\n".encode())

        self.request.sendall(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args: Any) -> None:
        pass


def run_fake_server(
    host: str = "127.0.0.1",
    port: int = 0,
    scenario: str = "immediate_ready",
    shutdown_signal: signal.Signals = signal.SIGINT,
    create_child: bool = False,
) -> tuple[HTTPServer, Thread, int]:
    """Run a fake llama-server in a background thread."""

    def handler(*args, **kwargs):
        return FakeLlamaServerHandler(*args, scenario=scenario, **kwargs)

    server = HTTPServer((host, port), handler)
    actual_port = server.server_address[1]

    def serve():
        server.serve_forever()

    thread = Thread(target=serve, daemon=True)
    thread.start()

    return server, thread, actual_port


async def run_fake_server_async(
    host: str = "127.0.0.1",
    port: int = 0,
    scenario: str = "immediate_ready",
    shutdown_delay: float = 0.0,
    create_child: bool = False,
) -> tuple[asyncio.Server, int]:
    """Run a fake llama-server using asyncio."""

    async def handle_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        request = await reader.read(4096)
        request_str = request.decode()
        lines = request_str.split("\r\n")
        if not lines:
            writer.close()
            return

        first_line = lines[0]
        parts = first_line.split(" ") if " " in first_line else ("", "", "")
        if len(parts) != 3:
            writer.close()
            return
        method, path, _ = parts

        # Read body for POST
        body = ""
        if method == "POST":
            content_length = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    content_length = int(line.split(":", 1)[1].strip())
            if content_length > 0:
                body = await reader.readexactly(content_length)
                body = body.decode()

        response = ""
        if path == "/health":
            if scenario == "never_ready":
                response = (
                    'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{"status": "loading"}'
                )
            elif scenario == "http_error":
                response = "HTTP/1.1 500 Internal Server Error\r\n\r\n"
            elif scenario == "invalid_health":
                response = (
                    'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{"status": "unknown"}'
                )
            elif scenario == "loading_responses":
                response = (
                    'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{"status": "loading"}'
                )
            else:
                response = (
                    'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{"status": "ok"}'
                )
        elif path == "/props":
            props = {"version": "fake-llama-server-1.0", "model": "fake-model", "n_ctx": 4096}
            response = (
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{json.dumps(props)}"
            )
        elif path == "/v1/models":
            models = {"object": "list", "data": [{"id": "fake-model", "object": "model"}]}
            response = (
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{json.dumps(models)}"
            )
        elif path == "/tokenize":
            if method == "POST":
                try:
                    data = json.loads(body)
                    content = data.get("content", "")
                    tokens = list(range(len(content) // 4 + 1))
                    response = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{json.dumps({'tokens': tokens})}"
                except Exception:
                    response = "HTTP/1.1 400 Bad Request\r\n\r\n"
            else:
                response = "HTTP/1.1 405 Method Not Allowed\r\n\r\n"
        elif path == "/completion":
            if scenario == "completion_error":
                response = "HTTP/1.1 500 Internal Server Error\r\n\r\n"
            elif scenario == "completion_malformed_json":
                response = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: not valid json\n\n"
            elif scenario == "completion_incomplete_stream":
                response = 'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {"content": "partial"}\n\n'
            elif scenario == "completion_early_eos":
                response = _build_sse_completion(5, include_timings=True)
            elif scenario == "completion_missing_timings":
                response = _build_sse_completion(100, include_timings=False)
            elif scenario == "completion_context_exceeded":
                response = 'HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\r\n{"error": "Context length exceeded"}'
            else:
                response = _build_sse_completion(100, include_timings=True)
        else:
            response = "HTTP/1.1 404 Not Found\r\n\r\n"

        writer.write(response.encode())
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    def _build_sse_completion(n_predict: int, include_timings: bool) -> str:
        prompt_tokens = 20
        prompt_ms = 100.0
        generated = n_predict
        generation_ms = 500.0

        events = []
        # Content events
        tokens_per_chunk = 10
        for i in range(0, generated, tokens_per_chunk):
            chunk = min(tokens_per_chunk, generated - i)
            events.append(f'data: {{"content": "{"x" * chunk}"}}\n\n')

        # Final event
        if include_timings:
            timings = {
                "prompt_n": prompt_tokens,
                "prompt_ms": prompt_ms,
                "prompt_per_second": prompt_tokens / (prompt_ms / 1000),
                "predicted_n": generated,
                "predicted_ms": generation_ms,
                "predicted_per_second": generated / (generation_ms / 1000),
            }
            events.append(
                f'data: {{"timings": {json.dumps(timings)}, "stop_reason": "length"}}\n\n'
            )
        else:
            events.append('data: {"stop_reason": "length"}\n\n')

        events.append("data: [DONE]\n\n")
        return "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n" + "".join(events)

    server = await asyncio.start_server(handle_request, host, port)
    actual_port = server.sockets[0].getsockname()[1]

    return server, actual_port


class FakeLlamaServerProcess:
    """Fake llama-server process for lifecycle testing."""

    def __init__(
        self,
        scenario: str = "immediate_ready",
        host: str = "127.0.0.1",
        port: int = 0,
        shutdown_behavior: str = "graceful",
        create_child: bool = False,
    ):
        self.scenario = scenario
        self.host = host
        self.port = port
        self.shutdown_behavior = shutdown_behavior
        self.create_child = create_child
        self.server: HTTPServer | None = None
        self.thread: Thread | None = None
        self.actual_port: int = 0
        self.process: subprocess.Popen | None = None
        self.child_process: subprocess.Popen | None = None

    def start(self) -> int:
        """Start the fake server and return the actual port."""
        self.server, self.thread, self.actual_port = run_fake_server(
            host=self.host,
            port=self.port,
            scenario=self.scenario,
        )
        return self.actual_port

    def stop(self) -> None:
        """Stop the fake server."""
        if self.server:
            self.server.shutdown()
        if self.thread:
            self.thread.join(timeout=2)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def create_fake_binary(scenario: str = "immediate_ready", port: int = 0) -> str:
    """Create a fake llama-server binary script for subprocess testing."""
    import tempfile

    script = f"""#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from tests.fixtures.fake_llama_server import run_fake_server
import signal

if __name__ == "__main__":
    server, thread, actual_port = run_fake_server(
        host="127.0.0.1",
        port={port},
        scenario="{scenario}",
    )
    print(f"PORT={{actual_port}}", flush=True)
    try:
        thread.join()
    except KeyboardInterrupt:
        server.shutdown()
"""

    with tempfile.NamedTemporaryFile(encoding="utf-8", mode="w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name

    pathlib.Path(script_path).chmod(0o755)
    return script_path


def create_fake_binary_script(scenario: str = "immediate_ready") -> str:
    """Create a fake llama-server binary that accepts command line arguments."""
    import tempfile

    help_text = """usage: llama-server [options]
options:
  -h, --help            show this help message and exit
  -m, --model PATH      model path
  --host HOST           host to bind to
  -h, --host HOST       host to bind to (short)
  --port PORT           port to bind to
  -p, --port PORT       port to bind to (short)
  -ngl, --gpu-layers N  number of GPU layers
  -cmoe, --cpu-moe      enable CPU MoE offloading
  -t, --threads N       number of threads
  -c, --ctx-size N      context size
  -b, --batch-size N    batch size
  -ub, --ubatch-size N  micro-batch size
  -fa, --flash-attn MODE flash attention mode
  -ctk, --cache-type-k TYPE K cache type
  -ctv, --cache-type-v TYPE V cache type
  -np, --parallel N     number of parallel sequences
  --moe-cache-mib N     MoE cache size in MiB
  --moe-cache-cpu-share F MoE cache CPU share
  --jinja               enable jinja template
"""

    # Self-contained fake server implementation
    server_code = """
import sys
import os
import time
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread
from urllib.parse import urlparse

# Global start time shared across all handler instances
_server_start_time = time.monotonic()

class FakeHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, scenario="immediate_ready", **kwargs):
        self.scenario = scenario
        self.ready_after = 2.0 if scenario == "delayed_ready" else 0.0
        self.never_ready = scenario == "never_ready"
        self.loading_responses = scenario == "loading_responses"
        self.invalid_health = scenario == "invalid_health"
        self.http_error = scenario == "http_error"
        super().__init__(*args, **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            self.handle_health()
        elif path == "/props":
            self.handle_props()
        elif path == "/v1/models":
            self.handle_models()
        elif path == "/tokenize":
            self.handle_tokenize_get()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"

        if path == "/completion":
            self.handle_completion(body)
        elif path == "/tokenize":
            self.handle_tokenize_post(body)
        else:
            self.send_response(404)
            self.end_headers()

    def handle_health(self):
        global _server_start_time
        elapsed = time.monotonic() - _server_start_time

        if self.never_ready:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "loading"}')
            return

        if self.http_error:
            self.send_response(500)
            self.end_headers()
            return

        if self.loading_responses:
            if elapsed < self.ready_after:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "loading"}')
                return

        if self.invalid_health:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "unknown"}')
            return

        if elapsed >= self.ready_after:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "loading"}')

    def handle_props(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        props = {"version": "fake-llama-server-1.0", "model": "fake-model", "n_ctx": 4096}
        self.wfile.write(json.dumps(props).encode())

    def handle_models(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        models = {"object": "list", "data": [{"id": "fake-model", "object": "model"}]}
        self.wfile.write(json.dumps(models).encode())

    def handle_tokenize_get(self):
        self.send_response(405)
        self.end_headers()

    def handle_tokenize_post(self, body):
        try:
            data = json.loads(body)
            content = data.get("content", "")
            tokens = list(range(len(content) // 4 + 1))
            response = {"tokens": tokens}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
        except Exception:
            self.send_response(400)
            self.end_headers()

    def handle_completion(self, body):
        try:
            request = json.loads(body)
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return

        stream = request.get("stream", True)
        n_predict = request.get("n_predict", 100)

        if self.scenario == "completion_error":
            self.send_response(500)
            self.end_headers()
            return

        if self.scenario == "completion_malformed_json":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: not valid json\\n\\n")
            return

        if self.scenario == "completion_incomplete_stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"content": "partial"}\\n\\n')
            return

        if self.scenario == "completion_early_eos":
            n_predict = min(n_predict, 5)

        if self.scenario == "completion_missing_timings":
            self._send_sse_completion(n_predict, include_timings=False)
            return

        if self.scenario == "completion_context_exceeded":
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error": "Context length exceeded"}')
            return

        self._send_sse_completion(n_predict, include_timings=True)

    def _send_sse_completion(self, n_predict: int, include_timings: bool = True) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        # Don't send Connection: keep-alive, let the server close the connection
        self.end_headers()

        prompt_tokens = 20
        prompt_ms = 100.0
        generated = 0
        generation_start = time.monotonic()
        tokens_per_chunk = 10

        while generated < n_predict:
            chunk_size = min(tokens_per_chunk, n_predict - generated)
            content = "x" * chunk_size

            event_data = {"content": content}
            self.wfile.write(f"data: {json.dumps(event_data)}\\n\\n".encode())
            self.wfile.flush()

            generated += chunk_size
            time.sleep(0.01)

        generation_ms = (time.monotonic() - generation_start) * 1000

        if include_timings:
            timings = {
                "prompt_n": prompt_tokens,
                "prompt_ms": prompt_ms,
                "prompt_per_second": prompt_tokens / (prompt_ms / 1000) if prompt_ms > 0 else 0,
                "predicted_n": generated,
                "predicted_ms": generation_ms,
                "predicted_per_second": generated / (generation_ms / 1000) if generation_ms > 0 else 0,
            }
            final_data = {"timings": timings, "stop_reason": "length"}
            self.wfile.write(f"data: {json.dumps(final_data)}\\n\\n".encode())
        else:
            final_data = {"stop_reason": "length"}
            self.wfile.write(f"data: {json.dumps(final_data)}\\n\\n".encode())

        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, format, *args):
        pass

def run_fake_server(host, port, scenario):
    global _server_start_time
    _server_start_time = time.monotonic()

    def handler(*args, **kwargs):
        return FakeHandler(*args, scenario=scenario, **kwargs)

    server = HTTPServer((host, port), handler)
    actual_port = server.server_address[1]

    def serve():
        server.serve_forever()

    thread = Thread(target=serve, daemon=True)
    thread.start()
    return server, thread, actual_port
"""

    script = f'''#!/usr/bin/env python3
import sys
import os
import argparse

# Self-contained server implementation
{server_code}

if __name__ == "__main__":
    # Handle --version for version collection
    if "--version" in sys.argv:
        print("fake-llama-server-1.0")
        sys.exit(0)

    # Handle --help for flag verification
    if "--help" in sys.argv or "-h" in sys.argv:
        print(\"\"\"{help_text}\"\"\")
        sys.exit(0)

    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("-ngl", "--gpu-layers", type=int, default=0)
    parser.add_argument("-cmoe", "--cpu-moe", action="store_true")
    parser.add_argument("-t", "--threads", type=int, default=4)
    parser.add_argument("-c", "--ctx-size", type=int, default=4096)
    parser.add_argument("-b", "--batch-size", type=int, default=512)
    parser.add_argument("-ub", "--ubatch-size", type=int, default=128)
    parser.add_argument("-fa", "--flash-attn", default="auto")
    parser.add_argument("-ctk", "--cache-type-k", default="f16")
    parser.add_argument("-ctv", "--cache-type-v", default="f16")
    parser.add_argument("-np", "--parallel", type=int, default=1)
    parser.add_argument("--moe-cache-mib", type=int, default=0)
    parser.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    parser.add_argument("--jinja", action="store_true")
    args, _ = parser.parse_known_args()

    # Create a fake model file if it doesn't exist (for testing)
    if not os.path.exists(args.model):
        os.makedirs(os.path.dirname(args.model), exist_ok=True)
        with open(args.model, 'w') as f:
            f.write('fake model')

    server, thread, actual_port = run_fake_server(
        host=args.host,
        port=args.port,
        scenario="{scenario}",
    )
    print(f"PORT={{actual_port}}", flush=True)
    try:
        thread.join()
    except KeyboardInterrupt:
        server.shutdown()
'''

    with tempfile.NamedTemporaryFile(encoding="utf-8", mode="w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name

    pathlib.Path(script_path).chmod(0o755)
    return script_path


# New scenarios for benchmark testing
BENCHMARK_SCENARIOS = {
    "completion_success": "immediate_ready",
    "completion_error": "completion_error",
    "completion_malformed_json": "completion_malformed_json",
    "completion_incomplete_stream": "completion_incomplete_stream",
    "completion_early_eos": "completion_early_eos",
    "completion_missing_timings": "completion_missing_timings",
    "completion_context_exceeded": "completion_context_exceeded",
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fake llama-server for testing")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--scenario", default="immediate_ready")
    args = parser.parse_args()

    server, thread, actual_port = run_fake_server(
        host=args.host,
        port=args.port,
        scenario=args.scenario,
    )
    print(f"PORT={actual_port}", flush=True)
    try:
        thread.join()
    except KeyboardInterrupt:
        server.shutdown()
