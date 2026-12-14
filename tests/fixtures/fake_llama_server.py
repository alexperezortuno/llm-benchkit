"""Fake llama-server for testing runtime lifecycle."""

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
        _method, path, _ = first_line.split(" ") if " " in first_line else ("", "", "")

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
            props = {"version": "fake-llama-server-1.0", "model": "fake-model"}
            response = (
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{json.dumps(props)}"
            )
        elif path == "/v1/models":
            models = {"object": "list", "data": [{"id": "fake-model", "object": "model"}]}
            response = (
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{json.dumps(models)}"
            )
        else:
            response = "HTTP/1.1 404 Not Found\r\n\r\n"

        writer.write(response.encode())
        await writer.drain()
        writer.close()
        await writer.wait_closed()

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
        props = {"version": "fake-llama-server-1.0", "model": "fake-model"}
        self.wfile.write(json.dumps(props).encode())

    def handle_models(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        models = {"object": "list", "data": [{"id": "fake-model", "object": "model"}]}
        self.wfile.write(json.dumps(models).encode())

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
