"""Supervise the co-located PaddleOCR-VL integration stack."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import FrameType
from typing import Protocol


class RuntimeConfigurationError(ValueError):
    """Raised when an integration-stack setting is invalid."""


class PollableProcess(Protocol):
    """Small process surface needed while waiting for a listening port."""

    def poll(self) -> int | None:
        """Return the process exit status, or ``None`` while it is running."""


def _read_positive_int(values: Mapping[str, str], name: str, default: int) -> int:
    raw_value = values.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise RuntimeConfigurationError(f"{name} must be an integer") from error
    if value <= 0:
        raise RuntimeConfigurationError(f"{name} must be greater than zero")
    return value


def _read_positive_float(values: Mapping[str, str], name: str, default: float) -> float:
    raw_value = values.get(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as error:
        raise RuntimeConfigurationError(f"{name} must be a number") from error
    if value <= 0:
        raise RuntimeConfigurationError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Paths, ports, and timeouts for the portable integration image."""

    vllm_executable: str = "/home/paddleocr/vllm-venv/bin/vllm"
    vllm_model_name: str = "PaddleOCR-VL-1.6-0.9B"
    vllm_model_dir: str = "/home/paddleocr/.paddlex/official_models/PaddleOCR-VL-1.6"
    vllm_gpu_memory_utilization: float = 0.6
    vllm_max_num_seqs: int = 16
    vllm_max_num_batched_tokens: int = 16384
    layout_executable: str = "/home/paddleocr/layout-venv/bin/paddlex"
    layout_device: str = "gpu:0"
    pipeline_config_path: str = "/home/paddleocr/config/pipeline_config_vllm.yaml"
    gateway_python: str = "/home/paddleocr/gateway-venv/bin/python"
    gateway_app: str = "paddle_litellm_ocr.api:app"
    vllm_host: str = "127.0.0.1"
    vllm_port: int = 8118
    layout_host: str = "127.0.0.1"
    layout_port: int = 8081
    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8080
    startup_timeout_seconds: float = 1800.0
    shutdown_grace_seconds: float = 15.0
    poll_interval_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not self.vllm_model_name.strip():
            raise RuntimeConfigurationError(
                "PADDLE_STACK_VLLM_MODEL_NAME must not be empty"
            )
        if not self.vllm_model_dir.strip():
            raise RuntimeConfigurationError(
                "PADDLE_STACK_VLLM_MODEL_DIR must not be empty"
            )
        if not 0 < self.vllm_gpu_memory_utilization <= 1:
            raise RuntimeConfigurationError(
                "PADDLE_STACK_VLLM_GPU_MEMORY_UTILIZATION must be greater than "
                "zero and at most one"
            )

    @classmethod
    def from_env(cls, values: Mapping[str, str] | None = None) -> RuntimeConfig:
        environment = os.environ if values is None else values
        defaults = cls()
        return cls(
            vllm_executable=environment.get(
                "PADDLE_STACK_VLLM_EXECUTABLE", defaults.vllm_executable
            ),
            vllm_model_name=environment.get(
                "PADDLE_STACK_VLLM_MODEL_NAME", defaults.vllm_model_name
            ),
            vllm_model_dir=environment.get(
                "PADDLE_STACK_VLLM_MODEL_DIR", defaults.vllm_model_dir
            ),
            vllm_gpu_memory_utilization=_read_positive_float(
                environment,
                "PADDLE_STACK_VLLM_GPU_MEMORY_UTILIZATION",
                defaults.vllm_gpu_memory_utilization,
            ),
            vllm_max_num_seqs=_read_positive_int(
                environment,
                "PADDLE_STACK_VLLM_MAX_NUM_SEQS",
                defaults.vllm_max_num_seqs,
            ),
            vllm_max_num_batched_tokens=_read_positive_int(
                environment,
                "PADDLE_STACK_VLLM_MAX_NUM_BATCHED_TOKENS",
                defaults.vllm_max_num_batched_tokens,
            ),
            layout_executable=environment.get(
                "PADDLE_STACK_LAYOUT_EXECUTABLE", defaults.layout_executable
            ),
            layout_device=environment.get(
                "PADDLE_STACK_LAYOUT_DEVICE", defaults.layout_device
            ),
            pipeline_config_path=environment.get(
                "PADDLE_STACK_PIPELINE_CONFIG", defaults.pipeline_config_path
            ),
            gateway_python=environment.get(
                "PADDLE_STACK_GATEWAY_PYTHON", defaults.gateway_python
            ),
            gateway_app=environment.get(
                "PADDLE_STACK_GATEWAY_APP", defaults.gateway_app
            ),
            vllm_host=environment.get("PADDLE_STACK_VLLM_HOST", defaults.vllm_host),
            vllm_port=_read_positive_int(
                environment, "PADDLE_STACK_VLLM_PORT", defaults.vllm_port
            ),
            layout_host=environment.get(
                "PADDLE_STACK_LAYOUT_HOST", defaults.layout_host
            ),
            layout_port=_read_positive_int(
                environment, "PADDLE_STACK_LAYOUT_PORT", defaults.layout_port
            ),
            gateway_host=environment.get(
                "PADDLE_STACK_GATEWAY_HOST", defaults.gateway_host
            ),
            gateway_port=_read_positive_int(
                environment, "PADDLE_STACK_GATEWAY_PORT", defaults.gateway_port
            ),
            startup_timeout_seconds=_read_positive_float(
                environment,
                "PADDLE_STACK_STARTUP_TIMEOUT_SECONDS",
                defaults.startup_timeout_seconds,
            ),
            shutdown_grace_seconds=_read_positive_float(
                environment,
                "PADDLE_STACK_SHUTDOWN_GRACE_SECONDS",
                defaults.shutdown_grace_seconds,
            ),
            poll_interval_seconds=_read_positive_float(
                environment,
                "PADDLE_STACK_POLL_INTERVAL_SECONDS",
                defaults.poll_interval_seconds,
            ),
        )


def vllm_command(config: RuntimeConfig) -> tuple[str, ...]:
    """Build the native vLLM server command."""

    return (
        config.vllm_executable,
        "serve",
        config.vllm_model_dir,
        "--served-model-name",
        config.vllm_model_name,
        "--host",
        config.vllm_host,
        "--port",
        str(config.vllm_port),
        "--gpu-memory-utilization",
        str(config.vllm_gpu_memory_utilization),
        "--max-num-seqs",
        str(config.vllm_max_num_seqs),
        "--max-num-batched-tokens",
        str(config.vllm_max_num_batched_tokens),
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--mm-processor-cache-gb",
        "0",
    )


def layout_command(config: RuntimeConfig) -> tuple[str, ...]:
    """Build the full Paddle layout-pipeline service command."""

    return (
        config.layout_executable,
        "--serve",
        "--pipeline",
        config.pipeline_config_path,
        "--device",
        config.layout_device,
        "--host",
        config.layout_host,
        "--port",
        str(config.layout_port),
    )


def gateway_command(config: RuntimeConfig) -> tuple[str, ...]:
    """Build the externally exposed LiteLLM compatibility command."""

    return (
        config.gateway_python,
        "-m",
        "uvicorn",
        config.gateway_app,
        "--host",
        config.gateway_host,
        "--port",
        str(config.gateway_port),
    )


def gateway_environment(
    config: RuntimeConfig, values: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return gateway variables pointing at the co-located Paddle service."""

    environment = dict(os.environ if values is None else values)
    environment["PADDLE_LAYOUT_PARSING_URL"] = (
        f"http://{config.layout_host}:{config.layout_port}/layout-parsing"
    )
    environment.setdefault("PADDLE_USE_DOC_ORIENTATION_CLASSIFY", "true")
    environment.setdefault("PADDLE_USE_DOC_UNWARPING", "false")
    environment.setdefault("PADDLE_USE_LAYOUT_DETECTION", "true")
    return environment


def wait_for_tcp(
    name: str,
    host: str,
    port: int,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
    process: PollableProcess,
) -> None:
    """Wait for a child to listen, failing early if that child exits."""

    deadline = time.monotonic() + timeout_seconds
    last_error: OSError | None = None
    while True:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(
                f"{name} exited with status {return_code} before port {port} opened"
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            detail = f": {last_error}" if last_error is not None else ""
            raise TimeoutError(
                f"{name} did not listen on {host}:{port} within "
                f"{timeout_seconds:g} seconds{detail}"
            )

        try:
            with socket.create_connection((host, port), timeout=min(2.0, remaining)):
                return
        except OSError as error:
            last_error = error
            time.sleep(min(poll_interval_seconds, remaining))


@dataclass(slots=True)
class ManagedProcess:
    name: str
    process: subprocess.Popen[bytes]


def _start_process(
    name: str,
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
) -> ManagedProcess:
    print(f"[paddle-stack] starting {name}: {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        env=None if environment is None else dict(environment),
        start_new_session=True,
    )
    return ManagedProcess(name=name, process=process)


def _stop_process(managed: ManagedProcess, grace_seconds: float) -> None:
    process = managed.process
    if process.poll() is not None:
        return

    print(f"[paddle-stack] stopping {managed.name}", flush=True)
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace_seconds)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        print(f"[paddle-stack] killing {managed.name}", flush=True)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait()


def run(config: RuntimeConfig) -> int:
    """Start services in dependency order and monitor them until shutdown."""

    processes: list[ManagedProcess] = []
    stop_requested = threading.Event()

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        stop_requested.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    try:
        vllm = _start_process("vLLM", vllm_command(config))
        processes.append(vllm)
        wait_for_tcp(
            vllm.name,
            config.vllm_host,
            config.vllm_port,
            timeout_seconds=config.startup_timeout_seconds,
            poll_interval_seconds=config.poll_interval_seconds,
            process=vllm.process,
        )

        layout = _start_process("Paddle layout service", layout_command(config))
        processes.append(layout)
        wait_for_tcp(
            layout.name,
            config.layout_host,
            config.layout_port,
            timeout_seconds=config.startup_timeout_seconds,
            poll_interval_seconds=config.poll_interval_seconds,
            process=layout.process,
        )

        gateway = _start_process(
            "OCR gateway",
            gateway_command(config),
            environment=gateway_environment(config),
        )
        processes.append(gateway)
        wait_for_tcp(
            gateway.name,
            "127.0.0.1",
            config.gateway_port,
            timeout_seconds=config.startup_timeout_seconds,
            poll_interval_seconds=config.poll_interval_seconds,
            process=gateway.process,
        )
        print("[paddle-stack] all services are ready", flush=True)

        while not stop_requested.wait(config.poll_interval_seconds):
            for managed in processes:
                return_code = managed.process.poll()
                if return_code is not None:
                    raise RuntimeError(
                        f"{managed.name} exited unexpectedly with status {return_code}"
                    )
        return 0
    except (OSError, RuntimeError, TimeoutError) as error:
        print(f"[paddle-stack] startup/runtime failure: {error}", file=sys.stderr)
        return 1
    finally:
        for managed in reversed(processes):
            _stop_process(managed, config.shutdown_grace_seconds)


def main() -> None:
    try:
        config = RuntimeConfig.from_env()
    except RuntimeConfigurationError as error:
        print(f"[paddle-stack] configuration failure: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    raise SystemExit(run(config))


if __name__ == "__main__":
    main()
