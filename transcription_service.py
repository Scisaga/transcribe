import asyncio
import base64
import binascii
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from cohere_engine import (
    LANGUAGES,
    MODEL_COMMIT,
    MODEL_NAME,
    CohereEngine,
    language_code,
)
from transcript import format_result, glossary

VERSION = "2.0.0"
MODEL_ID = os.getenv("MODEL_ID", MODEL_NAME)
MODEL_REVISION = os.getenv("MODEL_REVISION", MODEL_COMMIT if MODEL_ID == MODEL_NAME else None)
DEVICE_MAP = os.getenv("DEVICE_MAP", "cuda:0")
DTYPE = os.getenv("DTYPE", "float32" if DEVICE_MAP == "cpu" else "float16")
MAX_BATCH = max(1, int(os.getenv("MAX_BATCH", "8")))
MAX_CONCURRENT_TRANSCRIBE = int(os.getenv("MAX_CONCURRENT_TRANSCRIBE", "1"))
MAX_BACKEND_IN_FLIGHT_PER_REPLICA = max(1, int(os.getenv("MAX_BACKEND_IN_FLIGHT_PER_REPLICA", "2")))
MAX_BACKEND_QUEUE_REQUESTS = max(0, int(os.getenv("MAX_BACKEND_QUEUE_REQUESTS", "8")))
BACKEND_QUEUE_TIMEOUT_SECONDS = max(0.0, float(os.getenv("BACKEND_QUEUE_TIMEOUT_SECONDS", "30")))
BACKEND_QUEUE_POLL_INTERVAL_SECONDS = max(
    0.05,
    float(os.getenv("BACKEND_QUEUE_POLL_INTERVAL_SECONDS", "0.25")),
)
DEFAULT_FINANCE_PROMPT_PATH = os.getenv(
    "DEFAULT_FINANCE_PROMPT_PATH",
    os.path.join(os.path.dirname(__file__), "prompts", "finance_terms.txt"),
)
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
NORMALIZE_ZH_NUMBERS = os.getenv("NORMALIZE_ZH_NUMBERS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
MCP_MAX_INPUT_BYTES = int(os.getenv("MCP_MAX_INPUT_BYTES", str(32 * 1024 * 1024)))
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("BACKEND_PORT") or os.getenv("ASR_BACKEND_PORT", "8001"))
BACKEND_START_TIMEOUT = int(os.getenv("BACKEND_START_TIMEOUT", "600"))
BACKEND_HTTP_TIMEOUT = float(os.getenv("BACKEND_HTTP_TIMEOUT", "3600"))
BACKEND_POLL_INTERVAL = float(os.getenv("BACKEND_POLL_INTERVAL", "1.0"))
AUTO_BACKEND_REPLICAS_ENV = "AUTO_BACKEND_REPLICAS"
BACKEND_REPLICA_COUNT_ENV = "BACKEND_REPLICA_COUNT"
ASR_BACKEND_WORKER_ENV = "ASR_BACKEND_WORKER"
MANAGE_BACKEND_PROCESS_ENV = "MANAGE_BACKEND_PROCESS"

_model = None
_current_model_id = MODEL_ID
_current_model_revision = MODEL_REVISION
_model_load_lock = threading.Lock()
_model_state_lock = threading.RLock()
_model_loading = False
_model_load_started_at: Optional[float] = None
_model_last_error = ""
_transcribe_sem = asyncio.Semaphore(max(1, MAX_CONCURRENT_TRANSCRIBE))
_backend_lock = threading.RLock()
_backend_replicas: list["BackendReplica"] = []
_backend_router_index = 0
_backend_queue_waiters = 0
_backend_started_at: Optional[float] = None
_backend_ready = False
_backend_last_error = ""

_SAFE_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,15}$")
_MIME_SUFFIX_OVERRIDES = {
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/webm": ".webm",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
}

_SUPPORTED_RESPONSE_FORMATS = {"json", "verbose_json", "text", "srt", "vtt"}
_SUPPORTED_TIMESTAMP_GRANULARITIES = {"sentence", "segment", "word"}
_SENTENCE_TIMESTAMP_ALIASES = {"sentence", "segment"}


@dataclass(frozen=True)
class TranscriptionRequestOptions:
    response_format: str = "json"
    timestamp_granularities: tuple[str, ...] = ()
    transcript_mode: str = "verbatim"
    transcript: Optional[str] = None

    @property
    def return_sentence_timestamps(self) -> bool:
        return "sentence" in self.timestamp_granularities


def _load_prompt_terms(path: str) -> tuple[str, ...]:
    terms: list[str] = []
    seen: set[str] = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                term = line.strip()
                if not term or term.startswith("#"):
                    continue
                if term in seen:
                    continue
                seen.add(term)
                terms.append(term)
    except FileNotFoundError:
        return ()
    return tuple(terms)


DEFAULT_TERMS = _load_prompt_terms(DEFAULT_FINANCE_PROMPT_PATH)


class InputValidationError(ValueError):
    pass


class InputTooLargeError(InputValidationError):
    def __init__(self, size: int, max_bytes: int):
        self.size = size
        self.max_bytes = max_bytes
        super().__init__(
            "audio_base64 decoded payload is too large "
            f"({size} bytes > {max_bytes} bytes). "
            "For large audio/video files, use POST /v1/audio/transcriptions instead."
        )


class CudaOOMTranscriptionError(RuntimeError):
    def __init__(self, detail: dict):
        self.detail = detail
        super().__init__(detail.get("message", "CUDA out of memory"))


class BackendUnavailableError(RuntimeError):
    pass


class BackendTranscriptionError(RuntimeError):
    pass


@dataclass
class BackendReplica:
    replica_index: int
    port: int
    base_url: str
    device_identifier: Optional[str] = None
    process: Optional[subprocess.Popen[Any]] = None
    started_at: Optional[float] = None
    ready: bool = False
    in_flight: int = 0
    request_count: int = 0
    last_error: str = ""
    health: Optional[dict[str, Any]] = None


def _flatten_option_values(values: Optional[str | Sequence[str]]) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw_values = [values]
    else:
        raw_values = [str(value) for value in values if value is not None]

    flattened: list[str] = []
    for raw_value in raw_values:
        flattened.extend(part.strip() for part in str(raw_value).split(","))
    return [value for value in flattened if value]


def normalize_transcription_options(
    response_format: Optional[str] = None,
    timestamp_granularities: Optional[str | Sequence[str]] = None,
    transcript_mode: str = "verbatim",
    transcript: Optional[str] = None,
) -> TranscriptionRequestOptions:
    if transcript_mode not in ("clean", "verbatim"):
        raise InputValidationError("transcript_mode must be verbatim or clean")
    if transcript is not None and not transcript.strip():
        raise InputValidationError("Provide the complete transcript to align")
    normalized_format = (response_format or "json").strip().lower()
    if normalized_format not in _SUPPORTED_RESPONSE_FORMATS:
        allowed = ", ".join(sorted(_SUPPORTED_RESPONSE_FORMATS))
        raise InputValidationError(f"response_format must be one of: {allowed}. Got {response_format!r}.")

    raw_granularities = _flatten_option_values(timestamp_granularities)
    granularities: list[str] = []
    for raw_value in raw_granularities:
        normalized = raw_value.strip().lower()
        if not normalized:
            continue
        if normalized not in _SUPPORTED_TIMESTAMP_GRANULARITIES:
            allowed = ", ".join(sorted(_SUPPORTED_TIMESTAMP_GRANULARITIES))
            raise InputValidationError(
                f"timestamp_granularities only supports: {allowed}. Got {raw_value!r}."
            )
        if normalized in _SENTENCE_TIMESTAMP_ALIASES:
            normalized = "sentence"
        if normalized not in granularities:
            granularities.append(normalized)

    if normalized_format in ("srt", "vtt"):
        if "word" in granularities:
            raise InputValidationError("Use verbose_json to request word timings")
        granularities = ["sentence"]
    if transcript is not None and not granularities:
        granularities = ["sentence", "word"]
    if granularities and normalized_format not in ("verbose_json", "srt", "vtt"):
        raise InputValidationError("timestamp_granularities requires response_format=verbose_json.")

    return TranscriptionRequestOptions(
        response_format=normalized_format,
        timestamp_granularities=tuple(granularities),
        transcript_mode=transcript_mode,
        transcript=transcript,
    )


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


def _is_backend_worker() -> bool:
    return _env_flag(ASR_BACKEND_WORKER_ENV, "0")


def _apply_proxy_env(target_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = target_env if target_env is not None else os.environ
    http_proxy = (env.get("HTTP_PROXY") or os.getenv("HTTP_PROXY") or "").strip()
    https_proxy = (env.get("HTTPS_PROXY") or os.getenv("HTTPS_PROXY") or "").strip()
    no_proxy = (env.get("NO_PROXY") or os.getenv("NO_PROXY") or "").strip()

    if http_proxy:
        env["HTTP_PROXY"] = http_proxy
        env["http_proxy"] = http_proxy
        if not https_proxy:
            https_proxy = http_proxy
        env["HTTPS_PROXY"] = https_proxy
        env["https_proxy"] = https_proxy

    env["NO_PROXY"] = no_proxy or "localhost,127.0.0.1"
    env["no_proxy"] = env["NO_PROXY"]
    return env


def _is_cuda_device_map(device_map: str) -> bool:
    normalized = (device_map or "").strip().lower()
    return normalized == "cuda" or normalized.startswith("cuda:")


def _backend_replica_count_override() -> Optional[int]:
    raw_value = os.getenv(BACKEND_REPLICA_COUNT_ENV, "").strip()
    if not raw_value:
        return None
    try:
        count = int(raw_value)
    except ValueError as exc:
        raise BackendUnavailableError(
            f"Invalid {BACKEND_REPLICA_COUNT_ENV}: expected positive integer, got {raw_value!r}."
        ) from exc
    if count < 1:
        raise BackendUnavailableError(
            f"Invalid {BACKEND_REPLICA_COUNT_ENV}: expected positive integer, got {raw_value!r}."
        )
    return count


def _detect_visible_gpu_identifiers() -> list[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env=_apply_proxy_env(dict(os.environ)),
        )
        if result.returncode == 0:
            gpu_count = sum(1 for line in result.stdout.splitlines() if line.strip().startswith("GPU "))
            if gpu_count > 0:
                return [str(index) for index in range(gpu_count)]
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass

    for env_name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        raw_value = os.getenv(env_name, "").strip()
        if not raw_value:
            continue
        lowered = raw_value.lower()
        if lowered in ("none", "void"):
            return []
        if lowered == "all":
            continue
        identifiers = [token.strip() for token in raw_value.split(",") if token.strip()]
        if identifiers:
            if any(identifier.startswith("GPU-") for identifier in identifiers):
                return [str(index) for index in range(len(identifiers))]
            return identifiers
    return []


def should_manage_backend_process() -> bool:
    if _is_backend_worker():
        return False

    raw_value = os.getenv(MANAGE_BACKEND_PROCESS_ENV, "").strip().lower()
    if raw_value:
        return raw_value not in ("0", "false", "no", "off")

    replica_override = _backend_replica_count_override()
    if replica_override is not None:
        return replica_override > 1
    if not _env_flag(AUTO_BACKEND_REPLICAS_ENV, "1"):
        return False

    return len(_detect_visible_gpu_identifiers()) > 1


def _desired_backend_device_identifiers() -> list[Optional[str]]:
    if not should_manage_backend_process():
        return []

    identifiers = _detect_visible_gpu_identifiers()
    replica_override = _backend_replica_count_override()
    if replica_override is not None:
        if identifiers and replica_override > len(identifiers):
            raise BackendUnavailableError(
                f"{BACKEND_REPLICA_COUNT_ENV}={replica_override} exceeds visible GPU count ({len(identifiers)})."
            )
        if identifiers:
            return identifiers[:replica_override]
        return [str(index) for index in range(replica_override)]

    if len(identifiers) <= 1:
        if os.getenv(MANAGE_BACKEND_PROCESS_ENV, "").strip().lower() not in ("", "0", "false", "no", "off"):
            return identifiers or [None]
        return []
    return identifiers


def _build_backend_replicas_layout() -> list[BackendReplica]:
    return [
        BackendReplica(
            replica_index=index,
            port=BACKEND_PORT + index,
            base_url=f"http://{BACKEND_HOST}:{BACKEND_PORT + index}",
            device_identifier=device_identifier,
        )
        for index, device_identifier in enumerate(_desired_backend_device_identifiers())
    ]


def _same_replica_layout(current: list[BackendReplica], desired: list[BackendReplica]) -> bool:
    if len(current) != len(desired):
        return False
    for current_replica, desired_replica in zip(current, desired):
        if current_replica.port != desired_replica.port:
            return False
        if current_replica.device_identifier != desired_replica.device_identifier:
            return False
    return True


def _replica_alive(replica: BackendReplica) -> bool:
    return replica.process is not None and replica.process.poll() is None


def _refresh_backend_summary_locked() -> None:
    global _backend_ready, _backend_last_error, _backend_started_at

    ready_replicas = [replica for replica in _backend_replicas if replica.ready]
    _backend_ready = bool(ready_replicas)
    _backend_last_error = (
        ""
        if ready_replicas
        else next(
            (replica.last_error for replica in _backend_replicas if replica.last_error),
            _backend_last_error,
        )
    )
    started_at_values = [
        replica.started_at for replica in _backend_replicas if replica.started_at is not None
    ]
    _backend_started_at = min(started_at_values) if started_at_values else None


def _ensure_backend_layout_locked() -> None:
    global _backend_replicas, _backend_router_index

    desired_layout = _build_backend_replicas_layout()
    if _same_replica_layout(_backend_replicas, desired_layout):
        return

    _backend_replicas = desired_layout
    _backend_router_index = 0
    _refresh_backend_summary_locked()


def _build_backend_env(replica: BackendReplica) -> dict[str, str]:
    env = _apply_proxy_env(dict(os.environ))
    env[ASR_BACKEND_WORKER_ENV] = "1"
    env["HOST"] = BACKEND_HOST
    env["PORT"] = str(replica.port)
    env["PRELOAD_MODEL"] = "1"
    env["HF_HOME"] = os.getenv("HF_HOME", "/models")
    if replica.device_identifier is not None:
        env["CUDA_VISIBLE_DEVICES"] = replica.device_identifier
        if _is_cuda_device_map(env.get("DEVICE_MAP", DEVICE_MAP)):
            # A worker sees exactly one GPU, so its local CUDA index is always 0.
            env["DEVICE_MAP"] = "cuda:0"
    return env


def _start_backend_process_locked() -> None:
    global _backend_last_error

    if not should_manage_backend_process():
        return

    _ensure_backend_layout_locked()
    if not _backend_replicas:
        _backend_last_error = "No ASR backend replicas are configured."
        raise BackendUnavailableError(_backend_last_error)

    server_path = os.path.join(os.path.dirname(__file__), "server.py")
    for replica in _backend_replicas:
        if _replica_alive(replica):
            continue

        command = [sys.executable, "-u", server_path]
        try:
            replica.process = subprocess.Popen(
                command,
                cwd=os.path.dirname(__file__) or None,
                env=_build_backend_env(replica),
                stdin=subprocess.DEVNULL,
                stdout=None,
                stderr=None,
                start_new_session=True,
            )
        except OSError as exc:
            replica.process = None
            replica.ready = False
            replica.last_error = f"Failed to start ASR backend replica {replica.replica_index}: {exc}"
            _backend_last_error = replica.last_error
            raise BackendUnavailableError(_backend_last_error) from exc

        replica.started_at = time.time()
        replica.ready = False
        replica.last_error = ""
        replica.health = None

    _backend_last_error = ""
    _refresh_backend_summary_locked()


def _stop_backend_process_locked() -> None:
    for replica in _backend_replicas:
        proc = replica.process
        replica.process = None
        replica.ready = False
        replica.health = None

        if proc is None or proc.poll() is not None:
            continue

        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)

    _refresh_backend_summary_locked()


def _probe_single_backend_health(base_url: str) -> tuple[bool, Optional[dict[str, Any]], str]:
    import httpx

    try:
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(3.0, connect=1.0)) as client:
            response = client.get(f"{base_url.rstrip('/')}/health")
    except httpx.HTTPError as exc:
        return False, None, str(exc)

    if response.status_code >= 400:
        return False, None, f"/health returned HTTP {response.status_code} on {base_url}"

    try:
        payload = response.json()
    except ValueError:
        return False, None, "Backend returned non-JSON health payload."

    if payload.get("model_loaded") is False:
        return False, payload, "ASR backend model is not loaded yet."
    return True, payload, ""


def _probe_backend_health() -> tuple[bool, Optional[dict[str, Any]], str]:
    global _backend_ready, _backend_last_error

    with _backend_lock:
        _ensure_backend_layout_locked()
        replicas = list(_backend_replicas)

    if not replicas:
        _backend_ready = False
        return False, None, "No ASR backend replicas are configured."

    any_healthy = False
    first_payload: Optional[dict[str, Any]] = None
    first_error = ""

    for replica in replicas:
        healthy, payload, message = _probe_single_backend_health(replica.base_url)
        replica.ready = healthy
        replica.health = payload if healthy else None
        if healthy:
            replica.last_error = ""
            if first_payload is None:
                first_payload = payload
            any_healthy = True
        elif message:
            replica.last_error = message
            if not first_error:
                first_error = message

    with _backend_lock:
        _refresh_backend_summary_locked()

    if any_healthy:
        _backend_ready = True
        _backend_last_error = ""
        return True, first_payload, ""

    _backend_ready = False
    if first_error:
        _backend_last_error = first_error
    return False, first_payload, first_error or "All ASR backend health checks failed."


async def wait_for_backend_ready(timeout_s: Optional[float] = None) -> None:
    global _backend_ready, _backend_last_error

    deadline = time.monotonic() + float(timeout_s or BACKEND_START_TIMEOUT)
    while time.monotonic() < deadline:
        with _backend_lock:
            replicas = list(_backend_replicas)

        alive_replicas = [replica for replica in replicas if _replica_alive(replica)]
        if not alive_replicas:
            exited_replica = next(
                (
                    replica
                    for replica in replicas
                    if replica.process is not None and replica.process.poll() is not None
                ),
                None,
            )
            if exited_replica is not None and exited_replica.process is not None:
                _backend_last_error = (
                    f"ASR backend replica {exited_replica.replica_index} exited "
                    f"with code {exited_replica.process.returncode}."
                )
            else:
                _backend_last_error = "ASR backend process is not running."
            _backend_ready = False
            raise BackendUnavailableError(_backend_last_error)

        healthy, _, message = await asyncio.to_thread(_probe_backend_health)
        if healthy:
            _backend_ready = True
            _backend_last_error = ""
            return

        if message:
            _backend_last_error = message
        await asyncio.sleep(BACKEND_POLL_INTERVAL)

    _backend_ready = False
    _backend_last_error = (
        f"Timed out after {int(timeout_s or BACKEND_START_TIMEOUT)}s waiting for ASR backends."
    )
    raise BackendUnavailableError(_backend_last_error)


async def ensure_backend_started(wait_ready: bool = True, timeout_s: Optional[float] = None) -> None:
    with _backend_lock:
        _start_backend_process_locked()
    if wait_ready:
        await wait_for_backend_ready(timeout_s=timeout_s)


async def maybe_preload_backend() -> None:
    if not should_manage_backend_process():
        return
    try:
        await ensure_backend_started(wait_ready=True)
    except Exception as exc:
        global _backend_ready, _backend_last_error
        _backend_ready = False
        _backend_last_error = str(exc)


async def maybe_preload_runtime() -> None:
    if should_manage_backend_process():
        await maybe_preload_backend()
        return

    try:
        await asyncio.to_thread(load_model, _current_model_id, _current_model_revision)
    except Exception:
        pass


async def shutdown_backend() -> None:
    with _backend_lock:
        _stop_backend_process_locked()


def _get_torch():
    import torch

    return torch


def _torch_dtype(dtype_str: str):
    torch = _get_torch()
    s = (dtype_str or "").lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16"):
        return torch.float16
    if s not in ("fp32", "float32"):
        raise ValueError("Unknown dtype")
    return torch.float32


def load_model(model_id: str, revision: Optional[str] = None, *, force: bool = False):
    global _model, _current_model_id, _current_model_revision
    global _model_loading, _model_load_started_at, _model_last_error

    with _model_load_lock:
        with _model_state_lock:
            if (
                not force
                and _model is not None
                and _current_model_id == model_id
                and _current_model_revision == revision
            ):
                return
            _model_loading = True
            _model_load_started_at = time.time()
            _model_last_error = ""

        try:
            loaded_model = CohereEngine(model_id, revision, DEVICE_MAP, _torch_dtype(DTYPE), MAX_BATCH)
            with _model_state_lock:
                _model = loaded_model
                _current_model_id = model_id
                _current_model_revision = revision
                _model_last_error = ""
        except Exception as exc:
            with _model_state_lock:
                _model_last_error = str(exc)
            raise
        finally:
            with _model_state_lock:
                _model_loading = False


def ensure_model():
    with _model_state_lock:
        missing_model = _model is None
    if missing_model:
        load_model(_current_model_id, _current_model_revision)


def _clear_cuda_cache() -> None:
    try:
        torch = _get_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _is_cuda_oom_error(exc: Exception) -> bool:
    try:
        torch = _get_torch()
        oom_error = getattr(torch.cuda, "OutOfMemoryError", None)
        return oom_error is not None and isinstance(exc, oom_error)
    except Exception:
        return False


def _cuda_oom_detail(exc: Exception) -> dict:
    return {
        "error": "cuda_oom",
        "message": "CUDA 显存不足：当前模型/输入在推理时超出 GPU 可用显存。",
        "tips": [
            "将 MAX_BATCH 调小（建议 1）",
            "超长音频/视频建议先截短或分段再转写",
            "可尝试设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True（缓解显存碎片/保留块）",
        ],
        "exception": str(exc),
    }


def _write_temp_input(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


def guess_audio_suffix(filename: Optional[str] = None, mime_type: Optional[str] = None) -> str:
    if filename:
        ext = os.path.splitext(os.path.basename(filename))[1].lower()
        if _SAFE_SUFFIX_RE.match(ext):
            return ext

    if mime_type:
        normalized = mime_type.split(";", 1)[0].strip().lower()
        if normalized in _MIME_SUFFIX_OVERRIDES:
            return _MIME_SUFFIX_OVERRIDES[normalized]
        guessed = mimetypes.guess_extension(normalized, strict=False)
        if guessed and _SAFE_SUFFIX_RE.match(guessed):
            return guessed

    return ".bin"


def decode_audio_base64(audio_base64: str, max_bytes: int = MCP_MAX_INPUT_BYTES) -> bytes:
    if not audio_base64 or not audio_base64.strip():
        raise InputValidationError("audio_base64 is required")

    payload = audio_base64.strip()
    if payload.startswith("data:"):
        parts = payload.split(",", 1)
        if len(parts) != 2:
            raise InputValidationError("audio_base64 data URL is missing a payload separator")
        payload = parts[1]

    payload = "".join(payload.split())
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputValidationError(
            "audio_base64 must be valid base64 or a data URL containing base64 data"
        ) from exc

    if not decoded:
        raise InputValidationError("audio_base64 decoded to an empty payload")
    if len(decoded) > max_bytes:
        raise InputTooLargeError(len(decoded), max_bytes)
    return decoded


def _backend_candidate_pool_locked() -> list[BackendReplica]:
    if not _backend_replicas:
        return []

    ready_replicas = [replica for replica in _backend_replicas if replica.ready]
    return (
        ready_replicas
        or [replica for replica in _backend_replicas if _replica_alive(replica)]
        or list(_backend_replicas)
    )


def _reserve_backend_replica_locked(excluded_replica_ids: set[int]) -> Optional[BackendReplica]:
    global _backend_router_index

    pool = _backend_candidate_pool_locked()
    candidates = [
        replica
        for replica in pool
        if id(replica) not in excluded_replica_ids and replica.in_flight < MAX_BACKEND_IN_FLIGHT_PER_REPLICA
    ]
    if not candidates:
        return None

    positions = {id(replica): index for index, replica in enumerate(pool)}
    selected = min(
        candidates,
        key=lambda replica: (
            replica.in_flight,
            (positions[id(replica)] - _backend_router_index) % len(pool),
        ),
    )
    _backend_router_index = (positions[id(selected)] + 1) % len(pool)
    selected.in_flight += 1
    selected.request_count += 1
    return selected


def _release_backend_replica_locked(
    replica: BackendReplica,
    *,
    ready: Optional[bool] = None,
    last_error: str = "",
) -> None:
    replica.in_flight = max(0, replica.in_flight - 1)
    if ready is not None:
        replica.ready = ready
    replica.last_error = last_error


def _can_wait_for_backend_capacity_locked(excluded_replica_ids: set[int]) -> bool:
    pool = _backend_candidate_pool_locked()
    return any(
        id(replica) not in excluded_replica_ids and (replica.ready or _replica_alive(replica))
        for replica in pool
    )


def _backend_busy_error_message_locked() -> str:
    return (
        "All ASR backend replicas are busy "
        f"(max in-flight per replica: {MAX_BACKEND_IN_FLIGHT_PER_REPLICA}, "
        f"queue waiters: {_backend_queue_waiters}/{MAX_BACKEND_QUEUE_REQUESTS}, "
        f"queue timeout: {BACKEND_QUEUE_TIMEOUT_SECONDS:g}s)."
    )


def _backend_busy_error_message() -> str:
    with _backend_lock:
        return _backend_busy_error_message_locked()


async def _reserve_backend_replica_with_wait(
    excluded_replica_ids: set[int],
) -> Optional[BackendReplica]:
    global _backend_queue_waiters

    queued = False
    deadline = time.monotonic() + BACKEND_QUEUE_TIMEOUT_SECONDS
    try:
        while True:
            with _backend_lock:
                replica = _reserve_backend_replica_locked(excluded_replica_ids)
                if replica is not None:
                    return replica

                can_wait = (
                    BACKEND_QUEUE_TIMEOUT_SECONDS > 0
                    and MAX_BACKEND_QUEUE_REQUESTS > 0
                    and _can_wait_for_backend_capacity_locked(excluded_replica_ids)
                )
                if not can_wait:
                    return None

                if not queued:
                    if _backend_queue_waiters >= MAX_BACKEND_QUEUE_REQUESTS:
                        return None
                    _backend_queue_waiters += 1
                    queued = True

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(BACKEND_QUEUE_POLL_INTERVAL_SECONDS, remaining))
    finally:
        if queued:
            with _backend_lock:
                _backend_queue_waiters = max(0, _backend_queue_waiters - 1)


def _mime_type_for_suffix(suffix: str) -> str:
    guessed = mimetypes.guess_type(f"input{suffix or '.bin'}")[0]
    return guessed or "application/octet-stream"


async def _post_transcription_to_backend(
    base_url: str,
    data: bytes,
    suffix: str,
    language: Optional[str],
    prompt: Optional[str],
    options: TranscriptionRequestOptions,
) -> dict:
    import httpx

    # Workers always return structured results. Render plain text/subtitles once
    # at the public boundary. httpx multipart data uses a mapping of lists.
    form_data = {
        "response_format": "verbose_json"
        if options.response_format in ("srt", "vtt")
        else ("json" if options.response_format == "text" else options.response_format),
        "transcript_mode": options.transcript_mode,
    }
    if language:
        form_data["language"] = language
    if prompt:
        form_data["prompt"] = prompt
    if options.transcript is not None:
        form_data["transcript"] = options.transcript
    if options.timestamp_granularities:
        form_data["timestamp_granularities[]"] = list(options.timestamp_granularities)

    file_suffix = suffix if _SAFE_SUFFIX_RE.match(suffix or "") else ".bin"
    files = {
        "file": (
            f"audio{file_suffix}",
            data,
            _mime_type_for_suffix(file_suffix),
        )
    }
    timeout = httpx.Timeout(BACKEND_HTTP_TIMEOUT, connect=5.0)
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
            response = await client.post(
                f"{base_url.rstrip('/')}/v1/audio/transcriptions",
                data=form_data,
                files=files,
            )
    except httpx.HTTPError as exc:
        raise BackendUnavailableError(f"Failed to reach ASR backend {base_url}: {exc}") from exc

    if response.status_code >= 400:
        try:
            payload = response.json()
        except ValueError:
            payload = {"detail": response.text or f"Backend returned HTTP {response.status_code}"}
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        if response.status_code == 400:
            raise InputValidationError(str(detail))
        if response.status_code == 507 and isinstance(detail, dict):
            raise CudaOOMTranscriptionError(detail)
        raise BackendTranscriptionError(
            detail if isinstance(detail, str) else f"Backend returned HTTP {response.status_code}: {detail}"
        )

    try:
        return response.json()
    except ValueError as exc:
        raise BackendTranscriptionError("ASR backend returned non-JSON response.") from exc


async def _transcribe_input_bytes_via_backend(
    data: bytes,
    suffix: str = ".bin",
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    options: Optional[TranscriptionRequestOptions] = None,
) -> dict:
    options = options or TranscriptionRequestOptions()
    await ensure_backend_started(wait_ready=True)

    attempted_replica_ids: set[int] = set()
    last_unavailable: Optional[BackendUnavailableError] = None
    while True:
        replica = await _reserve_backend_replica_with_wait(attempted_replica_ids)

        if replica is None:
            break

        attempted_replica_ids.add(id(replica))
        print(
            "[router] dispatch "
            f"replica={replica.replica_index} url={replica.base_url} "
            f"in_flight={replica.in_flight}",
            flush=True,
        )
        try:
            backend_task = asyncio.create_task(
                _post_transcription_to_backend(
                    replica.base_url,
                    data=data,
                    suffix=suffix,
                    language=language,
                    prompt=prompt,
                    options=options,
                )
            )
            result = await asyncio.shield(backend_task)
        except BackendUnavailableError as exc:
            with _backend_lock:
                _release_backend_replica_locked(replica, ready=False, last_error=str(exc))
            last_unavailable = exc
            continue
        except asyncio.CancelledError as exc:
            try:
                await backend_task
            except BackendUnavailableError as backend_exc:
                with _backend_lock:
                    _release_backend_replica_locked(replica, ready=False, last_error=str(backend_exc))
            except BaseException:
                with _backend_lock:
                    _release_backend_replica_locked(replica)
            else:
                with _backend_lock:
                    _release_backend_replica_locked(replica, ready=True)
            raise exc
        except BaseException:
            with _backend_lock:
                _release_backend_replica_locked(replica)
            raise

        with _backend_lock:
            _release_backend_replica_locked(replica, ready=True)
        return result

    if last_unavailable is not None:
        raise last_unavailable
    raise BackendUnavailableError(_backend_busy_error_message())


def _run_inference(data, suffix, language, prompt, options):
    ensure_model()
    model = _model
    if model is None:
        raise BackendUnavailableError("Model reload in progress")
    input_path = _write_temp_input(data, suffix if _SAFE_SUFFIX_RE.fullmatch(suffix or "") else ".bin")
    try:
        result = model.recognize(
            input_path,
            language,
            options.transcript_mode,
            bool(options.timestamp_granularities),
            options.transcript,
        )
        return format_result(result, language, options, glossary(prompt, DEFAULT_TERMS), NORMALIZE_ZH_NUMBERS)
    finally:
        os.unlink(input_path)


async def _transcribe_input_bytes_local(data, suffix=".bin", language=None, prompt=None, options=None):
    options = options or TranscriptionRequestOptions()
    async with _transcribe_sem:
        task = asyncio.create_task(asyncio.to_thread(_run_inference, data, suffix, language, prompt, options))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Do not release the GPU semaphore while an uncancellable thread is running.
            try:
                await task
            finally:
                raise
        except BackendUnavailableError:
            raise
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc
        except Exception as exc:
            if _is_cuda_oom_error(exc):
                _clear_cuda_cache()
                raise CudaOOMTranscriptionError(_cuda_oom_detail(exc)) from exc
            raise BackendTranscriptionError(str(exc)) from exc


async def transcribe_input_bytes(
    data: bytes,
    suffix: str = ".bin",
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    response_format: Optional[str] = None,
    timestamp_granularities: Optional[str | Sequence[str]] = None,
    transcript_mode: str = "verbatim",
    transcript: Optional[str] = None,
) -> dict:
    options = normalize_transcription_options(
        response_format, timestamp_granularities, transcript_mode, transcript
    )
    if not data:
        raise InputValidationError("empty file")
    if transcript is not None and (prompt or transcript_mode != "verbatim"):
        raise InputValidationError("Forced alignment preserves the transcript. Omit prompt and clean mode.")
    try:
        language = language_code(language)
        glossary(prompt, DEFAULT_TERMS)
    except ValueError as exc:
        raise InputValidationError(str(exc)) from exc
    if should_manage_backend_process():
        return await _transcribe_input_bytes_via_backend(
            data,
            suffix=suffix,
            language=language,
            prompt=prompt,
            options=options,
        )
    return await _transcribe_input_bytes_local(
        data,
        suffix=suffix,
        language=language,
        prompt=prompt,
        options=options,
    )


async def reload_model_backend(model_id: str, revision: Optional[str] = None) -> dict:
    global _current_model_id, _current_model_revision

    if should_manage_backend_process():
        with _backend_lock:
            _stop_backend_process_locked()
            _current_model_id = model_id
            _current_model_revision = revision
            os.environ["MODEL_ID"] = model_id
            if revision:
                os.environ["MODEL_REVISION"] = revision
            else:
                os.environ.pop("MODEL_REVISION", None)
            _start_backend_process_locked()

        await wait_for_backend_ready()
        return get_health_payload()

    async with _transcribe_sem:
        await asyncio.to_thread(load_model, model_id, revision, force=True)
    return get_health_payload()


def _backend_state(healthy: bool, process_alive: bool, exit_code: Optional[int]) -> str:
    if healthy:
        return "ready"
    if process_alive:
        return "starting"
    if exit_code is not None:
        return "exited"
    return "stopped"


def _backend_message(
    healthy: bool,
    process_alive: bool,
    exit_code: Optional[int],
    probe_message: str,
) -> str:
    if healthy:
        return ""
    if process_alive:
        return "ASR backend worker 已启动，但健康检查尚未就绪。这通常表示模型仍在加载权重到 GPU。"
    if exit_code is not None:
        return _backend_last_error or f"ASR backend exited with code {exit_code}."
    return _backend_last_error or probe_message or "ASR backend is not reachable."


def _managed_backend_runtime_locked() -> tuple[Optional[int], Optional[int], bool, int, list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    for replica in _backend_replicas:
        process_alive = _replica_alive(replica)
        exit_code = replica.process.poll() if replica.process is not None else None
        details.append(
            {
                "replica_index": replica.replica_index,
                "base_url": replica.base_url,
                "port": replica.port,
                "device_identifier": replica.device_identifier,
                "ready": replica.ready,
                "in_flight": replica.in_flight,
                "request_count": replica.request_count,
                "process_alive": process_alive,
                "pid": replica.process.pid if replica.process is not None else None,
                "exit_code": exit_code,
                "last_error": replica.last_error,
            }
        )

    backend_pid = details[0]["pid"] if details else None
    backend_exit_code = next(
        (detail["exit_code"] for detail in details if detail["exit_code"] is not None), None
    )
    backend_process_alive = any(detail["process_alive"] for detail in details)
    backend_ready_count = sum(1 for detail in details if detail["ready"])
    return backend_pid, backend_exit_code, backend_process_alive, backend_ready_count, details


def _capabilities(loaded):
    return {
        "version": VERSION,
        "engine": "cohere_asr_v2",
        "max_batch": MAX_BATCH,
        "transcript_modes": ["verbatim", "clean"],
        "languages": LANGUAGES,
        "prompt_mode": "glossary",
        "finance_term_count": len(DEFAULT_TERMS),
        "chunking": "native",
        "chunk_seconds": 35,
        "chunk_overlap_seconds": 0,
        "context_tail_chars": 0,
        "normalize_zh_numbers": NORMALIZE_ZH_NUMBERS,
        "mcp_max_input_bytes": MCP_MAX_INPUT_BYTES,
        "sentence_timestamps_enabled": True,
        "word_timestamps_enabled": True,
        "forced_aligner_model_id": _current_model_id,
        "forced_aligner_loaded": loaded,
        "alignment": "native",
    }


def get_health_payload() -> dict:
    if should_manage_backend_process():
        healthy, backend_health, message = _probe_backend_health()
        backend_pid: Optional[int] = None
        backend_exit_code: Optional[int] = None
        backend_process_alive = False
        backend_ready_count = 1 if healthy else 0
        backend_replica_details: list[dict[str, Any]] = []
        backend_queue_waiters = 0
        with _backend_lock:
            (
                backend_pid,
                backend_exit_code,
                backend_process_alive,
                backend_ready_count,
                backend_replica_details,
            ) = _managed_backend_runtime_locked()
            backend_queue_waiters = _backend_queue_waiters

        backend_state = _backend_state(healthy, backend_process_alive, backend_exit_code)
        backend_last_error = _backend_message(healthy, backend_process_alive, backend_exit_code, message)
        return {
            "status": "ok" if healthy else "degraded",
            "backend": "cohere-asr-workers",
            "backend_ready": healthy,
            "backend_ready_count": backend_ready_count,
            "backend_replica_count": len(backend_replica_details),
            "backend_state": backend_state,
            "backend_process_alive": backend_process_alive,
            "backend_urls": [detail["base_url"] for detail in backend_replica_details],
            "backend_pid": backend_pid,
            "backend_exit_code": backend_exit_code,
            "backend_last_error": backend_last_error,
            "backend_health": backend_health,
            "backend_replicas": backend_replica_details,
            "model_loaded": healthy,
            "model_id": _current_model_id,
            "revision": _current_model_revision,
            "device_map": "replicated",
            "dtype": DTYPE,
            "max_concurrent_transcribe": MAX_CONCURRENT_TRANSCRIBE,
            "max_backend_in_flight_per_replica": MAX_BACKEND_IN_FLIGHT_PER_REPLICA,
            "max_backend_queue_requests": MAX_BACKEND_QUEUE_REQUESTS,
            "backend_queue_waiters": backend_queue_waiters,
            "backend_queue_timeout_seconds": BACKEND_QUEUE_TIMEOUT_SECONDS,
            "backend_queue_poll_interval_seconds": BACKEND_QUEUE_POLL_INTERVAL_SECONDS,
            **_capabilities(healthy),
            "backend_host": BACKEND_HOST,
            "backend_port": BACKEND_PORT,
            "auto_backend_replicas": _env_flag(AUTO_BACKEND_REPLICAS_ENV, "1"),
            "manage_backend_process": True,
            "started_at": _backend_started_at,
            "server_time": datetime.now().astimezone().isoformat(),
        }

    with _model_state_lock:
        model_loaded = _model is not None
        model_loading = _model_loading
        model_load_started_at = _model_load_started_at
        model_last_error = _model_last_error
        current_model_id = _current_model_id
        current_model_revision = _current_model_revision
    if model_loaded:
        local_backend_state = "ready"
        local_backend_message = ""
    elif model_loading:
        local_backend_state = "starting"
        local_backend_message = "ASR 模型正在加载中，Web 服务已可访问。"
    elif model_last_error:
        local_backend_state = "error"
        local_backend_message = model_last_error
    else:
        local_backend_state = "stopped"
        local_backend_message = "ASR 模型尚未加载。"

    return {
        "status": "ok" if model_loaded else "degraded",
        "backend": "cohere-asr-local",
        "backend_ready": model_loaded,
        "backend_state": local_backend_state,
        "backend_last_error": local_backend_message,
        "model_loading": model_loading,
        "backend_replica_count": 1,
        "model_loaded": model_loaded,
        "model_id": current_model_id,
        "revision": current_model_revision,
        "device_map": DEVICE_MAP,
        "dtype": DTYPE,
        "max_concurrent_transcribe": MAX_CONCURRENT_TRANSCRIBE,
        "max_backend_in_flight_per_replica": MAX_BACKEND_IN_FLIGHT_PER_REPLICA,
        "max_backend_queue_requests": MAX_BACKEND_QUEUE_REQUESTS,
        "backend_queue_waiters": _backend_queue_waiters,
        "backend_queue_timeout_seconds": BACKEND_QUEUE_TIMEOUT_SECONDS,
        "backend_queue_poll_interval_seconds": BACKEND_QUEUE_POLL_INTERVAL_SECONDS,
        **_capabilities(model_loaded),
        "started_at": model_load_started_at,
        "server_time": datetime.now().astimezone().isoformat(),
    }
