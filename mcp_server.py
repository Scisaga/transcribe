import json
import os
from ipaddress import IPv4Network, IPv6Address, ip_address
from typing import Any, Optional
from urllib.parse import urlsplit

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

from transcription_service import (
    MCP_MAX_INPUT_BYTES,
    BackendTranscriptionError,
    BackendUnavailableError,
    CudaOOMTranscriptionError,
    decode_audio_base64,
    get_health_payload,
    guess_audio_suffix,
    transcribe_input_bytes,
)

_MCP_LAN = IPv4Network("10.0.0.0/8")
_MCP_LOOPBACK_GATEWAY = os.getenv("MCP_LOOPBACK_GATEWAY", "").strip()


def mcp_source_allowed(peer):
    """Check the transport peer, independently of Host and Origin validation."""
    try:
        addr = ip_address(peer)
    except ValueError:
        return False
    if isinstance(addr, IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_loopback or addr in _MCP_LAN


def _from_docker_loopback(peer, scope):
    """Docker may represent host-local requests as a single bridge gateway."""
    if not _MCP_LOOPBACK_GATEWAY or peer != _MCP_LOOPBACK_GATEWAY:
        return False
    headers = Headers(scope=scope)
    port = os.getenv("PORT", "12301")
    hosts = {f"{host}:{port}" for host in ("localhost", "127.0.0.1", "[::1]")}
    if len(headers.getlist("host")) != 1 or headers["host"] not in hosts:
        return False
    origins = headers.getlist("origin")
    return not origins or origins == ["http://" + headers["host"]]


class McpEndpoint:
    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        client = scope.get("client")
        if not client or not (mcp_source_allowed(client[0]) or _from_docker_loopback(client[0], scope)):
            return await PlainTextResponse("MCP client outside allowed network", 403)(scope, receive, send)
        # Serve /mcp and /mcp/ directly, including clients which do not follow POST redirects.
        scope = {**scope, "path": "/", "raw_path": b"/", "root_path": ""}
        await self.application(scope, receive, send)


def transport_security(origins: str) -> TransportSecuritySettings:
    """Allow only loopback and explicitly configured serving origins."""
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    allowed = ["http://" + host for host in hosts]
    for origin in origins.split(","):
        origin = origin.strip().rstrip("/")
        if not origin:
            continue
        url = urlsplit(origin)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or "*" in origin
            or origin != f"{url.scheme}://{url.netloc}"
        ):
            raise ValueError("MCP_ALLOWED_ORIGINS requires comma-separated HTTP(S) origins")
        hosts.append(url.netloc)
        allowed.append(origin)
    return TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=allowed)


mcp = FastMCP(
    "Scisaga Transcribe",
    stateless_http=True,
    json_response=True,
    transport_security=transport_security(os.getenv("MCP_ALLOWED_ORIGINS", "")),
)
mcp.settings.streamable_http_path = "/"


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def build_health_resource_content() -> str:
    return json.dumps(get_health_payload(), ensure_ascii=False, indent=2)


def build_usage_resource_content() -> str:
    return "\n".join(
        [
            "# Scisaga Transcribe MCP Usage",
            "",
            "Use `transcribe_audio` when the client can only talk to the remote MCP server.",
            "",
            "Arguments:",
            "- `audio_base64` (required): base64 string or data URL containing the audio/video bytes",
            "- `filename` (optional): original filename, used to infer the temporary suffix",
            "- `mime_type` (optional): MIME type such as `audio/mpeg`, `audio/wav`, `video/mp4`",
            "- `language` (optional): same semantics as the HTTP API, e.g. `zh` or `en`",
            "- `prompt` (optional): comma-separated terms or exact source=>replacement pairs for postprocessing",
            "- `transcript_mode`: `verbatim` (default) or `clean`",
            "- `transcript`: supply a transcript to align instead of generating text. Use verbose_json.",
            "- `response_format`: `json`, `verbose_json`, `text`, `srt` or `vtt`",
            '- `timestamp_granularities` (optional): pass `["sentence"]` with `verbose_json` '
            "to return sentence-level timestamps, or add word for token times",
            "",
            f"Limits: decoded payload must be <= {_format_bytes(MCP_MAX_INPUT_BYTES)}.",
            "For large files, use `POST /v1/audio/transcriptions` instead of MCP base64 input.",
            "",
            'Default return shape: `{"text": "...", "language": "Chinese"}`',
            'Timestamp return shape: `{"text": "...", "language": "Chinese", '
            '"duration": 12.34, "sentences": [{"id": 0, "text": "...", "start": 0.0, "end": 1.2}]}`',
        ]
    )


async def transcribe_audio_impl(
    audio_base64: str,
    filename: Optional[str] = None,
    mime_type: Optional[str] = None,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    response_format: Optional[str] = None,
    timestamp_granularities: Optional[list[str]] = None,
    transcript_mode: str = "verbatim",
    transcript: Optional[str] = None,
) -> dict[str, Any]:
    try:
        audio_bytes = decode_audio_base64(audio_base64)
        suffix = guess_audio_suffix(filename=filename, mime_type=mime_type)
        result = await transcribe_input_bytes(
            audio_bytes,
            suffix=suffix,
            language=language,
            prompt=prompt,
            response_format=response_format,
            timestamp_granularities=timestamp_granularities,
            transcript_mode=transcript_mode,
            transcript=transcript,
        )
        fmt = (response_format or "json").strip().lower()
        if fmt in ("srt", "vtt"):
            from transcript import subtitles

            return {"text": subtitles(result, fmt), "format": fmt}
        return result
    except ValueError as exc:
        raise RuntimeError(f"invalid_request: {exc}") from exc
    except CudaOOMTranscriptionError as exc:
        raise RuntimeError(json.dumps(exc.detail, ensure_ascii=False)) from exc
    except BackendUnavailableError as exc:
        raise RuntimeError(f"backend_unavailable: {exc}") from exc
    except BackendTranscriptionError as exc:
        raise RuntimeError(f"transcribe_failed: {exc}") from exc


@mcp.tool()
async def transcribe_audio(
    audio_base64: str,
    filename: Optional[str] = None,
    mime_type: Optional[str] = None,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    response_format: Optional[str] = None,
    timestamp_granularities: Optional[list[str]] = None,
    transcript_mode: str = "verbatim",
    transcript: Optional[str] = None,
) -> dict[str, Any]:
    """Transcribe a base64-encoded audio or video payload."""
    return await transcribe_audio_impl(
        audio_base64=audio_base64,
        filename=filename,
        mime_type=mime_type,
        language=language,
        prompt=prompt,
        response_format=response_format,
        timestamp_granularities=timestamp_granularities,
        transcript_mode=transcript_mode,
        transcript=transcript,
    )


@mcp.resource("transcribe://health")
@mcp.resource("qwen3asr://health")
def transcribe_health() -> str:
    """Expose read-only runtime status for MCP clients."""
    return build_health_resource_content()


@mcp.resource("transcribe://usage")
@mcp.resource("qwen3asr://usage")
def transcribe_usage() -> str:
    """Describe how to call the Scisaga Transcribe MCP tool safely."""
    return build_usage_resource_content()


@mcp.prompt()
def transcribe_audio_workflow() -> str:
    """Guide the client to invoke the transcription tool correctly."""
    return (
        "When a user asks to transcribe audio or video and the file is available inline, "
        "call `transcribe_audio` with `audio_base64`. "
        "Pass `language` only if the user specifies it or it is strongly implied. "
        "Use `prompt` for comma-separated spellings or explicit source=>replacement mappings. "
        "For sentence timestamps, pass `response_format='verbose_json'` and "
        "`timestamp_granularities=['sentence']`. "
        f"If the decoded payload would exceed {_format_bytes(MCP_MAX_INPUT_BYTES)}, "
        "tell the user to switch to the HTTP upload endpoint `POST /v1/audio/transcriptions`."
    )


@mcp.prompt()
def transcript_cleanup_workflow() -> str:
    """Guide the client to post-process transcripts without changing facts."""
    return (
        "After receiving a transcript, preserve factual content and speaker meaning. "
        "You may fix punctuation, split paragraphs, add headings, or convert it into notes. "
        "Do not fabricate missing words. "
        "If the transcript seems uncertain, keep the original wording visible and note ambiguity."
    )
