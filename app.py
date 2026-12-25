import asyncio
import contextlib
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from mcp_server import McpEndpoint, mcp
from transcript import subtitles
from transcription_service import (
    ADMIN_TOKEN,
    VERSION,
    BackendTranscriptionError,
    BackendUnavailableError,
    CudaOOMTranscriptionError,
    InputValidationError,
    get_health_payload,
    guess_audio_suffix,
    maybe_preload_runtime,
    reload_model_backend,
    shutdown_backend,
    transcribe_input_bytes,
)


def _env_flag(name: str, default: str = "1") -> bool:
    v = os.getenv(name, default).strip().lower()
    return v not in ("0", "false", "no", "off")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    preload_task: Optional[asyncio.Task] = None
    async with mcp.session_manager.run():
        if _env_flag("PRELOAD_MODEL", "1"):
            preload_task = asyncio.create_task(maybe_preload_runtime())
        try:
            yield
        finally:
            if preload_task and not preload_task.done():
                preload_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await preload_task
            await shutdown_backend()


app = FastAPI(title="Scisaga Transcribe", version=VERSION, lifespan=lifespan)
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")),
    name="static",
)
mcp_endpoint = McpEndpoint(mcp.streamable_http_app())
for mcp_path in ("/mcp", "/mcp/"):
    app.add_route(mcp_path, mcp_endpoint, methods=["GET", "POST", "DELETE"], include_in_schema=False)


def _page(name, title):
    root = Path(__file__).parent / "static"
    layout = (root / "layout.html").read_text(encoding="utf-8")
    body = (root / f"{name}.html").read_text(encoding="utf-8")
    return HTMLResponse(layout.replace("{{title}}", title).replace("{{body}}", body))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return _page("index", "音视频转写")


@app.get("/docs/api", response_class=HTMLResponse, include_in_schema=False)
def api_guide():
    return _page("api", "API 文档")


@app.get("/docs/mcp", response_class=HTMLResponse, include_in_schema=False)
def mcp_guide():
    return _page("mcp", "MCP 接入")


@app.get("/health")
def health():
    return get_health_payload()


@app.post("/admin/reload")
async def admin_reload(request: Request):
    token = request.headers.get("x-admin-token", "")
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="unauthorized")
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "Expected a JSON object") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected a JSON object")
    current_health = get_health_payload()
    model_id = body.get("model_id", current_health["model_id"])
    revision = body.get("revision", current_health["revision"])
    if model_id != current_health["model_id"]:
        raise HTTPException(400, "Set MODEL_ID at deployment to change the engine")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise HTTPException(400, "Invalid revision")
    payload = await reload_model_backend(model_id, revision)
    return {"status": "reloaded", "model_id": model_id, "revision": revision, "health": payload}


async def _process(file, **options):
    try:
        return await transcribe_input_bytes(
            data=await file.read(),
            suffix=guess_audio_suffix(file.filename, file.content_type),
            **options,
        )
    except InputValidationError as exc:
        raise HTTPException(400, str(exc)) from exc
    except CudaOOMTranscriptionError as exc:
        raise HTTPException(507, exc.detail) from exc
    except BackendUnavailableError as exc:
        raise HTTPException(503, {"error": "backend_unavailable", "exception": str(exc)}) from exc
    except BackendTranscriptionError as exc:
        raise HTTPException(500, {"error": "transcribe_failed", "exception": str(exc)}) from exc
    finally:
        await file.close()


def _render(result, fmt, prompt=None):
    headers = {"X-Transcribe-Prompt-Mode": "glossary"} if prompt else {}
    fmt = (fmt or "json").strip().lower()
    if fmt == "text":
        return PlainTextResponse(result["text"], headers=headers)
    if fmt in ("srt", "vtt"):
        try:
            body = subtitles(result, fmt)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return PlainTextResponse(
            body, media_type="text/vtt" if fmt == "vtt" else "application/x-subrip", headers=headers
        )
    return JSONResponse(result, headers=headers)


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None, description="Glossary spellings or literal source=>replacement pairs"),
    response_format: Optional[str] = Form(None),
    timestamp_granularities: Optional[list[str]] = Form(None),
    timestamp_granularities_bracket: Optional[list[str]] = Form(None, alias="timestamp_granularities[]"),
    temperature: Optional[float] = Form(None),
    transcript_mode: str = Form("verbatim"),
    transcript: Optional[str] = Form(None),
):
    """Transcribe media. The compatibility temperature field does not change greedy decoding."""
    result = await _process(
        file,
        language=language,
        prompt=prompt,
        response_format=response_format,
        transcript_mode=transcript_mode,
        transcript=transcript,
        timestamp_granularities=[*(timestamp_granularities or []), *(timestamp_granularities_bracket or [])],
    )
    return _render(result, response_format, prompt)


@app.post("/v1/audio/alignments")
async def alignments(
    file: UploadFile = File(...),
    transcript: str = Form(...),
    language: Optional[str] = Form(None),
    response_format: str = Form("verbose_json"),
    timestamp_granularities: Optional[list[str]] = Form(None),
    timestamp_granularities_bracket: Optional[list[str]] = Form(None, alias="timestamp_granularities[]"),
):
    """Force-align the supplied transcript against the original audio without generating text."""
    result = await _process(
        file,
        language=language,
        transcript=transcript,
        response_format=response_format,
        timestamp_granularities=[*(timestamp_granularities or []), *(timestamp_granularities_bracket or [])],
    )
    return _render(result, response_format)


@app.post("/v1/audio/transcriptions/batch")
async def batch_transcriptions(
    files: list[UploadFile] = File(...),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    transcript_mode: str = Form("verbatim"),
    response_format: str = Form("json"),
    timestamp_granularities: Optional[list[str]] = Form(None),
    timestamp_granularities_bracket: Optional[list[str]] = Form(None, alias="timestamp_granularities[]"),
):
    """Process files in order, preserving successes and individual errors."""
    if response_format not in ("json", "verbose_json"):
        raise HTTPException(400, "Batch output supports json or verbose_json.")
    results = []
    for i, file in enumerate(files):
        row = {"index": i, "filename": file.filename}
        try:
            row["result"] = await _process(
                file,
                language=language,
                prompt=prompt,
                transcript_mode=transcript_mode,
                response_format=response_format,
                timestamp_granularities=[
                    *(timestamp_granularities or []),
                    *(timestamp_granularities_bracket or []),
                ],
            )
        except HTTPException as exc:
            row.update(status=exc.status_code, error=exc.detail)
        results.append(row)
    return JSONResponse(
        {"results": results}, headers={"X-Transcribe-Prompt-Mode": "glossary"} if prompt else {}
    )
