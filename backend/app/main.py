from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import shutil
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .access import AccessMiddleware
from .config import PROJECT_ROOT, Settings, get_settings
from .glossary import GlossaryService
from .media import system_capabilities
from .models import (
    GlossaryUpdate,
    SubtitleUpdate,
    TaskCreateResponse,
    TaskOptions,
    UrlTaskRequest,
)
from .runtime import RuntimeSampler
from .task_manager import TaskCapacityError, TaskManager, TaskNotFoundError
from .utils import safe_task_dir, validate_upload_filename, validate_youtube_url
from .youtube_session import YouTubeSession, YouTubeSessionError
from .youtube_bridge import register_youtube_bridge, local_request
from .batches import BatchManager, register_batches

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, manager: TaskManager | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    app_glossary = manager.glossary if manager else GlossaryService(app_settings)
    app_manager = manager or TaskManager(app_settings, glossary=app_glossary)
    youtube_session = YouTubeSession(app_settings)
    runtime_sampler = RuntimeSampler()
    batch_manager = BatchManager(app_manager)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info("StockScribe CN backend started")
        batch_manager.start_worker()
        if app_settings.whisper_preload and app_settings.whisper_keep_model_loaded:
            # Use the task queue so model loading cannot compete with recognition.
            app_manager.executor.submit(app_manager.transcriber.preload)
        yield
        await asyncio.to_thread(batch_manager.close)
        await asyncio.to_thread(app_manager.close)

    app = FastAPI(
        title="StockScribe CN API",
        description="中文股票视频字幕提取、语音识别、编辑与导出 API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.manager = app_manager
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Content-Type"],
    )
    if app_settings.access_password.get_secret_value():
        app.add_middleware(
            AccessMiddleware,
            username=app_settings.access_username,
            password=app_settings.access_password.get_secret_value(),
        )

    def get_task_or_404(task_id: str):
        try:
            return app_manager.get(task_id)
        except (TaskNotFoundError, ValueError):
            raise HTTPException(status_code=404, detail="任务不存在") from None

    def recognition_options(options: TaskOptions) -> TaskOptions:
        if app_settings.app_env != "cloud":
            return options
        # Cloud execution is managed by the server, including requests from older web pages.
        return options.model_copy(update={
            "model": "large-v3",
            "engine": "faster-whisper",
            "device": "cpu",
            "chunk_seconds": None,
            "chunk_overlap_seconds": None,
        })

    @app.get("/api/health", tags=["系统"])
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "StockScribe CN", "version": "1.0.0"}

    @app.get("/api/system", tags=["系统"])
    def system() -> dict:
        return system_capabilities(app_settings)

    @app.get("/api/runtime", tags=["系统"])
    def runtime() -> dict:
        return {**runtime_sampler.sample(), **app_manager.runtime_status()}

    @app.get("/api/youtube/session", tags=["YouTube 连接"])
    def youtube_status() -> dict:
        return youtube_session.status()

    @app.post("/api/youtube/session", tags=["YouTube 连接"])
    def youtube_connect(request: Request) -> dict:
        if youtube_session.local_available:
            local_request(request, youtube_session)
        try:
            return youtube_session.connect()
        except YouTubeSessionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None

    @app.delete("/api/youtube/session", tags=["YouTube 连接"])
    def youtube_disconnect(request: Request) -> dict:
        if youtube_session.local_available:
            local_request(request, youtube_session)
        return youtube_session.disconnect()

    register_youtube_bridge(app, youtube_session)
    register_batches(app, batch_manager)

    @app.get("/api/youtube/browser-access", include_in_schema=False)
    def youtube_browser_access(request: Request) -> dict:
        # Caddy calls this for every login-browser request, including WebSocket
        # handshakes. AccessMiddleware checks the website password first.
        if not youtube_session.available:
            raise HTTPException(status_code=404, detail="登录窗口未启用")
        origin = request.headers.get("origin")
        try:
            parsed = urlsplit(origin) if origin else None
            bad_origin = parsed is not None and (
                parsed.scheme not in {"http", "https"}
                or parsed.netloc.lower() != request.headers.get("host", "").lower()
            )
        except ValueError:
            bad_origin = True
        if bad_origin or request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(status_code=403, detail="请从字幕网站打开登录窗口")
        return {"status": "ok"}

    @app.get("/api/glossary", tags=["词典"])
    def get_glossary() -> dict:
        return app_glossary.get_all()

    @app.put("/api/glossary", tags=["词典"])
    def update_glossary(update: GlossaryUpdate) -> dict:
        return app_glossary.update_custom(update)

    @app.post("/api/tasks/url", response_model=TaskCreateResponse, status_code=202, tags=["任务"])
    def create_url_task(request: UrlTaskRequest) -> TaskCreateResponse:
        try:
            validate_youtube_url(request.url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            task = app_manager.create_url_task(request.url, recognition_options(request.options))
        except TaskCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return TaskCreateResponse(task_id=task.id, status=task.status)

    @app.post("/api/tasks/upload", response_model=TaskCreateResponse, status_code=202, tags=["任务"])
    async def create_upload_task(
        file: UploadFile = File(...),
        options_json: str = Form("{}"),
    ) -> TaskCreateResponse:
        try:
            safe_name, _ = validate_upload_filename(file.filename)
            options = TaskOptions.model_validate(json.loads(options_json or "{}"))
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            await file.close()
            raise HTTPException(status_code=422, detail=f"上传参数无效：{exc}") from exc

        task_id = uuid.uuid4().hex
        directory = safe_task_dir(app_settings.tasks_dir, task_id)
        directory.mkdir(parents=True, exist_ok=False)
        target = directory / safe_name
        max_bytes = app_settings.max_upload_mb * 1024 * 1024
        written = 0
        digest = hashlib.sha256()
        try:
            with target.open("xb") as output:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"文件超过 {app_settings.max_upload_mb} MB 上限",
                        )
                    output.write(chunk)
                    digest.update(chunk)
        except HTTPException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        except OSError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(status_code=500, detail=f"保存上传文件失败：{exc}") from exc
        finally:
            await file.close()

        try:
            task = app_manager.create_upload_task(
                file.filename or safe_name, target, recognition_options(options),
                upload_sha256=digest.hexdigest(),
            )
        except TaskCapacityError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        if task.id != task_id:
            # A matching task already owns its source file and result.
            shutil.rmtree(directory, ignore_errors=True)
        return TaskCreateResponse(task_id=task.id, status=task.status)

    @app.get("/api/tasks", tags=["任务"])
    def list_tasks(limit: int = Query(default=20, ge=1, le=100)) -> dict:
        return {"tasks": app_manager.list_tasks(limit),
                "max_concurrent_tasks": app_settings.max_concurrent_tasks,
                "max_queued_tasks": app_settings.max_queued_tasks}

    @app.get("/api/tasks/{task_id}", tags=["任务"])
    def get_task(task_id: str) -> dict:
        task = get_task_or_404(task_id)
        payload = task.model_dump(mode="json", exclude={"segments", "raw_segments", "transcript_segments", "cleanup_changes"})
        payload["segment_count"] = len(task.segments)
        return payload

    @app.get("/api/tasks/{task_id}/subtitles", tags=["字幕"])
    def get_subtitles(task_id: str) -> dict:
        task = get_task_or_404(task_id)
        return {
            "task_id": task.id,
            "title": task.title,
            "language": task.language,
            "method": task.method,
            "subtitle_kind_label": task.subtitle_kind_label,
            "model": task.model,
            "segments": [segment.model_dump() for segment in task.segments],
            "quality_metrics": task.quality_metrics,
            "raw_available": bool(task.raw_segments),
        }

    @app.put("/api/tasks/{task_id}/subtitles", tags=["字幕"])
    def update_subtitles(task_id: str, update: SubtitleUpdate) -> dict:
        try:
            task = app_manager.update_subtitles(task_id, update)
        except TaskNotFoundError:
            raise HTTPException(status_code=404, detail="任务不存在") from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"task_id": task.id, "segments": [segment.model_dump() for segment in task.segments]}

    @app.get("/api/tasks/{task_id}/download", tags=["字幕"])
    def download_subtitles(
        task_id: str,
        format: str = Query("srt", pattern="^(srt|vtt|txt|txt_timestamps|json|raw_txt|raw_json|metrics)$"),
    ) -> FileResponse:
        try:
            path = app_manager.export_path(task_id, format)
        except TaskNotFoundError:
            raise HTTPException(status_code=404, detail="任务不存在") from None
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        media_type = {
            "srt": "application/x-subrip",
            "vtt": "text/vtt",
            "txt": "text/plain",
            "txt_timestamps": "text/plain",
            "json": "application/json",
            "raw_txt": "text/plain",
            "raw_json": "application/json",
            "metrics": "application/json",
        }[format]
        return FileResponse(path, filename=path.name, media_type=f"{media_type}; charset=utf-8")

    @app.get("/api/tasks/{task_id}/media", tags=["任务"])
    def preview_media(task_id: str) -> FileResponse:
        try:
            path = app_manager.media_path(task_id)
        except TaskNotFoundError:
            raise HTTPException(status_code=404, detail="任务不存在") from None
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    frontend_dist = PROJECT_ROOT / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app


app = create_app()
