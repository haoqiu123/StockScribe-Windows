from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from .config import Settings
from .glossary import GlossaryService, finance_profile
from .media import MediaProcessor, choose_subtitle
from .models import (
    SubtitleMethod,
    SubtitleSegment,
    SubtitleUpdate,
    TaskHeader,
    TaskOptions,
    TaskRecord,
    TaskStatus,
)
from .subtitles import (
    export_paths,
    export_task,
    normalize_chinese_punctuation,
    normalize_financial_numbers,
    parse_subtitle_file,
    postprocess_segments,
    render_txt,
)
from .transcriber import WhisperTranscriber, resolve_engine
from .task_history import read_task_headers
from .transcript_cleanup import cleanup_transcript, join_texts, quality_metrics, refresh_review_annotations
from .utils import safe_task_dir, atomic_write_text

logger = logging.getLogger(__name__)


def platform_captions_are_sparse(segments: list[SubtitleSegment], duration: object) -> bool:
    """Reject annotation-only tracks, without assuming every video is continuous speech."""
    try:
        seconds = float(duration)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(seconds) or seconds < 120:
        return False
    covered = 0.0
    right = 0.0
    for segment in sorted(segments, key=lambda item: item.start):
        start, end = max(0.0, segment.start), min(seconds, segment.end)
        covered += max(0.0, end - max(start, right))
        right = max(right, end)
    characters = sum(len("".join(segment.text.split())) for segment in segments)
    return covered / seconds < 0.1 and characters / seconds < 0.2

STATUS_DETAILS = {
    TaskStatus.PENDING: (0, "等待处理"),
    TaskStatus.CHECKING_SUBTITLES: (8, "正在查找字幕"),
    TaskStatus.DOWNLOADING_AUDIO: (22, "正在获取音频"),
    TaskStatus.PREPROCESSING: (36, "正在预处理音频"),
    TaskStatus.TRANSCRIBING: (48, "正在语音识别"),
    TaskStatus.POSTPROCESSING: (88, "正在校验转录并整理格式"),
    TaskStatus.EXPORTING: (96, "正在生成字幕文件"),
    TaskStatus.COMPLETED: (100, "已完成"),
    TaskStatus.FAILED: (100, "处理失败"),
}


class TaskNotFoundError(KeyError):
    pass


class TaskCapacityError(RuntimeError):
    pass


class TaskManager:
    def __init__(
        self,
        settings: Settings,
        media: MediaProcessor | None = None,
        transcriber: WhisperTranscriber | None = None,
        glossary: GlossaryService | None = None,
        run_async: bool = True,
    ):
        self.settings = settings
        self.media = media or MediaProcessor(settings)
        self.transcriber = transcriber or WhisperTranscriber(settings)
        self.glossary = glossary or GlossaryService(settings)
        self.executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_tasks, thread_name_prefix="subtitle-task"
        )
        self.run_async = run_async
        self._lock = threading.RLock()
        self._tasks = read_task_headers(settings)
        self._load_existing()

    def close(self) -> None:
        # A task may still submit audio pieces while it finishes. Drain the
        # task executor before closing the shared decoder executor.
        self.executor.shutdown(wait=True, cancel_futures=False)
        close = getattr(self.transcriber, "close", None)
        if close:
            close()

    def _load_existing(self) -> None:
        for header in list(self._tasks.values()):
            interrupted = header.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED}
            needs_review = header.status == TaskStatus.COMPLETED and header.review_policy_version < 1
            if not interrupted and not needs_review:
                continue
            try:
                record = self._record(header)
                if interrupted:
                    record.status = TaskStatus.FAILED
                    record.error = "服务上次运行时任务被中断，请重新提交"
                    record.stage = "处理失败"
                    record.progress = 100
                else:
                    refresh_review_annotations(record, self.settings.low_confidence_threshold)
                    record.review_policy_version = 1
                    export_task(record, safe_task_dir(self.settings.tasks_dir, record.id))
                try:
                    self._persist(record)
                finally:
                    self._tasks[record.id] = record.header()
            except TaskNotFoundError:
                self._tasks.pop(header.id, None)
            except (OSError, ValueError):
                logger.warning("Could not update historical task %s", header.id, exc_info=True)

    def _record(self, header: TaskHeader) -> TaskRecord:
        if isinstance(header, TaskRecord):
            return header
        try:
            path = safe_task_dir(self.settings.tasks_dir, header.id) / "task.json"
            record = TaskRecord.model_validate_json(path.read_bytes())
            if record.id != header.id:
                raise ValueError("task ID does not match its directory")
            return record
        except (OSError, ValueError) as exc:
            logger.warning("Could not read task details: %s", header.id)
            raise TaskNotFoundError(header.id) from exc

    def _persist(self, task: TaskRecord) -> None:
        with self._lock:
            task.updated_at = datetime.now(timezone.utc)
            directory = safe_task_dir(self.settings.tasks_dir, task.id)
            directory.mkdir(parents=True, exist_ok=True)
            atomic_write_text(directory / 'task.json', task.model_dump_json(indent=2))

    def _set_status(
        self, task: TaskRecord, status: TaskStatus, message: str | None = None, progress: int | None = None
    ) -> None:
        default_progress, stage = STATUS_DETAILS[status]
        with self._lock:
            task.status = status
            task.progress = default_progress if progress is None else max(0, min(100, progress))
            task.stage = message or stage
            if not task.logs or task.logs[-1] != task.stage:
                task.logs.append(task.stage)
                task.logs = task.logs[-100:]
            self._persist(task)
            if status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                self._tasks[task.id] = task.header()

    def _submit(self, task: TaskRecord, work: Callable[[TaskRecord], None]) -> None:
        if self.run_async:
            self.executor.submit(work, task)
        else:
            work(task)

    def _ensure_capacity(self) -> None:
        active = sum(
            task.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED}
            for task in self._tasks.values()
        )
        limit = self.settings.max_concurrent_tasks + self.settings.max_queued_tasks
        if active >= limit:
            raise TaskCapacityError(f"当前任务队列已满（上限 {limit}），请稍后再试")

    def create_url_task(self, url: str, options: TaskOptions) -> TaskRecord:
        # Return an existing identical URL task to prevent duplicate downloads/recognition.
        signature = self._cache_signature()
        with self._lock:
            for existing in self._tasks.values():
                if (
                    existing.source_type == "youtube"
                    and existing.source == url
                    and existing.options == options
                    and existing.cache_signature == signature
                    and existing.status != TaskStatus.FAILED
                    and self._cache_engine_matches(existing, options)
                ):
                    try:
                        return self._record(existing)
                    except TaskNotFoundError:
                        continue
            self._ensure_capacity()
            task = TaskRecord(
                id=uuid.uuid4().hex,
                source_type="youtube",
                source=url,
                options=options,
                cache_signature=signature,
            )
            self._tasks[task.id] = task
            reusable = self._reusable_transcript(task)
            self._persist(task)
        self._submit(task, (lambda current: self._process_cached(current, reusable)) if reusable else self._process_url)
        return task

    def _reusable_transcript(self, task: TaskRecord) -> TaskRecord | None:
        """Layout changes must not spend another full inference or alter raw speech."""
        layout = {"max_chars", "max_line_chars"}
        for existing in reversed(list(self._tasks.values())):
            same_source = (existing.source == task.source if task.source_type == "youtube"
                           else bool(task.upload_sha256) and existing.upload_sha256 == task.upload_sha256)
            if (existing.source_type == task.source_type and same_source
                    and existing.status == TaskStatus.COMPLETED
                    and existing.cache_signature == task.cache_signature
                    and existing.options.model_dump(exclude=layout) == task.options.model_dump(exclude=layout)
                    and (task.source_type != "upload"
                         or self._cache_prompt_matches(existing, task.options, task.title))
                    and self._cache_engine_matches(existing, task.options)):
                try:
                    record = self._record(existing)
                except TaskNotFoundError:
                    continue
                if record.raw_segments:
                    return record
        return None

    def _process_cached(self, task: TaskRecord, existing: TaskRecord) -> None:
        try:
            task.reused_from_task_id = existing.id
            if task.source_type == "youtube":
                task.title = existing.title
            task.language = existing.language
            task.method, task.model = existing.method, existing.model
            task.subtitle_kind_label = existing.subtitle_kind_label
            self._set_status(task, TaskStatus.POSTPROCESSING, "复用原始转录，正在按新字幕长度排版")
            self._finish(task, [s.model_copy(deep=True) for s in existing.raw_segments])
        except Exception as exc:
            logger.exception("Reformat task %s failed", task.id)
            self._fail(task, exc)

    def _cache_signature(self) -> str:
        """Invalidate outputs after glossary, inference settings or pipeline changes."""
        payload = {
            "pipeline": 17,
            "glossary": self.glossary.get_all(),
            "settings": self.settings.model_dump(mode="json", include={
                "whisper_model", "whisper_engine", "whisper_device", "whisper_compute_type",
                "whisper_beam_size", "mlx_model_repo", "min_subtitle_duration",
                "low_confidence_threshold",
                "audio_chunk_seconds", "audio_chunk_overlap_seconds",
                "whisper_parallel_chunks", "whisper_word_timestamps", "whisper_multilingual", "whisper_batch_size",
            }),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _cache_prompt_matches(self, existing: TaskHeader, options: TaskOptions, title: str) -> bool:
        """A renamed upload may change its finance hints without changing audio.

        Compare effective prompts rather than literal titles so harmless renames
        can still reuse recognition. Call only after cache/settings checks.
        """
        if not finance_profile(options) or existing.title == title:
            return True
        return (self.glossary.prompt(options=existing.options, context=existing.title)
                == self.glossary.prompt(options=options, context=title))

    def _cache_engine_matches(self, existing: TaskHeader, options: TaskOptions) -> bool:
        """Do not reuse a CPU result after auto-selection changes to MLX (or vice versa)."""
        if existing.status != TaskStatus.COMPLETED or existing.method != SubtitleMethod.WHISPER:
            return True
        expected = resolve_engine(options, self.settings)
        used_mlx = "mlx/metal" in (existing.model or "")
        return used_mlx if expected == "mlx" else not used_mlx

    def create_upload_task(
        self, filename: str, stored_path: Path, options: TaskOptions,
        *, upload_sha256: str | None = None,
    ) -> TaskRecord:
        if upload_sha256 is None:
            digest = hashlib.sha256()
            with stored_path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            upload_sha256 = digest.hexdigest()
        signature = self._cache_signature()
        title = Path(filename).stem
        with self._lock:
            for existing in self._tasks.values():
                if (
                    existing.source_type == "upload"
                    and existing.upload_sha256 == upload_sha256
                    and existing.cache_signature == signature
                    and existing.options == options
                    and existing.status != TaskStatus.FAILED
                    and self._cache_prompt_matches(existing, options, title)
                    and self._cache_engine_matches(existing, options)
                ):
                    try:
                        return self._record(existing)
                    except TaskNotFoundError:
                        continue
            self._ensure_capacity()
            task = TaskRecord(
                id=stored_path.parent.name,
                source_type="upload",
                source=filename,
                original_filename=filename,
                media_filename=stored_path.name,
                title=title,
                options=options,
                upload_sha256=upload_sha256,
                cache_signature=signature,
            )
            self._tasks[task.id] = task
            reusable = self._reusable_transcript(task)
            self._persist(task)
        self._submit(task, (lambda current: self._process_cached(current, reusable)) if reusable else self._process_upload)
        return task

    def _process_url(self, task: TaskRecord) -> None:
        directory = safe_task_dir(self.settings.tasks_dir, task.id)
        work_dir = directory / "tmp"

        def report_update(message: str) -> None:
            self._set_status(task, task.status, message)

        try:
            self._set_status(task, TaskStatus.CHECKING_SUBTITLES, "正在分析视频并查找字幕")
            info = self.media.probe_youtube(task.source, on_update=report_update)
            task.title = str(info.get("title") or "YouTube 视频")[:300]
            task.language = info.get("language")
            choice = choose_subtitle(info, task.options.language)
            raw_segments = []
            if choice:
                try:
                    subtitle_path = self.media.download_subtitle(
                        task.source, choice, work_dir, on_update=report_update, probe_info=info,
                    )
                    raw_segments = parse_subtitle_file(subtitle_path)
                    if not raw_segments:
                        raise ValueError("下载的字幕文件没有有效字幕段落")
                    if platform_captions_are_sparse(raw_segments, info.get("duration")):
                        raise ValueError("平台字幕覆盖不足，可能只有局部注释或口误更正")
                except Exception as exc:
                    raw_segments = []
                    # Platform captions are optional: retain the diagnostic and
                    # try the normal audio path once, without cycling languages.
                    logger.warning("Subtitle unavailable for task %s: %s", task.id, exc)
                    reason = ("平台字幕覆盖不足" if "平台字幕覆盖不足" in str(exc)
                              else "平台字幕请求被限流（HTTP 429）" if "429" in str(exc)
                              else "平台字幕暂时不可用")
                    location = "云端" if self.settings.app_env == "cloud" else "本地"
                    self._set_status(task, TaskStatus.CHECKING_SUBTITLES,
                                     f"{reason}，正在切换为{location}语音识别")
                else:
                    task.method = SubtitleMethod.AUTO if choice.automatic else SubtitleMethod.MANUAL
                    task.subtitle_kind_label = choice.label
                    task.language = choice.language
                    task.model = None
            if not raw_segments:
                self._set_status(task, TaskStatus.DOWNLOADING_AUDIO)
                source_audio = self.media.download_audio(
                    task.source, work_dir, on_update=report_update, probe_info=info,
                )
                self._set_status(task, TaskStatus.PREPROCESSING)
                audio = self.media.preprocess_audio(source_audio, work_dir / "audio_16k.wav")
                raw_segments = self._transcribe(task, audio)
            self._finish(task, raw_segments)
        except Exception as exc:
            logger.exception("URL task %s failed", task.id)
            self._fail(task, exc)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _process_upload(self, task: TaskRecord) -> None:
        directory = safe_task_dir(self.settings.tasks_dir, task.id)
        work_dir = directory / "tmp"
        try:
            source = directory / str(task.media_filename)
            self._set_status(task, TaskStatus.PREPROCESSING)
            audio = self.media.preprocess_audio(source, work_dir / "audio_16k.wav")
            raw_segments = self._transcribe(task, audio)
            self._finish(task, raw_segments)
        except Exception as exc:
            logger.exception("Upload task %s failed", task.id)
            self._fail(task, exc)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _transcribe(self, task: TaskRecord, audio: Path) -> list[SubtitleSegment]:
        engine = resolve_engine(task.options, self.settings)
        stage = (
            "正在识别语音 · large-v3 最高质量"
            if self.settings.app_env == "cloud"
            else "正在使用 Apple GPU 进行 MLX 语音识别"
            if engine == "mlx"
            else "正在使用 faster-whisper 语音识别"
        )
        self._set_status(task, TaskStatus.TRANSCRIBING, stage)
        last_percent = 0
        last_saved_progress = task.progress
        last_saved_at = monotonic()

        def report(percent: int) -> None:
            nonlocal last_percent, last_saved_progress, last_saved_at
            # The UI can update immediately without fsync/OneDrive replacing
            # task.json on every decoder percentage. Stage transitions remain
            # durable through _set_status, including interruptions and failures.
            with self._lock:
                percent = max(last_percent, min(95, max(0, int(percent))))
                if task.status != TaskStatus.TRANSCRIBING:
                    return
                last_percent = percent
                task.progress = max(task.progress, 48 + int(percent * 0.38))
                task.stage = f"正在语音识别 · {percent}%"
                task.updated_at = datetime.now(timezone.utc)
                now = monotonic()
                if task.progress <= last_saved_progress:
                    return
                if percent < 95 and now - last_saved_at < 2:
                    return
                if not task.logs or task.logs[-1] != task.stage:
                    task.logs.append(task.stage)
                    task.logs = task.logs[-100:]
                self._persist(task)
                last_saved_progress, last_saved_at = task.progress, now

        segments, language, model = self.transcriber.transcribe(
            audio, task.options, self.glossary.prompt(options=task.options, context=task.title), report
        )
        if not segments:
            raise RuntimeError("语音识别没有生成任何字幕；请确认文件包含清晰语音")
        # Some engines finish without a final progress callback. Persist the
        # recognition endpoint once, even for a run shorter than two seconds.
        report(95)
        task.method = SubtitleMethod.WHISPER
        location = "云端" if self.settings.app_env == "cloud" else "本地"
        task.subtitle_kind_label = f"{location}语音识别生成字幕"
        task.language = language
        task.model = model
        return segments

    def _finish(self, task: TaskRecord, raw_segments: list[SubtitleSegment]) -> None:
        task.raw_segments = [s.model_copy(deep=True) for s in raw_segments]
        self._set_status(task, TaskStatus.POSTPROCESSING)
        finance = finance_profile(task.options, task.language)
        optimize = self.glossary.optimizer(include_finance=finance)
        asr = task.method == SubtitleMethod.WHISPER
        glossary = self.glossary.get_all() if finance and asr else {}

        def clean_text(text: str) -> str:
            text = optimize(text)
            return normalize_chinese_punctuation(normalize_financial_numbers(text, asr=asr)) if finance else text

        cleaned, task.cleanup_changes, task.quality_metrics = cleanup_transcript(
            raw_segments, task.options, clean_text, self.settings.low_confidence_threshold,
            asr=asr,
            protected_terms=[*glossary.get("custom_terms", []), *glossary.get("custom_replacements", {})],
        )
        task.transcript_segments = [s.model_copy(deep=True) for s in cleaned]
        task.segments = postprocess_segments(
            cleaned,
            lambda text: text,
            max_chars=task.options.max_chars,
            max_line_chars=task.options.max_line_chars,
            min_duration=self.settings.min_subtitle_duration,
            low_confidence_threshold=self.settings.low_confidence_threshold,
            normalize_text=False,
            finance=finance,
            protected_terms=(self.glossary.terms() + task.options.vocabulary) if finance else (),
        )
        source_text = join_texts(s.text for s in cleaned)
        task.quality_metrics["formatted"] = quality_metrics(
            "\n".join(s.text for s in task.segments), source_text,
        )
        task.quality_metrics["transcript"] = quality_metrics(render_txt(task.transcript_segments), source_text)
        task.review_policy_version = 1
        task.quality_metrics["formatted_review_count"] = sum(s.low_confidence for s in task.segments)
        logger.info("Transcript quality task=%s metrics=%s", task.id, json.dumps(task.quality_metrics))
        self._set_status(task, TaskStatus.EXPORTING)
        directory = safe_task_dir(self.settings.tasks_dir, task.id)
        task.completed_at = datetime.now(timezone.utc)
        export_task(task, directory)
        self._set_status(task, TaskStatus.COMPLETED)

    def _fail(self, task: TaskRecord, exc: Exception) -> None:
        task.error = str(exc)[:3000] or exc.__class__.__name__
        self._set_status(task, TaskStatus.FAILED, f"处理失败：{task.error}")

    def get(self, task_id: str) -> TaskRecord:
        with self._lock:
            header = self._tasks.get(task_id)
            if header is None:
                raise TaskNotFoundError(task_id)
            return header.model_copy(deep=True) if isinstance(header, TaskRecord) else self._record(header)

    def runtime_status(self) -> dict:
        with self._lock:
            pending = sum(t.status == TaskStatus.PENDING for t in self._tasks.values())
            running = sum(t.status not in {TaskStatus.PENDING, TaskStatus.COMPLETED, TaskStatus.FAILED}
                          for t in self._tasks.values())
        get_model_status = getattr(self.transcriber, "runtime_status", None)
        return {"running_tasks": running, "queued_tasks": pending,
                "max_concurrent_tasks": self.settings.max_concurrent_tasks,
                "model": get_model_status() if get_model_status else {"state": "unknown", "model": None}}

    def list_tasks(self, limit: int = 20) -> list[dict]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda t: (
                t.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED}, t.created_at
            ), reverse=True)
            # Poll summaries without copying large transcripts or media paths.
            fields = {"id", "title", "status", "stage", "progress", "created_at", "updated_at", "source_type"}
            return [t.model_dump(mode="json", include=fields) for t in tasks[:limit]]

    def update_subtitles(self, task_id: str, update: SubtitleUpdate) -> TaskRecord:
        with self._lock:
            header = self._tasks.get(task_id)
            if header is None:
                raise TaskNotFoundError(task_id)
            if header.status != TaskStatus.COMPLETED:
                raise ValueError("只能编辑已完成任务的字幕")
            task = self._record(header)
            previous_end = 0.0
            normalized: list[SubtitleSegment] = []
            for index, segment in enumerate(update.segments, 1):
                if segment.start < previous_end:
                    raise ValueError(f"第 {index} 条字幕与上一条时间轴重叠")
                segment.id = index
                normalized.append(segment)
                previous_end = segment.end
            task.segments = normalized
            task.transcript_segments = [s.model_copy(deep=True) for s in normalized]
            task.quality_metrics["edited"] = quality_metrics(render_txt(normalized))
            task.quality_metrics["user_edited"] = True
            task.completed_at = datetime.now(timezone.utc)
            export_task(task, safe_task_dir(self.settings.tasks_dir, task.id))
            self._persist(task)
            self._tasks[task.id] = task.header()
            return task.model_copy(deep=True)

    def export_path(self, task_id: str, kind: str) -> Path:
        # Completed/edited tasks already have exports. A download must not copy
        # all word timings or regenerate large JSON files for every format.
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise TaskNotFoundError(task_id)
            if task.status != TaskStatus.COMPLETED:
                raise ValueError("任务尚未完成")
            directory = safe_task_dir(self.settings.tasks_dir, task.id)
            if kind in {"raw_txt", "raw_json", "metrics"}:
                task = self._record(task)
            files = export_paths(task, directory)
            if kind not in files:
                raise ValueError("不支持的导出格式")
            path = files[kind]
            if not path.is_file() or not path.stat().st_size:
                export_task(self._record(task), directory, kinds=(kind,))
            return path

    def media_path(self, task_id: str) -> Path:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise TaskNotFoundError(task_id)
        if task.source_type != "upload" or not task.media_filename:
            raise ValueError("该任务没有可预览的本地媒体")
        path = safe_task_dir(self.settings.tasks_dir, task.id) / task.media_filename
        if not path.is_file():
            raise ValueError("媒体文件不存在")
        return path
