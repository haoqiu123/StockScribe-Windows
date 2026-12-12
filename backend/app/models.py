from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class TaskStatus(StrEnum):
    PENDING = "pending"
    CHECKING_SUBTITLES = "checking_subtitles"
    DOWNLOADING_AUDIO = "downloading_audio"
    PREPROCESSING = "preprocessing"
    TRANSCRIBING = "transcribing"
    POSTPROCESSING = "postprocessing"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    FAILED = "failed"


class SubtitleMethod(StrEnum):
    MANUAL = "platform_manual"
    AUTO = "platform_auto"
    WHISPER = "local_whisper"


class WordTiming(BaseModel):
    text: str
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    probability: float | None = Field(default=None, ge=0, le=1)


class SubtitleSegment(BaseModel):
    id: int = 0
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str = Field(min_length=1, max_length=2000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    low_confidence: bool = False
    words: list[WordTiming] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    chunk_index: int | None = None
    chunk_start: float | None = None
    chunk_end: float | None = None

    @model_validator(mode="after")
    def validate_times(self) -> SubtitleSegment:
        if self.end <= self.start:
            raise ValueError("字幕结束时间必须晚于开始时间")
        self.text = self.text.strip()
        if not self.text:
            raise ValueError("字幕文本不能为空")
        return self


class TaskOptions(BaseModel):
    model: str | None = "large-v3"
    language: str | None = "zh"
    engine: Literal["auto", "faster-whisper", "mlx"] = "auto"
    device: Literal["auto", "cpu", "cuda", "metal"] = "auto"
    use_vad: bool = True
    word_timestamps: bool = True
    max_chars: int = Field(default=42, ge=10, le=100)
    max_line_chars: int = Field(default=21, ge=8, le=50)
    profile: Literal["auto", "general", "finance"] = "finance"
    vocabulary: list[str] = Field(default_factory=list, max_length=200)
    chunk_seconds: float | None = Field(default=None, ge=0, le=3600)
    chunk_overlap_seconds: float | None = Field(default=None, ge=0, le=30)
    condition_on_previous_text: bool = False
    merge_similarity: float = Field(default=0.92, ge=0.8, le=1)
    duplicate_similarity: float = Field(default=0.96, ge=0.9, le=1)

    @field_validator("vocabulary")
    @classmethod
    def clean_vocabulary(cls, terms: list[str]) -> list[str]:
        return list(dict.fromkeys(term.strip() for term in terms if 0 < len(term.strip()) <= 100))


class UrlTaskRequest(BaseModel):
    url: str
    options: TaskOptions = Field(default_factory=TaskOptions)

    @field_validator("url")
    @classmethod
    def strip_url(cls, value: str) -> str:
        return value.strip()


class TaskHeader(BaseModel):
    """Fields needed to list, locate or match a task without its transcript."""

    id: str
    review_policy_version: int = 0
    cache_signature: str | None = None
    upload_sha256: str | None = None
    reused_from_task_id: str | None = None
    status: TaskStatus = TaskStatus.PENDING
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "等待处理"
    source_type: Literal["youtube", "upload"]
    source: str
    original_filename: str | None = None
    media_filename: str | None = None
    title: str = "未命名视频"
    language: str | None = None
    method: SubtitleMethod | None = None
    subtitle_kind_label: str | None = None
    model: str | None = None
    options: TaskOptions = Field(default_factory=TaskOptions)
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


class TaskRecord(TaskHeader):
    logs: list[str] = Field(default_factory=list)
    segments: list[SubtitleSegment] = Field(default_factory=list)
    raw_segments: list[SubtitleSegment] = Field(default_factory=list)
    transcript_segments: list[SubtitleSegment] = Field(default_factory=list)
    cleanup_changes: list[dict] = Field(default_factory=list)
    quality_metrics: dict = Field(default_factory=dict)

    def header(self) -> TaskHeader:
        return TaskHeader(**{name: getattr(self, name) for name in TaskHeader.model_fields})


class SubtitleUpdate(BaseModel):
    segments: list[SubtitleSegment] = Field(max_length=20000)


class GlossaryUpdate(BaseModel):
    terms: list[str] = Field(default_factory=list, max_length=5000)
    replacements: dict[str, str] = Field(default_factory=dict)

    @field_validator("terms")
    @classmethod
    def validate_terms(cls, terms: list[str]) -> list[str]:
        cleaned = []
        for term in terms:
            value = term.strip()
            if value and len(value) <= 100 and value not in cleaned:
                cleaned.append(value)
        return cleaned

    @field_validator("replacements")
    @classmethod
    def validate_replacements(cls, items: dict[str, str]) -> dict[str, str]:
        result: dict[str, str] = {}
        for source, target in items.items():
            source, target = source.strip(), target.strip()
            if source and target and len(source) <= 100 and len(target) <= 100:
                result[source] = target
        return result


class TaskCreateResponse(BaseModel):
    task_id: str
    status: TaskStatus
