from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    host: str = "127.0.0.1"
    port: int = 8000
    app_env: Literal["local", "cloud"] = "local"
    access_username: str = "owner"
    access_password: SecretStr = SecretStr("")
    data_dir: Path = PROJECT_ROOT / "data"
    glossary_file: Path = PROJECT_ROOT / "config" / "finance_glossary.json"
    custom_glossary_file: Path = PROJECT_ROOT / "config" / "custom_glossary.json"
    max_upload_mb: int = Field(default=2048, ge=1, le=10240)
    max_concurrent_tasks: int = Field(default=2, ge=1, le=8)
    max_queued_tasks: int = Field(default=8, ge=1, le=100)
    command_timeout_seconds: int = Field(default=1800, ge=30, le=21600)
    youtube_browser_profile: Path | None = None

    whisper_model: str = "large-v3"
    whisper_engine: str = "auto"
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"
    whisper_keep_model_loaded: bool = True
    whisper_preload: bool = False
    whisper_cpu_threads: int = Field(default=4, ge=1, le=64)
    whisper_parallel_chunks: int = Field(default=1, ge=1, le=8)
    whisper_language: str = "zh"
    whisper_vad: bool = True
    whisper_word_timestamps: bool = False
    whisper_beam_size: int = Field(default=5, ge=1, le=20)
    whisper_multilingual: bool = False
    whisper_batch_size: int = Field(default=1, ge=1, le=16)
    mlx_model_repo: str | None = None
    audio_chunk_seconds: float = Field(default=0, ge=0, le=3600)
    audio_chunk_overlap_seconds: float = Field(default=2, ge=0, le=30)

    max_subtitle_chars: int = Field(default=42, ge=10, le=100)
    max_line_chars: int = Field(default=21, ge=8, le=50)
    min_subtitle_duration: float = Field(default=1.0, ge=0.2, le=5)
    low_confidence_threshold: float = Field(default=0.55, ge=0, le=1)

    @model_validator(mode="after")
    def validate_cloud_access(self):
        password = self.access_password.get_secret_value()
        if self.app_env == "cloud" and len(password) < 16:
            raise ValueError("云端部署必须设置至少 16 位的 ACCESS_PASSWORD")
        if password and (not self.access_username or ":" in self.access_username):
            raise ValueError("ACCESS_USERNAME 不能为空或包含冒号")
        return self

    @property
    def tasks_dir(self) -> Path:
        return self.data_dir / "tasks"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def glossary_path(self) -> Path:
        return self.glossary_file

    @property
    def custom_glossary_path(self) -> Path:
        return self.custom_glossary_file

    def ensure_directories(self) -> None:
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
