from __future__ import annotations

import re
import os
import tempfile
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlparse


def atomic_write_text(target: Path, text: str) -> None:
    """Keep the previous record intact while Windows sync/indexing briefly locks it."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                     prefix=target.name + '.', suffix='.tmp', delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(text)
            # Flush record contents to disk before making the new file visible.
            # Closing alone can leave an all-zero record after a hard reboot.
            file.flush()
            os.fsync(file.fileno())
        except Exception:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(6):
            try:
                os.replace(temp, target)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.1 * 2 ** attempt)
    finally:
        temp.unlink(missing_ok=True)

ALLOWED_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".mpeg", ".mpg",
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"}


def validate_youtube_url(url: str) -> str:
    """Allow public YouTube HTTP(S) URLs only, with no credentials or custom ports."""
    if len(url) > 2048:
        raise ValueError("链接过长")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("仅支持 http/https YouTube 链接")
    if parsed.username or parsed.password or parsed.port:
        raise ValueError("链接不能包含账号信息或自定义端口")
    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in YOUTUBE_HOSTS:
        raise ValueError("仅支持 YouTube 或 youtu.be 链接")
    if host == "youtu.be" and not parsed.path.strip("/"):
        raise ValueError("YouTube 短链接缺少视频 ID")
    if host != "youtu.be" and parsed.path not in {"/watch", "/shorts", "/live", "/embed"}:
        if not any(parsed.path.startswith(prefix + "/") for prefix in ("/shorts", "/live", "/embed")):
            raise ValueError("无法识别该 YouTube 视频链接")
    return url


def sanitize_filename(name: str, fallback: str = "subtitle", max_length: int = 100) -> str:
    name = unicodedata.normalize("NFKC", Path(name).stem)
    name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip(" ._-")
    name = name[:max_length].rstrip(" ._-")
    return name or fallback


def validate_upload_filename(filename: str | None) -> tuple[str, str]:
    if not filename:
        raise ValueError("文件名不能为空")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        supported = "、".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"不支持的文件类型；支持：{supported}")
    return sanitize_filename(filename, "media") + suffix, suffix


def safe_task_dir(base: Path, task_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", task_id):
        raise ValueError("无效的任务 ID")
    target = (base / task_id).resolve()
    if target.parent != base.resolve():
        raise ValueError("无效的任务路径")
    return target
