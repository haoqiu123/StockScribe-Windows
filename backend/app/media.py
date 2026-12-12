from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, parse_qs

from .config import Settings
from .transcriber import mlx_capabilities
from .utils import validate_youtube_url
from .youtube_session import YouTubeSession, YouTubeSessionError
from .ytdlp_update import (
    YtDlpRelease,
    YtDlpUpdateError,
    bundled_version,
    desktop_updater,
    player_format_failure,
)

logger = logging.getLogger(__name__)


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class SubtitleChoice:
    language: str
    automatic: bool
    label: str


def _language_rank(language: str) -> int:
    normalized = language.lower().replace("_", "-")
    if normalized in {"zh-cn", "zh-hans", "zh-sg"}:
        return 0
    if normalized in {"zh-tw", "zh-hant", "zh-hk"}:
        return 1
    if normalized == "zh" or normalized.startswith("zh-"):
        return 2
    if normalized.startswith("en"):
        return 20
    return 10


def choose_subtitle(info: dict[str, Any], preferred_language: str | None = None) -> SubtitleChoice | None:
    manual = info.get("subtitles") or {}
    automatic = info.get("automatic_captions") or {}
    original_language = (info.get("language") or "").lower()
    candidates: list[tuple[int, int, str, bool, str]] = []
    # Preserve the Chinese-first default, but respect an explicitly selected
    # non-Chinese language instead of choosing a translated Chinese track.
    preferred = (preferred_language or "auto").lower().replace("_", "-").split("-")[0]
    if preferred not in {"auto", "zh"}:
        for tracks, is_auto, label in ((manual, False, "原有人工字幕"), (automatic, True, "平台自动字幕")):
            matches = [language for language, entries in tracks.items()
                       if entries and language.lower().replace("_", "-").split("-")[0] == preferred]
            if matches:
                language = min(matches, key=lambda language: (language.lower() != preferred, language))
                return SubtitleChoice(language=language, automatic=is_auto, label=label)
        return None

    for language, tracks in manual.items():
        if not tracks:
            continue
        rank = _language_rank(language)
        priority = rank if rank <= 2 else (4 if original_language and language.lower().startswith(original_language) else 5)
        candidates.append((priority, rank, language, False, "原有人工字幕"))

    for language, tracks in automatic.items():
        if not tracks:
            continue
        rank = _language_rank(language)
        # Chinese automatic captions outrank original-language/other manual captions.
        priority = 3 if rank <= 2 else 6
        candidates.append((priority, rank, language, True, "平台自动字幕"))

    if not candidates:
        return None
    _, _, language, is_auto, label = min(candidates)
    return SubtitleChoice(language=language, automatic=is_auto, label=label)


class MediaProcessor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._updater = desktop_updater(settings)

    @staticmethod
    def ffmpeg_path() -> str | None:
        configured = os.getenv("FFMPEG_BINARY")
        if configured and Path(configured).is_file():
            return configured
        system = shutil.which("ffmpeg")
        if system:
            return system
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def _run_command(
        self, args: list[str], timeout: int | None, session: YouTubeSession | None, release: YtDlpRelease | None,
        *, input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        logger.info("Running external command: %s", args[0])
        try:
            with session.cookie_file() if session else nullcontext(None) as cookies:
                command = list(args)
                if cookies:
                    command[3:3] = ["--cookies", str(cookies)]
                if release:
                    command = release.command(command)
                return subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout or self.settings.command_timeout_seconds,
                    stdin=subprocess.DEVNULL if input_text is None else None,
                    input=input_text,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
        except YouTubeSessionError as exc:
            raise MediaError(str(exc)) from None
        except subprocess.TimeoutExpired as exc:
            raise MediaError(f"外部工具运行超时（{exc.timeout} 秒）") from exc
        except OSError as exc:
            raise MediaError(f"无法启动外部工具：{exc}") from exc

    def _run(
        self, args: list[str], timeout: int | None = None, *, on_update: Callable[[str], None] | None = None,
        probe_info: dict[str, Any] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        session = YouTubeSession(self.settings) if args[1:3] == ["-m", "yt_dlp"] else None
        updater = self._updater if session else None
        release = updater.release if updater else None
        if (session and probe_info and probe_info.get("extractor_key") == "Youtube"
                and probe_info.get("formats") and args[-2] == "--"):
            # Pass only the result of this task's own probe over stdin. Playback
            # URLs are short-lived and must never be saved in task history.
            result = self._run_command(
                [*args[:-2], "--load-info-json", "-"], timeout, session, release,
                input_text=json.dumps(probe_info, ensure_ascii=True),
            )
            # yt-dlp can refresh expired formats itself. Retry via URL only
            # when the installed version rejected the in-memory info format.
            detail = result.stderr.lower()
            if result.returncode and "trying with url" not in detail and any(
                marker in detail for marker in ("invalid json", "jsondecodeerror", "no such option: --load-info-json",
                                                "requested format is not available", "no video formats found")
            ):
                result = self._run_command(args, timeout, session, release)
        else:
            result = self._run_command(args, timeout, session, release)
        if result.returncode and updater and player_format_failure(result.stderr or result.stdout):
            logger.warning("YouTube player left no media formats with yt-dlp %s", release.version)
            report = on_update or logger.info
            try:
                updated = updater.recover(release, report)
            except YtDlpUpdateError as exc:
                raise MediaError(f"YouTube 播放器解析失败。{exc}") from None
            report(f"yt-dlp 已更新至 {updated.version}，正在重试")
            # Same request and output path, with a fresh cookie snapshot.
            # A second failure is reported directly instead of looping.
            result = self._run_command(args, timeout, session, updated)
            if result.returncode and player_format_failure(result.stderr or result.stdout):
                raise MediaError(f"yt-dlp 已更新至 {updated.version}，重试后仍未取得可用的媒体格式。")

        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "未知错误")[-2000:].strip()
            logger.warning("Media command failed: %s", detail)
            if session and any(message in detail.lower() for message in (
                'join this channel', 'members-only', 'members only', 'available to this channel',
            )):
                connection = '连接能播放此视频的 Chrome 账号' if session.local_available else '登录能播放此视频的账号并保存连接'
                raise MediaError(
                    f'这是频道会员视频。请点击“YouTube 连接”，{connection}后重新提交。'
                    '若已连接，请刷新连接，并确认当前 YouTube 频道身份及会员等级可观看此视频。'
                )
            if session and "Sign in to confirm" in detail and "bot" in detail:
                if session.available:
                    raise MediaError(
                        "YouTube 要求确认登录状态。请点击“YouTube 连接”，在登录窗口完成登录或验证，"
                        "保存连接后重新提交。已登录仍被限制时，可稍后重试或上传媒体文件。"
                    )
                raise MediaError(
                    "YouTube 要求当前服务器进行人机验证，暂时无法直接读取这个链接。"
                    "请切换到“本地文件”，上传你有权处理的视频或音频；文件会在当前服务器完成识别。"
                )
            if session and "HTTP Error 429" in detail:
                raise MediaError("YouTube 暂时限制了请求频率（HTTP 429）。请稍后重试，或上传本地视频/音频。")
            if session and "HTTP Error 403" in detail:
                raise MediaError(
                    "YouTube 拒绝了媒体下载（HTTP 403）。请更新 yt-dlp 及配套组件，"
                    "并确认可用的 JavaScript 运行环境；仍失败时可上传本地视频或音频。"
                    f"\n工具详情：{detail}"
                )
            raise MediaError(f"媒体工具处理失败：{detail}")
        if session and result.stderr.strip():
            logger.warning("yt-dlp diagnostic: %s", result.stderr[-2000:].strip())
        return result

    @property
    def ytdlp_command(self) -> list[str]:
        args = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--no-progress"]
        # Only Deno is enabled by default in yt-dlp. Reuse the Node runtime
        # already required by this app, including its resolved executable path.
        node = shutil.which("node")
        if node:
            args.extend(["--js-runtimes", f"node:{node}"])
        ffmpeg = self.ffmpeg_path()
        if ffmpeg:
            args.extend(["--ffmpeg-location", ffmpeg])
        return args

    def probe_youtube(self, url: str, *, on_update: Callable[[str], None] | None = None) -> dict[str, Any]:
        validate_youtube_url(url)
        result = self._run(
            self.ytdlp_command + ["--dump-single-json", "--skip-download", "--", url],
            timeout=min(self.settings.command_timeout_seconds, 180),
            on_update=on_update,
        )
        try:
            info = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise MediaError("yt-dlp 返回了无法解析的视频信息") from exc
        if info.get("is_live"):
            raise MediaError("暂不支持正在直播的视频，请等待直播结束后处理")
        return info

    def playlist(self, url: str) -> dict:
        parsed = urlsplit(url)
        if (parsed.scheme not in {'http', 'https'} or parsed.hostname not in
                {'youtube.com', 'www.youtube.com', 'm.youtube.com'} or
                parsed.username or parsed.password or parsed.port):
            raise ValueError('请输入 YouTube 播放列表链接')
        playlist_id = parse_qs(parsed.query).get('list', [''])[0]
        if not re.fullmatch(r'[A-Za-z0-9_-]{10,100}', playlist_id):
            raise ValueError('链接缺少有效的播放列表 ID')
        canonical = f'https://www.youtube.com/playlist?list={playlist_id}'
        command = [arg for arg in self.ytdlp_command if arg != '--no-playlist']
        result = self._run(command + ['--yes-playlist', '--flat-playlist', '--dump-single-json',
                          '--skip-download', '--playlist-end', '1001', '--', canonical], timeout=180)
        info = json.loads(result.stdout)
        entries, seen = [], set()
        for item in info.get('entries') or []:
            if not item:
                continue
            video_id = item.get('id', '')
            if not re.fullmatch(r'[A-Za-z0-9_-]{11}', video_id) or video_id in seen:
                continue
            seen.add(video_id)
            entries.append({'video_id': video_id, 'title': str(item.get('title') or video_id)[:300],
                            'url': f'https://www.youtube.com/watch?v={video_id}'})
        if not entries:
            raise ValueError('未找到可导入的视频，请检查合集和 YouTube 连接')
        if len(entries) > 1000:
            raise ValueError('单个批次最多 1000 个视频，请使用较小的合集')
        return {'url': canonical, 'title': str(info.get('title') or 'YouTube 合集')[:300],
                'entries': entries}

    def download_subtitle(
        self, url: str, choice: SubtitleChoice, work_dir: Path, *, on_update: Callable[[str], None] | None = None,
        probe_info: dict[str, Any] | None = None,
    ) -> Path:
        validate_youtube_url(url)
        work_dir.mkdir(parents=True, exist_ok=True)
        subtitle_flag = "--write-auto-subs" if choice.automatic else "--write-subs"
        output = work_dir / "subtitle.%(ext)s"
        self._run(
            self.ytdlp_command
            + [
                subtitle_flag,
                "--sub-langs", choice.language,
                "--sub-format", "vtt/srt/ttml/json3/best",
                "--skip-download",
                "--retries", "0",
                "--extractor-retries", "0",
                "--output", str(output),
                "--", url,
            ],
            timeout=min(self.settings.command_timeout_seconds, 300),
            on_update=on_update,
            probe_info=probe_info,
        )
        candidates = sorted(
            path for path in work_dir.glob("subtitle*") if path.suffix.lower() in {".vtt", ".srt", ".ttml", ".xml", ".json3"}
        )
        if not candidates:
            raise MediaError("平台报告有字幕，但未能下载可解析的字幕文件")
        return candidates[0]

    def download_audio(
        self, url: str, work_dir: Path, *, on_update: Callable[[str], None] | None = None,
        probe_info: dict[str, Any] | None = None,
    ) -> Path:
        validate_youtube_url(url)
        work_dir.mkdir(parents=True, exist_ok=True)
        output = work_dir / "source_audio.%(ext)s"
        self._run(
            self.ytdlp_command
            + [
                "--format", "bestaudio/best",
                "--output", str(output),
                "--max-filesize", f"{self.settings.max_upload_mb}M",
                "--", url,
            ],
            on_update=on_update,
            probe_info=probe_info,
        )
        candidates = [
            path for path in work_dir.glob("source_audio.*")
            if path.is_file() and path.suffix.lower() not in {".part", ".ytdl", ".tmp"}
            and path.stat().st_size > 0
        ]
        if not candidates:
            raise MediaError("音频下载完成但未找到输出文件")
        return candidates[0]

    def preprocess_audio(self, source: Path, output: Path) -> Path:
        ffmpeg = self.ffmpeg_path()
        if not ffmpeg:
            raise MediaError("未找到 FFmpeg。请安装 FFmpeg，或重新安装 requirements.txt 中的 imageio-ffmpeg。")
        output.parent.mkdir(parents=True, exist_ok=True)
        self._run(
            [
                ffmpeg,
                "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-i", str(source),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(output),
            ]
        )
        if not output.is_file() or output.stat().st_size == 0:
            raise MediaError("FFmpeg 未生成有效的音频文件")
        return output


def system_capabilities(settings: Settings) -> dict[str, Any]:
    media = MediaProcessor(settings)
    cuda_devices = 0
    try:
        import ctranslate2

        cuda_devices = ctranslate2.get_cuda_device_count()
    except Exception:
        pass
    ytdlp_version = media._updater.release.version if media._updater else bundled_version()
    mlx_available, metal_available = mlx_capabilities()
    if metal_available:
        recommended_engine = "mlx"
        recommended_device = "metal"
    elif cuda_devices:
        recommended_engine = "faster-whisper"
        recommended_device = "cuda"
    else:
        recommended_engine = "faster-whisper"
        recommended_device = "cpu"
    return {
        "deployment": settings.app_env,
        "max_upload_mb": settings.max_upload_mb,
        "ffmpeg": bool(media.ffmpeg_path()),
        "ffmpeg_path": media.ffmpeg_path(),
        "yt_dlp": bool(ytdlp_version),
        "yt_dlp_version": ytdlp_version,
        "cuda_available": cuda_devices > 0,
        "cuda_devices": cuda_devices,
        "mlx_available": mlx_available,
        "metal_available": metal_available,
        "recommended_engine": recommended_engine,
        "recommended_device": recommended_device,
        "configured_engine": settings.whisper_engine,
        "configured_model": settings.whisper_model,
        "translation_available": False,
    }
