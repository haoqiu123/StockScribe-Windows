from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from pathlib import Path
from threading import Lock

from packaging.version import Version

from .config import PROJECT_ROOT, Settings
from .utils import atomic_write_text

logger = logging.getLogger(__name__)
CHECK_COOLDOWN_SECONDS = 300
PYPI = "https://pypi.org/simple"
PACKAGE = "yt-dlp[default,curl-cffi]"
RUN_CACHED = (
    "import runpy, sys; "
    "sys.path.insert(0, sys.argv.pop(1)); "
    "runpy.run_module('yt_dlp', run_name='__main__', alter_sys=True)"
)


class YtDlpUpdateError(RuntimeError):
    pass


def player_format_failure(detail: str) -> bool:
    """Match extractor failures where the YouTube player left no usable media."""
    lines = detail.lower().splitlines()
    error = next((line for line in reversed(lines) if line.startswith("error:")), "")
    if not error.startswith("error: [youtube]") or not any(message in error for message in (
        "requested format is not available", "no video formats found",
    )):
        return False
    return any(
        line.startswith("warning: [youtube]") and any(message in line for message in (
            "n challenge solving failed", "signature solving failed", "signature extraction failed",
            "nsig extraction failed", "addondisposecallback is not a function",
            "only images are available",
        ))
        for line in lines
    )


def bundled_version() -> str | None:
    try:
        return metadata.version("yt-dlp")
    except metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class YtDlpRelease:
    version: str | None
    directory: Path | None = None

    def command(self, args: list[str]) -> list[str]:
        if self.directory is None:
            return args
        # Only the yt-dlp child uses the cached wheels. The server and
        # any running downloads keep their existing Python packages.
        return [args[0], "-I", "-X", "utf8", "-c", RUN_CACHED, str(self.directory), *args[3:]]


class YtDlpUpdater:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.marker = self.directory / "active.json"
        self._lock = Lock()
        self._last_error: str | None = None
        self._retry_at = 0.0
        bundled = YtDlpRelease(bundled_version())
        self.release = self._load_cached(bundled) or bundled

    def _load_cached(self, bundled: YtDlpRelease) -> YtDlpRelease | None:
        try:
            record = json.loads(self.marker.read_text(encoding="utf-8"))
            version = Version(record["version"])
            path = (self.directory / record["directory"]).resolve()
            if (path.parent == self.directory and path.name.startswith("release-")
                    and not version.is_prerelease and (bundled.version is None or version > Version(bundled.version))
                    and (path / "yt_dlp" / "__main__.py").is_file()
                    and any(Version(d.version) == version
                            for d in metadata.distributions(name="yt-dlp", path=[str(path)]))):
                return YtDlpRelease(str(version), path)
        except (OSError, ValueError, KeyError, TypeError):
            pass  # An interrupted or missing cache leaves the bundled package usable.
        return None

    @staticmethod
    def _pip(*args: str, timeout: int) -> str:
        # Ignore pip index overrides, mirror configuration and target settings.
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("PIP_")}
        env["PIP_CONFIG_FILE"] = os.devnull
        result = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-m", "pip",
             "--require-virtualenv", "--disable-pip-version-check", "--no-input",
             *args, "--index-url", PYPI, "--only-binary=:all:", "--timeout", "10", "--retries", "1"],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, check=True,
        )
        return result.stdout

    def _install(self, version: Version) -> YtDlpRelease:
        self.directory.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix="release-", dir=self.directory)).resolve()
        try:
            self._pip("install", "--ignore-installed", "--no-compile",
                      "--target", str(staged), f"{PACKAGE}=={version}", timeout=120)
            release = YtDlpRelease(str(version), staged)
            result = subprocess.run(
                release.command([sys.executable, "-m", "yt_dlp", "--ignore-config", "--version"]),
                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                errors="replace", check=True, timeout=15,
            )
            if Version(result.stdout.strip()) != version:
                raise YtDlpUpdateError("新版本启动检查未通过。")
            atomic_write_text(self.marker, json.dumps({"version": release.version, "directory": staged.name}))
            return release
        except Exception:
            if staged.parent == self.directory and staged.name.startswith("release-"):
                shutil.rmtree(staged, ignore_errors=True)
            raise

    def recover(self, attempted: YtDlpRelease, report: Callable[[str], None]) -> YtDlpRelease:
        """Share one update check and publish only a tested, newer stable release."""
        with self._lock:
            if self.release != attempted:
                return self.release
            if self._last_error and time.monotonic() < self._retry_at:
                raise YtDlpUpdateError(self._last_error)
            report("YouTube 播放器解析失败，正在检查 yt-dlp 更新")
            try:
                info = json.loads(self._pip("index", "versions", "yt-dlp", "--json", timeout=30))
                latest = Version(info["latest"])
                if latest.is_prerelease or (attempted.version and latest <= Version(attempted.version)):
                    raise YtDlpUpdateError(f"未找到比当前版本 {attempted.version} 更新的稳定版。")
                report(f"正在安装 yt-dlp {latest}")
                self.release = self._install(latest)
            except YtDlpUpdateError as exc:
                self._last_error = str(exc)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                logger.warning("yt-dlp automatic update failed: %s", type(exc).__name__)
                self._last_error = "自动更新 yt-dlp 失败，请检查本机网络后重试。"
            else:
                self._last_error = None
                logger.info("Updated yt-dlp to %s", latest)
                return self.release
            self._retry_at = time.monotonic() + CHECK_COOLDOWN_SECONDS
            raise YtDlpUpdateError(self._last_error)


@cache
def _desktop_updater() -> YtDlpUpdater:
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    identity = hashlib.sha256(os.fsencode(str(PROJECT_ROOT.resolve()).casefold())).hexdigest()[:16]
    return YtDlpUpdater(local / "StockScribe" / "yt-dlp" / identity)


def desktop_updater(settings: Settings) -> YtDlpUpdater | None:
    if (os.name == "nt" and settings.app_env == "local"
            and settings.host in {"127.0.0.1", "localhost", "::1"}
            and Path(sys.prefix).resolve() == (PROJECT_ROOT / ".venv-gpu").resolve()):
        return _desktop_updater()
    return None
