from __future__ import annotations

import json
import hashlib
import math
import re
import logging
import errno
import threading
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from http.cookiejar import Cookie
from pathlib import Path
from .local_credentials import protect

logger = logging.getLogger(__name__)
_SESSION_FILE_LOCK = threading.RLock()


def replace_session_file(source: Path, target: Path) -> None:
    """Support Windows redirected directories reporting EXDEV on same-dir rename.

    The fallback handles only encrypted blobs or non-secret enable markers.
    Serialize readers in this service and restore the previous file on failure.
    """
    with _SESSION_FILE_LOCK:
        try:
            os.replace(source, target)
            return
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
        payload = source.read_bytes()
        previous = target.read_bytes() if target.is_file() else None
        try:
            with target.open('wb') as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
        except Exception:
            if previous is not None:
                target.write_bytes(previous)
            else:
                target.unlink(missing_ok=True)
            raise

from .config import Settings


class YouTubeSessionError(RuntimeError):
    pass


class YouTubeSession:
    """Use only YouTube cookies supplied through an explicit browser connection."""

    def __init__(self, settings: Settings):
        self.settings = settings
        # Keep local credentials outside the OneDrive-backed project directory.
        identity = hashlib.sha256(str(settings.data_dir.resolve()).encode()).hexdigest()[:16]
        local_base = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData/Local')))
        self.local_directory = local_base / 'StockScribe' / 'credentials' / identity
        self.local_file = self.local_directory / 'youtube-session.bin'
        self.marker = (self.local_directory / 'enabled.json' if self.local_available
                       else settings.data_dir / ".credentials" / "youtube-session.json")

    @property
    def local_available(self) -> bool:
        return os.name == 'nt' and self.settings.app_env == 'local' and self.settings.host in {'127.0.0.1', 'localhost', '::1'}

    @property
    def available(self) -> bool:
        return self.local_available or bool(self.settings.youtube_browser_profile and self.settings.access_password.get_secret_value())

    @staticmethod
    def _imported_jar(rows):
        from yt_dlp.cookies import YoutubeDLCookieJar
        if not isinstance(rows, list) or not 1 <= len(rows) <= 500:
            raise YouTubeSessionError('未收到有效的 YouTube 登录会话')
        jar = YoutubeDLCookieJar()
        for row in rows:
            if not isinstance(row, dict):
                raise YouTubeSessionError('登录会话格式无效，请重新连接 Chrome')
            domain = row.get('domain', '')
            if not isinstance(domain, str):
                raise YouTubeSessionError('登录会话域名无效')
            host = domain.lstrip('.').lower()
            if not re.fullmatch(r'(?:[a-z0-9-]+\.)*youtube\.com', host):
                raise YouTubeSessionError('只接受 YouTube 的登录会话')
            name, value, path = row.get('name'), row.get('value'), row.get('path', '/')
            if (not isinstance(name, str) or not 1 <= len(name) <= 256
                or not isinstance(value, str) or len(value) > 16384
                or not isinstance(path, str) or not path.startswith('/') or len(path) > 2048
                or any(ord(c) < 32 or ord(c) == 127 for field in (name, value, path, domain) for c in field)):
                raise YouTubeSessionError('登录会话格式无效，请重新连接 Chrome')
            expiry = row.get('expirationDate')
            if expiry is not None and (isinstance(expiry, bool) or not isinstance(expiry, (int, float))
                                       or not math.isfinite(expiry) or expiry < 0):
                raise YouTubeSessionError('登录会话有效期无效')
            cookie = Cookie(version=0, name=name, value=value, port=None, port_specified=False,
                domain=domain.lower(), domain_specified=not row.get('hostOnly', False),
                domain_initial_dot=domain.startswith('.'), path=path, path_specified=True,
                secure=bool(row.get('secure', True)), expires=int(expiry) if expiry is not None else None,
                discard=expiry is None, comment=None, comment_url=None, rest={})
            if not cookie.is_expired():
                jar.set_cookie(cookie)
        if not any(c.name in {'SID','SAPISID','__Secure-1PSID','__Secure-3PSID'} and c.value for c in jar):
            raise YouTubeSessionError('未检测到 YouTube 登录。请在此 Chrome 用户中登录有频道会员资格的账号后重试')
        return jar

    def import_chrome(self, rows) -> dict:
        if not self.local_available:
            raise YouTubeSessionError('仅 Windows 本机服务支持 Chrome 连接')
        self._imported_jar(rows)
        fields = {'name', 'value', 'domain', 'path', 'secure', 'hostOnly', 'expirationDate'}
        payload = json.dumps([{k:v for k,v in row.items() if k in fields} for row in rows], ensure_ascii=False).encode('utf-8')
        if len(payload) > 512 * 1024:
            raise YouTubeSessionError('登录会话过大')
        stage = 'encrypt'
        try:
            encrypted = protect(payload)
            stage = 'directory'
            self.local_directory.mkdir(parents=True, exist_ok=True)
            stage = 'write'
            with tempfile.NamedTemporaryFile(dir=self.local_directory, delete=False) as file:
                temp = Path(file.name)
                file.write(encrypted)
            try:
                stage = 'replace'
                replace_session_file(temp, self.local_file)
            finally:
                temp.unlink(missing_ok=True)
            stage = 'activate'
            return self.connect()
        except YouTubeSessionError:
            raise
        except Exception as exc:
            # Only error type/codes, never payload, exception text or traceback.
            logger.warning('YouTube session save failed stage=%s type=%s errno=%s winerror=%s',
                           stage, type(exc).__name__, getattr(exc,'errno',None), getattr(exc,'winerror',None))
            raise YouTubeSessionError('无法安全保存本机登录会话，请重试连接') from None

    def _cookies(self):
        from yt_dlp.cookies import YoutubeDLCookieJar

        if not self.available:
            raise YouTubeSessionError("此部署尚未启用 YouTube 登录窗口")
        if self.local_available:
            try:
                with _SESSION_FILE_LOCK:
                    rows = json.loads(protect(self.local_file.read_bytes(), decrypt=True))
            except Exception:
                raise YouTubeSessionError('请打开“YouTube 连接”，连接已登录的 Chrome 会员账号') from None
            return self._imported_jar(rows)
        try:
            database = self.settings.youtube_browser_profile / "cookies.sqlite"
            version, rows = self._cookie_rows(database)
            result = YoutubeDLCookieJar()
            for host, name, value, path, expiry, secure in rows:
                if version >= 16 and expiry is not None:
                    expiry = int(expiry / 1000)
                cookie = Cookie(
                    version=0, name=name, value=value, port=None, port_specified=False,
                    domain=host, domain_specified=True, domain_initial_dot=host.startswith("."),
                    path=path, path_specified=True, secure=bool(secure), expires=expiry,
                    discard=expiry is None, comment=None, comment_url=None, rest={},
                )
                if not cookie.is_expired():
                    result.set_cookie(cookie)
        except Exception:
            # Never expose browser database errors or cookie values through the API/logs.
            raise YouTubeSessionError("还未读取到登录会话，请在登录窗口完成 YouTube 登录后重试") from None
        login_names = {"SID", "SAPISID", "__Secure-1PSID", "__Secure-3PSID"}
        if not any(cookie.name in login_names and cookie.value for cookie in result):
            raise YouTubeSessionError("尚未检测到有效的 YouTube 登录，请先在登录窗口登录，再点击保存连接")
        return result

    @staticmethod
    def _cookie_rows(database: Path):
        # Firefox may keep an exclusive SQLite lock for its entire lifetime.
        # Snapshot both the database and WAL without touching the live profile;
        # copying only the database misses a newly completed login. Check for
        # concurrent writes/checkpoints and retry rather than read a mixed copy.
        files = (database, database.with_name(database.name + "-wal"))

        def signatures():
            result = []
            for file in files:
                try:
                    stat = file.stat()
                    result.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
                except FileNotFoundError:
                    result.append(None)
            return result

        for _ in range(3):
            with tempfile.TemporaryDirectory(prefix="stockscribe-session-") as directory:
                before = signatures()
                if before[0] is None:
                    break
                try:
                    for source, signature in zip(files, before, strict=True):
                        if signature is not None:
                            target = Path(directory) / source.name
                            target.touch(mode=0o600)
                            shutil.copyfile(source, target)
                    if before != signatures():
                        continue
                    with closing(sqlite3.connect(Path(directory) / database.name)) as db:
                        version = db.execute("PRAGMA user_version").fetchone()[0]
                        rows = db.execute(
                            "SELECT host, name, value, path, expiry, isSecure FROM moz_cookies "
                            "WHERE host IN ('youtube.com', '.youtube.com') OR host LIKE '%.youtube.com'"
                        ).fetchall()
                        return version, rows
                except (OSError, sqlite3.DatabaseError):
                    continue
        raise YouTubeSessionError("登录会话正在保存，请稍后重试连接")

    def status(self) -> dict:
        enabled = self.available and self.marker.is_file()
        connected = False
        if enabled:
            try:
                self._cookies()
                connected = True
            except YouTubeSessionError:
                pass
        return {"available": self.available, "enabled": enabled, "connected": connected,
                "mode": 'chrome' if self.local_available else 'browser',
                "login_url": '/youtube-connect/' if self.local_available else '/youtube-login/'}

    def connect(self) -> dict:
        self._cookies()
        self.marker.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.marker.parent.chmod(0o700)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.marker.parent, delete=False) as file:
            temp = Path(file.name)
            json.dump({"enabled_at": datetime.now(timezone.utc).isoformat()}, file)
        try:
            replace_session_file(temp, self.marker)
        finally:
            temp.unlink(missing_ok=True)
        return self.status()

    def disconnect(self) -> dict:
        with _SESSION_FILE_LOCK:
            self.marker.unlink(missing_ok=True)
            if self.local_available:
                self.local_file.unlink(missing_ok=True)
        return self.status()

    @contextmanager
    def cookie_file(self):
        if not self.available or not self.marker.is_file():
            yield None
            return
        cookies = self._cookies()
        # A fresh snapshot follows browser cookie rotation. Each command gets a
        # private file, removed even if yt-dlp fails; no browser writes are needed.
        with tempfile.TemporaryDirectory(prefix="stockscribe-youtube-") as directory:
            target = Path(directory) / "cookies.txt"
            target.touch(mode=0o600)
            cookies.save(str(target), ignore_discard=True, ignore_expires=False)
            yield target
