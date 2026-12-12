"""One-use pairing for the explicitly installed YouTube-only Chrome connector."""
import json
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from .config import PROJECT_ROOT
from .youtube_session import YouTubeSessionError


def local_request(request: Request, session):
    if not session.local_available:
        raise HTTPException(404, '此部署未启用 Chrome 连接')
    host = request.headers.get('host', '').lower()
    allowed = {f'127.0.0.1:{session.settings.port}', f'localhost:{session.settings.port}'}
    origin = request.headers.get('origin')
    parsed = urlsplit(origin) if origin else None
    mutation = request.method not in {'GET', 'HEAD'}
    if (host not in allowed or mutation and (request.headers.get('sec-fetch-site') == 'cross-site'
        or parsed is not None and (parsed.scheme != 'http' or parsed.netloc.lower() != host))):
        raise HTTPException(403, '请从本机 StockScribe 页面发起连接')


class Pairings:
    def __init__(self):
        self.pending = {}
        self.lock = threading.Lock()

    def issue(self):
        with self.lock:
            now = time.monotonic()
            self.pending = {k:v for k,v in self.pending.items() if v > now}
            if len(self.pending) >= 4:
                self.pending.pop(next(iter(self.pending)))
            token = secrets.token_urlsafe(32)
            self.pending[token] = now + 300
            return token

    def consume(self, token):
        if not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9_-]{43}', token):
            return False
        with self.lock:
            return self.pending.pop(token, 0) > time.monotonic()


def register_youtube_bridge(app, session):
    pairings = Pairings()
    headers = {'Cache-Control':'no-store','X-Frame-Options':'DENY',
               'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'"}

    @app.get('/youtube-connect/', include_in_schema=False)
    def connection_page(request: Request):
        local_request(request, session)
        return FileResponse(PROJECT_ROOT/'frontend/dist/youtube-connect/index.html', headers=headers)

    @app.get('/api/youtube/connector-info', include_in_schema=False)
    def connector_info(request: Request):
        local_request(request, session)
        return {'directory':str(PROJECT_ROOT/'deploy/chrome-youtube-connector')}

    @app.post('/api/youtube/pair', include_in_schema=False)
    def begin_pairing(request: Request):
        local_request(request, session)
        return {'token':pairings.issue(), 'expires_in':300}

    @app.post('/api/youtube/chrome-session', include_in_schema=False)
    async def import_session(request: Request):
        if not session.local_available:
            raise HTTPException(404, '仅 Windows 本机支持 Chrome 连接')
        if request.headers.get('host', '').lower() != f'127.0.0.1:{session.settings.port}':
            raise HTTPException(403, '连接地址无效')
        # Parse manually: validation responses must never echo credential inputs.
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > 512 * 1024:
                raise HTTPException(413, '登录会话过大')
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError):
            raise HTTPException(400, '连接数据无效') from None
        if not isinstance(payload, dict) or not pairings.consume(payload.get('token')):
            raise HTTPException(403, '连接已过期或已使用，请回到连接页面重新点击连接')
        try:
            return session.import_chrome(payload.get('cookies'))
        except YouTubeSessionError as exc:
            raise HTTPException(409, str(exc)) from None
