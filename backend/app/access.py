from __future__ import annotations

import base64
import binascii
import secrets
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class AccessMiddleware:
    """Protect the UI, APIs and media before multipart uploads are parsed."""

    def __init__(self, app: ASGIApp, username: str, password: str):
        self.app = app
        self.username = username.encode("utf-8")
        self.password = password.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or (
            scope["path"] == "/api/health" and scope["method"] in {"GET", "HEAD"}
        ):
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        username, password = b"", b""
        try:
            scheme, token = headers.get("authorization", "").split(" ", 1)
            if scheme.lower() == "basic":
                username, password = base64.b64decode(token, validate=True).split(b":", 1)
        except (ValueError, binascii.Error):
            pass
        valid_user = secrets.compare_digest(username, self.username)
        valid_password = secrets.compare_digest(password, self.password)
        if not (valid_user and valid_password):
            response = JSONResponse(
                {"detail": "请输入网站访问账号和密码"}, status_code=401,
                headers={
                    "WWW-Authenticate": 'Basic realm="StockScribe", charset="UTF-8"',
                    "Cache-Control": "no-store",
                },
            )
            return await response(scope, receive, send)

        # Browsers reuse Basic credentials, so authenticated form uploads still
        # need an origin check. Clients without browser Origin remain supported.
        if scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = headers.get("origin")
            try:
                parsed = urlsplit(origin) if origin else None
                bad_origin = parsed is not None and (
                    parsed.scheme not in {"http", "https"}
                    or parsed.netloc.lower() != headers.get("host", "").lower()
                )
            except ValueError:
                bad_origin = True
            if bad_origin or headers.get("sec-fetch-site") == "cross-site":
                response = JSONResponse({"detail": "不允许跨站提交任务"}, status_code=403)
                return await response(scope, receive, send)

        async def private_send(message):
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers["Cache-Control"] = "private, no-store"
                response_headers["X-Content-Type-Options"] = "nosniff"
                response_headers["X-Frame-Options"] = "DENY"
            await send(message)

        await self.app(scope, receive, private_send)
