"""Phone joystick page and WebSocket server, running in its own thread.

Traffic is plain HTTP, so `--lan` is only for a network you trust.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import math
import secrets
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from ..contracts import ControlIntent, Source

AXES = ("drive", "turn", "arm_x", "arm_y", "arm_z")
EVENTS = ("stop", "confirm", "resume", "repeat")
MAX_MESSAGE = 1024
MAX_FAILURES = 5
PAGE = Path(__file__).with_name("page.html")


def parse_control(text: str) -> dict:
    """Return validated fields, or raise ValueError."""
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) - {*AXES, *EVENTS, "grip"}:
        raise ValueError("unexpected fields")
    out: dict = {}
    for key in (*AXES, "grip"):
        value = data.get(key)
        if value is None:
            continue
        low = 0.0 if key == "grip" else -1.0
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or not low <= value <= 1.0:
            raise ValueError(f"bad {key}")
        out[key] = float(value)
    for key in EVENTS:
        if not isinstance(data.get(key, False), bool):
            raise ValueError(f"bad {key}")
        out[key] = data.get(key, False)
    return out


class PhoneServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8780) -> None:
        self.host, self.port = host, port
        self.code = f"{secrets.randbelow(10**6):06d}"
        self._token: str | None = None
        self._failures = 0
        self._client: web.WebSocketResponse | None = None
        self._lock = threading.Lock()
        self._fields: dict = {}
        self._stamp = 0.0
        self._events: set[str] = set()
        self._status = {"stopped": True, "reason": "starting", "active": "hand"}
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="phone", daemon=True)

    # Called from the app thread
    def start(self) -> None:
        self._thread.start()
        self._ready.wait(5)
        if self._error:
            raise RuntimeError(f"phone server could not start: {self._error}")

    def close(self) -> None:
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(5)

    def poll(self) -> ControlIntent:
        """Latest control state. Button presses are delivered exactly once."""
        with self._lock:
            events, self._events = self._events, set()
            if self._client is None:
                # A stop pressed just before the link dropped must still count.
                return ControlIntent(Source.PHONE, time.monotonic(), valid=False, stop="stop" in events)
            stamp = time.monotonic() if events else self._stamp
            return ControlIntent(Source.PHONE, stamp, **self._fields, **{e: True for e in events})

    def publish(self, stopped: bool, reason: str | None, active: Source, **extra) -> None:
        """Extra fields: table, box, total (counts) and repeating."""
        with self._lock:
            self._status = {"stopped": stopped, "reason": reason, "active": active.value, **extra}

    # Server thread
    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        runner = None
        try:
            app = web.Application()
            app.add_routes([web.get("/", self._page), web.get("/ws", self._ws)])
            runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
            self._loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, self.host, self.port)
            self._loop.run_until_complete(site.start())
            self.port = site._server.sockets[0].getsockname()[1]
            self._ready.set()
            self._loop.run_forever()
        except OSError as exc:
            self._error = exc
            self._ready.set()
        finally:
            if runner:
                self._loop.run_until_complete(runner.cleanup())
            self._loop.close()

    async def _page(self, _request: web.Request) -> web.Response:
        return web.Response(text=PAGE.read_text(), content_type="text/html", headers={
            "Cache-Control": "no-store", "X-Frame-Options": "DENY",
            "Content-Security-Policy":
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self' ws:"})

    def _login(self, text: str) -> bool:
        if self._failures >= MAX_FAILURES:
            return False
        try:
            data = json.loads(text)
            code, token = str(data.get("code", "")), str(data.get("token", ""))
        except (ValueError, AttributeError):
            code = token = ""
        if self._token is None:
            ok = hmac.compare_digest(code.encode(), self.code.encode())
        else:  # the code works once; a reconnect needs the token it was exchanged for
            ok = hmac.compare_digest(token.encode(), self._token.encode())
        if not ok:
            self._failures += 1
            return False
        self._failures = 0
        self._token = self._token or secrets.token_urlsafe(24)
        return True

    async def _ws(self, request: web.Request) -> web.StreamResponse:
        if urlsplit(request.headers.get("Origin", "")).netloc != request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=MAX_MESSAGE, heartbeat=5)
        await ws.prepare(request)
        try:
            first = await ws.receive(timeout=10)
        except asyncio.TimeoutError:
            await ws.close()
            return ws
        if first.type != WSMsgType.TEXT or not self._login(first.data):
            await ws.close(code=4401, message=b"wrong code")
            return ws
        if self._client is not None:
            await ws.close(code=4409, message=b"another phone is connected")
            return ws
        with self._lock:
            self._client, self._fields, self._stamp = ws, {}, time.monotonic()
        try:
            await ws.send_json({"token": self._token})
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    break
                try:
                    fields = parse_control(message.data)
                except (ValueError, RecursionError):
                    await ws.close(code=4400, message=b"bad message")
                    break
                events = {e for e in EVENTS if fields.pop(e)}
                with self._lock:
                    self._fields, self._stamp = fields, time.monotonic()
                    self._events |= events
                    status = dict(self._status)
                await ws.send_json(status)
        except ConnectionError:
            pass
        finally:
            with self._lock:
                self._client, self._fields = None, {}
                self._events &= {"stop"}
        return ws


def lan_address() -> str:
    """This Mac's address on the local network. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"
