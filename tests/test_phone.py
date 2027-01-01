import asyncio
import json
import time

import aiohttp
import pytest
from tricontrol.phone.server import MAX_FAILURES, PhoneServer, parse_control


@pytest.fixture
def server():
    s = PhoneServer(port=0)
    s.start()
    yield s
    s.close()


def run(server, scenario, origin=None):
    base = f"http://127.0.0.1:{server.port}"

    async def go():
        async with aiohttp.ClientSession() as session:
            return await scenario(lambda: session.ws_connect(base + "/ws", headers={"Origin": origin or base}), session, base)
    return asyncio.run(asyncio.wait_for(go(), 10))


async def pair(connect, server):
    ws = await connect()
    await ws.send_json({"code": server.code})
    return ws, (await ws.receive_json())["token"]


@pytest.mark.parametrize("text", ["", "[]", "{", '{"x":1}', '{"drive":2}', '{"drive":NaN}', '{"drive":true}',
                                  '{"drive":"1"}', '{"grip":-0.1}', '{"stop":1}', '{"turn":1e999}'])
def test_rejects_bad_controls(text):
    with pytest.raises(ValueError):
        parse_control(text)


def test_controls_events_once_and_disconnect(server):
    async def go(connect, _s, _b):
        ws, _ = await pair(connect, server)
        await ws.send_json({"drive": .5, "grip": 1, "confirm": True})
        assert (await ws.receive_json())["stopped"] is True
        first, second = server.poll(), server.poll()
        assert first.valid and first.drive == .5 and first.grip == 1 and first.confirm and not second.confirm
        await ws.send_json({"stop": True})
        await ws.receive_json()
        await ws.close()
        await asyncio.sleep(.1)
        last = server.poll()
        assert last.stop and not last.valid and last.drive == 0
    run(server, go)


def test_silent_phone_goes_stale(server):
    async def go(connect, _s, _b):
        ws, _ = await pair(connect, server)
        await ws.send_json({"drive": 1})
        await ws.receive_json()
        await asyncio.sleep(.35)
        assert time.monotonic() - server.poll().stamp > .3
    run(server, go)


def test_code_once_token_reconnect_and_one_client(server):
    async def go(connect, _s, _b):
        ws, token = await pair(connect, server)
        for login, code in (({"code": server.code}, 4401), ({"token": token}, 4409)):
            other = await connect()
            await other.send_json(login)
            await other.receive()
            assert other.close_code == code
        await ws.close()
        await asyncio.sleep(.1)
        again = await connect()
        await again.send_json({"token": token})
        assert (await again.receive_json())["token"] == token
    run(server, go)


def test_lockout_after_wrong_codes(server):
    async def go(connect, _s, _b):
        wrong = "000000" if server.code != "000000" else "111111"
        for code in [wrong] * MAX_FAILURES + [server.code]:
            ws = await connect()
            await ws.send_json({"code": code})
            await ws.receive()
            assert ws.close_code == 4401
    run(server, go)


@pytest.mark.parametrize("bad", ['{"drive":9}', json.dumps({"drive": 0, "pad": "x" * 2000})])
def test_bad_or_large_message_closes(server, bad):
    async def go(connect, _s, _b):
        ws, _ = await pair(connect, server)
        await ws.send_str(bad)
        assert (await ws.receive()).type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
        await asyncio.sleep(.1)
        assert not server.poll().valid
    run(server, go)


def test_foreign_origin_refused_and_page_served(server):
    async def go(connect, session, base):
        with pytest.raises(aiohttp.WSServerHandshakeError):
            await connect()
        async with session.get(base) as r:
            assert r.status == 200 and "STOP" in await r.text()
    run(server, go, origin="http://evil.example")


def test_busy_port_reports_error(server):
    other = PhoneServer(port=server.port)
    with pytest.raises(RuntimeError):
        other.start()
