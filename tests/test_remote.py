"""The internet link (remote.py): its encryption, its web server and the
handshake that keeps out whoever hasn't the key, the devices let in by
whoever is at the computer (devices.py), cloudflared's quick tunnel (played
here by a stand-in that prints what the real one does), and /link."""

import base64
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect

from tomo import devices as tomo_devices
from tomo import phone, remote
from tomo.devices import Devices
from tomo.events import Chat, ChatLine, Role
from tomo.slash import Slash

from test_phone import Client, requests

KEY = bytes(range(32))
CLIENT_NONCE = bytes(range(0x20, 0x30))
SERVER_NONCE = bytes(range(0x30, 0x40))
# The same numbers are in android/…/CryptoTest.kt, and the page is checked against them here too.
TO_SERVER = "5d825df4ef044c8b029a6c8308e55b5a05d39851febee39622a9136fd0840bb6"
TO_CLIENT = "72bf2645620d0ad55896e004a66b216ee4ed3901b3f49cd76588fd79e5f2c803"
HELLO = b'{"type":"hello","device":"test","version":1}'
HELLO_FRAME = ("b1a745f4dfc417568bece357b22337a7d4f98a4dd770f1efe2f6988cd1a8bad03d20defe642c4d1c57222751fd16ddd5"
               "3f26c7c3c38c12a1374b671f3f")
ADDRESS = "https://tube-brave-first-mai.trycloudflare.com"
LINK = ADDRESS + "/#k=AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"


# ---- the encryption ------------------------------------------------------------------------------


def test_hkdf_is_rfc_5869():
    okm = remote.hkdf(bytes([0x0B] * 22), bytes(range(13)), bytes(range(0xF0, 0xFA)), 42)
    assert okm.hex() == ("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf3400"
                         "7208d5b887185865")


def test_the_keys_and_a_sealed_message_are_as_the_other_ends_have_them():
    to_server, to_client = remote.session_keys(KEY, CLIENT_NONCE, SERVER_NONCE)
    assert (to_server.hex(), to_client.hex()) == (TO_SERVER, TO_CLIENT)
    assert remote.Sealer(to_server).seal(HELLO) == [bytes.fromhex(HELLO_FRAME)]
    assert remote.Opener(to_server).open(bytes.fromhex(HELLO_FRAME)) == HELLO


def test_a_long_message_goes_in_pieces_and_comes_out_whole():
    to_server, _ = remote.session_keys(KEY, CLIENT_NONCE, SERVER_NONCE)
    sealer, opener = remote.Sealer(to_server), remote.Opener(to_server)
    message = os.urandom(remote.CHUNK * 2 + 5)
    frames = sealer.seal(message)
    assert len(frames) == 3
    assert [opener.open(f) for f in frames] == [None, None, message]
    for size in (0, remote.CHUNK):  # nothing, and exactly one piece
        message = os.urandom(size)
        assert [opener.open(f) for f in sealer.seal(message)] == [message]


def test_a_message_sealed_otherwise_doesnt_open():
    to_server, to_client = remote.session_keys(KEY, CLIENT_NONCE, SERVER_NONCE)
    first, second = remote.Sealer(to_server).seal(b"one"), remote.Sealer(to_server).seal(b"one")
    with pytest.raises(InvalidTag):  # the other direction's key
        remote.Opener(to_client).open(first[0])
    opener = remote.Opener(to_server)
    assert opener.open(first[0]) == b"one"
    with pytest.raises(InvalidTag):  # the same message again
        opener.open(second[0])
    sealer = remote.Sealer(to_server)
    a, b = sealer.seal(b"a")[0], sealer.seal(b"b")[0]
    with pytest.raises(InvalidTag):  # out of order
        remote.Opener(to_server).open(b)
    changed = bytearray(a)
    changed[3] ^= 1
    with pytest.raises(InvalidTag):
        remote.Opener(to_server).open(bytes(changed))
    with pytest.raises(ValueError):
        remote.Opener(to_server, limit=10).open(remote.Sealer(to_server).seal(b"x" * 11)[0])


def test_the_link_carries_the_key_after_the_hash():
    assert remote.make_link(ADDRESS, KEY) == LINK
    assert remote.parse_link(LINK) == (ADDRESS, KEY)
    assert remote.parse_link(ADDRESS + "/") is None
    assert remote.parse_link(ADDRESS + "/#k=short") is None
    assert remote.parse_link("not a link") is None


# ---- the web server --------------------------------------------------------------------------------


def websocket(where: int | str):
    """A WebSocket to the server's /link — on this computer (its port), or
    at an address (wss://…/link) — entered, as websockets wants it."""
    url = where if isinstance(where, str) else f"ws://127.0.0.1:{where}/link"
    return ws_connect(url, compression=None, max_size=None, open_timeout=20).__enter__()


def device_id() -> str:
    """A device's own ID, as the app and the page make one."""
    return base64.urlsafe_b64encode(os.urandom(32)).rstrip(b"=").decode()


class WebClient:
    """A phone or a browser on the internet link, as it's done there: a
    device of its own (``device_id``), unless it's given one."""

    def __init__(self, where: int | str, key: bytes, hello: bool = True, name: str = "test",
                 device: str | None = None, kind: str = "app") -> None:
        self.ws = websocket(where)
        mine = os.urandom(remote.NONCE_BYTES)
        self.ws.send(mine)
        theirs = self.ws.recv(timeout=20)
        to_server, to_client = remote.session_keys(key, mine, theirs)
        self.sealer, self.opener = remote.Sealer(to_server), remote.Opener(to_client)
        self.got: list[dict] = []
        self.device = device or device_id()
        if hello:
            self.send(type="hello", device=name, device_id=self.device, kind=kind, version=1)

    def send(self, **message) -> None:
        for frame in self.sealer.seal(json.dumps(message).encode("utf-8")):
            self.ws.send(frame)

    def next(self, kind: str, timeout: float = 5.0) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            for i, message in enumerate(self.got):
                if message["type"] == kind:
                    return self.got.pop(i)
            left = deadline - time.monotonic()
            if left <= 0:
                raise AssertionError(f"no {kind!r}; got {[m['type'] for m in self.got]}")
            message = self.opener.open(self.ws.recv(timeout=left))
            if message is not None:
                self.got.append(json.loads(message))

    def closed_with(self, timeout: float = 5.0) -> int | None:
        """How the server closed the link (its close code)."""
        try:
            while True:
                self.ws.recv(timeout=timeout)
        except ConnectionClosed as e:
            return e.rcvd.code if e.rcvd is not None else None

    def nothing_but(self, kinds: set[str], seconds: float) -> None:
        """For these seconds, nothing comes but messages of these kinds."""
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            try:
                message = self.opener.open(self.ws.recv(timeout=left))
            except TimeoutError:
                return
            if message is not None:
                got = json.loads(message)
                assert got["type"] in kinds, got
                self.got.append(got)

    def close(self) -> None:
        self.ws.close()


def let_in(devices: Devices) -> Devices:
    """Whoever asks is let in at once (not remembered), as if by whoever is
    at the computer: for the tests that aren't about asking."""

    def answer() -> None:
        for request in devices.waiting():
            devices.answer(request, True, False)

    devices.watch(answer)
    return devices


@pytest.fixture
def served():
    link = phone.Link("Tomo", listen=None).start()
    server = remote.Server(link, KEY, let_in(Devices()))
    yield link, server
    server.close()
    link.close()


@pytest.fixture
def asking(tmp_path):
    """The server, with no one answering but the test: (link, server, devices)."""
    link = phone.Link("Tomo", listen=None).start()
    devices = Devices(tmp_path / "devices.json")
    server = remote.Server(link, KEY, devices)
    yield link, server, devices
    server.close()
    link.close()


def fetch(port: int, path: str):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_the_page_is_served_with_a_policy_that_lets_only_its_own_script_run(served):
    _, server = served
    status, headers, body = fetch(server.port, "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert body == remote.page() and b"\r" not in body
    script = re.search(rb"<script>(.*?)</script>", body, re.S).group(1)
    digest = base64.b64encode(hashlib.sha256(script).digest()).decode()
    policy = headers["Content-Security-Policy"]
    assert f"script-src 'sha256-{digest}'" in policy and "connect-src 'self'" in policy
    assert headers["Referrer-Policy"] == "no-referrer" and headers["Cache-Control"] == "no-store"
    assert fetch(server.port, "/elsewhere")[0] == 404
    assert fetch(server.port, "/link")[0] in (400, 426)  # a WebSocket only


def test_the_page_from_a_windows_checkout_is_read_as_a_browser_reads_it(tmp_path, monkeypatch):
    windows = tmp_path / "remote.html"  # git on Windows may check it out with "\r\n"
    windows.write_bytes(remote.PAGE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    lf = remote.page()
    monkeypatch.setattr(remote, "PAGE", windows)
    assert remote.page() == lf and remote.page_policy(remote.page()) == remote.page_policy(lf)


def test_with_the_key_a_phone_gets_in_and_talks_as_over_bluetooth(served):
    link, server = served
    link.observe(Chat(ChatLine(Role.USER, "I have cheese", at_ms=1)))
    client = WebClient(server.port, KEY)
    hello = client.next("hello")
    assert (hello["app"], hello["name"]) == ("tomo", "Tomo")
    assert [line["text"] for line in client.next("transcript")["lines"]] == ["I have cheese"]
    assert not any(m["type"] == "remote" for m in client.got)  # the link: for Bluetooth only
    got = requests(link, "connected")
    assert got[-1]["name"] == "test"
    client.send(type="say", text="Do I have cheese?", pictures=[])
    said = requests(link, "say")[-1]
    assert said["text"] == "Do I have cheese?"
    link.observe(Chat(ChatLine(Role.ASSISTANT, "Yes, on the first of April.", at_ms=2)))
    assert client.next("line")["text"] == "Yes, on the first of April."
    client.send(type="ping")
    client.next("pong")
    client.close()
    assert requests(link, "disconnected")[-1]["type"] == "disconnected"


def test_a_long_message_comes_through_in_pieces(served, tmp_path, monkeypatch):
    from tomo import attachments

    monkeypatch.setattr(attachments, "pasted_dir", lambda: tmp_path / "pasted")
    link, server = served
    client = WebClient(server.port, KEY)
    client.next("hello")
    picture = os.urandom(300_000)  # a few pieces of CHUNK, base64'd
    client.send(type="say", text="look", pictures=[base64.b64encode(picture).decode()])
    said = requests(link, "say")[-1]
    assert said["text"] == "look" and said["images"][0].read_bytes() == picture
    client.close()


def test_without_the_key_nothing_gets_in_and_the_phone_in_use_stays(served):
    link, server = served
    good = WebClient(server.port, KEY)
    good.next("hello")
    requests(link, "connected")
    wrong = WebClient(server.port, bytes(32))
    assert wrong.closed_with() == remote.WRONG_KEY
    silent = websocket(server.port)
    silent.send("text, not a nonce")
    with pytest.raises(ConnectionClosed):
        silent.recv(timeout=5)
    assert not [r for r in link.commands() if r["type"] == "connected"]
    link.observe(Chat(ChatLine(Role.ASSISTANT, "still here", at_ms=3)))
    assert good.next("line")["text"] == "still here"
    good.close()


def test_a_new_phone_takes_over_and_the_one_before_is_told(served):
    _link, server = served
    first = WebClient(server.port, KEY)
    first.next("hello")
    second = WebClient(server.port, KEY)
    second.next("hello")
    assert first.next("bye")["reason"] == "elsewhere"
    second.close()


def test_a_new_key_lets_go_of_whoever_came_with_the_old_one(served):
    link, server = served
    client = WebClient(server.port, KEY)
    client.next("hello")
    server.rekey(bytes(range(1, 33)))
    assert client.next("bye")["reason"] == "closed"
    assert WebClient(server.port, KEY).closed_with() == remote.WRONG_KEY
    renewed = WebClient(server.port, bytes(range(1, 33)))
    renewed.next("hello")
    renewed.close()


def test_a_phone_on_bluetooth_is_given_the_link():
    listener = phone.TcpListener()
    link = phone.Link("Tomo", listen=lambda name: listener).start()
    try:
        link.set_remote(LINK)
        client = Client(listener.address)
        assert client.next("remote")["link"] == LINK
        link.set_remote(None)
        assert client.next("remote")["link"] is None
        client.close()
    finally:
        link.close()


# ---- the devices let in -------------------------------------------------------------------------


def wait_for_request(devices: Devices, count: int = 1):
    """The requests waiting, once there are ``count`` of them."""
    return wait_for(lambda: len(got := devices.waiting()) == count and got)


def test_a_new_device_waits_until_its_let_in_and_a_remembered_one_isnt_asked_again(asking, tmp_path):
    link, server, devices = asking
    client = WebClient(server.port, KEY, name="Pixel 8")
    client.next("waiting")
    (request,) = wait_for_request(devices)
    assert (request.device.name, request.device.kind, request.device.what) == ("Pixel 8", "app", "Tomo's app")
    assert client.device not in request.device.key  # only a hash of its ID is kept
    client.send(type="ping")
    client.next("pong")  # the link stays alive while it waits
    client.send(type="say", text="let me in", pictures=[])
    client.send(type="new_chat")
    client.nothing_but({"pong"}, 0.5)
    assert not [r for r in link.commands() if r["type"] in ("say", "new_chat", "connected")]  # nothing reaches Tomo
    devices.answer(request, True, remember=True)
    assert client.next("hello")["name"] == "Tomo"
    assert requests(link, "connected")[-1]["name"] == "Pixel 8"
    client.close()
    requests(link, "disconnected")
    kept = json.loads((tmp_path / "devices.json").read_text(encoding="utf-8"))
    (entry,) = kept["devices"]
    assert entry["name"] == "Pixel 8" and entry["allow"] is True and client.device not in json.dumps(kept)
    again = WebClient(server.port, KEY, name="Pixel 8", device=client.device)
    assert again.next("hello")["name"] == "Tomo"
    assert "waiting" not in [m["type"] for m in again.got] and devices.waiting() == []
    again.close()
    # Remembered after Tomo starts again, too.
    assert Devices(tmp_path / "devices.json").choice(request.device) is True


def test_a_device_turned_away_is_told_and_may_ask_again_unless_that_was_remembered(asking):
    link, server, devices = asking
    client = WebClient(server.port, KEY, name="Stranger")
    client.next("waiting")
    devices.answer(wait_for_request(devices)[0], False, remember=False)
    assert client.next("bye")["reason"] == "denied"
    assert client.closed_with() == 1000
    again = WebClient(server.port, KEY, name="Stranger", device=client.device)
    again.next("waiting")  # turned away just that once: it may ask again
    devices.answer(wait_for_request(devices)[0], False, remember=True)
    assert again.next("bye")["reason"] == "denied"
    third = WebClient(server.port, KEY, name="Stranger", device=client.device)
    assert third.next("bye")["reason"] == "denied"  # at once, without asking
    assert "waiting" not in [m["type"] for m in third.got] and devices.waiting() == []
    assert not [r for r in link.commands() if r["type"] == "connected"]


def test_let_in_without_remembering_lasts_until_tomo_closes(asking, tmp_path):
    _link, server, devices = asking
    client = WebClient(server.port, KEY, name="Friend's phone")
    devices.answer(wait_for_request(devices)[0], True, remember=False)
    client.next("hello")
    client.close()
    again = WebClient(server.port, KEY, name="Friend's phone", device=client.device)
    again.next("hello")  # still let in: Tomo hasn't closed
    again.close()
    assert not (tmp_path / "devices.json").exists()  # nothing kept for after
    assert Devices(tmp_path / "devices.json").known() == []


def test_with_no_answer_in_time_the_device_is_told_so(asking, monkeypatch):
    monkeypatch.setattr(remote, "ASK_SECS", 1.0)
    _link, server, devices = asking
    client = WebClient(server.port, KEY)
    client.next("waiting")
    assert client.next("bye", timeout=5)["reason"] == "unanswered"
    assert devices.waiting() == []


def test_a_device_that_goes_while_waiting_takes_its_request_with_it(asking):
    _link, server, devices = asking
    client = WebClient(server.port, KEY)
    client.next("waiting")
    request = wait_for_request(devices)[0]
    client.close()
    wait_for(lambda: devices.waiting() == [])
    devices.answer(request, True, remember=True)  # too late: nothing comes of it
    assert devices.known() == []


def test_the_same_device_asking_again_replaces_its_request(asking):
    _link, server, devices = asking
    first = WebClient(server.port, KEY, name="Chrome on Android", kind="browser")
    first.next("waiting")
    wait_for_request(devices)
    second = WebClient(server.port, KEY, name="Chrome on Android", kind="browser", device=first.device)
    second.next("waiting")
    assert first.next("bye")["reason"] == "elsewhere"
    (request,) = wait_for_request(devices)
    assert request.device.kind == "browser" and request.device.what == "a browser"
    devices.answer(request, True, remember=False)
    second.next("hello")
    second.close()


def test_only_a_few_wait_at_once(asking):
    _link, server, devices = asking
    waiting = [WebClient(server.port, KEY, name=f"phone {i}") for i in range(tomo_devices.MAX_ASKING)]
    for client in waiting:
        client.next("waiting")
    wait_for_request(devices, tomo_devices.MAX_ASKING)
    assert WebClient(server.port, KEY, name="one too many").closed_with() == 1013  # try again later
    for client in waiting:
        client.close()


def test_a_new_key_or_closing_tells_the_ones_waiting(asking):
    _link, server, devices = asking
    client = WebClient(server.port, KEY)
    client.next("waiting")
    wait_for_request(devices)
    server.rekey(bytes(range(1, 33)))
    assert client.next("bye")["reason"] == "closed"
    other = WebClient(server.port, bytes(range(1, 33)))
    other.next("waiting")
    server.close()
    assert other.next("bye")["reason"] == "closed"
    wait_for(lambda: devices.waiting() == [])


def test_a_hello_without_a_device_id_is_turned_away(asking):
    link, server, devices = asking
    old = WebClient(server.port, KEY, hello=False)
    old.send(type="hello", device="an old app", version=1)
    assert old.closed_with() == remote.NO_DEVICE_ID
    short = WebClient(server.port, KEY, device="tooshort")
    assert short.closed_with() == remote.NO_DEVICE_ID
    assert devices.waiting() == [] and not link.commands()


def test_a_device_named_like_one_let_in_before_is_pointed_out(asking):
    _link, server, devices = asking
    mine = WebClient(server.port, KEY, name="Pixel 8")
    devices.answer(wait_for_request(devices)[0], True, remember=True)
    mine.next("hello")
    other = WebClient(server.port, KEY, name="PIXEL\u200b 8")
    other.next("waiting")
    (request,) = wait_for_request(devices)
    assert request.lookalike and request.device.name == "PIXEL 8"
    devices.answer(request, False, remember=False)
    other.next("bye")
    mine.close()


def test_a_browsers_choice_lasts_while_the_address_does(tmp_path):
    devices = Devices(tmp_path / "devices.json")
    devices.moved("https://one.trycloudflare.com")
    browser = tomo_devices.Device.from_hello({"device_id": device_id(), "device": "Firefox on Linux",
                                              "kind": "browser"})
    app = tomo_devices.Device.from_hello({"device_id": device_id(), "device": "Pixel 8"})
    for device in (browser, app):
        devices.answer(devices.ask(device), True, remember=True)
    assert devices.choice(browser) is True and devices.choice(app) is True
    kept = json.loads((tmp_path / "devices.json").read_text(encoding="utf-8"))["devices"]
    assert [e["name"] for e in kept] == ["Pixel 8"]  # a browser's ID wouldn't outlive the address
    devices.moved("https://one.trycloudflare.com")  # /link new: the same address
    assert devices.choice(browser) is True
    devices.moved("https://two.trycloudflare.com")
    assert devices.choice(browser) is None and devices.choice(app) is True


def test_a_devices_id_and_name_are_checked(tmp_path):
    good = device_id()
    device = tomo_devices.Device.from_hello({"device_id": good, "device": "  Pixel\n 8 " + "x" * 200})
    assert device.name.startswith("Pixel 8 x") and len(device.name) == tomo_devices.NAME_LIMIT
    # What doesn't show is left out: a name can't pass for another by it.
    for sly in ("Pixel\u200b 8", "Pixel 8\u202e", "\u2066Pixel 8\u2069", "Ｐｉｘｅｌ 8", "Pixel\x00 8"):
        assert tomo_devices.Device.from_hello({"device_id": good, "device": sly}).name == "Pixel 8", sly
    assert tomo_devices.Device.from_hello({"device_id": good, "device": "Телефонът на Ани"}).name == "Телефонът на Ани"
    assert device.key == hashlib.sha256(good.encode()).hexdigest() and device.kind == "app"
    assert tomo_devices.Device.from_hello({"device_id": good}).name == "A device"
    for bad in (None, 42, "", "short", "spaces are not base64url" * 2, "x" * 129):
        assert tomo_devices.Device.from_hello({"device_id": bad}) is None
    (tmp_path / "devices.json").write_text("{not json", encoding="utf-8")
    assert Devices(tmp_path / "devices.json").known() == []  # a damaged file: nothing remembered
    (tmp_path / "devices.json").write_text(json.dumps({"devices": [{"id_sha256": "nope", "allow": True}, {}]}),
                                           encoding="utf-8")
    assert Devices(tmp_path / "devices.json").known() == []


def test_link_devices_lists_them_and_forget_lets_one_go(asking):
    link, server, devices = asking

    class Remote:  # what /link uses of remote.Remote, around this server
        forget = remote.Remote.forget

        def __init__(self):
            self.link, self.devices = link, devices

        def watch(self, _callback):
            pass

    s = Slash(None, lambda e: None, lambda w: None, remote=Remote())
    assert "No device has asked" in s.run("/link devices")
    assert "no devices to forget" in s.run("/link forget 1")
    client = WebClient(server.port, KEY, name="Pixel 8")
    devices.answer(wait_for_request(devices)[0], True, remember=True)
    client.next("hello")
    stranger = WebClient(server.port, KEY, name="Stranger")
    devices.answer(wait_for_request(devices)[0], False, remember=True)
    stranger.next("bye")
    listed = s.run("/link devices")
    assert "1. Pixel 8 (Tomo's app): let in, remembered; last here " in listed
    assert "2. Stranger (Tomo's app): turned away, remembered" in listed
    assert "takes a number" in s.run("/link forget 3")
    assert "Forgot Pixel 8" in s.run("/link forget 1")
    assert client.next("bye")["reason"] == "denied"  # let go: it's no longer let in
    again = WebClient(server.port, KEY, name="Pixel 8", device=client.device)
    again.next("waiting")  # asked about again
    again.close()
    assert "Forgot Stranger" in s.run("/link forget all")
    assert devices.known() == []


# ---- cloudflared ---------------------------------------------------------------------------------

# What cloudflared prints, as it did here (2026.12.0) — then, as it does once
# Cloudflare's edge answers, the connection that makes the address work.
STARTED = """\
2026-12-15T09:27:02Z INF Thank you for trying Cloudflare Tunnel. Doing so, without a Cloudflare account, is a quick way to experiment and try it out.
2026-12-15T09:27:02Z INF Requesting new quick Tunnel on trycloudflare.com...
2026-12-15T09:27:05Z INF +--------------------------------------------------------------------------------------------+
2026-12-15T09:27:05Z INF |  Your quick Tunnel has been created! Visit it at (it may take some time to be reachable):  |
2026-12-15T09:27:05Z INF |  https://tube-brave-first-mai.trycloudflare.com                                            |
2026-12-15T09:27:05Z INF +--------------------------------------------------------------------------------------------+
2026-12-15T09:27:05Z INF Version 2026.12.0 (Checksum 55a73f40dfac9bee4a3bde83d8e8ff9364ba35816c4921adca949dc4fb9ba3ef)
2026-12-15T09:27:05Z ERR Failed to fetch features, default to disable error="lookup cfd-features.argotunnel.com: no such host"
2026-12-15T09:27:05Z INF Starting metrics server on 127.0.0.1:20241/metrics
"""
REGISTERED = ("2026-12-15T09:27:06Z INF Registered tunnel connection connIndex=0 "
              "connection=6ba8f558-94ec-414a-87f6-bbd31c6f4474 event=0 ip=198.41.200.13 location=fra08 protocol=quic")
REFUSED = "quick tunnel provisioning failed with status 429: [10000] Tunnelstore request failed"

FAKE = '''\
import os, sys, time
with open(os.environ["FAKE_ARGS"], "a", encoding="utf-8") as out:
    out.write(" ".join(sys.argv[1:]) + "\\n")
mode = os.environ.get("FAKE_MODE", "up")
print({started!r}, end="", flush=True)
if mode == "refused":
    print({refused!r}, flush=True)
    sys.exit(1)
time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
print({registered!r}, flush=True)
while True:
    time.sleep(0.2)
'''.format(started=STARTED, refused=REFUSED, registered=REGISTERED)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_cloudflared.py"
    script.write_text(FAKE, encoding="utf-8")
    args = tmp_path / "args.txt"
    monkeypatch.setenv("FAKE_ARGS", str(args))
    monkeypatch.setattr(remote, "answers", lambda address: None)  # its address isn't a real one
    return [sys.executable, str(script)], args


def wait_for(check, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if got := check():
            return got
        time.sleep(0.02)
    raise AssertionError("it didn't happen")


def test_trouble_is_read_from_what_cloudflared_prints():
    assert remote.trouble(REFUSED) == REFUSED
    assert "too many requests" in remote.plainly(remote.trouble(REFUSED))
    lines = STARTED.splitlines()
    assert remote.trouble(lines[1]) is None  # just news
    # through Go's own log (no level), as it starts on Linux: news too
    assert remote.trouble("2026/12/15 10:21:47 failed to sufficiently increase receive buffer size (was: 1024 "
                          "kiB, wanted: 7168 kiB, got: 2048 kiB). See https://github.com/quic-go/quic-go/wiki/"
                          "UDP-Buffer-Sizes for details.") is None
    assert remote.trouble(lines[7]) == "lookup cfd-features.argotunnel.com: no such host"
    assert remote.ADDRESS.search(lines[4]).group(0) == ADDRESS
    assert remote.UP in REGISTERED


def test_the_tunnel_opens_and_the_link_is_given_out(tmp_path, fake):
    command, args = fake
    link = phone.Link("Tomo", listen=None).start()
    told = []
    r = remote.Remote(link, tmp_path, tmp_path / "bin", program=lambda: command)
    r.watch(told.append)
    let_in(r.devices)
    try:
        r.start()
        state = wait_for(lambda: (s := r.state()).link and s)
        address, key = remote.parse_link(state.link)
        assert address == ADDRESS and len(key) == remote.KEY_BYTES
        assert link.remote == state.link  # for a phone on Bluetooth
        ran = args.read_text(encoding="utf-8").split()
        assert ran[:3] == ["tunnel", "--no-autoupdate", "--grace-period"]
        assert ran[ran.index("--url") + 1] == f"http://127.0.0.1:{r.server.port}"
        assert Path(ran[ran.index("--config") + 1]).read_text(encoding="utf-8") == "no-autoupdate: true\n"
        client = WebClient(r.server.port, key)  # as Cloudflare would carry it
        client.next("hello")
        old = state.link
        r.renew()
        assert client.next("bye")["reason"] == "closed"
        assert r.state().link != old and r.state().link.startswith(ADDRESS + "/#k=")
        assert link.remote == r.state().link
        process = r.tunnel.process
    finally:
        r.stop()
        link.close()
    assert process.poll() is not None  # cloudflared ends with the link
    assert r.state() == remote.State(False) and link.remote is None
    assert told[-1] == remote.State(False) and any(s.link for s in told)


def test_a_tunnel_that_cloudflare_refuses_is_tried_again_and_says_why(tmp_path, fake, monkeypatch):
    command, args = fake
    monkeypatch.setenv("FAKE_MODE", "refused")
    monkeypatch.setattr(remote, "RETRY_SECS", (0.3, 0.3))
    link = phone.Link("Tomo", listen=None).start()
    r = remote.Remote(link, tmp_path, tmp_path / "bin", program=lambda: command)
    try:
        r.start()
        state = wait_for(lambda: (s := r.state()).retry_in and s)
        assert state.on and state.link is None and "too many requests" in state.problem
        wait_for(lambda: len(args.read_text(encoding="utf-8").splitlines()) >= 2)  # tried again
    finally:
        r.stop()
        link.close()


def test_the_link_is_handed_out_once_its_address_answers(tmp_path, fake, monkeypatch):
    command, _ = fake
    asked = []

    def answers(address):  # as a new name, not yet known everywhere
        asked.append(address)
        return None if len(asked) >= 3 else "[Errno -2] Name or service not known"

    monkeypatch.setattr(remote, "answers", answers)
    monkeypatch.setattr(remote, "REACH_EVERY", 0.05)
    link = phone.Link("Tomo", listen=None).start()
    told = []
    r = remote.Remote(link, tmp_path, tmp_path / "bin", program=lambda: command)
    r.watch(told.append)
    try:
        r.start()
        state = wait_for(lambda: (s := r.state()).link and s)
        assert asked == [ADDRESS] * 3 and state.problem == ""
        assert not any(s.link for s in told[:-1])  # not before it answered
    finally:
        r.stop()
        link.close()


def test_a_link_that_doesnt_answer_from_here_is_handed_out_anyway_saying_so(tmp_path, fake, monkeypatch):
    command, _ = fake
    monkeypatch.setattr(remote, "answers", lambda address: "[Errno 11001] getaddrinfo failed")
    monkeypatch.setattr(remote, "REACH_SECS", 0.3)
    monkeypatch.setattr(remote, "REACH_EVERY", 0.05)
    link = phone.Link("Tomo", listen=None).start()
    r = remote.Remote(link, tmp_path, tmp_path / "bin", program=lambda: command)
    s = Slash(None, lambda e: None, lambda w: None, remote=r)
    try:
        r.start()
        state = wait_for(lambda: (s := r.state()).link and s)
        assert "doesn't answer yet (" in state.problem and "getaddrinfo failed" in state.problem
        assert "(Note: from this computer the address doesn't answer yet" in s.run("/link")
    finally:
        r.stop()
        link.close()


def test_cloudflared_is_the_one_asked_for_else_on_the_path_else_tomos_own(tmp_path, monkeypatch):
    chosen = tmp_path / "mine"
    chosen.write_bytes(b"x")
    assert remote.cloudflared(tmp_path / "tools", chosen) == chosen
    with pytest.raises(FileNotFoundError):
        remote.cloudflared(tmp_path / "tools", tmp_path / "missing")
    monkeypatch.setattr(remote.shutil, "which", lambda name: "/usr/bin/cloudflared")
    assert remote.cloudflared(tmp_path / "tools") == Path("/usr/bin/cloudflared")
    monkeypatch.setattr(remote.shutil, "which", lambda name: None)
    fetched = []

    def fetch(name, target):
        fetched.append(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"program")

    got = remote.cloudflared(tmp_path / "tools", fetch=fetch)
    assert got.parent == tmp_path / "tools" and got.read_bytes() == b"program"
    assert fetched == [remote.program_name()]
    assert remote.cloudflared(tmp_path / "tools", fetch=fetch) == got and len(fetched) == 1  # fresh: kept
    old = time.time() - (remote.REFRESH_DAYS + 1) * 86400
    os.utime(got, (old, old))

    def offline(name, target):
        raise OSError("offline")

    assert remote.cloudflared(tmp_path / "tools", fetch=offline) == got  # old, but there's no newer
    remote.cloudflared(tmp_path / "tools", fetch=fetch)
    assert len(fetched) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' job objects")
def test_on_windows_cloudflared_ends_with_tomo_even_when_tomo_is_killed():
    process = remote.spawn([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert process.tomo_job, "not in a job"
        remote.untie(process)  # as the system does when Tomo ends, however it ends
        process.wait(10)
    finally:
        remote.end(process)
    assert process.tomo_job is None


# ---- /link --------------------------------------------------------------------------------------


def test_link_opens_shows_and_closes_the_internet_link(tmp_path, fake, monkeypatch):
    command, _ = fake
    monkeypatch.setenv("FAKE_DELAY", "0.5")  # so the link comes after the answer
    link = phone.Link("Tomo", listen=None).start()
    r = remote.Remote(link, tmp_path, tmp_path / "bin", program=lambda: command)
    shown = []
    s = Slash(None, shown.append, lambda w: None, remote=r, pictures=tmp_path / "remote")
    try:
        assert "can't be reached from the internet" in s.run("/link")
        assert "/link on opens it" in s.run("/link new")
        assert "Opening Tomo's internet address" in s.run("/link on")
        line = wait_for(lambda: shown and shown[-1].line)
        assert line.role == Role.SYSTEM and line.text.startswith("Tomo from anywhere: " + ADDRESS + "/#k=")
        (code,) = line.attachments
        assert Path(code.path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        again = s.run("/link")
        assert isinstance(again, ChatLine) and again.text == line.text  # shown at once, now it's open
        renewed = s.run("/link new")
        assert renewed.text != line.text and renewed.attachments[0].path != code.path
        assert not Path(code.path).exists()  # the old link's code is gone with it
        assert len(shown) == 1  # nothing more came by itself
        assert "Closed" in s.run("/link off")
        assert "closed already" in s.run("/link off")
        assert "/link shows" in s.run("/link sideways")
    finally:
        r.stop()
        link.close()


def test_link_without_an_internet_link_says_so():
    s = Slash(None, lambda e: None, lambda w: None)
    assert "no internet link" in s.run("/link on")


def test_the_qr_code_is_one_per_link(tmp_path):
    a = remote.qr_picture(LINK, tmp_path)
    assert remote.qr_picture(LINK, tmp_path) == a
    b = remote.qr_picture(LINK.replace("AAEC", "AQEC"), tmp_path)
    assert b != a and b.is_file() and not a.exists()
