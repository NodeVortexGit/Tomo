"""The phone link (phone.py): what the phone is told and what it may ask for
— over TCP on this computer here; over Bluetooth it's the same stream."""

import base64
import ctypes
import io
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tomo import attachments, events, phone
from tomo.events import (
    Attachment,
    Chat,
    ChatDraft,
    ChatLine,
    Hide,
    Role,
    Thinking,
    Transcript,
)


class Client:
    """The phone's end of the link."""

    def __init__(self, address) -> None:
        self.sock = socket.create_connection(address, timeout=5)
        self.lines = phone.Lines()
        self.got: list[dict] = []

    def send(self, **message) -> None:
        self.sock.sendall(phone.encode(message))

    def next(self, kind: str, timeout: float = 5.0) -> dict:
        """The next message of this kind (the others before it are kept)."""
        deadline = time.monotonic() + timeout
        while True:
            for i, message in enumerate(self.got):
                if message["type"] == kind:
                    return self.got.pop(i)
            left = deadline - time.monotonic()
            if left <= 0:
                raise AssertionError(f"no {kind!r}; got {[m['type'] for m in self.got]}")
            self.sock.settimeout(left)
            data = self.sock.recv(65536)
            if not data:
                raise AssertionError(f"the link closed before a {kind!r}")
            self.got += self.lines.feed(data)

    def nothing_but(self, kind: str) -> dict:
        """The next message, which must be of this kind (nothing else came first)."""
        message = self.next(kind)
        assert self.got == [], f"before {kind!r}: {self.got}"
        return message

    def closed(self, timeout: float = 5.0) -> bool:
        self.sock.settimeout(timeout)
        try:
            while data := self.sock.recv(65536):
                self.got += self.lines.feed(data)
        except OSError:
            pass
        return True

    def close(self) -> None:
        self.sock.close()


def requests(link, until: str, count: int = 1, timeout: float = 5.0) -> list[dict]:
    """What the phone asked for, until ``count`` of kind ``until`` have come."""
    deadline = time.monotonic() + timeout
    out: list[dict] = []
    while time.monotonic() < deadline:
        out += link.commands()
        if sum(r["type"] == until for r in out) >= count:
            return out
        time.sleep(0.01)
    raise AssertionError(f"no {until!r}; got {out}")


@pytest.fixture
def link():
    listener = phone.TcpListener()
    link = phone.Link("Tomo", listen=lambda name: listener).start()
    link.address = listener.address
    yield link
    link.close()


def connect(link) -> Client:
    client = Client(link.address)
    for kind in ("hello", "remote", "transcript", "thinking", "hidden"):
        client.next(kind)
    return client


def jpeg(size=(1600, 1200), color=(200, 220, 240)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "JPEG")
    return out.getvalue()


def test_a_phone_is_shown_the_chat_as_it_is(link):
    link.observe(Transcript((ChatLine(Role.USER, "I have cheese", at_ms=1), ChatLine(Role.ASSISTANT, "Nice", at_ms=2))))
    link.observe(Chat(ChatLine(Role.USER, "Do I have cheese?", at_ms=3)))
    link.observe(ChatDraft("On the first of April"))
    link.observe(Thinking(True))
    link.observe(Hide(True))
    client = Client(link.address)
    hello = client.next("hello")
    assert (hello["app"], hello["version"], hello["name"]) == ("tomo", phone.VERSION, "Tomo")
    assert client.next("remote")["link"] is None  # the internet link isn't open
    lines = client.next("transcript")["lines"]
    assert [(line["role"], line["text"], line["at"], line["pictures"]) for line in lines] == [
        ("user", "I have cheese", 1, []), ("assistant", "Nice", 2, []), ("user", "Do I have cheese?", 3, [])]
    assert client.next("draft")["text"] == "On the first of April"
    assert client.next("thinking")["on"] is True
    assert client.next("hidden")["on"] is True
    client.close()


def test_what_follows_is_passed_on_as_it_happens(link):
    client = connect(link)
    link.observe(ChatDraft("On the first"))
    assert client.nothing_but("draft")["text"] == "On the first"
    link.observe(Chat(ChatLine(Role.ASSISTANT, "On the first of April you had cheese.", at_ms=5)))
    line = client.nothing_but("line")
    assert (line["role"], line["text"], line["at"]) == ("assistant", "On the first of April you had cheese.", 5)
    assert link.draft == ""  # the reply took the draft's place, for a phone that connects next
    link.observe(events.Status("not for the phone"))
    link.observe(events.Animate("wave"))
    link.observe(Transcript(()))  # a new chat
    assert client.nothing_but("transcript")["lines"] == []
    client.send(type="ping")
    assert client.nothing_but("pong") == {"type": "pong"}
    client.close()


def test_a_slow_link_gets_the_reply_as_far_as_it_is_written_not_every_step():
    ours, theirs = socket.socketpair()
    waiting = phone.Phone(ours, "slow")  # nothing sends its messages yet
    for text in ("On", "On the first", "On the first of April"):
        waiting.send({"type": "draft", "text": text})
    waiting.send({"type": "line", "role": "assistant", "text": "On the first of April.", "at": 1, "pictures": []})
    waiting.send({"type": "draft", "text": "And"})
    assert [(kind, json.loads(data).get("text")) for kind, data in waiting.outgoing] == [
        ("draft", "On the first of April"), ("line", "On the first of April."), ("draft", "And")]
    ours.close()
    theirs.close()


def test_the_phone_can_ask_for_things_and_only_those(link):
    client = connect(link)
    client.send(type="hello", device="Pixel 8", version=1)
    client.sock.sendall(b"not json\n[1, 2]\n\xff\xfe\n")
    client.send(type="say", text="  do I have cheese?  ")
    client.send(type="say", text="   ")  # nothing to say
    client.send(type="walk", x=1.7)
    client.send(type="walk", x="NaN")
    client.send(type="walk", x="left")
    client.send(type="walk", x=0.25)
    client.send(type="new_chat")
    client.send(type="hide", on=True)
    client.send(type="format_disk")
    got = requests(link, "hide")
    assert got == [{"type": "connected", "name": "Pixel 8"},
                   {"type": "say", "text": "do I have cheese?", "images": ()},
                   {"type": "walk", "x": 1.0}, {"type": "walk", "x": 0.25},
                   {"type": "new_chat"}, {"type": "hide", "on": True}]
    client.close()
    assert requests(link, "disconnected")[-1] == {"type": "disconnected", "name": "Pixel 8"}


def test_pictures_from_the_phone_go_to_the_brain_as_pasted_ones(link, tmp_path, monkeypatch):
    pasted = tmp_path / attachments.PASTED
    monkeypatch.setattr(attachments, "pasted_dir", lambda: pasted)
    client = connect(link)
    photo = jpeg()
    client.send(type="say", text="my fridge", pictures=[base64.b64encode(photo).decode(), "not base64!"])
    client.send(type="say", pictures=[base64.b64encode(photo).decode()] * 6)
    first, second = [r for r in requests(link, "say", count=2) if r["type"] == "say"]
    assert first["text"] == "my fridge" and len(first["images"]) == 1
    assert first["images"][0].read_bytes() == photo
    assert second["text"] == "" and len(second["images"]) == attachments.MAX_PER_MESSAGE
    # The brain's copy is made as for a pasted picture, and the file is gone after.
    copy = attachments.prepare(first["images"][0], tmp_path / "attachments")
    assert copy.source == "" and not first["images"][0].exists()
    client.close()


def test_pictures_in_the_chat_are_sent_when_the_phone_asks(link, tmp_path):
    fridge = tmp_path / "fridge.jpg"
    fridge.write_bytes(jpeg())
    link.observe(Chat(ChatLine(Role.ASSISTANT, "Your fridge", attachments=(Attachment(str(fridge), "", "a fridge"),))))
    client = Client(link.address)
    (line,) = client.next("transcript")["lines"]
    (pid,) = line["pictures"]
    client.send(type="picture", id=pid)
    answer = client.next("picture")
    assert answer["id"] == pid
    with Image.open(io.BytesIO(base64.b64decode(answer["image"]))) as image:
        assert image.format == "JPEG" and max(image.size) == phone.PICTURE_EDGE
    client.send(type="picture", id="0123456789abcdef")  # one it was never shown
    assert client.next("picture") == {"type": "picture", "id": "0123456789abcdef", "image": None}
    fridge.unlink()
    client.send(type="picture", id=pid)
    assert client.next("picture")["image"] is None
    client.close()


def test_the_phone_sees_her_a_few_times_a_second_and_where_she_is(link):
    client = connect(link)
    assert link.wants_look(now=1000.0)
    # As drawn (premultiplied, the rows bottom up): a half-seen orange square
    # in the middle, and her feet — an opaque blue band along the bottom.
    size, big = phone.LOOK_PX, phone.LOOK_PX * phone.LOOK_SCALE
    drawn = np.zeros((big, big, 4), np.uint8)
    drawn[big * 3 // 8:big * 5 // 8, big * 3 // 8:big * 5 // 8] = (100, 50, 25, 128)
    drawn[:big // 8, :] = (0, 0, 255, 255)
    link.send_look(drawn.tobytes(), now=1000.0)
    assert not link.wants_look(now=1000.01)  # not yet
    with Image.open(io.BytesIO(base64.b64decode(client.next("look")["image"]))) as image:
        assert image.format == "WEBP" and image.size == (size, size)
        pixels = np.asarray(image.convert("RGBA")).astype(int)
    assert abs(pixels[size // 2, size // 2] - (199, 100, 50, 128)).max() <= 8  # straight colour, half seen
    assert abs(pixels[size - 3, size // 2] - (0, 0, 255, 255)).max() <= 8  # the feet at the bottom
    assert pixels[3, 3, 3] == 0  # around her: nothing
    deadline = time.monotonic() + 5
    while not link.wants_look(now=1000.2):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    link.send_where(0.5, 0.8, 0.4, 16 / 9, now=1000.0)
    assert client.nothing_but("where") == {"type": "where", "x": 0.5, "y": 0.8, "size": 0.4, "aspect": 1.7778}
    link.send_where(0.6, 0.8, 0.4, 16 / 9, now=1000.05)  # too soon after
    link.send_where(0.5, 0.8, 0.4, 16 / 9, now=1001.0)  # the same: not again
    link.send_where(0.7, 0.8, 0.4, 16 / 9, now=1002.0)
    assert client.nothing_but("where")["x"] == 0.7
    client.close()


def test_a_new_phone_takes_over_and_tomo_says_bye_when_closing(link):
    first = connect(link)
    first.send(type="hello", device="old phone")
    requests(link, "connected")
    second = connect(link)
    assert first.closed()
    second.send(type="hello", device="new phone")
    assert requests(link, "connected") == [{"type": "connected", "name": "new phone"}]  # no "disconnected"
    link.close()
    assert second.next("bye") == {"type": "bye"}
    assert second.closed()


def test_no_bluetooth_is_no_trouble():
    def unavailable(name):
        raise phone.Unavailable("no radio")

    link = phone.Link("Tomo", listen=unavailable).start()
    assert not link.connected and not link.wants_look() and link.commands() == []
    link.observe(Chat(ChatLine(Role.USER, "hello")))  # kept for later
    link.send_where(0.5, 0.5, 0.3, 1.5)
    link.close()
    link.thread.join(timeout=2)
    assert not link.thread.is_alive()


def test_lines_come_whole_and_too_long_ones_are_dropped():
    lines = phone.Lines(limit=100)
    assert lines.feed(b'{"type": "a"}\n{"ty') == [{"type": "a"}]
    assert lines.feed(b'pe": "b"}\n') == [{"type": "b"}]
    assert lines.feed(b"x" * 150) == []  # too long: dropped…
    assert lines.feed(b"x" * 50) == []
    assert lines.feed(b'xx\n{"type": "c"}\n') == [{"type": "c"}]  # …to its end
    assert lines.feed(b'"just a string"\n{"type": "d"}\n') == [{"type": "d"}]


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason="laid out for 64-bit Windows")
def test_the_service_record_is_laid_out_as_winsock_has_it():
    guid, sockaddr_bth, csaddr_info, wsa_query_set = phone.windows_structs()
    assert (ctypes.sizeof(sockaddr_bth), ctypes.sizeof(csaddr_info), ctypes.sizeof(wsa_query_set)) == (30, 40, 120)
    u = phone.SERVICE_UUID
    g = guid(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))
    assert bytes(g) == u.bytes_le  # a GUID is the UUID with its first three fields little-endian
    assert sockaddr_bth.port.offset == 26


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own Bluetooth sockets")
def test_windows_python_has_bluetooth_sockets_and_a_computer_without_a_radio_is_fine():
    assert (socket.AF_BLUETOOTH, socket.BTPROTO_RFCOMM) == (32, 3)
    try:
        listener = phone.WindowsListener("Tomo")
    except phone.Unavailable:
        return  # no radio (the CI's machines)
    listener.close()


# ---- the body's side: her picture for the phone, drawn as the body draws her ---------------------


@pytest.fixture(scope="module")
def gl():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception as e:  # noqa: BLE001 - no EGL (the runners): nothing to draw with
        pytest.skip(f"no OpenGL without a window here ({e})")
    yield ctx
    ctx.release()


class FakeLink:
    def __init__(self) -> None:
        self.where = self.look = None
        self.wanted = True

    def send_where(self, *where) -> None:
        self.where = where

    def wants_look(self) -> bool:
        return self.wanted

    def send_look(self, pixels) -> None:
        self.look = pixels


def test_the_body_draws_her_small_for_the_phone_where_she_is(gl):
    from types import SimpleNamespace

    from tomo.body import vrm
    from tomo.body.animation import Animator, Rig, pose_body
    from tomo.body.app import HEIGHT_PX, PHONE_FRAME, App, Character, Corner
    from tomo.body.mathx import Vec2
    from tomo.body.movement import Locomotion, body_size
    from tomo.body.renderer import Renderer
    from tomo.body.skeleton import Skeleton
    from tomo.body.springs import Springs, SpringSpec

    path = Path(__file__).resolve().parent.parent / "assets" / "characters" / "female model.vrm"
    if not path.is_file():
        pytest.skip("the bundled character isn't there")
    renderer = Renderer(gl)
    model = vrm.load(path)
    skeleton = Skeleton(model)
    c = Character(path, model, skeleton, Rig.build(model, skeleton), Springs(SpringSpec.from_gltf(model.json), skeleton),
                  renderer.upload(model, vrm.decode_images(model)), skeleton.bounds())
    app = SimpleNamespace(workout=SimpleNamespace(locked=False), corner=Corner(), loco=Locomotion(), ctx=gl,
                          renderer=renderer, small=None, clock=0.0, phone=FakeLink())
    arena, dt, animator = Vec2(1920.0, 1080.0), 1 / 30, Animator()
    for _ in range(60):  # she drops in and lands
        app.clock += dt
        app.loco.step(dt, arena, body_size(HEIGHT_PX))
        c.facing = app.loco.facing()
        App.place(app, c, arena, dt)
        pose_body(dt, c.rig, animator, app.loco, c.facing, c.yaw, HEIGHT_PX, c.skeleton, None)
        c.skeleton.update()
    assert App.to_phone(app, c, arena)
    x, y, size, aspect = app.phone.where
    feet = app.loco.feet(HEIGHT_PX)
    assert x == pytest.approx(feet.x / arena.x, abs=0.01)  # her middle is over her feet…
    assert (feet.y - HEIGHT_PX) / arena.y < y < feet.y / arena.y  # …between them and the top of her head
    assert size == pytest.approx(HEIGHT_PX * PHONE_FRAME / arena.y) and aspect == pytest.approx(16 / 9)
    with Image.open(io.BytesIO(phone.encode_look(app.phone.look))) as image:
        alpha = np.asarray(image.convert("RGBA"))[..., 3]
    rows = np.flatnonzero(alpha.max(axis=1) > 200)
    tall = (rows[-1] - rows[0] + 1) / phone.LOOK_PX
    assert 0.9 / PHONE_FRAME < tall <= 1.0  # she's there, top to toe, as tall as on the screen
    assert (alpha[:, phone.LOOK_PX // 2] > 200).mean() > 0.3  # and in the middle
    edge = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    assert edge.max() == 0  # and all of her inside the picture
    app.phone.wanted = False  # only when the link wants one
    assert not App.to_phone(app, c, arena)
