"""Tomo on the phone: the link to Tomo's Android app (android/) and to a
browser, from anywhere, through the internet link (remote.py).

The phone shows the chat as the computer does — every line with its
pictures, and the reply as it's being written — and a small Tomo walking
about the top of its screen as she walks about the desktop: a picture of
her drawn by the computer as she is right now, a few times a second, and
where she is. What's typed on the phone (with pictures from it) goes to
Tomo as if typed in the chat; a tap on the phone sends her walking there;
the phone can also start a new chat, and hide her at the side or bring her
out.

The internet link hands its connections over with :meth:`Link.attach`,
once they've shown they have its key and the device has been let in
(devices.py). One phone (or browser) at a time: a new one takes over, and
the one before is told so.

The protocol is a line of JSON at a time, both ways (UTF-8, ``\\n`` after
each). The computer sends:

* ``hello`` {app: "tomo", version, name, computer} — first;
* ``transcript`` {lines} — the chat showing, on connecting and whenever
  another is opened; each line {role, text, at (ms), pictures: [id…]};
* ``line`` {role, text, at, pictures} — a new line in it;
* ``draft`` {text} — Tomo's reply as far as it's written ("": none);
* ``thinking`` {on}; ``hidden`` {on} — hiding at the side of the screen;
* ``where`` {x, y, size, aspect} — her middle, 0–1 across and down the
  computer's screen; her picture's side, as a share of the screen's height;
  the screen's width over its height;
* ``look`` {image} — her picture: WebP, base64, LOOK_PX square;
* ``picture`` {id, image} — a picture in the chat that the phone asked for:
  JPEG, base64 (null: it's gone);
* ``pong``; ``bye`` {reason} — the link ends: ``elsewhere`` (another phone
  or browser took over: don't take it back unasked), ``closed`` (the
  internet link was closed or made anew), ``denied`` (it's no longer let
  in), or none (Tomo is closing);
* before ``hello`` (remote.py, devices.py): ``waiting`` — the device is new
  here, and Tomo is asking whoever is at the computer to let it in; ``bye``
  {reason: ``denied``} — it's turned away (don't ask again unasked), or
  ``unanswered`` — no one answered in time.

The phone sends ``hello`` {device — its name, device_id — its own ID (base64url,
made once on the device: devices.py), kind — "app" or "browser", version};
``say`` {text, pictures: [JPEG, base64…]}; ``walk`` {x} — 0 the left of the
screen … 1 the right; ``new_chat``; ``hide`` {on}; ``picture`` {id};
``ping``.

The body (body/app.py) owns the link: each frame it passes on the brain's
events (:meth:`Link.observe`), acts on what the phone asked for
(:meth:`Link.commands`), says where she is (:meth:`Link.send_where`) and,
when the link wants one (:meth:`Link.wants_look`), draws her small for it
(:meth:`Link.send_look`).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import logging
import math
import platform as host
import queue
import socket
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

from . import attachments, events
from .events import ChatLine, Role

log = logging.getLogger(__name__)

VERSION = 1
KEPT_LINES = 200  # of the chat showing, for a phone that connects
TEXT_LIMIT = 8000  # characters of a message from the phone
LINE_LIMIT = 24 * 1024 * 1024  # bytes: a longer line from the phone is dropped
PICTURE_BYTES = 8 * 1024 * 1024  # a picture from the phone, at most
PICTURE_EDGE = 640  # px: a picture in the chat, as the phone gets it
PICTURE_QUALITY = 80  # JPEG
KNOWN_PICTURES = 2000  # the latest pictures in the chat, which the phone may ask for
LOOK_PX = 240  # her picture for the phone: this many pixels square…
LOOK_SCALE = 2  # …drawn this many times larger and scaled down (smooth edges)
LOOK_FPS = 10.0  # at most this many a second (fewer when the link is slower)
LOOK_QUALITY = 75  # WebP
WHERE_HZ = 10.0  # where she is: at most this often, and only when it changes
BYE_SECS = 0.5  # time for a last message to go out, before the link is closed


def picture_id(path: str) -> str:
    return hashlib.blake2s(path.encode("utf-8"), digest_size=8).hexdigest()


def encode(message: dict) -> bytes:
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


class Lines:
    """Messages out of a stream of bytes, a line of JSON each, as they come
    in whole. A line longer than ``limit`` is dropped, and one that isn't a
    JSON object skipped."""

    def __init__(self, limit: int = LINE_LIMIT) -> None:
        self.limit = limit
        self.buffer = bytearray()
        self.skipping = False  # the rest of a line that was too long

    def feed(self, data: bytes) -> list[dict]:
        if self.skipping:
            end = data.find(b"\n")
            if end < 0:
                return []
            self.skipping, data = False, data[end + 1:]
        start = len(self.buffer)  # only the new bytes can hold the next line's end
        self.buffer += data
        out = []
        while (end := self.buffer.find(b"\n", start)) >= 0:
            raw = bytes(self.buffer[:end])
            del self.buffer[:end + 1]
            start = 0
            try:
                message = json.loads(raw.decode("utf-8"))
            except ValueError:  # UnicodeDecodeError too
                log.debug("phone: not JSON: %.80r", raw)
                continue
            if isinstance(message, dict):
                out.append(message)
        if len(self.buffer) > self.limit:
            log.warning("phone: a message over %d MB, dropped", self.limit >> 20)
            self.buffer.clear()
            self.skipping = True
        return out


def encode_look(pixels: bytes, size: int = LOOK_PX, scale: int = LOOK_SCALE) -> bytes:
    """Her picture as drawn — OpenGL's RGBA rows, bottom up, the colour
    premultiplied by alpha, ``size * scale`` px square — as a WebP ``size``
    px square, alpha straight."""
    import numpy as np
    from PIL import Image

    big = size * scale
    a = np.frombuffer(pixels, np.uint8).reshape(big, big, 4)[::-1].astype(np.float32)
    if scale > 1:
        a = a.reshape(size, scale, size, scale, 4).mean(axis=(1, 3))
    alpha = a[..., 3:4]
    rgb = np.where(alpha > 0.5, np.clip(a[..., :3] * 255.0 / np.maximum(alpha, 1.0), 0.0, 255.0), 0.0)
    image = Image.fromarray(np.concatenate([rgb, alpha], axis=2).round().astype(np.uint8), "RGBA")
    out = io.BytesIO()
    image.save(out, "WEBP", quality=LOOK_QUALITY, method=4)
    return out.getvalue()


def thumbnail(path: str) -> bytes:
    """A picture in the chat, small enough for the phone: JPEG."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        picture = attachments.flatten(ImageOps.exif_transpose(image))
    picture.thumbnail((PICTURE_EDGE, PICTURE_EDGE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=PICTURE_QUALITY)
    return out.getvalue()


def save_pictures(pictures) -> tuple[Path, ...]:
    """Pictures sent with a message from the phone (base64), as files for the
    brain — in the folder of pasted pictures, whose files the brain deletes
    once it has made its copies (attachments.prepare)."""
    if not isinstance(pictures, list):
        return ()
    folder = attachments.pasted_dir()
    out = []
    for i, data in enumerate(pictures[:attachments.MAX_PER_MESSAGE]):
        try:
            raw = base64.b64decode(str(data), validate=True)
        except (binascii.Error, ValueError):
            log.info("phone: a picture that isn't base64, left out")
            continue
        if not raw or len(raw) > PICTURE_BYTES:
            log.info("phone: a picture of %d bytes, left out", len(raw))
            continue
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"phone-{time.time_ns()}-{i}.jpg"
            path.write_bytes(raw)
        except OSError as e:
            log.warning("phone: couldn't keep a picture: %s", e)
            continue
        out.append(path)
    return tuple(out)


# ---- the link ----------------------------------------------------------------------------------


@dataclass(eq=False)
class Phone:
    """A phone that's connected, and what's on its way to it."""

    sock: socket.socket  # or anything that reads and writes like one (remote.Channel)
    address: str
    device: str = ""  # the device's key (devices.Device.key)
    name: str = ""
    lock: threading.Condition = field(default_factory=threading.Condition)
    outgoing: deque = field(default_factory=deque)  # (type, encoded line), in order
    where: dict | None = None  # where she is, the latest only, until it goes out
    sent_where: dict | None = None  # …and the last that went out
    look: tuple[bytes, int, int] | None = None  # her picture to encode and send, the latest only
    closed: bool = False

    def send(self, message: dict) -> None:
        """Queue a message. A draft still waiting is replaced by the next one
        (a slow link gets the reply as far as it's written, not every step)."""
        kind, data = message["type"], encode(message)
        with self.lock:
            if kind == "draft" and self.outgoing and self.outgoing[-1][0] == "draft":
                self.outgoing[-1] = (kind, data)
            else:
                self.outgoing.append((kind, data))
            self.lock.notify()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.lock.notify()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class Link:
    """Tomo's side: the phone the internet link handed over (:meth:`attach`),
    and what it's to be shown. ``name`` is Tomo's, as the phone shows it."""

    def __init__(self, name: str = "Tomo") -> None:
        self.name = name
        self.lock = threading.Lock()
        # What a phone that connects is shown.
        self.lines: deque[dict] = deque(maxlen=KEPT_LINES)
        self.draft = ""
        self.thinking = False
        self.hidden = False
        self.pictures: OrderedDict[str, str] = OrderedDict()  # id → file
        self.phone: Phone | None = None
        self.requests: queue.SimpleQueue = queue.SimpleQueue()
        self.last_look = 0.0
        self.last_where = 0.0

    @property
    def connected(self) -> bool:
        return self.phone is not None

    # ---- the body's side, on its thread ----------------------------------------------------------

    def observe(self, event) -> None:
        """One of the brain's events, as the body got it: kept for a phone
        that connects later, and passed on to the one connected."""
        with self.lock:
            message = self._message(event)
            if message is None:
                return
            kind = message["type"]
            if kind == "line":
                self.lines.append({k: v for k, v in message.items() if k != "type"})
                if message["role"] == Role.ASSISTANT.value:
                    self.draft = ""  # the reply takes the draft's place
            elif kind == "transcript":
                self.lines.clear()
                self.lines.extend(message["lines"])
                self.draft = ""
            elif kind == "draft":
                self.draft = message["text"]
            elif kind == "thinking":
                self.thinking = message["on"]
            elif kind == "hidden":
                self.hidden = message["on"]
            if self.phone is not None:
                self.phone.send(message)

    def commands(self) -> list[dict]:
        """What the phone asked for since the last call: {"type": "say",
        "text", "images": (files…)}, {"type": "walk", "x"}, {"type":
        "new_chat"}, {"type": "hide", "on"} — and {"type": "connected" or
        "disconnected", "name"} as phones come and go."""
        out = []
        while True:
            try:
                out.append(self.requests.get_nowait())
            except queue.Empty:
                return out

    def wants_look(self, now: float | None = None) -> bool:
        """Whether to draw her for the phone this frame: one's connected, her
        last picture has gone out, and it's time for the next."""
        phone = self.phone
        now = time.monotonic() if now is None else now
        return phone is not None and phone.look is None and now - self.last_look >= 1.0 / LOOK_FPS

    def send_look(self, pixels: bytes, size: int = LOOK_PX, scale: int = LOOK_SCALE,
                  now: float | None = None) -> None:
        """Her picture as drawn (see :func:`encode_look`), to encode and
        send on the link's own thread."""
        self.last_look = time.monotonic() if now is None else now
        phone = self.phone
        if phone is not None:
            with phone.lock:
                phone.look = (pixels, size, scale)
                phone.lock.notify()

    def send_where(self, x: float, y: float, size: float, aspect: float, now: float | None = None) -> None:
        """Where she is (see the ``where`` message), when it has changed — at
        most WHERE_HZ times a second."""
        phone = self.phone
        now = time.monotonic() if now is None else now
        if phone is None or now - self.last_where < 1.0 / WHERE_HZ:
            return
        where = {"type": "where", "x": round(x, 4), "y": round(y, 4), "size": round(size, 4),
                 "aspect": round(aspect, 4)}
        with phone.lock:
            if where in (phone.where, phone.sent_where):
                return
            self.last_where = now
            phone.where = where
            phone.lock.notify()

    def drop(self, reason: str = "closed", device: str | None = None) -> None:
        """Let go of the phone in use (the internet link is closing, or its
        key has changed) — given ``device``, only if it's that device (it's
        no longer let in)."""
        with self.lock:
            phone = self.phone
            if phone is None or (device is not None and phone.device != device):
                phone = None
            else:
                self.phone = None
        if phone is not None:
            say_bye(phone, reason)
            log.info("the phone was let go (%s): %s", reason, phone.name or phone.address)
            self.requests.put({"type": "disconnected", "name": phone.name or phone.address})

    def close(self) -> None:
        """Tomo is closing: tell the phone."""
        with self.lock:
            phone, self.phone = self.phone, None
        if phone is not None:
            say_bye(phone, None)

    # ---- the link's own threads ------------------------------------------------------------------

    def _message(self, event) -> dict | None:
        """The brain's event as the phone is told it (None: not its business)."""
        if isinstance(event, events.Chat):
            return {"type": "line", **self._line(event.line)}
        if isinstance(event, events.ChatDraft):
            return {"type": "draft", "text": event.text}
        if isinstance(event, events.Transcript):
            return {"type": "transcript", "lines": [self._line(line) for line in event.lines[-KEPT_LINES:]]}
        if isinstance(event, events.Thinking):
            return {"type": "thinking", "on": event.on}
        if isinstance(event, events.Hide):
            return {"type": "hidden", "on": event.on}
        return None

    def _line(self, line: ChatLine) -> dict:
        ids = []
        for attachment in line.attachments:
            pid = picture_id(attachment.path)
            self.pictures[pid] = attachment.path
            self.pictures.move_to_end(pid)
            ids.append(pid)
        while len(self.pictures) > KNOWN_PICTURES:
            self.pictures.popitem(last=False)
        return {"role": line.role.value, "text": line.text, "at": line.at_ms, "pictures": ids}

    def attach(self, sock, address: str, device: str = "") -> None:
        """A phone connected (``sock``: a socket, or anything that reads and
        writes like one; ``device``: which one): it takes over from the last
        one, which is told so, and is shown the chat as it is."""
        phone = Phone(sock, address, device)
        with self.lock:
            old, self.phone = self.phone, phone
            phone.send({"type": "hello", "app": "tomo", "version": VERSION, "name": self.name,
                        "computer": host.node()})
            phone.send({"type": "transcript", "lines": list(self.lines)})
            if self.draft:
                phone.send({"type": "draft", "text": self.draft})
            phone.send({"type": "thinking", "on": self.thinking})
            phone.send({"type": "hidden", "on": self.hidden})
        if old is not None:
            log.info("a phone took over from %s", old.name or old.address)
            say_bye(old, "elsewhere")
        self.last_look = self.last_where = 0.0
        log.info("a phone connected: %s", address)
        threading.Thread(target=self._reading, args=(phone,), name="tomo-phone-in", daemon=True).start()
        threading.Thread(target=self._writing, args=(phone,), name="tomo-phone-out", daemon=True).start()

    def _detach(self, phone: Phone) -> None:
        with self.lock:
            if self.phone is not phone:
                phone.close()  # one that was taken over from, or Tomo is closing
                return
            self.phone = None
        phone.close()
        log.info("the phone disconnected: %s", phone.name or phone.address)
        self.requests.put({"type": "disconnected", "name": phone.name or phone.address})

    def _reading(self, phone: Phone) -> None:
        lines = Lines()
        try:
            while data := phone.sock.recv(65536):
                for message in lines.feed(data):
                    self._command(phone, message)
        except OSError:
            pass
        self._detach(phone)

    def _command(self, phone: Phone, message: dict) -> None:
        """One of the phone's messages: checked, then passed on to the body
        (or answered here)."""
        kind = message.get("type")
        if kind == "hello":
            phone.name = str(message.get("device") or "")[:80]
            self.requests.put({"type": "connected", "name": phone.name or phone.address})
        elif kind == "say":
            text = str(message.get("text") or "").strip()[:TEXT_LIMIT]
            images = save_pictures(message.get("pictures"))
            if text or images:
                self.requests.put({"type": "say", "text": text, "images": images})
        elif kind == "walk":
            try:
                x = float(message.get("x"))
            except (TypeError, ValueError):
                return
            if not math.isnan(x):
                self.requests.put({"type": "walk", "x": min(max(x, 0.0), 1.0)})
        elif kind == "new_chat":
            self.requests.put({"type": "new_chat"})
        elif kind == "hide":
            self.requests.put({"type": "hide", "on": bool(message.get("on"))})
        elif kind == "picture":
            pid = str(message.get("id") or "")
            with self.lock:
                path = self.pictures.get(pid)
            image = None
            if path is not None:
                try:
                    image = base64.b64encode(thumbnail(path)).decode("ascii")
                except Exception as e:  # noqa: BLE001 - deleted, unreadable: the phone shows it's gone
                    log.info("phone: no picture %s: %s", path, e)
            phone.send({"type": "picture", "id": pid, "image": image})
        elif kind == "ping":
            phone.send({"type": "pong"})

    def _writing(self, phone: Phone) -> None:
        """Sends what's waiting: the chat first, then where she is, then her
        picture (encoded here, off the body's thread)."""
        try:
            while True:
                with phone.lock:
                    while not (phone.closed or phone.outgoing or phone.where or phone.look):
                        phone.lock.wait()
                    if phone.closed:
                        return
                    look = None
                    if phone.outgoing:
                        _kind, data = phone.outgoing.popleft()
                    elif phone.where:
                        data, phone.sent_where, phone.where = encode(phone.where), phone.where, None
                    else:
                        data, look = b"", phone.look
                if look is not None:
                    try:
                        data = encode({"type": "look", "image": base64.b64encode(encode_look(*look)).decode("ascii")})
                    except Exception:
                        log.exception("phone: couldn't encode her picture")  # a bad frame mustn't end the link
                    finally:
                        with phone.lock:
                            phone.look = None  # gone (or dropped): the next may be drawn
                if data:
                    phone.sock.sendall(data)
        except OSError:
            pass
        self._detach(phone)


def say_bye(phone: Phone, reason: str | None) -> None:
    """Tell a phone the link ends (and why), give that a moment to go out,
    and close it."""
    phone.send({"type": "bye", "reason": reason} if reason else {"type": "bye"})
    deadline = time.monotonic() + BYE_SECS
    while phone.outgoing and time.monotonic() < deadline:
        time.sleep(0.02)
    phone.close()
