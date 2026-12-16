"""Tomo on the phone: the link to Tomo's Android app (android/) — over
Bluetooth from across the room, and through the internet link (remote.py)
from anywhere, for the app and for a browser.

The phone shows the chat as the computer does — every line with its
pictures, and the reply as it's being written — and a small Tomo walking
about the top of its screen as she walks about the desktop: a picture of
her drawn by the computer as she is right now, a few times a second, and
where she is. What's typed on the phone (with pictures from it) goes to
Tomo as if typed in the chat; a tap on the phone sends her walking there;
the phone can also start a new chat, and hide her at the side or bring her
out.

Over Bluetooth Classic (RFCOMM), as a service with Tomo's UUID, for phones
paired with this computer only (the link has to be authenticated and
encrypted): on Windows with Python's own Bluetooth sockets, the service made
known to phones with WSASetService; on Linux through BlueZ, as a profile
over D-Bus (jeepney). The internet link hands its connections over with
:meth:`Link.attach`, once they've shown they have its key. One phone (or
browser) at a time: a new one takes over, and the one before is told so.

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
* ``remote`` {link} — the internet link as it is now (null: closed), to
  a phone on Bluetooth only, so it can carry on from anywhere;
* ``pong``; ``bye`` {reason} — the link ends: ``elsewhere`` (another phone
  or browser took over: don't take it back unasked), ``closed`` (the
  internet link was closed or made anew), or none (Tomo is closing);
* over the internet link only, before ``hello`` (remote.py, devices.py):
  ``waiting`` — the device is new here, and Tomo is asking whoever is at the
  computer to let it in; ``bye`` {reason: ``denied``} — it's turned away
  (don't ask again unasked), or ``unanswered`` — no one answered in time.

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
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

from . import attachments, events
from .events import ChatLine, Role

log = logging.getLogger(__name__)

# Tomo's service: the app looks for this UUID on the computer it's paired with.
SERVICE_UUID = uuid.UUID("5d8a2a51-7f0e-4c27-9b1e-2a6f1d7c4e93")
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
RETRY_SECS = 60.0  # no Bluetooth (or it went away): look again this much later
BLUEZ_CHANNEL = 22  # the profile's RFCOMM channel, on Linux
BYE_SECS = 0.5  # time for a last message to go out, before the link is closed
BLUETOOTH, INTERNET = "bluetooth", "internet"  # how a phone came


class Unavailable(Exception):
    """No Bluetooth to listen with: no radio, no driver, no BlueZ."""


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

    sock: socket.socket
    address: str
    via: str = BLUETOOTH  # or INTERNET
    device: str = ""  # over the internet link: the device's key (devices.Device.key)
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
    """Tomo's side: listens for the phone and keeps what it's to be shown.
    ``name`` is Tomo's, as the phone shows it; ``listen`` makes the listener
    (Bluetooth: :func:`bluetooth`; the tests give one over TCP; None: none —
    the internet link alone, which hands its phones over with :meth:`attach`)."""

    def __init__(self, name: str = "Tomo", listen=BLUETOOTH) -> None:
        self.name = name
        self.listen = bluetooth if listen == BLUETOOTH else listen
        self.lock = threading.Lock()
        # What a phone that connects is shown.
        self.lines: deque[dict] = deque(maxlen=KEPT_LINES)
        self.draft = ""
        self.thinking = False
        self.hidden = False
        self.pictures: OrderedDict[str, str] = OrderedDict()  # id → file
        self.phone: Phone | None = None
        self.listener = None
        self.closing = threading.Event()
        self.requests: queue.SimpleQueue = queue.SimpleQueue()
        self.last_look = 0.0
        self.last_where = 0.0
        self.thread: threading.Thread | None = None
        self.remote: str | None = None  # the internet link, for a phone on Bluetooth

    def start(self) -> Link:
        if self.listen is not None:
            self.thread = threading.Thread(target=self._accepting, name="tomo-phone", daemon=True)
            self.thread.start()
        return self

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

    def set_remote(self, link: str | None) -> None:
        """The internet link has changed (None: it's closed): kept for a
        phone on Bluetooth, and passed on to the one connected now."""
        with self.lock:
            self.remote = link
            if self.phone is not None and self.phone.via == BLUETOOTH:
                self.phone.send({"type": "remote", "link": link})

    def drop(self, via: str, reason: str = "closed", device: str | None = None) -> None:
        """Let go of the phone in use if it came this way (the internet link
        is closing, or its key has changed) — and, given ``device``, only if
        it's that device (it's no longer let in)."""
        with self.lock:
            phone = self.phone
            if phone is None or phone.via != via or (device is not None and phone.device != device):
                phone = None
            else:
                self.phone = None
        if phone is not None:
            say_bye(phone, reason)
            log.info("the phone was let go (%s): %s", reason, phone.name or phone.address)
            self.requests.put({"type": "disconnected", "name": phone.name or phone.address})

    def close(self) -> None:
        """Tomo is closing: tell the phone, and stop listening."""
        self.closing.set()
        with self.lock:
            phone, self.phone = self.phone, None
        if phone is not None:
            say_bye(phone, None)
        listener = self.listener
        if listener is not None:
            listener.close()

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

    def _accepting(self) -> None:
        told = ""
        while not self.closing.is_set():
            try:
                listener = self.listen(self.name)
            except Unavailable as e:
                if str(e) != told:
                    log.info("no phone link for now: %s", e)
                    told = str(e)
                self.closing.wait(RETRY_SECS)
                continue
            self.listener = listener
            if self.closing.is_set():  # closed while it was being made
                listener.close()
                return
            log.info("waiting for a phone")
            try:
                while not self.closing.is_set():
                    self.attach(*listener.accept())
            except OSError as e:
                if not self.closing.is_set():
                    log.info("the phone link stopped listening: %s", e)
                    self.closing.wait(5.0)
            finally:
                self.listener = None
                listener.close()

    def attach(self, sock, address: str, via: str = BLUETOOTH, device: str = "") -> None:
        """A phone connected (``sock``: a socket, or anything that reads and
        writes like one; ``device``: which, over the internet link): it takes
        over from the last one, which is told so, and is shown the chat as it
        is."""
        phone = Phone(sock, address, via, device)
        with self.lock:
            old, self.phone = self.phone, phone
            phone.send({"type": "hello", "app": "tomo", "version": VERSION, "name": self.name,
                        "computer": host.node()})
            if via == BLUETOOTH:
                phone.send({"type": "remote", "link": self.remote})
            phone.send({"type": "transcript", "lines": list(self.lines)})
            if self.draft:
                phone.send({"type": "draft", "text": self.draft})
            phone.send({"type": "thinking", "on": self.thinking})
            phone.send({"type": "hidden", "on": self.hidden})
        if old is not None:
            log.info("a phone took over from %s", old.name or old.address)
            say_bye(old, "elsewhere")
        self.last_look = self.last_where = 0.0
        log.info("a phone connected (%s): %s", via, address)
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


# ---- listening ---------------------------------------------------------------------------------


def bluetooth(name: str):
    """This computer's Bluetooth listener, or :class:`Unavailable`."""
    if sys.platform == "win32":
        return WindowsListener(name)
    if sys.platform.startswith("linux"):
        return BluezListener(name)
    raise Unavailable(f"no phone link on {sys.platform} yet")


class TcpListener:
    """The link over TCP, on this computer only: for the tests."""

    def __init__(self, address: str = "127.0.0.1", port: int = 0) -> None:
        self.sock = socket.create_server((address, port))
        self.address = self.sock.getsockname()

    def accept(self) -> tuple[socket.socket, str]:
        sock, address = self.sock.accept()
        return sock, f"{address[0]}:{address[1]}"

    def close(self) -> None:
        self.sock.close()


# Windows: Winsock's Bluetooth (ws2bth.h, winsock2.h).
SOL_RFCOMM = 0x03
SO_BTH_AUTHENTICATE = 0x80000001 - 2**32  # as the C int that Python passes it as
SO_BTH_ENCRYPT = 0x00000002
BT_PORT_ANY = 0xFFFFFFFF
BTHPROTO_RFCOMM = 0x0003
NS_BTH = 16
RNRSERVICE_REGISTER, RNRSERVICE_DELETE = 0, 2


class WindowsListener:
    """Listens with Python's own Bluetooth sockets, on any free channel, and
    has Windows publish the service (SDP) so phones find it by its UUID."""

    def __init__(self, name: str) -> None:
        if not hasattr(socket, "AF_BLUETOOTH"):
            raise Unavailable("this Python has no Bluetooth sockets")
        try:
            sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
        except OSError as e:
            raise Unavailable(f"no Bluetooth on this computer ({e.strerror or e})") from e
        try:
            # Phones paired with this computer only: authenticated and encrypted.
            sock.setsockopt(SOL_RFCOMM, SO_BTH_AUTHENTICATE, 1)
            sock.setsockopt(SOL_RFCOMM, SO_BTH_ENCRYPT, 1)
            sock.bind((getattr(socket, "BDADDR_ANY", "00:00:00:00:00:00"), BT_PORT_ANY))
            sock.listen(1)
            address, channel = sock.getsockname()
            self.service = WindowsService(name, address, channel)
        except OSError as e:
            sock.close()
            raise Unavailable(f"Bluetooth isn't ready — is it on? ({e.strerror or e})") from e
        self.sock = sock
        log.info("phone link: Bluetooth, channel %s", channel)

    def accept(self) -> tuple[socket.socket, str]:
        sock, address = self.sock.accept()
        return sock, address[0] if isinstance(address, tuple) else str(address)

    def close(self) -> None:
        self.service.remove()
        self.sock.close()


def windows_structs():
    """Winsock's structures for publishing a Bluetooth service, by ctypes
    (as laid out on 64-bit Windows; SOCKADDR_BTH is packed)."""
    import ctypes

    dword, word, ushort, ulong = ctypes.c_uint32, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32

    class Guid(ctypes.Structure):
        _fields_ = [("Data1", dword), ("Data2", word), ("Data3", word), ("Data4", ctypes.c_ubyte * 8)]

    class SockaddrBth(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("addressFamily", ushort), ("btAddr", ctypes.c_ulonglong), ("serviceClassId", Guid),
                    ("port", ulong)]

    class SocketAddress(ctypes.Structure):
        _fields_ = [("lpSockaddr", ctypes.c_void_p), ("iSockaddrLength", ctypes.c_int)]

    class CsaddrInfo(ctypes.Structure):
        _fields_ = [("LocalAddr", SocketAddress), ("RemoteAddr", SocketAddress), ("iSocketType", ctypes.c_int),
                    ("iProtocol", ctypes.c_int)]

    class WsaQuerySet(ctypes.Structure):
        _fields_ = [("dwSize", dword), ("lpszServiceInstanceName", ctypes.c_wchar_p),
                    ("lpServiceClassId", ctypes.POINTER(Guid)), ("lpVersion", ctypes.c_void_p),
                    ("lpszComment", ctypes.c_wchar_p), ("dwNameSpace", dword), ("lpNSProviderId", ctypes.c_void_p),
                    ("lpszContext", ctypes.c_wchar_p), ("dwNumberOfProtocols", dword),
                    ("lpafpProtocols", ctypes.c_void_p), ("lpszQueryString", ctypes.c_wchar_p),
                    ("dwNumberOfCsAddrs", dword), ("lpcsaBuffer", ctypes.POINTER(CsaddrInfo)),
                    ("dwOutputFlags", dword), ("lpBlob", ctypes.c_void_p)]

    return Guid, SockaddrBth, CsaddrInfo, WsaQuerySet


class WindowsService:
    """Tomo's service record, published while Tomo listens (WSASetService)."""

    def __init__(self, name: str, address: str, channel: int) -> None:
        import ctypes

        guid, sockaddr_bth, csaddr_info, wsa_query_set = windows_structs()
        self.ws2 = ctypes.WinDLL("ws2_32")
        self.ws2.WSASetServiceW.argtypes = [ctypes.POINTER(wsa_query_set), ctypes.c_int, ctypes.c_ulong]
        self.ws2.WSASetServiceW.restype = ctypes.c_int
        self.ws2.WSAGetLastError.restype = ctypes.c_int
        u = SERVICE_UUID
        # All kept: the record points into them.
        self.guid = guid(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))
        self.local = sockaddr_bth(socket.AF_BLUETOOTH, int(address.replace(":", ""), 16), guid(), channel)
        self.csaddr = csaddr_info()
        self.csaddr.LocalAddr.lpSockaddr = ctypes.addressof(self.local)
        self.csaddr.LocalAddr.iSockaddrLength = ctypes.sizeof(self.local)
        self.csaddr.iSocketType = socket.SOCK_STREAM
        self.csaddr.iProtocol = BTHPROTO_RFCOMM
        self.query = wsa_query_set()
        self.query.dwSize = ctypes.sizeof(wsa_query_set)
        self.query.lpszServiceInstanceName = name
        self.query.lpServiceClassId = ctypes.pointer(self.guid)
        self.query.lpszComment = f"{name}, on the phone"
        self.query.dwNameSpace = NS_BTH
        self.query.dwNumberOfCsAddrs = 1
        self.query.lpcsaBuffer = ctypes.pointer(self.csaddr)
        if self.ws2.WSASetServiceW(ctypes.byref(self.query), RNRSERVICE_REGISTER, 0) != 0:
            raise OSError(self.ws2.WSAGetLastError(), "Windows wouldn't publish the service (WSASetService)")
        self.published = True

    def remove(self) -> None:
        import ctypes

        if self.published:
            self.published = False
            self.ws2.WSASetServiceW(ctypes.byref(self.query), RNRSERVICE_DELETE, 0)


class BluezListener:
    """Linux: BlueZ listens for Tomo's profile and hands over each
    connection (Profile1.NewConnection) — from paired phones only."""

    PATH = "/org/tomo/phone"

    def __init__(self, name: str) -> None:
        try:
            from jeepney import DBusAddress, MessageType, new_method_call
            from jeepney.io.blocking import open_dbus_connection
        except ImportError as e:
            raise Unavailable("the phone link needs jeepney on Linux (pip install jeepney)") from e
        try:
            self.conn = open_dbus_connection(bus="SYSTEM", enable_fds=True)
        except Exception as e:  # no system bus (a container, say)
            raise Unavailable(f"no D-Bus system bus ({e})") from e
        manager = DBusAddress("/org/bluez", bus_name="org.bluez", interface="org.bluez.ProfileManager1")
        options = {"Name": ("s", name), "Role": ("s", "server"), "Channel": ("q", BLUEZ_CHANNEL),
                   "RequireAuthentication": ("b", True), "RequireAuthorization": ("b", False),
                   "AutoConnect": ("b", False)}
        self.unregister = new_method_call(manager, "UnregisterProfile", "o", (self.PATH,))
        try:
            reply = self.conn.send_and_get_reply(
                new_method_call(manager, "RegisterProfile", "osa{sv}", (self.PATH, str(SERVICE_UUID), options)),
                timeout=10)
        except Exception as e:  # no BlueZ, or it's stuck
            self.conn.close()
            raise Unavailable(f"BlueZ isn't answering ({e})") from e
        if reply.header.message_type == MessageType.error:
            self.conn.close()
            raise Unavailable(f"BlueZ wouldn't take Tomo's profile: {reply.body}")

    def accept(self) -> tuple[socket.socket, str]:
        from jeepney import HeaderFields, MessageType, new_error, new_method_return

        while True:
            message = self.conn.receive()
            fields = message.header.fields
            if message.header.message_type != MessageType.method_call or fields.get(HeaderFields.path) != self.PATH:
                continue
            member = fields.get(HeaderFields.member)
            if member == "NewConnection":
                device, fd, _properties = message.body
                sock = socket.socket(fileno=fd.to_raw_fd())
                self.conn.send(new_method_return(message))
                return sock, device.rsplit("/dev_", 1)[-1].replace("_", ":")
            if member in ("Release", "RequestDisconnection"):
                self.conn.send(new_method_return(message))
            else:
                self.conn.send(new_error(message, "org.bluez.Error.NotSupported"))

    def close(self) -> None:
        try:
            self.conn.send(self.unregister)
        except Exception:  # noqa: BLE001, S110 - closing anyway
            pass
        self.conn.close()
