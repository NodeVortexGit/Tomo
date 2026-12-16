"""Tomo from anywhere: the phone link (phone.py) over the internet, through
a Cloudflare quick tunnel — a temporary https://<words>.trycloudflare.com
address that needs no Cloudflare account — for Tomo's phone app and for any
browser.

Off until it's asked for: ``/link on`` in the chat (slash.py), or
``TOMO_REMOTE=true`` in ``.env`` to open it whenever Tomo starts. Then:

* a web server on this computer only (127.0.0.1, a free port): at ``/`` the
  page for browsers (remote.html), at ``/link`` the phone link, a WebSocket;
* Cloudflare's program, ``cloudflared`` — from the PATH, or Tomo's own copy,
  downloaded the first time (:func:`cloudflared`) — run as ``cloudflared
  tunnel --url http://127.0.0.1:<port>``: it asks trycloudflare.com for an
  address and carries to the server what reaches it. The address is new
  each time the program starts: with Tomo, or after it has stopped;
* the link to hand out: that address and, after ``#k=``, a key made for
  this run (32 random bytes; ``/link new`` makes another, and the link
  handed out before stops working). A browser never sends what follows
  ``#``, so the key reaches no server: the page reads it from the link, and
  so does the app.

Everything on the link is encrypted end to end with that key. Cloudflare —
which sees what passes in the clear, as any https proxy does — carries only
ciphertext, and a connection without the key gets nowhere: it never comes
near the phone in use. How (:class:`Sealer`, :class:`Opener`):

1. The client opens ``wss://<address>/link`` and sends 16 random bytes, its
   nonce; the server answers with 16 of its own.
2. Both derive 64 bytes with HKDF-SHA256 (RFC 5869): the key, salted with
   the client's nonce then the server's, info ``tomo link 1``. The first 32
   are the key for what the client sends, the rest for what the server sends.
3. From then on every WebSocket message is binary, sealed with AES-256-GCM
   (no associated data) under a nonce that counts the messages each side
   has sealed (12 bytes, big-endian, from 0). Its plaintext is a byte —
   1: more of this message follows; 0: its end — then up to CHUNK bytes of a
   message of phone.py's protocol: a line of JSON, UTF-8, without the
   ``\\n``.
4. The client's first message must be its ``hello``. A server that can't
   open it closes the WebSocket with code 4401, and that's all.
5. The key isn't all: the device has to be let in too (devices.py). Its
   hello carries its own ID; one known here is let in (or turned away) at
   once, and about any other Tomo asks whoever is at the computer — Allow or
   Deny — while the device is told it's ``waiting`` (pings are answered
   meanwhile, and nothing else it sends goes anywhere). Turned away, it's
   told ``bye`` {reason: ``denied``}; with no answer in ASK_SECS,
   ``unanswered``.

No nonce is used twice (new keys for each connection, a count within it),
and a message replayed, reordered or from another connection doesn't open.
"""

from __future__ import annotations

import base64
import email.utils
import hashlib
import hmac
import http
import json
import logging
import os
import platform as host
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .devices import ASK_SECS, Choice, Device, Devices
from .phone import INTERNET, LINE_LIMIT, Link, encode

log = logging.getLogger(__name__)

INFO = b"tomo link 1"
KEY_BYTES = 32
NONCE_BYTES = 16
CHUNK = 64 * 1024  # bytes of a message in one WebSocket message
HELLO_LIMIT = 16 * 1024  # the client's first message, at most
HANDSHAKE_SECS = 15.0  # to show it has the key
MAX_HANDSHAKES = 8  # connections still showing it, at once
WRONG_KEY = 4401  # the close code for one that hasn't
NO_DEVICE_ID = 4426  # …and for a hello without the device's own ID (an older app or page)
POLL_SECS = 0.25  # while a device waits to be let in: how often the server looks for the answer
# How it went, for a device that asked to be let in: the bye's reason, if it isn't.
ALLOWED, DENIED, UNANSWERED, CLOSED, ELSEWHERE, BUSY, GONE = (
    "allowed", "denied", "unanswered", "closed", "elsewhere", "busy", "gone")
PAGE = Path(__file__).with_name("remote.html")

RELEASES = "https://github.com/cloudflare/cloudflared/releases/latest/download/"
REFRESH_DAYS = 90  # Tomo's own copy of cloudflared is fetched again when it's older
MIN_PROGRAM_BYTES = 5_000_000  # a download smaller than this isn't cloudflared
ADDRESS = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
UP = "Registered tunnel connection"  # cloudflared, once the address leads here
STAMPED = re.compile(r"^\d{4}-\d\d-\d\dT\S+ (?P<level>[A-Z]{3}) (?P<text>.*)$")
RETRY_SECS = (5, 15, 30, 60, 120, 300)  # waits after one failure in a row, two, …
REACH_SECS = 90.0  # for a new address to answer from here (before it's handed out anyway)
REACH_EVERY = 2.0  # seconds between tries


# ---- the link and its key ----------------------------------------------------------------------


def make_key() -> bytes:
    return secrets.token_bytes(KEY_BYTES)


def make_link(address: str, key: bytes) -> str:
    """What's handed out: the address, and the key after ``#k=``."""
    return f"{address.rstrip('/')}/#k={base64.urlsafe_b64encode(key).rstrip(b'=').decode('ascii')}"


def parse_link(link: str) -> tuple[str, bytes] | None:
    """A link's address and key (None: not a link of Tomo's)."""
    address, _, fragment = link.strip().partition("#")
    parts = urlsplit(address)
    if parts.scheme not in ("https", "http") or not parts.netloc:
        return None
    for field in fragment.split("&"):
        name, _, value = field.partition("=")
        if name == "k":
            try:
                key = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
            except ValueError:
                return None
            return (f"{parts.scheme}://{parts.netloc}", key) if len(key) == KEY_BYTES else None
    return None


# ---- sealing and opening -------------------------------------------------------------------------


def hkdf(key: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    """HKDF-SHA256 (RFC 5869)."""
    prk = hmac.new(salt, key, hashlib.sha256).digest()
    out, block, counter = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        out += block
        counter += 1
    return out[:length]


def session_keys(key: bytes, client_nonce: bytes, server_nonce: bytes) -> tuple[bytes, bytes]:
    """The keys for one connection: (what the client sends, what the server sends)."""
    both = hkdf(key, client_nonce + server_nonce, INFO, 2 * KEY_BYTES)
    return both[:KEY_BYTES], both[KEY_BYTES:]


def counted(count: int) -> bytes:
    return count.to_bytes(12, "big")


class Sealer:
    """One side's messages, sealed for the other."""

    def __init__(self, key: bytes) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        self.aead = AESGCM(key)
        self.count = 0

    def seal(self, message: bytes) -> list[bytes]:
        """``message`` as WebSocket messages: one per CHUNK bytes of it."""
        frames = []
        for start in range(0, max(len(message), 1), CHUNK):
            more = start + CHUNK < len(message)
            frames.append(self.aead.encrypt(counted(self.count), bytes([more]) + message[start:start + CHUNK], None))
            self.count += 1
        return frames


class Opener:
    """The other side's messages, opened: a message of more than ``limit``
    bytes, or one that doesn't open (sealed with another key, changed on the
    way, replayed, out of order), raises."""

    def __init__(self, key: bytes, limit: int = LINE_LIMIT) -> None:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        self.aead = AESGCM(key)
        self.count = 0
        self.limit = limit
        self.parts: list[bytes] = []
        self.size = 0

    def open(self, frame: bytes) -> bytes | None:
        """The message this WebSocket message ends (None: more of it to come)."""
        plain = self.aead.decrypt(counted(self.count), frame, None)  # InvalidTag
        self.count += 1
        if not plain or plain[0] > 1:
            raise ValueError("not a piece of a message")
        self.size += len(plain) - 1
        if self.size > self.limit:
            raise ValueError(f"a message over {self.limit} bytes")
        self.parts.append(plain[1:])
        if plain[0]:
            return None
        message = b"".join(self.parts)
        self.parts, self.size = [], 0
        return message


# ---- the web server --------------------------------------------------------------------------------


class Channel:
    """A phone (or a browser) on the internet link, as phone.Link sees it: a
    socket that carries lines of JSON — sealed and opened here."""

    def __init__(self, ws, sealer: Sealer, opener: Opener, first: bytes) -> None:
        self.ws, self.sealer, self.opener = ws, sealer, opener
        self.waiting = first + b"\n"  # its hello, opened while it showed it had the key
        self.sending = threading.Lock()
        self.closed = threading.Event()

    def recv(self, _size: int = 0) -> bytes:
        """The next message, as a line ("": the link has ended)."""
        if self.waiting:
            data, self.waiting = self.waiting, b""
            return data
        from websockets.exceptions import ConnectionClosed

        try:
            while True:
                frame = self.ws.recv()
                if not isinstance(frame, bytes):
                    raise ValueError("a text message")
                message = self.opener.open(frame)
                if message is not None:
                    return message + b"\n"
        except ConnectionClosed:
            pass
        except Exception as e:  # noqa: BLE001 - doesn't open: not from the one with the key
            log.info("internet link: a message that doesn't open (%s); closing", type(e).__name__)
        self.close()
        return b""

    def poll(self, timeout: float) -> bytes | None:
        """While the device waits to be let in: a message from it, if one
        comes within ``timeout`` seconds (None: none did). EOFError: it went."""
        from websockets.exceptions import ConnectionClosed

        try:
            frame = self.ws.recv(timeout=timeout)
        except TimeoutError:
            return None
        except ConnectionClosed as e:
            self.close()
            raise EOFError("the device went") from e
        try:
            if not isinstance(frame, bytes):
                raise ValueError("a text message")
            return self.opener.open(frame)
        except Exception as e:  # noqa: BLE001 - doesn't open: not from the one with the key
            log.info("internet link: a message that doesn't open (%s); closing", type(e).__name__)
            self.close()
            raise EOFError("a message that doesn't open") from e

    def sendall(self, data: bytes) -> None:
        from websockets.exceptions import ConnectionClosed

        try:
            with self.sending:
                for line in data.split(b"\n"):
                    if line:
                        for frame in self.sealer.seal(line):
                            self.ws.send(frame)
        except ConnectionClosed as e:
            raise OSError("the internet link has closed") from e

    def shutdown(self, _how=None) -> None:
        self.close()

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed.is_set():
            return
        self.closed.set()
        try:
            self.ws.close(code, reason)
        except Exception:  # noqa: BLE001, S110 - closed already
            pass


def page() -> bytes:
    """The page, its lines ending as a browser reads them: "\\n" only (a
    checkout on Windows may have "\\r\\n", and the policy's hashes are of
    what the browser reads)."""
    return PAGE.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def page_policy(page: bytes) -> str:
    """The page's Content-Security-Policy: its own script and style (by
    their hashes) and nothing else — no other scripts, nothing from
    elsewhere, connections back to this address only."""

    def hashes(tag: str) -> str:
        found = re.findall(rf"<{tag}>(.*?)</{tag}>".encode(), page, re.S)
        return " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(f).digest()).decode()}'" for f in found)

    return (f"default-src 'none'; script-src {hashes('script')}; style-src {hashes('style')}; "
            "img-src data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def respond(status: int, body: bytes, kind: str, policy: str = "default-src 'none'"):
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    headers = Headers([
        ("Date", email.utils.formatdate(usegmt=True)),
        ("Connection", "close"),
        ("Content-Length", str(len(body))),
        ("Content-Type", kind),
        ("Cache-Control", "no-store"),
        ("Referrer-Policy", "no-referrer"),
        ("X-Content-Type-Options", "nosniff"),
        ("Content-Security-Policy", policy),
    ])
    return Response(status, http.HTTPStatus(status).phrase, headers, body)


class Server:
    """Where the tunnel leads: a web server on this computer only — the page
    at ``/``, the phone link at ``/link``. A connection that shows it has
    ``key``, from a device that ``devices`` lets in (asking whoever is at the
    computer, if need be), is handed to ``link`` (a browser or a phone, the
    same)."""

    def __init__(self, link: Link, key: bytes, devices: Devices, port: int = 0) -> None:
        from websockets.sync.server import serve

        self.link, self.key, self.devices = link, key, devices
        self.lock = threading.Lock()  # the key, and handing a connection over
        self.closing = threading.Event()
        self.waiting: set[Channel] = set()  # devices waiting to be let in
        self.handshakes = threading.BoundedSemaphore(MAX_HANDSHAKES)
        self.page = page()
        self.policy = page_policy(self.page)
        self.server = serve(self.handle, "127.0.0.1", port, process_request=self.request, compression=None,
                            max_size=CHUNK + 64, ping_interval=20, ping_timeout=20, close_timeout=2,
                            server_header=None)
        self.port = self.server.socket.getsockname()[1]
        self.thread = threading.Thread(target=self.server.serve_forever, name="tomo-remote", daemon=True)
        self.thread.start()

    def request(self, _connection, request):
        path = urlsplit(request.path).path
        if path == "/link":
            return None  # the WebSocket
        if path in ("/", "/index.html"):
            return respond(200, self.page, "text/html; charset=utf-8", self.policy)
        return respond(404, b"Not here.\n", "text/plain; charset=utf-8")

    def handle(self, ws) -> None:
        if not self.handshakes.acquire(blocking=False):
            ws.close(1013, "busy")
            return
        try:
            shown = self.handshake(ws)
        finally:
            self.handshakes.release()
        if shown is None:
            return
        channel, device, key = shown
        who = (ws.request.headers.get("Cf-Connecting-Ip") if ws.request is not None else None) or ""
        who = re.sub(r"[^0-9A-Fa-f:.]", "", who)[:45]  # an IP address (Cloudflare's word for it), and nothing else
        allowed = self.devices.choice(device)
        if allowed is None:
            outcome = self.ask(channel, device, who, key)
        else:
            outcome = ALLOWED if allowed else DENIED
            if not allowed:
                log.info("internet link: %s (%s) is turned away, as remembered", device.name, device.what)
        if outcome == ALLOWED:
            with self.lock:
                if self.key is key and not self.closing.is_set():
                    self.link.attach(channel, f"internet {who}" if who else "internet", INTERNET, device.key)
                else:
                    outcome = CLOSED  # a new key, or closing, meanwhile
        if outcome == ALLOWED:
            channel.closed.wait()  # its own threads (phone.Link's) read and write
        elif outcome == BUSY:
            channel.close(1013, "busy")
        elif outcome == GONE:
            channel.close()
        else:
            farewell(channel, outcome)

    def ask(self, channel: Channel, device: Device, who: str, key: bytes) -> str:
        """Asks whoever is at the computer to let the device in, telling it
        to wait meanwhile: how it went (ALLOWED, or the bye's reason)."""
        request = self.devices.ask(device, who)
        if request is None:
            log.info("internet link: %s has to try again later: others are waiting for an answer", device.name)
            return BUSY
        with self.lock:
            self.waiting.add(channel)
        try:
            channel.sendall(encode({"type": "waiting"}))
            deadline = time.monotonic() + ASK_SECS
            while not request.done.is_set():
                if self.key is not key or self.closing.is_set():
                    return CLOSED
                left = deadline - time.monotonic()
                if left <= 0:
                    log.info("internet link: no one answered for %s", device.name)
                    return UNANSWERED
                message = channel.poll(min(left, POLL_SECS))
                if message is not None and kind_of(message) == "ping":
                    channel.sendall(encode({"type": "pong"}))  # anything else is dropped: it's not let in yet
        except (EOFError, OSError):
            return GONE
        finally:
            with self.lock:
                self.waiting.discard(channel)
            self.devices.withdraw(request)  # if it's still waiting
        if request.replaced:
            return ELSEWHERE
        return ALLOWED if request.allow else DENIED

    def handshake(self, ws) -> tuple[Channel, Device, bytes] | None:
        """The connection shows it has the key (see the module's notes): it,
        the device it's from, and the key it came with; or it's turned away
        (None)."""
        key = self.key
        try:
            nonce = ws.recv(timeout=HANDSHAKE_SECS)
            if not isinstance(nonce, bytes) or len(nonce) != NONCE_BYTES:
                raise ValueError("no nonce")
            mine = secrets.token_bytes(NONCE_BYTES)
            ws.send(mine)
            to_server, to_client = session_keys(key, nonce, mine)
            opener, sealer = Opener(to_server, HELLO_LIMIT), Sealer(to_client)
            first = None
            while first is None:
                frame = ws.recv(timeout=HANDSHAKE_SECS)
                if not isinstance(frame, bytes):
                    raise ValueError("a text message")
                first = opener.open(frame)
            hello = json.loads(first.decode("utf-8"))
            if not isinstance(hello, dict) or hello.get("type") != "hello":
                raise ValueError("no hello")
        except Exception as e:  # noqa: BLE001 - whatever went wrong, it doesn't get in
            log.info("internet link: turned away a connection without the key (%s)", type(e).__name__)
            try:
                ws.close(WRONG_KEY, "the link's key doesn't fit")
            except Exception:  # noqa: BLE001, S110 - gone already
                pass
            return None
        device = Device.from_hello(hello)
        if device is None:
            log.info("internet link: turned away a device without an ID of its own (an older app or page?)")
            try:
                ws.close(NO_DEVICE_ID, "update Tomo's app")
            except Exception:  # noqa: BLE001, S110 - gone already
                pass
            return None
        opener.limit = LINE_LIMIT
        return Channel(ws, sealer, opener, first), device, key

    def rekey(self, key: bytes) -> None:
        """A new key: whoever came with the old one is let go (and the ones
        waiting to be let in are told so)."""
        with self.lock:
            self.key = key
            waiting = list(self.waiting)
            self.link.drop(INTERNET)
        for channel in waiting:
            farewell(channel, CLOSED)

    def close(self) -> None:
        with self.lock:
            self.closing.set()
            waiting = list(self.waiting)
            self.link.drop(INTERNET)
        for channel in waiting:
            farewell(channel, CLOSED)
        self.server.shutdown()


def kind_of(message: bytes) -> str | None:
    """A message's type (None: it isn't a message of the protocol's)."""
    try:
        decoded = json.loads(message)
    except ValueError:
        return None
    return decoded.get("type") if isinstance(decoded, dict) else None


def farewell(channel: Channel, reason: str) -> None:
    """Tell a device that isn't let in why (the reason of a ``bye``), and close."""
    try:
        channel.sendall(encode({"type": "bye", "reason": reason}))
    except OSError:
        pass
    channel.close()


# ---- cloudflared -------------------------------------------------------------------------------


def program_name() -> str:
    """The file of Cloudflare's releases for this computer."""
    machine = host.machine().lower()
    arch = {"amd64": "amd64", "x86_64": "amd64", "arm64": "arm64", "aarch64": "arm64", "armv7l": "arm",
            "armv6l": "arm", "x86": "386", "i386": "386", "i686": "386"}.get(machine)
    if sys.platform == "win32" and arch in ("amd64", "386"):
        return f"cloudflared-windows-{arch}.exe"
    if sys.platform.startswith("linux") and arch is not None:
        return f"cloudflared-linux-{arch}"
    raise OSError(f"Cloudflare has no cloudflared for this computer ({sys.platform}, {machine})")


def download(name: str, target: Path) -> None:
    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    log.info("downloading Cloudflare's cloudflared (%s) to %s", name, target)
    with httpx.stream("GET", RELEASES + name, follow_redirects=True,
                      timeout=httpx.Timeout(60.0, connect=15.0)) as response:
        response.raise_for_status()
        with part.open("wb") as out:
            for chunk in response.iter_bytes(1 << 20):
                out.write(chunk)
    if part.stat().st_size < MIN_PROGRAM_BYTES:
        part.unlink(missing_ok=True)
        raise OSError("the download was too small to be cloudflared")
    if sys.platform != "win32":
        part.chmod(0o755)
    os.replace(part, target)


def cloudflared(tools: Path, chosen: Path | None = None, fetch: Callable[[str, Path], None] = download) -> Path:
    """Cloudflare's program: ``chosen`` (TOMO_CLOUDFLARED), else the one on
    the PATH, else Tomo's own copy in ``tools`` — downloaded from Cloudflare's
    releases on GitHub the first time, and again once it's REFRESH_DAYS old
    (Cloudflare stops serving versions much older than a year)."""
    if chosen is not None:
        if chosen.is_file():
            return chosen
        raise FileNotFoundError(f"TOMO_CLOUDFLARED points at {chosen}, which isn't there")
    if found := shutil.which("cloudflared"):
        return Path(found)
    target = tools / ("cloudflared.exe" if sys.platform == "win32" else "cloudflared")
    if target.is_file() and time.time() - target.stat().st_mtime < REFRESH_DAYS * 86400:
        return target
    try:
        fetch(program_name(), target)
    except Exception as e:
        if not target.is_file():
            raise
        log.info("couldn't fetch a newer cloudflared (%s); using the one there is", e)
    return target


def trouble(line: str) -> str | None:
    """What went wrong, if this line of cloudflared's says so."""
    stamped = STAMPED.match(line)
    if stamped is None:
        if "buffer size" in line:
            return None  # quic-go, on Linux: it would like bigger UDP buffers; the tunnel works all the same
        return line.strip()[:240] or None  # its last words, as it stops
    if stamped["level"] != "ERR":
        return None
    error = re.search(r'error="([^"]*)"', stamped["text"])
    return error.group(1)[:240] if error else None


def plainly(problem: str) -> str:
    """cloudflared's problem, as the chat tells it."""
    if "status 429" in problem:
        return "Cloudflare isn't giving out quick tunnels to this connection just now (too many requests)"
    if "no such host" in problem or "lookup" in problem:
        return f"Cloudflare can't be reached — is the internet on? ({problem})"
    return problem


def spawn(command: list[str]) -> subprocess.Popen:
    """cloudflared, with its log to read here (and no window on Windows)."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", creationflags=flags)
    if sys.platform == "win32":
        process.tomo_job = tie_to_tomo(process)
    return process


def tie_to_tomo(process: subprocess.Popen) -> int | None:
    """Windows: put cloudflared in a job that ends it when Tomo ends, even
    when Tomo is killed (the system closes the job's last handle, Tomo's).
    The job's handle, which :func:`untie` closes once cloudflared has ended."""
    try:
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not (kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
                and kernel32.AssignProcessToJobObject(job, int(process._handle))):  # noqa: SLF001
            error = ctypes.WinError(ctypes.get_last_error())
            kernel32.CloseHandle(job)
            raise error
        return job
    except Exception as e:  # noqa: BLE001 - it still runs, it just might outlive a killed Tomo
        log.debug("cloudflared isn't tied to Tomo: %s", e)
        return None


def untie(process: subprocess.Popen) -> None:
    """Windows: close cloudflared's job (which ends it, if it's still on)."""
    job, process.tomo_job = getattr(process, "tomo_job", None), None
    if job:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle(job)


def answers(address: str) -> str | None:
    """Whether Tomo's page answers at the tunnel's address from this
    computer, as it will for a phone (None), or what's in the way."""
    import httpx

    try:
        response = httpx.get(address + "/", timeout=10.0, follow_redirects=False)
    except httpx.HTTPError as e:
        return str(e) or type(e).__name__
    return None if response.status_code == 200 else f"Cloudflare answers {response.status_code}"


def end(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5)


class Tunnel:
    """cloudflared's quick tunnel to ``port`` here, kept open: started again
    (with a new address) whenever it stops, after a wait that grows with
    each failure in a row. ``program()`` is the command that starts
    cloudflared (without its arguments); ``tell(address, problem, wait)``
    hears how it goes: up at ``address``; or not (yet), and why — and, once
    it has stopped, in how many seconds it tries again.

    The address is told once it answers from here: Cloudflare has it a few
    seconds before the rest of the internet knows the name (a phone given it
    at once would find nothing there)."""

    def __init__(self, port: int, program: Callable[[], list[str]], config: Path,
                 tell: Callable[[str | None, str, float], None]) -> None:
        self.port, self.program, self.config, self.tell = port, program, config, tell
        self.stopping = threading.Event()
        self.process: subprocess.Popen | None = None
        self.telling = threading.Lock()  # an address told only while its cloudflared runs
        self.running: object | None = None  # that run of cloudflared
        self.thread = threading.Thread(target=self._run, name="tomo-tunnel", daemon=True)

    def start(self) -> Tunnel:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stopping.set()
        if (process := self.process) is not None:
            end(process)
        self.thread.join(10)

    def _run(self) -> None:
        failures = 0
        while not self.stopping.is_set():
            try:
                program = self.program()
            except Exception as e:  # noqa: BLE001 - told in the chat, and tried again
                up, problem = False, f"Tomo couldn't get Cloudflare's program, cloudflared: {e}"
            else:
                up, problem = self._once(program)
            if self.stopping.is_set():
                return
            failures = 1 if up else failures + 1
            wait = RETRY_SECS[min(failures, len(RETRY_SECS)) - 1]
            log.info("the tunnel is down (%s); trying again in %d s", problem, wait)
            with self.telling:
                self.tell(None, problem, wait)
            self.stopping.wait(wait)

    def _once(self, program: list[str]) -> tuple[bool, str]:
        """One run of cloudflared, until it stops: whether it was up, and
        the last trouble it told of."""
        command = [*program, "tunnel", "--no-autoupdate", "--grace-period", "2s", "--config", str(self.config),
                   "--url", f"http://127.0.0.1:{self.port}"]
        try:
            process = spawn(command)
        except OSError as e:
            return False, f"cloudflared wouldn't start: {e}"
        self.process = process
        running = self.running = object()
        if self.stopping.is_set():
            end(process)
        address, up, problem = None, False, ""
        for line in process.stdout:
            line = line.rstrip()
            log.debug("cloudflared: %s", line)
            if address is None and (found := ADDRESS.search(line)):
                address = found.group(0)
            elif address is not None and not up and UP in line:
                up = True
                log.info("the tunnel is up: %s", address)
                threading.Thread(target=self._reached, args=(address, running), name="tomo-tunnel-reach",
                                 daemon=True).start()
            elif (said := trouble(line)) is not None:
                problem = plainly(said)
                if not up:
                    with self.telling:
                        self.tell(None, problem, 0)
        process.wait()
        with self.telling:
            self.running = None
        untie(process)
        self.process = None
        return up, problem or f"cloudflared stopped (exit code {process.returncode})"

    def _reached(self, address: str, running: object) -> None:
        """Tells the address once it answers from here — or after REACH_SECS
        anyway, saying what's in the way (this network may not reach it, while
        a phone on another one does)."""
        deadline = time.monotonic() + REACH_SECS
        while (problem := answers(address)) is not None and time.monotonic() < deadline:
            log.debug("the tunnel's address doesn't answer yet: %s", problem)
            if self.stopping.wait(REACH_EVERY) or self.running is not running:
                return
        with self.telling:
            if self.running is running and not self.stopping.is_set():
                if problem is not None:
                    log.info("the tunnel's address doesn't answer from here: %s", problem)
                self.tell(address, "" if problem is None else
                          f"from this computer the address doesn't answer yet ({problem}) — it may take a minute", 0)


# ---- all together --------------------------------------------------------------------------------


@dataclass(frozen=True)
class State:
    """The internet link as it is: closed (``on`` False), opening (no
    ``link`` yet: ``problem`` says what's in the way, if anything, and
    ``retry_in`` when cloudflared tries again after a failure), or open."""

    on: bool
    link: str | None = None
    problem: str = ""
    retry_in: float = 0.0


class Remote:
    """Tomo's internet link: the server, the tunnel and the key, opened and
    closed as asked (slash.py's /link). ``link`` is the phone link the
    connections are handed to, and told the link for a phone on Bluetooth;
    ``devices``, who may come (kept in ``devices.json`` in ``data_dir``);
    ``watch`` hears of each change."""

    def __init__(self, link: Link, data_dir: Path, tools: Path, chosen: Path | None = None,
                 program: Callable[[], list[str]] | None = None) -> None:
        self.link, self.data_dir = link, data_dir
        self.devices = Devices(data_dir / "devices.json")
        self.program = program or (lambda: [str(cloudflared(tools, chosen))])
        self.lock = threading.RLock()
        self.server: Server | None = None
        self.tunnel: Tunnel | None = None
        self.key: bytes | None = None
        self.address: str | None = None
        self.problem = ""
        self.retry_at = 0.0
        self.watchers: list[Callable[[State], None]] = []

    @property
    def on(self) -> bool:
        return self.server is not None

    def state(self) -> State:
        with self.lock:
            if self.server is None:
                return State(False)
            link = make_link(self.address, self.key) if self.address and self.key else None
            return State(True, link, self.problem, max(0.0, self.retry_at - time.monotonic()) if self.retry_at else 0.0)

    def watch(self, callback: Callable[[State], None]) -> None:
        self.watchers.append(callback)

    def start(self) -> None:
        with self.lock:
            if self.server is not None:
                return
            self.key = make_key()
            self.server = Server(self.link, self.key, self.devices)
            config = self.data_dir / "cloudflared.yml"  # Tomo's own: a user's own tunnel's settings stay out of it
            try:
                config.write_text("no-autoupdate: true\n", encoding="utf-8")
            except OSError as e:
                log.warning("couldn't write %s: %s", config, e)
            self.address, self.problem, self.retry_at = None, "", 0.0
            self.tunnel = Tunnel(self.server.port, self.program, config, self._told).start()
            log.info("the internet link is opening (the server is on 127.0.0.1:%d)", self.server.port)
        self._tell()

    def stop(self) -> None:
        with self.lock:
            server, tunnel = self.server, self.tunnel
            self.server = self.tunnel = None
            self.key = self.address = None
            self.problem, self.retry_at = "", 0.0
        if server is None:
            return
        tunnel.stop()
        server.close()
        self.devices.moved(None)
        self.link.set_remote(None)
        log.info("the internet link is closed")
        self._tell()

    def renew(self) -> None:
        """A new key: the link handed out so far stops working, and whoever
        came with it is let go (the address stays)."""
        with self.lock:
            if self.server is None:
                return
            self.key = make_key()
            self.server.rekey(self.key)
            link = self.state().link
        self.link.set_remote(link)
        log.info("the internet link has a new key")
        self._tell()

    def _told(self, address: str | None, problem: str, wait: float) -> None:
        """What the tunnel says (see :class:`Tunnel`)."""
        with self.lock:
            if self.tunnel is None:
                return  # closed meanwhile
            moved = address != self.address
            self.address, self.problem = address, problem
            self.retry_at = time.monotonic() + wait if wait > 0 else 0.0
            link = self.state().link
        if moved:
            self.devices.moved(address)
            self.link.set_remote(link)
        self._tell()

    def forget(self, choices: list[Choice]) -> None:
        """These devices are asked about again next time (devices.Choice):
        one of them using Tomo now is let go."""
        self.devices.forget(choices)
        for choice in choices:
            self.link.drop(INTERNET, "denied", device=choice.device.key)

    def _tell(self) -> None:
        state = self.state()
        for callback in list(self.watchers):
            try:
                callback(state)
            except Exception:  # noqa: BLE001 - one listener mustn't stop the others
                log.exception("the internet link's watcher failed")


def qr_picture(link: str, folder: Path) -> Path:
    """The link as a QR code for a phone's camera: a PNG in ``folder``, one
    per link (the one before is removed)."""
    import segno

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"tomo-link-{hashlib.blake2s(link.encode(), digest_size=5).hexdigest()}.png"
    for old in folder.glob("tomo-link-*.png"):
        if old != path:
            old.unlink(missing_ok=True)
    if not path.is_file():
        segno.make(link, error="m", micro=False).save(path, scale=10, border=4)
    return path
