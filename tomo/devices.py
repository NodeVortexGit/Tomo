"""Who may use Tomo through its internet link (remote.py): a device asks the
first time it comes, and whoever is at the computer answers in Tomo's window
— Allow or Deny, and whether to remember the choice (body/asking.py).

A device is told apart by an ID of its own: random bytes (base64url, 16 or
more of them; Tomo's app and page make 32), made on the device the first
time and sent in its hello (``device_id``) — sealed, like everything on the
link, so only Tomo sees it. Not by its MAC address: that doesn't cross the
internet (all that comes through the tunnel comes from cloudflared, on this
computer), phones make up a new one for each network, and it's easy to fake.
The link's key is still needed first: a device without it is turned away
before it can ask.

* Tomo's app keeps its ID for good: once remembered here, it's let in (or
  turned away) without asking, until ``/link forget`` (slash.py).
* A browser keeps its ID for the page's address (a page's storage is its
  address's own), and the address is new whenever the tunnel starts again:
  a browser's choice lasts until then, remembered or not.
* A choice that isn't remembered lasts until Tomo closes if the device was
  let in, and only for that time if it was turned away: it may ask again.

What's remembered is kept in ``devices.json`` in Tomo's data folder: for
each app, a hash of its ID (not the ID), its name, the choice, and when it
was made and last used.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)

APP, BROWSER = "app", "browser"
ID_FORMAT = re.compile(r"[A-Za-z0-9_-]{22,128}")  # base64url: 16 random bytes or more
HASHED = re.compile(r"[0-9a-f]{64}")
NAME_LIMIT = 80  # characters of a device's name
ASK_SECS = 120.0  # how long a device waits for an answer: then it's told no one answered
MAX_ASKING = 3  # devices waiting for an answer at once (more are told to try later)
FILE_VERSION = 1


@dataclass(frozen=True)
class Device:
    """A device on the internet link, as its hello has it: ``key`` is a hash
    of its ID (the ID stays between the device and Tomo)."""

    key: str
    name: str
    kind: str = APP  # or BROWSER

    @classmethod
    def from_hello(cls, hello: dict) -> Device | None:
        """The device that sent this hello (None: it has no ID — an app or
        page older than this Tomo)."""
        given = hello.get("device_id")
        if not isinstance(given, str) or not ID_FORMAT.fullmatch(given):
            return None
        kind = BROWSER if hello.get("kind") == BROWSER else APP
        return cls(hashlib.sha256(given.encode("ascii")).hexdigest(), plain(hello.get("device")), kind)

    @property
    def what(self) -> str:
        return "a browser" if self.kind == BROWSER else "Tomo's app"


@dataclass
class Choice:
    """What was answered for a device: let in or turned away, and whether
    it's remembered."""

    device: Device
    allow: bool
    remembered: bool
    made: float = field(default_factory=time.time)  # when it was answered
    used: float = 0.0  # when the device last came (0: not since)
    address: str = ""  # a browser's: the link's address it was answered at

    @property
    def kept(self) -> bool:
        """Kept in devices.json (an app's, remembered)."""
        return self.remembered and self.device.kind == APP


@dataclass(eq=False)
class Request:
    """A device waiting for an answer."""

    number: int
    device: Device
    where: str  # its internet address, as Cloudflare saw it ("": not known)
    lookalike: bool  # a device let in before has its name, but this isn't that one
    asked: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event)
    allow: bool | None = None  # the answer (None: none — it went, or asked again elsewhere)
    replaced: bool = False  # the same device asked again, on another connection

    @property
    def left(self) -> float:
        """Seconds until it's told no one answered."""
        return max(0.0, ASK_SECS - (time.monotonic() - self.asked))


class Devices:
    """The choices made and the requests waiting, for the server (which
    asks), the window (which answers) and /link (which lists and forgets).
    ``path``: where remembered choices are kept (None: nowhere — the tests)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.choices: dict[str, Choice] = {}
        self.asking: list[Request] = []
        self.numbers = itertools.count(1)
        self.address = ""  # the link's address now ("": none)
        self.watchers: list[Callable[[], None]] = []
        self._load()

    def watch(self, callback: Callable[[], None]) -> None:
        """``callback()`` whenever a request comes or goes."""
        self.watchers.append(callback)

    # ---- the server's side ---------------------------------------------------------------------

    def choice(self, device: Device) -> bool | None:
        """Whether this device is let in (True), turned away (False), or to
        be asked about (None)."""
        with self.lock:
            choice = self.choices.get(device.key)
            if choice is None:
                return None
            if choice.device.name != device.name:  # renamed on the device
                choice.device = replace(choice.device, name=device.name)
            choice.used = time.time()
            if choice.kept:
                self._save()
            return choice.allow

    def ask(self, device: Device, where: str = "") -> Request | None:
        """A request for whoever is at the computer (None: too many are
        waiting already). One from the same device replaces it."""
        with self.lock:
            for old in [r for r in self.asking if r.device.key == device.key]:
                old.replaced = True
                self.asking.remove(old)
                old.done.set()
            if len(self.asking) >= MAX_ASKING:
                return None
            lookalike = any(c.allow and alike(c.device.name, device.name) and c.device.key != device.key
                            for c in self.choices.values())
            request = Request(next(self.numbers), device, where, lookalike)
            self.asking.append(request)
        log.info("%s (%s%s) asks to use Tomo", device.name, device.what, f", from {where}" if where else "")
        self._tell()
        return request

    def withdraw(self, request: Request) -> None:
        """The request goes unanswered (the device went, or no one answered
        in time)."""
        with self.lock:
            if request not in self.asking:
                return
            self.asking.remove(request)
        request.done.set()
        self._tell()

    # ---- the window's side ----------------------------------------------------------------------

    def waiting(self) -> list[Request]:
        """The requests waiting for an answer, oldest first."""
        with self.lock:
            return list(self.asking)

    def answer(self, request: Request, allow: bool, remember: bool) -> None:
        """Whoever is at the computer answered."""
        with self.lock:
            if request not in self.asking:
                return  # it went meanwhile
            self.asking.remove(request)
            request.allow = allow
            if allow or remember:  # turned away just this once: nothing to keep
                self.choices[request.device.key] = Choice(
                    request.device, allow, remember, used=time.time(),
                    address=self.address if request.device.kind == BROWSER else "")
                if remember and request.device.kind == APP:
                    self._save()
        log.info("%s (%s) was %s%s", request.device.name, request.device.what, "let in" if allow else "turned away",
                 ", remembered" if remember else "")
        request.done.set()
        self._tell()

    # ---- /link devices, /link forget --------------------------------------------------------------

    def known(self) -> list[Choice]:
        """The choices there are: remembered first, then the rest, each in
        the order they were made."""
        with self.lock:
            return sorted(self.choices.values(), key=lambda c: (not c.remembered, c.made))

    def forget(self, choices: list[Choice]) -> None:
        """These devices are asked about again next time."""
        with self.lock:
            kept = False
            for c in choices:
                if self.choices.get(c.device.key) is c:
                    del self.choices[c.device.key]
                    kept |= c.kept
            if kept:
                self._save()

    def moved(self, address: str | None) -> None:
        """The link's address now (None: closed). A browser at another
        address has another ID: the choices made for browsers before go."""
        with self.lock:
            self.address = address or ""
            for key in [k for k, c in self.choices.items() if c.device.kind == BROWSER and c.address != self.address]:
                del self.choices[key]

    # ---- devices.json ---------------------------------------------------------------------------------

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            log.warning("couldn't read the devices' choices (%s): %s", self.path, e)
            return
        for entry in data.get("devices", []) if isinstance(data, dict) else []:
            try:
                key = str(entry["id_sha256"])
                if not HASHED.fullmatch(key):
                    continue
                self.choices[key] = Choice(Device(key, plain(entry.get("name")), APP), bool(entry["allow"]), True,
                                           made=seconds(entry.get("made")), used=seconds(entry.get("used")))
            except (KeyError, TypeError, AttributeError):
                continue

    def _save(self) -> None:
        """With the lock held: the remembered choices, to devices.json."""
        if self.path is None:
            return
        entries = [{"id_sha256": c.device.key, "name": c.device.name, "allow": c.allow, "made": stamp(c.made),
                    "used": stamp(c.used) if c.used else None}
                   for c in sorted(self.choices.values(), key=lambda c: c.made) if c.kept]
        text = json.dumps({"version": FILE_VERSION, "devices": entries}, ensure_ascii=False, indent=2) + "\n"
        part = self.path.with_name(self.path.name + ".part")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            part.write_text(text, encoding="utf-8")
            os.replace(part, self.path)
        except OSError as e:
            log.warning("couldn't keep the devices' choices (%s): %s", self.path, e)

    def _tell(self) -> None:
        for callback in list(self.watchers):
            try:
                callback()
            except Exception:  # noqa: BLE001 - one listener mustn't stop the others
                log.exception("a watcher of the devices failed")


def plain(name) -> str:
    """A device's name as it's shown: its own words, without what doesn't
    show (control and format characters: zero-width spaces, right-to-left
    marks — a name that looks like another but isn't), one space between
    words, NAME_LIMIT characters at most."""
    text = unicodedata.normalize("NFKC", str(name or ""))
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("C") or ch.isspace())
    return " ".join(text.split())[:NAME_LIMIT] or "A device"


def alike(a: str, b: str) -> bool:
    """Whether two names would pass for each other."""
    return a.casefold() == b.casefold()


def stamp(when: float) -> str:
    return datetime.fromtimestamp(when, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def seconds(text) -> float:
    """A time from devices.json (0: none, or not one)."""
    if not isinstance(text, str):
        return 0.0
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return 0.0
