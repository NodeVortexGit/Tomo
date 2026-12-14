"""Every chat, findable by meaning: each line and each picture, with when it
was said — the date, the time and the year — in ChromaDB, embedded by
EmbeddingGemma 2. That's Google's small embedding model: it puts text in
100+ languages and pictures in one space, so "do I have cheese in the
fridge?" finds "I bought cheese, it's in the fridge" from April, in English
or Bulgarian, and the photo of the fridge sent with it.

How it fits together:

- The lines themselves are kept as they're said (db.py, ``messages``). The
  archive (``archive``) is their index by meaning: every line — a long one
  in pieces — and every picture the user sent, each with its chat, who said
  it and when. It's built in the background, only while no one is talking,
  from the lines kept: at the first start, every chat there is; after that,
  each turn's lines. A deleted chat takes its lines and pictures with it.
- The model runs in Ollama, on the CPU (the graphics card is the brain's):
  ``ollama pull embeddinggemma-2``. A line takes about a tenth of a second,
  a picture a few seconds. Without it (or with LM Studio and no Ollama) the
  archive waits and tries again later; recall still finds lines by their
  words meanwhile.
- Each turn, the user's message is looked up (:meth:`Archive.related`): what
  earlier chats hold that clearly bears on it goes to the model with it,
  dated, and the pictures themselves too, for it to see — those found by
  what they show, and those sent with (or a few minutes from) a line found:
  "I bought cheese", then the photo of the fridge. It can show one with its
  answer (show_picture). recall searches the same way, more widely, between
  dates if it likes (:meth:`Archive.search`).

How close is close enough was measured with embeddinggemma-2 on questions
and lines in English and Bulgarian, among 545 unrelated real lines and 20
photos: a match has to stand out from the rest of what the question looks
like — the score of the tenth best line, or the sixth best picture — and
reach a minimum. Pictures score lower than text against a question, so they
have bars of their own.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import httpx

from . import attachments as attached
from .events import Attachment, ChatLine, Role

log = logging.getLogger(__name__)

OLLAMA = "http://127.0.0.1:11434"
# EmbeddingGemma's prompts, from its model card: a question, and what's searched.
QUERY = "task: search result | query: "
DOCUMENT = "title: none | text: "
PIECE_CHARS = 800  # a long line goes in pieces of about this many characters
LINES_A_REQUEST = 16  # lines embedded in one request (pictures go one at a time)
LINES_A_ROUND = 64  # lines read from the memory at a time
EMBED_TIMEOUT = 300.0  # a picture on a slow CPU, or the model loading
LOOKUP_TIMEOUT = 3.0  # a turn's lookup never holds the reply up longer than this
RETRY_SECS = 600.0  # without the model (or Ollama), look again this much later
QUIET_SECS = 20.0  # the archive grows only once no one has talked for this long
QUOTED_CHARS = 300  # of a line, at most, in what the model is given

# How close is close enough (cosine similarity, 1 = the same): see above.
LINE_RANK, LINE_MARGIN, LINE_MIN, LINE_ALONE, LINE_FLOOR_CAP = 10, 0.065, 0.74, 0.79, 0.75
PICTURE_RANK, PICTURE_MARGIN, PICTURE_MIN, PICTURE_ALONE, PICTURE_FLOOR_CAP = 6, 0.06, 0.64, 0.65, 0.60
LOOSER = 0.035  # what recall lets through beyond a turn's own lookup
SHOWN_LINES = 3  # a turn's lookup: at most this many lines…
SHOWN_PICTURES = 2  # …and pictures go with the message
FOUND_LIMIT = 8  # recall: at most this many
AROUND_MS = 5 * 60_000  # a picture sent this close to a line found, in its chat, comes with it

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


class Unavailable(Exception):
    """There's no model to embed with right now: no Ollama, no
    embeddinggemma-2, or it didn't answer in time. Tried again later."""


class Refused(Exception):
    """The model can't embed this one (a broken picture, or a text-only
    model given a picture). Skipped."""


@dataclass(frozen=True)
class Found:
    """A line, or a picture, from the chats."""

    kind: str  # "line" | "picture"
    text: str  # the line (or the piece of it that matched); a picture's: the words sent with it
    role: Role
    at_ms: int
    chat: str
    seq: int
    score: float = 0.0
    picture: Attachment | None = None


def local(at_ms: int) -> datetime:
    """A moment, in ms, as the time here (the computer's time zone)."""
    return datetime.fromtimestamp(at_ms / 1000, tz=UTC).astimezone()


def when(at_ms: int) -> str:
    """When something was said, in full: "Wednesday 1 April 2026, 18:42"."""
    t = local(at_ms)
    return f"{WEEKDAYS[t.weekday()]} {t.day} {MONTHS[t.month - 1]} {t.year}, {t:%H:%M}"


def stamp(at_ms: int) -> dict:
    """The fields a record keeps about when it was said."""
    t = local(at_ms)
    return {"at_ms": int(at_ms), "date": t.strftime("%Y-%m-%d"), "time": t.strftime("%H:%M"), "year": t.year,
            "month": t.month, "day": t.day, "weekday": WEEKDAYS[t.weekday()]}


def pieces(text: str, size: int = PIECE_CHARS) -> list[str]:
    """``text`` in pieces of about ``size`` characters, cut after a sentence
    (or a line, or at least a word) where it can be: each is found on its
    own, so a long message's every part can be."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    out, rest = [], text
    while len(rest) > size:
        window = rest[:size]
        cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind("\n"))
        if cut < size // 3:
            cut = window.rfind(" ")
        cut = cut + 1 if cut >= size // 3 else size
        out.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return [p for p in out if p]


def short(text: str, limit: int = QUOTED_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def keep_alive(value: str):
    """Ollama takes a duration ("1h") or a number of seconds (-1: always)."""
    try:
        return int(value.strip())
    except ValueError:
        return value.strip() or "1h"


class Embedder:
    """EmbeddingGemma 2 in Ollama, on the CPU. ``server``: the brain's
    (AiClient.server) — its Ollama, when the brain thinks with one;
    otherwise Ollama's usual address."""

    def __init__(self, model: str, server: Callable[[], Awaitable[object]] | None = None,
                 http: httpx.AsyncClient | None = None, keep: str = "1h") -> None:
        self.model = model
        self.server = server
        self.http = http or httpx.AsyncClient(timeout=EMBED_TIMEOUT)
        self.keep = keep
        self.missing_until = 0.0  # not asked again before this (time.monotonic())
        self.why_missing = ""

    def ready(self) -> bool:
        return bool(self.model) and time.monotonic() >= self.missing_until

    async def url(self) -> str:
        if self.server is not None:
            try:
                server = await self.server()
            except LookupError:  # the brain has no model: Ollama may still be there
                return OLLAMA
            if getattr(getattr(server, "api", None), "value", "") == "ollama":
                return str(server.url)
        return OLLAMA

    async def embed(self, items: list, timeout: float = EMBED_TIMEOUT) -> list[list[float]]:
        """A vector for each of ``items``: texts (with their prompt) or
        {"image": base64}. Raises Unavailable or Refused."""
        if not self.ready():
            raise Unavailable(self.why_missing or "not yet")
        url = await self.url()
        body = {"model": self.model, "input": items, "keep_alive": keep_alive(self.keep),
                "options": {"num_gpu": 0}}  # the graphics card is the brain's
        try:
            response = await self.http.post(f"{url}/api/embed", json=body, timeout=timeout)
        except httpx.TimeoutException as e:
            raise Unavailable(f"{self.model} took too long") from e
        except httpx.HTTPError as e:
            self._missing(f"Ollama isn't answering at {url} ({e})")
            raise Unavailable(self.why_missing) from e
        if response.status_code == 404:
            self._missing(f"Ollama has no {self.model}: ollama pull {self.model}")
            raise Unavailable(self.why_missing)
        if response.status_code in (400, 413, 501):
            raise Refused(error_of(response))
        if not response.is_success:  # an Ollama too old for it, say: not again for a while either
            self._missing(f"Ollama couldn't run {self.model} ({response.status_code}: {error_of(response)})")
            raise Unavailable(self.why_missing)
        vectors = response.json().get("embeddings") or []
        if len(vectors) != len(items):
            raise Unavailable(f"{self.model} gave {len(vectors)} vectors for {len(items)} inputs")
        return vectors

    def _missing(self, why: str) -> None:
        if why != self.why_missing:
            log.warning("the archive waits: %s", why)
        self.why_missing = why
        self.missing_until = time.monotonic() + RETRY_SECS


def error_of(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error") or response.text)[:200]
    except ValueError:
        return response.text[:200]


class Archive:
    """The archive: kept up to date by :meth:`run`, searched by
    :meth:`related` (each turn) and :meth:`search` (recall)."""

    def __init__(self, cfg, db, server: Callable[[], Awaitable[object]] | None = None,
                 http: httpx.AsyncClient | None = None) -> None:
        self.db = db
        self.model = cfg.archive_model
        self.enabled = bool(cfg.archive and cfg.archive_model)
        self.embedder = Embedder(cfg.archive_model, server, http, cfg.llm_keep_alive)
        self.forgotten: set[str] = set()  # chats deleted: what of theirs was on its way in stays out
        self._wake: asyncio.Event | None = None

    def ready(self) -> bool:
        """Whether it can be searched by meaning now."""
        return self.enabled and self.embedder.ready()

    # ---- keeping it up to date ---------------------------------------------------------

    def wake(self) -> None:
        """New lines were kept: add them once it's quiet."""
        if self._wake is not None:
            self._wake.set()

    async def run(self, quiet_for: Callable[[], float]) -> None:
        """Keep the archive up to date, for good: at the start, then after
        each turn (:meth:`wake`), and every minute in case the model has
        arrived since."""
        self._wake = asyncio.Event()
        while True:
            if self.enabled:
                try:
                    added = await self.catch_up(quiet_for)
                    if added:
                        log.info("the archive has %d more line(s)", added)
                except Exception as e:  # noqa: BLE001 - the archive must never take the brain down
                    log.warning("couldn't add to the archive: %s", e)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=60.0)
            except TimeoutError:
                pass
            self._wake.clear()

    async def warm_up(self) -> bool:
        """Have Ollama load the model now, while nobody waits. False if it
        isn't there."""
        if not self.enabled:
            return False
        try:
            await self.embedder.embed([QUERY + "hello"])
            return True
        except Refused:
            return True
        except Unavailable as e:
            log.info("the archive's model isn't ready: %s", e)
            return False

    def marker(self) -> int:
        """The last line in the archive, by number (-1: none). The archive of
        another model starts again: its vectors don't mix with these."""
        saved = self.db.get_snapshot("archive")
        if saved is not None and saved[0] == self.model:
            try:
                return int(saved[1])
            except ValueError:
                pass
        if saved is not None:
            log.info("the archive was made with %s: making it again with %s", saved[0], self.model)
            self.db.archive_clear()
        self.db.set_snapshot("archive", self.model, "-1")
        return -1

    async def catch_up(self, quiet_for: Callable[[], float] = lambda: QUIET_SECS, quiet: float = QUIET_SECS) -> int:
        """Add the lines kept since the archive was last brought up to date,
        a few at a time, each step once no one has talked for ``quiet``
        seconds. Returns how many lines were added; stops early (to go on
        later) if the model can't be had."""
        added = 0
        while self.embedder.ready():
            rows = await asyncio.to_thread(self.db.messages_after, self.marker(), LINES_A_ROUND)
            if not rows:
                break
            for start in range(0, len(rows), LINES_A_REQUEST):
                group = rows[start:start + LINES_A_REQUEST]
                try:
                    records = await self._records(group, quiet_for, quiet)
                except Unavailable as e:
                    log.debug("the archive stops for now: %s", e)
                    return added
                kept = [i for i, meta in enumerate(records[3]) if meta["chat"] not in self.forgotten]
                if kept:
                    await asyncio.to_thread(self.db.archive_put, *([column[i] for i in kept] for column in records))
                    # A chat deleted while they went in: out again.
                    for chat in {records[3][i]["chat"] for i in kept} & self.forgotten:
                        await asyncio.to_thread(self.db.archive_forget, chat)
                self.db.set_snapshot("archive", self.model, str(group[-1][0]))
                added += len(group)
        return added

    async def _records(self, group: list[tuple[int, str, ChatLine]], quiet_for, quiet: float):
        """The archive's records for these lines: their words, and the
        pictures the user sent with them."""
        ids, vectors, documents, metadatas = [], [], [], []
        texts = []  # (id, piece, metadata)
        pictures = []  # (id, picture, words, metadata)
        for seq, chat, line in group:
            base = {"chat": chat, "seq": seq, "role": line.role.value, **stamp(line.at_ms)}
            for i, piece in enumerate(pieces(line.text)):
                texts.append((f"line-{seq:09d}-{i}", piece, {**base, "kind": "line", "piece": i}))
            if line.role == Role.USER:  # pictures Tomo showed again are the user's, kept already
                for n, picture in enumerate(line.attachments):
                    pictures.append((f"picture-{seq:09d}-{n}", picture, line.text,
                                     {**base, "kind": "picture", "picture": n, "path": picture.path,
                                      "source": picture.source}))
        if texts:
            await until_quiet(quiet_for, quiet)
            try:
                got = await self.embedder.embed([DOCUMENT + text for _, text, _ in texts])
            except Refused:  # one of them: each on its own, then, and that one left out
                got = []
                for _, text, _ in texts:
                    try:
                        got += await self.embedder.embed([DOCUMENT + text])
                    except Refused as e:
                        log.info("the archive skips a line it can't take (%s): %.60r", e, text)
                        got.append(None)
            for (record, text, meta), vector in zip(texts, got):
                if vector is not None:
                    ids.append(record), vectors.append(vector), documents.append(text), metadatas.append(meta)
        for record, picture, words, meta in pictures:
            data = attached.encoded(picture)
            if data is None:
                log.info("the archive skips a picture that's gone: %s", picture.path)
                continue
            await until_quiet(quiet_for, quiet)
            try:
                [vector] = await self.embedder.embed([{"image": data}])
            except Refused as e:
                # A model without eyes (or a picture it can't read): the
                # picture is found by the words sent with it, if any.
                if not words.strip():
                    log.info("the archive skips a picture it can't read (%s): %s", e, picture.path)
                    continue
                [vector] = await self.embedder.embed([DOCUMENT + words])
            ids.append(record), vectors.append(vector), documents.append(words), metadatas.append(meta)
        return ids, vectors, documents, metadatas

    def forget(self, chat: str) -> None:
        """A chat was deleted: its lines and pictures go too — those on their
        way in just then as well."""
        self.forgotten.add(chat)
        self.db.archive_forget(chat)

    # ---- finding things -------------------------------------------------------------------

    async def related(self, text: str, chat: str, since_ms: int | None) -> list[Found]:
        """What earlier chats hold that clearly bears on ``text``: a few
        lines and pictures, the closest first. None from ``chat`` at or
        after ``since_ms`` (what the model has in front of it already).
        Nothing if the model doesn't answer at once: a turn doesn't wait."""
        if not self.ready() or not text.strip():
            return []
        try:
            [vector] = await self.embedder.embed([QUERY + text], timeout=LOOKUP_TIMEOUT)
        except (Unavailable, Refused) as e:
            log.debug("no lookup this turn: %s", e)
            return []
        where = None if since_ms is None else {"$or": [{"chat": {"$ne": chat}}, {"at_ms": {"$lt": since_ms}}]}
        # What the user asked before isn't something they told: "do I have
        # cheese?" from last week would push out "I bought cheese" from April.
        lines = [f for f in await asyncio.to_thread(self._best, "line", vector, where)
                 if not (f.role == Role.USER and asks(f.text))][:SHOWN_LINES]
        pictures = await asyncio.to_thread(self._best, "picture", vector, where)
        pictures += await asyncio.to_thread(self._around, lines, where)
        return lines + distinct(pictures)[:SHOWN_PICTURES]

    async def search(self, query: str, start_ms: int | None = None, end_ms: int | None = None,
                     limit: int = FOUND_LIMIT) -> list[Found] | None:
        """recall's search: lines and pictures like ``query``, said from
        ``start_ms`` up to ``end_ms`` (None: any time), the closest first —
        let through more readily than a turn's lookup. None when there's no
        searching by meaning now (no model)."""
        if not self.ready():
            return None
        try:
            [vector] = await self.embedder.embed([QUERY + query], timeout=LOOKUP_TIMEOUT * 3)
        except (Unavailable, Refused) as e:
            log.info("recall searches by words only: %s", e)
            return None
        dates = [{"at_ms": {"$gte": start_ms}}] if start_ms is not None else []
        dates += [{"at_ms": {"$lt": end_ms}}] if end_ms is not None else []
        where = None if not dates else dates[0] if len(dates) == 1 else {"$and": dates}
        lines = (await asyncio.to_thread(self._best, "line", vector, where, LOOSER))[:limit]
        pictures = await asyncio.to_thread(self._best, "picture", vector, where, LOOSER)
        pictures += await asyncio.to_thread(self._around, lines, where)
        return sorted(lines + distinct(pictures), key=lambda f: -f.score)[:limit]

    def _best(self, kind: str, vector: list[float], where: dict | None, looser: float = 0.0) -> list[Found]:
        """The records of ``kind`` close enough to ``vector``, the closest
        first, one for each line (its best piece)."""
        rank, margin, least, alone, cap = ((LINE_RANK, LINE_MARGIN, LINE_MIN, LINE_ALONE, LINE_FLOOR_CAP)
                                           if kind == "line" else
                                           (PICTURE_RANK, PICTURE_MARGIN, PICTURE_MIN, PICTURE_ALONE,
                                            PICTURE_FLOOR_CAP))
        clause = {"kind": kind} if where is None else {"$and": [{"kind": kind}, where]}
        hits = self.db.archive_search(vector, max(rank, 2 * FOUND_LIMIT), clause)
        bar = (max(least, min(hits[rank - 1][2], cap) + margin) if len(hits) >= rank else alone) - looser
        out, seen = [], set()
        for text, meta, score in hits:
            key = (meta.get("seq"), meta.get("picture"))
            if score < bar or key in seen:
                continue
            seen.add(key)
            picture = None
            if kind == "picture":
                picture = Attachment(str(meta.get("path") or ""), str(meta.get("source") or ""), "")
            out.append(Found(kind, text, role_of(meta.get("role")), int(meta.get("at_ms") or 0),
                             str(meta.get("chat") or ""), int(meta.get("seq") or 0), score, picture))
        return out

    def _around(self, lines: list[Found], where: dict | None) -> list[Found]:
        """The pictures the user sent with the ``lines`` found, or a few
        minutes before or after them in the same chat (those that match
        ``where``) — each as close as its line, the nearest in time first."""
        out = []
        for line in lines:
            clause = [{"kind": "picture"}, {"chat": line.chat}, {"at_ms": {"$gte": line.at_ms - AROUND_MS}},
                      {"at_ms": {"$lte": line.at_ms + AROUND_MS}}]
            near = self.db.archive_find({"$and": [*clause, where] if where is not None else clause})
            for text, meta in sorted(near, key=lambda r: abs(int(r[1].get("at_ms") or 0) - line.at_ms)):
                out.append(Found("picture", text, role_of(meta.get("role")), int(meta.get("at_ms") or 0),
                                 str(meta.get("chat") or ""), int(meta.get("seq") or 0), line.score,
                                 Attachment(str(meta.get("path") or ""), str(meta.get("source") or ""), "")))
        return out


def asks(text: str) -> bool:
    """Whether a line only asks ("do I have cheese in the fridge?")."""
    return text.rstrip().endswith("?")


def distinct(pictures: list[Found]) -> list[Found]:
    """Each picture once (the first time it's found)."""
    seen: set[str] = set()
    return [f for f in pictures if f.picture is not None and not (f.picture.path in seen or seen.add(f.picture.path))]


def role_of(value) -> Role:
    try:
        return Role(str(value))
    except ValueError:
        return Role.SYSTEM


async def until_quiet(quiet_for: Callable[[], float], quiet: float) -> None:
    """Wait until no one has talked for ``quiet`` seconds."""
    while (silence := quiet_for()) < quiet:
        await asyncio.sleep(max(0.5, quiet - silence))


def day_bounds(start: object, end: object) -> tuple[int | None, int | None]:
    """recall's from/to ("2026-04-01"), as the start of the first day and
    the end of the last (midnight here), in ms; a date that can't be read
    is no bound."""

    def day(value: object) -> date | None:
        match = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", str(value or ""))
        if not match:
            return None
        try:
            return date(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            return None

    def midnight(d: date) -> int:
        return int(time.mktime(d.timetuple()) * 1000)

    first, last = day(start), day(end)
    return (midnight(first) if first else None), (midnight(last + timedelta(days=1)) if last else None)
