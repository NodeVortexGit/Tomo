"""The brain's event loop — the seam between the async world (the model,
memory, speech, commands) and the body's render loop.

:func:`Brain.start` runs :func:`run_loop` on its own thread with its own
asyncio loop and returns a :class:`BrainHandle`: ``send`` pushes a
:class:`~tomo.events.UiToBrain` in, ``poll`` drains the
:class:`~tomo.events.BrainToUi` messages out (the body calls it once a
frame). Nothing the body does ever waits on the model.

Single source of truth: the body does NOT add the user's own line to the
chat. It sends the message; the brain echoes it back, then follows with the
reply — so the chat, the memory and the model's context stay in step. The
reply shows (ChatDraft) and is spoken while it's being written
(:class:`LiveReply`), each piece proofread first (grammar.py); the line kept
is the finished reply, proofread.

Chats: the brain keeps which one is showing. A new chat starts empty, and
any chat in the history can be opened again to read or carry on, renamed or
deleted (the one showing, deleted, makes way for a new one); what Tomo
knows about the user (preferences and memories) belongs to none of them.
A message that starts with "/" is a command (slash.py), run here and never
sent to the model. When the user leaves a chat, the model reads it once more, while Tomo is
idle, for lasting facts about the user (:class:`ChatMemory`). And every line
and picture kept goes into the archive (archive.py), in the background, so
any of it can be found again by meaning; a reply can bring back a picture
from an earlier chat (show_picture), and the line kept carries it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import attachments as attached, characters, health, platform, speech as speech_mod, wake as wake_mod
from .ai import AiClient, SharedCatalog
from .archive import Archive
from .apps import SystemCatalog
from .commands import Executor
from .config import Config
from .db import Store
from .events import (Animate, Attachment, BrainToUi, Characters, Chat, ChatDraft, ChatSize, RevealTo, SetChatSize, ChatLine, ChatList, ControlMode, Hide, ImportCharacter,
                     DeleteChat, LoadCharacter, NewChat, OpenChat, PanicStop, RenameChat, Role, SetControlAllowed, SetHidden,
                     SetVoice, Shutdown,
                     Speaking, StartVoiceInput, Status, Transcript, UiToBrain, UserMessage, now_ms)
from .hands import BodyState
from .grammar import Grammar
from .language import Language
from .slash import Slash, is_command

log = logging.getLogger(__name__)

RESCAN_INTERVAL = 120.0  # how often to re-scan the OS for apps
SHOWN_LINES = 400  # the most of a chat the window shows
QUIET_SECS = 20.0  # the memory reads a chat only once no one has talked for this long…
IDLE_SECS = 300.0  # …and the one showing, after this long
MEMORY_BACKLOG = 10  # chats read at a start, at most (more the next time)


@dataclass
class BrainHandle:
    _to_brain: asyncio.Queue
    _loop: asyncio.AbstractEventLoop
    _from_brain: queue.SimpleQueue
    thread: threading.Thread
    # Shared with the body's thread: where her hands are (for the mouse)…
    body: BodyState = field(default_factory=BodyState)
    # …and the user's consent to the mouse and keyboard, which the panic key
    # takes back at once, even mid-turn.
    control_allowed: threading.Event = field(default_factory=threading.Event)

    def send(self, message: UiToBrain) -> None:
        """Send a user action to the brain (from any thread)."""
        if isinstance(message, PanicStop):
            self.control_allowed.clear()
        try:
            self._loop.call_soon_threadsafe(self._to_brain.put_nowait, message)
        except RuntimeError:
            log.warning("the brain has stopped")

    def poll(self) -> list[BrainToUi]:
        """Everything the brain has said since the last call."""
        out = []
        while True:
            try:
                out.append(self._from_brain.get_nowait())
            except queue.Empty:
                return out


class Brain:
    @staticmethod
    def start(cfg: Config, remote=None) -> BrainHandle:
        """Start the brain on its own thread. Returns at once. ``remote``:
        Tomo's internet link (remote.py), for the /link command."""
        loop = asyncio.new_event_loop()
        to_brain: asyncio.Queue = asyncio.Queue()
        from_brain: queue.SimpleQueue = queue.SimpleQueue()
        body, control_allowed = BodyState(), threading.Event()

        def main() -> None:
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(run_loop(cfg, to_brain, from_brain.put, body, control_allowed, remote))
            except Exception:  # noqa: BLE001
                log.exception("the brain stopped with an error")

        thread = threading.Thread(target=main, name="tomo-brain", daemon=True)
        handle = BrainHandle(to_brain, loop, from_brain, thread, body, control_allowed)
        thread.start()
        return handle


async def run_loop(cfg: Config, inbox: asyncio.Queue, ui, body: BodyState | None = None,
                   control_allowed: threading.Event | None = None, remote=None) -> None:
    log.info("brain starting: %s", cfg.redacted())
    db = await asyncio.to_thread(Store, cfg.chroma_dir, cfg.embeddings)
    await asyncio.to_thread(db.migrate_from_sqlite, cfg.legacy_sqlite)
    await asyncio.to_thread(db.split_into_chats)
    executor = Executor(cfg.allow_command_execution, cfg.audit_log_path, cfg.extra_allowed_commands)
    # The English voice follows the character showing (speech.voice_for).
    speech = speech_mod.Speech(cfg, gender=lambda: characters.voice_of(db))

    def to_brain(message: UiToBrain) -> None:
        inbox.put_nowait(message)

    wake = wake_mod.spawn(cfg, to_brain, ui)
    # The exercise programme: on whenever there's a camera, with no switch.
    # It counts in the language the user last spoke.
    speaks_bulgarian = [False]
    health.spawn(cfg, speech, lambda: speaks_bulgarian[0], ui)
    voice_replies = True

    catalog = SharedCatalog(load_cached_catalog(db))
    control_allowed = control_allowed or threading.Event()
    if cfg.allow_command_execution:
        control_allowed.set()
    ai = AiClient(cfg, db, executor, catalog, control_allowed, body=body)
    archive = ai.archive = Archive(cfg, db, ai.server)
    # Load the model and the voices while the character appears, not on the
    # first question.
    asyncio.get_running_loop().create_task(ai.warm_up())
    asyncio.get_running_loop().create_task(speech.warm_up())
    grammar = Grammar(cfg, ai.server)
    asyncio.get_running_loop().create_task(grammar.warm_up())
    asyncio.get_running_loop().create_task(scan_catalog(db, catalog, ui))

    start = characters.startup(db, cfg)
    if start is not None:
        ui(LoadCharacter(start))
        # The one showing is the active one (the voice goes by it), and the
        # model gives it a voice if it has none yet.
        name = characters.name_of(db, start)
        try:
            start = characters.activate(db, cfg, start, name)
        except OSError as e:
            log.warning("couldn't remember %s as the character: %s", start, e)
        asyncio.get_running_loop().create_task(ai.ensure_voice(name, start, ui))
    else:
        log.warning("no character to show: put a .vrm at %s or set TOMO_CHARACTER in .env", cfg.character_path)
    ui(Characters(tuple(characters.available(db, cfg))))
    hidden = db.get_snapshot("hidden")
    ui(Hide(hidden is not None and hidden[0] == "1"))
    ui(ChatSize(saved_chat_size(db)))
    # Pick the conversation up where it left off: the chat used last.
    chats = db.list_chats()
    chat = chats[0].id if chats else new_chat()
    show_chat(db, chat, ui)
    memory = ChatMemory(db, ai, chat)
    memory.left(*(c.id for c in chats[1:MEMORY_BACKLOG + 1]))
    asyncio.get_running_loop().create_task(memory.run())
    # Every chat, by meaning: the model loaded now, then what's new added while it's quiet.
    asyncio.get_running_loop().create_task(archive.warm_up())
    asyncio.get_running_loop().create_task(archive.run(memory.quiet_for))
    ui(Status("ready"))

    def ring(words: str) -> None:
        """A timer is up: she waves and says so (or, with the voice off, a beep)."""
        ui(Animate("wave"))
        if voice_replies:
            speak(speech, wake, ui, words)
        else:
            beep()

    slash = Slash(db, ui, ring, lambda: speaks_bulgarian[0], remote, cfg.data_dir / "remote")

    while True:
        message = await inbox.get()
        if isinstance(message, UserMessage) and is_command(message.text):
            # Shown, not kept: a command and its answer aren't the conversation.
            ui(Chat(ChatLine(Role.USER, message.text.strip())))
            answer = slash.run(message.text)
            ui(Chat(answer if isinstance(answer, ChatLine) else ChatLine(Role.SYSTEM, answer)))
        elif isinstance(message, UserMessage):
            if message.text.strip():
                speaks_bulgarian[0] = Language.of(message.text) == Language.BULGARIAN
            images = await attach(cfg, message.images, ui) if message.images else ()
            if message.text.strip() or images:
                memory.talking = True
                try:
                    await handle_user_text(db, ai, speech if voice_replies else None, wake, ui,
                                           message.text.strip(), images, chat, grammar)
                finally:
                    memory.talked()
                archive.wake()
                ui(ChatList(tuple(db.list_chats()), chat))
        elif isinstance(message, (NewChat, OpenChat)):
            wanted = message.id if isinstance(message, OpenChat) else new_chat()
            if wanted != chat:
                memory.left(chat)
                chat = memory.current = wanted
            show_chat(db, chat, ui)
        elif isinstance(message, RenameChat):
            db.rename_chat(message.id, message.title)
            ui(ChatList(tuple(db.list_chats()), chat))
        elif isinstance(message, DeleteChat):
            delete_chat(db, message.id, cfg.data_dir / "attachments")
            archive.forget(message.id)
            memory.forget(message.id)
            if message.id == chat:
                chat = memory.current = new_chat()
                show_chat(db, chat, ui)
            else:
                ui(ChatList(tuple(db.list_chats()), chat))
        elif isinstance(message, SetChatSize):
            db.set_snapshot("chat-size", "", json.dumps([round(v, 1) for v in message.rect]))
        elif isinstance(message, SetHidden):
            db.set_snapshot("hidden", "1" if message.on else "0", "")
            ui(Hide(message.on))
        elif isinstance(message, StartVoiceInput):
            if wake is not None:
                wake.listen()  # push-to-talk through the offline listener
            else:
                ui(Chat(ChatLine(Role.SYSTEM, "Voice input isn't set up: the speech models are missing "
                                              "(setup_models.py downloads them).")))
        elif isinstance(message, ImportCharacter):
            try:
                path = characters.activate(db, cfg, message.path, message.name)
                ui(LoadCharacter(path))
                ui(Characters(tuple(characters.available(db, cfg))))
                asyncio.get_running_loop().create_task(ai.ensure_voice(message.name, path, ui))
            except OSError as e:
                log.warning("couldn't switch to %s: %s", message.path, e)
                ui(Chat(ChatLine(Role.SYSTEM, f"Couldn't load “{message.name}”: {e}")))
        elif isinstance(message, PanicStop):
            control_allowed.clear()
            ui(ControlMode(False))
            ui(Status("control released (panic hotkey)"))
            log.warning("panic stop: mouse/keyboard control disabled")
        elif isinstance(message, SetVoice):
            voice_replies = message.on
            log.info("voice replies %s", "on" if message.on else "off")
        elif isinstance(message, SetControlAllowed):
            if message.on:
                control_allowed.set()
            else:
                control_allowed.clear()
        elif isinstance(message, Shutdown):
            log.info("brain shutting down")
            slash.stop()
            return


async def attach(cfg: Config, paths: tuple[Path, ...], ui) -> tuple[Attachment, ...]:
    """Tomo's copies of the images sent, with their notes (attachments.py).
    One that can't be read is left out, and the chat says so."""
    out = []
    for path in paths[:attached.MAX_PER_MESSAGE]:
        try:
            out.append(await asyncio.to_thread(attached.prepare, Path(path), cfg.data_dir / "attachments"))
        except (OSError, ValueError) as e:
            log.warning("couldn't attach %s: %s", path, e)
            ui(Chat(ChatLine(Role.SYSTEM, f"Couldn't attach {Path(path).name}: {e}")))
    return tuple(out)


def saved_chat_size(db: Store) -> tuple[float, float, float, float] | None:
    """The chat window's size as the user left it (None: never resized)."""
    saved = db.get_snapshot("chat-size")
    try:
        rect = tuple(float(v) for v in json.loads(saved[1])) if saved else None
    except (ValueError, TypeError):
        return None
    return rect if rect is not None and len(rect) == 4 else None


def new_chat() -> str:
    """A new chat's id (it's kept once something is said in it)."""
    return f"chat-{now_ms()}"


def delete_chat(db: Store, chat: str, folder: Path) -> None:
    """Delete a chat, and Tomo's copies of the pictures in it (``folder``):
    with the chat gone nothing shows them, and they can hold where they were
    taken. Tomo's own copies only, never the files the user picked — and not
    one another chat still shows (a picture Tomo brought back from this one)."""
    pictures = db.delete_chat(chat)
    still_shown = db.pictures_in_use() if pictures else set()
    for picture in pictures:
        path = Path(picture.path)
        if path.parent == folder and picture.path not in still_shown:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                log.warning("couldn't delete the picture %s: %s", path, e)


def show_chat(db: Store, chat: str, ui) -> None:
    """Show a chat from its start (a new one: empty), and the history with it."""
    ui(Transcript(tuple(db.recent_messages(SHOWN_LINES, chat))))
    ui(ChatList(tuple(db.list_chats()), chat))


async def handle_user_text(db: Store, ai: AiClient, speech, wake, ui, text: str,
                           images: tuple[Attachment, ...] = (), chat: str = "", grammar=None) -> None:
    """The core turn: echo the user's line (and images), get a reply, keep
    both in ``chat``, show and speak the reply (``speech`` None: the voice
    is off). ``grammar``: proofreads the reply on the way (grammar.py);
    what's shown, spoken and kept is the proofread reply."""
    # Echo now, but keep it only after the reply: the AI rebuilds its context
    # from the stored transcript and adds the current message itself.
    user_line = ChatLine(Role.USER, text, attachments=images)
    ui(Chat(user_line))
    live = LiveReply(ui, speech, wake, grammar)
    try:
        reply = (await ai.respond(text, ui, images, chat, live.text)).strip() or "…"
    except Exception as e:  # noqa: BLE001
        log.warning("ai error: %s", e)
        reply = f"Sorry — I hit a snag reaching my brain ({e})."
    reply = await live.finish(reply)
    # Pictures from earlier chats it chose to show go with the reply (show_picture).
    reply_line = ChatLine(Role.ASSISTANT, reply, attachments=ai.take_shown())
    db.add_message(user_line, chat)
    db.add_message(reply_line, chat)
    ui(Chat(reply_line))
    live.end_voice()


class LiveReply:
    """A reply while it's being written (AiClient.respond's ``on_text``).
    It's cut into pieces (speech.speech_ends) as they're complete; each is
    proofread (``grammar``, grammar.py), then shown in the chat as a draft
    and — with the voice on (``speech``) — spoken, once the model may be
    heard (see AiClient.run_tool_loop), the wake word muted meanwhile so
    Tomo's own voice can't trigger it. Pieces are proofread in order, the
    next while the one before is spoken. :meth:`finish`, with the reply as
    kept, does the rest and gives back the reply proofread.

    With the voice on, the words appear as they're spoken: the reply is held
    back (RevealTo) and each piece's words come out while the voice says them.
    Whatever isn't spoken — the voice failed, or nothing more to say — is let
    out once the voice is done. Only the newest reply holds or lets go: the
    one before may still be stopping."""

    current: LiveReply | None = None  # the newest reply

    def __init__(self, ui, speech, wake, grammar=None) -> None:
        self.ui, self.speech, self.wake, self.grammar = ui, speech, wake, grammar
        self.tries = 0  # the model's tries so far: a piece knows which one it's from
        self.raw = ""  # the current try's text, as the model writes it
        self.cut = 0  # how much of it has been cut into pieces
        self.shown = ""  # its pieces, proofread: what the chat shows and the voice says
        self.unsaid: list[tuple[str, int]] = []  # proofread pieces held back from the voice, and where they end
        self.may_speak = False  # whether the current try may be heard yet
        self.pieces = 0  # pieces in all: the first may be shorter
        self.held = False  # its words wait for the voice
        self.stream = None
        self.queue: asyncio.Queue = asyncio.Queue()
        self.worker = asyncio.get_running_loop().create_task(self._proofread())
        LiveReply.current = self

    def text(self, text: str, speak: bool) -> None:
        if not text:  # that try wasn't the answer: what it said stays said
            self.tries += 1
            self.raw, self.cut, self.shown, self.unsaid = "", 0, "", []
            self.ui(ChatDraft(""))
            if self.held:
                self.ui(RevealTo(0))  # the next try's words wait for the voice too
            return
        if self.speech is not None and not self.held:
            self.held = True
            self.ui(RevealTo(0))
        self.raw, self.may_speak = text, speak
        self._cut(text, speech_mod.speech_ends(text, self.cut, first=self.pieces == 0))

    async def finish(self, reply: str) -> str:
        """The reply as the model left it, proofread to its end (the pieces
        still to do, done); returns it as it's to be kept."""
        if not reply.startswith(self.raw[:self.cut]):
            self.text("", False)  # the reply isn't the try that was shown: show it afresh
        # It's the answer now: what was held back may be said, and the rest as it's proofread.
        for piece, end in self.unsaid:
            self._say(piece, end)
        self.unsaid = []
        self.raw, self.may_speak = reply, True
        self._cut(reply, [min(end, len(reply)) for end in
                          speech_mod.speech_ends(reply + "\n", self.cut, first=self.pieces == 0)])
        self.queue.put_nowait(None)
        await self.worker
        return self.shown.strip() or reply

    def end_voice(self) -> None:
        """Once the reply is kept: the voice ends after what's queued."""
        if self.stream is not None:
            self.stream.close()
            asyncio.get_running_loop().create_task(self._told(self.stream))
        elif self.held:
            self._let_go()  # nothing was spoken: nothing to wait for

    def _cut(self, text: str, ends: list[int]) -> None:
        for end in ends:
            if end > self.cut:
                self.queue.put_nowait((self.tries, text[self.cut:end]))
                self.cut = end
                self.pieces += 1

    async def _proofread(self) -> None:
        while (item := await self.queue.get()) is not None:
            tries, piece = item
            fixed = await self.grammar.fix(piece) if self.grammar is not None else piece
            if tries != self.tries:
                continue  # that try was dropped meanwhile
            self.shown += fixed
            self.ui(ChatDraft(self.shown))
            if self.speech is not None and speech_mod.speakable(fixed):
                if self.may_speak:
                    self._say(fixed, len(self.shown))
                else:
                    self.unsaid.append((fixed, len(self.shown)))

    def _say(self, piece: str, end: int) -> None:
        if not speech_mod.speakable(piece):
            return
        if self.stream is None:
            self.stream = self.speech.stream(self._speaking, self._heard)
        self.stream.add(piece, (self.tries, end))

    def _heard(self, tag, seconds: float) -> None:
        """A piece starts to sound: its words come out while it does (one
        from a try that was dropped has nothing left on screen)."""
        tries, end = tag
        if self is LiveReply.current and tries == self.tries:
            self.ui(RevealTo(end, seconds))

    def _speaking(self, on: bool) -> None:
        if self.wake is not None:
            self.wake.mute(on)
        self.ui(Speaking(on))
        if not on:
            self._let_go()

    def _let_go(self) -> None:
        """The voice is done (or never started): the rest of the words come out."""
        if self.held and self is LiveReply.current:
            self.held = False
            self.ui(RevealTo(None))

    async def _told(self, stream) -> None:
        """Once it's over: the first time the voice failed, say why."""
        await stream.done()
        if stream.failed is not None and (note := self.speech.first_failure_note(stream.failed)) is not None:
            self.ui(Chat(ChatLine(Role.SYSTEM, note)))


def speak(speech, wake, ui, words: str) -> None:
    """Say ``words`` in the background, with the wake word muted so Tomo's
    own voice can't trigger it."""

    async def say() -> None:
        try:
            audio = await speech.synthesize(words)
        except Exception as e:  # noqa: BLE001
            log.warning("tts failed: %s", e)
            if (note := speech.first_failure_note(e)) is not None:
                ui(Chat(ChatLine(Role.SYSTEM, note)))
            return
        if wake is not None:
            wake.mute(True)
        ui(Speaking(True))
        try:
            await speech.play(audio)
        except Exception as e:  # noqa: BLE001
            log.debug("tts playback failed: %s", e)
        finally:
            ui(Speaking(False))
            if wake is not None:
                wake.mute(False)

    asyncio.get_running_loop().create_task(say())


def beep() -> None:
    """The system's notification sound (Windows; elsewhere, nothing)."""
    if platform.WINDOWS:
        import winsound

        winsound.MessageBeep(winsound.MB_ICONASTERISK)


def load_cached_catalog(db: Store) -> SystemCatalog:
    """The last scan, so the AI has something at once, before the first fresh one."""
    cached = db.get_snapshot("catalog")
    if cached is None:
        return SystemCatalog()
    try:
        return SystemCatalog.from_json(cached[1])
    except (ValueError, TypeError, KeyError):
        return SystemCatalog()


async def scan_catalog(db: Store, catalog: SharedCatalog, ui) -> None:
    """Scan the OS now, then every couple of minutes, keeping the result
    (and the memory's copy) only when something changed."""
    while True:
        try:
            fresh = await asyncio.to_thread(SystemCatalog.scan)
            fingerprint = fresh.fingerprint()
            cached = db.get_snapshot("catalog")
            if cached is None or cached[0] != fingerprint:
                db.set_snapshot("catalog", fingerprint, fresh.to_json())
                catalog.set(fresh)
                log.info("catalog refreshed: %d apps", len(fresh.apps))
                ui(Status(f"catalog refreshed: {len(fresh.apps)} apps"))
            elif not catalog.get().apps:
                catalog.set(fresh)
        except Exception as e:  # noqa: BLE001
            log.warning("couldn't scan the apps: %s", e)
        await asyncio.sleep(RESCAN_INTERVAL)


class ChatMemory:
    """Reads the chats the user has left — and, after a long quiet, the one
    showing — for lasting facts about the user (:meth:`AiClient.remember_chat`),
    only while no one is talking, so a request seldom waits on it. Each chat
    is read once up to its last line (more is read when more is said); a
    read that fails is tried again later."""

    def __init__(self, db: Store, ai: AiClient, current: str) -> None:
        self.db, self.ai, self.current = db, ai, current
        self.waiting: list[str] = []
        self.talking = False
        self.quiet_since = time.monotonic()
        self.wake = asyncio.Event()

    def left(self, *chats: str) -> None:
        """Chats to read when it's quiet."""
        self.waiting += [c for c in chats if c not in self.waiting]
        self.wake.set()

    def forget(self, chat: str) -> None:
        """A chat that's been deleted: there's nothing left to read."""
        if chat in self.waiting:
            self.waiting.remove(chat)

    def talked(self) -> None:
        """A turn is over."""
        self.talking = False
        self.quiet_since = time.monotonic()

    def quiet_for(self) -> float:
        return 0.0 if self.talking else time.monotonic() - self.quiet_since

    async def run(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=60.0)
            except asyncio.TimeoutError:
                pass
            self.wake.clear()
            if self.quiet_for() >= IDLE_SECS:
                self.left(self.current)
            while self.waiting:
                if self.quiet_for() < QUIET_SECS:
                    await asyncio.sleep(QUIET_SECS - self.quiet_for() + 0.5)
                    continue
                chat = self.waiting.pop(0)
                try:
                    await self.read(chat)
                except Exception as e:  # noqa: BLE001 - the memory must never take the brain down
                    log.warning("couldn't read chat %s for the memory: %s", chat, e)

    async def read(self, chat: str) -> None:
        """Read what's new in a chat since the memory last did."""
        lines, last = await asyncio.to_thread(self.db.chat_lines, chat, self.db.remembered(chat))
        if lines and await self.ai.remember_chat(lines) is not None:
            self.db.set_remembered(chat, last)
