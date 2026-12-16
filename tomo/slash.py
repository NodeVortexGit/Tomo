"""Slash commands: typed in the chat, run by Tomo itself — never sent to the
model, so they're instant and do exactly what they say.

  /memory add <fact>         remember a fact about the user
  /memory list               what Tomo remembers, numbered
  /memory forget <n|words>   forget one (by its number, or words in it)
  /timer <minutes> [label]   a timer: a whole number of minutes, 1 to 15
  /timer list                the timers running
  /timer cancel [n|all]      stop one
  /link                      Tomo's internet link, to reach Tomo from anywhere
  /link on | off             open it (a Cloudflare quick tunnel) or close it
  /link new                  a new link: the one handed out stops working
  /link devices              the devices let in or turned away (devices.py)
  /link forget <n|all>       forget one: it's asked about again next time

What a command says goes in the chat as a note, which isn't kept: it's not
part of the conversation (/link's note carries the link as a QR code too).
:func:`suggestions` is what the chat window offers as the user types: "/"
shows the three commands, /memory, /timer and /link; one of them and a
space shows what it can do.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from .events import Attachment, Chat, ChatLine, Role
from .language import Language

if TYPE_CHECKING:
    from pathlib import Path

    from .db import Store
    from .remote import Remote, State

log = logging.getLogger(__name__)

MAX_TIMER_MINUTES = 15
MAX_TIMERS = 5


@dataclass(frozen=True)
class Command:
    fill: str  # what choosing it puts in the text box
    args: str  # what goes after, shown as a hint
    about: str


# What "/" offers first: the three commands. Each one's own words (COMMANDS)
# come once it's typed with a space after it.
MAIN = (
    Command("/memory ", "", "Add, list or forget what Tomo knows"),
    Command("/timer ", "", "Set, list or cancel timers"),
    Command("/link ", "", "Reach Tomo from anywhere: the phone app or a browser"),
)

COMMANDS = (
    Command("/memory add ", "<fact>", "Remember a fact about you"),
    Command("/memory list", "", "What Tomo remembers about you"),
    Command("/memory forget ", "<number or words>", "Forget a fact"),
    Command("/timer ", "<minutes> [label]", "A timer, 1 to 15 whole minutes"),
    Command("/timer list", "", "The timers running"),
    Command("/timer cancel", " [number]", "Stop a timer"),
    Command("/link on", "", "Open Tomo's internet link, through Cloudflare"),
    Command("/link off", "", "Close it: Tomo can't be reached from the internet"),
    Command("/link new", "", "A new link: the one handed out stops working"),
    Command("/link devices", "", "The devices let in or turned away"),
    Command("/link forget ", "<number or all>", "Forget a device: it's asked about again"),
)

LINK_USAGE = ("/link shows Tomo's internet link, /link on opens it, /link off closes it, "
              "/link new makes a new one (the old one stops working), /link devices lists the devices "
              "let in or turned away, and /link forget <number or all> forgets them.")


def is_command(text: str) -> bool:
    return text.lstrip().startswith("/")


def suggestions(text: str) -> list[Command]:
    """What fits what's typed so far. Until a command and a space are typed,
    the two commands (MAIN); then that command's own lines that fit; and
    while the arguments are being typed, the line being used, as a reminder."""
    typed = text.lstrip().lower()
    if not typed.startswith("/"):
        return []
    main = next((m for m in MAIN if typed.startswith(m.fill.lower())), None)
    if main is None:
        return [m for m in MAIN if m.fill.lower().startswith(typed)]
    own = [c for c in COMMANDS if c.fill.lower().startswith(main.fill.lower())]
    fitting = [c for c in own if c.fill.lower().startswith(typed)]
    if fitting:
        return fitting
    using = [c for c in own if typed.startswith(c.fill.rstrip().lower() + " ")]
    return sorted(using, key=lambda c: len(c.fill))[-1:]


@dataclass
class Timer:
    number: int
    minutes: int
    label: str
    ends: float  # time.monotonic()
    task: asyncio.Task | None = field(default=None, repr=False)


class Slash:
    """Runs the commands. ``ring(words)`` is called when a timer ends, with
    what to say out loud; ``bulgarian()`` says whether the user last spoke
    Bulgarian (the language a timer without a label speaks); ``remote`` is
    Tomo's internet link (remote.py; None: there's none), and ``pictures``
    the folder for its QR code."""

    def __init__(self, db: Store, ui: Callable, ring: Callable[[str], None],
                 bulgarian: Callable[[], bool] = lambda: False, remote: Remote | None = None,
                 pictures: Path | None = None) -> None:
        self.db, self.ui, self.ring, self.bulgarian = db, ui, ring, bulgarian
        self.timers: list[Timer] = []
        self._numbers = 0
        self.remote, self.pictures = remote, pictures
        self.announce = False  # the link was asked for before it was open: show it once it is
        if remote is not None:
            remote.watch(self.link_changed)

    def run(self, text: str) -> str | ChatLine:
        """What the command ``text`` tells the user, once it's done: a note
        (or the line that shows it, with its pictures)."""
        words = text.strip().split(maxsplit=1)
        name, rest = words[0].lower(), (words[1].strip() if len(words) > 1 else "")
        handlers = {"/memory": self.memory, "/timer": self.timer, "/link": self.link}
        if name not in handlers:
            return f"There's no {name} command. Try /memory, /timer or /link."
        try:
            return handlers[name](rest)
        except Exception as e:  # noqa: BLE001 - a command mustn't take the brain down
            log.warning("%s failed: %s", text, e)
            return f"That didn't work: {e}"

    # ---- /memory ------------------------------------------------------------------

    def remembered(self) -> list[tuple[str, str, str]]:
        """Everything known about the user, as /memory list numbers it: the
        facts (the most important first, as the model sees them), then the
        preferences. Each is (kind, id, words)."""
        facts = self.db.top_memories(10_000)
        return ([("fact", m.id, m.content) for m in facts]
                + [("preference", key, f"{key}: {value}") for key, value in self.db.all_prefs()])

    def memory(self, rest: str) -> str:
        action, _, arg = rest.partition(" ")
        action, arg = action.lower(), arg.strip()
        if action == "list":
            known = self.remembered()
            if not known:
                return "I don't remember anything about you yet. Teach me with /memory add <fact>."
            lines = "\n".join(f"{i}. {words}" for i, (_, _, words) in enumerate(known, 1))
            return f"What I remember about you:\n{lines}\n/memory forget <number> forgets one."
        if action == "add":
            if not arg:
                return "What should I remember? /memory add <fact>, e.g. /memory add I work night shifts."
            if self.db.knows(arg):
                return "I know that already."
            self.db.add_memory("fact", arg, 4)  # the user said it outright: among what the model always sees
            return f"I'll remember that: {arg}"
        if action == "forget":
            return self.forget(arg)
        return "/memory add <fact> remembers, /memory list shows, /memory forget <number or words> forgets."

    def forget(self, arg: str) -> str:
        if not arg:
            return "What should I forget? /memory forget <number or words> (/memory list shows the numbers)."
        known = self.remembered()
        if arg.isdigit():
            index = int(arg) - 1
            if not 0 <= index < len(known):
                return f"There's no number {arg}: /memory list shows them."
            matches = [known[index]]
        else:
            matches = [k for k in known if arg.lower() in k[2].lower()]
        if not matches:
            return f"Nothing I remember mentions “{arg}”."
        if len(matches) > 1:
            lines = "\n".join(f"{known.index(k) + 1}. {k[2]}" for k in matches)
            return f"Several things mention “{arg}”:\n{lines}\nForget one by its number: /memory forget <number>."
        kind, key, words = matches[0]
        if kind == "fact":
            self.db.forget_memory(key)
        else:
            self.db.forget_pref(key)
        return f"Forgotten: {words}"

    # ---- /timer -------------------------------------------------------------------

    def timer(self, rest: str) -> str:
        action, _, arg = rest.partition(" ")
        if action.lower() == "list":
            if not self.timers:
                return "No timers are running. /timer 5 tea starts one."
            now = time.monotonic()
            return "Timers:\n" + "\n".join(
                f"{t.number}. {t.label or minutes(t.minutes)} — {left(t.ends - now)} left" for t in self.timers)
        if action.lower() == "cancel":
            return self.cancel(arg.strip().lower())
        parsed = parse_timer(rest)
        if isinstance(parsed, str):
            return parsed
        count, label = parsed
        if len(self.timers) >= MAX_TIMERS:
            return f"{MAX_TIMERS} timers are running already; /timer cancel stops one."
        self._numbers += 1
        timer = Timer(self._numbers, count, label, time.monotonic() + count * 60)
        timer.task = asyncio.get_running_loop().create_task(self._wait(timer))
        self.timers.append(timer)
        ends = time.strftime("%H:%M", time.localtime(time.time() + count * 60))
        return f"Timer {timer.number}: {minutes(count)}" + (f" ({label})" if label else "") + f", until {ends}."

    def cancel(self, arg: str) -> str:
        if not self.timers:
            return "No timers are running."
        if arg == "all":
            stopping = list(self.timers)
        elif arg:
            stopping = [t for t in self.timers if str(t.number) == arg]
            if not stopping:
                return f"There's no timer {arg}: /timer list shows them."
        elif len(self.timers) == 1:
            stopping = list(self.timers)
        else:
            return "Which one? /timer cancel <number>, or /timer cancel all (/timer list shows them)."
        for t in stopping:
            t.task.cancel()
            self.timers.remove(t)
        return "Stopped: " + ", ".join(t.label or f"timer {t.number}" for t in stopping) + "."

    async def _wait(self, timer: Timer) -> None:
        await asyncio.sleep(timer.minutes * 60)
        if timer in self.timers:
            self.timers.remove(timer)
        self.ui(Chat(ChatLine(Role.SYSTEM, f"Time's up: {timer.label or minutes(timer.minutes)}.")))
        bulgarian = (Language.of(timer.label) == Language.BULGARIAN if any(c.isalpha() for c in timer.label)
                     else self.bulgarian())
        if bulgarian:
            words = f"Времето изтече: {timer.label}." if timer.label else "Времето изтече."
        else:
            words = f"Time's up: {timer.label}." if timer.label else "Time's up."
        self.ring(words)

    def stop(self) -> None:
        for t in self.timers:
            t.task.cancel()
        self.timers.clear()

    # ---- /link --------------------------------------------------------------------

    def link(self, rest: str) -> str | ChatLine:
        remote = self.remote
        if remote is None:
            return "Tomo has no internet link here."
        action = rest.strip().lower()
        if action == "on":
            remote.start()
        elif action == "off":
            if not remote.on:
                return "The internet link is closed already."
            self.announce = False
            remote.stop()
            return "Closed: Tomo can't be reached from the internet now. /link on opens it again, at a new address."
        elif action == "new":
            if not remote.on:
                return "The internet link is closed. /link on opens it."
            remote.renew()
        elif action == "devices":
            return devices_line(remote.devices.known())
        elif action == "forget" or action.startswith("forget "):
            return self.forget_devices(action.removeprefix("forget").strip())
        elif action:
            return LINK_USAGE
        return self.link_line(remote.state())

    def forget_devices(self, which: str) -> str:
        """/link forget <number or all>: by the numbers /link devices shows."""
        known = self.remote.devices.known()
        if not known:
            return "There are no devices to forget."
        if which == "all":
            chosen = known
        elif which.isdigit() and 1 <= int(which) <= len(known):
            chosen = [known[int(which) - 1]]
        else:
            return f"/link forget takes a number from /link devices (1 to {len(known)}), or all."
        self.remote.forget(chosen)
        names = ", ".join(c.device.name for c in chosen)
        return (f"Forgot {names}: Tomo asks about {'it' if len(chosen) == 1 else 'them'} again next time "
                "(and lets go of one using Tomo now).")

    def link_line(self, state: State) -> str | ChatLine:
        """The note for the internet link as it is."""
        if not state.on:
            return ("Tomo can't be reached from the internet now. /link on opens a temporary address through "
                    "Cloudflare — for Tomo's phone app, or any browser, from anywhere.")
        if state.link is None:
            self.announce = True
            if state.retry_in:
                return (f"Cloudflare's tunnel isn't open: {state.problem}. Trying again in {round(state.retry_in)} s; "
                        "the link shows here once it's open.")
            return ("Opening Tomo's internet address through Cloudflare… the link shows here in a few seconds."
                    + (f" (For now: {state.problem}.)" if state.problem else ""))
        self.announce = False
        words = (f"Tomo from anywhere: {state.link}\n"
                 "Scan the code with your phone, or open the link in a browser. A device that's new here waits "
                 "until you let it in, in a box on this screen; /link devices lists the ones you've answered. "
                 "/link new makes a new link (this one stops working), /link off closes it. "
                 "The address changes when Tomo starts again."
                 + (f"\n(Note: {state.problem}.)" if state.problem else ""))
        if self.pictures is None:
            return words
        from .remote import qr_picture

        try:
            code = qr_picture(state.link, self.pictures)
        except Exception as e:  # noqa: BLE001 - the link still works without its picture
            log.warning("no QR code for the link: %s", e)
            return words
        picture = Attachment(str(code), str(code), "Tomo's link, as a QR code")
        return ChatLine(Role.SYSTEM, words, attachments=(picture,))

    def link_changed(self, state: State) -> None:
        """The internet link has changed (on the tunnel's thread): the link,
        if it was asked for and has opened now."""
        if self.announce and state.on and state.link is not None:
            line = self.link_line(state)
            self.ui(Chat(line if isinstance(line, ChatLine) else ChatLine(Role.SYSTEM, line)))


# ---- small helpers -------------------------------------------------------------------


def devices_line(known: list) -> str:
    """/link devices: the devices answered, numbered for /link forget."""
    if not known:
        return ("No device has asked to use Tomo yet. A new one waits until you let it in, "
                "in a box on this screen.")
    lines = ["The devices you've answered:"]
    for i, c in enumerate(known, 1):
        if c.device.kind == "browser":
            lasts = "while the link's address stays the same"
        elif c.remembered:
            lasts = "remembered"
        else:
            lasts = "until Tomo closes"
        used = f"; last here {when(c.used)}" if c.used else ""
        lines.append(f"{i}. {c.device.name} ({c.device.what}): {'let in' if c.allow else 'turned away'}, "
                     f"{lasts}{used}")
    lines.append("/link forget <number> forgets one (Tomo asks about it again next time), /link forget all, them all.")
    return "\n".join(lines)


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def when(seconds: float) -> str:
    """A moment, in few words: "16 Dec, 14:03"."""
    t = time.localtime(seconds)
    return f"{t.tm_mday} {MONTHS[t.tm_mon - 1]}, {t.tm_hour:02d}:{t.tm_min:02d}"

USAGE = "/timer takes whole minutes, 1 to 15: /timer 5, or /timer 5 tea."
MINUTE_WORDS = {"m", "min", "mins", "minute", "minutes", "мин", "минута", "минути"}


def parse_timer(text: str) -> tuple[int, str] | str:
    """``5 tea`` → (5, "tea"): a whole number of minutes, then the label
    (a word for minutes after the number is fine: ``5 min tea``); or what's
    wrong with it."""
    first, _, rest = text.strip().partition(" ")
    if not re.fullmatch(r"\d+", first):
        return USAGE
    count = int(first)
    if not 1 <= count <= MAX_TIMER_MINUTES:
        return f"Timers go from 1 to {MAX_TIMER_MINUTES} minutes; {count} doesn't fit."
    word, _, after = rest.strip().partition(" ")
    if word.lower() in MINUTE_WORDS:
        rest = after
    return count, " ".join(rest.split())


def minutes(count: int) -> str:
    return f"{count} min"


def left(seconds: float) -> str:
    whole = max(0, round(seconds))
    return f"{whole // 60} min {whole % 60:02d} s" if whole >= 60 else f"{whole} s"
