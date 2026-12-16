"""Tomo's Bulgarian, written by BgGPT.

The brain's model (Gemma) runs every turn, since the tools are its own. When
the user writes in Bulgarian it answers in English, and BgGPT-Gemma-3-4B
(INSAIT), a model made for Bulgarian, writes that answer in Bulgarian,
streamed, so it's shown and spoken as it's written (ai.py,
AiClient.respond). Gemma's own Bulgarian gets understood but has too many
mistakes (Russian words, wrong forms); BgGPT's is natural. A message in
English, or in another language, Gemma answers itself.

BgGPT runs on the CPU: the graphics card is the brain's, and Ollama would
unload the brain to make room. On a CPU, reading is the slow part, so every
request starts the same way: the instructions and three examples, read once
(:meth:`Bulgarian.warm_up`) and kept by Ollama. Only the message and the
answer are read new each time.

For a Gemma 3 model, Ollama's engine (llama.cpp) keeps the cache as a
checkpoint a few tokens before the end of each request, and a later request
can use one only if it shares everything up to there. So the warm-up's
request stops at the last example's question, which every reply's request
starts with, and the checkpoint it leaves serves them all.

When it can't — BgGPT isn't on Ollama, it failed or wrote something that
isn't Bulgarian — Gemma says its answer in Bulgarian itself. Without Ollama
(LM Studio has no such model) Gemma writes the Bulgarian from the start.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable

import httpx

log = logging.getLogger(__name__)

OPTIONS = {  # the same in every request: another context size or placement would reload the model
    "num_gpu": 0, "num_ctx": 2048, "temperature": 0.2, "top_k": 25, "top_p": 1.0, "repeat_penalty": 1.1}
KEEP_ALIVE = "1h"
KEEP_SECS = 3540.0  # unused this long: Ollama may have unloaded it, so it's warmed up again first
LOADED_SECS = 1.0  # a request that loaded the model for longer than this: warmed up again after
# Each request leaves the shared checkpoint a token earlier (llama.cpp reads at
# least one token itself), so after this many the warm-up runs again: it reads
# only those few tokens and puts the checkpoint back.
REWARM_EVERY = 16
TIMEOUT = 60.0  # seconds without a word from it: it failed
WARM_TIMEOUT = 300.0  # loading it from disk and reading the prompt, on a slow computer
MESSAGE_CHARS = 400  # of the user's message: enough to see what was asked and how
ANSWER_CHARS = 1500  # a longer answer is Gemma's to say in Bulgarian: BgGPT would take too long
CYRILLIC_SHARE = 0.25  # of the letters, at least: less isn't Bulgarian (names and commands are Latin)
# A label it may start with ("Отговор:"), left out: the answer is held back
# only while what's written could still become one.
LABEL = re.compile(r"\s*(?:\*\*)?(?:отговор(?:ът)?|превод(?:ът)?|ето (?:го|отговора|превода))"
                   r"(?: на български)?(?:\*\*)?\s*:\s*(?:\*\*)?\s*", re.IGNORECASE)
LABELS = tuple(label + more for label in ("отговор", "отговорът", "превод", "преводът", "ето го", "ето отговора",
                                          "ето превода") for more in ("", " на български"))

# The examples: (the user's message, Gemma's answer, the answer in Bulgarian).
EXAMPLES = (
    ("Отвори калкулатора", "I've opened Calculator for you.", "Отворих ти калкулатора."),
    ("колко е часът", "It's 14:35 on Tuesday, 16 December.", "Часът е 14:35, вторник, 16 декември."),
    ("Затвори Word", "Word didn't close: it's asking whether to save your document first.",
     "Word не се затвори: първо пита дали да запази документа ти."),
)


def instructions(female: bool) -> str:
    """What BgGPT is told it is and does; ``female``: how Tomo speaks of
    herself (the character's voice)."""
    return ("Ти си " + ("помощничка, която" if female else "помощник, който") + " работи на компютъра на "
            "потребителя. Получаваш съобщението му и своя отговор на английски. Напиши отговора на естествен, "
            "правилен български, както би го казал" + ("а" if female else "") + " на глас.\n"
            "- Предай точно смисъла: нищо не добавяй, нищо не пропускай. Не отговаряй наново на съобщението.\n"
            "- За себе си говори в " + ("женски" if female else "мъжки") + " род. Към потребителя се обръщай "
            "на „ти“.\n"
            "- Числата пиши с цифри. Имената на файлове, папки, програми, команди и адреси остави, както са.\n"
            "- Пиши само отговора: без кавички, обяснения и форматиране.")


def asked(message: str, answer: str) -> str:
    """A request's last part: the user's message and Gemma's answer."""
    if len(message) > MESSAGE_CHARS:
        message = message[:MESSAGE_CHARS].rstrip() + "…"
    return f"Съобщението: {message.strip() or '(снимка)'}\nОтговорът на английски: {answer.strip()}"


def start(female: bool) -> list[dict]:
    """The part every request shares: the instructions and the examples."""
    messages = [{"role": "system", "content": instructions(female)}]
    for message, answer, bulgarian in EXAMPLES:
        messages += [{"role": "user", "content": asked(message, answer)},
                     {"role": "assistant", "content": bulgarian}]
    return messages


def label_end(written: str, done: bool = False) -> int | None:
    """Where the answer begins in what BgGPT has written so far: after a
    label, if it starts with one; None while that can't be told yet."""
    label = LABEL.match(written)
    if label is not None:
        return label.end()
    said = " ".join(written.replace("*", " ").split()).lower()
    if not done and any(label.startswith(said) or (said.startswith(label) and not said[len(label):].strip(" :"))
                        for label in LABELS):
        return None
    return 0


def is_bulgarian(text: str) -> bool:
    """Whether ``text`` is written in Bulgarian, names and commands in Latin
    letters allowed."""
    cyrillic = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
    letters = sum(1 for c in text if c.isalpha())
    return letters > 0 and cyrillic >= letters * CYRILLIC_SHARE


class Bulgarian:
    """BgGPT, writing Tomo's answers in Bulgarian. ``server``: the brain's
    (AiClient.server): BgGPT runs on the same Ollama. ``voice``: the
    character's, "male" or "female" ("": not chosen yet, female)."""

    def __init__(self, cfg, server: Callable[[], Awaitable[object]], voice: Callable[[], str] = lambda: "",
                 http: httpx.AsyncClient | None = None) -> None:
        self.enabled = cfg.bggpt and bool(cfg.bggpt_model)
        self.model = cfg.bggpt_model
        self.server = server
        self.voice = voice
        self.http = http or httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT, connect=5.0))
        self.missing = False  # Ollama said it doesn't have the model
        self.warm: bool | None = None  # whose start Ollama has read: female (True) or male; None: neither
        self.used = 0.0  # when it last answered (time.monotonic)
        self.written = 0  # answers since the last warm-up
        self._warming = asyncio.Lock()
        self._rewarming: asyncio.Task | None = None

    def ready(self, server) -> bool:
        """Whether BgGPT writes the Bulgarian replies on the brain's ``server``."""
        return self.enabled and not self.missing and getattr(server.api, "value", None) == "ollama"

    def female(self) -> bool:
        return self.voice() != "male"

    async def warm_up(self) -> None:
        """Have Ollama load BgGPT and read the start of every request now,
        while nobody waits."""
        if not self.enabled or self.missing:
            return
        try:
            server = await self.server()
        except LookupError:
            return
        if self.ready(server):
            async with self._warming:
                await self._warm(server, self.female())

    async def _warm(self, server, female: bool) -> None:
        # Up to the last example's question (see the module's notes).
        body = {"model": self.model, "stream": False, "keep_alive": KEEP_ALIVE,
                "options": {**OPTIONS, "num_predict": 1}, "messages": start(female)[:-1]}
        started = time.monotonic()
        try:
            response = await self.http.post(f"{server.url}/api/chat", json=body, timeout=WARM_TIMEOUT)
        except httpx.HTTPError as e:
            log.info("BgGPT isn't ready yet: %s", e)
            return
        if response.status_code == 404:
            self._not_there()
        elif response.is_success:
            self.warm, self.used, self.written = female, time.monotonic(), 0
            log.info("BgGPT loaded and primed in %.0fs", time.monotonic() - started)
        else:
            log.info("BgGPT couldn't load: %s", response.status_code)

    def _not_there(self) -> None:
        self.missing = True
        log.warning("BgGPT isn't on Ollama, so the brain writes the Bulgarian itself: ollama pull %s", self.model)

    async def write(self, message: str, answer: str, on_text: Callable[[str, bool], None] | None = None
                    ) -> str | None:
        """``answer`` (the brain's, in English, to the user's ``message``) in
        Bulgarian — streamed to ``on_text`` as it's written, with whether it
        may be spoken yet (not while it isn't Bulgarian). None if BgGPT
        couldn't; whatever went to ``on_text`` is then withdrawn ("", False)."""
        if not answer.strip() or len(answer) > ANSWER_CHARS or "```" in answer:
            return None
        try:
            server = await self.server()
        except LookupError:
            return None
        if not self.ready(server):
            return None
        female = self.female()
        async with self._warming:
            if (self.warm != female or self.written >= REWARM_EVERY
                    or time.monotonic() - self.used > KEEP_SECS):
                await self._warm(server, female)
        if self.missing:
            return None
        body = {"model": self.model, "stream": True, "keep_alive": KEEP_ALIVE,
                "options": {**OPTIONS, "num_predict": min(len(answer) // 2 + 64, 800)},
                "messages": start(female) + [{"role": "user", "content": asked(message, answer)}]}
        written = ""
        begins: int | None = None  # where the answer begins in what's written: after a label, if any
        shown = False
        last: dict = {}
        try:
            async with self.http.stream("POST", f"{server.url}/api/chat", json=body,
                                        timeout=httpx.Timeout(TIMEOUT, connect=5.0)) as response:
                if response.status_code == 404:
                    self._not_there()
                    return None
                if not response.is_success:
                    await response.aread()
                    log.info("BgGPT said %s: %s", response.status_code, response.text[:200])
                    return None
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise RuntimeError(str(chunk["error"]))
                    written += (chunk.get("message") or {}).get("content") or ""
                    if chunk.get("done"):
                        last = chunk
                    if begins is None:
                        begins = label_end(written, bool(last))
                        if begins is None:
                            continue
                    text = written[begins:].strip()
                    if text and on_text is not None:
                        on_text(text, is_bulgarian(text))
                        shown = True
        except (httpx.HTTPError, ValueError, RuntimeError) as e:  # ValueError: a line that isn't JSON
            log.info("BgGPT didn't write the answer: %s", e)
            return self._withdrawn(shown, on_text)
        text = written[begins or 0:].strip()
        log.debug("BgGPT: load %.1fs, read %s tokens in %.1fs, wrote %s in %.1fs",
                  last.get("load_duration", 0) / 1e9, last.get("prompt_eval_count"),
                  last.get("prompt_eval_duration", 0) / 1e9, last.get("eval_count"),
                  last.get("eval_duration", 0) / 1e9)
        self.used = time.monotonic()
        self.written += 1
        if last.get("load_duration", 0) / 1e9 > LOADED_SECS:
            # Loaded afresh (Ollama restarted, or dropped it): what it keeps
            # isn't the shared start any more, so read that again, now.
            self.warm = None
            self._rewarming = asyncio.get_running_loop().create_task(self.warm_up())
        if not last or last.get("done_reason") == "length" or not is_bulgarian(text):
            log.info("BgGPT's answer isn't the answer in Bulgarian: %r", text[:120])
            return self._withdrawn(shown, on_text)
        return text

    @staticmethod
    def _withdrawn(shown: bool, on_text) -> None:
        """No answer: what was shown of it is withdrawn."""
        if shown and on_text is not None:
            on_text("", False)
