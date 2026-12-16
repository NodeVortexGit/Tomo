"""Tomo's Bulgarian, written by BgGPT (bulgarian.py): the brain answers a
message in Bulgarian in English, and BgGPT says that answer in Bulgarian as
it's written. Without BgGPT, or when it fails, the brain says it itself."""

import asyncio
import json
import threading

import httpx
import pytest

from tomo import bulgarian
from tomo.ai import IN_ENGLISH, SAY_IN_BULGARIAN, AiClient, SharedCatalog
from tomo.bulgarian import asked, is_bulgarian, label_end, start
from tomo.commands import Executor
from tomo.config import DEFAULT_BGGPT_MODEL, Config, LlmProvider
from tomo.db import Store
from tomo.events import Chat, Role
from tomo.language import Language

BRAIN = "gemma4:12b-it-qat"
BGGPT = DEFAULT_BGGPT_MODEL
WARM = {"message": {"content": "О"}, "done": True}


def said(text):
    """The brain's answer, whole."""
    return {"message": {"content": text}, "done": True}


def streamed(*pieces, done_reason="stop", **last):
    """An answer as Ollama streams it."""
    chunks = [{"message": {"content": piece}} for piece in pieces]
    chunks[-1].update({"done": True, "done_reason": done_reason, **last})
    return chunks


class Ollama:
    """A fake Ollama with the brain and BgGPT: each one's replies in order
    (the last one stays); a list is streamed as Ollama's lines of JSON, a
    number is that status."""

    def __init__(self, brain, bggpt=(WARM,)):
        self.brain, self.bggpt = list(brain), list(bggpt)
        self.seen = []

    def asked(self, model):
        return [body for body in self.seen if body["model"] == model]

    def __call__(self, request):
        if request.url.path.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": BRAIN, "details": {"parameter_size": "12B"}}]})
        body = json.loads(request.content)
        self.seen.append(body)
        replies = self.bggpt if body["model"] == BGGPT else self.brain
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": f"model '{body['model']}' not found"})
        if isinstance(reply, list):
            return httpx.Response(200, content="\n".join(json.dumps(c) for c in reply).encode(),
                                  headers={"content-type": "application/x-ndjson"})
        return httpx.Response(200, json=reply)


def client(tmp_path, server, provider=LlmProvider.OLLAMA, bggpt=True):
    cfg = Config.for_tests(tmp_path)
    cfg.bggpt = bggpt
    cfg.llm_provider = provider
    cfg.llm_url = "http://fake:11434" if provider == LlmProvider.OLLAMA else "http://fake:1234/v1"
    store = Store(tmp_path / "chroma")
    http = httpx.AsyncClient(transport=httpx.MockTransport(server))
    return AiClient(cfg, store, Executor(False, tmp_path / "audit.log"), SharedCatalog(), threading.Event(), http)


def turn(ai_client, text):
    seen, events = [], []
    reply = asyncio.run(ai_client.respond(text, events.append, on_text=lambda t, speak: seen.append((t, speak))))
    return reply, seen, events


def notes(events):
    return [e.line.text for e in events if isinstance(e, Chat) and e.line.role == Role.SYSTEM]


def without_length(options):
    return {k: v for k, v in options.items() if k != "num_predict"}


def test_a_message_in_bulgarian_is_answered_in_english_and_bggpt_says_it_as_its_written(tmp_path):
    server = Ollama([said("Yes, I'm ready.")], [WARM, streamed("Да", ",", " готова", " съм", ".")])
    reply, seen, _ = turn(client(tmp_path, server), "Готова ли си?")
    assert reply == "Да, готова съм."
    assert seen == [("Да", True), ("Да,", True), ("Да, готова", True), ("Да, готова съм", True),
                    ("Да, готова съм.", True)]
    brain, = server.asked(BRAIN)
    assert brain["stream"] is False, "the brain's rounds aren't shown: only the Bulgarian is"
    assert "always answer in English" in brain["messages"][0]["content"]
    assert "answer in Bulgarian" not in brain["messages"][0]["content"]
    assert IN_ENGLISH in brain["messages"][-1]["content"]
    warm, write = server.asked(BGGPT)
    assert warm["stream"] is False and warm["options"]["num_predict"] == 1
    assert warm["messages"] == start(True)[:-1], "the warm-up stops at the last example's question"
    assert write["stream"] is True
    assert write["messages"] == start(True) + [{"role": "user", "content": asked("Готова ли си?", "Yes, I'm ready.")}]
    assert without_length(warm["options"]) == without_length(write["options"]), "never loaded again"
    assert write["options"]["num_gpu"] == 0, "on the CPU: the graphics card is the brain's"


def test_without_a_live_reply_the_bulgarian_comes_whole(tmp_path):
    server = Ollama([said("Yes, I'm ready.")], [WARM, streamed("Да, готова съм.")])
    assert asyncio.run(client(tmp_path, server).respond("Готова ли си?", lambda e: None)) == "Да, готова съм."


def test_the_next_replies_read_only_whats_new(tmp_path):
    server = Ollama([said("I'm here.")], [WARM, streamed("Тук съм.")])
    ai_client = client(tmp_path, server)
    for message in ("Там ли си?", "Чуваш ли ме?", "Ехо?"):
        assert turn(ai_client, message)[0] == "Тук съм."
    assert [body["stream"] for body in server.asked(BGGPT)] == [False, True, True, True], "one warm-up"


def test_bggpt_is_warmed_up_again_every_few_replies_and_for_another_voice(tmp_path, monkeypatch):
    monkeypatch.setattr(bulgarian, "REWARM_EVERY", 2)
    server = Ollama([said("I'm here.")], [WARM, streamed("Тук съм.")])
    ai_client = client(tmp_path, server)
    for message in ("Там ли си?", "Чуваш ли ме?", "Ехо?"):
        turn(ai_client, message)
    assert [body["stream"] for body in server.asked(BGGPT)] == [False, True, True, False, True]
    ai_client.db.add_character("Kiyotaka", str(tmp_path / "kiyotaka.vrm"))
    ai_client.db.set_active_character("Kiyotaka")
    ai_client.db.set_character_voice("Kiyotaka", "male")
    turn(ai_client, "А сега?")
    warm, write = server.asked(BGGPT)[-2:]
    assert warm["messages"] == start(False)[:-1] and "мъжки род" in write["messages"][0]["content"]


def test_bggpt_loaded_afresh_is_warmed_up_again_right_after(tmp_path):
    server = Ollama([said("I'm here.")], [WARM, streamed("Тук съм.", load_duration=5_000_000_000), WARM])
    ai_client = client(tmp_path, server)

    async def run():
        reply = await ai_client.respond("Там ли си?", lambda e: None)
        await asyncio.sleep(0.05)  # the warm-up runs in the background
        return reply

    assert asyncio.run(run()) == "Тук съм."
    assert [body["stream"] for body in server.asked(BGGPT)] == [False, True, False]


def test_a_message_in_english_is_the_brains_to_answer_as_its_written(tmp_path):
    server = Ollama([[{"message": {"content": "It's "}}, {"message": {"content": "3 pm."}, "done": True}]])
    reply, seen, _ = turn(client(tmp_path, server), "What time is it?")
    assert reply == "It's 3 pm." and seen[-1] == ("It's 3 pm.", True)
    assert server.asked(BGGPT) == []
    brain, = server.asked(BRAIN)
    assert brain["stream"] is True and IN_ENGLISH not in brain["messages"][-1]["content"]


def test_with_bggpt_the_prompt_is_the_same_in_either_language_so_it_stays_cached(tmp_path):
    ai_client = client(tmp_path, Ollama([]))
    assert ai_client.system_prompt(Language.BULGARIAN, True) == ai_client.system_prompt(Language.ENGLISH, True)
    assert "always answer in English" in ai_client.system_prompt(Language.ENGLISH, True)
    assert ai_client.system_prompt(Language.BULGARIAN).endswith("answer in Bulgarian.")


def test_without_bggpt_on_ollama_the_brain_says_it_in_bulgarian_and_then_writes_bulgarian_itself(tmp_path):
    server = Ollama([said("Yes, I'm ready."), [{"message": {"content": "Да, готова съм."}, "done": True}],
                     [{"message": {"content": "Да, тук съм."}, "done": True}]], [404])
    ai_client = client(tmp_path, server)
    reply, seen, events = turn(ai_client, "Готова ли си?")
    assert reply == "Да, готова съм." and seen == [("Да, готова съм.", True)] and notes(events) == []
    _, again = server.asked(BRAIN)
    assert [m["content"] for m in again["messages"][-2:]] == ["Yes, I'm ready.", SAY_IN_BULGARIAN]
    assert again["stream"] is True, "the brain's Bulgarian is shown as it's written"
    # Known missing: the brain writes the Bulgarian from the start, and the user is told why, once.
    reply, _, events = turn(ai_client, "Там ли си?")
    assert reply == "Да, тук съм."
    assert server.asked(BRAIN)[-1]["messages"][0]["content"].endswith("answer in Bulgarian.")
    told, = notes(events)
    assert f"ollama pull {BGGPT}" in told
    assert notes(turn(ai_client, "А сега?")[2]) == []
    assert len(server.asked(BGGPT)) == 1, "asked once, then not again"


def test_an_answer_bggpt_didnt_write_in_bulgarian_is_never_spoken_and_the_brain_says_it(tmp_path):
    server = Ollama([said("Yes, I'm ready."), [{"message": {"content": "Да, готова съм."}, "done": True}]],
                    [WARM, streamed("Yes", ", I'm ready.")])
    reply, seen, _ = turn(client(tmp_path, server), "Готова ли си?")
    assert reply == "Да, готова съм."
    assert seen == [("Yes", False), ("Yes, I'm ready.", False), ("", False), ("Да, готова съм.", True)]


@pytest.mark.parametrize("broken", [
    streamed("Да, да, да, да", done_reason="length"),  # ran on until it was stopped
    [{"message": {"content": "Да"}}, {"error": "out of memory"}],
    500,
    [{"message": {"content": "   "}, "done": True}],
])
def test_when_bggpt_fails_the_brain_says_it_in_bulgarian(tmp_path, broken):
    server = Ollama([said("Yes, I'm ready."), [{"message": {"content": "Да, готова съм."}, "done": True}]],
                    [WARM, broken])
    reply, seen, _ = turn(client(tmp_path, server), "Готова ли си?")
    assert reply == "Да, готова съм." and seen[-1] == ("Да, готова съм.", True)
    assert ("", False) in seen or not seen[:-1], "whatever BgGPT showed is withdrawn"


def test_a_label_bggpt_starts_with_is_left_out(tmp_path):
    server = Ollama([said("Yes, I'm ready.")], [WARM, streamed("Отговор", ":", " Да,", " готова съм.")])
    reply, seen, _ = turn(client(tmp_path, server), "Готова ли си?")
    assert reply == "Да, готова съм." and seen == [("Да,", True), ("Да, готова съм.", True)]


@pytest.mark.parametrize("answer", ["It's a long one. " * 100, "Run this:\n```\nls -la\n```"])
def test_a_long_answer_or_code_is_the_brains_to_say_in_bulgarian(tmp_path, answer):
    server = Ollama([said(answer), [{"message": {"content": "Ето."}, "done": True}]])
    assert turn(client(tmp_path, server), "Покажи ми")[0] == "Ето."
    assert server.asked(BGGPT) == [], "BgGPT isn't asked, not even warmed up"


def test_with_lm_studio_the_brain_writes_the_bulgarian(tmp_path):
    seen = []

    def lm_studio(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen2.5-7b-instruct"}]})
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Да, готова съм."}}]})

    ai_client = client(tmp_path, lm_studio, LlmProvider.LM_STUDIO)
    assert turn(ai_client, "Готова ли си?")[0] == "Да, готова съм."
    brain, = seen
    assert brain["messages"][0]["content"].endswith("answer in Bulgarian.")
    asyncio.run(ai_client.bulgarian.warm_up())
    assert len(seen) == 1, "no warm-up either"


def test_the_warm_up_at_start(tmp_path):
    server = Ollama([])
    asyncio.run(client(tmp_path, server).bulgarian.warm_up())
    warm, = server.asked(BGGPT)
    assert warm["messages"] == start(True)[:-1] and warm["keep_alive"] == bulgarian.KEEP_ALIVE
    off = Ollama([])
    asyncio.run(client(tmp_path / "off", off, bggpt=False).bulgarian.warm_up())
    assert off.seen == []


def test_what_bggpt_is_given():
    assert asked("", "Nice photo!") == "Съобщението: (снимка)\nОтговорът на английски: Nice photo!"
    long = asked("а" * 1000, "Ok.")
    assert len(long) < 500 and "…" in long, "enough of the message to see what was asked"
    female, male = start(True)[0]["content"], start(False)[0]["content"]
    assert "помощничка" in female and "женски род" in female
    assert "помощник" in male and "мъжки род" in male


def test_bulgarian_lets_names_and_commands_stay_in_latin_letters():
    assert is_bulgarian("Изпълни `pip install requests` в терминал.")
    assert is_bulgarian("Chrome е отворен.")
    assert not is_bulgarian("Yes, I'm ready.") and not is_bulgarian("42") and not is_bulgarian("")


@pytest.mark.parametrize("written, done, begins", [
    ("Да", False, 0),
    ("Отговор", False, None),
    ("Отговор: Да", False, 9),
    ("**Отговор:** Да", False, 13),
    ("Отговорът на", False, None),
    ("Отговорът на въпроса", False, 0),
    ("Отговорът на български: Да", False, 24),
    ("Ето", False, None),
    ("Ето три идеи", False, 0),
    ("Ето го файлът", False, 0),
    ("Ето отговора: Добре", False, 14),
    ("123 файла", False, 0),
    ("„Шопска“", False, 0),
    ("", False, None),
    ("Ето", True, 0),
])
def test_a_label_is_told_apart_as_soon_as_it_can_be(written, done, begins):
    assert label_end(written, done) == begins
