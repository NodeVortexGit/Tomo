"""The archive: every line and picture of every chat, with its date, found
again by meaning (EmbeddingGemma 2 in Ollama, faked here) — and Tomo
answering from it, and showing the picture."""

import asyncio
import base64
import hashlib
import io
import json
import math
import threading
import time
from pathlib import Path

import httpx
import pytest
from PIL import Image

from tomo import archive as archived
from tomo import brain
from tomo.ai import AiClient, SharedCatalog, conversation
from tomo.archive import DOCUMENT, QUERY, Archive, day_bounds, pieces, stamp, when
from tomo.commands import Executor
from tomo.config import Config, LlmProvider
from tomo.db import Store
from tomo.events import Attachment, Chat, ChatLine, Role

APRIL_FIRST = int(time.mktime((2026, 4, 1, 18, 42, 0, 0, 0, -1)) * 1000)  # a Wednesday, here
LATER = int(time.mktime((2026, 6, 3, 9, 5, 0, 0, 0, -1)) * 1000)

# What each test picture shows, by its colour.
PICTURES = {(240, 240, 240): ["fridge", "cheese"], (40, 90, 200): ["beach"]}
CONCEPTS = {
    "cheese": ["cheese", "сирене"], "fridge": ["fridge", "хладилник"], "sister": ["sister", "сестра"],
    "keys": ["keys", "ключ"], "beach": ["beach", "плаж"], "movie": ["movie", "film", "филм"],
}


def unit(vector):
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


def meaning(concepts, words, weight=0.6):
    """A vector like the model's: a part every text shares (so unrelated
    lines score about 0.64 — 0.6 to 0.7 with the real model, and a picture
    against a question about 0.53), and a part for what it's about — its
    concepts, or, with none, a few directions of its own."""
    vector = [0.0] * 256
    if concepts:
        for c in concepts:
            vector[1 + list(CONCEPTS).index(c)] = 1.0
    else:
        digest = hashlib.blake2b(words.encode(), digest_size=6).digest()
        for b in digest[:3]:
            vector[32 + b % 224] = 1.0
    part = unit(vector)
    base = math.sqrt(1 - weight * weight)
    return [base if i == 0 else weight * x for i, x in enumerate(part)]


class FakeOllama:
    """/api/embed as EmbeddingGemma 2 would, roughly; /api/tags; /api/chat
    with the replies given, in order."""

    def __init__(self, replies=(), missing=False):
        self.replies = list(replies)
        self.missing = missing
        self.embeds, self.chats = [], []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        path = request.url.path
        if path.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "gemma4:12b-it-qat",
                                                         "details": {"parameter_size": "12B"}}]})
        if path.endswith("/api/embed"):
            self.embeds.append(body)
            if self.missing:
                return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
            items = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return httpx.Response(200, json={"embeddings": [self.vector(item) for item in items]})
        if path.endswith("/api/chat"):
            self.chats.append(body)
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if not body.get("stream"):
                return httpx.Response(200, json={"message": reply, "done": True})
            chunks = [{"message": reply, "done": False}, {"message": {"role": "assistant", "content": ""}, "done": True}]
            return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode(),
                                  headers={"content-type": "application/x-ndjson"})
        return httpx.Response(404, json={"error": "not found"})

    @staticmethod
    def vector(item):
        if isinstance(item, dict):  # a picture: what it shows, by its colour
            with Image.open(io.BytesIO(base64.b64decode(item["image"]))) as image:
                colour = image.convert("RGB").getpixel((5, 5))
            shows = next((c for rgb, c in PICTURES.items() if all(abs(a - b) < 12 for a, b in zip(rgb, colour))), [])
            return meaning(shows, f"picture {colour}", weight=0.75)
        assert item.startswith((QUERY, DOCUMENT)), "EmbeddingGemma's prompts go first"
        text = item.split(": ", 2)[-1].lower()
        return meaning([c for c, words in CONCEPTS.items() if any(w in text for w in words)], text)


def picture(folder: Path, name: str, colour) -> Attachment:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jpg"
    Image.new("RGB", (64, 48), colour).save(path, "JPEG")
    return Attachment(str(path), f"C:\\Pictures\\{name}.jpg", "picture: JPEG 64×48")


def setup(tmp_path, fake: FakeOllama):
    cfg = Config.for_tests(tmp_path)
    cfg.archive = True
    cfg.llm_provider, cfg.llm_url = LlmProvider.OLLAMA, "http://fake:11434"
    db = Store(tmp_path / "chroma")
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    ai = AiClient(cfg, db, Executor(False, tmp_path / "audit.log"), SharedCatalog(), threading.Event(), http)
    ai.archive = Archive(cfg, db, ai.server, http)
    return db, ai


def remember_april(db: Store, folder: Path) -> Attachment:
    """An old chat: cheese in the fridge, said and shown; and other things."""
    fridge = picture(folder, "fridge", (240, 240, 240))
    db.add_message(ChatLine(Role.USER, "I bought cheese, it's in the fridge now", APRIL_FIRST), "april")
    db.add_message(ChatLine(Role.ASSISTANT, "Nice, enjoy it!", APRIL_FIRST + 5_000), "april")
    db.add_message(ChatLine(Role.USER, "look", APRIL_FIRST + 60_000, (fridge,)), "april")
    db.add_message(ChatLine(Role.USER, "My sister comes on Friday", LATER), "june")
    db.add_message(ChatLine(Role.USER, "The beach was lovely", LATER + 60_000,
                            (picture(folder, "beach", (40, 90, 200)),)), "june")
    return fridge


def always_quiet():
    return 1e9


# ---- building it ---------------------------------------------------------------------------------


def test_every_line_and_picture_goes_in_with_its_date(tmp_path):
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    remember_april(db, tmp_path / "attachments")
    assert asyncio.run(ai.archive.catch_up(always_quiet)) == 5, "five lines"
    assert db.archive_count() == 7, "five lines' words and two pictures"
    line = db.archive.get(ids=["line-000000000-0"])
    assert line["documents"] == ["I bought cheese, it's in the fridge now"]
    meta = line["metadatas"][0]
    assert {k: meta[k] for k in ("date", "time", "year", "month", "day", "weekday", "kind", "chat", "role")} == {
        "date": "2026-04-01", "time": "18:42", "year": 2026, "month": 4, "day": 1, "weekday": "Wednesday",
        "kind": "line", "chat": "april", "role": "user"}
    shot = db.archive.get(ids=["picture-000000002-0"])
    assert shot["documents"] == ["look"], "the words sent with it"
    assert shot["metadatas"][0]["path"].endswith("fridge.jpg") and shot["metadatas"][0]["kind"] == "picture"
    assert all(e["options"]["num_gpu"] == 0 for e in fake.embeds), "on the CPU: the graphics card is the brain's"
    assert all(e["model"] == "embeddinggemma-2" for e in fake.embeds)
    # Up to date: nothing more, until something new is said.
    assert asyncio.run(ai.archive.catch_up(always_quiet)) == 0
    db.add_message(ChatLine(Role.USER, "and milk", LATER + 120_000), "june")
    assert asyncio.run(ai.archive.catch_up(always_quiet)) == 1 and db.archive_count() == 8


def test_without_the_model_it_waits_and_catches_up_later(tmp_path):
    fake = FakeOllama(missing=True)
    db, ai = setup(tmp_path, fake)
    remember_april(db, tmp_path / "attachments")
    assert asyncio.run(ai.archive.catch_up(always_quiet)) == 0 and db.archive_count() == 0
    assert not ai.archive.ready(), "not asked again for a while"
    assert "ollama pull embeddinggemma-2" in ai.archive.embedder.why_missing
    asked = len(fake.embeds)
    assert asyncio.run(ai.archive.related("cheese?", "new", None)) == [] and len(fake.embeds) == asked
    fake.missing, ai.archive.embedder.missing_until = False, 0.0  # pulled since; the next try finds it
    assert asyncio.run(ai.archive.catch_up(always_quiet)) == 5 and db.archive_count() == 7


def test_it_grows_only_while_no_one_is_talking(tmp_path):
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    remember_april(db, tmp_path / "attachments")
    silence = iter([0.0, 3.0] + [1e9] * 50)

    async def run():
        task = asyncio.create_task(ai.archive.catch_up(lambda: next(silence), quiet=0.02))
        await asyncio.sleep(0.01)
        waited = not fake.embeds  # someone was talking: nothing yet
        return waited, await task

    waited, added = asyncio.run(run())
    assert waited and added == 5


def test_a_model_of_another_kind_starts_the_archive_again(tmp_path):
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    remember_april(db, tmp_path / "attachments")
    asyncio.run(ai.archive.catch_up(always_quiet))
    ai.cfg.archive_model = "another-embedder"
    other = Archive(ai.cfg, db, ai.server, ai.http)
    assert other.marker() == -1 and db.archive_count() == 0, "its vectors don't mix with the last model's"


def test_a_long_line_is_found_in_pieces():
    text = " ".join(f"Sentence number {i} is about something else entirely." for i in range(60))
    parts = pieces(text)
    assert len(parts) > 3 and all(len(p) <= archived.PIECE_CHARS for p in parts)
    assert all(p.endswith(".") for p in parts[:-1]), "cut after a sentence"
    assert " ".join(parts) == text
    assert pieces("short") == ["short"] and pieces("   ") == []


def test_dates_are_said_in_full():
    assert when(APRIL_FIRST) == "Wednesday 1 April 2026, 18:42"
    assert stamp(APRIL_FIRST)["date"] == "2026-04-01"
    start, end = day_bounds("2026-04-01", "2026-04-01")
    assert start <= APRIL_FIRST < end and end - start == 86_400_000
    assert day_bounds("whenever", None) == (None, None)


# ---- finding things ---------------------------------------------------------------------------


def test_a_question_finds_the_line_and_the_picture_from_months_ago(tmp_path):
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    fridge = remember_april(db, tmp_path / "attachments")
    asyncio.run(ai.archive.catch_up(always_quiet))
    found = asyncio.run(ai.archive.related("do I have cheese in the fridge?", "today", None))
    assert [(f.kind, f.text) for f in found] == [("line", "I bought cheese, it's in the fridge now"),
                                                 ("picture", "look")]
    assert found[1].picture.path == fridge.path and found[0].at_ms == APRIL_FIRST
    assert asyncio.run(ai.archive.related("имам ли сирене в хладилника?", "today", None)), "in Bulgarian too"
    assert asyncio.run(ai.archive.related("what's the time?", "today", None)) == [], "nothing for the unrelated"
    # Asked again in another chat: what was told comes back, not the question.
    db.add_message(ChatLine(Role.USER, "Do I have cheese in the fridge?", LATER), "june")
    asyncio.run(ai.archive.catch_up(always_quiet))
    again = asyncio.run(ai.archive.related("do I have cheese in the fridge?", "today", None))
    assert [f.text for f in again] == ["I bought cheese, it's in the fridge now", "look"]
    assert "Do I have cheese in the fridge?" in [f.text for f in asyncio.run(ai.archive.search("cheese"))], \
        "recall finds it"
    assert fake.embeds[-1]["input"][0].startswith(QUERY)
    # What the model has in front of it already (this chat, lately) isn't brought again.
    assert asyncio.run(ai.archive.related("cheese in the fridge?", "april", APRIL_FIRST - 1)) == []
    assert asyncio.run(ai.archive.related("cheese in the fridge?", "april", APRIL_FIRST + 30_000)), \
        "older lines of the same chat are"


def test_the_pictures_sent_around_a_line_found_come_with_it(tmp_path):
    """Its own looks needn't match: it was sent with what was said."""
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    folder = tmp_path / "attachments"
    db.add_message(ChatLine(Role.USER, "I bought cheese, it's in the fridge now", APRIL_FIRST), "april")
    db.add_message(ChatLine(Role.USER, "", APRIL_FIRST + 60_000, (picture(folder, "shelf", (90, 60, 30)),)), "april")
    db.add_message(ChatLine(Role.USER, "", APRIL_FIRST + 7_200_000, (picture(folder, "later", (10, 10, 10)),)),
                   "april")
    db.add_message(ChatLine(Role.USER, "", APRIL_FIRST + 60_000, (picture(folder, "elsewhere", (200, 10, 10)),)),
                   "another")
    asyncio.run(ai.archive.catch_up(always_quiet))
    found = asyncio.run(ai.archive.related("cheese?", "today", None))
    assert [(f.kind, Path(f.picture.path).name if f.picture else f.text) for f in found] == [
        ("line", "I bought cheese, it's in the fridge now"), ("picture", "shelf.jpg")]
    assert found[1].at_ms == APRIL_FIRST + 60_000 and found[1].score == found[0].score
    searched = asyncio.run(ai.archive.search("cheese"))
    assert [f.kind for f in searched] == ["line", "picture"], "recall too"


def test_a_turn_answers_from_an_earlier_chat_and_shows_the_picture(tmp_path):
    reply = {"role": "assistant", "content": "On 1 April you told me you'd bought cheese — here's your fridge.",
             "tool_calls": [{"function": {"name": "show_picture", "arguments": {"name": "P1"}}}]}
    fake = FakeOllama([reply])
    db, ai = setup(tmp_path, fake)
    fridge = remember_april(db, tmp_path / "attachments")
    asyncio.run(ai.archive.catch_up(always_quiet))
    events = []
    asyncio.run(brain.handle_user_text(db, ai, None, None, events.append, "do I have cheese in the fridge?",
                                       chat="today"))
    asked = fake.chats[-1]["messages"][-1]
    assert asked["role"] == "user" and asked["content"].startswith("do I have cheese in the fridge?\n\n")
    assert "(From your earlier chats" in asked["content"]
    assert '- Wednesday 1 April 2026, 18:42: the user said: "I bought cheese, it\'s in the fridge now"' in asked["content"]
    assert '- Wednesday 1 April 2026, 18:43: the user sent picture P1 with the words "look"' in asked["content"]
    assert "show_picture" in asked["content"] and len(asked["images"]) == 1, "the model sees the picture"
    assert asked["content"].rstrip().endswith("now.)"), "and knows the date"
    # The reply carries the picture: shown in the chat, and kept with it.
    line = [e.line for e in events if isinstance(e, Chat) and e.line.role == Role.ASSISTANT][-1]
    assert line.text.startswith("On 1 April") and [a.path for a in line.attachments] == [fridge.path]
    assert line.attachments[0].about == "the picture the user sent on Wednesday 1 April 2026, 18:43"
    kept = db.chat_lines("today")[0]
    assert [len(l.attachments) for l in kept] == [0, 1]
    assert ai.take_shown() == (), "shown once"


def test_recall_searches_every_chat_by_meaning_and_between_dates(tmp_path):
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    remember_april(db, tmp_path / "attachments")
    asyncio.run(ai.archive.catch_up(always_quiet))

    def call(tool, **args):
        return asyncio.run(ai.dispatch_tool(tool, args, lambda event: None))

    found = call("recall", query="cheese in the fridge")
    assert "From your chats, the oldest first:" in found
    assert '- Wednesday 1 April 2026, 18:42: the user said: "I bought cheese, it\'s in the fridge now"' in found
    assert "sent a picture with the words \"look\" — P1" in found
    assert [name for name, _ in ai.pictures.to_see] == ["P1"], "the model is shown it after the tools"
    assert call("show_picture", name="p 1") == "P1 is shown with your answer"
    assert call("show_picture", name="P7").startswith("there's no picture called P7")
    # Between dates: June's lines only; and with no words, what was said then.
    june = call("recall", query="beach", **{"from": "2026-06-01", "to": "2026-06-30"})
    assert "The beach was lovely" in june and "cheese" not in june
    assert "April" not in call("recall", query="cheese", **{"from": "2026-06-01"})
    that_day = call("recall", **{"from": "2026-06-03", "to": "2026-06-03"})
    assert "My sister comes on Friday" in that_day and "cheese" not in that_day


def test_without_the_archive_recall_still_finds_words(tmp_path):
    db, ai = setup(tmp_path, FakeOllama(missing=True))
    remember_april(db, tmp_path / "attachments")
    found = asyncio.run(ai.dispatch_tool("recall", {"query": "cheese"}, lambda event: None))
    assert "I bought cheese" in found and "Wednesday 1 April 2026" in found


def test_a_deleted_chat_leaves_the_archive_and_a_picture_shown_elsewhere_stays(tmp_path):
    fake = FakeOllama()
    db, ai = setup(tmp_path, fake)
    folder = tmp_path / "attachments"
    fridge = remember_april(db, folder)
    asyncio.run(ai.archive.catch_up(always_quiet))
    db.add_message(ChatLine(Role.ASSISTANT, "Here it is.", LATER, (Attachment(fridge.path, "", "shown"),)), "today")
    brain.delete_chat(db, "april", folder)
    ai.archive.forget("april")
    assert db.archive_count({"chat": "april"}) == 0 and db.archive_count() == 3
    assert Path(fridge.path).exists(), "another chat still shows it"
    brain.delete_chat(db, "today", folder)
    assert not Path(fridge.path).exists(), "now nothing does"


def test_a_chat_deleted_while_it_goes_in_stays_out(tmp_path):
    db, ai = setup(tmp_path, FakeOllama())
    folder = tmp_path / "attachments"
    remember_april(db, folder)

    def quiet_for():  # the lines have been read, and are being embedded: the chat is deleted
        if "april" not in ai.archive.forgotten:
            brain.delete_chat(db, "april", folder)
            ai.archive.forget("april")
        return 1e9

    assert asyncio.run(ai.archive.catch_up(quiet_for)) == 5
    assert db.archive_count({"chat": "april"}) == 0 and db.archive_count({"chat": "june"}) == 3


def test_a_picture_shown_again_is_noted_not_sent_again():
    shown = Attachment("C:/fridge.jpg", "", "the picture the user sent on Wednesday 1 April 2026, 18:43")
    history = [ChatLine(Role.USER, "cheese?", 1), ChatLine(Role.ASSISTANT, "Yes, here.", 2, (shown,))]
    msgs = conversation(history, "thanks")
    assert msgs[1].text == ("Yes, here.\n\n(You showed the user the picture the user sent on Wednesday 1 April "
                            "2026, 18:43.)")
    assert all(not m.images for m in msgs) and "[Image" not in msgs[1].text


def records(db: Store, kind: str, scores: dict[str, float]) -> list[float]:
    """Records of ``kind`` this alike (cosine) to the question returned."""
    ids, vectors, metas = [], [], []
    for i, score in enumerate(scores.values()):
        vector = [0.0] * 64
        vector[0], vector[1 + i] = score, math.sqrt(1 - score * score)
        ids.append(f"{kind}-{i}"), vectors.append(vector)
        metas.append({"kind": kind, "chat": "c", "seq": i, "role": "user", "at_ms": APRIL_FIRST, "path": "p"})
    db.archive_put(ids, vectors, list(scores), metas)
    return [1.0] + [0.0] * 63


@pytest.mark.parametrize("kind, floor, below, above", [
    ("line", 0.73, 0.78, 0.81),  # bar: 0.73 + 0.065 = 0.795 (and at least 0.74)
    ("picture", 0.58, 0.635, 0.66),  # bar: 0.58 + 0.06 = 0.64 (and at least 0.64)
])
def test_a_match_has_to_stand_out_from_what_the_question_finds_anyway(tmp_path, kind, floor, below, above):
    cfg = Config.for_tests(tmp_path)
    db = Store(tmp_path / "chroma")
    found = Archive(cfg, db)
    question = records(db, kind, {"above": above, "below": below} | {f"other {i}": floor for i in range(12)})
    assert [f.text for f in found._best(kind, question, None)] == ["above"]
    assert [f.text for f in found._best(kind, question, None, archived.LOOSER)] == ["above", "below"], \
        "recall lets a little more through"
    # With little to compare with, a fixed bar: 0.79 for a line, 0.65 for a picture.
    few = Store(tmp_path / "few")
    question = records(few, kind, {"above": above, "below": below - 0.02})
    assert [f.text for f in Archive(cfg, few)._best(kind, question, None)] == ["above"]
    assert found._best("line" if kind == "picture" else "picture", question, None) == [], "each kind on its own"
