"""The internet link's page (remote.html) in a real browser: its encryption
against the same numbers as remote.py's, and Tomo's chat in it over the
link — talking, walking, a wrong key, another device taking over, a new
link, and waiting to be let in (or not). Needs Playwright and its Chromium
(skipped without them)."""

import base64
import hashlib
import os

import numpy as np
import pytest

from tomo import attachments, phone, remote
from tomo.devices import Devices
from tomo.events import Chat, ChatDraft, ChatLine, Role, Thinking

from test_phone import requests
from test_remote import CLIENT_NONCE, HELLO, HELLO_FRAME, KEY, SERVER_NONCE, WebClient, let_in, wait_for_request

sync_api = pytest.importorskip("playwright.sync_api")

FRAGMENT = "#k=" + base64.urlsafe_b64encode(KEY).rstrip(b"=").decode()
# What Tomo's side seals second, to the page (see test_remote.py).
LINE = '{"type":"line","text":"Здравей"}'.encode("utf-8")
LINE_FRAME = ("64b28ba486a117de756b0f53aa1a9d22e35427e772c0ae4e54e724eb359071ffacad1d4d9229a3b75b66a0d9b471"
              "00342fdafeeb08d5040e")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except Exception as e:  # noqa: BLE001 - Playwright without its browser
            pytest.skip(f"no Chromium for Playwright: {e}")
        yield chromium
        chromium.close()


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "pasted_dir", lambda: tmp_path / "pasted")
    link = phone.Link("Tomo", listen=None).start()
    server = remote.Server(link, KEY, let_in(Devices()))
    yield link, server
    server.close()
    link.close()


@pytest.fixture
def asking(tmp_path):
    """No one lets devices in but the test: (link, server, devices)."""
    link = phone.Link("Tomo", listen=None).start()
    devices = Devices(tmp_path / "devices.json")
    server = remote.Server(link, KEY, devices)
    yield link, server, devices
    server.close()
    link.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 420, "height": 860})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    yield page
    context.close()
    assert errors == [], errors  # a script error, or the page's policy refusing something


def opened(page, server, fragment: str = FRAGMENT):
    page.goto(f"http://127.0.0.1:{server.port}/{fragment}")
    return page


def connected(page) -> None:
    sync_api.expect(page.locator("#status")).to_contain_text("Connected", timeout=10_000)
    sync_api.expect(page.locator("#text")).to_be_enabled()


def test_the_page_seals_and_opens_as_tomo_does(served, page):
    _, server = served
    opened(page, server, "")  # no key: the page says so, and its script is all there is to try
    sync_api.expect(page.locator("#notice")).to_contain_text("needs Tomo's whole link")
    got = page.evaluate(
        """async ([key, cn, sn, hello, line]) => {
            const bytes = (a) => new Uint8Array(a);
            const hex = (b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, "0")).join("");
            const [toServer, toClient] = await sessionKeys(bytes(key), bytes(cn), bytes(sn));
            const frames = await new Sealer(toServer).seal(bytes(hello));
            const opener = new Opener(toClient);
            opener.count = 1;  // the line is Tomo's second message
            const opened = await opener.open(bytes(line));
            const chunked = new Sealer(toServer), back = new Opener(toServer);
            const long = new Uint8Array(2 * CHUNK + 5).map((_, i) => i % 251);
            const pieces = await chunked.seal(long);
            const whole = [];
            for (const p of pieces) whole.push(await back.open(p));
            let wrong = "opened";
            try { await new Opener(toClient).open(frames[0]); } catch (e) { wrong = "refused"; }
            return {
                hello: frames.map(hex), line: new TextDecoder().decode(opened), pieces: pieces.length,
                whole: whole[0] === null && whole[1] === null && hex(whole[2]) === hex(long), wrong,
                key: keyFromAddress(),
            };
        }""",
        [list(KEY), list(CLIENT_NONCE), list(SERVER_NONCE), list(HELLO), list(bytes.fromhex(LINE_FRAME))],
    )
    assert got["hello"] == [HELLO_FRAME]
    assert got["line"] == LINE.decode("utf-8")
    assert got["pieces"] == 3 and got["whole"] and got["wrong"] == "refused"
    assert got["key"] is None  # no "#k=" in the address
    page.evaluate("(fragment) => { location.hash = fragment; }", FRAGMENT)
    assert page.evaluate("Array.from(keyFromAddress())") == list(KEY)


def test_a_browser_with_the_link_talks_to_tomo(served, page, tmp_path):
    link, server = served
    picture = tmp_path / "fridge.jpg"
    from PIL import Image

    Image.new("RGB", (320, 240), (240, 200, 120)).save(picture)
    link.observe(Chat(ChatLine(Role.USER, "I have cheese", at_ms=1_775_030_400_000,
                               attachments=(attachments.Attachment(str(picture), str(picture), "the fridge"),))))
    link.observe(Chat(ChatLine(Role.ASSISTANT, "Noted: cheese, in the fridge.", at_ms=1_775_030_460_000)))
    opened(page, server)
    connected(page)
    assert requests(link, "connected")[-1]["name"].startswith("Chrome on ")
    bubbles = page.locator("#chat .bubble")
    sync_api.expect(bubbles).to_have_text(["I have cheese", "Noted: cheese, in the fridge."])
    sync_api.expect(page.locator("#chat .thumb img")).to_have_count(1)  # the picture, asked for and shown
    page.locator("#chat .thumb").click()
    sync_api.expect(page.locator("#viewer")).to_have_class("open")
    page.locator("#viewer").click()

    page.locator("#text").fill("Do I have cheese?")
    page.locator("#text").press("Enter")
    said = requests(link, "say")[-1]
    assert said["text"] == "Do I have cheese?" and said["images"] == ()
    sync_api.expect(page.locator("#text")).to_have_value("")

    link.observe(Thinking(True))
    sync_api.expect(page.locator("#chat .typing")).to_have_count(1)
    link.observe(ChatDraft("Yes, on the"))
    sync_api.expect(bubbles.last).to_have_text("Yes, on the")
    link.observe(Thinking(False))
    link.observe(Chat(ChatLine(Role.ASSISTANT, "Yes, on the first of April.", at_ms=1_775_030_520_000)))
    sync_api.expect(bubbles.last).to_have_text("Yes, on the first of April.")
    sync_api.expect(page.locator("#chat .typing")).to_have_count(0)

    drawn = np.zeros((phone.LOOK_PX * phone.LOOK_SCALE,) * 2 + (4,), np.uint8)
    drawn[100:380, 140:340] = (120, 230, 240, 255)
    link.send_look(drawn.tobytes())
    link.send_where(0.25, 0.8, 0.5, 2.0)
    sync_api.expect(page.locator("#tomo")).to_be_visible()
    stage = page.locator("#stage").bounding_box()
    assert abs(stage["width"] / stage["height"] - 2.0) < 0.05  # the computer's window, as it is
    page.locator("#stage").click(position={"x": stage["width"] * 0.75, "y": stage["height"] / 2})
    walk = requests(link, "walk")[-1]
    assert abs(walk["x"] - 0.75) < 0.02

    page.locator("#more").click()
    page.locator("#new-chat").click()
    requests(link, "new_chat")
    page.locator("#more").click()
    page.locator("#hide").click()
    assert requests(link, "hide")[-1]["on"] is True

    page.set_input_files("#files", str(picture))
    sync_api.expect(page.locator("#picked .chip")).to_have_count(1)
    page.locator("#send").click()
    said = requests(link, "say")[-1]
    assert said["text"] == "" and len(said["images"]) == 1
    with Image.open(said["images"][0]) as sent:
        assert sent.format == "JPEG" and sent.size == (320, 240)
    page.screenshot(path=str(tmp_path / "page.png"))
    if folder := os.environ.get("TOMO_SCREENSHOTS"):
        page.screenshot(path=os.path.join(folder, "remote-page.png"))


def test_a_wrong_or_missing_key_is_said_plainly(served, page):
    link, server = served
    opened(page, server, "#k=" + base64.urlsafe_b64encode(bytes(32)).rstrip(b"=").decode())
    sync_api.expect(page.locator("#notice")).to_contain_text("This link doesn't work any more", timeout=10_000)
    sync_api.expect(page.locator("#status")).to_have_text("Not connected")
    assert not [r for r in link.commands() if r["type"] == "connected"]
    opened(page, server, "#k=short")
    sync_api.expect(page.locator("#notice")).to_contain_text("needs Tomo's whole link")


def test_another_device_takes_over_and_use_here_takes_it_back(served, page):
    link, server = served
    opened(page, server)
    connected(page)
    other = WebClient(server.port, KEY)
    other.next("hello")
    sync_api.expect(page.locator("#notice")).to_contain_text("open on another device now")
    page.get_by_role("button", name="Use here").click()
    connected(page)
    assert other.next("bye")["reason"] == "elsewhere"
    sync_api.expect(page.locator("#notice")).to_be_hidden()
    other.close()


def test_a_new_link_closes_the_old_one_in_the_browser(served, page):
    link, server = served
    opened(page, server)
    connected(page)
    server.rekey(bytes(range(1, 33)))
    sync_api.expect(page.locator("#notice")).to_contain_text("closed or made anew")
    sync_api.expect(page.locator("#text")).to_be_disabled()


def test_a_dropped_connection_is_made_again(served, page):
    link, server = served
    opened(page, server)
    connected(page)
    requests(link, "connected")
    link.phone.sock.close()  # as when the phone's network changes: no goodbye
    requests(link, "disconnected")
    requests(link, "connected", timeout=10)  # the page, again by itself
    connected(page)
    sync_api.expect(page.locator("#notice")).to_be_hidden()


def test_tomo_closing_the_link_is_said_plainly(served, page):
    link, server = served
    opened(page, server)
    connected(page)
    server.close()  # /link off, or Tomo closing (the address goes with it)
    sync_api.expect(page.locator("#notice")).to_contain_text("closed or made anew")
    sync_api.expect(page.locator("#status")).to_have_text("Not connected")


def test_a_new_browser_waits_to_be_let_in_and_is_known_after(asking, page):
    link, server, devices = asking
    opened(page, server)
    sync_api.expect(page.locator("#status")).to_have_text("Waiting to be let in…", timeout=10_000)
    sync_api.expect(page.locator("#stage-note")).to_contain_text("choose Allow there")
    sync_api.expect(page.locator("#text")).to_be_disabled()
    (request,) = wait_for_request(devices)
    assert request.device.kind == "browser" and request.device.name.startswith("Chrome on ")
    kept = page.evaluate("localStorage.getItem('tomo-device')")  # its ID, kept for this address
    assert len(kept) == 43 and request.device.key == hashlib.sha256(kept.encode()).hexdigest()
    devices.answer(request, True, remember=True)
    connected(page)
    page.reload()  # the same browser at the same address: let in without asking
    connected(page)
    assert devices.waiting() == []
    got = requests(link, "connected", count=2)
    assert [r["name"] for r in got if r["type"] == "connected"] == [request.device.name] * 2


def test_a_browser_turned_away_or_not_answered_can_ask_again(asking, page, monkeypatch):
    _link, server, devices = asking
    opened(page, server)
    devices.answer(wait_for_request(devices)[0], False, remember=False)
    sync_api.expect(page.locator("#notice")).to_contain_text("didn't let this browser in", timeout=10_000)
    sync_api.expect(page.locator("#status")).to_have_text("Not connected")
    page.wait_for_timeout(2500)
    assert devices.waiting() == []  # it doesn't ask again by itself
    monkeypatch.setattr(remote, "ASK_SECS", 1.0)
    page.get_by_role("button", name="Ask again").click()
    wait_for_request(devices)  # asked again: turned away just that once
    sync_api.expect(page.locator("#notice")).to_contain_text("No one answered on the computer", timeout=10_000)
    monkeypatch.setattr(remote, "ASK_SECS", 120.0)
    page.get_by_role("button", name="Ask again").click()
    devices.answer(wait_for_request(devices)[0], True, remember=False)
    connected(page)
    sync_api.expect(page.locator("#notice")).to_be_hidden()
