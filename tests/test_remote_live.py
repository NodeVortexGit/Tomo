"""The internet link through a real Cloudflare quick tunnel, as it's used:
Tomo's own copy of cloudflared, downloaded from Cloudflare's releases, opens
a trycloudflare.com address; a phone (played here in Python) and a browser
(Chromium, with Playwright) reach Tomo through it, sealed with the link's
key, and wait to be let in (the tests let them in, as whoever is at the
computer would); a new link shuts out the old one, and closing it ends
cloudflared.

Run only where trycloudflare.com can be reached, with TOMO_LIVE_TUNNEL=1 (CI's
"internet link" job does). Cloudflare limits how many quick tunnels it
gives out: if it keeps refusing (429) for OPEN_SECS, the tests skip, saying so.
Its DNS can be slow to publish a new address, too: Tomo gives the link out
anyway after its REACH_SECS, and the tests wait DNS_SECS more for it — then
skip, saying so, if the name still doesn't resolve."""

import os
import re
import socket
import time
import urllib.request

import pytest
from websockets.exceptions import WebSocketException

from tomo import phone, remote
from tomo.events import Chat, ChatLine, Role

from test_phone import requests
from test_remote import WebClient

pytestmark = pytest.mark.skipif(os.environ.get("TOMO_LIVE_TUNNEL") != "1",
                                reason="through Cloudflare: set TOMO_LIVE_TUNNEL=1 where trycloudflare.com is reached")

OPEN_SECS = 300.0  # for the tunnel to open (Remote tries again when Cloudflare refuses)
REACH_SECS = 90.0  # for its new address to answer, once it's open
DNS_SECS = 300.0  # more, for an address given out before it answered here
WAIT = 30.0  # for a message, there and back through Cloudflare


@pytest.fixture(scope="module")
def tunnel(tmp_path_factory):
    folder = tmp_path_factory.mktemp("live")
    link = phone.Link("Tomo", listen=None).start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(remote.shutil, "which", lambda name: None)  # Tomo's own copy, as on most computers
        r = remote.Remote(link, folder, folder / "bin")
        asked = []  # the devices that asked to be let in

        def let_in():
            for request in r.devices.waiting():
                asked.append(request)
                r.devices.answer(request, True, False)

        r.devices.watch(let_in)
        r.start()
        try:
            deadline = time.monotonic() + OPEN_SECS
            while not (state := r.state()).link and time.monotonic() < deadline:
                time.sleep(0.5)
            if not state.link:
                if "too many requests" in state.problem:
                    print("::warning::Cloudflare gave no quick tunnel (429): the live tests didn't run")
                    pytest.skip(f"Cloudflare gives out no quick tunnels here now: {state.problem}")
                pytest.fail(f"no tunnel in {OPEN_SECS:.0f} s: {state.problem}")
            if state.problem:  # given out before its address answered here
                waited_out(state.link)
            program = folder / "bin" / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
            assert program.is_file(), "cloudflared wasn't downloaded to Tomo's tools"
            print("the tunnel is open:", remote.parse_link(state.link)[0])
            yield link, r, asked
        finally:
            process = r.tunnel.process if r.tunnel is not None else None
            r.stop()
            link.close()
    assert process is None or process.poll() is not None, "cloudflared stayed on after the link closed"


def resolves(host: str) -> bool:
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror:
        return False
    return True


def known_to_cloudflare(host: str) -> str:
    """Whether Cloudflare's own resolver has the name: was it Cloudflare's DNS
    that was slow, or this runner's?"""
    import httpx

    try:
        answer = httpx.get("https://cloudflare-dns.com/dns-query", params={"name": host, "type": "A"},
                           headers={"Accept": "application/dns-json"}, timeout=10.0).json()
    except Exception as e:  # noqa: BLE001 - only a hint in the log
        return f"unknown ({type(e).__name__})"
    return "yes" if answer.get("Status") == 0 and answer.get("Answer") else f"no (status {answer.get('Status')})"


def waited_out(link: str) -> None:
    """A link Tomo gave out before its address answered here (after its own
    REACH_SECS): the tests go on once it does — or skip, saying so, if the
    name still doesn't resolve in DNS_SECS (Cloudflare's DNS hasn't published
    it); anything else in the way is a failure."""
    address, _ = remote.parse_link(link)
    host = address.removeprefix("https://")
    started = told = time.monotonic()
    while (problem := remote.answers(address)) is not None:
        if time.monotonic() - started > DNS_SECS:
            if not resolves(host):
                print(f"::warning::Cloudflare's DNS didn't publish the tunnel's address in "
                      f"{remote.REACH_SECS + DNS_SECS:.0f} s: the live tests didn't run")
                pytest.skip(f"the tunnel's address doesn't resolve here: {problem}")
            pytest.fail(f"the tunnel's address doesn't answer: {problem}")
        if time.monotonic() - told > 30:
            told = time.monotonic()
            print(f"not answering yet: {problem}; known to Cloudflare's resolver: {known_to_cloudflare(host)}")
        time.sleep(5)
    print(f"::warning::the tunnel's address answered here {remote.REACH_SECS + time.monotonic() - started:.0f} s "
          "after it opened: Tomo gave it out before that, saying so")


def socket_address(link: str) -> str:
    address, _ = remote.parse_link(link)
    return "wss://" + address.removeprefix("https://") + "/link"


def reached(link: str, key: bytes | None = None, hello: bool = True) -> WebClient:
    """A phone on the link through Cloudflare — tried again while the new
    address isn't known everywhere yet, or Cloudflare can't find the tunnel."""
    deadline = time.monotonic() + REACH_SECS
    while True:
        try:
            return WebClient(socket_address(link), key or remote.parse_link(link)[1], hello=hello)
        except (OSError, WebSocketException) as e:
            if time.monotonic() > deadline:
                raise
            print("not reached yet:", repr(e))
            time.sleep(3)


def watched(page) -> list[str]:
    """The page's errors, and its console's, as they come."""
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    return errors


def opened(playwright, link: str):
    """A browser with Tomo's page open at the link through Cloudflare, and
    the page's errors — launched afresh while the new address isn't known to
    it yet: Chromium asks DNS its own way, which can lag behind the system's
    that Tomo checked the address with, and it remembers a failed lookup."""
    from playwright.sync_api import Error

    deadline = time.monotonic() + REACH_SECS
    while True:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        errors = watched(page)
        try:
            page.goto(link, timeout=REACH_SECS * 1000)
            return browser, page, errors
        except Error as e:
            browser.close()
            failure = re.search(r"net::ERR_\w+", str(e))
            if failure is None or time.monotonic() > deadline:
                raise
            print("not reached yet:", failure.group(0))  # not the link: it holds the key
            time.sleep(3)


def test_a_phone_reaches_tomo_through_cloudflare(tunnel):
    link, r, asked = tunnel
    client = reached(r.state().link)
    hello = client.next("hello", WAIT)
    assert (hello["app"], hello["name"]) == ("tomo", "Tomo")
    client.next("waiting", WAIT)  # it was asked about first
    assert asked[-1].device.name == "test" and asked[-1].where  # from where, as Cloudflare saw it
    client.next("transcript", WAIT)
    assert requests(link, "connected", timeout=WAIT)[-1]["name"] == "test"
    client.send(type="say", text="Hello from far away", pictures=[])
    assert requests(link, "say", timeout=WAIT)[-1]["text"] == "Hello from far away"
    long = "Tomo says: " + "word " * 40_000  # a few pieces of the seal's CHUNK, through Cloudflare
    link.observe(Chat(ChatLine(Role.ASSISTANT, long, at_ms=1)))
    assert client.next("line", WAIT)["text"] == long
    client.send(type="ping")
    client.next("pong", WAIT)
    client.close()
    requests(link, "disconnected", timeout=WAIT)

    address, _ = remote.parse_link(r.state().link)
    asked = urllib.request.Request(address + "/", headers={"User-Agent": "Mozilla/5.0 (Tomo's tests)"})
    with urllib.request.urlopen(asked, timeout=WAIT) as page:  # the page, as Cloudflare passes it on
        assert page.status == 200 and page.read() == remote.page()
        assert "script-src 'sha256-" in page.headers["Content-Security-Policy"]


def test_a_browser_reaches_tomo_through_cloudflare(tunnel):
    sync_api = pytest.importorskip("playwright.sync_api")
    link, r, _ = tunnel
    with sync_api.sync_playwright() as p:
        browser, page, errors = opened(p, r.state().link)
        try:
            sync_api.expect(page.locator("#status")).to_contain_text("over the internet", timeout=WAIT * 1000)
            requests(link, "connected", timeout=WAIT)
            page.locator("#text").fill("Hello from a browser")
            page.locator("#text").press("Enter")
            assert requests(link, "say", timeout=WAIT)[-1]["text"] == "Hello from a browser"
            link.observe(Chat(ChatLine(Role.ASSISTANT, "Hello, browser! I hear you.", at_ms=2)))
            sync_api.expect(page.locator("#chat .bubble").last).to_have_text("Hello, browser! I hear you.",
                                                                            timeout=WAIT * 1000)
            if folder := os.environ.get("TOMO_SCREENSHOTS"):
                page.screenshot(path=os.path.join(folder, f"through-cloudflare-{os.name}.png"))
        finally:
            browser.close()
    assert errors == [], errors


def test_a_new_link_shuts_out_the_old_one_through_cloudflare(tunnel):
    link, r, _ = tunnel
    old = r.state().link
    client = reached(old)
    client.next("hello", WAIT)
    r.renew()
    assert client.next("bye", WAIT)["reason"] == "closed"
    new = r.state().link
    assert new != old and remote.parse_link(new)[0] == remote.parse_link(old)[0]  # the same address
    stale = reached(old)
    assert stale.closed_with(WAIT) == remote.WRONG_KEY  # the close code, through Cloudflare too
    fresh = reached(new)
    fresh.next("hello", WAIT)
    fresh.close()
