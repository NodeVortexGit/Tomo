"""A stand-in Tomo for the phone app's tests over the internet link
(android/…/EchoTomoTest.kt): Tomo's own server for it (tomo/remote.py) on
this computer, with the tests' key, in a chat that has a line already — and
an answer to whatever is said: "You said: …". It lets in every device that
asks (as whoever is at the computer would, not remembered), except one whose
name ends in "(turn away)".

    python tests/echo_tomo.py [port] [--tunnel]      (port 8765 if not given)

It prints where it is: ``echo Tomo on ws://127.0.0.1:<port>/link``; with
``--tunnel``, also through a Cloudflare quick tunnel, the way Tomo opens one
(/link on): ``echo Tomo on wss://<words>.trycloudflare.com/link`` once that
address answers from here, or ``problem: …`` while it doesn't — Cloudflare
refuses a tunnel for now, or its DNS is slow to publish the new address
(``problem: no DNS for the tunnel's address …`` once it has waited DNS_SECS
past Tomo's own REACH_SECS).

It needs only websockets and cryptography (with --tunnel, httpx too). CI's
phone app jobs run it, and the app's tests with TOMO_ECHO=<that address>.
"""

import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tomo import phone, remote
from tomo.devices import Devices
from tomo.events import Chat, ChatLine, Role

KEY = bytes(range(32))  # the tests' key (as in test_remote.py and the app's SealTest)
DNS_SECS = 300.0  # more, for an address Tomo gave out before it answered here
NO_DNS = "no DNS for the tunnel's address"  # CI's cue: Cloudflare's doing, not the app's


def answer(request: dict) -> str:
    pictures = request.get("images") or ()
    sizes = [Path(p).stat().st_size for p in pictures]
    for p in pictures:
        Path(p).unlink(missing_ok=True)
    told = f"You said: {request['text']}"
    return told + "".join(f" (and a picture of {size} bytes)" for size in sizes)


said = [""]
printing = threading.Lock()
current: list[str | None] = [None]  # the link given out last
waiting: set[str] = set()


def answering(devices: Devices) -> Devices:
    """Whoever asks is let in at once — or turned away, if its name says so."""

    def answer() -> None:
        for request in devices.waiting():
            devices.answer(request, not request.device.name.endswith("(turn away)"), False)

    devices.watch(answer)
    return devices


def say(line: str) -> None:
    """A line, unless it was the last one said."""
    with printing:
        if line and line != said[0]:
            said[0] = line
            print(line, flush=True)


def tell(state: remote.State) -> None:
    """What the tunnel says (each thing once): the tests' address once it
    answers from here, else what's in the way."""
    current[0] = state.link
    if state.link and not state.problem:
        say(f"echo Tomo on wss://{urlsplit(state.link).hostname}/link")
    elif state.link:  # given out before it answered here: Cloudflare's DNS may be slow
        say(f"problem: {state.problem}")
        if state.link not in waiting:
            waiting.add(state.link)
            threading.Thread(target=wait_for, args=(state.link,), daemon=True).start()
    elif state.problem:
        say(f"problem: {state.problem}")


def wait_for(link: str) -> None:
    """The tests' address once a link given out early answers from here —
    or, after DNS_SECS, why it doesn't."""
    address, _ = remote.parse_link(link)
    host = urlsplit(link).hostname
    deadline = time.monotonic() + DNS_SECS
    while (problem := remote.answers(address)) is not None:
        if current[0] != link:
            return  # a new link since
        if time.monotonic() > deadline:
            try:
                socket.getaddrinfo(host, 443)
            except socket.gaierror:
                say(f"problem: {NO_DNS} from here in {remote.REACH_SECS + DNS_SECS:.0f} s: {problem}")
            else:
                say(f"problem: the tunnel's address doesn't answer: {problem}")
            return
        time.sleep(5)
    if current[0] == link:
        say(f"echo Tomo on wss://{host}/link")


def main() -> None:
    args = sys.argv[1:]
    tunnel = "--tunnel" in args
    args = [a for a in args if a != "--tunnel"]
    port = int(args[0]) if args else 8765
    link = phone.Link("Tomo", listen=None).start()
    link.observe(Chat(ChatLine(Role.USER, "I have cheese", at_ms=1_775_030_400_000)))
    server = remote.Server(link, KEY, answering(Devices()), port=port)
    print(f"echo Tomo on ws://127.0.0.1:{server.port}/link", flush=True)
    reach = None
    if tunnel:
        remote.make_key = lambda: KEY  # the tunnel's server takes the tests' key too
        folder = Path(tempfile.mkdtemp(prefix="echo-tomo-"))
        reach = remote.Remote(link, folder, folder / "bin")
        answering(reach.devices)
        reach.watch(tell)
        reach.start()
    try:
        while True:
            for request in link.commands():
                print("asked:", {k: v for k, v in request.items() if k != "images"}, flush=True)
                if request["type"] == "say":
                    now = int(time.time() * 1000)
                    link.observe(Chat(ChatLine(Role.USER, request["text"], at_ms=now)))
                    link.observe(Chat(ChatLine(Role.ASSISTANT, answer(request), at_ms=now + 1)))
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if reach is not None:
            reach.stop()
        server.close()
        link.close()


if __name__ == "__main__":
    main()
