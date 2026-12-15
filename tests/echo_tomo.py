"""A stand-in Tomo for the phone app's tests over the internet link
(android/…/EchoTomoTest.kt): Tomo's own server for it (tomo/remote.py) on
this computer, with the tests' key, in a chat that has a line already — and
an answer to whatever is said: "You said: …".

    python tests/echo_tomo.py [port] [--tunnel]      (port 8765 if not given)

It prints where it is: ``echo Tomo on ws://127.0.0.1:<port>/link``; with
``--tunnel``, also through a Cloudflare quick tunnel, the way Tomo opens one
(/link on): ``echo Tomo on wss://<words>.trycloudflare.com/link`` once that
address answers, or ``problem: …`` while Cloudflare refuses.

It needs only websockets and cryptography (with --tunnel, httpx too). CI's
phone app jobs run it, and the app's tests with TOMO_ECHO=<that address>.
"""

import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tomo import phone, remote
from tomo.events import Chat, ChatLine, Role

KEY = bytes(range(32))  # the tests' key (as in test_remote.py and the app's SealTest)


def answer(request: dict) -> str:
    pictures = request.get("images") or ()
    sizes = [Path(p).stat().st_size for p in pictures]
    for p in pictures:
        Path(p).unlink(missing_ok=True)
    told = f"You said: {request['text']}"
    return told + "".join(f" (and a picture of {size} bytes)" for size in sizes)


said = [""]


def tell(state: remote.State) -> None:
    """What the tunnel says (each thing once), as the tests' address once it
    answers."""
    if state.link:
        line = f"echo Tomo on wss://{urlsplit(state.link).hostname}/link"
    else:
        line = f"problem: {state.problem}" if state.problem else ""
    if line and line != said[0]:
        said[0] = line
        print(line, flush=True)


def main() -> None:
    args = sys.argv[1:]
    tunnel = "--tunnel" in args
    args = [a for a in args if a != "--tunnel"]
    port = int(args[0]) if args else 8765
    link = phone.Link("Tomo", listen=None).start()
    link.observe(Chat(ChatLine(Role.USER, "I have cheese", at_ms=1_775_030_400_000)))
    server = remote.Server(link, KEY, port=port)
    print(f"echo Tomo on ws://127.0.0.1:{server.port}/link", flush=True)
    reach = None
    if tunnel:
        remote.make_key = lambda: KEY  # the tunnel's server takes the tests' key too
        folder = Path(tempfile.mkdtemp(prefix="echo-tomo-"))
        reach = remote.Remote(link, folder, folder / "bin")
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
