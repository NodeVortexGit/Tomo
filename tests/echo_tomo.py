"""A stand-in Tomo for the phone app's tests over the internet link
(android/…/EchoTomoTest.kt): Tomo's own server for it (tomo/remote.py) on
this computer, with the tests' key, in a chat that has a line already — and
an answer to whatever is said: "You said: …".

    python tests/echo_tomo.py [port]       (8765 if not given)

It needs only websockets and cryptography. CI's phone app job runs it, and
the app's tests with TOMO_ECHO=ws://127.0.0.1:<port>/link.
"""

import sys
import time
from pathlib import Path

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


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    link = phone.Link("Tomo", listen=None).start()
    link.observe(Chat(ChatLine(Role.USER, "I have cheese", at_ms=1_775_030_400_000)))
    server = remote.Server(link, KEY, port=port)
    print(f"echo Tomo on ws://127.0.0.1:{server.port}/link", flush=True)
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
        server.close()
        link.close()


if __name__ == "__main__":
    main()
