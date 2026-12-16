"""The box that asks whoever is at the computer to let a device in through
Tomo's internet link (remote.py, devices.py): which device — its name, Tomo's
app or a browser, where it comes from — Allow or Deny, and "Remember my
choice for this device". At the top of the screen, over everything, the chat
open or not, until it's answered — or the device goes, or no one answers in
time (devices.ASK_SECS: the device is told so). More than one waiting: one at
a time, the oldest first. Its buttons wake ARM_SECS after it shows, so a
click meant for something else (a double click on the box before) doesn't
answer it.
"""

from __future__ import annotations

import time

from imgui_bundle import imgui

from ..devices import BROWSER, Devices, Request
from .ui import flags, vec4

BOX_W = 420.0  # logical px
TOP = 64.0  # px from the top of the screen
ARM_SECS = 0.6  # a request's buttons work this long after it's shown
PADDING = imgui.ImVec2(16.0, 14.0)
ACCENT = (120, 230, 240)
DANGER = (255, 130, 120)
GREY = (150, 150, 150)


Rect = tuple[float, float, float, float]  # x0, y0, x1, y1: logical px


class Asking:
    """The requests of ``devices`` (None: no internet link here), shown and
    answered; ``rect`` is where the box is, for the mouse (None: none), and
    ``places`` where its tick and buttons are ("remember", "allow", "deny")."""

    def __init__(self, devices: Devices | None) -> None:
        self.devices = devices
        self.remember: dict[int, bool] = {}  # the box's tick, by request
        self.shown: dict[int, float] = {}  # when each was first shown (time.monotonic())
        self.rect: Rect | None = None
        self.places: dict[str, Rect] = {}

    def over(self, x: float, y: float) -> bool:
        r = self.rect
        return r is not None and r[0] <= x <= r[2] and r[1] <= y <= r[3]

    def draw(self, ui, width: float) -> None:
        """The box, if a device is waiting (in an ImGui frame)."""
        self.rect, self.places = None, {}
        waiting = self.devices.waiting() if self.devices is not None else []
        numbers = {r.number for r in waiting}
        self.remember = {n: on for n, on in self.remember.items() if n in numbers}  # not answered, nor gone
        self.shown = {n: at for n, at in self.shown.items() if n in numbers}
        if not waiting:
            return
        request = waiting[0]
        self.shown.setdefault(request.number, time.monotonic())
        imgui.set_next_window_pos(imgui.ImVec2(max(0.0, (width - BOX_W) * 0.5), TOP))
        imgui.set_next_window_size(imgui.ImVec2(min(BOX_W, width), 0.0))  # as tall as what's in it
        imgui.push_style_color(imgui.Col_.window_bg.value, vec4(20, 28, 34, 250))
        imgui.push_style_color(imgui.Col_.border.value, vec4(*ACCENT, 200))
        imgui.push_style_var(imgui.StyleVar_.window_padding.value, PADDING)
        imgui.push_style_var(imgui.StyleVar_.window_border_size.value, 1.5)
        w = imgui.WindowFlags_
        imgui.begin("tomo-asking", None, flags(w.no_decoration, w.no_move, w.no_saved_settings, w.no_nav,
                                               w.no_focus_on_appearing))
        answer = self.contents(ui, request, len(waiting) - 1)
        pos, size = imgui.get_window_pos(), imgui.get_window_size()
        self.rect = (pos.x, pos.y, pos.x + size.x, pos.y + size.y)
        imgui.end()
        imgui.pop_style_var(2)
        imgui.pop_style_color(2)
        if answer is not None and self.devices is not None:
            self.devices.answer(request, answer, self.remember.pop(request.number, False))

    def contents(self, ui, request: Request, more: int) -> bool | None:
        """What the box says, and the answer, if one was given this frame."""
        device = request.device
        imgui.push_font(ui.bold, 17.0)
        imgui.text_colored(vec4(*ACCENT), "A device wants to use Tomo")
        imgui.pop_font()
        left = round(request.left)
        countdown = f"{left // 60}:{left % 60:02d}"
        imgui.same_line(imgui.get_window_width() - PADDING.x - imgui.calc_text_size(countdown).x)
        imgui.text_colored(vec4(*GREY), countdown)
        if imgui.is_item_hovered():
            imgui.set_tooltip("No answer by then, and the device is told no one answered.")
        imgui.spacing()
        imgui.push_font(ui.bold, 0.0)
        imgui.text_wrapped(device.name)
        imgui.pop_font()
        where = f", from {request.where}" if request.where else ""
        imgui.text_colored(vec4(*GREY), f"{device.what[0].upper()}{device.what[1:]}, over the internet{where}")
        if request.lookalike:
            imgui.push_style_color(imgui.Col_.text.value, vec4(*DANGER))
            imgui.text_wrapped(f"Not the {device.name} let in before: another device with its name.")
            imgui.pop_style_color()
        imgui.spacing()
        imgui.push_style_color(imgui.Col_.frame_bg.value, vec4(44, 60, 70))  # the tick's box, plain to see
        imgui.push_style_color(imgui.Col_.frame_bg_hovered.value, vec4(56, 76, 88))
        imgui.push_style_color(imgui.Col_.frame_bg_active.value, vec4(66, 90, 104))
        _, self.remember[request.number] = imgui.checkbox("Remember my choice for this device",
                                                          self.remember.get(request.number, False))
        imgui.pop_style_color(3)
        self.place("remember")
        if device.kind == BROWSER:
            note("A browser is remembered only while Tomo's address stays the same (it's new each time the "
                 "link opens); Tomo's app, for good.")
        imgui.spacing()
        answer = None
        imgui.begin_disabled(time.monotonic() - self.shown[request.number] < ARM_SECS)
        imgui.push_style_color(imgui.Col_.button.value, vec4(*ACCENT, 230))
        imgui.push_style_color(imgui.Col_.button_hovered.value, vec4(*ACCENT))
        imgui.push_style_color(imgui.Col_.button_active.value, vec4(90, 200, 210))
        imgui.push_style_color(imgui.Col_.text.value, vec4(20, 28, 34))
        if imgui.button("Allow", imgui.ImVec2(96.0, 0.0)):
            answer = True
        self.place("allow")
        imgui.pop_style_color(4)
        imgui.same_line()
        imgui.push_style_color(imgui.Col_.text.value, vec4(*DANGER))
        if imgui.button("Deny", imgui.ImVec2(96.0, 0.0)):
            answer = False
        self.place("deny")
        imgui.pop_style_color()
        imgui.end_disabled()
        imgui.spacing()
        note("Don't know it? Deny it, then type /link new in the chat: the link it came with stops working.")
        if more:
            note(f"{more} more waiting after this one.")
        return answer

    def place(self, name: str) -> None:
        """Where the item just drawn is."""
        a, b = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self.places[name] = (a.x, a.y, b.x, b.y)


def note(words: str) -> None:
    imgui.push_style_color(imgui.Col_.text.value, vec4(*GREY))
    imgui.text_wrapped(words)
    imgui.pop_style_color()
