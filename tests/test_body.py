"""The body's parts that need no window: the model, the rig and the mirror,
the lock screen's geometry, the chat's state machine, control, the session —
and the box asking to let a device in, drawn without one where OpenGL can."""

import math
import time
from pathlib import Path

import numpy as np
import pytest
from bodies import Body

from tomo import events
from tomo.body import vrm
from tomo.body.animation import Animator, Bone, Rig, animate_face, mirror_pose, pose_body, target_pose
from tomo.body.chat import (DOCK_GAP, LINE_END_W, ChatState, Phase, Placed, Selection, caret_at, centre_glyph, char_at,
                            chat_text, dock_fraction, dock_x, highlight, hit, panel_rect, paragraph_at, selected_text,
                            word_at, wrap)
from tomo.body.control import HANDS_UP, Control
from tomo.body.mathx import IDENTITY, Vec2, qmul, qrot, rz
from tomo.body.movement import Locomotion, Stance, body_size, rotate
from tomo.body.skeleton import Skeleton
from tomo.body.window import Desktop, DisplayServer, detect_desktop, detect_server
from tomo.body.workout import Workout, hip_drop, mirrored
from tomo.events import ChatLine, Role
from tomo.health import (JOINT_COUNT, LEFT_ANKLE, LEFT_ELBOW, LEFT_HIP, LEFT_KNEE, LEFT_SHOULDER, LEFT_WRIST,
                         RIGHT_ANKLE, RIGHT_ELBOW, RIGHT_HIP, RIGHT_KNEE, RIGHT_SHOULDER, RIGHT_WRIST, Joint)

CHARACTERS = Path(__file__).resolve().parent.parent / "assets" / "characters"


def points(*items) -> list[Joint]:
    """A pose with only these joints seen: (index, (x, y, z))."""
    pose = [Joint(0.0, 0.0, 0.0, 0.0)] * JOINT_COUNT
    for i, (x, y, z) in items:
        pose[i] = Joint(x, y, z, 1.0)
    return pose


# ---- the model ----------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["female model.vrm", "Kiyotaka Ayanokōji.vrm"])
def model(request):
    path = CHARACTERS / request.param
    if not path.is_file():
        pytest.skip("the bundled characters aren't there")
    return vrm.load(path)


def test_a_vrm_loads_whole(model):
    assert model.version == "1.0"
    assert len(model.skins) == 3 and all(len(s.joints) == len(s.inverse_bind) for s in model.skins)
    for mesh in model.meshes:
        for p in mesh.primitives:
            v = p.vertices
            assert v.positions.shape == v.normals.shape and v.uvs.shape == (len(v.positions), 2)
            assert p.indices.max() < len(v.positions)
            assert np.allclose(v.weights.sum(axis=1), 1.0, atol=1e-4)
    face = next(m for m in model.meshes if m.primitives[0].vertices.targets)
    assert len(face.primitives[0].vertices.targets) == 57
    assert all(p.vertices is face.primitives[0].vertices for p in face.primitives), "one vertex set, shared"
    assert {"hips", "head", "leftUpperArm", "rightLowerLeg"} <= set(model.humanoid)
    assert {"blink", "aa", "oh", "happy"} <= set(model.expressions)


def test_at_rest_the_skin_is_where_the_mesh_is(model):
    sk = Skeleton(model)
    for i in range(len(model.skins)):
        # Bind pose = rest pose: every joint matrix is the identity (to the
        # exporter's rounding — a few thousandths).
        assert np.allclose(sk.skin(i), np.eye(4), atol=5e-3)


def test_the_body_is_measured_without_the_arms(model):
    sk = Skeleton(model)
    lo, hi = sk.bounds()
    height = hi[1] - lo[1]
    assert 1.4 < height < 2.1, "a person, in metres"
    assert abs(lo[1]) < 0.05, "standing on the origin"
    assert hi[0] - lo[0] <= 0.4 * height + 1e-6, "the T-pose arms are left out"


def test_the_rig_turns_bones_in_model_axes(model):
    sk = Skeleton(model)
    rig = Rig.build(model, sk)
    assert Bone.LEFT_UPPER_ARM in rig.bones and Bone.HIPS in rig.bones
    arm = rig.bones[Bone.LEFT_UPPER_ARM].node
    elbow = model.humanoid["leftLowerArm"]
    sk.update()
    start = sk.world[elbow][:3, 3] - sk.world[arm][:3, 3]
    # The T-pose arm points out to her left (+X), level.
    assert start[0] > 0.1 and abs(start[1]) < 0.05
    # Lowering it 72° (rz(-72)), as she stands at rest.
    rig.apply({Bone.LEFT_UPPER_ARM: qmul(IDENTITY, (0.0, 0.0, math.sin(math.radians(-36)),
                                                    math.cos(math.radians(-36))))}, 1e9, 1.0, sk)
    sk.update()
    end = sk.world[elbow][:3, 3] - sk.world[arm][:3, 3]
    angle = math.degrees(math.atan2(end[1], end[0]))
    assert -76 < angle < -68, f"the arm hangs at {angle:.1f}°"


def test_the_face_blinks_and_talks(model):
    sk = Skeleton(model)
    rig = Rig.build(model, sk)
    animator, loco = Animator(speaking=True), Locomotion(seed=1)
    loco.stance = Stance.STANDING
    blink_mesh, blink_index, _ = rig.expressions["blink"][0]
    seen_blink = seen_mouth = 0.0
    for _ in range(400):
        pose_body(1 / 60, rig, animator, loco, 0.0, IDENTITY, 320.0, sk, None)
        animate_face(1 / 60, rig, animator, loco, sk)
        seen_blink = max(seen_blink, sk.morph[blink_mesh][blink_index])
        aa_mesh, aa_index, _ = rig.expressions["aa"][0]
        seen_mouth = max(seen_mouth, sk.morph[aa_mesh][aa_index])
    # (A 0.15 s blink sampled at 60 fps peaks a little under 1.)
    assert seen_blink > 0.85 and seen_mouth > 0.5
    animator.speaking = False
    for _ in range(30):
        animate_face(1 / 60, rig, animator, loco, sk)
    assert sk.morph[aa_mesh][aa_index] == 0.0, "the mouth closes when the voice stops"


def test_a_wave_raises_the_right_arm():
    animator, loco = Animator(), Locomotion(seed=1)
    loco.stance = Stance.STANDING
    animator.cue(events.Animate("wave"))
    animator.gesture_elapsed = 1.2  # the middle of the wave
    pose = target_pose(animator, loco, 0.0, IDENTITY, False, 0.0)
    arm = qrot(pose[Bone.RIGHT_UPPER_ARM], (-1.0, 0.0, 0.0))  # her right arm points −X in the T-pose
    assert arm[1] > 0.5, f"raised: {arm}"
    rest = qrot(target_pose(Animator(), loco, 0.0, IDENTITY, False, 0.0)[Bone.RIGHT_UPPER_ARM], (-1.0, 0.0, 0.0))
    assert rest[1] < -0.8, "at rest it hangs down"


# ---- the mirror -------------------------------------------------------------------------------


def person(up, left):
    """A person in the camera's coordinates (x right, y down, z away): the
    direction their head is from their hips, and their own left."""
    up, left = np.array(up, float), np.array(left, float)
    return points((LEFT_SHOULDER, up * 0.5 + left * 0.18), (RIGHT_SHOULDER, up * 0.5 - left * 0.18),
                  (LEFT_HIP, left * 0.1), (RIGHT_HIP, -left * 0.1),
                  (LEFT_KNEE, left * 0.1 - up * 0.45), (RIGHT_KNEE, -left * 0.1 - up * 0.45),
                  (LEFT_ANKLE, left * 0.1 - up * 0.9), (RIGHT_ANKLE, -left * 0.1 - up * 0.9))


def belly(user):
    """Where Tomo's belly faces, mirroring ``user``."""
    return qrot(mirror_pose(user, {})[Bone.HIPS], (0.0, 0.0, 1.0))


def test_she_faces_the_way_a_mirror_image_would():
    # Real up is −y in the camera's coordinates. Standing, facing the camera
    # (their left on the image's right): she faces the user.
    assert belly(person((0, -1, 0), (1, 0, 0)))[2] > 0.9
    # A push-up plank, side-on, face down: she's face down too.
    assert belly(person((1, 0, 0), (0, 0, 1)))[1] < -0.9
    # A sit-up, lying on the back: so is she.
    assert belly(person((1, 0, 0), (0, 0, -1)))[1] > 0.9


def test_her_left_arm_follows_the_users_right():
    # Facing the camera, the user raises their right arm straight up.
    user = person((0, -1, 0), (1, 0, 0))
    s = user[RIGHT_SHOULDER]
    user[RIGHT_ELBOW] = Joint(s.x, s.y - 0.3, s.z, 1.0)
    user[RIGHT_WRIST] = Joint(s.x, s.y - 0.58, s.z, 1.0)
    pose = mirror_pose(user, {})
    raised = qrot(qmul(pose[Bone.HIPS], pose[Bone.LEFT_UPPER_ARM]), (1.0, 0.0, 0.0))
    assert raised[1] > 0.9, f"her left arm points up: {raised}"
    assert Bone.RIGHT_UPPER_ARM not in pose, "the user's unseen left arm stays as it was"


def test_the_mirror_image_swaps_sides_and_keeps_up_up():
    # The user's right hand, raised, to the image's left (x < 0).
    p = points((RIGHT_WRIST, (-0.5, -0.6, -0.1)))
    m = mirrored(p, RIGHT_WRIST)
    assert m[0] > 0.0, "on Tomo's left, the mirror side"
    assert m[1] > 0.0, "up stays up"
    assert m[2] > 0.0, "toward the camera is toward the viewer"
    assert mirrored(p, LEFT_WRIST) is None, "unseen joints are left out"


def legs(hip_y, knee, ankle):
    return points((LEFT_HIP, (0.1, hip_y, 0.0)), (RIGHT_HIP, (-0.1, hip_y, 0.0)),
                  (LEFT_KNEE, (0.1 + knee[0], knee[1], 0.0)), (RIGHT_KNEE, (-0.1 + knee[0], knee[1], 0.0)),
                  (LEFT_ANKLE, (0.1 + ankle[0], ankle[1], 0.0)), (RIGHT_ANKLE, (-0.1 + ankle[0], ankle[1], 0.0)))


def test_hips_drop_in_a_squat():
    assert hip_drop(legs(0.0, (0.0, 0.45), (0.0, 0.9))) < 0.05
    assert 0.4 < hip_drop(legs(0.0, (0.4, 0.2), (0.1, 0.45))) < 0.7


def test_a_push_up_moves_the_body_not_the_hands():
    # Side-on plank, hips at the origin, legs out level; the hands on the
    # floor ``reach`` below the hips (the arms' length, less as they bend).
    def plank(reach):
        return points((LEFT_HIP, (0.0, 0.0, 0.1)), (RIGHT_HIP, (0.0, 0.0, -0.1)),
                      (LEFT_KNEE, (-0.45, 0.03, 0.1)), (RIGHT_KNEE, (-0.45, 0.03, -0.1)),
                      (LEFT_ANKLE, (-0.9, 0.06, 0.1)), (RIGHT_ANKLE, (-0.9, 0.06, -0.1)),
                      (LEFT_WRIST, (0.5, reach, 0.2)), (RIGHT_WRIST, (0.5, reach, -0.2)))

    up, down = hip_drop(plank(0.55)), hip_drop(plank(0.2))
    assert 0.3 < up < 0.5, up
    assert down > up + 0.3, f"the body comes down: {up} → {down}"


def test_the_mirror_follows_a_real_squat():
    # From the health tests' synthetic body: standing, then a deep squat.
    user = Body(knees=80.0, hips=90.0).pose()
    pose = mirror_pose(user, {})
    thigh = qrot(qmul(pose[Bone.HIPS], pose[Bone.LEFT_UPPER_LEG]), (0.0, -1.0, 0.0))
    assert abs(thigh[1]) < 0.5, f"the thighs come up toward level: {thigh}"


def test_the_lock_follows_the_brain():
    w = Workout()
    assert w.receive(events.HealthLock(True)) and w.locked
    assert not w.receive(events.HealthLock(True)), "no change, nothing to do"
    w.receive(events.Pose([Joint(0, 0, 0, 1)]))
    assert w.pose is not None
    assert w.receive(events.HealthLock(False)) and w.pose is None and w.progress is None


# ---- the chat ------------------------------------------------------------------------------------


def settled(x=300.0, width=1920.0):
    loco = Locomotion(seed=5)
    loco.placed, loco.stance = True, Stance.STANDING
    loco.com = Vec2(x, 1080.0 - 0.55 * 320.0)
    loco.arena = Vec2(width, 1080.0)
    return loco


def test_a_click_walks_her_over_then_the_chat_grows_out_of_her():
    chat, loco = ChatState(), settled()
    chat.character_clicked(loco)
    assert chat.phase == Phase.SLIDING and loco.held and loco.target == dock_fraction(loco)
    for _ in range(600):
        loco.step(1 / 60, Vec2(1920, 1080), body_size(320))
        chat.advance(1 / 60, loco)
    assert chat.phase == Phase.OPEN and chat.liquid_t == 1.0
    # She stops beside the window, never under it: her body ends DOCK_GAP
    # before the panel begins.
    feet = loco.feet(320).x
    assert abs(feet - dock_x(1920, body_size(320).x)) < 1.0
    assert abs(feet + body_size(320).x + DOCK_GAP - panel_rect(1920, 1080)[0]) < 1.0
    # Clicking away closes it; she's free to wander again.
    chat.dismiss(False, (100.0, 100.0), (1600, 700, 1700, 1080), 1920, 1080)
    assert chat.phase == Phase.CLOSING
    for _ in range(60):
        chat.advance(1 / 60, loco)
    assert chat.phase == Phase.CLOSED and not loco.held


@pytest.mark.parametrize("width", [1920.0, 1366.0, 1280.0, 1024.0])
def test_the_dock_is_clear_of_the_window_on_any_screen(width):
    half = body_size(320).x
    x = dock_x(width, half)
    assert x - half >= 0.0, "on screen"
    assert x + half + DOCK_GAP <= panel_rect(width, 720.0)[0] + 1e-6, "left of the window, with a gap"


def test_while_the_chat_is_out_she_isnt_sent_under_it():
    loco = settled()
    chat = ChatState()
    assert chat.keep_clear(0.95, loco) == 0.95, "closed: anywhere"
    chat.phase = Phase.OPEN
    assert chat.keep_clear(0.95, loco) == dock_fraction(loco), "out: no further right than the dock"
    assert chat.keep_clear(0.2, loco) == 0.2, "to the left is fine"


def test_icons_are_placed_by_their_drawn_bounds():
    # A 28 px button at (100, 10); glyphs given by their drawn bounds
    # relative to where the text is drawn.
    box = (100.0, 10.0, 128.0, 38.0)
    for glyph in [(1.0, 4.0, 15.0, 18.0), (0.0, 2.0, 18.0, 16.0), (2.0, 3.0, 17.0, 17.0), (-1.0, 5.0, 12.0, 15.0)]:
        x, y = centre_glyph(box, glyph)
        assert x == int(x) and y == int(y), "whole pixels"
        drawn = (x + glyph[0], y + glyph[1], x + glyph[2], y + glyph[3])
        off_x = (drawn[0] + drawn[2]) / 2 - (box[0] + box[2]) / 2
        off_y = (drawn[1] + drawn[3]) / 2 - (box[1] + box[3]) / 2
        # Exactly in the middle — or half a pixel off where an odd-sized
        # glyph can't be, in an even-sized box.
        assert abs(off_x) <= 0.5 and abs(off_y) <= 0.5, glyph
        assert off_x == 0.0 or (glyph[2] - glyph[0]) % 2 == 1
        assert off_y == 0.0 or (glyph[3] - glyph[1]) % 2 == 1


def test_clicks_on_the_panel_or_her_dont_close_it():
    chat = ChatState(phase=Phase.OPEN, liquid_t=1.0)
    x0, y0, x1, y1 = panel_rect(1920, 1080)
    chat.dismiss(False, ((x0 + x1) / 2, (y0 + y1) / 2), None, 1920, 1080)
    chat.dismiss(False, (1650.0, 900.0), (1600, 700, 1700, 1080), 1920, 1080)
    assert chat.phase == Phase.OPEN
    chat.dismiss(True, None, None, 1920, 1080)
    assert chat.phase == Phase.CLOSING, "Escape closes it"


def test_hey_tomo_hops_and_opens_the_chat():
    chat, loco = ChatState(), settled()
    chat.receive(events.Listening(True), loco)
    assert loco.stance == Stance.FLYING, "a hop"
    assert chat.phase == Phase.SLIDING and chat.listening


def test_the_transcript_keeps_the_last_lines():
    chat = ChatState()
    for i in range(450):
        chat.receive(events.Chat(ChatLine(Role.USER, f"line {i}")), None)
    assert len(chat.transcript) == 400 and chat.transcript[-1].text == "line 449"


def test_another_chat_replaces_the_transcript_and_the_history_follows():
    from tomo.events import ChatInfo

    chat = ChatState()
    chat.receive(events.Chat(ChatLine(Role.USER, "old words")), None)
    chat.selection.select((0, 0), (0, 3))
    chat.receive(events.Transcript(()), None)
    assert chat.transcript == [] and chat.selection.span() is None, "a new chat: empty"
    lines = tuple(ChatLine(Role.USER, f"line {i}") for i in range(450))
    chat.receive(events.Transcript(lines), None)
    assert len(chat.transcript) == 400 and chat.transcript[-1].text == "line 449" and chat.scroll_to_end
    info = ChatInfo("a", "Open Chrome", 1, 2, 3)
    chat.receive(events.ChatList((info,), "a"), None)
    assert chat.chats == [info] and chat.current_chat == "a"


def test_escape_is_for_the_list_of_chats_while_it_is_out():
    chat = ChatState(phase=Phase.OPEN, liquid_t=1.0, history_open=True)
    chat.dismiss(True, None, None, 1920.0, 1080.0)
    assert chat.phase == Phase.OPEN
    chat.history_open = False
    chat.dismiss(True, None, None, 1920.0, 1080.0)
    assert chat.phase == Phase.CLOSING


def test_a_chat_says_when_it_was_used_in_few_words():
    from tomo.body.chat import fit, when_said

    now = time.mktime((2026, 10, 21, 15, 30, 0, 0, 0, -1))
    assert when_said(int(time.mktime((2026, 10, 21, 9, 5, 0, 0, 0, -1)) * 1000), now) == "09:05"
    assert when_said(int(time.mktime((2026, 10, 20, 23, 0, 0, 0, 0, -1)) * 1000), now) == "Yesterday"
    assert when_said(int(time.mktime((2026, 9, 3, 12, 0, 0, 0, 0, -1)) * 1000), now) == "3 Sep"
    assert when_said(int(time.mktime((2025, 12, 31, 12, 0, 0, 0, 0, -1)) * 1000), now) == "31 Dec 2025"
    assert fit("Open Chrome and tell me", 12.0, len) == "Open Chrome…"
    assert fit("short", 12.0, len) == "short"


def mono(_):
    return 1.0  # every character one unit wide


def texts(text, rows):
    return [text[row.start:row.end] for row in rows]


def test_words_wrap_at_spaces_and_inside_a_word_only_when_they_must():
    rows = wrap("the quick brown fox", 10.0, mono)
    assert texts("the quick brown fox", rows) == ["the quick ", "brown fox"]
    assert rows[0].edges == tuple(float(x) for x in range(11))
    assert rows[0].width == 9.0, "a space at the end isn't seen"
    assert texts("abcdefghijklmnopqrstuvwxy", wrap("abcdefghijklmnopqrstuvwxy", 10.0, mono)) == [
        "abcdefghij", "klmnopqrst", "uvwxy"]
    text = "one\n\ntwo three four"
    assert texts(text, wrap(text, 9.0, mono)) == ["one", "", "two three ", "four"]


def test_the_pointer_finds_the_nearest_place_in_the_words():
    rows = wrap("the quick brown fox", 10.0, mono)
    assert (caret_at(rows[0], 2.4), caret_at(rows[0], 2.6)) == (2, 3)
    assert (caret_at(rows[0], -5.0), caret_at(rows[0], 99.0)) == (0, 10)
    assert (char_at(rows[0], 2.6), char_at(rows[0], -1.0), char_at(rows[0], 99.0)) == (2, 0, 9)
    placed = [Placed(0, 100.0, 50.0, rows), Placed(2, 120.0, 100.0, wrap("hi", 10.0, mono))]
    assert hit(placed, 103.4, 52.0, 16.0) == ((0, 3), 3)
    assert hit(placed, 102.6, 70.0, 16.0) == ((0, 13), 12), "the second row"
    assert hit(placed, 121.0, 95.0, 16.0)[0] == (2, 1), "between messages: the nearer one"
    assert hit(placed, 0.0, 0.0, 16.0) == ((0, 0), 0), "above it all: the start"
    assert hit(placed, 0.0, 999.0, 16.0) == ((2, 2), 1), "below: the end"
    assert hit([], 0.0, 0.0, 16.0) is None


def test_a_selection_runs_across_messages_and_copies_their_words():
    pasted = events.Attachment("x.png", "", "")
    transcript = [ChatLine(Role.USER, "Open Chrome"), ChatLine(Role.USER, "", attachments=(pasted,)),
                  ChatLine(Role.ASSISTANT, "Done.\nIt's open.")]
    s = Selection()
    s.place((0, 5))
    assert s.span() is None, "a click selects nothing"
    s.drag_to((2, 4))
    assert selected_text(transcript, *s.span()) == "Chrome\n\nDone"
    assert [s.within(i, len(line.text)) for i, line in enumerate(transcript)] == [
        (5, 11, True), (0, 0, True), (0, 4, False)]
    s.drag_to((0, 2))
    assert selected_text(transcript, *s.span()) == "en ", "back past where it began"
    # The highlight: on its row, and a little past a row's end where it runs on.
    done, its_open = wrap("Done.\nIt's open.", 100.0, mono)
    assert highlight(done, 0, 4, False, 16) == (0.0, 4.0)
    assert highlight(done, 2, 10, False, 16) == (2.0, 5.0 + LINE_END_W)
    assert highlight(its_open, 2, 10, False, 16) == (0.0, 4.0)
    assert highlight(its_open, 0, 3, False, 16) is None
    assert highlight(its_open, 6, 16, True, 16) == (0.0, 10.0 + LINE_END_W), "on into the next message"


def test_double_and_triple_clicks_take_a_word_and_a_paragraph():
    text = "Don't open Томо's\nsecond, line"
    assert text[slice(*word_at(text, 2))] == "Don't"
    assert text[slice(*word_at(text, 12))] == "Томо's"
    assert text[slice(*word_at(text, 24))] == ","
    assert paragraph_at(text, 12) == (0, 17) and paragraph_at(text, 20) == (18, len(text))
    assert word_at("", 0) == (0, 0) == paragraph_at("", 0)
    s = Selection()
    s.select((1, 4), (1, 8))  # a double-clicked word: dragging keeps it whole
    s.drag_to((1, 12))
    assert s.span() == ((1, 4), (1, 12))
    s.drag_to((1, 1))
    assert s.span() == ((1, 1), (1, 8))
    s.drag_to((1, 6))
    assert s.span() == ((1, 4), (1, 8))


def test_a_selection_stays_on_its_words_as_old_lines_go():
    chat = ChatState()
    for i in range(400):
        chat.receive(events.Chat(ChatLine(Role.USER, f"line {i}")), None)
    chat.selection.select((200, 0), (201, 4))
    for i in range(3):
        chat.receive(events.Chat(ChatLine(Role.ASSISTANT, f"new {i}")), None)
    assert selected_text(chat.transcript, *chat.selection.span()) == "line 200\n\nline"
    chat.selection.select((1, 0), (1, 3))
    chat.receive(events.Chat(ChatLine(Role.USER, "one more")), None)
    chat.receive(events.Chat(ChatLine(Role.USER, "and another")), None)
    assert chat.selection.span() is None, "its words have gone"


def test_copying_says_so_and_the_whole_chat_says_who_said_what(monkeypatch):
    from tomo.body import chat as chat_module

    copied = []
    monkeypatch.setattr(chat_module.imgui, "set_clipboard_text", copied.append)
    chat = ChatState()
    chat.copy("hello")
    assert copied == ["hello"] and chat.notice == "Copied"
    button = ChatState()
    button.copy("from a message's button", 3)
    assert button.copied_line == 3 and button.notice == "", "a tick on the button instead"
    cat = events.Attachment("x.jpg", "C:/pictures/cat.jpg", "")
    chat.transcript = [ChatLine(Role.USER, "What's this?", attachments=(cat,)),
                       ChatLine(Role.ASSISTANT, "A cat.\nA fluffy one."), ChatLine(Role.SYSTEM, "Couldn't attach x"),
                       ChatLine(Role.USER, "", attachments=(events.Attachment("y.png", "", ""),))]
    assert chat_text(chat.transcript) == ("You: [picture: cat.jpg]\nWhat's this?\n\nTomo: A cat.\nA fluffy one.\n\n"
                                          "Note: Couldn't attach x\n\nYou: [picture: pasted]")
    chat.select_all()
    assert chat.selection.span() == ((0, 0), (2, 17)), "from the first words to the last"


def pictures_in(folder, *names):
    from PIL import Image

    paths = []
    for name in names:
        path = folder / name
        if path.suffix.lower() in (".png", ".jpg"):
            Image.new("RGB", (8, 8), (1, 2, 3)).save(path)
        else:
            path.write_text("not a picture")
        paths.append(path)
    return paths


def test_pictures_wait_for_the_next_message_up_to_four(tmp_path):
    chat = ChatState()
    a, b, c, d, e, notes = pictures_in(tmp_path, "a.png", "b.jpg", "c.png", "d.png", "e.png", "notes.txt")
    assert chat.add_images([a, notes, tmp_path / "gone.png"]) == 1
    assert chat.notice == "Only pictures can be sent"
    assert chat.add_images([a, b, c, d, e]) == 3, "one was there already, and four is the most"
    assert chat.attachments == [a, b, c, d] and chat.notice == "Up to 4 pictures per message"
    sent = []
    chat.input = "  what are these?  "
    assert chat.send_message(sent.append)
    assert sent == [events.UserMessage("what are these?", (a, b, c, d))]
    assert chat.attachments == [] and chat.input == ""
    assert not chat.send_message(sent.append), "nothing to send"
    chat.add_images([e])
    assert chat.send_message(sent.append) and sent[-1] == events.UserMessage("", (e,)), "a picture alone goes too"


def test_a_pasted_picture_or_copied_files_are_attached(tmp_path, monkeypatch):
    from PIL import Image

    from tomo import attachments
    from tomo.body.chat import paste_images

    monkeypatch.setattr(attachments.tempfile, "gettempdir", lambda: str(tmp_path))
    got = []
    paste_images(got.append, lambda: Image.new("RGB", (30, 20), (0, 0, 255)))  # a screenshot
    [[pasted]] = got
    assert attachments.was_pasted(pasted) and Image.open(pasted).size == (30, 20)
    a, notes = pictures_in(tmp_path, "a.png", "notes.txt")
    paste_images(got.append, lambda: [str(a), str(notes)])  # files copied in the file manager
    assert got[-1] == [a]
    paste_images(got.append, lambda: None)  # text on the clipboard: nothing to attach

    def no_clipboard_tool():
        raise NotImplementedError("wl-paste or xclip is required")

    paste_images(got.append, no_clipboard_tool)
    assert len(got) == 2
    chat = ChatState()
    chat.picked.put([a])  # as the file dialog's thread hands them over
    chat.take_picked()
    assert chat.attachments == [a]


# ---- control -------------------------------------------------------------------------------------


def test_she_reaches_for_the_cursor_hangs_from_it_and_lets_go():
    control, loco, arena = Control(), settled(300.0), Vec2(1920, 1080)
    loco.step(1 / 60, arena, body_size(320))
    control.receive(events.Carry("reach"), loco)
    assert loco.held and control.hands(loco) is None, "her arms go up first"
    control.update(loco, Vec2(), 0.5)
    hands = control.hands(loco)
    assert hands == loco.com + Vec2(0.0, -HANDS_UP * 320.0)
    # The cursor came into her hands; now it flies up and right, and she hangs from it.
    control.receive(events.Carry("hold"), loco)
    for i in range(1, 61):
        cursor = hands.lerp(Vec2(1500.0, 200.0), i / 60)
        control.update(loco, cursor, 1 / 60)
        loco.step(1 / 60, arena, body_size(320))
    assert loco.carried() and loco.com.y > cursor.y and abs(loco.com.x - cursor.x) < 200.0
    control.receive(events.Carry("drop"), loco)
    assert loco.stance == Stance.FLYING and not loco.held and not control.carrying, "she drops"
    for _ in range(300):
        loco.step(1 / 60, arena, body_size(320))
    assert loco.grounded()


def test_the_panic_key_releases_control():
    sent = []
    control, loco = Control(active=True, carrying="hold"), settled()
    loco.held = True
    loco.drag_to(loco.com, 1 / 60)
    control.panic(loco, sent.append)
    assert not control.active and not control.carrying and not loco.held and not loco.carried()
    assert isinstance(sent[0], events.PanicStop)


def test_she_raises_both_arms_for_the_cursor():
    loco = settled()
    up = target_pose(Animator(holding=True), loco, 0.0, IDENTITY, False, 0.0)
    down = target_pose(Animator(), loco, 0.0, IDENTITY, False, 0.0)
    for bone, angle in ((Bone.LEFT_UPPER_ARM, 70.0), (Bone.RIGHT_UPPER_ARM, -70.0)):
        assert np.allclose(up[bone], rz(angle)) and not np.allclose(down[bone], rz(angle))


def test_hidden_she_lies_at_the_right_edge_and_peeks_further_under_the_pointer():
    from tomo.body.app import PEEK_HEAD, PEEK_MORE, PEEK_Y, Corner

    corner, loco, arena = Corner(wanted=True), settled(300.0), Vec2(1920, 1080)
    standing = loco.feet(320)
    assert corner.pose(standing, 0.0, arena, 320) == (standing, 0.0), "out: where she stands"
    for _ in range(300):  # she walks toward the edge — still upright
        corner.update(1 / 60, loco, out=False)
        loco.step(1 / 60, arena, body_size(320))
    assert corner.depth == 0.0 and loco.target is not None and loco.feet(320).x > 600
    for _ in range(600):
        busy = corner.update(1 / 60, loco, out=False)
        loco.step(1 / 60, arena, body_size(320))
    standing = loco.feet(320)
    assert abs(standing.x - (1920 - body_size(320).x)) < 3.0, "at the right edge, and only there…"
    feet, angle = corner.pose(standing, 0.0, arena, 320)
    assert corner.depth == 1.0 and loco.held and not busy, "…turned into the side"
    assert angle == pytest.approx(math.pi / 2), "turned 90°, her head toward the screen"
    head = feet + rotate(Vec2(0.0, -320.0), angle)
    assert head.x == pytest.approx(1920 - PEEK_HEAD * 320) and head.y == pytest.approx(1080 * PEEK_Y), "her head shows"
    for _ in range(30):  # the pointer on her: more of her slides out
        corner.update(1 / 60, loco, out=False, hovered=True)
    feet, _ = corner.pose(standing, 0.0, arena, 320)
    assert (feet + rotate(Vec2(0.0, -320.0), angle)).x == pytest.approx(1920 - PEEK_MORE * 320)
    for _ in range(60):  # the chat opens: back she comes, and the chat has her
        corner.update(1 / 60, loco, out=True)
    assert corner.depth == 0.0 and corner.peek == 0.0 and loco.held
    corner.wanted = False  # "come out"
    corner.update(1 / 60, loco, out=False)
    corner.update(1 / 60, loco, out=False)
    assert corner.depth == 0.0 and not corner.tucked


# ---- the desktop session -------------------------------------------------------------------------


def test_the_session_type_wins_then_the_display_variables():
    assert detect_server("wayland", None, ":0") == DisplayServer.WAYLAND
    assert detect_server("x11", "wayland-0", None) == DisplayServer.X11
    assert detect_server(None, "wayland-0", None) == DisplayServer.WAYLAND
    assert detect_server(None, None, ":0") == DisplayServer.X11
    assert detect_server(None, None, None) == DisplayServer.UNKNOWN


def test_desktops_are_recognised():
    assert detect_desktop("ubuntu:GNOME") == Desktop.GNOME
    assert detect_desktop("KDE") == Desktop.KDE
    assert detect_desktop("X-Cinnamon") == Desktop.CINNAMON
    assert detect_desktop("Hyprland") == Desktop.HYPRLAND
    assert detect_desktop("i3") == Desktop.I3
    assert detect_desktop("whatever") == Desktop.OTHER


def test_the_chat_window_resizes_by_its_edges_and_corners_within_the_screen():
    from tomo.body.chat import (BOTTOM, LEFT, LEFT_ROOM, MARGIN, PANEL_H, PANEL_W, RIGHT, TOP, dragged, edges_at,
                                fit_panel)

    rect = panel_rect(1920, 1080)
    x0, y0, x1, y1 = rect
    assert edges_at(rect, x0 + 2, (y0 + y1) / 2) == LEFT
    assert edges_at(rect, (x0 + x1) / 2, y1 - 3) == BOTTOM
    assert edges_at(rect, x0 + 3, y0 + 15) == LEFT | TOP, "near a corner: both ways (its tip is rounded off)"
    assert edges_at(rect, x1 - 15, y1 - 2) == RIGHT | BOTTOM
    assert edges_at(rect, (x0 + x1) / 2, (y0 + y1) / 2) == 0 and edges_at(rect, x0 - 3, y0 + 100) == 0
    # The dragged edges move, the others stay.
    assert dragged(rect, LEFT | TOP, -300, -100, 1920, 1080) == (x0 - 300, y0 - 100, x1, y1)
    # Never smaller than the usual size…
    assert dragged(rect, LEFT, 200, 0, 1920, 1080) == rect
    assert dragged(rect, BOTTOM, 0, -500, 1920, 1080)[3] == y0 + PANEL_H
    # …nor off the screen, nor over the room she needs on the left.
    assert dragged(rect, LEFT | TOP, -5000, -5000, 1920, 1080)[:2] == (LEFT_ROOM, MARGIN), "room left for her"
    assert dragged(rect, RIGHT, 500, 0, 1920, 1080)[2] == 1920 - MARGIN
    # A size kept from a bigger screen fits a smaller one.
    big = (300.0, 30.0, 2500.0, 1400.0)
    assert fit_panel(big, 1280, 720) == (LEFT_ROOM, MARGIN, 1280 - MARGIN, 720 - MARGIN)
    small = fit_panel((1000.0, 100.0, 1100.0, 200.0), 1920, 1080)
    assert (small[2] - small[0], small[3] - small[1]) == (PANEL_W, PANEL_H)


def test_she_stands_beside_the_window_as_the_user_sized_it():
    from tomo.events import ChatSize

    chat, loco = ChatState(), settled()
    usual = chat.dock(loco)
    chat.receive(ChatSize((800.0, 100.0, 1896.0, 900.0)), None)
    assert chat.rect(1920, 1080) == (800.0, 100.0, 1896.0, 900.0)
    assert chat.dock(loco) < usual, "further left, beside the wider window"
    assert abs(chat.dock(loco) * 1920 + body_size(loco.height).x + DOCK_GAP - 800.0) < 1.0
    chat.receive(ChatSize(None), None)
    assert chat.rect(1920, 1080) == panel_rect(1920, 1080)


def test_the_chat_window_moves_anywhere_and_she_stands_beside_it():
    from tomo.body.chat import MARGIN, moved

    chat, loco = ChatState(phase=Phase.OPEN, liquid_t=1.0), settled()
    usual = panel_rect(1920, 1080)
    # Moved to the left side of the screen: the same size, kept on screen.
    chat.panel = moved(usual, -5000.0, -40.0, 1920, 1080)
    x0, y0, x1, y1 = chat.rect(1920, 1080)
    assert (x0, x1 - x0, y1 - y0) == (MARGIN, usual[2] - usual[0], usual[3] - usual[1])
    # No room on its left: she stands on its right, clear of it.
    half = body_size(loco.height).x
    assert abs(chat.dock(loco) * 1920 - (x1 + DOCK_GAP + half)) < 1.0
    # …and isn't sent under it.
    assert chat.keep_clear(0.01, loco) == chat.dock(loco), "no further left than the dock"
    assert chat.keep_clear(0.9, loco) == 0.9, "to the right is fine"
    # In the middle, with room on its left: she stands on its left again.
    chat.panel = moved(usual, -700.0, 0.0, 1920, 1080)
    assert chat.dock(loco) * 1920 < chat.rect(1920, 1080)[0]


def test_let_go_near_its_usual_place_the_window_snaps_back_into_it():
    from tomo.body.chat import MARGIN, SNAP_SECS, ease_out_back, home_rect, moved
    from tomo.events import SetChatSize

    sent = []
    chat, loco = ChatState(phase=Phase.OPEN, liquid_t=1.0), settled()
    usual = panel_rect(1920, 1080)
    # Let go far away: it stays, and that place is kept.
    chat.panel = moved(usual, -800.0, 100.0, 1920, 1080)
    chat.let_go(1920, 1080, sent.append)
    assert chat.glide is None and sent[-1] == SetChatSize(chat.rect(1920, 1080))
    # Let go near home: it springs back, a little past and settling.
    chat.panel = moved(usual, -50.0, 40.0, 1920, 1080)
    start = chat.rect(1920, 1080)
    chat.let_go(1920, 1080, sent.append)
    assert chat.glide == (start, usual) and sent[-1] == SetChatSize(usual)
    assert max(ease_out_back(t / 20) for t in range(21)) > 1.0, "a snap: just past, then back"
    seen = []
    for _ in range(int(SNAP_SECS * 60) + 2):
        chat.advance(1 / 60, loco)
        seen.append(chat.rect(1920, 1080)[0])
    assert chat.glide is None and chat.rect(1920, 1080) == usual
    assert max(seen) > usual[0], "it overshoots its place a little…"
    assert seen[-1] == usual[0], "…and settles into it"
    # A resized window goes home at its own size.
    big = (300.0, 200.0, 900.0, 900.0)
    assert home_rect(big, 1920, 1080) == (1920 - MARGIN - 600.0, 190.0, 1920 - MARGIN, 890.0)


def test_scrolling_up_from_the_bottom_stops_the_transcript_following_its_end():
    from tomo.body.chat import still_at_end

    # At the bottom; new lines make it taller: it keeps following.
    assert still_at_end(True, 500.0, 500.0, 620.0)
    # One wheel step up from the bottom: it stops at once…
    assert not still_at_end(True, 470.0, 500.0, 500.0)
    # …stays where the user put it as lines arrive…
    assert not still_at_end(False, 470.0, 470.0, 800.0)
    # …and follows again once they're back at the bottom.
    assert still_at_end(False, 799.0, 470.0, 800.0)
    # The window made taller pulls the bottom up to where it is: still following.
    assert still_at_end(True, 300.0, 500.0, 300.0)


# ---- the box asking to let a device in (asking.py) ----------------------------------------------


def test_the_box_lets_a_device_in_or_turns_it_away_as_clicked(gl, monkeypatch):
    import base64
    import os

    from imgui_bundle import imgui

    from tomo.body import asking as asking_module
    from tomo.body.asking import Asking
    from tomo.body.ui import Ui
    from tomo.devices import Device, Devices

    def device(name: str, kind: str = "app") -> Device:
        return Device.from_hello({"device_id": base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("="),
                                  "device": name, "kind": kind})

    ui = Ui(gl)
    io = imgui.get_io()
    devices = Devices()
    asking = Asking(devices)
    target = gl.simple_framebuffer((800, 600), components=4)

    def frame() -> None:
        target.use()
        ui.begin(800.0, 600.0, 1.0, 1 / 60)
        asking.draw(ui, 800.0)
        ui.end(target)

    def click(name: str) -> None:
        x0, y0, x1, y1 = asking.places[name]
        io.add_mouse_pos_event((x0 + x1) / 2, (y0 + y1) / 2)
        frame()
        io.add_mouse_button_event(0, True)
        frame()
        io.add_mouse_button_event(0, False)
        frame()

    frame()
    assert asking.rect is None, "nothing asked: no box"
    mine = devices.ask(device("Pixel 8"), "93.152.10.4")
    theirs = devices.ask(device("Chrome on Android", "browser"))
    for _ in range(3):  # a new window takes a frame or two to find its size
        frame()
    x0, y0, x1, y1 = asking.rect
    assert (x0 + x1) / 2 == 400.0 and y0 > 0 and y1 - y0 > 100, "at the top, in the middle"
    assert asking.over(400.0, y0 + 10) and not asking.over(400.0, y1 + 10)
    click("allow")
    assert not mine.done.is_set(), "just shown: a click meant for something else doesn't answer it"
    monkeypatch.setattr(asking_module, "ARM_SECS", 0.0)
    click("remember")
    click("allow")
    assert mine.done.is_set() and mine.allow is True
    assert [(c.device.name, c.allow, c.remembered) for c in devices.known()] == [("Pixel 8", True, True)]
    frame()  # the next one: a browser's box, with a note more
    click("deny")  # not ticked
    assert theirs.allow is False and devices.waiting() == []
    assert devices.choice(theirs.device) is None, "turned away just this once: it may ask again"
    frame()
    assert asking.rect is None and asking.remember == {}
