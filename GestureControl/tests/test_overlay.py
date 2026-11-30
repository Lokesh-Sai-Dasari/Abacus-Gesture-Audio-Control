"""Tests for the desktop overlay (desktop_overlay.py), run headless: the Scene draws into numpy
arrays, so no window is opened.  Run:  python tests\\test_overlay.py"""
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import desktop_overlay as do  # noqa: E402
import gesture_control as gc  # noqa: E402

S = do.Snapshot


def env(**kw):
    e = do.Env(scale=1.0, work=(0, 0, 1920, 1040), monitor=(0, 0, 1920, 1080), bg=0.2, accent=(0, 120, 215))
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def run(scene, snap, frames=30, pos=(960, 500), e=None, t0=0.0):
    scene.update(snap)
    out = None
    for i in range(frames):
        out = scene.frame(t0 + i / 60, pos, e or env())
    return out


def alpha(spr):
    return spr[0][..., 3].astype(np.float32) / 255


# ---- events -------------------------------------------------------------------
def test_every_action_label_is_understood():
    """Every action label Gesture Control and the eyes produce maps to an overlay effect (or is
    one of the few that only show in the HUD)."""
    src = (HERE.parent / "gesture_control.py").read_text(encoding="utf-8")
    src += (HERE.parent / "eye_control.py").read_text(encoding="utf-8")
    labels = {l for l in re.findall(r'(?:_act|self\.act)\(f?"([^"{]+)', src)
              if "%" not in l and not l.endswith(" ")}  # format strings: their filled-in forms are below
    labels |= {"Left wink: click", "Right wink: right click", "Left wink held: double click"}
    quiet = {"Tap: click"}  # forward-tap mode is classified with the middle lift
    missed = sorted(l for l in labels if do.classify(l) is None and l not in quiet
                    and not l.startswith(("Eye pointer", "Side camera", "Eye tracking", "Fist opened")))
    assert not missed, missed
    for label, kind in [("Middle lift: click", "click"), ("Fist: right click", "right"),
                        ("Pinch: minimize", "minimize"), ("Point down: scrolling down", "scroll"),
                        ("Point left: previous tab", "tab"), ("Blink: eye pointer ON", "eye_toggle"),
                        ("Dictation: Search", "dictate"), ("Alt+Tab view opened", "switcher")]:
        assert do.classify(label) == kind, (label, do.classify(label))
    return "%d labels, all mapped" % len(labels)


def test_engine_tells_the_overlay_before_acting():
    """The overlay hears about an action before it runs: a minimize must still see its window."""
    order = []
    eng = gc.Engine(dry=False)
    eng.dry = False
    eng.on_act = lambda label, t: order.append("overlay")
    eng._act("Pinch: minimize", 1.0, lambda: order.append("action"))
    assert order == ["overlay", "action"], order
    return "overlay, then action"


def test_click_ripples_then_clears():
    sc = do.Scene()
    run(sc, S(hands=("right",), engaged=True))
    sc.event("Middle lift: click", 0.5, (960, 500), env())
    out = run(sc, S(hands=("right",), engaged=True), frames=6, t0=0.5)
    kinds = sorted(e.kind for e in sc.effects)
    assert "ripple" in kinds and "sparks" in kinds, kinds
    run(sc, S(hands=("right",), engaged=True), frames=60, t0=0.6)
    assert not sc.effects, [e.kind for e in sc.effects]
    assert sc.toast == "Click", sc.toast
    return "ripple + sparks for %.1f s, toast 'Click'" % max(0.5, 0.42)


# ---- adapting to where it draws --------------------------------------------------
def test_contrast_edge_follows_the_background():
    sc = do.Scene()
    dark = sc._ink(env(bg=0.1))
    light = sc._ink(env(bg=0.95))
    assert light[1] > dark[1] and sum(light[0]) < 60, (dark, light)
    return "edge alpha %.2f on dark, %.2f on light" % (dark[1], light[1])


def test_sprite_scales_with_dpi():
    sizes = {}
    for k in (1.0, 1.5, 2.0):
        out = run(do.Scene(), S(hands=("right",), engaged=True), e=env(scale=k))
        sizes[k] = out["cursor"][0].shape[0]
    assert abs(sizes[1.5] / sizes[1.0] - 1.5) < 0.02 and abs(sizes[2.0] / sizes[1.0] - 2.0) < 0.02, sizes
    return "cursor sprite %s px" % sizes


def test_cursor_is_centred_on_the_pointer_on_any_monitor():
    for pos in ((100, 100), (-1500, 300), (3000, 1400)):  # a monitor left of the primary, a big one
        out = run(do.Scene(), S(hands=("right",), engaged=True), pos=pos)
        img, x, y = out["cursor"]
        cx, cy = x + img.shape[1] / 2, y + img.shape[0] / 2
        assert abs(cx - pos[0]) <= 1 and abs(cy - pos[1]) <= 1, (pos, cx, cy)
    return "centred at negative and far coordinates"


def test_halo_fades_when_nothing_drives_the_pointer():
    sc = do.Scene()
    out = run(sc, S(hands=("right",), engaged=True))
    a_on = alpha(out["cursor"]).max()
    out = run(sc, S(), frames=120, t0=1.0)
    assert out["cursor"] is None and a_on > 0.8, a_on
    return "on %.2f, then hidden" % a_on


def test_ready_hand_shows_a_faint_ring():
    out = run(do.Scene(), S(hands=("right",)), frames=60)
    a = alpha(out["cursor"]).max()
    assert 0.2 < a < 0.7, a
    return "right hand in view, not pointing: ring at %.2f" % a


def test_hud_steps_out_of_the_pointers_way():
    sc = do.Scene()
    e = env()
    run(sc, S(hands=("right",), engaged=True), pos=(200, 200), e=e)
    y_far = sc.hud_y
    run(sc, S(hands=("right",), engaged=True), pos=(960, 1000), e=e, frames=90, t0=1)
    y_near = sc.hud_y
    assert y_far > 800 and y_near < 200, (y_far, y_near)
    return "bottom at y=%d, moved to y=%d when the pointer came near" % (y_far, y_near)


def test_fullscreen_app_keeps_the_hud_quiet():
    sc = do.Scene()
    e = env(fullscreen=True)
    out = run(sc, S(hands=("left", "right"), engaged=True), e=e, frames=60)
    assert out["hud"] is None, "HUD over a fullscreen app with no news"
    sc.event("Pinch: minimize", 1.0, (960, 500), e)
    out = run(sc, S(hands=("left",)), e=e, frames=20, t0=1.0)
    w_full = run(do.Scene(), S(hands=("left",)), frames=20)["hud"][0].shape[1]
    assert out["hud"] is not None and out["hud"][0].shape[1] < w_full, "compact HUD after an action"
    return "hidden while idle, compact (%d px vs %d) after an action" % (out["hud"][0].shape[1], w_full)


def test_hidden_during_calibration():
    out = run(do.Scene(), S(hands=("right",), engaged=True, hidden=True))
    assert all(v is None for v in out.values()), out.keys()
    return "everything off while a calibration has the screen"


# ---- gestures drawn ------------------------------------------------------------------
def colour_share(spr, rgb, tol=40):
    img = spr[0].astype(np.int32)
    a = img[..., 3]
    vis = a > 120
    bgr = np.array(rgb[::-1])
    # un-premultiply the visible pixels and compare colours
    col = img[..., :3] * 255 // np.maximum(a[..., None], 1)
    close = (np.abs(col - bgr).max(axis=2) < tol) & vis
    return int(close.sum())


def test_fist_arc_fills_with_the_countdown():
    counts = []
    for p in (0.1, 0.5, 1.0):
        out = run(do.Scene(), S(hands=("right",), fist={"progress": p, "anchor": (960, 500)}))
        counts.append(colour_share(out["cursor"], do.PALETTE["right"]))
    assert counts[0] < counts[1] < counts[2], counts
    return "right-click colour pixels %s" % counts


def test_drag_marks_anchor_and_corners():
    out = run(do.Scene(), S(hands=("right",), fist={"drag": True, "anchor": (500, 300)}), pos=(900, 700))
    assert out["anchor"] is not None
    img, x, y = out["anchor"]
    assert abs(x + img.shape[1] / 2 - 500) <= 1 and abs(y + img.shape[0] / 2 - 300) <= 1
    tl, br = out["c0"], out["c2"]
    assert tl[1] < 510 and tl[2] < 310 and br[1] + br[0].shape[1] > 890 and br[2] + br[0].shape[0] > 690
    return "anchor at the start, corners around (500,300)-(900,700)"


def test_minimize_corners_shrink_toward_the_taskbar():
    sc = do.Scene()
    e = env(fg_rect=(300, 200, 1500, 900))
    run(sc, S(hands=("left",)), e=e, frames=2)
    sc.event("Pinch: minimize", 0.1, (900, 500), e)
    first = run(sc, S(hands=("left",)), e=e, frames=1, t0=0.1)
    late = run(sc, S(hands=("left",)), e=e, frames=1, t0=0.45)
    w0 = first["c1"][1] - first["c0"][1]
    w1 = late["c1"][1] - late["c0"][1]
    assert w1 < w0 * 0.4 and late["c2"][2] > first["c2"][2] - 5, (w0, w1)
    end = run(sc, S(hands=("left",)), e=e, frames=10, t0=0.7)
    assert end["c0"] is None
    return "corner span %d px -> %d px, gone after 0.5 s" % (w0, w1)


def test_scroll_and_tab_show_their_direction():
    up = run(do.Scene(), S(hands=("left", "right"), engaged=True, point=("up", 1.0, True)))
    down = run(do.Scene(), S(hands=("left", "right"), engaged=True, point=("down", 1.0, True)))

    def centroid_y(spr):
        m = np.array([colour_share((spr[0][i:i + 1], 0, 0), do.PALETTE["scroll"]) for i in range(spr[0].shape[0])])
        return float((m * np.arange(len(m))).sum() / max(m.sum(), 1)) / spr[0].shape[0]
    cu, cd = centroid_y(up["cursor"]), centroid_y(down["cursor"])
    assert cu < 0.5 < cd, (cu, cd)
    return "scroll chevrons above (%.2f) for up, below (%.2f) for down" % (cu, cd)


def test_eye_and_head_glyphs():
    eye = run(do.Scene(), S(eye={"active": True, "style": "hybrid"}))
    head = run(do.Scene(), S(eye={"active": True, "style": "head"}, view="side"))
    ne, nh = colour_share(eye["cursor"], do.PALETTE["eye"]), colour_share(head["cursor"], do.PALETTE["head"])
    assert ne > 200 and nh > 100, (ne, nh)
    return "eye almond %d px, head compass %d px" % (ne, nh)


# ---- the gesture side's snapshot -------------------------------------------------------
def test_snapshot_from_a_live_engine():
    class H:
        def __init__(self, role):
            self.role = role
    eng = gc.Engine(dry=True)
    p = eng.pointer
    p.engaged, p.frozen_until = True, 5.0
    p.fist = {"t0": 0.9, "drag": False, "clicked": False, "start": (10, 20)}
    eng.point_dir, eng.point_since, eng.point_fired = "down", 0.95, True
    snap = gc.overlay_snapshot(eng, None, [H("left"), H("right")], 1.0, "side")
    assert snap.hands == ("left", "right") and snap.engaged and snap.locked
    assert abs(snap.fist["progress"] - 0.1 / gc.FIST_CLICK) < 1e-6 and snap.fist["anchor"] == (10, 20)
    d, charge, firing = snap.point
    assert d == "down" and abs(charge - min(0.05 / gc.POINT_HOLD, 1.0)) < 1e-6 and firing, snap.point
    assert snap.view == "side"
    return "hands, lock, fist countdown, scroll and view carried over"


def test_frame_time():
    sc = do.Scene()
    e = env(scale=1.5)
    sc.update(S(hands=("left", "right"), engaged=True, point=("down", 1, True)))
    sc.event("Middle lift: click", 0, (100, 100), e)
    t0 = time.perf_counter()
    n = 90
    for i in range(n):
        sc.frame(i / 60, (100 + 4 * i, 100), e)
    ms = (time.perf_counter() - t0) / n * 1000
    assert ms < 14, ms
    return "%.1f ms per busy frame at 150%% scale" % ms


def main():
    only = sys.argv[1:]
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        if only and not any(o in name for o in only):
            continue
        try:
            print("PASS  %-52s %s" % (name, fn() or ""))
        except AssertionError as exc:
            failed += 1
            print("FAIL  %-52s %s" % (name, exc))
        except Exception as exc:
            failed += 1
            import traceback
            print("ERROR %-52s %r" % (name, exc))
            traceback.print_exc()
    total = len([1 for n, _ in tests if not only or any(o in n for o in only)])
    print("\n%d / %d passed" % (total - failed, total))
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
