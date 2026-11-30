"""Tests for the front / side camera choice in gesture_control (Profiles.view, hand_view, Cursor.move_to).

Run:  .venv\\Scripts\\python.exe tests\\test_view.py        (or with pytest)
"""
import json
import logging
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gesture_control as gc  # noqa: E402

logging.disable(logging.CRITICAL)


def profiles(saved):
    path = Path(tempfile.mkdtemp()) / "profiles.json"
    path.write_text(json.dumps(saved))
    return gc.Profiles(gc.load_cal(), path=path), path


LEARNED_SIDE = {"desk": {"name": "Desk", "yaw_deg": 14.0, "aim_deg": 7.0, "yaw_secs": 1800.0, "side": True,
                         "peaks_n": 3, "speed": 0.9, "mid_up": 1.0, "mid_down": 0.8}}
LEARNED_FRONT = {"lap": {"name": "Lap", "yaw_deg": 0.3, "aim_deg": -14.0, "yaw_secs": 380.0, "side": False,
                         "peaks_n": 3, "speed": 0.9, "mid_up": 1.0, "mid_down": 0.8}}


def test_old_profiles_behave_as_before():
    """A profile saved before the question existed keeps what pointing had taught it."""
    p, _ = profiles(LEARNED_SIDE)
    p.activate("desk", "Desk")
    assert p.view == "side" and abs(p.side_angle() - math.radians(7.0)) < 1e-9
    q, _ = profiles(LEARNED_FRONT)
    q.activate("lap", "Lap")
    assert q.view == "front" and q.side_angle() is None
    return "learned side stays side (7 deg), learned front stays front"


def test_answer_overrides_what_was_learned():
    p, path = profiles(LEARNED_SIDE)
    p.activate("desk", "Desk")
    p.set_view("front")
    assert p.view == "front" and p.side_angle() is None
    q, _ = profiles(LEARNED_FRONT)
    q.activate("lap", "Lap")
    q.set_view("side")
    assert q.view == "side" and abs(q.side_angle() - math.radians(-14.0)) < 1e-9
    p.save()
    assert json.loads(path.read_text())["desk"]["view"] == "front"
    r = gc.Profiles(gc.load_cal(), path=path)
    r.activate("desk", "Desk")
    assert r.view == "front", "the answer should be the default next time"
    return "front on a learned-side setup turns the side maths off, and is remembered"


def test_learning_does_not_undo_the_answer():
    p, _ = profiles(LEARNED_FRONT)
    p.activate("lap", "Lap")
    p.set_view("front")
    t = 0.0
    u = np.array([math.sin(math.radians(40)), 0.0, -math.cos(math.radians(40))])  # pointing 40 deg off
    for _ in range(600):
        t += 1 / 30
        p.learn_yaw(u, 0.0, 1.0, t)
    assert p.p["side"], "pointing 40 deg off should still be *learned* as side"
    assert p.view == "front" and p.side_angle() is None, "... but the answer given at start wins"
    return "20 s of pointing 40 deg off: learned side, answer front still holds"


def test_new_setup_defaults_to_front():
    p, _ = profiles({})
    p.activate("new", "New")
    assert p.view == "front" and p.side_angle() is None
    assert "front camera" in p.describe()
    return p.describe()


def test_hand_view_crops_the_centre():
    big = np.zeros((720, 1280, 3), np.uint8)
    big[:, 160:1120] = 200          # the centre 4:3
    big[300:420, 600:680] = (10, 10, 255)  # a red marker; everything outside the crop stays 0
    out, x0, k = gc.hand_view(big)
    assert out.shape == (480, 640, 3) and x0 == 160 and abs(k - 2 / 3) < 1e-9
    assert out.min() > 0, "nothing from outside the centre crop should be in the hand picture"
    ys, xs = np.where(out[:, :, 2] > 250)
    assert abs(xs.mean() - (640 - 160) * k) < 2 and abs(ys.mean() - 360 * k) < 2
    small = np.zeros((480, 640, 3), np.uint8)
    same, x0, k = gc.hand_view(small)
    assert same is small and x0 == 0 and k == 1.0
    return "1280x720 -> its centre 960x720 at 640x480; a 640x480 frame is passed through untouched"


def test_cursor_move_to_clips_and_logs():
    c = gc.Cursor.__new__(gc.Cursor)  # no thread, no real pointer
    import threading
    c.lock = threading.Lock()
    c.left, c.top, c.width, c.height = 0, 0, 1920, 1080
    c.history, c.span = [], 1 / 25
    c.start = c.target = np.array([100.0, 100.0])
    c.t0 = time.perf_counter()
    c.move_to(5000, -50)
    assert tuple(c.target) == (1919.0, 0.0), c.target
    c.move_to(640, 360)
    assert tuple(c.pos_at(time.perf_counter())) == (640.0, 360.0)
    return "clipped to the desktop, and recorded for click rewind"


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            print("PASS  %-44s %s" % (name, fn() or ""))
        except AssertionError as exc:
            failed += 1
            print("FAIL  %-44s %s" % (name, exc))
        except Exception as exc:
            failed += 1
            import traceback
            print("ERROR %-44s %r" % (name, exc))
            traceback.print_exc()
    print("\n%d / %d passed" % (len(tests) - failed, len(tests)))
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
