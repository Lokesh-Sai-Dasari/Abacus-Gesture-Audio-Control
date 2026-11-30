"""Tests for eye_control: a simulated person in front of a simulated webcam.

Run:  .venv\\Scripts\\python.exe tests\\test_eye.py        (or with pytest)

The simulated person looks at a point on the screen with a mix of head turn and eye turn; the
"camera" reports what MediaPipe would - head angles, iris offsets, lid readings - with the noise
measured on the real webcam (iris 0.014 / 0.005 eye widths, head 0.3 deg, per frame).  Lid
readings while looking at the screen, looking down at the keyboard and blinking are modelled on
a real recording, in which looking down read almost as closed as a blink.
"""
import logging
import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eye_control as ec  # noqa: E402
import gesture_control as gc  # noqa: E402

logging.disable(logging.CRITICAL)  # keep test chatter out of gesture.log
FPS = 30
QUIET = lambda *a: None  # noqa: E731

# (blink, look-down, lid height) by what the eye is doing; see the module docstring
LIDS = {"down": (0.50, 0.48, 0.03), "closed": (0.72, 0.85, -0.03), "wink": (0.70, 0.80, -0.02)}
SQUINT = (0.15, 0.10, -0.05)  # what the open eye adds while the other one winks


class Person:
    def __init__(self, seed=0, screen=(0, 0, 1920, 1080), ppcm=55.8, view="front", dist=60.0,
                 noise=1.0, far_ratio=1.0):
        self.rng = np.random.default_rng(seed)
        self.screen, self.ppcm, self.view, self.dist, self.noise = screen, ppcm, view, dist, noise
        self.wcm, self.hcm = screen[2] / ppcm, screen[3] / ppcm
        self.cam = np.array([self.wcm / 2, -0.7])                  # webcam: top centre of the screen
        self.neck = np.array([self.wcm / 2 + 1.0, self.hcm * 0.45])  # eyes when facing straight ahead
        self.psi = 0.0 if view == "front" else math.radians(30)    # camera off to the side by this
        self.far_ratio = far_ratio                                 # far eye's width / near eye's
        self.bias = self.rng.normal(0, 0.03, 4)
        self.head_bias = self.rng.normal(0, 0.02, 2)
        self.lids = "open"   # open / down / both / left / right
        self.lid_now = {}    # where each eye's lid readings are right now: lids take ~0.15 s to travel
        self.lid_rate = 0.45

    def px(self, u, v):
        left, top, w, h = self.screen
        return np.array([left + u * (w - 1), top + v * (h - 1)])

    def face(self, target, share=0.1):
        """The face while looking at `target` (screen px), the head doing `share` of the turn."""
        rng, n = self.rng, self.noise
        T = (np.asarray(target, dtype=np.float64) - self.screen[:2]) / self.ppcm
        g0 = np.arctan2(T - self.neck, self.dist)
        head = share * g0 + self.head_bias
        E = self.neck + 9.0 * np.sin(head)        # the eyes sit ~9 cm in front of the neck's pivot
        e = np.arctan2(T - E, self.dist) - head   # eye-in-head angles: right +, down +
        eyes = {}
        for i, side in enumerate(("left", "right")):
            far = self.view == "side" and side == "right"
            k = 3.0 if far else 1.0
            down = max(float(e[1]) + 0.05, 0.0)
            x = np.array([0.12 + 0.8 * down, 0.16 + 1.2 * down, 0.17 - 0.5 * float(e[1])])
            shut = self.lids in ("both", side)
            if self.lids == "down":
                x = np.array(LIDS["down"])
            elif self.lids == "both":
                x = np.array(LIDS["closed"])
            elif self.lids == side:
                x = np.array(LIDS["wink"])
            elif self.lids in ("left", "right"):
                x = x + SQUINT
            prev = self.lid_now.get(side)
            self.lid_now[side] = x = x if prev is None else prev + self.lid_rate * (x - prev)
            x = x + rng.normal(0, (0.02 * k, 0.03 * k, 0.009 * k)) * n
            jit = 5.0 if shut else 1.0
            off = np.array([0.45 * math.sin(e[0]) + self.bias[2 * i] + rng.normal(0, 0.014 * n * k * jit),
                            0.25 * math.sin(e[1]) + self.bias[2 * i + 1] + rng.normal(0, 0.005 * n * k * jit)])
            width = 31.0 * (self.far_ratio if far else 1.0)
            eyes[side] = types.SimpleNamespace(
                off=off, lid=float(x[2]), blink=float(x[0]), x=x, width=width, reliable=True,
                look=(1.2 * math.sin(e[0]) + rng.normal(0, 0.06 * n), 1.5 * math.sin(e[1]) + rng.normal(0, 0.06 * n)))
        big = max(e_.width for e_ in eyes.values())
        for e_ in eyes.values():
            e_.reliable = e_.width >= ec.EYE_MIN_RATIO * big
        f = 0.495
        c = math.cos(self.psi)
        return types.SimpleNamespace(
            left=eyes["left"], right=eyes["right"], w=1280, h=720,
            yaw=float(head[0]) + self.psi + rng.normal(0, math.radians(0.3) * n),
            pitch=float(head[1]) + rng.normal(0, math.radians(0.3) * n),
            mid=np.array([0.5 + f * (E[0] - self.cam[0]) * c / self.dist, 0.28 + f * (E[1] - self.cam[1]) / self.dist]),
            iris=f * ec.IRIS_CM / self.dist)


def calibrate(person, blink_every=4.0, head_share=0.8):
    """Run the whole calibration without a window; the person follows the dot 0.12 s late."""
    cal = ec.GazeCalibrator(person.view, 0.0, screen=person.screen, ppcm=person.ppcm, render=False, sound=QUIET)
    t = 0.0
    centre = person.px(0.5, 0.5)
    while True:
        step, ts = cal.step, t - cal.step_t
        if step in cal.paths:
            target = person.px(*cal.paths[step].at(ts - 0.12))
            share = 0.1 if step == "eyes" else head_share
            person.lids = "both" if blink_every and (t % blink_every) < 0.2 else "open"
        else:
            target, share = centre, 0.1
            reacted = step in cal.ASK and ts > 0.6 * ec.CAL_LEAD
            person.lids = {"down": "down", "both": "both", "left": "left", "right": "right"}[step] if reacted else "open"
        if not cal.update(person.face(target, share), t):
            break
        t += 1 / FPS
    person.lids = "open"
    return cal


def gaze_errors(person, model, n=150, frames=9, share=(0.0, 0.6), seed=1):
    """Error (px) of the median prediction over `frames` frames, for random targets and head shares."""
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        target = person.px(*rng.uniform(0.05, 0.95, 2))
        sh = rng.uniform(*share)
        preds = [model.predict(person.face(target, sh)) for _ in range(frames)]
        preds = [p for p in preds if p is not None]
        if preds:
            errs.append(np.median(preds, axis=0) - target)
    return np.array(errs)


class FakeCursor:
    """Stands in for gesture_control.Cursor, on the test's own clock."""

    def __init__(self, pos=(960.0, 540.0)):
        self.target = np.array(pos, dtype=np.float64)
        self.now = 0.0
        self.history = [(0.0, *self.target)]
        self.clicks = []

    def _log(self):
        self.history.append((self.now, *self.target))

    def move_by(self, dx, dy):
        self.target = self.target + (dx, dy)
        self._log()

    def move_to(self, x, y):
        self.target = np.array((x, y), dtype=np.float64)
        self._log()

    def pos_at(self, at_t):
        for t, x, y in reversed(self.history):
            if t <= at_t:
                return np.array((x, y))
        return np.array(self.target)

    def click_at(self, pos, right=False):
        self.clicks.append((self.now, tuple(np.round(pos, 1)), "right" if right else "left"))

    def resync(self):
        pass


def run_gestures(g, person, timeline, t0=0.0, target=None):
    """timeline: [(seconds, lids), ...].  Returns [(time, event), ...] and the end time."""
    out, t = [], t0
    target = person.px(0.5, 0.4) if target is None else target
    for secs, lids in timeline:
        person.lids = lids
        for _ in range(int(round(secs * FPS))):
            for ev in g.update(person.face(target), t):
                out.append((round(t - t0, 2), ev))
            t += 1 / FPS
    person.lids = "open"
    return out, t


_CAL = {}


def calibrated(view="front", **kw):
    key = (view, tuple(sorted(kw.items())))
    if key not in _CAL:
        person = Person(seed=3, view=view, **kw)
        _CAL[key] = (person, calibrate(person))
    return _CAL[key]


# ---- the gaze model ------------------------------------------------------
def test_calibration_finds_gaze_front():
    person, cal = calibrated()
    assert cal.result is not None, cal.error
    model, cfg, report, notes = cal.result
    err = gaze_errors(person, ec.GazeModel(model))
    rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    assert rms < 110, "gaze error %.0f px (model %s)" % (rms, report["set"])
    assert abs(report["err_px"] - rms) < 80, "self-reported %.0f px vs measured %.0f" % (report["err_px"], rms)
    assert report["set"] != "head only", "the eyes should have been found useful: %s" % report["sets"]
    return "%.0f px RMS over the screen, model '%s', lag %.2f s" % (rms, report["set"], report["lag"])


def test_gaze_holds_for_any_head_eye_mix():
    person, cal = calibrated()
    model = ec.GazeModel(cal.result[0])
    out = []
    for share in (0.0, 0.4, 0.9):
        err = gaze_errors(person, model, share=(share, share), seed=5)
        out.append(float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))))
    assert max(out) < 150, "errors by head share 0 / 0.4 / 0.9: %s" % out
    return "eyes only %.0f px, mixed %.0f px, head mostly %.0f px" % tuple(out)


def test_sliding_sideways_is_corrected():
    person, cal = calibrated()
    d = dict(cal.result[0])
    with_fix, d["translate"] = ec.GazeModel(d), False
    without = ec.GazeModel(d)
    person.neck = person.neck + (5.0, 0.0)   # slide 5 cm to the right in the chair
    try:
        b_fix = float(np.mean(gaze_errors(person, with_fix, seed=7)[:, 0]))
        b_raw = float(np.mean(gaze_errors(person, without, seed=7)[:, 0]))
    finally:
        person.neck = person.neck - (5.0, 0.0)
    assert abs(b_raw) > 150, "expected a big bias without the correction, got %.0f px" % b_raw
    assert abs(b_fix) < 0.35 * abs(b_raw), "bias %.0f px with the correction vs %.0f without" % (b_fix, b_raw)
    return "5 cm slide: bias %.0f px without the correction, %.0f px with it" % (b_raw, b_fix)


def test_head_still_calibration_does_not_explode():
    """If the person ignores "turn your head", the head inputs barely vary; whatever weight
    they get must not blow up when the head does move later."""
    person = Person(seed=11)
    cal = calibrate(person, head_share=0.1)
    assert cal.result is not None, cal.error
    err = gaze_errors(person, ec.GazeModel(cal.result[0]), share=(0.0, 0.5), seed=9)
    rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    assert rms < 400, "gaze error %.0f px after a head-still calibration" % rms
    return "%.0f px RMS when later turning the head up to half way" % rms


def test_side_camera_with_hidden_far_eye():
    """From the side the head does the pointing: calibration skips the eyes-follow step, fits no
    gaze model, and keeps the head range and the blink switch (winks need both eyes)."""
    person, cal = calibrated("side", far_ratio=0.5)
    assert cal.result is not None, cal.error
    assert "eyes" not in cal.steps, cal.steps
    model, cfg, report, notes = cal.result
    assert model is None, "the side view must not fit a gaze model"
    assert report["head"]["ok"], report["head"]
    assert cfg["wink"] == {"left": False, "right": False}, "winks need both eyes: %s" % cfg["wink"]
    assert cfg["toggle"]
    return "no gaze step, no gaze model; head range %.0f x %.0f deg, winks off, blink switch on" % tuple(report["head_moved_deg"])


def test_side_view_ignores_an_old_gaze_model():
    """A side profile saved before the change may hold a gaze model and a chosen "gaze" style: it is
    ignored, the head steers, and G does not switch to eye tracking.  The front view keeps eye
    tracking, and without a gaze model it asks for a calibration instead of falling back to the head."""
    import json, tempfile
    person, cal = calibrated("front")
    model, cfg, report, notes = cal.result
    path = Path(tempfile.mkdtemp()) / "eye_profiles.json"
    prim = list(ec.primary_screen())
    path.write_text(json.dumps({"S|side": {"model": model, "blink": cfg, "style": "gaze", "style_chosen": True,
                                           "primary": prim},
                                "S|front": {"model": model, "blink": cfg, "primary": prim},
                                "N|front": {"blink": cfg, "head": {"ok": True, "moved": [30, 15]}}}))
    eye, cur, acts = eye_control_for(person, path)
    eye.set_profile("S", "side")
    assert eye.model is None and eye.pointer.style == "head" and eye.can_point, (eye.model, eye.pointer.style)
    eye.toggle_style(0.0)
    assert eye.pointer.style == "head" and "front-camera only" in acts[-1], acts
    eye.set_profile("S", "front")
    assert eye.model is not None and eye.pointer.style in ec.FRONT_STYLES, eye.pointer.style
    eye.toggle_style(1.0)
    eye.toggle_style(2.0)
    assert eye.pointer.style in ec.FRONT_STYLES, eye.pointer.style
    eye.set_profile("N", "front")
    assert not eye.can_point, "front view with no gaze model must ask for a calibration"
    return "side: head only, G refused; front: G cycles %s; uncalibrated front asks for C" % "/".join(ec.FRONT_STYLES)


def test_not_following_the_dot_is_rejected():
    """Someone who stares at the middle instead of following the dot must not end up with a
    "calibrated" eye pointer that jumps about at random."""
    person = Person(seed=5)
    cal = ec.GazeCalibrator("front", 0.0, screen=person.screen, ppcm=person.ppcm, render=False, sound=QUIET)
    t = 0.0
    while cal.update(person.face(person.px(0.5, 0.5)), t):
        t += 1 / FPS
    assert cal.result is None and "could not link" in cal.error, (cal.error, cal.result and cal.result[2])
    return cal.error


def test_too_little_face_is_reported():
    cal = ec.GazeCalibrator("front", 0.0, screen=(0, 0, 1920, 1080), ppcm=55.8, render=False, sound=QUIET)
    t = 0.0
    while cal.update(None, t):
        t += 1 / FPS
    assert cal.result is None and "could not see your face" in cal.error
    return cal.error


# ---- blinks and winks ----------------------------------------------------
def gestures(view="front", **kw):
    person, cal = calibrated(view, **kw)
    return person, ec.EyeGestures(cal.result[1])


def test_closed_level_learned():
    person, cal = calibrated()
    cfg = cal.result[1]
    assert cfg["calibrated"] and cfg["toggle"] and cfg["wink"] == {"left": True, "right": True}, (cfg, cal.result[3])
    for side in ("left", "right"):
        assert cfg["seen"][side]["down"] < cfg["on"][side] - 0.1, cfg
        assert cfg["seen"][side]["screen"] < cfg["off"][side], cfg
    return "looking down reads %.0f%% closed; closed starts at %.0f%%; open again below %.0f%%" % (
        100 * cfg["seen"]["left"]["down"], 100 * cfg["on"]["left"], 100 * cfg["off"]["left"])


def test_natural_blinks_do_nothing():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open")] + [(0.25, "both"), (2.0, "open")] * 6 + [(0.4, "both"), (1, "open")])
    assert ev == [], ev
    return "7 blinks of 0.25-0.4 s: no events"


def test_long_blink_toggles_once():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (1.2, "both"), (1, "open")])
    assert [e for _, e in ev] == ["armed", "toggle"], ev
    assert 1.75 <= ev[0][0] <= 2.0, "the tick should come ~0.75 s into the blink: %s" % ev
    assert 2.2 <= ev[1][0] <= 2.5, "the toggle should come as the eyes reopen: %s" % ev
    return "tick %.2f s after the eyes closed, toggle %.2f s after they reopened" % (ev[0][0] - 1.0, ev[1][0] - 2.2)


def test_eyes_shut_too_long_is_not_a_command():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (4.0, "both"), (1, "open"), (1.0, "both"), (1, "open")])
    assert [e for _, e in ev] == ["armed", "armed", "toggle"], ev
    return "4 s shut: ignored; the 1 s blink after it still toggles"


def test_looking_down_is_not_a_blink():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (8, "down"), (1, "open"), (3, "down"), (1, "open")])
    assert ev == [], ev
    return "11 s of looking at the keyboard: no events"


def test_winks_click():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (0.6, "left"), (1, "open"), (0.6, "right"), (1, "open")])
    assert [e for _, e in ev] == ["left", "right"], ev
    assert 1.35 <= ev[0][0] <= 1.6, ev
    return "left %.2f s and right %.2f s after closing" % (ev[0][0] - 1.0, ev[1][0] - 2.6)


def test_held_left_wink_double_clicks():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (1.5, "left"), (1, "open"), (1.5, "right"), (1, "open")])
    assert [e for _, e in ev] == ["left", "double", "right"], ev
    return "left wink held 1.5 s: click then double; right wink held: one right click"


def test_slow_lids_still_count():
    """Sleepy lids that take a third of a second to travel must not spoil a blink or a wink."""
    person, g = gestures()
    person.lid_rate = 0.2
    try:
        ev, _ = run_gestures(g, person, [(1, "open"), (1.3, "both"), (1.5, "open"), (0.9, "left"), (1.5, "open")])
    finally:
        person.lid_rate = 0.45
    assert [e for _, e in ev] == ["armed", "toggle", "left"], ev
    return "blink switch and wink both register with slow lids"


def test_blink_that_opens_one_eye_first_is_not_a_wink():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (0.3, "both"), (0.6, "left"), (1, "open"),
                                     (0.1, "right"), (0.3, "both"), (1, "open")])
    assert ev == [], ev
    return "no click"


def test_wink_into_long_blink_toggles():
    person, g = gestures()
    ev, _ = run_gestures(g, person, [(1, "open"), (0.1, "left"), (1.5, "both"), (1, "open")])
    assert [e for _, e in ev] == ["armed", "toggle"], ev
    return "one eye led by 0.1 s: still a toggle, no click"


def test_hidden_eye_toggle_only():
    person, g = gestures("side", far_ratio=0.5)
    ev, _ = run_gestures(g, person, [(1, "open"), (0.6, "left"), (1, "open"), (0.25, "both"), (1, "open"),
                                     (6, "down"), (1, "open"), (1.5, "both"), (1, "open")])
    assert [e for _, e in ev] == ["armed", "toggle"], ev
    return "wink, blink and looking down ignored; long blink toggles"


def test_uncalibrated_gestures_are_marked():
    assert not ec.EyeGestures().calibrated
    return "stand-in thresholds are flagged as not calibrated"


def test_unseparable_closing_switches_blink_toggle_off():
    rng = np.random.default_rng(0)
    same = lambda: (np.array(LIDS["down"]) + rng.normal(0, 0.02, (60, 3))).tolist()  # noqa: E731
    opened = (np.array([0.13, 0.2, 0.17]) + rng.normal(0, 0.02, (300, 3))).tolist()
    rec = {"open": {"left": opened, "right": opened}, "down": {"left": same(), "right": same()},
           "both": {"left": same(), "right": same()}, "left": {}, "right": {}}
    cfg, notes = ec.fit_blink(rec)
    assert not cfg["toggle"], cfg
    assert any("press B" in n for n in notes), notes
    return "closing that reads like looking down: blink switch off, B key suggested"


def real_recording():
    d = np.load(Path(__file__).resolve().parent / "fixtures" / "real_sitting_25s.npz")
    faces = []
    for i in range(len(d["t"])):
        eyes = [types.SimpleNamespace(x=d["x_" + s][i], blink=float(d["x_" + s][i][0]), width=float(d["width_" + s][i]),
                                      reliable=True) for s in ("left", "right")]
        faces.append(types.SimpleNamespace(left=eyes[0], right=eyes[1], w=int(d["w"]),
                                           yaw=float(d["yaw"][i]), pitch=float(d["pitch"][i])))
    return d, faces


def test_real_recording_causes_nothing():
    """25 s of a real person at their desk (side camera, glasses): 15 natural blinks and 6.5 s
    of looking down.  "Closed" is learned from the blink peaks, which is harder than the real
    thing - a deliberate closure reads more closed than a passing blink."""
    d, faces = real_recording()
    rec = {k: {} for k in ("open", "down", "both", "left", "right")}
    for side in ("left", "right"):
        xs = d["x_" + side]
        rec["open"][side], rec["down"][side], rec["both"][side] = xs[d["open"]], xs[d["down"]], xs[d["peak"]]
    cfg, notes = ec.fit_blink(rec)
    assert cfg["toggle"], notes
    g = ec.EyeGestures(cfg)
    events = [(round(float(t), 2), ev) for t, f in zip(d["t"], faces) for ev in g.update(f, float(t))]
    assert events == [], events
    assert not g.winks_ok, "the far eye is half hidden in this recording: winks should be off"
    return "no blink switch, no clicks; winks correctly off (far eye hidden)"


def test_real_head_at_rest_leaves_pointer_alone():
    d, faces = real_recording()
    still = (d["t"] > 16.3) & (d["t"] < 21.3)
    cur = FakeCursor((960, 540))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    for t, f, s in zip(d["t"], faces, still):
        if s:
            cur.now = float(t)
            ptr.update(None, f, model_stub(), float(t))
    path = np.array([(x, y) for _, x, y in cur.history])
    travel = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0
    assert travel < 60, "pointer crawled %.0f px while the real head sat still for 5 s" % travel
    return "real head, 5 s at rest (it sways 3.3 x 3.5 deg): pointer moved %.0f px in all" % travel


# ---- the pointer ---------------------------------------------------------
def model_stub(err_px=60.0):
    return types.SimpleNamespace(screen=(0, 0, 1920, 1080), err_px=err_px, nudge=(1, 1))


def run_pointer(ptr, cursor, steps, t0=0.0, seed=0, noise=60.0, model=None):
    """steps: [(seconds, gaze point, (yaw deg, pitch deg) or callable(t))]."""
    rng, t, model = np.random.default_rng(seed), t0, model or model_stub()
    for secs, gaze, head in steps:
        for i in range(int(round(secs * FPS))):
            cursor.now = t
            h = head(i / FPS) if callable(head) else head
            face = types.SimpleNamespace(yaw=math.radians(h[0]), pitch=math.radians(h[1]))
            g = None if gaze is None else np.asarray(gaze, dtype=np.float64) + rng.normal(0, noise, 2)
            ptr.update(g, face, model, t)
            t += 1 / FPS
    return t


def test_pointer_jumps_to_a_steady_look():
    cur = FakeCursor((300, 300))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    run_pointer(ptr, cur, [(1.0, (1500, 800), (0, 0))])
    assert ptr.jumps == 1, ptr.jumps
    d = float(np.linalg.norm(cur.target - (1500, 800)))
    assert d < 60, "landed %.0f px from the look" % d
    return "one jump, landing %.0f px from where the person looked (per-frame noise 60 px)" % d


def test_pointer_ignores_looks_nearby():
    cur = FakeCursor((960, 540))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    run_pointer(ptr, cur, [(2.0, (960, 540), (0, 0)), (2.0, (1040, 560), (0, 0)), (2.0, (900, 500), (0, 0))])
    assert ptr.jumps == 0, ptr.jumps
    assert float(np.linalg.norm(cur.target - (960, 540))) < 3, cur.target
    return "6 s of reading within 100 px of the pointer: it did not move"


def test_head_turn_nudges_pointer():
    cur = FakeCursor((960, 540))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    out = []
    for deg, secs in ((3.0, 2.0), (5.0, 0.5), (12.0, 0.4)):
        cur = FakeCursor((960, 540))
        ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
        turn = lambda s, deg=deg, secs=secs: (deg * ec.smoothstep(s / secs), 0.0)  # noqa: E731
        # no gaze reading during the turn: the eyes travel with the pointer they are pushing
        # (were they to stay on the old spot, the pointer would rightly jump back to it)
        run_pointer(ptr, cur, [(0.5, (960, 540), (0, 0)), (2.5, None, turn)], noise=0)
        assert abs(cur.target[1] - 540) < 2
        out.append(cur.target[0] - 960)
    assert abs(out[0]) < 4, "3 deg over 2 s (sway) moved %.0f px" % out[0]
    assert 30 <= out[1] <= 140, "a brisk 5 deg moved %.0f px" % out[1]
    assert out[2] > 300, "a quick 12 deg moved %.0f px" % out[2]
    return "3 deg over 2 s = %.0f px; brisk 5 deg = %.0f px; quick 12 deg = %.0f px" % tuple(out)


def test_head_jitter_keeps_pointer_still():
    cur = FakeCursor((960, 540))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    rng = np.random.default_rng(4)
    run_pointer(ptr, cur, [(10.0, (960, 540), lambda s: tuple(rng.normal(0, 0.3, 2)))])
    path = np.array([(x, y) for _, x, y in cur.history])
    wander = float(np.max(np.linalg.norm(path - (960, 540), axis=1)))
    assert wander < 12, "pointer wandered %.1f px on 0.3 deg head jitter" % wander
    return "10 s of 0.3 deg tracking jitter: pointer stayed within %.1f px" % wander


def test_head_ignored_right_after_jump():
    cur = FakeCursor((300, 300))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    follow = lambda s: (6.0 * min(s / 0.4, 1.0), 0.0)   # the head follows the eyes  # noqa: E731
    run_pointer(ptr, cur, [(0.5, (300, 300), (0, 0)), (0.4, (1500, 800), follow), (1.0, (1500, 800), (6, 0))], noise=20)
    assert ptr.jumps == 1
    d = float(np.linalg.norm(cur.target - (1500, 800)))
    assert d < 160, "pointer ended %.0f px from the look" % d
    return "eyes jumped, head followed 6 deg: pointer ended %.0f px from the target" % d


def test_gaze_style_follows():
    cur = FakeCursor((300, 300))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    ptr.style = "gaze"
    run_pointer(ptr, cur, [(2.0, (1200, 700), (0, 0))], noise=40)
    d = float(np.linalg.norm(cur.target - (1200, 700)))
    assert d < 60, d
    return "follows the gaze to within %.0f px" % d


def test_clicks_teach_the_offset():
    cur = FakeCursor((500, 500))
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    run_pointer(ptr, cur, [(1.0, (1000, 600), (0, 0))], noise=20)
    for _ in range(6):   # the model reads 80 px left of where the person really clicks
        ptr.learn(ptr.fix + (80, 0), model_stub())
    assert 60 < ptr.offset[0] < 85 and abs(ptr.offset[1]) < 10, ptr.offset
    assert ptr.learn(ptr.fix + (900, 0), model_stub()) is None  # a click far from the look teaches nothing
    return "offset learned: %+.0f, %+.0f px after 6 clicks" % tuple(ptr.offset)


# ---- "head" style (side camera) ----------------------------------------
def head_pointer(pos=(960, 540)):
    cur = FakeCursor(pos)
    ptr = ec.EyePointer(cur, gc.OneEuro, 1920)
    ptr.style = "head"
    return cur, ptr


def path_length(cur):
    p = np.array([(x, y) for _, x, y in cur.history])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def test_head_style_real_head_at_rest():
    """The real side-camera recording: 5 s of sitting still (the head sways 3.3 x 3.5 deg)."""
    d, faces = real_recording()
    still = (d["t"] > 16.3) & (d["t"] < 21.3)
    cur, ptr = head_pointer()
    for t, f, s in zip(d["t"], faces, still):
        if s:
            cur.now = float(t)
            ptr.update(None, f, None, float(t))
    travel, net = path_length(cur), float(np.linalg.norm(cur.target - (960, 540)))
    assert travel < 110 and net < 50, "head at rest: pointer travelled %.0f px, ended %.0f px away" % (travel, net)
    return "real head at rest 5 s: %.0f px of shimmer, ended %.0f px from the start" % (travel, net)


def test_head_style_ignores_jitter():
    cur, ptr = head_pointer()
    rng = np.random.default_rng(4)
    run_pointer(ptr, cur, [(10.0, None, lambda s: tuple(rng.normal(0, 0.3, 2)))])
    assert path_length(cur) < 12, "0.3 deg jitter moved the pointer %.0f px" % path_length(cur)
    return "10 s of 0.3 deg tracking jitter: %.0f px" % path_length(cur)


def test_head_style_steers_with_acceleration():
    out = {}
    for name, (deg, secs, axis) in {"slow 5 deg turn": (5, 1.0, 0), "quick 10 deg turn": (10, 0.5, 0),
                                    "fast 20 deg turn": (20, 0.6, 0), "slow 4 deg nod": (4, 1.0, 1)}.items():
        cur, ptr = head_pointer()
        move = lambda s, deg=deg, secs=secs, axis=axis: tuple(  # noqa: E731
            deg * ec.smoothstep(s / secs) if i == axis else 0.0 for i in range(2))
        run_pointer(ptr, cur, [(0.5, None, (0, 0)), (secs + 1.0, None, move)], noise=0)
        out[name] = cur.target - (960, 540)
        assert abs(out[name][1 - axis]) < 2, "%s leaked into the other axis: %s" % (name, out[name])
    assert 15 <= out["slow 5 deg turn"][0] <= 80, out          # fine positioning
    assert out["quick 10 deg turn"][0] > 4 * out["slow 5 deg turn"][0], out   # acceleration
    assert out["fast 20 deg turn"][0] > 600, out               # travel across the screen
    assert out["slow 4 deg nod"][1] > 10, out                  # nodding down moves it down
    return ", ".join("%s %+.0f px" % (k, v[0] if "turn" in k else v[1]) for k, v in out.items())


def test_head_style_there_and_back():
    """Turn right and back at the same pace: the pointer comes home (no drift from the filter)."""
    cur, ptr = head_pointer()
    go = lambda s: (8 * ec.smoothstep(s / 0.7), 0.0)        # noqa: E731
    back = lambda s: (8 - 8 * ec.smoothstep(s / 0.7), 0.0)  # noqa: E731
    run_pointer(ptr, cur, [(0.5, None, (0, 0)), (1.2, None, go), (1.2, None, back)], noise=0)
    far = max(x for _, x, _ in cur.history) - 960
    home = float(cur.target[0] - 960)
    assert far > 100 and abs(home) < 0.1 * far, "went %.0f px, came back to %+.0f" % (far, home)
    return "8 deg out and back: went %.0f px, ended %+.0f px from home" % (far, home)


def test_head_style_uses_calibrated_range_and_signs():
    assert np.allclose(ec.steer_scale([12.0, 13.0]), [2.0, 1.0])   # a small head range: more gain
    assert np.allclose(ec.steer_scale([48.0, 6.5]), [0.5, 2.0])
    cur, ptr = head_pointer()
    ptr.signs = np.array([-1.0, 1.0])  # a camera that reports yaw the other way round
    run_pointer(ptr, cur, [(0.5, None, (0, 0)), (1.5, None, lambda s: (10 * ec.smoothstep(s / 0.5), 0.0))], noise=0)
    assert cur.target[0] < 960 - 200, cur.target
    return "range scales the gain; a reversed camera is followed (%+.0f px)" % (cur.target[0] - 960)


def eye_control_for(person, path):
    cur, acts = FakeCursor((960, 540)), []
    eye = ec.EyeControl(cur, lambda label, t, fn=None: (acts.append(label), fn and fn()),
                        gc.OneEuro, screen_w=1920, path=path, sound=QUIET, render=False)
    return eye, cur, acts


def test_side_view_defaults_to_head_style():
    import json
    import tempfile
    path = Path(tempfile.mkdtemp()) / "eye_profiles.json"
    # an old side profile that saved "hybrid" without anyone choosing it; a front one likewise
    path.write_text(json.dumps({"desk|side": {"offset": [0, 0], "style": "hybrid"},
                                "desk|front": {"offset": [0, 0], "style": "hybrid"}}))
    person = Person(seed=5, view="side")
    eye, cur, acts = eye_control_for(person, path)
    eye.set_profile("desk", "side")
    assert eye.pointer.style == "head" and eye.can_point
    eye.set_active(True, 0.0, why="Key")   # B: no calibration needed to steer with the head
    assert eye.active and not eye.calibrating, acts
    t = 0.0
    yaw0 = None
    for i in range(int(2.0 * FPS)):        # a quick 12 deg turn to the right
        f = person.face(person.px(0.5, 0.4))
        s = i / FPS
        f.yaw = math.radians(30 + 12 * ec.smoothstep((s - 0.5) / 0.5))
        f.pitch = 0.0
        yaw0 = yaw0 or f.yaw
        cur.now = t
        eye.update(f, t)
        t += 1 / FPS
    assert cur.target[0] > 960 + 200, "the head turn did not steer the pointer: %s" % cur.target
    assert "B key" not in eye.status(t) and "HEAD" in eye.status(t), eye.status(t)
    eye.set_profile("desk", "front")
    assert eye.pointer.style == "hybrid" and not eye.can_point, "front must still want a gaze calibration"
    return "side: head style with no calibration, a 12 deg turn moved %+.0f px; front unchanged" % (cur.target[0] - 960)


def test_side_calibration_without_gaze_keeps_head_and_blinks():
    """From the side, gaze may not fit at all: the head range and the eyelids must still be kept,
    and the blink switch and winks must work with the head pointer."""
    import tempfile
    person = Person(seed=8, view="side")
    path = Path(tempfile.mkdtemp()) / "eye_profiles.json"
    orig = ec.fit_gaze, ec.primary_screen, ec.pixels_per_cm

    def no_gaze(*a, **k):
        raise ValueError("I could not link your eyes and head to the dot (test).")
    ec.fit_gaze, ec.primary_screen, ec.pixels_per_cm = no_gaze, (lambda: person.screen), (lambda: person.ppcm)
    try:
        eye, cur, acts = eye_control_for(person, path)
        eye.set_profile("desk", "side")
        eye.start_calibration(0.0)
        cal, t = eye.calibrator, 0.0
        while eye.calibrating:
            step, ts = cal.step, t - cal.step_t
            if step in cal.paths:
                target, share, person.lids = person.px(*cal.paths[step].at(ts - 0.12)), (0.1 if step == "eyes" else 0.8), "open"
            else:
                target, share = person.px(0.5, 0.5), 0.1
                person.lids = step if step in cal.ASK and ts > 0.6 * ec.CAL_LEAD else "open"
            cur.now = t
            eye.update(person.face(target, share), t)
            t += 1 / FPS
        person.lids = "open"
        assert eye.model is None and eye.active and eye.pointer.style == "head", acts
        assert eye.gestures.calibrated and eye.data["desk|side"]["head"]["ok"], eye.data["desk|side"].get("head")
        k = eye.pointer.steer_k

        def run(secs, lids="open"):
            nonlocal t
            person.lids = lids
            for _ in range(int(round(secs * FPS))):
                cur.now = t
                eye.update(person.face(person.px(0.5, 0.4), 0.1), t)
                t += 1 / FPS
            person.lids = "open"
        run(1.0)
        run(0.6, "left")
        run(0.5)
        run(0.6, "right")
        run(0.5)
        assert [c[2] for c in cur.clicks] == ["left", "right"], cur.clicks
        run(1.2, "both")
        run(0.4)
        assert not eye.active, "closing both eyes must switch the head pointer off"
        run(1.2, "both")
        run(0.4)
        assert eye.active, "... and on again"
        eye2, _, _ = eye_control_for(person, path)
        eye2.set_profile("desk", "side")
        assert eye2.pointer.style == "head" and eye2.gestures.calibrated and np.allclose(eye2.pointer.steer_k, k)
    finally:
        ec.fit_gaze, ec.primary_screen, ec.pixels_per_cm = orig
    return "no gaze model: head range kept (gain x%.2f / x%.2f), winks click, both-eyes switch works, reloads" % tuple(k)


# ---- the real face tracker -----------------------------------------------
def test_face_tracker_takes_any_timestamps():
    """The camera question and the main loop each count frames from their own zero.  MediaPipe
    refuses a timestamp that goes backwards; that once switched eye tracking off at start, and
    the tracker then being garbage-collected hung the whole program."""
    tracker = ec.FaceTracker()
    try:
        blank = np.zeros((720, 1280, 3), np.uint8)
        for ts in (33, 66, 99, 0, 33, 33, 20):
            assert tracker.detect(blank, ts) is None
    finally:
        tracker.close()
    tracker.close()  # a second close must be harmless
    return "timestamps 33, 66, 99, 0, 33, 33, 20 accepted; closing twice is fine"


# ---- everything together -------------------------------------------------
def test_end_to_end(tmp=None):
    import tempfile
    person = Person(seed=21)
    path = Path(tempfile.mkdtemp()) / "eye_profiles.json"
    cur, acts = FakeCursor((100, 100)), []
    orig = ec.primary_screen, ec.pixels_per_cm
    ec.primary_screen, ec.pixels_per_cm = (lambda: person.screen), (lambda: person.ppcm)
    try:
        eye = ec.EyeControl(cur, lambda label, t, fn=None: (acts.append(label), fn and fn()),
                            gc.OneEuro, screen_w=1920, path=path, sound=QUIET, render=False)
        eye.set_profile("test", "front")
        t = 0.0

        def run(secs, target, lids="open", share=0.1):
            nonlocal t
            person.lids = lids
            for _ in range(int(round(secs * FPS))):
                cur.now = t
                eye.update(person.face(target, share), t)
                t += 1 / FPS
            person.lids = "open"

        a, b = person.px(0.25, 0.3), person.px(0.75, 0.7)
        run(2.0, a, "both")
        assert not eye.active and not eye.calibrating, "an uncalibrated blink must not do anything"
        eye.set_active(True, t, why="Key")          # what the B / C key does: no model yet -> calibrate
        assert eye.calibrating
        cal = eye.calibrator
        while eye.calibrating:
            step, ts = cal.step, t - cal.step_t
            if step in cal.paths:
                target, share, person.lids = person.px(*cal.paths[step].at(ts - 0.12)), (0.1 if step == "eyes" else 0.8), "open"
            else:
                target, share = person.px(0.5, 0.5), 0.1
                person.lids = step if step in cal.ASK and ts > 0.6 * ec.CAL_LEAD else "open"
                person.lids = {"down": "down"}.get(person.lids, person.lids)
            cur.now = t
            eye.update(person.face(target, share), t)
            t += 1 / FPS
        person.lids = "open"
        assert eye.active and eye.model is not None, acts
        run(1.0, a)
        d1 = float(np.linalg.norm(cur.target - a))
        assert d1 < 200, "pointer %.0f px from the first look" % d1
        run(1.0, b)
        d2 = float(np.linalg.norm(cur.target - b))
        assert d2 < 200, "pointer %.0f px from the second look" % d2
        before = np.array(cur.target)
        run(0.6, b, "left")
        run(0.5, b)
        assert [c[2] for c in cur.clicks] == ["left"], cur.clicks
        assert float(np.linalg.norm(np.array(cur.clicks[0][1]) - before)) < 3, "click moved off the pointer"
        run(0.6, b, "right")
        run(0.5, b)
        assert [c[2] for c in cur.clicks] == ["left", "right"], cur.clicks
        run(6.0, a, "down")
        assert eye.active, "looking down must not switch the eye pointer off"
        run(0.5, a)
        run(1.2, a, "both")
        assert eye.active, "the switch should wait for the eyes to reopen"
        run(0.4, a)
        assert not eye.active, "a long blink should switch it off"
        n = len(cur.history)
        run(0.5, a)
        run(1.5, b)
        assert len(cur.history) == n, "the pointer moved while the eye pointer was off"
        run(0.6, b, "left")
        assert len(cur.clicks) == 2, "a wink clicked while the eye pointer was off"
        # a second EyeControl reads the saved calibration back
        eye2 = ec.EyeControl(FakeCursor(), lambda *a_, **k: None, gc.OneEuro, screen_w=1920, path=path,
                             sound=QUIET, render=False)
        eye2.set_profile("test", "front")
        assert eye2.model is not None and eye2.gestures.calibrated
        eye2.set_profile("test", "side")
        assert eye2.model is None and not eye2.gestures.calibrated, "front calibration leaked into side"
    finally:
        ec.primary_screen, ec.pixels_per_cm = orig
    return "calibrate, look (%.0f / %.0f px off), wink clicks land on the pointer, look-down ignored, blink off, reload" % (d1, d2)


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    failed = 0
    for name, fn in tests:
        if only and not any(o in name for o in only):
            continue
        try:
            note = fn()
            print("PASS  %-52s %s" % (name, note or ""))
        except AssertionError as exc:
            failed += 1
            print("FAIL  %-52s %s" % (name, exc))
        except Exception as exc:  # a crash is a failure too, and the others should still run
            failed += 1
            import traceback
            print("ERROR %-52s %r" % (name, exc))
            traceback.print_exc()
    total = len([1 for n, _ in tests if not only or any(o in n for o in only)])
    print("\n%d / %d passed" % (total - failed, total))
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
