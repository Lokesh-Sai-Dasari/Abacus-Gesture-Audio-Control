"""Eye tracking for Gesture Control: look to move the pointer, blink and wink to act.

What you do
  * Close BOTH eyes for 0.75 s ........ a tick sounds; open them and the eye pointer switches on
                                        (rising beep) or off (falling beep).  Eyes that stay shut
                                        longer than 2.5 s are not a command.
  * Look somewhere .................... the pointer jumps to where you are looking
  * Turn your head briskly ............ pushes the pointer that way (a quick 5 degrees is about
                                        70 px, 10 degrees about 450 px); slow sway does nothing
  * Close only your LEFT eye .......... left click  (keep it closed for a full second: double click)
  * Close only your RIGHT eye ......... right click
The hands keep working the whole time: the left hand scrolls and switches tabs, and the right
hand still moves and clicks the pointer - which is the way to do fine work.

With the camera at your SIDE the head does the pointing instead ("head" style): turn your head
and the pointer follows like a mouse, nod to move it up and down; slow turns are fine control,
quick turns travel far.  Where you look is not used, since from the side the iris is a few
pixels on a foreshortened eye.  The blink switch and the winks are the same as in front.
G in the preview cycles the style: jump to the look -> follow the look -> head.

Why the eyes are only the coarse part: in a 640-1280 px webcam picture an eye is 15-30 px wide
and the iris moves 2-4 px between the two edges of the screen, so gaze can tell which part of
the screen you are looking at but not which button.  So the pointer jumps to the region you look
at and then holds still (it does not shake while you read near it); the right hand, or a brisk
head turn, takes it the rest of the way.  EYE_STYLE = "gaze" follows the eyes alone instead.

How it knows where you look: a short calibration (follow a moving dot with your eyes, then with
your head, then close both eyes, then each eye) fits a small linear model from head pose and iris
position to a point on the screen, and learns how closed each of your eyes reads.  The model is
saved per desk setup and per camera position (front / side), and every click nudges its offset.

This module never imports gesture_control (that file runs as __main__); what it needs from it -
the shared Cursor, the action logger, the One Euro filter - is handed in.
"""
import collections
import ctypes
import ctypes.wintypes as wt
import json
import logging
import math
import os
import textwrap
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("gesture.eyes")

HERE = Path(__file__).resolve().parent
FACE_MODEL = HERE / "models" / "face_landmarker.task"
EYE_FILE = HERE / "eye_profiles.json"
CAL_WIN = "Gesture Control - eye calibration"

# ---- tuning -------------------------------------------------------------
BLINK_HOLD = 0.75          # s both eyes must stay closed to switch the eye pointer on / off
BLINK_MAX = 2.5            # s: eyes "closed" for longer than this are not a command (typing while
#                            looking down at the keyboard reads almost like closed eyes)
WINK_HOLD = 0.35           # s one eye must stay closed (other open) to click; natural blinks are shorter
WINK_DOUBLE = 1.0          # s: a left wink held this long clicks a second time (double click); 0 = never
REOPEN = 0.15              # s the eyes must be open again before the next blink or wink can count
SETTLE = 0.20              # s after the eyes reopen before the pointer follows them again
BLINK_SMOOTH = 0.6         # per-frame blend of the eye-closed reading (1 = no smoothing)
LEVEL_ON = 0.60            # closed level (0 = your open eye, 1 = your closed eye) that counts as closed
LEVEL_OFF = 0.35           # ... and below which it counts as open again.  Calibration replaces both:
#                            looking down at the keyboard lowers the lids nearly as far as closing
#                            them, so "closed" has to sit above whatever looking down reads for you
LEVEL_ON_RANGE = (0.55, 0.85)
CLICK_REWIND = 0.07        # s before the eye began to close that a wink's click is aimed at
WINK_GAP = 0.30            # closed eye must read this much more closed than the open one
AMBIG_GRACE = 0.35         # s a reading between open and closed may last before the state is "unknown".
#                            Lids take 0.1-0.2 s to travel, so every blink and wink passes through it;
#                            a look down at the keyboard sits in it for seconds, and so starts nothing.
FACE_GRACE = 0.3           # s without a face before everything resets
EYE_MIN_FRAC = 0.011       # an eye narrower than this fraction of the frame width can't be read
EYE_MIN_RATIO = 0.55       # ... nor one this much narrower than the other (hidden behind the nose)

EYE_STYLE = "hybrid"       # "hybrid": the pointer jumps to where you look, the head fine-tunes it
#                            "gaze":   the pointer follows the smoothed gaze, nothing else
GAZE_WINDOW = 0.30         # s of gaze readings a jump is decided on
JUMP_K = 2.5               # jump when you look farther from the pointer than this x the model's error
JUMP_MIN, JUMP_MAX = 0.07, 0.22   # ... but never nearer / farther than these fractions of the screen width
JUMP_SPREAD = 0.6          # the readings must agree to within this x the jump distance (a steady look)
JUMP_HEAD_HOLD = 0.25      # s after a jump that the head is ignored (it follows the eyes and settles)
OFFSCREEN = 0.15           # looks this far outside the screen (fraction of its size) are ignored
HEAD_NUDGE = True          # "hybrid": a brisk head turn pushes the pointer
HEAD_DEAD = 5.0            # deg/s (of the smoothed angle): slower than this the head is just sitting
#                            there.  Measured on a real recording, a head "at rest" wanders ~2 deg
#                            every second, so only a deliberate, brisk turn may count; with these
#                            numbers 5 s of sitting moved the pointer 14 px, a quick 5 deg turn
#                            70 px and a quick 10 deg turn 450 px.
HEAD_GAIN_SLOW = 12.0      # screen px per degree of head turn at HEAD_SPEED_SLOW
HEAD_GAIN_FAST = 60.0      # ... for a quick, big turn (travel)
HEAD_SPEED_SLOW = 8.0      # deg/s at which HEAD_GAIN_SLOW is reached
HEAD_SPEED_FAST = 30.0     # deg/s at or above which HEAD_GAIN_FAST applies
HEAD_MINCUTOFF = 0.4       # One Euro smoothing of the head angles (degrees): the tracker's head
HEAD_BETA = 0.02           # angles jitter by ~0.3 deg from frame to frame
# "head" style, the side camera's default: the head and neck steer the pointer like a mouse.
# Turning moves it, nodding moves it up and down, and how far it goes per degree grows with how
# fast you turn (pointer acceleration): a slow, careful turn places it to a few pixels and a
# quick one crosses the screen.  Gaze plays no part (from the side, the iris is the weak signal);
# blinks and winks work exactly as in the other styles.
STEER_DEAD = 2.5           # deg/s (of the smoothed angle): slower than this the head is resting
STEER_SLOW = 6.0           # deg/s at which STEER_GAIN_SLOW is reached
STEER_FAST = 35.0          # deg/s at or above which STEER_GAIN_FAST applies
STEER_GAIN_SLOW = 8.0      # screen px per degree for slow, careful turns (fine positioning)
STEER_GAIN_FAST = 48.0     # ... for quick ones (travel)
STEER_RANGE = (24.0, 13.0)  # deg of turn / nod that the gains above are made for: following the
#                            calibration dot across ~3/4 of a 1920 px screen at 60 cm.  Calibration
#                            measures your own range, and the gains scale so it spans the screen
STEER_SCALE = (0.5, 2.0)   # ... but never by less / more than this
STEER_MINCUTOFF = 0.5      # One Euro smoothing of the head angles in "head" style; the speed
STEER_BETA = 0.05          # term lifts it during a real turn, so smoothing costs no lag there
STYLES = ("hybrid", "gaze", "head")
FRONT_STYLES = ("hybrid", "gaze")  # front camera: eye tracking (G switches between these)
VIEW_STYLE = {"front": "hybrid", "side": "head"}   # each camera position's style until G picks one
GAZE_MINCUTOFF = 0.35      # One Euro smoothing of the gaze point in "gaze" style (pixels)
GAZE_BETA = 0.002
GAIN_REF_W = 1920          # head gains are for a screen this wide; scaled for others
OFFSET_RATE = 0.3          # how far each click pulls the gaze offset toward what it revealed
OFFSET_MAX = 0.3           # clicks farther than this fraction of the screen from the gaze teach nothing
IRIS_CM = 1.17             # a human iris is 11.7 mm across in everyone: a ruler that is always in view
TRANSLATE = 1.0            # front camera: weight of the correction for sliding sideways in your chair

CAL_HOLD = 1.2             # s the dot waits at its first position
CAL_SWEEP = 3.6            # s per left-right sweep on a 16:9 screen (longer on wider ones)
CAL_STEP = 0.9             # s per move down to the next row
CAL_LEAD = 2.0             # s to read the "close your eyes" instruction
CAL_CLOSE = 2.2            # s the eyes are then kept closed (the beep ends it)
CAL_TAIL = 1.2             # s before the beep that are measured (you have reacted by then)
CAL_MIN_SAMPLES = 150      # frames with a readable face needed to fit a model
CAL_MAX_ERR = 0.15         # a model off by more than this fraction of the screen width is no model
#                            (pure guessing scores about 0.3)
RIDGE = (0.003, 0.03, 0.3)
RING_SIZE = 64             # px across: the ring shown around the pointer while the eye pointer is on
RING_COLOR = (0, 170, 255)  # red, green, blue
LAGS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)   # s the eyes trail the moving dot (plus camera delay)

# How closed an eye is: level = w . (blink, look-down, lid height) + b, scaled so your open eye
# reads 0 and your closed eye 1.  These are stand-ins until calibration has measured your eyes.
DEFAULT_BLINK = {
    "w": {"left": [1.8, 0.0, 0.0], "right": [1.8, 0.0, 0.0]},
    "b": {"left": -0.2, "right": -0.2},
    "on": {"left": LEVEL_ON, "right": LEVEL_ON},      # level that counts as closed
    "off": {"left": LEVEL_OFF, "right": LEVEL_OFF},   # ... and as open again
    "squint": {"left": 0.2, "right": 0.2},   # closed level of the OTHER eye while this one winks
    "wink": {"left": True, "right": True},   # False = this wink can't be told from a blink
    "toggle": True,                          # False = closed eyes can't be told from looking down
    "calibrated": False,
}
LID_FLOOR = (0.05, 0.05, 0.02)  # smallest spread assumed for (blink, look-down, lid height)

# MediaPipe face-mesh points.  A is the eye the model calls "right", B the one it calls "left";
# which of them is *your* left depends on mirroring, so that is decided from the image.
EYE_A = dict(outer=33, inner=133, top=159, bottom=145, iris=(468, 469, 470, 471, 472),
             edge=(469, 471), tag="Right")
EYE_B = dict(outer=263, inner=362, top=386, bottom=374, iris=(473, 474, 475, 476, 477),
             edge=(474, 476), tag="Left")

# Candidate inputs for the gaze model, simplest first; calibration keeps the simplest one that
# predicts held-out stretches of the dot's path as well as the best.
FEATURE_SETS = (
    ("head only", ("yaw", "pitch")),
    ("head + eyes", ("yaw", "pitch", "ax", "ay")),
    ("head + eyes + lids", ("yaw", "pitch", "ax", "ay", "alid")),
    ("head + eye direction", ("yaw", "pitch", "abx", "aby")),
    ("head + near eye", ("yaw", "pitch", "nx", "ny", "nlid")),
    ("head + each eye", ("yaw", "pitch", "lx", "ly", "rx", "ry")),
    ("head + eyes + eye direction", ("yaw", "pitch", "ax", "ay", "abx", "aby")),
    ("head + each eye + lids", ("yaw", "pitch", "lx", "ly", "rx", "ry", "llid", "rlid")),
)
# Smallest spread each input is assumed to have.  An input that barely moved during calibration
# would otherwise be blown up to unit size and any chance correlation would explode in use.
SCALE_FLOOR = {"yaw": 0.05, "pitch": 0.05, "lid": 0.03, "b": 0.1, "": 0.03}

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32")
user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
user32.FindWindowW.restype = wt.HWND
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.GetDC.argtypes = [wt.HWND]
user32.GetDC.restype = wt.HDC
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
gdi32.GetDeviceCaps.argtypes = [wt.HDC, ctypes.c_int]


def primary_screen():
    """(left, top, width, height) of the primary monitor in physical pixels."""
    return 0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def pixels_per_cm():
    """Pixels per centimetre of the primary monitor, from the size it reports."""
    try:
        hdc = user32.GetDC(None)
        mm, px = gdi32.GetDeviceCaps(hdc, 4), gdi32.GetDeviceCaps(hdc, 8)  # HORZSIZE, HORZRES
        user32.ReleaseDC(None, hdc)
        ppcm = px / (mm / 10.0)
        if 15.0 <= ppcm <= 150.0:
            return ppcm
    except Exception:
        pass
    return 40.0


def beep(*notes):
    """Play (frequency Hz, length ms) notes without holding up the camera loop."""
    def run():
        try:
            import winsound
            for f, ms in notes:
                winsound.Beep(int(f), int(ms))
        except Exception:
            pass
    threading.Thread(target=run, daemon=True).start()


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---- the face, one frame ------------------------------------------------
class Eye:
    """One eye, measured in the mirrored image (pixels)."""

    def __init__(self, px, blend, spec, frame_w):
        o, i = px[spec["outer"]], px[spec["inner"]]
        axis = i - o
        self.width = float(np.linalg.norm(axis)) or 1e-6
        self.centre = (o + i) / 2
        self.iris_pt = px[list(spec["iris"])].mean(axis=0)  # 5 points: steadier than the centre alone
        self.iris_px = float(np.linalg.norm(px[spec["edge"][0]] - px[spec["edge"][1]]))
        # Iris position inside the eye, in eye widths, along the image axes (x right, y down).
        self.off = (self.iris_pt - self.centre) / self.width
        a = axis / self.width
        up = np.array([a[1], -a[0]])
        if up[1] > 0:
            up = -up
        # The upper lid follows the gaze up and down, and is far easier to see than the iris.
        self.lid = float(np.dot(px[spec["top"]] - self.centre, up)) / self.width
        tag = spec["tag"]
        self.blink = float(blend.get("eyeBlink" + tag, 0.0))
        # the three lid readings a closed eye is recognised from (see EyeGestures)
        self.x = np.array([self.blink, float(blend.get("eyeLookDown" + tag, 0.0)), self.lid])
        self._look = (float(blend.get("eyeLookIn" + tag, 0.0)) - float(blend.get("eyeLookOut" + tag, 0.0)),
                      float(blend.get("eyeLookDown" + tag, 0.0)) - float(blend.get("eyeLookUp" + tag, 0.0)))
        self.look = self._look  # x is re-signed by Face once it knows which side this eye is on
        self.reliable = True
        self.corners = (o, i)


class Face:
    """The face in one mirrored frame: as in a mirror, your right eye is on the right."""

    def __init__(self, pts, blend, matrix, w, h):
        self.w, self.h = w, h
        px = pts[:, :2] * (w, h)
        a, b = Eye(px, blend, EYE_A, w), Eye(px, blend, EYE_B, w)
        self.left, self.right = (a, b) if a.centre[0] <= b.centre[0] else (b, a)
        # "in" is toward the nose: for your left eye that is toward your right (+x), for your
        # right eye toward your left.
        self.left.look = (self.left._look[0], self.left._look[1])
        self.right.look = (-self.right._look[0], self.right._look[1])
        big = max(self.left.width, self.right.width)
        for e in (self.left, self.right):
            e.reliable = e.width >= EYE_MIN_FRAC * w and e.width >= EYE_MIN_RATIO * big
        # Head pose from the face's own z axis (out of the nose) in camera coordinates
        # (x right in the mirrored view, y up, z toward the camera).
        if matrix is not None:
            f = np.asarray(matrix, dtype=np.float64)[:3, 2]
            self.yaw = math.atan2(f[0], f[2])                       # + = turned to your right
            self.pitch = -math.atan2(f[1], math.hypot(f[0], f[2]))  # + = tipped down
            self.dist_cm = float(-np.asarray(matrix)[2, 3])
        else:
            self.yaw = self.pitch = 0.0
            self.dist_cm = None
        self.mid = (self.left.centre + self.right.centre) / 2 / w  # frame-width units, both axes
        near = self.left if self.left.width >= self.right.width else self.right
        self.iris = near.iris_px / w
        self.nose = px[1]


def face_features(face, near="left"):
    """Every input the gaze model may use, by name (see FEATURE_SETS)."""
    le, re = face.left, face.right
    wl = le.width if le.reliable else 0.0
    wr = re.width if re.reliable else 0.0
    if wl + wr <= 0:
        wl = wr = 1.0
    kl, kr = wl / (wl + wr), wr / (wl + wr)
    n = le if near == "left" else re
    return {
        "yaw": face.yaw, "pitch": face.pitch,
        "lx": float(le.off[0]), "ly": float(le.off[1]), "rx": float(re.off[0]), "ry": float(re.off[1]),
        "ax": float(kl * le.off[0] + kr * re.off[0]), "ay": float(kl * le.off[1] + kr * re.off[1]),
        "llid": le.lid, "rlid": re.lid, "alid": kl * le.lid + kr * re.lid,
        "abx": kl * le.look[0] + kr * re.look[0], "aby": kl * le.look[1] + kr * re.look[1],
        "nx": float(n.off[0]), "ny": float(n.off[1]), "nlid": n.lid,
    }


def _floor(name):
    if name in ("yaw", "pitch"):
        return SCALE_FLOOR[name]
    if name.endswith("lid"):
        return SCALE_FLOOR["lid"]
    if name.startswith("ab"):
        return SCALE_FLOOR["b"]
    return SCALE_FLOOR[""]


class FaceTracker:
    """MediaPipe FaceLandmarker in video mode.  Call detect() from one thread only."""

    def __init__(self, model=FACE_MODEL):
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.last_ts = -1

    def detect(self, rgb, ts_ms):
        """rgb: the mirrored frame.  Returns a Face, or None when no face is in view."""
        from mediapipe import Image, ImageFormat
        # Video mode refuses a timestamp that is not later than the last one, and callers
        # (the camera question, then the main loop) each count from their own zero.
        self.last_ts = ts_ms = max(int(ts_ms), self.last_ts + 1)
        res = self.landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=rgb), ts_ms)
        if not res.face_landmarks:
            return None
        pts = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]], dtype=np.float64)
        if len(pts) < 478:
            return None  # a model without iris points
        blend = ({c.category_name: c.score for c in res.face_blendshapes[0]}
                 if res.face_blendshapes else {})
        mats = res.facial_transformation_matrixes
        matrix = np.array(mats[0]) if mats is not None and len(mats) else None
        return Face(pts, blend, matrix, rgb.shape[1], rgb.shape[0])

    def close(self):
        """Always call this before letting go of a FaceTracker.  MediaPipe's own __del__ closes
        through a thread pool; left to the garbage collector it can run in the middle of the
        hand tracker's call into *its* pool, take the same lock twice and hang the program."""
        try:
            self.landmarker.close()
        except Exception:
            log.exception("closing the face tracker")


# ---- blinks and winks ---------------------------------------------------
class EyeGestures:
    """Turns the two eye-closed readings into events:
      "armed"   both eyes have been closed for BLINK_HOLD (a tick tells you: open them now)
      "toggle"  ... and opened again before BLINK_MAX
      "left"    left eye closed alone for WINK_HOLD        ("double" if still closed at WINK_DOUBLE)
      "right"   right eye closed alone for WINK_HOLD
    A gesture only counts if it starts from open eyes, so a blink that opens one eye first is
    not a wink, and a natural blink (far shorter than either hold) is nothing at all."""

    def __init__(self, cfg=None):
        self.cfg = json.loads(json.dumps(DEFAULT_BLINK))
        for k, v in (cfg or {}).items():
            if k in self.cfg:
                if isinstance(self.cfg[k], dict):
                    self.cfg[k].update(v)
                else:
                    self.cfg[k] = v
        self.calibrated = bool(self.cfg["calibrated"])
        self.reset()

    def reset(self):
        self.s = {"left": None, "right": None}  # smoothed readings
        self.level = {"left": 0.0, "right": 0.0}
        self.state, self.since = "?", 0.0
        self.raw_t = self.seen_t = float("-inf")
        self.armed = False       # the eyes have been open long enough for a new gesture
        self.kind = None         # the gesture in progress: "BOTH" / "LEFT" / "RIGHT" / "X" (spoiled)
        self.kind_t, self.fired = 0.0, 0
        self.calm_t = None       # last moment both eyes were plainly open
        self.winks_ok = False    # both eyes are readable, so one can be told from two
        self.rel = {"left": False, "right": False}
        self.widths = {"left": None, "right": None}

    def _classify(self, face):
        cfg = self.cfg
        rel = {}
        for side in ("left", "right"):
            e = getattr(face, side)
            w = self.widths[side]
            self.widths[side] = w = e.width if w is None else w + 0.1 * (e.width - w)
            raw = float(np.dot(cfg["w"][side], e.x)) + cfg["b"][side]
            s = self.s[side]
            self.level[side] = self.s[side] = raw if s is None else s + BLINK_SMOOTH * (raw - s)
        big = max(self.widths.values())
        for side in ("left", "right"):
            rel[side] = (self.widths[side] >= EYE_MIN_FRAC * face.w
                         and self.widths[side] >= EYE_MIN_RATIO * big)
        L, R = self.level["left"], self.level["right"]
        self.winks_ok = rel["left"] and rel["right"]
        self.rel = rel
        if not (rel["left"] or rel["right"]):
            return "?"
        on, off = cfg["on"], cfg["off"]
        if not self.winks_ok:  # one eye hidden (side view): only "closed" and "open" can be told
            side = "left" if rel["left"] else "right"
            x = self.level[side]
            return "BOTH" if x >= on[side] else "OPEN" if x < off[side] else None
        for side, other, a, b in (("left", "right", L, R), ("right", "left", R, L)):
            if not cfg["wink"][side]:
                continue
            # the open eye may squint, but must stay short of halfway from its squint to closed
            other_max = min(max((cfg["squint"][side] + on[other]) / 2, off[other]), on[other])
            if a >= on[side] and b < other_max and a - b >= WINK_GAP:
                return side.upper()
        if L >= on["left"] and R >= on["right"]:
            return "BOTH"
        if L < off["left"] and R < off["right"]:
            return "OPEN"
        return None

    def update(self, face, t):
        if face is None:
            if t - self.seen_t > FACE_GRACE and self.state != "?":
                self.reset()
            return []
        self.seen_t = t
        raw = self._classify(face)
        if raw is None:  # in between: keep the current state for a moment
            raw = self.state if t - self.raw_t <= AMBIG_GRACE else "?"
        else:
            self.raw_t = t
        if raw != self.state:
            self.state, self.since = raw, t
        if self.state == "OPEN" and not self._lids_low():
            self.calm_t = t
        events, st = [], self.state
        if st == "OPEN":
            if self.kind == "BOTH" and self.fired == 1 and self.since - self.kind_t <= BLINK_MAX:
                events.append("toggle")
            self.kind = None
            if not self.armed and t - self.since >= REOPEN:
                self.armed = True
        elif st == "?":
            self.kind = "X" if self.kind else None
            self.armed = False
        else:
            if self.kind is None:
                if self.armed:
                    self.kind, self.kind_t, self.fired = st, self.since, 0
                else:
                    self.kind = "X"
                self.armed = False
            elif st != self.kind:
                if st == "BOTH" and self.kind in ("LEFT", "RIGHT") and self.fired == 0:
                    self.kind, self.kind_t = "BOTH", t  # one eye led a blink: count from here
                else:
                    self.kind = "X"  # e.g. a blink that opens one eye first: not a wink
            if self.kind == st:
                held = t - self.kind_t
                if st == "BOTH":
                    if self.fired == 0 and held >= BLINK_HOLD and self.cfg["toggle"]:
                        self.fired = 1
                        events.append("armed")
                elif self.fired == 0 and held >= WINK_HOLD:
                    self.fired = 1
                    events.append(st.lower())
                elif st == "LEFT" and self.fired == 1 and WINK_DOUBLE and held >= WINK_DOUBLE:
                    self.fired = 2
                    events.append("double")
        return events

    def busy(self, t):
        """True while the eyes are closing, closed or only just open again: the gaze
        readings are worthless then, so the pointer holds still."""
        return self.state != "OPEN" or t - self.since < SETTLE or self._lids_low()

    def _lids_low(self):
        return any(self.rel[s] and self.level[s] >= self.cfg["off"][s] for s in ("left", "right"))


# ---- the gaze model -----------------------------------------------------
class GazeModel:
    """Linear map from a face's inputs to a point on the screen (plus, with the camera in
    front, a correction for sliding sideways: your eyes moving 1 cm right moves what you
    look at 1 cm right, and the iris gives the scale)."""

    def __init__(self, d):
        self.d = d
        self.names = tuple(d["names"])
        self.mean = np.array(d["mean"], dtype=np.float64)
        self.scale = np.array(d["scale"], dtype=np.float64)
        self.W = np.array(d["W"], dtype=np.float64)       # (inputs, 2)
        self.b = np.array(d["b"], dtype=np.float64)
        self.near = d.get("near", "left")
        self.screen = tuple(d["screen"])
        self.err_px = float(d.get("err_px", 150.0))
        self.translate = bool(d.get("translate", False))
        self.mid0 = np.array(d.get("mid0", (0.5, 0.3)), dtype=np.float64)
        self.iris0 = float(d.get("iris0", 0.01))
        self.ppcm = float(d.get("ppcm", 40.0))
        self.nudge = tuple(d.get("nudge", (1, 1)))

    def shift(self, mid):
        """Screen shift (fractions of its width, height) for the eyes having moved in the image."""
        if not self.translate:
            return np.zeros(2)
        cm = (np.asarray(mid) - self.mid0) / max(self.iris0, 1e-6) * IRIS_CM
        return cm * self.ppcm * TRANSLATE / np.array(self.screen[2:], dtype=np.float64)

    def predict_uv(self, face):
        f = face_features(face, self.near)
        x = (np.array([f[n] for n in self.names]) - self.mean) / self.scale
        return x @ self.W + self.b + self.shift(face.mid)

    def predict(self, face):
        """Screen pixel being looked at, or None when the look is well off the screen."""
        uv = self.predict_uv(face)
        if not np.all(np.isfinite(uv)) or np.any(uv < -OFFSCREEN) or np.any(uv > 1 + OFFSCREEN):
            return None
        uv = np.clip(uv, 0.0, 1.0)
        left, top, w, h = self.screen
        return np.array([left + uv[0] * (w - 1), top + uv[1] * (h - 1)])


def not_blinking(times, blink, rise=0.15, pad=0.07):
    """Mask of frames that are not part of a natural blink.

    A blink is a short rise of the blink reading above the eye's own recent level - "recent"
    because looking at the bottom of the screen lowers the lids too, for as long as you look
    there.  Frames just before and after a flagged one go as well (the lids are still moving)."""
    times, blink = np.asarray(times, dtype=np.float64), np.asarray(blink, dtype=np.float64)
    if len(times) == 0:
        return np.zeros(0, bool)
    base = np.array([np.median(blink[np.abs(times - x) <= 0.75]) for x in times])
    hot = times[blink - base >= rise]
    if len(hot) == 0:
        return np.ones(len(times), bool)
    return np.array([np.min(np.abs(hot - x)) > pad for x in times])


def _ridge(X, Y, lam):
    """Ridge regression of centred Y on standardised X; returns (W, b)."""
    b = Y.mean(axis=0)
    A = X.T @ X + lam * len(X) * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ (Y - b)), b


def fit_gaze(samples, paths, screen, view, ppcm):
    """Fit a GazeModel to calibration samples.

    samples: dicts {phase, t, f (face_features with near=left), fr (same with near=right),
             mid, iris, wl, wr};  paths: {phase: DotPath};  screen: (left, top, w, h).
    Returns (model dict, report dict); raises ValueError with a message for the user."""
    if len(samples) < CAL_MIN_SAMPLES:
        raise ValueError("I could not see your face for long enough (%d frames)." % len(samples))
    if all("blink" in s for s in samples):
        # Frames caught mid-blink say nothing about gaze.  A blink is a short rise above the
        # eye's own recent level ("recent" because the bottom rows lower the lids as well).
        calm = not_blinking([s["t"] + (1000 if s["phase"] == "head" else 0) for s in samples],
                            [s["blink"] for s in samples])
        if calm.sum() >= CAL_MIN_SAMPLES:
            samples = [s for s, c in zip(samples, calm) if c]
    sw, sh = float(screen[2]), float(screen[3])
    near = "left" if np.mean([s["wl"] for s in samples]) >= np.mean([s["wr"] for s in samples]) else "right"
    feats = [s["f"] if near == "left" else s["fr"] for s in samples]
    t = np.array([s["t"] for s in samples])
    phase = np.array([s["phase"] for s in samples])
    mid = np.array([s["mid"] for s in samples])
    eyes_phase = phase == "eyes"
    base = eyes_phase if eyes_phase.sum() >= 30 else np.ones(len(samples), bool)
    mid0, iris0 = mid[base].mean(axis=0), float(np.median([s["iris"] for s in samples]))
    translate = view == "front"
    shift = ((mid - mid0) / max(iris0, 1e-6) * IRIS_CM * ppcm * TRANSLATE / (sw, sh)
             if translate else np.zeros((len(samples), 2)))
    # Folds: one-second stretches dealt out in turn, so a held-out stretch has no neighbours
    # in the training set and every fold covers the whole screen.
    order = np.zeros(len(samples), int)
    for i, ph in enumerate(("eyes", "head")):
        order[phase == ph] = i * 1000
    fold = (order + np.floor(t).astype(int)) % 5
    px = np.array([sw, sh])

    def targets(lag):
        return np.array([paths[p].at(tt - lag) for p, tt in zip(phase, t)])

    def design(names):
        X = np.array([[f[n] for n in names] for f in feats], dtype=np.float64)
        mean = X.mean(axis=0)
        scale = np.maximum(X.std(axis=0), [_floor(n) for n in names])
        return (X - mean) / scale, mean, scale

    def cv_error(Xs, Y, lam, keep):
        err = np.zeros(len(Y))
        for k in range(5):
            tr, te = keep & (fold != k), fold == k
            if tr.sum() < 20 or not te.any():
                continue
            W, b = _ridge(Xs[tr], Y[tr], lam)
            err[te] = np.linalg.norm((Xs[te] @ W + b - Y[te]) * px, axis=1)
        return err

    results, best = [], None
    keep_all = np.ones(len(samples), bool)
    for lag in LAGS:
        Y = targets(lag) - shift
        for name, names in FEATURE_SETS:
            Xs, mean, scale = design(names)
            for lam in RIDGE:
                err = cv_error(Xs, Y, lam, keep_all)
                # robust score: a few blink frames shouldn't decide the model
                score = float(np.sqrt(np.mean(np.minimum(err, np.percentile(err, 95)) ** 2)))
                results.append((score, name, names, lam, lag))
                if best is None or score < best[0]:
                    best = (score, name, names, lam, lag)
    lag = best[4]
    per_set = {}
    for score, name, names, lam, lg in results:
        if lg == lag and (name not in per_set or score < per_set[name][0]):
            per_set[name] = (score, names, lam)
    # the simplest set within 4% of the best one at this lag
    chosen = next((n, v) for n, v in ((n, per_set[n]) for n, _ in FEATURE_SETS)
                  if v[0] <= 1.04 * best[0])
    name, (score, names, lam) = chosen
    Y = targets(lag) - shift
    Xs, mean, scale = design(names)
    W, b = _ridge(Xs, Y, lam)
    res = np.linalg.norm((Xs @ W + b - Y) * px, axis=1)
    keep = res <= max(2.5 * 1.4826 * float(np.median(res)), 1.0)  # drop blinks and look-aways
    if keep.sum() >= CAL_MIN_SAMPLES // 2:
        W, b = _ridge(Xs[keep], Y[keep], lam)
        err = cv_error(Xs, Y, lam, keep)[keep]
        score = float(np.sqrt(np.mean(err ** 2)))
    head = fit_head(samples, paths, lag)
    nudge, moved = head["nudge"], head["moved"]
    if score > CAL_MAX_ERR * sw:
        raise ValueError("I could not link your eyes and head to the dot (off by about %.0f px). "
                         "Light on your face and following the dot closely both help." % score)
    model = {
        "set": name, "names": list(names), "mean": mean.tolist(), "scale": scale.tolist(),
        "W": W.tolist(), "b": b.tolist(), "lag": lag, "ridge": lam, "near": near,
        "screen": list(screen), "err_px": round(score, 1), "translate": translate,
        "mid0": mid0.tolist(), "iris0": iris0, "ppcm": ppcm, "nudge": nudge, "view": view,
    }
    report = {
        "err_px": score, "err_cm": score / ppcm, "set": name, "lag": lag, "n": int(keep.sum()),
        "dropped": int((~keep).sum()), "head_moved_deg": moved, "head": head,
        "sets": {n: round(v[0], 1) for n, v in per_set.items()},
    }
    return model, report


def fit_head(samples, paths, lag=0.15):
    """What the head did while it followed the dot (the "head" step of calibration).

    Returns {"nudge": [sx, sy], "moved": [yaw deg, pitch deg], "ok": bool}: sx / sy are -1 where
    this camera reports a head angle the other way round, moved is how far you turned and nodded
    to cover the dot's path (5th to 95th percentile), and ok says there was enough of it to go on.
    It needs no gaze model, so the "head" style works even where gaze can't be fitted."""
    hs = [s for s in samples if s["phase"] == "head"]
    nudge, moved = [1, 1], [0.0, 0.0]
    if len(hs) < 30:
        return {"nudge": nudge, "moved": moved, "ok": False}
    Yh = np.array([paths["head"].at(s["t"] - lag) for s in hs])
    for i, n in enumerate(("yaw", "pitch")):
        v = np.array([s["f"][n] for s in hs])
        moved[i] = float(np.degrees(np.percentile(v, 95) - np.percentile(v, 5)))
        if v.std() > 1e-6 and Yh[:, i].std() > 1e-6:
            c = float(np.corrcoef(v, Yh[:, i])[0, 1])
            if c < -0.4:
                nudge[i] = -1  # this camera reports the head angle the other way round
    return {"nudge": nudge, "moved": moved, "ok": moved[0] >= 4.0 and moved[1] >= 2.0}


def steer_scale(moved):
    """Per-axis gain factor for the "head" style from the head range calibration measured."""
    if not moved:
        return np.ones(2)
    k = [ref / m if m > 1e-3 else 1.0 for ref, m in zip(STEER_RANGE, moved)]
    return np.clip(np.array(k, dtype=np.float64), *STEER_SCALE)


def fit_blink(rec):
    """Learn how closed each eye is from calibration recordings.

    rec maps a step to {side: [lid readings (blink, look-down, lid height), ...]}:
      "open"  following the dot (the whole screen, so the bottom rows too)
      "down"  looking down at the keyboard - the thing most easily mistaken for closed eyes
      "both"  both eyes closed;  "left" / "right"  winking that eye
    Returns (cfg, notes): notes are plain sentences about anything that could not be learned."""
    cfg, notes = json.loads(json.dumps(DEFAULT_BLINK)), []
    level = {}
    for side in ("left", "right"):
        o, c, d = (np.asarray(rec.get(k, {}).get(side, ()), dtype=np.float64).reshape(-1, 3)
                   for k in ("open", "both", "down"))
        if len(o) < 20 or len(c) < 8:
            cfg["wink"][side] = False
            level[side] = None
            notes.append("The camera can't see your %s eye well enough from this angle." % side if len(o) < 20
                         else "I did not see your %s eye close." % side)
            continue
        # The direction that best splits closed from its nearest look-alike (looking down;
        # failing that, the lowest lids seen while following the dot), each reading weighed
        # by how steady it is.
        n = d if len(d) >= 8 else o[np.argsort(o[:, 0])[-max(8, len(o) // 4):]]
        var = (c.var(axis=0) + n.var(axis=0)) / 2 + np.square(LID_FLOOR)
        w = (c.mean(axis=0) - n.mean(axis=0)) / var
        lo, hi = float(np.median(o @ w)), float(np.median(c @ w))
        if hi - lo < 1e-6:
            cfg["wink"][side] = False
            level[side] = None
            notes.append("Your %s eye looks the same open and closed from here." % side)
            continue
        w = w / (hi - lo)
        b = -lo / (hi - lo)
        cfg["w"][side], cfg["b"][side] = [float(v) for v in w], float(b)
        level[side] = lambda x, w=w, b=b: np.asarray(x, dtype=np.float64).reshape(-1, 3) @ w + b
        top = float(np.percentile(level[side](o), 98))     # lowest the lids get on the screen
        down = float(np.median(level[side](d))) if len(d) >= 8 else top
        ceiling = max(top, down)
        on = min(max((ceiling + 1.0) / 2, LEVEL_ON_RANGE[0]), LEVEL_ON_RANGE[1])
        cfg["on"][side] = on
        cfg["off"][side] = min(max(LEVEL_OFF, top + 0.08), on - 0.12)
        cfg.setdefault("seen", {})[side] = {"screen": round(top, 2), "down": round(down, 2)}
        if ceiling > 0.8:
            notes.append("Looking down reads almost like closing your %s eye (%.0f%%)." % (side, 100 * ceiling))
    ok = [s for s in ("left", "right") if level[s] is not None]
    cfg["calibrated"] = bool(ok)
    seen = cfg.get("seen", {})
    if not ok or all(max(seen[s].values()) > 0.8 for s in ok):
        cfg["toggle"] = False
        notes.append("Closed eyes can't be told from looking down here, so the blink switch is off: "
                     "press B in the preview to switch the eye pointer on and off.")
    for side, other in (("left", "right"), ("right", "left")):
        if level[side] is None or level[other] is None:
            cfg["wink"][side] = False  # one eye can't be told from two without seeing both
            continue
        mine, theirs = (rec.get(side, {}).get(k, ()) for k in (side, other))
        if len(mine) < 8 or len(theirs) < 8:
            cfg["wink"][side] = False
            notes.append("No %s wink recorded, so the %s wink is off." % (side, side))
            continue
        a, b = float(np.median(level[side](mine))), float(np.median(level[other](theirs)))
        if a >= cfg["on"][side] + 0.05 and a - b >= WINK_GAP + 0.1 and b < cfg["on"][other]:
            cfg["squint"][side] = float(min(max(b, 0.0), 0.7))
        else:
            cfg["wink"][side] = False
            notes.append("Your %s wink is too hard to tell from a blink (that eye %.0f%% closed, the "
                         "other %.0f%%), so it is off." % (side, 100 * a, 100 * b))
    return cfg, notes


# ---- calibration --------------------------------------------------------
class DotPath:
    """A dot path through way-points, easing in and out of every corner (eyes follow a dot
    that slows into its turns far better than one that reverses at full speed)."""

    def __init__(self, pts, durations, hold=CAL_HOLD):
        self.pts = [np.array(p, dtype=np.float64) for p in pts]
        self.durations, self.hold = list(durations), hold
        self.total = hold + sum(durations)

    def at(self, t):
        t -= self.hold
        if t <= 0:
            return self.pts[0]
        for a, b, d in zip(self.pts, self.pts[1:], self.durations):
            if t < d:
                return a + (b - a) * smoothstep(t / d)
            t -= d
        return self.pts[-1]


def eyes_path(aspect):
    mx, rows = 0.06, (0.08, 0.36, 0.64, 0.92)
    sweep = CAL_SWEEP * min(max(aspect / (16 / 9), 1.0), 1.5)
    pts, x = [], mx
    for v in rows:
        pts += [(x, v), (1 - x, v)]
        x = 1 - x
    durations = [sweep if i % 2 == 0 else CAL_STEP for i in range(len(pts) - 1)]
    return DotPath(pts, durations)


def head_path(aspect):
    k = min(max(aspect / (16 / 9), 1.0), 1.5)
    pts = [(0.5, 0.5), (0.12, 0.14), (0.88, 0.14), (0.88, 0.86), (0.12, 0.86), (0.12, 0.14), (0.5, 0.5)]
    return DotPath(pts, [1.6, 2.2 * k, 1.6, 2.2 * k, 1.6, 1.6], hold=0.8)


class GazeCalibrator:
    """Full-screen calibration, driven one camera frame at a time by update().

    Steps: follow the dot with the eyes, follow it with the head, look down at the keyboard,
    close both eyes, close the left eye, close the right eye.  `result` is then
    (model, blink cfg, report, notes), or `error` says why not.  render=False runs it without
    a window (tests)."""

    STEPS = ("intro", "eyes", "head_intro", "head", "down", "both", "left", "right", "done")
    # From the side the head does all the pointing, so there is nothing to learn about gaze.
    SIDE_STEPS = ("intro", "head", "down", "both", "left", "right", "done")
    ASK = {  # step: (number, what to do, what "it" is)
        "down": (3, "Look DOWN at your keyboard", "looking down"),
        "both": (4, "Close BOTH eyes", "them closed"),
        "left": (5, "Close only your LEFT eye", "it closed"),
        "right": (6, "Close only your RIGHT eye", "it closed"),
    }

    def __init__(self, view, t, screen=None, ppcm=None, render=True, sound=beep):
        self.view, self.render, self.sound = view, render, sound
        self.steps = self.SIDE_STEPS if view == "side" else self.STEPS
        self.screen = screen or primary_screen()
        self.ppcm = ppcm or pixels_per_cm()
        aspect = self.screen[2] / max(self.screen[3], 1)
        self.paths = {"eyes": eyes_path(aspect), "head": head_path(aspect)}
        self.step_i, self.step_t = 0, t
        self.samples = []
        # lid readings per step and eye: {"open": {"left": [...], "right": [...]}, "down": ...}
        self.lids = {k: {"left": [], "right": []} for k in ("open",) + tuple(self.ASK)}
        self.open_t = {"left": [], "right": []}
        self.result = self.error = None
        self.finished = self.cancelled = False
        self.report_until = None
        self.lines = []
        self.rect = None  # where the drawing really lands on the screen, once the window is up
        self.shown = False
        self.face_seen = 0
        if render:
            self._open_window()

    # -- window
    def _open_window(self):
        left, top, w, h = self.screen
        self.k = 2 if w > 2000 else 1  # draw big screens at half size; the window stretches it
        self.canvas = np.zeros((h // self.k, w // self.k, 3), np.uint8)
        cv2.namedWindow(CAL_WIN, cv2.WINDOW_NORMAL)
        cv2.moveWindow(CAL_WIN, left, top)
        cv2.setWindowProperty(CAL_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        try:
            cv2.setWindowProperty(CAL_WIN, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass

    def _client_rect(self):
        """Where the drawing really lands on the screen: (left, top, width, height)."""
        hwnd = user32.FindWindowW(None, CAL_WIN)
        if not hwnd:
            return self.screen
        rc, pt = wt.RECT(), wt.POINT(0, 0)
        user32.GetClientRect(hwnd, ctypes.byref(rc))
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        if rc.right <= 0 or rc.bottom <= 0:
            return self.screen
        return pt.x, pt.y, rc.right, rc.bottom

    def close(self):
        if self.render and not self.finished:
            try:
                cv2.destroyWindow(CAL_WIN)
            except cv2.error:
                pass
        self.finished = True

    def cancel(self):
        self.cancelled = True
        self.error = "Eye calibration cancelled."
        self.close()

    # -- steps
    @property
    def step(self):
        return self.steps[self.step_i]

    def _duration(self):
        s = self.step
        if s == "intro":
            return 6.0
        if s == "head_intro":
            return 3.5
        if s in self.paths:
            return self.paths[s].total
        if s in self.ASK:
            return CAL_LEAD + CAL_CLOSE
        return 0.0

    def update(self, face, t):
        """Advance by one frame.  Returns True while calibration is still running."""
        if self.finished:
            return False
        if self.step == "done":
            if t >= self.report_until:
                self.close()
                return False
            self._draw(t)
            return True
        ts = t - self.step_t
        s = self.step
        if face is not None:
            self.face_seen += 1
            le, re = face.left, face.right
            if s in self.paths:
                if ts > self.paths[s].hold + 0.3:
                    near = le if le.width >= re.width else re
                    self.samples.append({
                        "phase": s, "t": ts, "f": face_features(face, "left"),
                        "fr": face_features(face, "right"), "mid": np.array(face.mid),
                        "iris": face.iris, "wl": le.width, "wr": re.width, "blink": near.blink})
                    for side, e in (("left", le), ("right", re)):
                        if e.reliable:
                            self.lids["open"][side].append(e.x)
                            self.open_t[side].append(t)
            elif s in self.ASK and ts >= CAL_LEAD + CAL_CLOSE - CAL_TAIL:
                for side, e in (("left", le), ("right", re)):
                    if e.reliable:
                        self.lids[s][side].append(e.x)
        if ts >= self._duration():
            if s in self.ASK:
                self.sound((1000, 160))
            self.step_i += 1
            self.step_t = t
            if self.step == "done":
                self._finish(t)
        self._draw(t)
        return True

    def _finish(self, t):
        gaze_error = None
        try:
            if self.view == "side":  # head movement only from the side: gaze is never fitted
                raise ValueError("side view: the head steers the pointer")
            model, report = fit_gaze(self.samples, self.paths, self.rect or self.screen, self.view,
                                     self.ppcm)
        except ValueError as exc:
            # No gaze model - but the head and the eyelids may still have been measured, and
            # they are all the "head" style needs (from the side, gaze is the likely failure).
            gaze_error, model = str(exc), None
            head = fit_head(self.samples, self.paths)
            report = {"err_px": None, "err_cm": None, "set": None, "head": head,
                      "head_moved_deg": head["moved"], "gaze_error": gaze_error}
        for side in ("left", "right"):  # natural blinks while following the dot aren't "open"
            xs = self.lids["open"][side]
            keep = not_blinking(self.open_t[side], [x[0] for x in xs])
            self.lids["open"][side] = [x for x, k in zip(xs, keep) if k]
        cfg, notes = fit_blink(self.lids)
        if model is None and (self.view != "side" or not (report["head"]["ok"] and cfg["calibrated"])):
            self.error = gaze_error
            self.lines = ["Calibration did not work.", self.error, "Press C in the preview to try again."]
            self.report_until = t + 8.0
            log.warning("eye calibration failed: %s", self.error)
            return
        self.result = (model, cfg, report, notes)
        winks = [n for n in ("left", "right") if cfg["wink"][n]]
        mv = report["head_moved_deg"]
        if model is None:
            first = ["Done.  The HEAD pointer is ON.",
                     "Your head covered the dot in %.0f deg across and %.0f deg down." % tuple(mv)]
            log.info("side calibration: head range and blinks learned (head style)")
        else:
            px, cm = report["err_px"], report["err_cm"]
            first = ["Done.  The eye pointer is ON.",
                     "Where you look is known to about %.0f px (%.1f cm).  Model: %s." % (px, cm, report["set"])]
        how = ("Turn your head to move the pointer, nod to move it up and down: slow = fine, quick = far."
               if model is None or VIEW_STYLE.get(self.view) == "head" else
               "Look at something and the pointer jumps there.  Your right hand (or a brisk head turn) does the fine work.")
        self.lines = first + [
            how,
            ("Close the LEFT eye = click.  Close the RIGHT eye = right click." if len(winks) == 2 else
             "Left wink = click; right click by hand." if winks == ["left"] else
             "Right wink = right click; click by hand." if winks == ["right"] else
             "Winks are off: click with your right hand (lift the middle finger)."),
            ("Close both eyes for about a second, then open them = eye pointer off / on." if cfg["toggle"] else
             "Press B in the preview = eye pointer off / on."),
        ] + notes
        self.report_until = t + 9.0 + 2.5 * len(notes)
        if model is not None:
            log.info("eye calibration (%s): %.0f px = %.1f cm, model '%s', lag %.2f s, %d frames "
                     "(%d dropped), head moved %.0f x %.0f deg; per model %s",
                     self.view, px, cm, report["set"], report["lag"], report["n"], report["dropped"],
                     report["head_moved_deg"][0], report["head_moved_deg"][1], report["sets"])
        log.info("eye closing: on %s, off %s, seen %s, winks %s, toggle %s; notes %s",
                 {k: round(v, 2) for k, v in cfg["on"].items()},
                 {k: round(v, 2) for k, v in cfg["off"].items()}, cfg.get("seen"), cfg["wink"],
                 cfg["toggle"], notes)

    # -- drawing
    def target_px(self, t):
        """Screen pixel of the dot right now, or None when no dot is showing."""
        s = self.step
        if s not in self.paths:
            return None
        u, v = self.paths[s].at(t - self.step_t)
        left, top, w, h = self.rect or self.screen
        return left + u * (w - 1), top + v * (h - 1)

    def _text(self, lines, y0=None, scale=1.0, color=(255, 255, 255), title=True):
        """Centred lines of text; the first one is a yellow title unless title=False."""
        c = self.canvas
        fs = scale * c.shape[1] / 1500.0
        th = max(1, int(round(2 * scale * c.shape[1] / 1500.0)))
        y = int(c.shape[0] * 0.38) if y0 is None else y0
        step = int(cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][1] * 2.3)
        for i, line in enumerate(lines):
            for part in textwrap.wrap(line, int(74 / scale)) or [""]:
                size = cv2.getTextSize(part, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0]
                cv2.putText(c, part, ((c.shape[1] - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                            (0, 255, 255) if title and i == 0 else color, th, cv2.LINE_AA)
                y += step

    def _draw(self, t):
        if not self.render or self.finished:
            return
        c = self.canvas
        c[:] = 0
        s, ts = self.step, t - self.step_t
        left = max(0.0, self._duration() - ts)
        if s == "intro" and self.view == "side":
            self._text(["Head calibration - about 40 seconds",
                        "1. A dot will move across the screen.  Follow it by turning your HEAD.",
                        "    Point your nose at it.",
                        "Starting in %d ..." % math.ceil(left),
                        "" if self.face_seen else "(I can't see your face yet)",
                        "Esc cancels."])
        elif s == "intro":
            self._text(["Eye calibration - about one minute",
                        "1. A dot will move across the screen.  Follow it with your EYES.",
                        "    Keep your head still.",
                        "Starting in %d ..." % math.ceil(left),
                        "" if self.face_seen else "(I can't see your face yet)",
                        "Esc cancels."])
        elif s == "head_intro":
            self._text(["2. Now follow the dot by turning your HEAD.",
                        "    Point your nose at it, and keep looking at it.",
                        "Starting in %d ..." % math.ceil(left)])
        elif s in self.paths:
            u, v = self.paths[s].at(ts)
            x, y = int(u * (c.shape[1] - 1)), int(v * (c.shape[0] - 1))
            r = max(6, c.shape[1] // 110)
            cv2.circle(c, (x, y), r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(c, (x, y), max(2, r // 3), (0, 0, 255), -1, cv2.LINE_AA)
            hint = "eyes only, head still" if s == "eyes" else "turn your head, nose at the dot"
            # dim and away from the dot's row: it is a reminder, not something to look at
            self._text([hint], y0=int(c.shape[0] * (0.5 if abs(v - 0.5) > 0.2 else 0.22)),
                       scale=0.5, color=(70, 70, 70), title=False)
        elif s in self.ASK:
            n, what, keep = self.ASK[s]
            if ts < CAL_LEAD:
                self._text(["%d. %s" % (n, what), "and keep %s until you hear the beep." % keep,
                            "Get ready ... %d" % math.ceil(CAL_LEAD - ts)])
            else:
                self._text(["%s NOW" % what, "... until the beep"])
        elif s == "done":
            self._text(self.lines, y0=int(c.shape[0] * 0.2), scale=0.8)
        if self.shown and cv2.getWindowProperty(CAL_WIN, cv2.WND_PROP_VISIBLE) < 1:
            self.cancel()  # the window was closed (Alt+F4): that is a cancel, don't reopen it
            return
        cv2.imshow(CAL_WIN, c)
        self.shown = True
        if self.rect is None and self.step_i > 0:
            self.rect = self._client_rect()
            if tuple(self.rect) != tuple(self.screen):
                log.info("eye calibration window covers %s, not the whole screen %s", self.rect, self.screen)


# ---- the pointer --------------------------------------------------------
class EyePointer:
    """Moves the shared Cursor from the gaze point and the head angles.

    "hybrid": the pointer stays put while you look near it (so reading doesn't shake it); look
    farther away than the jump distance and it goes there.  Between jumps a brisk head turn
    pushes it; a head that is merely sitting there (it sways) moves nothing.
    "gaze": the pointer simply follows the smoothed gaze point.
    "head": the head steers it like a mouse (see STEER_*); gaze is not used at all."""

    def __init__(self, cursor, one_euro, screen_w=GAIN_REF_W):
        self.cursor = cursor
        self.style = EYE_STYLE
        self.speed = 1.0
        self.screen_scale = screen_w / GAIN_REF_W
        self.head = one_euro(HEAD_MINCUTOFF, HEAD_BETA)
        self.steer = one_euro(STEER_MINCUTOFF, STEER_BETA)
        self.steer_k = np.ones(2)          # "head" style gain per axis, from your calibrated head range
        self.signs = np.ones(2)            # -1 where the camera reports a head angle the other way round
        self.gaze_filter = one_euro(GAZE_MINCUTOFF, GAZE_BETA)
        self.window = collections.deque()  # (t, x, y) raw gaze points
        self.pos = np.zeros(2)             # pointer position when there is no real Cursor (dry runs)
        self.offset = np.zeros(2)          # learned from clicks: where you look minus where I think
        self.last_head = self.last_head_t = None
        self.head_speed = 0.0
        self.head_hold_until = 0.0
        self.fix = None                    # latest steady gaze point (without the offset)
        self.fix_t = float("-inf")
        self.gaze = None                   # latest gaze point shown in the preview (with the offset)
        self.jumps = 0
        self.moved = np.zeros(2)           # px moved by the head (tests / preview)

    def reset(self):
        """Forget the recent past (after a blink, a pause, a lost face)."""
        self.window.clear()
        self.head.reset()
        self.steer.reset()
        self.gaze_filter.reset()
        self.last_head = None
        self.head_speed = 0.0

    def where(self):
        if self.cursor is not None:
            self.pos = np.array(self.cursor.target, dtype=np.float64)
        return self.pos

    def _move_by(self, d):
        self.pos = self.pos + d
        if self.cursor is not None:
            self.cursor.move_by(float(d[0]), float(d[1]))

    def _move_to(self, p):
        self.pos = np.array(p, dtype=np.float64)
        if self.cursor is not None:
            self.cursor.move_to(float(p[0]), float(p[1]))

    def update(self, gaze, face, model, t):
        """gaze: raw screen point from the model (None = off screen).  Call once per frame
        while the eye pointer is on and the eyes are open."""
        if self.style == "head":
            self._steer(face, model, t)
            return
        cur = self.where()
        if gaze is not None:
            self.window.append((t, float(gaze[0]), float(gaze[1])))
        while self.window and t - self.window[0][0] > GAZE_WINDOW:
            self.window.popleft()
        pts = np.array([(x, y) for _, x, y in self.window]) if self.window else None
        full = pts is not None and len(pts) >= 4 and self.window[-1][0] - self.window[0][0] >= 0.6 * GAZE_WINDOW
        if full:
            self.fix, self.fix_t = np.median(pts, axis=0), t
            self.gaze = self.fix + self.offset
        if self.style == "gaze":
            if gaze is not None:
                p = self.gaze_filter(np.asarray(gaze, dtype=np.float64) + self.offset, t)
                self.gaze = p
                if float(np.linalg.norm(p - cur)) >= 1.0:
                    self._move_to(p)
            return
        # -- hybrid: head nudges ...
        ang = np.array(self.head(np.degrees([face.yaw, face.pitch]), t))
        if self.last_head is not None:
            d = ang - self.last_head
            # Speed of the *smoothed* angle: the raw one jitters by ~10 deg/s on its own.
            v = float(np.linalg.norm(d)) / max(t - self.last_head_t, 1e-3)
            self.head_speed += 0.5 * (v - self.head_speed)
            sp = self.head_speed
            if HEAD_NUDGE and sp > HEAD_DEAD and t >= self.head_hold_until:
                gain = smoothstep((sp - HEAD_DEAD) / (HEAD_SPEED_SLOW - HEAD_DEAD)) * (
                    HEAD_GAIN_SLOW + (HEAD_GAIN_FAST - HEAD_GAIN_SLOW)
                    * smoothstep((sp - HEAD_SPEED_SLOW) / (HEAD_SPEED_FAST - HEAD_SPEED_SLOW)))
                d = d * np.array(model.nudge if model else (1, 1)) * gain * self.speed * self.screen_scale
                self.moved += d
                self._move_by(d)
                cur = self.pos
        self.last_head, self.last_head_t = ang, t
        # ... and a jump when the look has settled somewhere else
        if not full or model is None:
            return
        radius = self.jump_radius(model)
        dist = float(np.linalg.norm(self.gaze - cur))
        spread = float(np.max(1.4826 * np.median(np.abs(pts - self.fix), axis=0)))
        if dist > radius and spread < JUMP_SPREAD * radius:
            self._move_to(self.gaze)
            self.jumps += 1
            self.head_hold_until = t + JUMP_HEAD_HOLD
            self.window.clear()

    def _steer(self, face, model, t):
        """"head" style: move the pointer by the head's turn since the last frame, at a gain
        that grows with the turn's speed.  A resting head (it sways ~2 deg a second) and the
        tracker's ~0.3 deg jitter stay under STEER_DEAD once smoothed, so they move nothing."""
        ang = np.array(self.steer(np.degrees([face.yaw, face.pitch]), t))
        if self.last_head is not None:
            d = ang - self.last_head
            v = float(np.linalg.norm(d)) / max(t - self.last_head_t, 1e-3)
            self.head_speed += 0.5 * (v - self.head_speed)
            sp = self.head_speed
            if sp > STEER_DEAD:
                gain = smoothstep((sp - STEER_DEAD) / (STEER_SLOW - STEER_DEAD)) * (
                    STEER_GAIN_SLOW + (STEER_GAIN_FAST - STEER_GAIN_SLOW)
                    * smoothstep((sp - STEER_SLOW) / (STEER_FAST - STEER_SLOW)))
                d = d * self.signs * self.steer_k * gain * self.speed * self.screen_scale
                self.moved += d
                self._move_by(d)
        self.last_head, self.last_head_t = ang, t

    @staticmethod
    def jump_radius(model):
        w = model.screen[2]
        return min(max(JUMP_K * model.err_px, JUMP_MIN * w), JUMP_MAX * w)

    def learn(self, clicked, model, t=None):
        """A click happened at `clicked` while you were looking at self.fix: you were surely
        looking at what you clicked, so the difference is the model's error just here.
        t: when the click happened (a gaze reading more than a second old teaches nothing)."""
        if self.fix is None or model is None or (t is not None and t - self.fix_t > 1.0):
            return None
        err = np.asarray(clicked, dtype=np.float64) - self.fix
        if float(np.linalg.norm(err)) > OFFSET_MAX * model.screen[2]:
            return None
        self.offset = self.offset + OFFSET_RATE * (err - self.offset)
        return self.offset


# ---- the ring around the pointer ----------------------------------------
class PointerRing:
    """The "eye cursor": a ring around the mouse pointer that shows up when the eye pointer is
    switched on and goes away when it is switched off.

    A small always-on-top window that follows the pointer from its own thread.  It is
    click-through (WS_EX_TRANSPARENT) and never takes focus, so everything underneath behaves
    as if it were not there.  If the window cannot be made, the ring is simply absent."""

    def __init__(self, size=RING_SIZE, color=RING_COLOR):
        self.size, self.color = size, color
        self.visible = False
        self.failed = False
        threading.Thread(target=self._guard, daemon=True).start()

    def show(self, on):
        self.visible = bool(on)

    def _guard(self):
        try:
            self._run()
        except Exception:
            self.failed = True
            log.exception("pointer ring unavailable")

    def _run(self):
        u, g = user32, gdi32
        k32 = ctypes.WinDLL("kernel32")
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

        class WNDCLASS(ctypes.Structure):
            _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                        ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HANDLE),
                        ("hCursor", wt.HANDLE), ("hbrBackground", wt.HANDLE),
                        ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR)]

        class PAINTSTRUCT(ctypes.Structure):
            _fields_ = [("hdc", wt.HDC), ("fErase", wt.BOOL), ("rcPaint", wt.RECT), ("fRestore", wt.BOOL),
                        ("fIncUpdate", wt.BOOL), ("rgbReserved", ctypes.c_byte * 32)]

        for fn, res, args in (
                (u.DefWindowProcW, LRESULT, [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]),
                (u.CreateWindowExW, wt.HWND, [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD] + [ctypes.c_int] * 4
                 + [wt.HWND, wt.HANDLE, wt.HINSTANCE, wt.LPVOID]),
                (u.RegisterClassW, wt.ATOM, [ctypes.POINTER(WNDCLASS)]),
                (u.SetLayeredWindowAttributes, wt.BOOL, [wt.HWND, wt.DWORD, ctypes.c_byte, wt.DWORD]),
                (u.SetWindowPos, wt.BOOL, [wt.HWND, wt.HWND] + [ctypes.c_int] * 4 + [wt.UINT]),
                (u.ShowWindow, wt.BOOL, [wt.HWND, ctypes.c_int]),
                (u.SetTimer, ctypes.c_size_t, [wt.HWND, ctypes.c_size_t, wt.UINT, wt.LPVOID]),
                (u.BeginPaint, wt.HDC, [wt.HWND, ctypes.POINTER(PAINTSTRUCT)]),
                (u.EndPaint, wt.BOOL, [wt.HWND, ctypes.POINTER(PAINTSTRUCT)]),
                (u.GetMessageW, wt.BOOL, [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]),
                (u.DispatchMessageW, LRESULT, [ctypes.POINTER(wt.MSG)]),
                (u.GetCursorPos, wt.BOOL, [ctypes.POINTER(wt.POINT)]),
                (u.FillRect, ctypes.c_int, [wt.HDC, ctypes.POINTER(wt.RECT), wt.HANDLE]),
                (g.GetStockObject, wt.HANDLE, [ctypes.c_int]),
                (g.CreatePen, wt.HANDLE, [ctypes.c_int, ctypes.c_int, wt.DWORD]),
                (g.SelectObject, wt.HANDLE, [wt.HDC, wt.HANDLE]),
                (g.DeleteObject, wt.BOOL, [wt.HANDLE]),
                (g.Ellipse, wt.BOOL, [wt.HDC] + [ctypes.c_int] * 4),
                (k32.GetModuleHandleW, wt.HMODULE, [wt.LPCWSTR])):
            fn.restype, fn.argtypes = res, args

        n, shown = self.size, [False]
        r, gr, b = self.color
        pen_color = r | (gr << 8) | (b << 16)  # COLORREF is 0x00BBGGRR

        def proc(hwnd, msg, wp, lp):
            if msg == 0x000F:  # WM_PAINT: a ring on black; black is the see-through colour
                ps = PAINTSTRUCT()
                hdc = u.BeginPaint(hwnd, ctypes.byref(ps))
                u.FillRect(hdc, ctypes.byref(wt.RECT(0, 0, n, n)), g.GetStockObject(4))  # BLACK_BRUSH
                pen = g.CreatePen(0, 4, pen_color)
                old_pen, old_brush = g.SelectObject(hdc, pen), g.SelectObject(hdc, g.GetStockObject(5))  # NULL_BRUSH
                g.Ellipse(hdc, 3, 3, n - 3, n - 3)
                g.SelectObject(hdc, old_pen)
                g.SelectObject(hdc, old_brush)
                g.DeleteObject(pen)
                u.EndPaint(hwnd, ctypes.byref(ps))
                return 0
            if msg == 0x0113:  # WM_TIMER: follow the pointer, or hide
                if self.visible:
                    pt = wt.POINT()
                    u.GetCursorPos(ctypes.byref(pt))
                    # HWND_TOPMOST; SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW
                    u.SetWindowPos(hwnd, wt.HWND(-1), pt.x - n // 2, pt.y - n // 2, 0, 0, 0x0001 | 0x0010 | 0x0040)
                    shown[0] = True
                elif shown[0]:
                    u.ShowWindow(hwnd, 0)
                    shown[0] = False
                return 0
            return u.DefWindowProcW(hwnd, msg, wp, lp)

        self._proc = WNDPROC(proc)  # kept alive for as long as the window exists
        inst = k32.GetModuleHandleW(None)
        cls = WNDCLASS(0, self._proc, 0, 0, inst, None, None, g.GetStockObject(4), None, "GestureControlEyeRing")
        u.RegisterClassW(ctypes.byref(cls))
        # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE; WS_POPUP
        hwnd = u.CreateWindowExW(0x80000 | 0x20 | 0x8 | 0x80 | 0x08000000, "GestureControlEyeRing", None,
                                 0x80000000, 0, 0, n, n, None, None, inst, None)
        if not hwnd:
            raise OSError("CreateWindowExW failed (%d)" % ctypes.get_last_error())
        u.SetLayeredWindowAttributes(hwnd, 0, 0, 0x1)  # LWA_COLORKEY: black = transparent
        u.SetTimer(hwnd, 1, 15, None)
        msg = wt.MSG()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            u.DispatchMessageW(ctypes.byref(msg))


def calibration_note(setup_key, view, path=EYE_FILE):
    """One line for the camera question: is there an eye calibration for this position?"""
    try:
        p = json.loads(Path(path).read_text()).get("%s|%s" % (setup_key, view)) or {}
        m = p.get("model") if view != "side" else None  # the side view never uses gaze
        if m and tuple(p.get("primary", m.get("screen", ()))) == tuple(primary_screen()):
            return "eyes calibrated (about %.0f px)" % m.get("err_px", 0)
        if (p.get("head") or {}).get("ok") and (p.get("blink") or {}).get("calibrated"):
            return "head pointer and blinks calibrated"
    except Exception:
        pass
    if VIEW_STYLE.get(view) == "head":
        return "head pointer works now; press C once started to learn your head range and blinks (40 s)"
    return "eyes not calibrated here yet: press C once it has started (1 minute)"


# ---- everything together ------------------------------------------------
class EyeControl:
    """What gesture_control talks to.

    cursor:   the shared Cursor (None in dry runs)
    act:      act(label, t, fn=None) - logs / shows the label and runs fn unless dry
    one_euro: the OneEuro filter class
    on_click: called after a left click by wink (search-box dictation)"""

    def __init__(self, cursor, act, one_euro, screen_w=None, path=EYE_FILE, sound=beep, render=True,
                 ring=True):
        self.cursor, self.act, self.sound, self.render = cursor, act, sound, render
        self.path = Path(path)
        self.pointer = EyePointer(cursor, one_euro, screen_w or user32.GetSystemMetrics(0))
        self.gestures = EyeGestures()
        self.model = None
        self.active = False        # the eye pointer is on
        self.calibrator = None
        self.key = self.view = None
        self.on_click = None
        self.face = None
        self.note, self.note_t = "", 0.0
        self.clicks = {"left": 0, "right": 0, "double": 0}
        self.was_busy = False
        self.learn_after = 0.0
        # the "eye cursor" around the pointer (the desktop overlay draws its own instead)
        self.ring = PointerRing() if render and ring else None
        self.style_chosen = False  # G picked this profile's style (else the camera position decides)
        try:
            self.data = json.loads(self.path.read_text())
        except FileNotFoundError:
            self.data = {}
        except Exception:
            log.exception("bad %s; starting fresh", self.path.name)
            self.data = {}

    # -- profiles
    def set_profile(self, setup_key, view):
        """Use the calibration for this desk setup and camera position (if there is one)."""
        key = "%s|%s" % (setup_key, view)
        if key == self.key:
            return
        self.key, self.view = key, view
        p = self.data.get(key)
        self.style_chosen = bool((p or {}).get("style_chosen"))
        self.model = None
        self.gestures = EyeGestures(p.get("blink") if p else None)
        self.pointer.offset = np.zeros(2)
        if p and p.get("model") and view != "side":  # the side view never uses gaze
            try:
                model = GazeModel(p["model"])
                if tuple(p.get("primary", model.screen)) == tuple(primary_screen()):
                    self.model = model
                    self.pointer.offset = np.array(p.get("offset", (0.0, 0.0)), dtype=np.float64)
                else:
                    log.info("eye calibration for %s is for another screen size; ignoring it", key)
            except Exception:
                log.exception("bad eye calibration for %s", key)
        head = (p or {}).get("head") or {}
        self.pointer.steer_k = steer_scale(head.get("moved") if head.get("ok") else None)
        self.pointer.signs = np.array(head.get("nudge") or (self.model.nudge if self.model else (1, 1)),
                                      dtype=np.float64)
        # the style chosen with G for this profile, else the camera position's own
        if view == "side":
            self.pointer.style = "head"  # side camera: head movement only
        else:
            style = (p or {}).get("style") if self.style_chosen else None
            self.pointer.style = style if style in FRONT_STYLES else VIEW_STYLE.get(view, EYE_STYLE)
        self.pointer.reset()
        if self.active and not self.can_point:
            self.active = False
        log.info("eye profile %s: %s, style %s", key, "calibrated (about %.0f px)" % self.model.err_px
                 if self.model else "no gaze model", self.pointer.style)

    def save(self):
        if self.key is None:
            return
        p = self.data.setdefault(self.key, {})
        p["offset"] = [round(float(v), 1) for v in self.pointer.offset]
        if self.style_chosen:
            p["style"], p["style_chosen"] = self.pointer.style, True
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.path)

    # -- state
    @property
    def calibrating(self):
        return self.calibrator is not None

    @property
    def can_point(self):
        """The pointer can be driven: the side view's head style needs nothing, the front view's
        eye tracking needs a gaze model."""
        return self.model is not None if self.view != "side" else self.pointer.style == "head"

    def start_calibration(self, t):
        if self.calibrator is None and self.key is not None:
            self.calibrator = GazeCalibrator(self.view, t, render=self.render, sound=self.sound)
            self.pointer.reset()
            self.gestures.reset()
            log.info("eye calibration started (%s)", self.key)

    def cancel_calibration(self):
        if self.calibrator is not None:
            self.calibrator.cancel()

    def set_active(self, on, t, why="Blink"):
        if on and not self.can_point:
            self.start_calibration(t)
            return
        self.active = on
        self.pointer.reset()
        if self.cursor is not None and on:
            self.cursor.resync()
        self.sound(*(((660, 70), (990, 110)) if on else ((660, 70), (440, 110))))
        self.act("%s: eye pointer %s" % (why, "ON" if on else "off"), t)

    def toggle_style(self, t):
        """G (front camera only): jump to the look <-> follow the look."""
        if self.view == "side":
            self.act("Side camera: the head steers the pointer (eye tracking is front-camera only)", t)
            return
        if self.model is None:
            self.act("Eye tracking needs a calibration first: press C", t)
            return
        cur = self.pointer.style if self.pointer.style in FRONT_STYLES else FRONT_STYLES[-1]
        self.pointer.style = FRONT_STYLES[(FRONT_STYLES.index(cur) + 1) % len(FRONT_STYLES)]
        self.style_chosen = True
        self.pointer.reset()
        self.act("Eye pointer: %s" % {
            "gaze": "follows the eyes all the time",
            "hybrid": "jumps to where you look, then holds still"}[self.pointer.style], t)
        try:
            self.save()
        except Exception:
            log.exception("could not save %s", self.path.name)

    # -- per frame
    def update(self, face, t, paused=False):
        """face: Face or None.  paused: something else owns the pointer right now."""
        self.face = face
        if self.ring is not None:
            self.ring.show(self.active and self.calibrator is None)
        cal = self.calibrator
        if cal is not None:
            if not cal.update(face, t):
                self._calibration_over(cal, t)
            return
        # Blinks and winks only mean something once calibration has measured this person's
        # eyes: with stand-in thresholds a glance at the keyboard reads as closed eyes.
        events = self.gestures.update(face, t) if self.gestures.calibrated else ()
        for ev in events:
            if ev == "armed":
                self.sound((1400, 50))  # eyes are shut: the tick says "that's long enough"
            elif ev == "toggle":
                self.set_active(not self.active, t)
            elif self.active and not paused:
                self._click(ev, t)
        if not self.active or paused or face is None or not self.can_point:
            if self.active:
                self.pointer.reset()
            return
        # Uncalibrated lids are never read (see above), so they can't say "mid-blink" either
        busy = self.gestures.calibrated and self.gestures.busy(t)
        if busy:
            if not self.was_busy:
                self.pointer.reset()  # forget readings taken while the lids were moving
            self.was_busy = True
            return
        self.was_busy = False
        gaze = self.model.predict(face) if self.model is not None and self.pointer.style != "head" else None
        self.pointer.update(gaze, face, self.model, t)

    def _click(self, ev, t):
        calm = self.gestures.calm_t
        pos = None
        if self.cursor is not None:
            # where the pointer was just before the eye began to close (a wink tugs the head)
            pos = self.cursor.pos_at((calm if calm is not None else t - WINK_HOLD) - CLICK_REWIND)
        self.clicks[ev] += 1
        right = ev == "right"
        label = {"left": "Left wink: click", "right": "Right wink: right click",
                 "double": "Left wink held: double click"}[ev]

        def fn():
            self.cursor.click_at(pos, right=right)
            if ev == "double":
                # The first click (at WINK_HOLD) is too long ago to pair with: Windows wants
                # the two clicks of a double click within half a second.  So two fresh ones.
                time.sleep(0.06)
                self.cursor.click_at(pos)
            if ev == "left" and self.on_click:
                self.on_click()
        self.act(label, t, fn if self.cursor is not None else None)
        if ev == "left":
            self._learn(pos if pos is not None else self.pointer.pos, t)

    def _learn(self, where, t):
        if t < self.learn_after:
            return
        self.learn_after = t + 0.3  # one click, one lesson (it can be reported twice)
        if self.pointer.learn(where, self.model, t) is not None:
            try:
                self.save()
            except Exception:
                log.exception("could not save %s", self.path.name)

    def clicked(self, t):
        """A click made some other way - a hand gesture, the real mouse - while the eye pointer
        is on.  You look at what you click, so it teaches the gaze offset like a wink does."""
        if self.active and self.model is not None and self.pointer.style != "head" and not self.gestures.busy(t):
            self._learn(self.pointer.where(), t)

    def _calibration_over(self, cal, t):
        self.calibrator = None
        self.gestures.reset()
        self.pointer.reset()
        if cal.result is None:
            self.note, self.note_t = cal.error or "Eye calibration did not finish.", t
            self.act(self.note, t)
            return
        model, blink, report, notes = cal.result
        p = self.data.setdefault(self.key, {})
        p.update({"model": model, "blink": blink, "offset": [0.0, 0.0], "head": report.get("head"),
                  "primary": list(primary_screen()), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "report": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in report.items()}})
        self.model = GazeModel(model) if model else None
        self.gestures = EyeGestures(blink)
        self.pointer.offset = np.zeros(2)
        head = report.get("head") or {}
        self.pointer.steer_k = steer_scale(head.get("moved") if head.get("ok") else None)
        self.pointer.signs = np.array(head.get("nudge", (1, 1)), dtype=np.float64)
        self.pointer.style = "head" if self.view == "side" else (
            self.pointer.style if self.pointer.style in FRONT_STYLES else VIEW_STYLE["front"])
        self.pointer.reset()
        try:
            self.save()
        except Exception:
            log.exception("could not save %s", self.path.name)
        self.active = True
        if self.cursor is not None:
            self.cursor.resync()
        self.sound((660, 70), (990, 110))
        self.act("Eyes calibrated (about %.0f px): eye pointer ON" % report["err_px"] if self.model else
                 "Head and blinks calibrated: head pointer ON", t)

    # -- preview
    def status(self, t):
        if self.calibrator is not None:
            return "EYES: calibrating"
        if self.face is None:
            return "EYES: no face in view"
        g = self.gestures
        if g.kind == "BOTH" and g.cfg["toggle"] and g.calibrated:
            held = t - g.kind_t
            return ("EYES: closed %.1f / %.2f s" % (held, BLINK_HOLD) if held < BLINK_HOLD else
                    "EYES: open them now" if held <= BLINK_MAX else "EYES: closed too long - ignored")
        if not self.can_point:
            return "EYES: not calibrated - press C"
        how = "close both eyes %.2f s" % BLINK_HOLD if g.cfg["toggle"] and g.calibrated else "press B"
        if self.active and not g.calibrated:
            return "HEAD pointer ON - press C to learn blinks + winks"
        if not self.active:
            return "EYES off - %s to switch on" % how
        winks = [n for n, s in (("L", "left"), ("R", "right")) if g.cfg["wink"][s]] if g.winks_ok else []
        tail = "winks " + "+".join(winks) if winks else "no winks (eye hidden)" if not g.winks_ok else "no winks"
        if self.pointer.style == "head":
            return "HEAD pointer ON, %s" % tail
        style = "jump" if self.pointer.style == "hybrid" else "follow"
        return "EYES ON %s +-%.0fpx, %s" % (style, self.model.err_px, tail)

    def draw(self, frame, t, to_frame=lambda p: p):
        """Draw the eyes and a small map of the screen onto the preview frame.
        to_frame maps a point in the face tracker's image to the preview frame."""
        face = self.face
        if face is not None:
            for side in ("left", "right"):
                e = getattr(face, side)
                closed = self.gestures.level[side] >= self.gestures.cfg["on"][side]
                col = (0, 0, 255) if closed else (0, 255, 0) if e.reliable else (120, 120, 120)
                a, b = (tuple(int(v) for v in to_frame(c)) for c in e.corners)
                cv2.line(frame, a, b, col, 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(int(v) for v in to_frame(e.iris_pt)), 2, (0, 255, 255), -1)
        if self.active and self.model is not None and self.pointer.style != "head":
            left, top, w, h = self.model.screen
            mw = 90
            mh = int(mw * h / w)
            x0, y0 = 8, frame.shape[0] - 90 - mh
            cv2.rectangle(frame, (x0, y0), (x0 + mw, y0 + mh), (0, 200, 255), 1)
            for p, col, r in ((self.pointer.gaze, (0, 255, 255), 3), (self.pointer.where(), (255, 255, 255), 2)):
                if p is not None:
                    u = min(max((p[0] - left) / w, 0.0), 1.0)
                    v = min(max((p[1] - top) / h, 0.0), 1.0)
                    cv2.circle(frame, (x0 + int(u * mw), y0 + int(v * mh)), r, col, -1)

