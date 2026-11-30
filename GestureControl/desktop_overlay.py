"""Gesture Control's on-screen layer: what your hands and eyes are doing, drawn over the whole
desktop, on top of every app.

Nothing is injected into any app and no extension is needed anywhere.  The overlay is a handful
of small always-on-top Windows layers with per-pixel transparency (UpdateLayeredWindow), so it
looks the same over a browser, a game launcher, File Explorer or the bare desktop.  The layers are
click-through and never take focus, so the app underneath behaves exactly as if they were not
there, and by default they are left out of screenshots and screen capture (so Abacus's own
screenshots and app skins never see them).

What it shows
-------------
* A cursor halo while a gesture drives the pointer: a scope ring that turns as you move, leaves
  a short comet trail when you move fast, and tightens into a locked crosshair while a click is
  being made.  Clicks ripple; right clicks ripple twice in another colour; a fist fills an arc as
  it counts down to its right click; a fist drag marks its anchor and the selection's corners.
* Left-hand actions next to the pointer: chevrons that stream up or down while you scroll, and
  arrows that sweep sideways for tab switches.  A pinch shrinks viewfinder corners off the window
  it minimizes; a reverse pinch opens them out to the work area.
* The eye pointer as an almond around the ring (its lids close as you hold your eyes shut to
  switch it), and head steering as a compass with a pointer showing where the head is taking it.
* A glass HUD capsule at the bottom of the screen: which hands are in view and what each is
  doing, the current mode, the last action, and the camera position.

How it adapts
-------------
* Every monitor and DPI: the layers live on the monitor under the pointer and are drawn at that
  monitor's scale, in physical pixels.
* The background: the brightness under the pointer is sampled a few times a second, and the
  strokes get a dark or light contrast edge so the halo reads on a white page and a black one.
* The Windows theme: light or dark glass, and the system accent colour for the pointer.
* What you are doing: the HUD slides to the other edge when the pointer comes near it, fades out
  when no hands are in view, and keeps to a small pill over fullscreen apps (games, video).
* Windows' "Animation effects" setting: off means no trail, particles or spinning ticks.

The drawing code (Scene) has no Windows dependencies, so it can be rendered and tested headless;
Overlay is the thin Win32 host that runs it on its own thread.
"""
from __future__ import annotations

import collections
import ctypes
import ctypes.wintypes as wt
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("gesture")

# ---- settings ------------------------------------------------------------
OVERLAY_FPS = 60            # redraw rate while something is showing (idle: OVERLAY_IDLE_FPS)
OVERLAY_IDLE_FPS = 15
HIDE_FROM_CAPTURE = True    # leave the overlay out of screenshots / screen recordings
THEME = "auto"              # "auto" (follow Windows), "dark" or "light" glass
ACCENT = "system"           # pointer colour: "system" (Windows accent) or "#rrggbb"
HUD = True                  # the capsule at the bottom of the screen
HUD_EDGE = "bottom"         # "bottom" or "top"; it moves to the other edge when the pointer comes near
HUD_LINGER = 5.0            # s the HUD stays after the hands leave view
HUD_WIDTH = 440             # logical px
HUD_HEIGHT = 58
SPRITE = 250                # logical px: the square that follows the pointer
RING_R = 22                 # logical px: the pointer ring's radius
TRAIL_TIME = 0.22           # s of comet trail
REDUCED_MOTION = None       # None = follow Windows' "Animation effects"; True / False to force

# Mode colours (RGB).  The pointer's own colour comes from the Windows accent unless ACCENT says.
PALETTE = {
    "pointer": (92, 225, 230), "click": (52, 211, 153), "right": (244, 114, 182),
    "drag": (251, 191, 36), "scroll": (96, 165, 250), "tab": (167, 139, 250),
    "window": (167, 139, 250), "eye": (253, 224, 71), "head": (45, 212, 191),
    "abacus": (251, 146, 60), "dictate": (192, 132, 252), "music": (52, 211, 153),
    "terminal": (148, 163, 184), "ready": (148, 163, 184),
}
GLYPH_FONT = ("seguisb.ttf", "segoeui.ttf", "arial.ttf")
TEXT_FONT = ("segoeui.ttf", "arial.ttf")
BOLD_FONT = ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf")


# ---- what the gesture side tells the overlay -------------------------------
@dataclass
class Snapshot:
    """One camera frame's worth of state (built by gesture_control.overlay_snapshot)."""
    hands: tuple = ()           # roles in view: "left", "right"
    engaged: bool = False       # the right hand is driving the pointer
    locked: bool = False        # the pointer is frozen for a click
    fist: dict | None = None    # {"progress": 0..1, "drag": bool, "clicked": bool, "anchor": (x, y)}
    point: tuple | None = None  # (direction, charge 0..1, firing): the left hand's point
    mode: str = "NORMAL"        # "SWITCHER" while the Alt+Tab view is open
    eye: dict | None = None     # {"active", "style", "closing" 0..1, "calibrating"}
    abacus: bool = False        # Abacus is borrowing the mouse
    hidden: bool = False        # something of ours has the whole screen (a calibration)
    view: str = "front"         # camera position


# Action labels (Engine._act / EyeControl.act) -> overlay effect.  First match wins.
EVENTS = [
    (r"^(Middle lift|Tap): click", "click"),
    (r"^Left wink held: double", "double"),
    (r"^Left wink: click", "click"),
    (r"^Right wink", "right"),
    (r"^Fist: right click", "right"),
    (r"^Fist: hold still", "fist"),
    (r"^Fist drag", "drag_start"),
    (r"^Fist opened", "drag_end"),
    (r"^Point (up|down)", "scroll"),
    (r"^Point (left|right)", "tab"),
    (r"^Pinch: minimize", "minimize"),
    (r"^Reverse pinch: maximize", "maximize"),
    (r"^Alt\+Tab view opened", "switcher"),
    (r"^Select (left|right)", "switch_step"),
    (r"^(Alt\+Tab cancelled|Tap: open selected)", "switcher_end"),
    (r"^Snap", "music"),
    (r"^Clap", "terminal"),
    (r"eye pointer (ON|off)|pointer ON", "eye_toggle"),
    (r"^Dictation", "dictate"),
]


def classify(label):
    for pat, kind in EVENTS:
        if re.search(pat, label):
            return kind
    return None


def pretty(label):
    """A short line for the HUD from an action label ("Pinch: minimize" -> "Minimize")."""
    text = label.split(": ", 1)[1] if ": " in label else label
    text = text.replace("scrolling", "Scrolling")
    return text[:1].upper() + text[1:]


# ---- small maths -----------------------------------------------------------
def ease(cur, target, dt, tau):
    """Exponential approach: cur moves toward target with time constant tau (s)."""
    if tau <= 0:
        return target
    return target + (cur - target) * math.exp(-dt / tau)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def mix(a, b, k):
    return tuple(float(x) + (float(y) - float(x)) * k for x, y in zip(a, b))


def vivid(rgb, s_min=0.55, v_min=0.85):
    """Lift a (possibly dull) system accent so it reads as a glow."""
    hsv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV_FULL)[0, 0].astype(float)
    if hsv[1] < 40:  # grey accent: there is no hue to keep, use the default instead
        return PALETTE["pointer"]
    hsv[1] = max(hsv[1], s_min * 255)
    hsv[2] = max(hsv[2], v_min * 255)
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB_FULL)[0, 0])


def _font(names, size):
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ---- a premultiplied RGBA canvas ---------------------------------------------
class Canvas:
    """Float32 premultiplied RGBA.  Shapes are drawn as anti-aliased 8-bit masks (OpenCV,
    sub-pixel) and composited "over" in one colour each; glows are blurred masks."""

    def __init__(self, w, h):
        self.w, self.h = int(w), int(h)
        self.px = np.zeros((self.h, self.w, 4), np.float32)

    def mask(self):
        return np.zeros((self.h, self.w), np.uint8)

    @staticmethod
    def P(x, y):
        return int(round(x * 16)), int(round(y * 16))

    def fill(self, m, rgb, a=1.0, blur=0.0):
        """Composite colour rgb through mask m (uint8) at opacity a, optionally blurred."""
        if a <= 0.003:
            return
        x, y, w, h = cv2.boundingRect(m)
        if w == 0 or h == 0:
            return
        pad = int(math.ceil(blur * 3)) + 1 if blur > 0 else 0
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, self.w), min(y + h + pad, self.h)
        k = m[y0:y1, x0:x1].astype(np.float32) * (1 / 255)
        if blur > 0:
            k = cv2.GaussianBlur(k, (0, 0), blur)
        k *= a
        col = np.array((rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, 1.0), np.float32)
        roi = self.px[y0:y1, x0:x1]
        kk = k[..., None]
        roi *= 1 - kk          # "over" with premultiplied colour (r, g, b, 1) * k
        roi += kk * col

    def blit(self, rgba, x, y, a=1.0):
        """Composite a straight-alpha RGBA uint8 image with its top-left at (x, y)."""
        x, y = int(round(x)), int(round(y))
        h, w = rgba.shape[:2]
        sx0, sy0 = max(0, -x), max(0, -y)
        dx0, dy0 = max(0, x), max(0, y)
        dx1, dy1 = min(self.w, x + w), min(self.h, y + h)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        src = rgba[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0].astype(np.float32) * (1 / 255)
        k = src[..., 3] * a
        roi = self.px[dy0:dy1, dx0:dx1]
        inv = 1 - k
        roi[..., :3] = roi[..., :3] * inv[..., None] + src[..., :3] * k[..., None]
        roi[..., 3] = roi[..., 3] * inv + k

    def bgra(self):
        """Premultiplied BGRA uint8, as UpdateLayeredWindow wants it."""
        return cv2.cvtColor(cv2.convertScaleAbs(self.px, alpha=255.0), cv2.COLOR_RGBA2BGRA)

    # -- strokes with a contrast edge and a glow --------------------------------
    def stroke(self, draw, width, rgb, a, ink, glow=0.0):
        """draw(mask, width) draws the shape (or a list of such functions, drawn as one batch:
        far cheaper than one stroke each, since the edge and the glow are blurred once).
        ink = (edge rgb, edge alpha) gives the strokes a soft contrasting edge so they read on any
        background; glow blurs a halo of rgb around them."""
        if a <= 0.003:
            return
        draws = draw if isinstance(draw, (list, tuple)) else (draw,)
        if not draws:
            return
        edge, edge_a = ink
        if edge_a > 0:
            m = self.mask()
            for d in draws:
                d(m, width + max(2, int(width * 0.9)))
            self.fill(m, edge, a * edge_a, blur=max(1.0, width * 0.6))
        m = self.mask()
        for d in draws:
            d(m, max(1, int(round(width))))
        if glow > 0:
            self.fill(m, rgb, a * 0.55, blur=glow)
        self.fill(m, rgb, a)


def ring(cx, cy, r):
    P = Canvas.P

    def draw(m, w):
        cv2.circle(m, P(cx, cy), int(round(r * 16)), 255, int(w), cv2.LINE_AA, 4)
    return draw


def arc(cx, cy, r, a0, a1):
    """Clockwise from a0 to a1 degrees (0 = right, 90 = down)."""
    P = Canvas.P

    def draw(m, w):
        cv2.ellipse(m, P(cx, cy), (int(round(r * 16)), int(round(r * 16))), 0, a0, a1, 255, int(w),
                    cv2.LINE_AA, 4)
    return draw


def poly(points, closed=False):
    def draw(m, w):
        pts = np.array([Canvas.P(x, y) for x, y in points], np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [pts], closed, 255, int(w), cv2.LINE_AA, 4)
    return draw


def disc(cx, cy, r):
    def draw(m, w):
        cv2.circle(m, Canvas.P(cx, cy), int(round(r * 16)), 255, -1, cv2.LINE_AA, 4)
    return draw


def chevron(cx, cy, size, angle):
    """A '>' pointing at angle (degrees, 0 = right, 90 = down)."""
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def rot(dx, dy):
        return cx + dx * ca - dy * sa, cy + dx * sa + dy * ca
    return poly([rot(-size * 0.45, -size), rot(size * 0.45, 0), rot(-size * 0.45, size)])


# ---- text ------------------------------------------------------------------
class Text:
    """Cached text images (straight-alpha RGBA uint8)."""

    def __init__(self):
        self.cache = collections.OrderedDict()

    def img(self, text, size, rgb, bold=False, shadow=None):
        key = (text, size, rgb, bold, shadow)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit
        font = _font(BOLD_FONT if bold else TEXT_FONT, max(6, int(size)))
        x0, y0, x1, y1 = font.getbbox(text or " ")
        pad = 2 + (2 if shadow else 0)
        im = Image.new("RGBA", (x1 - x0 + 2 * pad, int(size * 1.35) + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        oy = pad + (int(size * 1.35) - (y1 - y0)) // 2 - y0
        if shadow:
            d.text((pad - x0, oy + 1), text, font=font, fill=shadow)
        d.text((pad - x0, oy), text, font=font, fill=tuple(rgb) + (255,))
        arr = np.asarray(im).copy()
        self.cache[key] = arr
        if len(self.cache) > 200:
            self.cache.popitem(last=False)
        return arr


# ---- the scene ---------------------------------------------------------------
@dataclass
class Env:
    """Where and over what the overlay is drawing (filled in by the host each frame)."""
    scale: float = 1.0                      # monitor DPI / 96
    work: tuple = (0, 0, 1920, 1040)        # work area of the pointer's monitor (l, t, r, b)
    monitor: tuple = (0, 0, 1920, 1080)
    bg: float = 0.3                         # luminance under the pointer, 0..1
    fullscreen: bool = False                # a fullscreen app has the pointer's monitor
    light: bool = False                     # Windows light theme
    accent: tuple | None = None             # Windows accent colour (RGB)
    reduced: bool = False                   # Windows animation effects are off
    fg_rect: tuple | None = None            # the foreground window (for minimize)


@dataclass
class Effect:
    kind: str
    x: float
    y: float
    t0: float
    dur: float
    color: tuple
    data: dict = field(default_factory=dict)


class Scene:
    """All the drawing and animation; Overlay only puts its sprites on screen."""

    def __init__(self):
        self.text = Text()
        self.snap = Snapshot()
        self.effects = []
        self.toast, self.toast_t = "", -1e9
        self.trail = collections.deque()
        self.last_t = None
        self.last_pos = None
        self.vel = np.zeros(2)
        self.halo = 0.0            # 0..1 cursor halo opacity
        self.lock = 0.0            # 0..1 crosshair lock
        self.speed = 0.0           # smoothed pointer speed, px/s
        self.color = PALETTE["pointer"]
        self.spin = 0.0            # tick rotation, degrees
        self.hud_a = 0.0
        self.hud_y = None
        self.hud_edge = HUD_EDGE
        self.hud_key = None
        self.hud_img = None
        self.last_hands_t = -1e9
        self.scroll_phase = 0.0
        self.closing = 0.0
        self.window_fx = None      # (kind, rect0, rect1, t0)
        self._cursor_img, self._cursor_t = None, -1e9
        self._drawn_halo = self._drawn_lock = 0.0
        self.corner_cache = {}

    # -- input from the gesture side --------------------------------------------------
    def event(self, label, t, pos, env=None, kind=None):
        kind = kind or classify(label)
        x, y = pos
        pal = PALETTE
        if kind in ("click", "double"):
            self.effects.append(Effect("ripple", x, y, t, 0.5, pal["click"]))
            if kind == "double":
                self.effects.append(Effect("ripple", x, y, t + 0.12, 0.5, pal["click"]))
            self.effects.append(Effect("sparks", x, y, t, 0.42, pal["click"]))
        elif kind == "right":
            a = (self.snap.fist or {}).get("anchor") or (x, y)
            self.effects.append(Effect("ripple", a[0], a[1], t, 0.55, pal["right"], {"dash": True}))
            self.effects.append(Effect("ripple", a[0], a[1], t + 0.1, 0.5, pal["right"]))
        elif kind == "scroll":
            self.effects.append(Effect("pulse", x, y, t, 0.3, pal["scroll"]))
        elif kind == "tab" or kind == "switch_step":
            right = "right" in label or "next" in label
            self.effects.append(Effect("sweep", x, y, t, 0.45, pal["tab"], {"dir": 1 if right else -1}))
        elif kind in ("minimize", "maximize") and env is not None:
            work = env.work
            if kind == "minimize":
                r0 = env.fg_rect or (x - 300, y - 200, x + 300, y + 200)
                cx = (r0[0] + r0[2]) / 2
                r1 = (cx - 40, work[3] - 20, cx + 40, work[3] + 10)
            else:
                r0 = (x - 60, y - 40, x + 60, y + 40)
                r1 = work
            self.window_fx = (kind, r0, r1, t)
        elif kind in ("music", "terminal", "dictate", "eye_toggle", "switcher"):
            col = pal.get({"eye_toggle": "eye", "switcher": "tab"}.get(kind, kind), pal["pointer"])
            self.effects.append(Effect("bloom", x, y, t, 0.6, col, {"glyph": kind}))
        if kind not in ("fist",):
            self.toast, self.toast_t = pretty(label), t

    def update(self, snap):
        self.snap = snap

    # -- one frame -----------------------------------------------------------------
    def frame(self, t, pos, env):
        """Sprites to show: {name: (BGRA image, x, y) or None to hide}."""
        dt = 0.016 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.1)
        self.last_t = t
        self.dt = dt
        pos = np.asarray(pos, np.float64)
        s = self.snap
        out = {}
        if s.hidden:
            self.trail.clear()
            self.halo = 0.0
            return {k: None for k in ("cursor", "hud", "anchor", "c0", "c1", "c2", "c3")}

        # motion
        if self.last_pos is not None and dt > 0:
            v = (pos - self.last_pos) / dt
            self.vel = self.vel + (v - self.vel) * min(dt / 0.06, 1.0)
        self.last_pos = pos
        self.speed = ease(self.speed, float(np.linalg.norm(self.vel)), dt, 0.08)
        self.effects = [e for e in self.effects if t - e.t0 < e.dur]

        # what the pointer is doing decides its colour and presence
        eye = s.eye or {}
        accent = PALETTE["pointer"]
        if ACCENT == "system" and env.accent:
            accent = vivid(env.accent)
        elif ACCENT.startswith("#"):
            accent = tuple(int(ACCENT[i:i + 2], 16) for i in (1, 3, 5))
        target = accent
        present = 0.0
        if s.engaged or s.fist:
            present = 1.0
        if eye.get("active"):
            present = 1.0
            if not s.engaged:
                target = PALETTE["head"] if eye.get("style") == "head" else PALETTE["eye"]
        if s.fist:
            target = PALETTE["drag"] if s.fist.get("drag") else PALETTE["right"]
        if s.abacus:
            present, target = 1.0, PALETTE["abacus"]
        if s.point and s.point[0] in ("up", "down"):
            present = max(present, 0.85)
        if s.point and s.point[0] in ("left", "right"):
            present = max(present, 0.85)
        ready = "right" in s.hands and not s.engaged and not s.fist
        if ready and present == 0:
            present, target = 0.4, PALETTE["ready"]
        closing = float(eye.get("closing") or 0.0)
        self.closing = ease(self.closing, closing, dt, 0.05)
        if self.closing > 0.02:
            present = max(present, 0.9)
        if self.effects:
            present = max(present, 0.0001)  # keep the sprite up for running effects
        self.halo = ease(self.halo, present, dt, 0.09 if present > self.halo else 0.25)
        self.lock = ease(self.lock, 1.0 if s.locked else 0.0, dt, 0.05)
        self.color = mix(self.color, target, min(dt / 0.12, 1.0))
        if not env.reduced:
            self.spin = (self.spin + dt * (25 + min(self.speed, 3000) * 0.08)) % 360

        if s.engaged or eye.get("active") or s.fist:
            self.trail.append((t, pos.copy()))
        while self.trail and t - self.trail[0][0] > TRAIL_TIME:
            self.trail.popleft()

        if self.halo > 0.01 or self.effects:
            busy = bool(self.effects) or self.speed > 400 or abs(self.halo - self._drawn_halo) > 0.05 \
                or s.fist or s.point or self.closing > 0.02 or abs(self.lock - self._drawn_lock) > 0.02
            if busy or self._cursor_img is None or t - self._cursor_t >= 1 / 30:
                img, ox, oy = self._cursor(t, pos, env)
                self._cursor_img, self._cursor_t = img, t
                self._drawn_halo, self._drawn_lock = self.halo, self.lock
                out["cursor"] = (img, ox, oy)
            else:  # nothing changing fast: the last drawing, moved to where the pointer is now
                h = self._cursor_img.shape[0]
                out["cursor"] = (self._cursor_img, int(round(pos[0] - h / 2)), int(round(pos[1] - h / 2)))
        else:
            out["cursor"] = None
            self._cursor_img = None
        out.update(self._corners(t, pos, env))
        out["hud"] = self._hud(t, pos, env) if HUD else None
        return out

    # -- the sprite that follows the pointer ------------------------------------------
    def _ink(self, env):
        """Contrast edge for strokes: dark on light backgrounds, a faint dark edge on dark ones."""
        if env.bg > 0.55:
            return (8, 10, 16), 0.55
        return (0, 0, 0), 0.38

    def _cursor(self, t, pos, env):
        k = env.scale
        S = int(SPRITE * k) // 2 * 2
        cv_ = Canvas(S, S)
        c = S / 2
        ox, oy = pos[0] - c, pos[1] - c       # sprite origin on screen
        ink = self._ink(env)
        a = self.halo
        col = self.color
        s = self.snap
        eye = s.eye or {}
        sp = min(self.speed / 2500.0, 1.0)
        R = RING_R * k * (1 + 0.22 * sp) * (1 - 0.32 * self.lock)
        w = max(1.6, 2.2 * k)
        glow = 0 if env.reduced else 5 * k

        # comet trail
        if len(self.trail) > 2 and not env.reduced and a > 0.05:
            pts = [(p[0] - ox, p[1] - oy) for _, p in self.trail]
            n = len(pts)
            for b in range(3):  # tail to head: thinner and fainter toward the tail
                i0, i1 = max(1, n * b // 3), n * (b + 1) // 3 + 1
                seg = pts[i0 - 1:i1]
                if len(seg) >= 2:
                    f = (b + 1) / 3
                    cv_.stroke(poly(seg), max(1, w * (0.5 + 1.2 * f)), col,
                               a * 0.6 * f * sp ** 0.5, (ink[0], ink[1] * 0.5), glow=0)

        if a > 0.01:
            # the scope ring: four arcs whose gaps close as the click locks on
            gap = 26 * (1 - self.lock)
            arcs = [arc(c, c, R, self.spin + q * 90 + gap / 2, self.spin + (q + 1) * 90 - gap / 2)
                    for q in range(4)]
            cv_.stroke(arcs + [disc(c, c, 2.2 * k * (1 + self.lock))], w, col, a, ink, glow=glow)
            # outer ticks: a crosshair that slides in as the lock tightens
            tick_in, tick_out = R + 4 * k + 5 * k * (1 - self.lock), R + 11 * k + 5 * k * (1 - self.lock)
            ticks = []
            for q in range(4):
                ang = math.radians(q * 90 + 45 * (1 - self.lock))
                ca, sa = math.cos(ang), math.sin(ang)
                ticks.append(poly([(c + ca * tick_in, c + sa * tick_in), (c + ca * tick_out, c + sa * tick_out)]))
            cv_.stroke(ticks, w * 0.8, col, a * (0.45 + 0.55 * self.lock), ink, glow=0)

            if eye.get("active") or self.closing > 0.02:
                self._eye_glyph(cv_, c, R, k, w, ink, a, eye, glow)
            if s.fist:
                self._fist(cv_, c, R, k, w, ink, a, s.fist, ox, oy, glow)
            if s.point:
                self._point(cv_, c, R, k, w, ink, a, s.point, t, env)
            if s.abacus:
                dash = 12
                cv_.stroke([arc(c, c, R + 15 * k, -self.spin * 1.5 + q * 360 / dash,
                                -self.spin * 1.5 + q * 360 / dash + 360 / dash * 0.55) for q in range(dash)],
                           w * 0.9, PALETTE["abacus"], a, ink, glow=glow)
                lab = self.text.img("Abacus", int(11 * k), (255, 255, 255), bold=True, shadow=(0, 0, 0, 170))
                cv_.blit(lab, c - lab.shape[1] / 2, c + R + 21 * k, a)

        for e in self.effects:
            self._effect(cv_, e, t, ox, oy, k, w, ink, glow)
        return cv_.bgra(), int(round(ox)), int(round(oy))

    def _eye_glyph(self, cv_, c, R, k, w, ink, a, eye, glow):
        head = eye.get("style") == "head"
        col = PALETTE["head"] if head else PALETTE["eye"]
        rr = R + 13 * k
        if head:
            # compass: four short marks, and a pointer toward where the head is taking it
            marks = []
            for q in range(4):
                ang = math.radians(q * 90)
                marks.append(poly([(c + math.cos(ang) * (rr - 3 * k), c + math.sin(ang) * (rr - 3 * k)),
                                   (c + math.cos(ang) * (rr + 3 * k), c + math.sin(ang) * (rr + 3 * k))]))
            cv_.stroke(marks, w, col, a, ink)
            v = self.vel
            if float(np.linalg.norm(v)) > 60:
                ang = math.atan2(v[1], v[0])
                tip = (c + math.cos(ang) * (rr + 9 * k), c + math.sin(ang) * (rr + 9 * k))
                l = (c + math.cos(ang + 0.32) * rr, c + math.sin(ang + 0.32) * rr)
                r = (c + math.cos(ang - 0.32) * rr, c + math.sin(ang - 0.32) * rr)
                cv_.stroke(poly([l, tip, r], closed=True), w, col, a, ink, glow=glow)
        else:
            # an almond around the ring; the lids close as the eyes are held shut
            open_ = 1 - 0.85 * self.closing
            n = 28
            lids = []
            for sign in (-1, 1):
                pts = []
                for i in range(n + 1):
                    u = -1 + 2 * i / n
                    pts.append((c + u * rr * 1.15, c + sign * rr * 0.55 * open_ * (1 - u * u)))
                lids.append(poly(pts))
            cv_.stroke(lids, w, col, a, ink, glow=glow)
        if self.closing > 0.02:
            cv_.stroke(arc(c, c, rr + 7 * k, -90, -90 + 360 * min(self.closing, 1.0)), w * 1.2,
                       col, a, ink, glow=glow)

    def _fist(self, cv_, c, R, k, w, ink, a, f, ox, oy, glow):
        if f.get("drag"):
            anc = f.get("anchor")
            if anc is not None:
                ax, ay = anc[0] - ox, anc[1] - oy
                d = math.hypot(ax - c, ay - c)
                if d > R:  # a dashed tether back toward the anchor (clipped to the sprite)
                    ux, uy = (ax - c) / d, (ay - c) / d
                    step = 9 * k
                    q = R + 4 * k
                    dashes = []
                    while q < min(d, c * 1.4):
                        dashes.append(poly([(c + ux * q, c + uy * q),
                                            (c + ux * (q + step * 0.55), c + uy * (q + step * 0.55))]))
                        q += step
                    cv_.stroke(dashes, w * 0.8, PALETTE["drag"], a * 0.8, ink)
            return
        p = 1.0 if f.get("clicked") else float(f.get("progress", 0.0))
        col = PALETTE["right"]
        cv_.stroke(arc(c, c, R + 8 * k, 0, 360), w * 0.6, col, a * 0.25, ink)
        cv_.stroke(arc(c, c, R + 8 * k, -90, -90 + 360 * min(p, 1.0)), w * 1.4, col, a, ink, glow=glow)

    def _point(self, cv_, c, R, k, w, ink, a, point, t, env):
        d, charge, firing = point
        if d in ("up", "down"):
            col = PALETTE["scroll"]
            sign = -1 if d == "up" else 1
            if firing:
                if not env.reduced:
                    self.scroll_phase = (self.scroll_phase + 0.035) % 1.0
                for i in range(3):
                    f = (i / 3 + self.scroll_phase) % 1.0
                    y = c + sign * (R + 10 * k + f * 34 * k)
                    cv_.stroke(chevron(c, y, 6 * k, 90 * sign), w, col, a * (1 - f) ** 0.8, ink, glow=0)
            else:
                cv_.stroke(arc(c, c, R + 8 * k, -90, -90 + 360 * charge), w * 1.2, col, a * 0.9, ink)
                cv_.stroke(chevron(c, c + sign * (R + 14 * k), 6 * k, 90 * sign), w, col, a * charge, ink)
        else:
            col = PALETTE["tab"]
            sign = 1 if d == "right" else -1
            if not firing:
                cv_.stroke(arc(c, c, R + 8 * k, -90, -90 + 360 * charge), w * 1.2, col, a * 0.9, ink)
            for i in range(2):
                cv_.stroke(chevron(c + sign * (R + 12 * k + i * 8 * k), c, 6 * k, 0 if sign > 0 else 180),
                           w, col, a * (charge if not firing else 1.0) * (1 - 0.35 * i), ink)

    def _effect(self, cv_, e, t, ox, oy, k, w, ink, glow):
        u = (t - e.t0) / e.dur
        if u < 0:
            return
        x, y = e.x - ox, e.y - oy
        fade = (1 - u) ** 1.5
        if e.kind == "ripple":
            r = RING_R * k * (0.7 + 2.4 * ease_out(u))
            if e.data.get("dash"):
                cv_.stroke([arc(x, y, r, q * 36 + u * 80, q * 36 + u * 80 + 20) for q in range(10)],
                           max(1, w * (1.6 - u)), e.color, fade, ink, glow=glow)
            else:
                cv_.stroke(ring(x, y, r), max(1, w * (1.8 - 1.2 * u)), e.color, fade, ink, glow=glow)
        elif e.kind == "sparks":
            sparks = []
            for q in range(8):
                ang = math.radians(q * 45 + 22.5)
                r0 = RING_R * k * (1.0 + 1.6 * ease_out(u))
                r1 = r0 + 7 * k * (1 - u)
                sparks.append(poly([(x + math.cos(ang) * r0, y + math.sin(ang) * r0),
                                    (x + math.cos(ang) * r1, y + math.sin(ang) * r1)]))
            cv_.stroke(sparks, w * 0.9, e.color, fade, ink)
        elif e.kind == "pulse":
            cv_.stroke(ring(x, y, RING_R * k * (1 + 0.8 * ease_out(u))), w, e.color, fade * 0.8, ink, glow=glow)
        elif e.kind == "sweep":
            sgn = e.data["dir"]
            for i in range(3):
                xx = x + sgn * (RING_R * k + (10 + 30 * ease_out(u) + i * 9) * k)
                cv_.stroke(chevron(xx, y, 7 * k, 0 if sgn > 0 else 180), w * 1.1, e.color,
                           fade * (1 - 0.3 * i), ink, glow=glow)
        elif e.kind == "bloom":
            cv_.stroke(ring(x, y, RING_R * k * (1.2 + 1.2 * ease_out(u))), w, e.color, fade * 0.9, ink, glow=glow)
            g = {"music": "♪", "terminal": ">_", "dictate": "Dictation", "eye_toggle": "◉",
                 "switcher": "Alt+Tab"}.get(e.data.get("glyph"), "")
            if g:
                lab = self.text.img(g, int(13 * k), e.color, bold=True, shadow=(0, 0, 0, 180))
                cv_.blit(lab, x - lab.shape[1] / 2, y - RING_R * k * 2.4 - 10 * k * u, fade)

    # -- viewfinder corners: window minimize / maximize, and a fist drag's selection -------
    def _corner_img(self, k, col, a, which):
        key = (round(k, 2), tuple(int(v) for v in col), round(a, 2), which)
        hit = self.corner_cache.get(key)
        if hit is not None:
            return hit
        L = 26 * k
        pad = 8 * k
        S = int(L + 2 * pad)
        cv_ = Canvas(S, S)
        x0, y0 = pad, pad
        x1, y1 = S - pad, S - pad
        pts = {0: [(x0, y1), (x0, y0), (x1, y0)], 1: [(x0, y0), (x1, y0), (x1, y1)],
               2: [(x1, y0), (x1, y1), (x0, y1)], 3: [(x1, y1), (x0, y1), (x0, y0)]}[which]
        cv_.stroke(poly(pts), max(2, 3 * k), col, a, ((0, 0, 0), 0.45), glow=5 * k)
        img = cv_.bgra()
        if len(self.corner_cache) > 120:
            self.corner_cache.clear()
        self.corner_cache[key] = img
        return img

    def _corners(self, t, pos, env):
        out = {"anchor": None, "c0": None, "c1": None, "c2": None, "c3": None}
        k = env.scale
        rect, col, a = None, None, 0.0
        s = self.snap
        if s.fist and s.fist.get("drag") and s.fist.get("anchor") is not None:
            ax, ay = s.fist["anchor"]
            rect = (min(ax, pos[0]), min(ay, pos[1]), max(ax, pos[0]), max(ay, pos[1]))
            col, a = PALETTE["drag"], 0.95
            # the anchor: a small locked target where the drag began
            S = int(40 * k)
            cv_ = Canvas(S, S)
            cv_.stroke(ring(S / 2, S / 2, 7 * k), max(2, 2 * k), col, 1.0, ((0, 0, 0), 0.45), glow=4 * k)
            cv_.stroke(disc(S / 2, S / 2, 2.2 * k), 1, col, 1.0, ((0, 0, 0), 0.45))
            out["anchor"] = (cv_.bgra(), int(ax - S / 2), int(ay - S / 2))
        elif self.window_fx is not None:
            kind, r0, r1, t0 = self.window_fx
            u = (t - t0) / 0.5
            if u >= 1:
                self.window_fx = None
            else:
                e = ease_out(u) if not env.reduced else 1.0
                rect = tuple(p + (q - p) * e for p, q in zip(r0, r1))
                col, a = PALETTE["window"], (1 - u) ** 1.2 if kind == "minimize" else min(1.0, 2.5 * (1 - u))
        if rect is None or (rect[2] - rect[0] < 6 and rect[3] - rect[1] < 6):
            return out
        img = [self._corner_img(k, col, round(a * 10) / 10, i) for i in range(4)]
        S = img[0].shape[0]
        pad = int(8 * k)
        l, tp, r, b = rect
        out["c0"] = (img[0], int(l - pad), int(tp - pad))
        out["c1"] = (img[1], int(r - S + pad), int(tp - pad))
        out["c2"] = (img[2], int(r - S + pad), int(b - S + pad))
        out["c3"] = (img[3], int(l - pad), int(b - S + pad))
        return out

    # -- the HUD capsule -------------------------------------------------------------
    def _status(self, t):
        """(title, colour) for the HUD."""
        s = self.snap
        eye = s.eye or {}
        if s.abacus:
            return "Abacus is using the mouse", PALETTE["abacus"]
        if s.mode == "SWITCHER":
            return "Alt+Tab  ·  move a hand, tap to open", PALETTE["tab"]
        if s.fist:
            if s.fist.get("drag"):
                return "Selecting", PALETTE["drag"]
            return ("Right click" if s.fist.get("clicked") else "Hold still for right click"), PALETTE["right"]
        if s.point:
            d = s.point[0]
            if d in ("up", "down"):
                return ("Scrolling " + d) if s.point[2] else "Scroll " + d, PALETTE["scroll"]
            return ("Next tab" if d == "right" else "Previous tab"), PALETTE["tab"]
        if self.closing > 0.05:
            return "Keep your eyes closed…", PALETTE["eye"]
        if s.engaged:
            return ("Click" if s.locked else "Pointer"), self.color
        if eye.get("active"):
            if eye.get("style") == "head":
                return "Head steering", PALETTE["head"]
            return ("Eyes  ·  jump" if eye.get("style") == "hybrid" else "Eyes  ·  follow"), PALETTE["eye"]
        if s.hands:
            return "Ready", PALETTE["ready"]
        return "Gesture Control", PALETTE["ready"]

    def _hint(self):
        s = self.snap
        if s.abacus:
            return "keep your hands still for a moment"
        if s.mode == "SWITCHER":
            return "two hands closed together cancels"
        if s.fist:
            return ("open your hand to finish" if s.fist.get("drag") or s.fist.get("clicked")
                    else "move now to select instead")
        if s.engaged:
            return "lift middle finger = click  ·  fist = right click"
        if "left" in s.hands and not s.point:
            return "point up/down = scroll  ·  left/right = tab"
        if "right" in s.hands and not s.engaged:
            return "point your right index to take the pointer"
        if (s.eye or {}).get("active"):
            return "close both eyes ~1 s to switch off"
        return "raise a hand to begin"

    def _hud(self, t, pos, env):
        s = self.snap
        k = env.scale
        W, H = int(HUD_WIDTH * k), int(HUD_HEIGHT * k)
        if env.fullscreen:
            W, H = int(W * 0.62), int(H * 0.82)
        if s.hands:
            self.last_hands_t = t
        recent = t - self.toast_t < 2.5
        active = bool(s.hands) or s.abacus or s.mode == "SWITCHER" or (s.eye or {}).get("active")
        if env.fullscreen:
            want = 1.0 if recent or s.mode == "SWITCHER" or s.abacus else 0.0
        else:
            want = 1.0 if (active or recent or t - self.last_hands_t < HUD_LINGER) else 0.0
        dt = getattr(self, "dt", 0.016)
        self.hud_a = ease(self.hud_a, want, dt, 0.08 if want > self.hud_a else 0.35)
        if self.hud_a < 0.02:
            self.hud_key = None
            return None

        l, tp, r, b = env.work
        margin = int(18 * k)
        x = int((l + r) / 2 - W / 2)
        y_bottom, y_top = b - H - margin, tp + margin
        # step out of the pointer's way: switch edges when it comes near
        here = y_bottom if self.hud_edge == "bottom" else y_top
        near = (x - 60 * k <= pos[0] <= x + W + 60 * k) and (here - 70 * k <= pos[1] <= here + H + 70 * k)
        if near:
            self.hud_edge = "top" if self.hud_edge == "bottom" else "bottom"
        goal = y_bottom if self.hud_edge == "bottom" else y_top
        if self.hud_y is None or env.reduced or abs(self.hud_y - goal) > (b - tp):
            self.hud_y = goal
        else:
            self.hud_y = ease(self.hud_y, goal, dt, 0.09)

        title, tcol = self._status(t)
        sub = self.toast if recent else self._hint()
        key = (W, H, title, tuple(int(v) for v in tcol), sub, tuple(sorted(s.hands)), s.view,
               round(self.hud_a, 1), env.light, env.fullscreen,
               self._hand_state("left"), self._hand_state("right"), bool((s.eye or {}).get("active")))
        if key != self.hud_key:
            self.hud_key = key
            self.hud_img = self._draw_hud(W, H, k, title, tcol, sub, env)
        img = self.hud_img
        return img, x - int(30 * k), int(round(self.hud_y)) - int(30 * k)

    def _hand_state(self, role):
        s = self.snap
        if role not in s.hands:
            return None
        if role == "right":
            if s.fist:
                return "drag" if s.fist.get("drag") else "right"
            return "pointer" if s.engaged else "ready"
        if s.point:
            return "scroll" if s.point[0] in ("up", "down") else "tab"
        return "ready"

    def _draw_hud(self, W, H, k, title, tcol, sub, env):
        pad = int(30 * k)
        cv_ = Canvas(W + 2 * pad, H + 2 * pad)
        a = self.hud_a
        light = env.light if THEME == "auto" else THEME == "light"
        glass = (248, 249, 252) if light else (16, 19, 27)
        fg = (20, 24, 32) if light else (240, 243, 248)
        dim = (95, 104, 120) if light else (140, 150, 168)
        rad = H / 2
        x0, y0, x1, y1 = pad, pad, pad + W, pad + H

        def capsule(m, w, inset=0.0):
            P = Canvas.P
            r = int(round((rad - inset) * 16))
            cv2.rectangle(m, P(x0 + rad, y0 + inset), P(x1 - rad, y1 - inset), 255, -1, cv2.LINE_AA, 4)
            cv2.circle(m, P(x0 + rad, (y0 + y1) / 2), r, 255, -1, cv2.LINE_AA, 4)
            cv2.circle(m, P(x1 - rad, (y0 + y1) / 2), r, 255, -1, cv2.LINE_AA, 4)

        # drop shadow, glass body, a hairline rim and a coloured underline
        m = cv_.mask()
        capsule(m, 0)
        cv_.fill(m, (0, 0, 0), a * (0.22 if light else 0.5), blur=8 * k)
        cv_.fill(m, glass, a * (0.95 if light else 0.90))
        P = Canvas.P
        rim = cv_.mask()
        capsule(rim, 0)
        inner = cv_.mask()
        capsule(inner, 0, inset=max(1.0, k))
        rim = cv2.subtract(rim, inner)
        cv_.fill(rim, (0, 0, 0) if light else (255, 255, 255), a * (0.10 if light else 0.12))
        bar = cv_.mask()
        bw = W * 0.28
        cv2.rectangle(bar, P((x0 + x1) / 2 - bw / 2, y1 - 3 * k), P((x0 + x1) / 2 + bw / 2, y1 - 1.5 * k),
                      255, -1, cv2.LINE_AA, 4)
        cv_.fill(bar, tcol, a * 0.9, blur=1.2 * k)
        cv_.fill(bar, tcol, a * 0.9)

        # the two hands: L and R badges, lit in the colour of what each hand is doing
        cy = (y0 + y1) / 2
        bx = x0 + rad * 0.95
        for i, role in enumerate(("left", "right")):
            st = self._hand_state(role)
            cx = bx + i * 30 * k
            col = PALETTE.get(st, PALETTE["ready"]) if st else dim
            if st:
                cv_.stroke(disc(cx, cy, 11 * k), 1, col, a * (0.95 if st != "ready" else 0.55),
                           ((0, 0, 0), 0.0), glow=3 * k)
                lab = self.text.img("L" if role == "left" else "R", int(11 * k), (12, 14, 20), bold=True)
            else:
                cv_.stroke(ring(cx, cy, 10 * k), max(1, 1.3 * k), dim, a * 0.8, ((0, 0, 0), 0.0))
                lab = self.text.img("L" if role == "left" else "R", int(11 * k), dim, bold=True)
            cv_.blit(lab, cx - lab.shape[1] / 2, cy - lab.shape[0] / 2, a)

        # title and the line under it
        tx = bx + 30 * k + 22 * k
        compact = env.fullscreen
        t_img = self.text.img(title, int((13 if compact else 15) * k), fg, bold=True)
        if compact:
            cv_.blit(t_img, tx, cy - t_img.shape[0] / 2, a)
        else:
            s_img = self.text.img(sub, int(11.5 * k), dim)
            room = (x1 - rad * 0.9 - 64 * k) - tx
            if s_img.shape[1] > room:  # too long: trim with an ellipsis
                cut = max(4, int(len(sub) * room / s_img.shape[1]) - 2)
                s_img = self.text.img(sub[:cut].rstrip() + "…", int(11.5 * k), dim)
            cv_.blit(t_img, tx, cy - t_img.shape[0] + 3 * k, a)
            cv_.blit(s_img, tx, cy + 1 * k, a)

        # camera position chip on the right
        chip = self.text.img(self.snap.view.upper(), int(9.5 * k), dim, bold=True)
        cxr = x1 - rad * 0.7 - chip.shape[1]
        eye = self.snap.eye or {}
        if eye.get("active"):
            ec = PALETTE["head"] if eye.get("style") == "head" else PALETTE["eye"]
            cv_.stroke(disc(cxr - 9 * k, cy, 3.2 * k), 1, ec, a, ((0, 0, 0), 0.0), glow=3 * k)
        cv_.blit(chip, cxr, cy - chip.shape[0] / 2, a)
        return cv_.bgra()


# ---- Windows host ------------------------------------------------------------------
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WS_EX = 0x80000 | 0x20 | 0x8 | 0x80 | 0x8000000   # layered, transparent, topmost, toolwindow, noactivate
WS_POPUP = 0x80000000
ULW_ALPHA = 2
SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
HWND_TOPMOST = wt.HWND(-1)
SWP = 0x0001 | 0x0002 | 0x0010   # nosize, nomove, noactivate
WDA_EXCLUDEFROMCAPTURE = 0x11
LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR)]


def _sig(fn, res, args):
    fn.restype, fn.argtypes = res, args


_sig(user32.CreateWindowExW, wt.HWND, [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU,
                                       wt.HINSTANCE, wt.LPVOID])
_sig(user32.DefWindowProcW, LRESULT, [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM])
_sig(user32.RegisterClassW, wt.ATOM, [ctypes.POINTER(WNDCLASSW)])
_sig(user32.UpdateLayeredWindow, wt.BOOL, [wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE),
                                           wt.HDC, ctypes.POINTER(wt.POINT), wt.COLORREF,
                                           ctypes.POINTER(BLENDFUNCTION), wt.DWORD])
_sig(user32.ShowWindow, wt.BOOL, [wt.HWND, ctypes.c_int])
_sig(user32.SetWindowPos, wt.BOOL, [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, wt.UINT])
_sig(user32.DestroyWindow, wt.BOOL, [wt.HWND])
_sig(user32.GetCursorPos, wt.BOOL, [ctypes.POINTER(wt.POINT)])
_sig(user32.MonitorFromPoint, wt.HMONITOR, [wt.POINT, wt.DWORD])
_sig(user32.GetMonitorInfoW, wt.BOOL, [wt.HMONITOR, ctypes.POINTER(MONITORINFO)])
_sig(user32.GetForegroundWindow, wt.HWND, [])
_sig(user32.GetWindowRect, wt.BOOL, [wt.HWND, ctypes.POINTER(wt.RECT)])
_sig(user32.GetClassNameW, ctypes.c_int, [wt.HWND, wt.LPWSTR, ctypes.c_int])
_sig(user32.GetDC, wt.HDC, [wt.HWND])
_sig(user32.ReleaseDC, ctypes.c_int, [wt.HWND, wt.HDC])
_sig(user32.PeekMessageW, wt.BOOL, [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT])
_sig(user32.TranslateMessage, wt.BOOL, [ctypes.POINTER(wt.MSG)])
_sig(user32.DispatchMessageW, LRESULT, [ctypes.POINTER(wt.MSG)])
_sig(user32.SystemParametersInfoW, wt.BOOL, [wt.UINT, wt.UINT, ctypes.c_void_p, wt.UINT])
_sig(gdi32.CreateCompatibleDC, wt.HDC, [wt.HDC])
_sig(gdi32.DeleteDC, wt.BOOL, [wt.HDC])
_sig(gdi32.CreateDIBSection, wt.HBITMAP, [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p),
                                          wt.HANDLE, wt.DWORD])
_sig(gdi32.SelectObject, wt.HGDIOBJ, [wt.HDC, wt.HGDIOBJ])
_sig(gdi32.DeleteObject, wt.BOOL, [wt.HGDIOBJ])
_sig(gdi32.BitBlt, wt.BOOL, [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HDC,
                             ctypes.c_int, ctypes.c_int, wt.DWORD])
_sig(kernel32.GetModuleHandleW, wt.HMODULE, [wt.LPCWSTR])
try:
    _sig(user32.SetWindowDisplayAffinity, wt.BOOL, [wt.HWND, wt.DWORD])
except AttributeError:
    pass


def _bmi(w, h):
    b = BITMAPINFOHEADER()
    b.biSize, b.biWidth, b.biHeight = ctypes.sizeof(BITMAPINFOHEADER), w, -h  # top-down rows
    b.biPlanes, b.biBitCount, b.biCompression = 1, 32, 0
    return b


class Layer:
    """One click-through, always-on-top window showing a premultiplied BGRA image."""

    def __init__(self, hinst, cls_name, name):
        self.hwnd = user32.CreateWindowExW(WS_EX, cls_name, name, WS_POPUP, 0, 0, 1, 1, None, None, hinst, None)
        if not self.hwnd:
            raise OSError("CreateWindowExW failed (%d)" % ctypes.get_last_error())
        if HIDE_FROM_CAPTURE:
            try:
                user32.SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE)
            except Exception:
                pass
        self.dc = gdi32.CreateCompatibleDC(None)
        self.bmp = None
        self.bits = ctypes.c_void_p()
        self.size = (0, 0)
        self.shown = False
        self.last = None

    def present(self, img, x, y):
        h, w = img.shape[:2]
        if (w, h) != self.size:
            if self.bmp:
                gdi32.DeleteObject(self.bmp)
            bmi = _bmi(w, h)
            self.bmp = gdi32.CreateDIBSection(self.dc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
            gdi32.SelectObject(self.dc, self.bmp)
            self.size = (w, h)
            self.last = None
        if self.last is not img:
            ctypes.memmove(self.bits, np.ascontiguousarray(img).ctypes.data, w * h * 4)
            self.last = img
        blend = BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        user32.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(wt.POINT(int(x), int(y))),
                                   ctypes.byref(wt.SIZE(w, h)), self.dc, ctypes.byref(wt.POINT(0, 0)),
                                   0, ctypes.byref(blend), ULW_ALPHA)
        if not self.shown:
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            self.shown = True

    def hide(self):
        if self.shown:
            user32.ShowWindow(self.hwnd, SW_HIDE)
            self.shown = False

    def raise_(self):
        if self.shown:
            user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP)

    def close(self):
        user32.DestroyWindow(self.hwnd)
        if self.bmp:
            gdi32.DeleteObject(self.bmp)
        gdi32.DeleteDC(self.dc)


def windows_theme():
    """(light theme?, accent RGB or None) from the registry."""
    import winreg
    light, accent = False, None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            light = winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 1
    except OSError:
        pass
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM") as k:
            v = winreg.QueryValueEx(k, "AccentColor")[0]
            accent = (v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF)
    except OSError:
        pass
    return light, accent


def reduced_motion():
    if REDUCED_MOTION is not None:
        return REDUCED_MOTION
    on = wt.BOOL(1)
    try:
        user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    except Exception:
        return False
    return not on.value


def monitor_at(x, y):
    """(monitor rect, work rect, scale) of the monitor under (x, y), physical pixels."""
    hmon = user32.MonitorFromPoint(wt.POINT(int(x), int(y)), 2)
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(MONITORINFO)
    user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
    rm, rw = mi.rcMonitor, mi.rcWork
    scale = 1.0
    try:
        dx, dy = wt.UINT(), wt.UINT()
        ctypes.windll.shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy))
        scale = max(dx.value, 96) / 96.0
    except Exception:
        pass
    return (rm.left, rm.top, rm.right, rm.bottom), (rw.left, rw.top, rw.right, rw.bottom), scale


SHELL_CLASSES = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd", "GestureOverlay"}


def foreground():
    """(rect, class name) of the foreground window, or (None, "")."""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None, ""
    rc = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rc))
    buf = ctypes.create_unicode_buffer(64)
    user32.GetClassNameW(hwnd, buf, 64)
    return (rc.left, rc.top, rc.right, rc.bottom), buf.value


class BackgroundProbe:
    """Mean luminance of the screen around a point (our layered windows are not in it)."""

    N = 40

    def __init__(self):
        self.screen = user32.GetDC(None)
        self.dc = gdi32.CreateCompatibleDC(self.screen)
        self.bits = ctypes.c_void_p()
        bmi = _bmi(self.N, self.N)
        self.bmp = gdi32.CreateDIBSection(self.dc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        gdi32.SelectObject(self.dc, self.bmp)

    def sample(self, x, y):
        n = self.N
        gdi32.BitBlt(self.dc, 0, 0, n, n, self.screen, int(x) - n // 2, int(y) - n // 2, 0x00CC0020)  # SRCCOPY
        buf = (ctypes.c_ubyte * (n * n * 4)).from_address(self.bits.value)
        a = np.frombuffer(buf, np.uint8).reshape(n, n, 4).astype(np.float32)
        lum = (0.0722 * a[..., 0] + 0.7152 * a[..., 1] + 0.2126 * a[..., 2]) / 255
        return float(lum.mean())

    def close(self):
        gdi32.DeleteObject(self.bmp)
        gdi32.DeleteDC(self.dc)
        user32.ReleaseDC(None, self.screen)


class Overlay:
    """Runs a Scene on its own thread and puts its sprites on the desktop.

    push(snapshot) and act(label, t) are safe to call from any thread.  If anything about the
    windows fails, the overlay logs it and stays out of the way (gestures keep working)."""

    NAMES = ("hud", "c0", "c1", "c2", "c3", "anchor", "cursor")   # back to front

    def __init__(self, scene=None):
        self.scene = scene or Scene()
        self.lock = threading.Lock()
        self.snap = Snapshot()
        self.events = []
        self.stop_flag = False
        self.failed = False
        self.thread = threading.Thread(target=self._guard, name="overlay", daemon=True)
        self.thread.start()

    # -- from the gesture thread ---------------------------------------------------
    def push(self, snap):
        with self.lock:
            self.snap = snap

    def act(self, label, t=None, kind=None):
        """An action happened (the label Engine._act logs).  Window actions read the foreground
        window now, before the action changes it."""
        k = kind or classify(label)
        fg = None
        if k == "minimize":
            fg = foreground()[0]
        pt = wt.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        with self.lock:
            self.events.append((label, k, (pt.x, pt.y), fg))

    def close(self):
        self.stop_flag = True
        self.thread.join(timeout=2.0)

    # -- the overlay thread ------------------------------------------------------
    def _guard(self):
        try:
            self._run()
        except Exception:
            self.failed = True
            log.exception("desktop overlay unavailable")

    def _run(self):
        winmm = ctypes.WinDLL("winmm")
        winmm.timeBeginPeriod(1)
        hinst = kernel32.GetModuleHandleW(None)
        self._proc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
        cls = WNDCLASSW(0, self._proc, 0, 0, hinst, None, None, None, None, "GestureOverlay")
        user32.RegisterClassW(ctypes.byref(cls))
        layers = {n: Layer(hinst, "GestureOverlay", "Gesture Control overlay " + n) for n in self.NAMES}
        probe = BackgroundProbe()
        env = Env()
        light, accent = windows_theme()
        env.light, env.accent, env.reduced = light, accent, reduced_motion()
        next_env = next_bg = next_theme = next_raise = 0.0
        msg = wt.MSG()
        pt = wt.POINT()
        idle = False
        log.info("desktop overlay running (capture %s)", "hidden" if HIDE_FROM_CAPTURE else "visible")
        try:
            while not self.stop_flag:
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):  # PM_REMOVE
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                t = time.perf_counter()
                user32.GetCursorPos(ctypes.byref(pt))
                pos = (pt.x, pt.y)
                if t >= next_env:
                    next_env = t + 0.25
                    env.monitor, env.work, env.scale = monitor_at(*pos)
                    rect, cls_name = foreground()
                    m = env.monitor
                    env.fullscreen = bool(rect and cls_name not in SHELL_CLASSES and rect[0] <= m[0]
                                          and rect[1] <= m[1] and rect[2] >= m[2] and rect[3] >= m[3])
                if t >= next_bg:
                    next_bg = t + 0.2
                    try:
                        env.bg = env.bg + (probe.sample(*pos) - env.bg) * 0.6
                    except Exception:
                        pass
                if t >= next_theme:
                    next_theme = t + 5.0
                    env.light, env.accent = windows_theme()
                    env.reduced = reduced_motion()
                with self.lock:
                    snap, events, self.events = self.snap, self.events, []
                self.scene.update(snap)
                for label, kind, where, fg in events:
                    env.fg_rect = fg
                    self.scene.event(label, t, where, env, kind)
                sprites = self.scene.frame(t, pos, env)
                for name in self.NAMES:
                    spr = sprites.get(name)
                    if spr is None:
                        layers[name].hide()
                    else:
                        layers[name].present(*spr)
                if t >= next_raise:  # other topmost windows (the camera preview) can cover us
                    next_raise = t + 1.0
                    for name in self.NAMES:
                        layers[name].raise_()
                idle = all(sprites.get(n) is None for n in self.NAMES)
                rate = OVERLAY_IDLE_FPS if idle else OVERLAY_FPS
                time.sleep(max(0.0, 1.0 / rate - (time.perf_counter() - t)))
        finally:
            for layer in layers.values():
                layer.close()
            probe.close()
            winmm.timeEndPeriod(1)


# ---- a standalone demo: python desktop_overlay.py --demo ------------------------------------
def _demo(seconds=14.0):
    """Walk through the overlay's states over the real desktop (no camera needed)."""
    logging.basicConfig(level=logging.INFO)
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass
    ov = Overlay()
    t0 = time.perf_counter()
    pt = wt.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    home = (pt.x, pt.y)
    steps = [
        (0.0, Snapshot(hands=("right",), engaged=True), None),
        (1.2, Snapshot(hands=("right",), engaged=True, locked=True), "Middle lift: click"),
        (2.2, Snapshot(hands=("right",), engaged=True), None),
        (3.0, Snapshot(hands=("right",), fist={"progress": 0.5, "anchor": home}), "Fist: hold still = right click, move now = select"),
        (3.6, Snapshot(hands=("right",), fist={"progress": 1.0, "clicked": True, "anchor": home}), "Fist: right click"),
        (4.6, Snapshot(hands=("left", "right"), engaged=True, point=("down", 0.6, False)), None),
        (5.2, Snapshot(hands=("left", "right"), engaged=True, point=("down", 1.0, True)), "Point down: scrolling down"),
        (7.0, Snapshot(hands=("left", "right"), engaged=True, point=("right", 1.0, True)), "Point right: next tab"),
        (8.2, Snapshot(hands=("right",), fist={"drag": True, "anchor": home}), "Fist drag: selecting"),
        (10.0, Snapshot(hands=(), eye={"active": True, "style": "hybrid"}), "Blink: eye pointer ON"),
        (11.5, Snapshot(hands=(), eye={"active": True, "style": "head"}, view="side"), None),
        (12.8, Snapshot(hands=("left",)), "Pinch: minimize"),
    ]
    i = 0
    while True:
        t = time.perf_counter() - t0
        if t > seconds:
            break
        while i < len(steps) and t >= steps[i][0]:
            _, snap, label = steps[i]
            ov.push(snap)
            if label:
                ov.act(label)
            i += 1
        # move the real pointer in a slow figure eight around where it started
        if t < 3.0 or 4.6 <= t < 10.0 or t >= 10.0:
            x = home[0] + 160 * math.sin(t * 1.3)
            y = home[1] + 70 * math.sin(t * 2.6)
            user32.SetCursorPos(int(x), int(y))
        time.sleep(1 / 60)
    user32.SetCursorPos(*home)
    ov.close()


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        _demo()
