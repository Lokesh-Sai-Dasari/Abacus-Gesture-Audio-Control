"""Abacus skins: restyle what any window looks like without touching the app itself.

How it works, for every app the same way:
  1. Capture the real pixels of a window (Windows.Graphics.Capture, accurate on HDR too).
  2. Recolor them (a Theme: hue rotation, tinted greys, optional dark-mode flip) and
     optionally put a backdrop (starfield / image) behind the app's main background color.
  3. Draw the result in a click-through window exactly on top of the original. Clicks and
     keys go straight to the real app underneath.

Our own windows are excluded from screen capture (WDA_EXCLUDEFROMCAPTURE), so step 1 always
sees the real app and never our recolored copy. Side effect: screenshots and screen shares
show the original colors, not the skin.

The taskbar mode moves the taskbar to the top by *mirroring* it: the real taskbar stays at
the bottom (covered by a slice of wallpaper), a copy is drawn in a top app bar, and clicks on
the copy are forwarded to the real button with UI Automation (no cursor movement), falling
back to a 0 ms mouse borrow for anything UIA can't press.

Usage:
  python abacus_skins.py presets
  python abacus_skins.py windows
  python abacus_skins.py theme  --window spotify --preset purple [--backdrop starfield] [--seconds 30]
  python abacus_skins.py taskbar-top [--seconds 30]
Stop with the global hotkey it prints (Ctrl+Alt+F12, or a Shift variant if taken), Ctrl+C, or --seconds.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import ctypes.wintypes as wt
import json
import logging
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("abacus.skins")

# OpenCV's transparent API: the same cv2 calls run on the GPU through OpenCL when handed a
# cv2.UMat. Turn off with ABACUS_SKINS_CPU=1.
GPU = cv2.ocl.haveOpenCL() and not os.environ.get("ABACUS_SKINS_CPU")
cv2.ocl.setUseOpenCL(GPU)

# ---------------------------------------------------------------- Win32 plumbing
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32")
shell32 = ctypes.WinDLL("shell32")
dwmapi = ctypes.WinDLL("dwmapi")
kernel32 = ctypes.WinDLL("kernel32")

try:  # physical pixels everywhere, so window rects match the captured frame
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    pass

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wt.UINT), ("style", wt.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON), ("hCursor", wt.HANDLE),
                ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR), ("hIconSm", wt.HICON)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                ("biClrImportant", wt.DWORD)]


class APPBARDATA(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("hWnd", wt.HWND), ("uCallbackMessage", wt.UINT),
                ("uEdge", wt.UINT), ("rc", wt.RECT), ("lParam", wt.LPARAM)]


user32.ValidateRect.argtypes = [wt.HWND, ctypes.c_void_p]
user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU,
                                   wt.HINSTANCE, wt.LPVOID]
user32.CreateWindowExW.restype = wt.HWND
user32.DestroyWindow.argtypes = [wt.HWND]
user32.SetLayeredWindowAttributes.argtypes = [wt.HWND, wt.COLORREF, wt.BYTE, wt.DWORD]
user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, wt.UINT]
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.GetDC.argtypes = [wt.HWND]
user32.GetDC.restype = wt.HDC
user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
user32.GetWindow.argtypes = [wt.HWND, wt.UINT]
user32.GetWindow.restype = wt.HWND
user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.IsWindow.argtypes = [wt.HWND]
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsIconic.argtypes = [wt.HWND]
user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
user32.FindWindowW.restype = wt.HWND
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.PeekMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT]
user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, wt.UINT, wt.UINT]
user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.LoadCursorW.argtypes = [wt.HINSTANCE, wt.LPVOID]
user32.LoadCursorW.restype = wt.HANDLE
user32.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM), wt.LPARAM]
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetForegroundWindow.restype = wt.HWND
user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
gdi32.SetDIBitsToDevice.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD, wt.DWORD,
                                    ctypes.c_int, ctypes.c_int, wt.UINT, wt.UINT, ctypes.c_void_p,
                                    ctypes.c_void_p, wt.UINT]
shell32.SHAppBarMessage.argtypes = [wt.DWORD, ctypes.POINTER(APPBARDATA)]
shell32.SHAppBarMessage.restype = ctypes.c_size_t
dwmapi.DwmGetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR,
                                                ctypes.POINTER(wt.DWORD)]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
kernel32.GetModuleHandleW.restype = wt.HMODULE

GWL_EXSTYLE = -20
WS_POPUP = 0x80000000
WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = 0x8, 0x20, 0x80
WS_EX_LAYERED, WS_EX_NOACTIVATE = 0x80000, 0x8000000
LWA_ALPHA = 0x2
WDA_EXCLUDEFROMCAPTURE = 0x11
SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_SHOWWINDOW = 0x1, 0x2, 0x4, 0x10, 0x40
HWND_TOP, HWND_TOPMOST = wt.HWND(0), wt.HWND(-1)
GW_HWNDPREV = 3
SW_HIDE = 0
WM_DESTROY, WM_ERASEBKGND, WM_PAINT = 0x2, 0x14, 0xF
WM_MOUSEACTIVATE, WM_HOTKEY = 0x21, 0x312
WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP = 0x202, 0x205, 0x208
WM_USER = 0x400
MA_NOACTIVATE = 3
ABM_NEW, ABM_REMOVE, ABM_QUERYPOS, ABM_SETPOS = 0, 1, 2, 3
ABE_TOP = 1
ABN_POSCHANGED = 1
DWMWA_EXTENDED_FRAME_BOUNDS, DWMWA_CLOAKED = 9, 14
MOD_ALT, MOD_CONTROL, MOD_SHIFT, VK_F12 = 0x1, 0x2, 0x4, 0x7B
HOTKEY_ID = 0xAB5
APPBAR_MSG = WM_USER + 0x5B

_handlers: dict[int, callable] = {}   # hwnd -> click handler


def _lift(hwnd) -> None:
    """Bring a non-topmost window of ours above the foreground app. Plain HWND_TOP is ignored
    for a background process, so pass through the topmost band and drop back out of it."""
    for after in (-1, -2):                       # HWND_TOPMOST, HWND_NOTOPMOST
        user32.SetWindowPos(hwnd, wt.HWND(after), 0, 0, 0, 0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


@WNDPROC
def _wndproc(hwnd, msg, wparam, lparam):
    if msg == WM_ERASEBKGND:
        return 1
    if msg == WM_PAINT:
        user32.ValidateRect(hwnd, None)
        return 0
    if msg == WM_MOUSEACTIVATE:
        return MA_NOACTIVATE
    h = _handlers.get(int(hwnd or 0))
    if h is not None and msg in (WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP, APPBAR_MSG):
        x = ctypes.c_short(lparam & 0xFFFF).value
        y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
        try:
            h(msg, x, y, wparam)
        except Exception:
            log.exception("window handler failed")
        return 0
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


_CLASS = "AbacusSkinSurface"
_class_ready = False


def _ensure_class() -> None:
    global _class_ready
    if _class_ready:
        return
    wc = WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
    wc.lpfnWndProc = _wndproc
    wc.hInstance = kernel32.GetModuleHandleW(None)
    wc.hCursor = user32.LoadCursorW(None, ctypes.c_void_p(32512))  # IDC_ARROW
    wc.lpszClassName = _CLASS
    if not user32.RegisterClassExW(ctypes.byref(wc)):
        err = ctypes.get_last_error()
        if err != 1410:  # class already exists
            raise ctypes.WinError(err)
    _class_ready = True


class Surface:
    """A borderless window we paint BGR frames into.

    click_through: clicks fall to whatever is underneath (WS_EX_TRANSPARENT + layered).
    hidden_from_capture: our own pixels never show up in screen capture.
    """

    def __init__(self, click_through: bool, topmost: bool, hidden_from_capture: bool = True,
                 alpha: int = 255):
        _ensure_class()
        ex = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        if click_through:
            ex |= WS_EX_TRANSPARENT
        if topmost:
            ex |= WS_EX_TOPMOST
        self.topmost = topmost
        self.hwnd = user32.CreateWindowExW(ex, _CLASS, "Abacus skin", WS_POPUP, 0, 0, 1, 1,
                                           None, None, kernel32.GetModuleHandleW(None), None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        # alpha=1: invisible but still catches clicks (used for click catchers)
        user32.SetLayeredWindowAttributes(self.hwnd, 0, alpha, LWA_ALPHA)
        if hidden_from_capture and not user32.SetWindowDisplayAffinity(self.hwnd,
                                                                      WDA_EXCLUDEFROMCAPTURE):
            log.warning("could not exclude window from capture (needs Windows 10 2004+)")
        self.rect = (0, 0, 0, 0)
        self.visible = False
        self._bmi = BITMAPINFOHEADER()
        self._bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        self._bmi.biPlanes, self._bmi.biBitCount = 1, 32

    def place(self, rect, insert_after=None) -> None:
        l, t, r, b = rect
        after = insert_after if insert_after is not None else (HWND_TOPMOST if self.topmost
                                                               else HWND_TOP)
        user32.SetWindowPos(self.hwnd, after, l, t, r - l, b - t,
                            SWP_NOACTIVATE | SWP_SHOWWINDOW)
        self.rect, self.visible = rect, True

    def raise_topmost(self) -> None:
        user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    def hide(self) -> None:
        if self.visible:
            user32.ShowWindow(self.hwnd, SW_HIDE)
            self.visible = False

    def paint(self, bgr: np.ndarray) -> None:
        h, w = bgr.shape[:2]
        bgra = bgr if bgr.shape[2] == 4 else cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra = np.ascontiguousarray(bgra)
        self._bmi.biWidth, self._bmi.biHeight = w, -h   # top-down rows
        hdc = user32.GetDC(self.hwnd)
        try:
            gdi32.SetDIBitsToDevice(hdc, 0, 0, w, h, 0, 0, 0, h,
                                    bgra.ctypes.data, ctypes.byref(self._bmi), 0)
        finally:
            user32.ReleaseDC(self.hwnd, hdc)

    def destroy(self) -> None:
        _handlers.pop(int(self.hwnd or 0), None)
        user32.DestroyWindow(self.hwnd)


def pump() -> bool:
    """Run pending window messages. Returns False when the stop hotkey was pressed."""
    msg = wt.MSG()
    keep = True
    budget = 200       # never let a message storm starve the render loop
    while budget and user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
        budget -= 1
        if budget == 0:
            log.debug("message storm: last message 0x%x", msg.message)
        if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
            keep = False
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))
    return keep


# ---------------------------------------------------------------- windows & capture
def window_title(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def process_name(hwnd) -> str:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        buf, n = ctypes.create_unicode_buffer(1024), wt.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return os.path.basename(buf.value).lower()
        return ""
    finally:
        kernel32.CloseHandle(h)


def frame_rect(hwnd) -> tuple[int, int, int, int]:
    """The visible window bounds (without the invisible resize border Windows 10/11 adds)."""
    r = wt.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r),
                                    ctypes.sizeof(r)) != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def _cloaked(hwnd) -> bool:
    v = wt.DWORD()
    dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(v), ctypes.sizeof(v))
    return bool(v.value)


def app_windows() -> list[dict]:
    out = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd) and not _cloaked(hwnd):
            ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            title = window_title(hwnd)
            l, t, r, b = frame_rect(hwnd)
            if title and not ex & WS_EX_TOOLWINDOW and r - l > 120 and b - t > 80:
                out.append({"hwnd": hwnd, "title": title, "process": process_name(hwnd),
                            "rect": (l, t, r, b), "minimized": bool(user32.IsIconic(hwnd))})
        return True

    user32.EnumWindows(cb, 0)
    return out


def find_window(query: str):
    q = query.lower().removesuffix(".exe")
    best, best_area = None, -1
    for w in app_windows():
        if q in w["title"].lower() or q == w["process"].removesuffix(".exe") \
                or q in w["process"]:
            l, t, r, b = w["rect"]
            area = (r - l) * (b - t) * (0 if w["minimized"] else 1)
            if area > best_area:
                best, best_area = w, area
    return best


class Screen:
    """Primary-monitor capture through Windows.Graphics.Capture.

    Our skin windows are excluded from capture, so this is always the real desktop.
    (DXGI Desktop Duplication was tried first: on an HDR display its 8-bit path boosts SDR
    content ~2.8x and clips everything above level 160, so skins came out washed out.
    Windows.Graphics.Capture gets a properly converted SDR surface.)

    Frames arrive on a capture thread only when the desktop changes (at most every 15 ms), so an
    idle desktop costs nothing; each changed frame is copied out because the buffer is reused.
    """

    def __init__(self, monitor_index: int = 1):
        from windows_capture import WindowsCapture
        self._lock = threading.Lock()
        self._new = threading.Event()
        self.frame = None
        self.serial = 0            # bumps whenever we took a fresh copy of a changed desktop
        self.roi = None            # (l, t, r, b): only this part is copied out (None = all)
        cap = WindowsCapture(cursor_capture=False, draw_border=False,
                             monitor_index=monitor_index, minimum_update_interval=15)

        @cap.event
        def on_frame_arrived(frame, control):
            buf = frame.frame_buffer
            with self._lock:
                roi = self.roi
                if self.frame is None or self.frame.shape != buf.shape:
                    self.frame = np.empty_like(buf)
                    roi = None
                if roi is None:
                    np.copyto(self.frame, buf)
                else:
                    l, t, r, b = roi
                    l, t = max(0, l - 8), max(0, t - 8)
                    self.frame[t:b + 8, l:r + 8] = buf[t:b + 8, l:r + 8]
                self.serial += 1
            self._new.set()

        @cap.event
        def on_closed():
            pass

        self._control = cap.start_free_threaded()
        if not self._new.wait(3):
            raise RuntimeError("screen capture returned no frame")
        self.h, self.w = self.frame.shape[:2]

    def latest(self) -> np.ndarray:
        return self.frame

    def crop(self, rect):
        """Crop the latest frame to rect clipped to the screen; returns (BGR pixels, rect)."""
        l, t, r, b = rect
        l, t, r, b = max(l, 0), max(t, 0), min(r, self.w), min(b, self.h)
        if r - l < 8 or b - t < 8:
            return None, None
        frame = self.latest()
        with self._lock:
            return cv2.cvtColor(frame[t:b, l:r], cv2.COLOR_BGRA2BGR), (l, t, r, b)

    def close(self):
        try:
            self._control.stop()
        except Exception:
            pass


# ---------------------------------------------------------------- themes
def _deg(d: float) -> int:          # degrees -> OpenCV HSV_FULL hue units (0..255)
    return int(round(d / 360 * 256)) % 256


COLOR_HUES = {  # degrees on the color wheel
    "red": 0, "crimson": 350, "orange": 28, "amber": 40, "gold": 45, "yellow": 52,
    "lime": 90, "green": 125, "emerald": 145, "mint": 155, "teal": 172, "cyan": 186,
    "sky": 200, "blue": 218, "navy": 225, "indigo": 245, "violet": 265, "purple": 278,
    "lavender": 270, "magenta": 300, "pink": 325, "rose": 340,
}


def parse_hue(color) -> float | None:
    """'purple', 'light blue', '#8a2be2', '280' or 280 -> hue in degrees (None for none/grey)."""
    if color is None or color == "":
        return None
    if isinstance(color, (int, float)):
        return float(color) % 360
    c = str(color).strip().lower()
    if c in ("none", "grey", "gray", "white", "black", "default", "original"):
        return None
    if c.startswith("#") and len(c) in (4, 7):
        if len(c) == 4:
            c = "#" + "".join(ch * 2 for ch in c[1:])
        bgr = np.uint8([[[int(c[5:7], 16), int(c[3:5], 16), int(c[1:3], 16)]]])
        return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL)[0, 0, 0]) * 360 / 256
    try:
        return float(c.rstrip("°").removesuffix("deg")) % 360
    except ValueError:
        pass
    for word in reversed(c.replace("-", " ").split()):   # "light blue" -> blue
        if word in COLOR_HUES:
            return float(COLOR_HUES[word])
    raise ValueError(f"unknown color {color!r}; use a name ({', '.join(COLOR_HUES)}), "
                     "a #hex value or degrees")


class Theme:
    """Color grading built only from per-channel curves so it runs in OpenCV's fast paths.

    accent     target hue (degrees). The app's own accent color is found from its pixels
               (the most common strongly colored hue) and only hues near it are turned to
               the target, so "make Spotify purple" turns Spotify's green purple and leaves
               album art alone. accent_all=True rotates every hue by the same amount instead.
    hue_shift  fixed rotation of every hue (used when no accent is given).
    tint_hue   gives grey/neutral pixels (most app backgrounds) a color, strongest in the
               darks and fading out in the highlights so white text stays white.
    dark       flips the brightness of neutral pixels of light apps only, so a light app
               turns dark while its colored icons keep their colors.
    """

    def __init__(self, name="custom", accent=None, accent_all=False, hue_shift=0.0,
                 tint_hue=None, tint_sat=0.4, sat=1.0, dark=False, contrast=1.0,
                 brightness=0.0):
        self.name = name
        i = np.arange(256, dtype=np.float32)
        self._i = i
        self.accent_to = None if accent is None else _deg(accent)
        self.accent_all = accent_all
        self.app_accent = None            # detected hue of the app's own accent (0..255)
        self._acc_t = 0.0
        self.hue_lut = ((i + _deg(hue_shift)) % 256).astype(np.uint8)
        self.sat_lut = np.clip(i * sat, 0, 255).astype(np.uint8)
        self.neutral_lut = (np.clip((70 - i) / 50, 0, 1) * 255).astype(np.uint8)
        # stricter "is this grey?" for the dark flip, so pale-but-colored icons aren't inverted
        self.flip_lut = (np.clip((42 - i) / 18, 0, 1) * 255).astype(np.uint8)
        self.val_lut = np.clip((i - 128) * contrast + 128 + brightness, 0, 255).astype(np.uint8)
        self.tint_h = None if tint_hue is None else _deg(tint_hue)
        self.tint_lut = (tint_sat * 255 * np.clip((235 - i) / 130, 0, 1)).astype(np.uint8)
        self.dark = dark
        self.tint_hue_deg, self.tint_sat = tint_hue, tint_sat
        self._flip, self._flip_checked = False, 0.0
        self.identity = (accent is None and not hue_shift and tint_hue is None and sat == 1.0
                         and not dark and contrast == 1.0 and not brightness)

    # --- accent targeting
    def observe(self, bgr: np.ndarray) -> None:
        """Find the app's accent hue from the real pixels (every 2 s) and aim it at the target."""
        if self.accent_to is None or time.time() - self._acc_t < 2.0:
            return
        self._acc_t = time.time()
        hsv = cv2.cvtColor(np.ascontiguousarray(bgr[::4, ::4]), cv2.COLOR_BGR2HSV_FULL)
        colored = (hsv[..., 1] > 90) & (hsv[..., 2] > 70)
        hues = hsv[..., 0][colored]
        acc = None
        if hues.size >= max(30, colored.size // 500):
            bins = hues >> 3
            hist = np.bincount(bins, minlength=32).astype(np.float32)
            hist = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))   # circular smoothing
            b = int(hist.argmax())
            near = hues[np.abs((bins.astype(np.int16) - b + 16) % 32 - 16) <= 1]
            ang = near.astype(np.float32) / 256 * 2 * np.pi            # circular mean
            acc = int(round(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
                            / (2 * np.pi) * 256)) % 256
        if acc == self.app_accent or (acc is not None and self.app_accent is not None
                                      and abs((acc - self.app_accent + 128) % 256 - 128) < 5):
            return
        self.app_accent = acc
        i = self._i
        if acc is None:
            self.hue_lut = i.astype(np.uint8)
            log.info("theme %s: no accent color found yet", self.name)
            return
        shift = (self.accent_to - acc + 128) % 256 - 128
        if self.accent_all:
            w = np.ones_like(i)
        else:   # full turn within ~25 degrees of the accent, fading out by ~56 degrees
            dist = np.abs((i - acc + 128) % 256 - 128)
            w = np.clip((40 - dist) / 22, 0, 1)
        self.hue_lut = (np.round(i + shift * w).astype(np.int32) % 256).astype(np.uint8)
        log.info("theme %s: app accent %d deg -> %d deg", self.name, round(acc * 360 / 256),
                 round(self.accent_to * 360 / 256))

    def _needs_flip(self, v) -> bool:
        """Dark mode only flips apps that are actually light; re-checked once a second."""
        if time.time() - self._flip_checked > 1.0:
            mean = cv2.mean(v)[0]
            # hysteresis so a page that's half light/half dark doesn't flicker between modes
            self._flip = mean > (115 if self._flip else 140)
            self._flip_checked = time.time()
        return self._flip

    def apply(self, bgr):
        """bgr may be a numpy array (CPU) or a cv2.UMat (GPU via OpenCL); same code for both."""
        if self.identity:
            return bgr
        h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL))
        h2, s2 = cv2.LUT(h, self.hue_lut), cv2.LUT(s, self.sat_lut)
        if self.dark and self._needs_flip(v):
            f = cv2.LUT(s, self.flip_lut)
            v = cv2.add(cv2.multiply(v, cv2.bitwise_not(f), scale=1 / 255),
                        cv2.multiply(cv2.bitwise_not(v), f, scale=1 / 255))
        v2 = cv2.LUT(v, self.val_lut)
        if self.tint_h is not None:
            w = cv2.LUT(s, self.neutral_lut)
            # greys have no real hue: give them the tint hue (mask is 0/255, so & tint = tint)
            _, m = cv2.threshold(w, 127, 255, cv2.THRESH_BINARY)
            h2 = cv2.add(cv2.bitwise_and(h2, cv2.bitwise_not(m)), cv2.bitwise_and(m, self.tint_h))
            s2 = cv2.max(s2, cv2.multiply(w, cv2.LUT(v2, self.tint_lut), scale=1 / 255))
        return cv2.cvtColor(cv2.merge((h2, s2, v2)), cv2.COLOR_HSV2BGR_FULL)

    def tint_bgr(self, v=0.18) -> tuple[int, int, int]:
        hue = self.tint_hue_deg if self.tint_hue_deg is not None else 230
        px = np.uint8([[[_deg(hue), int(255 * min(1, self.tint_sat * 1.6)), int(255 * v)]]])
        return tuple(int(c) for c in cv2.cvtColor(px, cv2.COLOR_HSV2BGR_FULL)[0, 0])


PRESETS = {
    "purple": dict(accent=278, tint_hue=272, tint_sat=0.42),
    "ocean": dict(accent=200, tint_hue=210, tint_sat=0.45),
    "sunset": dict(accent=22, tint_hue=14, tint_sat=0.45, sat=1.1),
    "forest": dict(accent=130, tint_hue=145, tint_sat=0.35),
    "rose": dict(accent=335, tint_hue=335, tint_sat=0.38),
    "warm": dict(tint_hue=32, tint_sat=0.22, sat=1.08),
    "noir": dict(sat=0.0, contrast=1.15),
    "dark": dict(dark=True, tint_hue=225, tint_sat=0.12),     # light apps -> dark mode
    "dark-purple": dict(dark=True, accent=278, tint_hue=272, tint_sat=0.35),
    "none": dict(),                                          # no recolor (layout edits only)
}


def make_theme(preset: str | None = None, color=None, tint=None, strength=None,
               all_colors=False, dark=None, **overrides) -> Theme:
    """preset and/or a color: make_theme(color='purple') turns the app's accent purple and
    tints its greys purple; tint='navy' tints greys differently; strength 0..1 = tint amount."""
    if preset and preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; try one of {', '.join(PRESETS)}")
    params = dict(PRESETS.get(preset or "", {}))
    hue = parse_hue(color)
    if hue is not None:
        params["accent"] = hue
        if not preset:
            params["tint_hue"] = hue
    if tint is not None:
        params["tint_hue"] = parse_hue(tint)
    if params.get("tint_hue") is not None:
        params.setdefault("tint_sat", 0.38)
    if strength is not None:
        params["tint_sat"] = max(0.0, min(1.0, float(strength)))
    if dark is not None:
        params["dark"] = bool(dark)
    if all_colors:
        params["accent_all"] = True
    params.update({k: v for k, v in overrides.items() if v is not None})
    name = preset or (str(color) if color else "custom")
    return Theme(name=name, **params)


# ---------------------------------------------------------------- backdrops
class Backdrop:
    """Shows a starfield or picture wherever the app's main background color is.

    App UIs paint big flat areas in one color. We find the most common color in the window,
    build a soft mask of pixels close to it (soft so anti-aliased text edges blend), and mix the
    backdrop in there. Text, icons and images keep the themed pixels.
    """

    def __init__(self, kind="starfield", image: str | None = None, opacity=0.92,
                 tolerance=26, tint=(40, 14, 26)):
        self.kind, self.image_path, self.tint = kind, image, tint
        i = np.arange(256, dtype=np.float32)
        self.alpha_lut = (np.clip(1 - i / tolerance, 0, 1) ** 0.8 * 255 * opacity).astype(np.uint8)
        self._layer = None        # (w, h, canvas, canvas on the GPU)
        self._src = None
        self._dom, self._dom_t = None, 0.0
        if image:
            data = np.fromfile(image, np.uint8)
            self._src = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if self._src is None:
                raise ValueError(f"could not read image {image}")

    # --- background color of the app
    def _dominant(self, bgr: np.ndarray):
        if time.time() - self._dom_t < 0.5 and self._dom is not None:
            return self._dom
        sample = (bgr[::6, ::6] >> 3).reshape(-1, 3).astype(np.int32)
        keys = (sample[:, 0] << 10) | (sample[:, 1] << 5) | sample[:, 2]
        counts = np.bincount(keys, minlength=1 << 15)
        k = int(counts.argmax())
        share = counts[k] / len(keys)
        if share < 0.18:              # no clear background color (e.g. a photo)
            self._dom = None
        else:
            mask = keys == k   # true average of the pixels in the winning color bucket
            self._dom = tuple(int(c) for c in bgr[::6, ::6].reshape(-1, 3)[mask].mean(axis=0))
        self._dom_t = time.time()
        return self._dom

    # --- the picture that goes behind
    def _canvas(self, w: int, h: int):
        if self._layer and self._layer[0] == w and self._layer[1] == h:
            return self._layer[2], self._layer[3]
        if self._src is not None:
            src = self._src
            s = max(w / src.shape[1], h / src.shape[0])
            img = cv2.resize(src, (max(w, int(src.shape[1] * s + 1)), max(h, int(src.shape[0] * s + 1))),
                             interpolation=cv2.INTER_AREA)
            y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
            canvas = img[y0:y0 + h, x0:x0 + w].copy()
        else:
            canvas = self._starfield(w + 400, h)
        self._layer = (w, h, canvas, cv2.UMat(canvas))   # uploaded once, sliced per frame
        return canvas, self._layer[3]

    def _starfield(self, w: int, h: int) -> np.ndarray:
        rng = np.random.default_rng(7)
        base = np.array(self.tint, np.float32)
        # deep gradient + two soft nebula clouds
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        img = np.broadcast_to(base * (0.55 + 0.6 * yy), (h, w, 3)).copy()
        for hue_bgr, scale in (((160, 60, 120), 0.30), ((200, 120, 40), 0.22)):
            noise = rng.random((max(2, h // 90), max(2, w // 90)), dtype=np.float32)
            cloud = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
            cloud = cv2.GaussianBlur(cloud, (0, 0), 25)
            cloud = np.clip((cloud - 0.45) * 2.2, 0, 1)[..., None]
            img += cloud * np.array(hue_bgr, np.float32) * scale
        stars = np.zeros((h, w), np.float32)
        n = int(w * h / 900)
        ys, xs = rng.integers(0, h, n), rng.integers(0, w, n)
        stars[ys, xs] = rng.random(n, dtype=np.float32) ** 3 * 255
        glow = cv2.GaussianBlur(stars, (0, 0), 1.6) * 3.5
        img += np.maximum(stars, glow)[..., None] * np.array([1.0, 0.95, 0.9], np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def apply(self, original: np.ndarray, themed, t: float, src=None):
        """original: captured pixels (numpy). themed/src: themed and original images, either
        numpy or cv2.UMat; when they are UMats the whole blend runs on the GPU."""
        dom = self._dominant(original)
        if dom is None:
            return themed
        gpu = isinstance(themed, cv2.UMat)
        src = original if src is None else src
        h, w = original.shape[:2]
        canvas, canvas_u = self._canvas(w, h)
        off = 0
        if canvas.shape[1] > w:      # slow drift for the starfield
            span = canvas.shape[1] - w
            off = int((t * 6) % (2 * span))
            off = off if off < span else 2 * span - off
        layer = cv2.UMat(canvas_u, (0, h), (off, off + w)) if gpu else canvas[:, off:off + w]
        d = cv2.absdiff(src, (*dom, 0))
        c0, c1, c2 = cv2.split(d)
        a = cv2.LUT(cv2.max(cv2.max(c0, c1), c2), self.alpha_lut)
        a3 = cv2.merge((a, a, a))
        return cv2.add(cv2.multiply(themed, cv2.bitwise_not(a3), scale=1 / 255),
                       cv2.multiply(layer, a3, scale=1 / 255))


# ---------------------------------------------------------------- UI Automation thread
class UiaWorker(threading.Thread):
    """All UI Automation calls run on this one COM thread (UIA objects can't cross threads).
    submit(fn) runs fn(uiautomation_module) there and returns a Future."""

    def __init__(self):
        super().__init__(daemon=True, name="skins-uia")
        self.q: queue.Queue = queue.Queue()
        self.start()

    def run(self):
        import uiautomation as auto
        with auto.UIAutomationInitializerInThread():
            auto.SetGlobalSearchTimeout(1)
            while True:
                item = self.q.get()
                if item is None:
                    return
                fn, fut = item
                if fut.set_running_or_notify_cancel():
                    try:
                        fut.set_result(fn(auto))
                    except Exception as e:
                        fut.set_exception(e)

    def submit(self, fn) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.q.put((fn, fut))
        return fut

    def stop(self):
        self.q.put(None)


def _uia_find(auto, hwnd, query: str):
    """The element in a window whose name matches query: exact names beat partial ones, and
    among those the largest wins (so 'Your Library' means the panel, not its caption), but
    never something covering most of the window."""
    root = auto.ControlFromHandle(int(hwnd))
    if root is None:
        return None
    wl, wt_, wr, wb = frame_rect(hwnd)
    warea = max(1, (wr - wl) * (wb - wt_))
    q = query.strip().lower()
    best, stack, n, deadline = None, [(root, 0)], 0, time.time() + 5
    while stack and n < 8000 and time.time() < deadline:
        ctl, depth = stack.pop()
        n += 1
        try:
            name = (ctl.Name or "").strip().lower()
        except Exception:
            continue
        if depth > 0 and name and q in name:
            try:
                r = ctl.BoundingRectangle
                area = r.width() * r.height()
                if area > 0 and area < 0.85 * warea and not ctl.IsOffscreen:
                    score = (0 if name == q else 1, -area)
                    if best is None or score < best[0]:
                        best = (score, ctl)
            except Exception:
                pass
        if depth < 40:
            try:
                stack.extend((k, depth + 1) for k in ctl.GetChildren())
            except Exception:
                pass
    return best[1] if best else None


ROW_TYPES = {"TreeItemControl", "ListItemControl", "DataItemControl"}


def _uia_rect(ctl):
    r = ctl.BoundingRectangle
    if r.width() <= 0 or r.height() <= 0:
        return None
    left, right = r.left, r.right
    if ctl.ControlTypeName in ROW_TYPES:
        # some apps (File Explorer's nav pane) report a row's rect without its icon; a row
        # really starts at its container's left edge
        try:
            anc = ctl.GetParentControl()
            for _ in range(5):         # first ancestor with a real size (some are 0x0 shells)
                if anc is None:
                    break
                p = anc.BoundingRectangle
                if p.width() > 0 and p.height() > 0:
                    if p.top <= r.top and p.bottom >= r.bottom:
                        if 0 < left - p.left <= 160:
                            left = p.left
                        if 0 < p.right - right <= 160:      # pin / overflow glyphs
                            right = p.right
                    break
                anc = anc.GetParentControl()
        except Exception:
            pass
    return (left, r.top, right, r.bottom)


def _uia_press(auto, ctl) -> bool:
    for pid, call in ((auto.PatternId.InvokePattern, "Invoke"),
                      (auto.PatternId.TogglePattern, "Toggle"),
                      (auto.PatternId.SelectionItemPattern, "Select"),
                      (auto.PatternId.ExpandCollapsePattern, None)):
        try:
            pat = ctl.GetPattern(pid)
        except Exception:
            pat = None
        if not pat:
            continue
        try:
            if call:
                getattr(pat, call)()
            else:
                (pat.Collapse if pat.ExpandCollapseState == 1 else pat.Expand)()
            return True
        except Exception:
            continue
    return False


def locate(uia: UiaWorker, hwnd, element: str, timeout=8.0):
    """Screen rect of a named element right now, or None."""
    def job(auto):
        ctl = _uia_find(auto, hwnd, element)
        return _uia_rect(ctl) if ctl else None
    return uia.submit(job).result(timeout)


# ---------------------------------------------------------------- layout edits
ANCHORS = {"top-left": (0, 0), "top": (.5, 0), "top-center": (.5, 0), "top-right": (1, 0),
           "left": (0, .5), "center": (.5, .5), "middle": (.5, .5), "right": (1, .5),
           "bottom-left": (0, 1), "bottom": (.5, 1), "bottom-center": (.5, 1),
           "bottom-right": (1, 1)}
RELATIONS = ("above", "below", "left of", "right of")
MARGIN = 16


def parse_to(to: str):
    """'top-right' | '120,40' (window pixels) | '+0,-200' (offset) | 'below Search' ...
    -> ('anchor', fx, fy) | ('abs', x, y) | ('offset', dx, dy) | ('rel', relation, element)."""
    t = (to or "").strip().lower().replace("_", "-")
    t = t.replace("top left", "top-left").replace("top right", "top-right") \
         .replace("bottom left", "bottom-left").replace("bottom right", "bottom-right")
    if t in ANCHORS:
        return ("anchor", *ANCHORS[t])
    for rel in RELATIONS:
        if t.startswith(rel + " "):
            return ("rel", rel, to.strip()[len(rel) + 1:].strip())
    parts = [p.strip() for p in t.split(",")]
    if len(parts) == 2:
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            pass
        else:
            if parts[0][:1] in "+-" or parts[1][:1] in "+-":
                return ("offset", x, y)
            return ("abs", x, y)
    raise ValueError(f"don't know where {to!r} is; use top-left, top, top-right, left, center, "
                     "right, bottom-left, bottom, bottom-right, 'x,y', '+dx,+dy' or "
                     "'above/below/left of/right of <element>'")


class Edit:
    """One layout change inside a window: 'move' an element somewhere else, or 'hide' it.

    The element is found by its UI Automation name (tracked once a second, so it follows the
    app's own layout changes) or given as a fixed region (x, y, w, h) in window pixels.
    """

    def __init__(self, spec: dict, hwnd, uia: UiaWorker | None):
        self.spec, self.hwnd, self.uia = spec, hwnd, uia
        self.op = spec["op"]
        self.element = spec.get("element") or None
        region = spec.get("region")
        self.src = tuple(region) if region else None         # window-relative (x, y, w, h)
        self.to = parse_to(spec["to"]) if self.op == "move" else None
        self.anchor_src = None                                # for 'below <element>' etc.
        self._ctl = {}                                        # name -> control (UIA thread only)
        self._busy = False
        self._last = 0.0
        self.version = 0

    def track(self) -> None:
        """Refresh element rects in the background (once a second)."""
        names = [n for n in (self.element, self.to[2] if self.to and self.to[0] == "rel" else None) if n]
        if not names or self.uia is None or self._busy or time.time() - self._last < 1.0:
            return
        self._busy, self._last = True, time.time()

        def job(auto):
            out = {}
            for name in names:
                ctl = self._ctl.get(name)
                rect = None
                try:
                    rect = _uia_rect(ctl) if ctl else None
                except Exception:
                    rect = None
                if rect is None:
                    ctl = _uia_find(auto, self.hwnd, name)
                    self._ctl[name] = ctl
                    rect = _uia_rect(ctl) if ctl else None
                out[name] = rect
            return out

        def done(fut):
            self._busy = False
            try:
                rects = fut.result()
            except Exception:
                return
            l, t, _, _ = frame_rect(self.hwnd)
            rel = lambda r: None if r is None else (r[0] - l, r[1] - t, r[2] - r[0], r[3] - r[1])
            src = rel(rects.get(self.element)) if self.element else self.src
            anc = rel(rects.get(self.to[2])) if self.to and self.to[0] == "rel" else None
            if src != self.src or anc != self.anchor_src:
                self.src, self.anchor_src = src, anc
                self.version += 1
        self.uia.submit(job).add_done_callback(done)

    def dst(self, win_w: int, win_h: int):
        """Where the element goes, window-relative (x, y, w, h), or None."""
        if self.op != "move" or self.src is None:
            return None
        x, y, w, h = self.src
        kind = self.to[0]
        if kind == "anchor":
            fx, fy = self.to[1], self.to[2]
            nx = MARGIN + fx * (win_w - w - 2 * MARGIN)
            ny = MARGIN + fy * (win_h - h - 2 * MARGIN)
        elif kind == "abs":
            nx, ny = self.to[1], self.to[2]
        elif kind == "offset":
            nx, ny = x + self.to[1], y + self.to[2]
        else:
            if self.anchor_src is None:
                return None
            ax, ay, aw, ah = self.anchor_src
            rel = self.to[1]
            nx, ny = {"above": (ax, ay - h - 8), "below": (ax, ay + ah + 8),
                      "left of": (ax - w - 8, ay), "right of": (ax + aw + 8, ay)}[rel]
        nx = int(max(0, min(nx, win_w - w)))
        ny = int(max(0, min(ny, win_h - h)))
        return (nx, ny, w, h)

    def press(self, rel_x: int, rel_y: int, button: str) -> None:
        """A click on the moved copy: press the real element (UIA when it can, otherwise a
        0 ms mouse borrow at the same spot of the original)."""
        if self.src is None:
            return
        l, t, _, _ = frame_rect(self.hwnd)
        sx, sy = l + self.src[0] + rel_x, t + self.src[1] + rel_y
        ctl = self._ctl.get(self.element) if self.element else None
        if button == "left" and ctl is not None and self.uia is not None:
            def job(auto):
                return _uia_press(auto, ctl)

            def done(fut):
                ok = False
                try:
                    ok = fut.result()
                except Exception:
                    pass
                if not ok:
                    borrow_click(sx, sy, button)
            self.uia.submit(job).add_done_callback(done)
        else:
            borrow_click(sx, sy, button)


def _clip(rect, w, h):
    x, y, rw, rh = (int(v) for v in rect)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + rw), min(h, y + rh)
    return (x0, y0, x1, y1) if x1 - x0 > 1 and y1 - y0 > 1 else None


def _ring_color(img, box, band=6):
    """The most common color in a band around a box: the app's background there. (A median
    goes wrong when separator lines or a neighbouring bar touch some of the sides.)"""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    ring = []
    if y0 >= band:
        ring.append(img[y0 - band:y0, x0:x1].reshape(-1, 3))
    if y1 + band <= h:
        ring.append(img[y1:y1 + band, x0:x1].reshape(-1, 3))
    if x0 >= band:
        ring.append(img[y0:y1, x0 - band:x0].reshape(-1, 3))
    if x1 + band <= w:
        ring.append(img[y0:y1, x1:x1 + band].reshape(-1, 3))
    if not ring:
        return (0, 0, 0)
    px = np.concatenate(ring)
    q = (px >> 2).astype(np.int32)
    keys = (q[:, 0] << 12) | (q[:, 1] << 6) | q[:, 2]
    k = int(np.bincount(keys).argmax())
    return tuple(int(c) for c in px[keys == k].mean(axis=0))


# ---------------------------------------------------------------- window skin
class WindowSkin:
    """Keeps a restyled copy glued on top of one app window: recolor, backdrop, layout edits."""

    def __init__(self, screen: Screen, hwnd, theme: Theme, backdrop: Backdrop | None = None,
                 edits: list[dict] | None = None, uia: UiaWorker | None = None):
        self.screen, self.target, self.theme, self.backdrop = screen, hwnd, theme, backdrop
        self.surface = Surface(click_through=True, topmost=False)
        self.edits = [Edit(e, hwnd, uia) for e in (edits or [])]
        # invisible click catchers: one over each moved copy (forwards) and over each spot an
        # element left or was hidden from (swallows, so the hidden thing can't be hit)
        self.catchers: list[tuple[Surface, Edit, str]] = []
        for e in self.edits:
            if e.op == "move":
                self.catchers.append((self._catcher(e), e, "dst"))
            self.catchers.append((self._catcher(None), e, "src"))
        self.t0 = time.time()
        self.frames, self.cost = 0, 0.0
        self.last_output = None
        self._serial, self._last_render, self._edit_key = -1, 0.0, None

    def _catcher(self, edit: Edit | None) -> Surface:
        s = Surface(click_through=False, topmost=False, alpha=1)
        if edit is not None:
            def on_click(msg, x, y, wparam, e=edit):
                if msg in (WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP):
                    e.press(x, y, {WM_LBUTTONUP: "left", WM_RBUTTONUP: "right",
                                   WM_MBUTTONUP: "middle"}[msg])
            _handlers[int(s.hwnd)] = on_click
        else:
            _handlers[int(s.hwnd)] = lambda *a: None
        return s

    def alive(self) -> bool:
        return bool(user32.IsWindow(self.target))

    def _insert_after(self):
        """Just above the target in z-order (between it and whatever sits above it)."""
        ours = {int(self.surface.hwnd)} | {int(c[0].hwnd) for c in self.catchers}
        prev = user32.GetWindow(self.target, GW_HWNDPREV)
        while prev and (int(prev) in ours or not user32.IsWindowVisible(prev)):
            if int(prev) == int(self.surface.hwnd):
                return None          # already directly above
            prev = user32.GetWindow(prev, GW_HWNDPREV)
        if not prev or user32.GetWindowLongW(prev, GWL_EXSTYLE) & WS_EX_TOPMOST:
            return HWND_TOP
        return prev

    def _keep_z(self, rect) -> None:
        after = self._insert_after()
        if after is not None or rect != self.surface.rect or not self.surface.visible:
            l, t, r, b = rect
            user32.SetWindowPos(self.surface.hwnd, after if after is not None else HWND_TOP,
                                l, t, r - l, b - t, SWP_NOACTIVATE | SWP_SHOWWINDOW)
            self.surface.rect, self.surface.visible = rect, True
            if after is HWND_TOP:
                _lift(self.surface.hwnd)
        if self.catchers:
            self._place_catchers()

    def _place_catchers(self) -> None:
        wl, wt_, wr, wb = frame_rect(self.target)
        above = user32.GetWindow(self.surface.hwnd, GW_HWNDPREV)
        ours = {int(c[0].hwnd) for c in self.catchers}
        while above and int(above) in ours:
            above = user32.GetWindow(above, GW_HWNDPREV)
        after = HWND_TOP if (not above or user32.GetWindowLongW(above, GWL_EXSTYLE)
                             & WS_EX_TOPMOST) else above
        for surf, e, which in self.catchers:
            rel = e.dst(wr - wl, wb - wt_) if which == "dst" else e.src
            box = _clip(rel, wr - wl, wb - wt_) if rel else None
            if box is None:
                surf.hide()
                continue
            x0, y0, x1, y1 = box
            user32.SetWindowPos(surf.hwnd, after, wl + x0, wt_ + y0, x1 - x0, y1 - y0,
                                SWP_NOACTIVATE | SWP_SHOWWINDOW)
            surf.rect, surf.visible = (wl + x0, wt_ + y0, wl + x1, wt_ + y1), True
            if after is HWND_TOP:
                _lift(surf.hwnd)

    def _hide_all(self) -> None:
        self.surface.hide()
        for c in self.catchers:
            c[0].hide()

    def _apply_edits(self, img: np.ndarray, off_x: int, off_y: int) -> None:
        """Rearrange the captured pixels in place: lift every element, paint its old spot with
        the surrounding background, then put the moved ones down at their new spots."""
        h, w = img.shape[:2]
        wl, wt_, wr, wb = frame_rect(self.target)
        pristine = img.copy()
        lifted = []
        for e in self.edits:
            if e.src is None:
                continue
            sx, sy, sw, sh = e.src
            box = _clip((sx - off_x, sy - off_y, sw, sh), w, h)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            if e.op == "move":
                d = e.dst(wr - wl, wb - wt_)
                if d is not None:
                    lifted.append((pristine[y0:y1, x0:x1], d[0] - off_x + (x0 - (sx - off_x)),
                                   d[1] - off_y + (y0 - (sy - off_y))))
            img[y0:y1, x0:x1] = _ring_color(pristine, box)
        for patch, dx, dy in lifted:
            ph, pw = patch.shape[:2]
            box = _clip((dx, dy, pw, ph), w, h)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            img[y0:y1, x0:x1] = patch[y0 - dy:y1 - dy, x0 - dx:x1 - dx]

    def step(self) -> None:
        if not self.alive() or user32.IsIconic(self.target) or \
                not user32.IsWindowVisible(self.target) or _cloaked(self.target):
            self._hide_all()
            return
        t = time.perf_counter()
        wrect = frame_rect(self.target)
        pixels, rect = self.screen.crop(wrect)
        if pixels is None:
            self._hide_all()
            return
        for e in self.edits:
            e.track()
        edit_key = tuple(e.version for e in self.edits)
        # nothing changed on screen, the window didn't move and no element moved: keep the
        # last picture, except for a slow ~8 fps refresh so an animated backdrop keeps drifting
        idle = (self.screen.serial == self._serial and rect == self.surface.rect
                and edit_key == self._edit_key)
        if idle and (self.backdrop is None or time.time() - self._last_render < 0.12):
            self._keep_z(rect)
            return
        self._serial, self._last_render, self._edit_key = self.screen.serial, time.time(), edit_key
        if self.edits:
            self._apply_edits(pixels, rect[0] - wrect[0], rect[1] - wrect[1])
        self.theme.observe(pixels)
        src = cv2.UMat(pixels) if GPU and not self.theme.identity else pixels
        out = self.theme.apply(src)
        if self.backdrop is not None:
            if not isinstance(out, cv2.UMat) and GPU:
                src = out = cv2.UMat(pixels)
            out = self.backdrop.apply(pixels, out, time.time() - self.t0, src=src)
        out = cv2.cvtColor(out, cv2.COLOR_BGR2BGRA)
        out = out.get() if isinstance(out, cv2.UMat) else out
        self.surface.paint(out)
        self._keep_z(rect)
        self.last_output = out
        self.frames += 1
        self.cost += time.perf_counter() - t

    def close(self) -> None:
        for c in self.catchers:
            c[0].destroy()
        self.surface.destroy()


# ---------------------------------------------------------------- taskbar on top
def _wallpaper(w: int, h: int) -> np.ndarray:
    path = os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Themes\TranscodedWallpaper")
    img = None
    if os.path.exists(path):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return np.full((h, w, 3), (30, 24, 20), np.uint8)
    s = max(w / img.shape[1], h / img.shape[0])        # "Fill" fit, centered
    img = cv2.resize(img, (int(img.shape[1] * s + 1), int(img.shape[0] * s + 1)),
                     interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[y0:y0 + h, x0:x0 + w].copy()


class TaskbarClicker(threading.Thread):
    """Owns UI Automation (COM objects stay on this thread). Maps a point on the real taskbar
    to the button there and presses it without moving the mouse."""

    def __init__(self, tray_hwnd):
        super().__init__(daemon=True, name="taskbar-uia")
        self.tray = tray_hwnd
        self.q: queue.Queue = queue.Queue()
        self.elements: list = []     # (area, rect, name, control)
        self.last_refresh = 0.0

    def run(self):
        import uiautomation as auto
        self.auto = auto
        with auto.UIAutomationInitializerInThread():
            self._refresh()
            while True:
                try:
                    job = self.q.get(timeout=2.0)
                except queue.Empty:
                    self._refresh()
                    continue
                if job is None:
                    return
                try:
                    self._handle(*job)
                except Exception:
                    log.exception("taskbar click failed")

    def _refresh(self):
        auto = self.auto
        found = []
        try:
            root = auto.ControlFromHandle(self.tray)
            for ctrl, depth in auto.WalkControl(root, includeTop=False, maxDepth=12):
                try:
                    r = ctrl.BoundingRectangle
                except Exception:
                    continue
                if r.width() <= 0 or r.height() <= 0:
                    continue
                found.append((r.width() * r.height(), (r.left, r.top, r.right, r.bottom),
                              ctrl.Name, ctrl.ControlTypeName, ctrl))
        except Exception:
            log.exception("taskbar UIA walk failed")
        if found:
            self.elements = found
        self.last_refresh = time.time()

    def describe(self) -> list[tuple]:
        return [(n, ct, rect) for _, rect, n, ct, _ in self.elements]

    def _press(self, ctrl) -> bool:
        auto = self.auto
        for pid, call in ((auto.PatternId.InvokePattern, "Invoke"),
                          (auto.PatternId.TogglePattern, "Toggle"),
                          (auto.PatternId.ExpandCollapsePattern, None)):
            try:
                pat = ctrl.GetPattern(pid)
            except Exception:
                pat = None
            if not pat:
                continue
            try:
                if call:
                    getattr(pat, call)()
                else:
                    state = pat.ExpandCollapseState
                    (pat.Collapse if state == 1 else pat.Expand)()
                return True
            except Exception:
                continue
        return False

    def _handle(self, button: str, x: int, y: int):
        if time.time() - self.last_refresh > 1.0:
            self._refresh()
        hits = [e for e in self.elements
                if e[1][0] <= x < e[1][2] and e[1][1] <= y < e[1][3]]
        hits.sort(key=lambda e: e[0])
        if button == "left":
            for area, rect, name, ctype, ctrl in hits:
                if self._press(ctrl):
                    log.info("taskbar: pressed %r (%s) via UIA", name, ctype)
                    return
        log.info("taskbar: %s click at %d,%d via mouse borrow (%s)", button, x, y,
                 hits[0][2] if hits else "no element")
        borrow_click(x, y, button)

    def click(self, button, x, y):
        self.q.put((button, x, y))

    def stop(self):
        self.q.put(None)


def borrow_click(x: int, y: int, button: str = "left") -> None:
    """Move, click, move back with no delay: the cursor is away for well under a frame."""
    down, up = {"left": (0x2, 0x4), "right": (0x8, 0x10), "middle": (0x20, 0x40)}[button]
    pt = wt.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    user32.SetCursorPos(x, y)
    user32.mouse_event(down, 0, 0, 0, 0)
    user32.mouse_event(up, 0, 0, 0, 0)
    user32.SetCursorPos(pt.x, pt.y)


SHELL_PROCS = {"shellexperiencehost.exe", "searchhost.exe", "startmenuexperiencehost.exe",
               "explorer.exe"}
POPUP_CLASSES = {"Windows.UI.Core.CoreWindow", "Xaml_WindowedPopupClass",
                 "TopLevelWindowForOverflowXamlIsland", "NotifyIconOverflowWindow", "#32768"}


def window_class(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _shift_window(hwnd, dy: int) -> None:
    r = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    user32.SetWindowPos(hwnd, None, r.left, r.top + dy, 0, 0,
                        SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)


class TaskbarTop:
    """Shows the real taskbar at the top of the screen and forwards clicks back down to it.

    Shell pop-ups that open from the taskbar (jump lists, the tray overflow, the calendar,
    quick settings, the taskbar's own right-click menu) are real windows that sit on top of the
    real taskbar. Each one is flipped as it opens so it hangs from the copy at the top instead.
    Windows remembers where these windows were last put, so every flipped one is put back on
    close. Full-height ones (Start and the notification centre on a tall screen already reach
    the top) are left alone.
    """

    def __init__(self, screen: Screen):
        self.screen = screen
        self.tray = user32.FindWindowW("Shell_TrayWnd", None)
        if not self.tray:
            raise RuntimeError("taskbar window not found")
        r = wt.RECT()
        user32.GetWindowRect(self.tray, ctypes.byref(r))
        self.real = (r.left, r.top, r.right, r.bottom)
        h = r.bottom - r.top
        if r.top < screen.h // 2 or h <= 0 or r.bottom > screen.h + 2:
            raise RuntimeError(f"taskbar is not docked visibly at the bottom (rect {self.real}); "
                               "turn off auto-hide first")
        self.height = h
        # cover for the bottom strip: wallpaper slice, click-through so the real taskbar
        # still works if clicked directly
        self.cover = Surface(click_through=True, topmost=True)
        wall = _wallpaper(screen.w, screen.h)
        self.cover_pixels = wall[max(0, r.top):r.bottom, max(0, r.left):r.right].copy()
        # the mirror itself: receives clicks
        # the copy doesn't overlap the real taskbar, so it can show in screenshots/shares
        self.mirror = Surface(click_through=False, topmost=True, hidden_from_capture=False)
        _handlers[int(self.mirror.hwnd)] = self._on_message
        self.clicker = TaskbarClicker(self.tray)
        self.clicker.start()
        self._abd = APPBARDATA(cbSize=ctypes.sizeof(APPBARDATA), hWnd=self.mirror.hwnd,
                               uCallbackMessage=APPBAR_MSG)
        shell32.SHAppBarMessage(ABM_NEW, ctypes.byref(self._abd))
        self.registered = True
        self._dock()
        self.cover.place(self.real)
        self.cover.paint(self.cover_pixels)
        self.last_raise = 0.0
        self.flipped: dict[int, str] = {}     # hwnd -> class, for putting them back

    def _dock(self):
        abd = self._abd
        abd.uEdge = ABE_TOP
        abd.rc = wt.RECT(self.real[0], 0, self.real[2], self.height)
        shell32.SHAppBarMessage(ABM_QUERYPOS, ctypes.byref(abd))
        abd.rc.bottom = abd.rc.top + self.height
        shell32.SHAppBarMessage(ABM_SETPOS, ctypes.byref(abd))
        self.top_rect = (abd.rc.left, abd.rc.top, abd.rc.right, abd.rc.bottom)
        self.mirror.place(self.top_rect)

    def _on_message(self, msg, x, y, wparam):
        if msg == APPBAR_MSG:
            if wparam == ABN_POSCHANGED:
                self._dock()
            return
        button = {WM_LBUTTONUP: "left", WM_RBUTTONUP: "right", WM_MBUTTONUP: "middle"}[msg]
        # same spot, one strip down: mirror (x, y) -> real taskbar (x, y)
        rx = self.real[0] + (x * (self.real[2] - self.real[0])) // max(1, self.top_rect[2] - self.top_rect[0])
        ry = self.real[1] + y
        self.clicker.click(button, rx, ry)

    def step(self):
        pixels, _ = self.screen.crop(self.real)
        if pixels is not None:
            w = self.top_rect[2] - self.top_rect[0]
            if pixels.shape[1] != w:
                pixels = cv2.resize(pixels, (w, self.height))
            self.mirror.paint(pixels)
        self.cover.paint(self.cover_pixels)
        self._flip_popups()
        if time.time() - self.last_raise > 0.25:   # the shell re-raises its taskbar now and then
            self.cover.raise_topmost()
            self.mirror.raise_topmost()
            self.last_raise = time.time()

    def _popup_candidates(self):
        fg = user32.GetForegroundWindow()
        if fg:
            yield fg
        menu = user32.FindWindowW("#32768", None)       # classic context menus
        if menu and user32.IsWindowVisible(menu):
            yield menu

    def _flip_popups(self) -> None:
        bar_top = self.real[1]
        room = bar_top - self.top_rect[3]
        for h in self._popup_candidates():
            cls = window_class(h)
            if cls not in POPUP_CLASSES or process_name(h) not in SHELL_PROCS:
                continue
            l, t, r, b = frame_rect(h)
            if abs(b - bar_top) > 6 or b - t >= room - 20 or r - l <= 0:
                continue                         # not sitting on the taskbar, or full height
            _shift_window(h, self.top_rect[3] + (bar_top - b) - t)
            self.flipped[int(h)] = cls
            log.info("taskbar: flipped %s %r to the top", cls, window_title(h))

    def _unflip(self) -> None:
        for h in list(self.flipped):
            if user32.IsWindow(h):
                l, t, r, b = frame_rect(h)
                if abs(t - self.top_rect[3]) <= 40:        # still where we put it
                    _shift_window(h, self.real[1] - b)
        self.flipped.clear()

    def close(self):
        self._unflip()
        if self.registered:
            shell32.SHAppBarMessage(ABM_REMOVE, ctypes.byref(self._abd))
            self.registered = False
        self.clicker.stop()
        self.mirror.destroy()
        self.cover.destroy()


# ---------------------------------------------------------------- standalone runner (dev)
def _register_stop_hotkey() -> bool:
    for mods, name in ((MOD_CONTROL | MOD_ALT, "Ctrl+Alt+F12"),
                       (MOD_CONTROL | MOD_ALT | MOD_SHIFT, "Ctrl+Alt+Shift+F12"),
                       (MOD_CONTROL | MOD_SHIFT, "Ctrl+Shift+F12")):
        if user32.RegisterHotKey(None, HOTKEY_ID, mods, VK_F12):
            log.info("panic key: %s", name)
            return True
    log.warning("no panic hotkey available")
    return False


def run(parts: list, seconds: float | None, fps: float = 30.0) -> None:
    hotkey = _register_stop_hotkey()
    period = 1.0 / fps
    end = time.time() + seconds if seconds else None
    try:
        while True:
            t = time.perf_counter()
            if not pump() or (end and time.time() >= end):
                break
            for p in parts:
                p.step()
            if any(isinstance(p, WindowSkin) and not p.alive() for p in parts):
                break
            spare = period - (time.perf_counter() - t)
            if spare > 0:
                time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        for p in parts:
            try:
                p.close()
            except Exception:
                log.exception("cleanup failed")
        if hotkey:
            user32.UnregisterHotKey(None, HOTKEY_ID)


# ---------------------------------------------------------------- service (what Abacus talks to)
PORT = 47631
HERE = Path(__file__).resolve().parent
IDLE_EXIT = 600        # s with nothing active before the service quits on its own


class Service:
    """Holds every active skin in one process and keeps an undo history.

    State is plain data: {"windows": {hwnd: {hwnd, title, process, theme, backdrop, edits}},
    "taskbar_top": bool}. Every change pushes the previous state, so undo is just "go back to
    the previous state and rebuild whatever differs". The panic hotkey resets everything.
    """

    def __init__(self):
        self.sock = socket.create_server(("127.0.0.1", PORT))   # fails if one is running
        self.screen: Screen | None = None
        self.uia = UiaWorker()
        self.state = {"windows": {}, "taskbar_top": False}
        self.history: list[dict] = []
        self.live: dict[str, tuple[str, WindowSkin]] = {}
        self.taskbar: TaskbarTop | None = None
        self.inbox: queue.Queue = queue.Queue()
        self.running = True
        self.idle_since = time.time()
        threading.Thread(target=self._accept, daemon=True, name="skins-socket").start()

    # --- requests arrive on socket threads; the main loop answers them (windows live there)
    def _accept(self):
        while True:
            conn, _ = self.sock.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        with conn:
            try:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                req = json.loads(data or b"{}")
                box: queue.Queue = queue.Queue()
                self.inbox.put((req, box))
                reply = box.get(timeout=40)
            except queue.Empty:
                reply = {"ok": False, "message": "The skins service is busy; try again."}
            except Exception as e:
                reply = {"ok": False, "message": f"bad request: {e}"}
            try:
                conn.sendall((json.dumps(reply) + "\n").encode())
            except OSError:
                pass

    def loop(self):
        hotkey = _register_stop_hotkey()
        try:
            while self.running:
                t = time.perf_counter()
                if not pump():
                    log.info("panic key: resetting every skin")
                    self.handle({"op": "reset"})
                while not self.inbox.empty():
                    req, box = self.inbox.get_nowait()
                    box.put(self.handle(req))
                active = list(self.live.values())
                if self.screen is not None:
                    self.screen.roi = self._roi()
                for _, skin in active:
                    skin.step()
                if self.taskbar:
                    self.taskbar.step()
                if any(not s.alive() for _, s in active):
                    self._apply()            # drops windows that closed
                if active or self.taskbar:
                    self.idle_since = time.time()
                elif time.time() - self.idle_since > IDLE_EXIT:
                    log.info("nothing active for %d s; service exiting", IDLE_EXIT)
                    break
                spare = (1 / 30 if (active or self.taskbar) else 0.05) - (time.perf_counter() - t)
                if spare > 0:
                    time.sleep(spare)
        finally:
            self.state = {"windows": {}, "taskbar_top": False}
            self._apply()
            if hotkey:
                user32.UnregisterHotKey(None, HOTKEY_ID)
            self.uia.stop()
            self.sock.close()

    def _roi(self):
        """Screen area worth copying out of each captured frame."""
        rects = [frame_rect(s.target) for _, s in self.live.values() if s.alive()]
        if self.taskbar:
            rects.append(self.taskbar.real)
        if not rects:
            return None
        return (min(r[0] for r in rects), min(r[1] for r in rects),
                max(r[2] for r in rects), max(r[3] for r in rects))

    # --- state -> running skins
    def _apply(self):
        wins = self.state["windows"]
        for key, entry in list(wins.items()):
            if not user32.IsWindow(entry["hwnd"]) or not (entry.get("theme") or entry.get("backdrop")
                                                         or entry.get("edits")):
                wins.pop(key)
        for key in list(self.live):
            if key not in wins:
                self.live.pop(key)[1].close()
        want_screen = bool(wins) or self.state["taskbar_top"]
        if want_screen and self.screen is None:
            self.screen = Screen()
        for key, entry in wins.items():
            spec = json.dumps({k: entry.get(k) for k in ("theme", "backdrop", "edits")},
                              sort_keys=True)
            cur = self.live.get(key)
            if cur and cur[0] == spec:
                continue
            if cur:
                cur[1].close()
            theme = make_theme(**(entry.get("theme") or {"preset": "none"}))
            bd = entry.get("backdrop")
            backdrop = None
            if bd:
                tint = theme.tint_bgr() if theme.tint_hue_deg is not None else (40, 14, 26)
                backdrop = Backdrop(bd.get("kind", "starfield"), image=bd.get("image"), tint=tint)
            self.live[key] = (spec, WindowSkin(self.screen, entry["hwnd"], theme, backdrop,
                                               entry.get("edits"), self.uia))
        if self.state["taskbar_top"] and self.taskbar is None:
            self.taskbar = TaskbarTop(self.screen)
        elif not self.state["taskbar_top"] and self.taskbar is not None:
            self.taskbar.close()
            self.taskbar = None
        if not want_screen and self.screen is not None:
            self.screen.close()
            self.screen = None

    def _commit(self, before: dict, what: str) -> dict:
        """Keep the change if it builds; otherwise roll back and report why."""
        try:
            self._apply()
        except Exception as e:
            log.exception("could not apply change")
            self.state = before
            try:
                self._apply()
            except Exception:
                log.exception("rollback failed")
            return {"ok": False, "message": f"Couldn't do that: {e}"}
        self.history.append(before)
        del self.history[:-50]
        return {"ok": True, "message": what, "status": self.describe()}

    def _window(self, query) -> tuple[str, dict]:
        q = str(query).strip()
        hwnd = None
        if q.isdigit() and user32.IsWindow(int(q)):
            hwnd = int(q)
        else:
            ql = q.lower().removesuffix(".exe")
            for entry in self.state["windows"].values():
                if ql in entry["title"].lower() or ql in entry["process"]:
                    hwnd = entry["hwnd"]
                    break
            if hwnd is None:
                w = find_window(q)
                if not w:
                    raise ValueError(f"no open window matches {q!r}")
                hwnd = int(w["hwnd"])
        key = str(hwnd)
        entry = self.state["windows"].get(key) or {
            "hwnd": hwnd, "title": window_title(hwnd), "process": process_name(hwnd),
            "theme": None, "backdrop": None, "edits": []}
        return key, entry

    # --- commands
    def handle(self, req: dict) -> dict:
        op = req.get("op")
        try:
            before = copy.deepcopy(self.state)
            if op == "ping":
                return {"ok": True, "message": "pong"}
            if op == "status":
                return {"ok": True, "message": self.describe()}
            if op == "undo":
                if not self.history:
                    return {"ok": False, "message": "Nothing to undo."}
                self.state = self.history.pop()
                self._apply()
                return {"ok": True, "message": "Undone.", "status": self.describe()}
            if op in ("reset", "quit"):
                self.state = {"windows": {}, "taskbar_top": False}
                if op == "quit":
                    self.running = False
                return self._commit(before, "Everything is back to normal.")
            if op == "taskbar":
                self.state["taskbar_top"] = bool(req.get("top", True))
                return self._commit(before, "Taskbar is at the top." if self.state["taskbar_top"]
                                    else "Taskbar is back at the bottom.")
            key, entry = self._window(req.get("window", ""))
            label = f"{entry['process'] or entry['title'][:40]}"
            if op == "theme":
                spec = {k: req[k] for k in ("preset", "color", "tint", "strength", "dark",
                                            "all_colors") if req.get(k) not in (None, "", False)}
                make_theme(**spec)                     # validates names and colors
                if spec:
                    entry["theme"] = spec
                bd = req.get("backdrop")
                if bd in ("none", "off"):
                    entry["backdrop"] = None
                elif bd == "starfield":
                    entry["backdrop"] = {"kind": "starfield"}
                elif bd == "image" or req.get("image"):
                    path = req.get("image") or ""
                    if not os.path.isfile(path):
                        raise ValueError(f"image not found: {path!r}")
                    entry["backdrop"] = {"kind": "image", "image": os.path.abspath(path)}
                elif bd:
                    raise ValueError("backdrop must be none, starfield or image")
                if not spec and not bd:
                    raise ValueError("say a color, a preset or a backdrop")
                self.state["windows"][key] = entry
                return self._commit(before, f"Restyled {label}.")
            if op in ("move", "hide"):
                edit = {"op": op}
                if req.get("element"):
                    edit["element"] = str(req["element"])
                    if locate(self.uia, entry["hwnd"], edit["element"]) is None:
                        raise ValueError(f"no element named {edit['element']!r} in {label}; "
                                         "read_window lists the names")
                elif req.get("region"):
                    reg = [int(round(float(v))) for v in req["region"]]
                    if len(reg) != 4 or reg[2] <= 0 or reg[3] <= 0:
                        raise ValueError("region is x, y, width, height in window pixels")
                    edit["region"] = reg
                else:
                    raise ValueError("say which element (its name) or give a region")
                if op == "move":
                    edit["to"] = str(req.get("to", ""))
                    parse_to(edit["to"])
                    if edit["to"].lower().split(" ")[0] in ("above", "below", "left", "right") \
                            and parse_to(edit["to"])[0] == "rel":
                        other = parse_to(edit["to"])[2]
                        if locate(self.uia, entry["hwnd"], other) is None:
                            raise ValueError(f"no element named {other!r} in {label}")
                entry["edits"] = [e for e in entry["edits"]
                                  if (e.get("element"), e.get("region")) !=
                                  (edit.get("element"), edit.get("region"))] + [edit]
                self.state["windows"][key] = entry
                what = edit.get("element") or "that area"
                return self._commit(before, f"Moved {what} to {edit['to']} in {label}."
                                    if op == "move" else f"Hid {what} in {label}.")
            if op == "snapshot":
                cur = self.live.get(key)
                if not cur or cur[1].last_output is None:
                    raise ValueError(f"{label} has no skin on right now")
                path = req.get("path") or str(HERE / "skin_snapshot.png")
                img = cur[1].last_output[..., :3]
                cv2.imencode(".png", img)[1].tofile(path)
                return {"ok": True, "message": path}
            if op == "clear":
                what = req.get("what", "all")
                if what not in ("all", "colors", "backdrop", "layout"):
                    raise ValueError("what must be all, colors, backdrop or layout")
                if what in ("all", "colors"):
                    entry["theme"] = None
                if what in ("all", "backdrop"):
                    entry["backdrop"] = None
                if what in ("all", "layout"):
                    entry["edits"] = []
                self.state["windows"][key] = entry
                return self._commit(before, f"Put {label} back ({what}).")
            return {"ok": False, "message": f"unknown op {op!r}"}
        except Exception as e:
            log.exception("request %s failed", req)
            return {"ok": False, "message": str(e)}

    def describe(self) -> str:
        lines = []
        for entry in self.state["windows"].values():
            bits = []
            th = entry.get("theme")
            if th and th != {"preset": "none"}:
                bits.append("theme " + ", ".join(f"{k}={v}" for k, v in th.items()))
            if entry.get("backdrop"):
                bd = entry["backdrop"]
                bits.append("backdrop " + (bd.get("image") or bd["kind"]))
            for e in entry.get("edits") or []:
                what = e.get("element") or f"region {e.get('region')}"
                bits.append(f"moved {what!r} to {e['to']}" if e["op"] == "move" else f"hid {what!r}")
            lines.append(f"- {entry['process'] or '?'} \"{entry['title'][:50]}\" "
                         f"(window {entry['hwnd']}): " + "; ".join(bits))
        if self.state["taskbar_top"]:
            lines.append("- taskbar: at the top")
        if not lines:
            lines.append("No skins active; everything looks normal.")
        lines.append(f"({len(self.history)} change(s) can be undone.)")
        return "\n".join(lines)


def _service_running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=0.5):
            return True
    except OSError:
        return False


def start_service() -> None:
    """Start the service in the background; it lives on its own so skins survive the caller,
    and cleans up after itself when told to reset/quit or after IDLE_EXIT with nothing on."""
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    args = [str(pyw if pyw.exists() else exe), str(HERE / "abacus_skins.py"), "serve"]
    flags = 0x00000008 | 0x00000200 | 0x08000000      # DETACHED, NEW_PROCESS_GROUP, NO_WINDOW
    try:
        subprocess.Popen(args, cwd=str(HERE), creationflags=flags | 0x01000000,  # BREAKAWAY
                         close_fds=True)
    except OSError:
        subprocess.Popen(args, cwd=str(HERE), creationflags=flags, close_fds=True)
    deadline = time.time() + 15
    while time.time() < deadline:
        if _service_running():
            return
        time.sleep(0.2)
    raise RuntimeError("the skins service didn't start; see skins.log")


def request(cmd: dict, autostart: bool = True, timeout: float = 45) -> dict:
    """Send one command to the service (starting it if needed) and return its reply."""
    if not _service_running():
        if not autostart or cmd.get("op") in ("status", "undo", "reset", "quit"):
            if cmd.get("op") == "status":
                return {"ok": True, "message": "No skins active; everything looks normal."}
            if cmd.get("op") in ("reset", "quit"):
                return {"ok": True, "message": "Nothing to reset; everything looks normal."}
            if cmd.get("op") == "undo":
                return {"ok": False, "message": "Nothing to undo (no skins have been used)."}
            return {"ok": False, "message": "No skins are on right now."}
        start_service()
    with socket.create_connection(("127.0.0.1", PORT), timeout=3) as c:
        c.settimeout(timeout)
        c.sendall((json.dumps(cmd) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = c.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data or b'{"ok": false, "message": "no reply"}')


# ---------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("presets")
    sub.add_parser("windows")
    sub.add_parser("serve")
    for name in ("status", "undo", "reset", "quit"):
        sub.add_parser(name)
    snd = sub.add_parser("send")
    snd.add_argument("json")
    th = sub.add_parser("theme")
    th.add_argument("--window", required=True, help="title text or process name, e.g. spotify")
    th.add_argument("--preset")
    th.add_argument("--color")
    th.add_argument("--tint")
    th.add_argument("--strength", type=float)
    th.add_argument("--backdrop", choices=["none", "starfield", "image"], default="none")
    th.add_argument("--image")
    th.add_argument("--seconds", type=float)
    th.add_argument("--save", help="write the last rendered frame here (PNG) on exit")
    tb = sub.add_parser("taskbar-top")
    tb.add_argument("--seconds", type=float)
    a = ap.parse_args(argv)
    if sys.stdout is not None:          # pythonw.exe has no console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if a.cmd == "serve":
        logging.basicConfig(filename=HERE / "skins.log", level=logging.INFO, encoding="utf-8",
                            format="%(asctime)s %(message)s")
        try:
            svc = Service()
        except OSError:
            log.info("service already running")
            return 0
        log.info("skins service up on 127.0.0.1:%d (GPU=%s)", PORT, GPU)
        svc.loop()
        log.info("skins service stopped")
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.cmd == "presets":
        for k, v in PRESETS.items():
            print(f"{k:12s} {v}")
        return 0
    if a.cmd == "windows":
        for w in app_windows():
            print(f"{w['process']:28s} {w['rect']}  {w['title'][:70]}")
        return 0
    if a.cmd in ("status", "undo", "reset", "quit", "send"):
        cmd = json.loads(a.json) if a.cmd == "send" else {"op": a.cmd}
        r = request(cmd)
        print(r.get("message", r))
        if r.get("status") and r.get("status") != r.get("message"):
            print(r["status"])
        return 0 if r.get("ok") else 1

    screen = Screen()
    if a.cmd == "theme":
        w = find_window(a.window)
        if not w:
            print(f"no visible window matches {a.window!r}")
            return 2
        theme = make_theme(a.preset, color=a.color, tint=a.tint, strength=a.strength)
        bd = None
        if a.backdrop != "none":
            bd = Backdrop("image" if a.image else "starfield", image=a.image,
                          tint=theme.tint_bgr())
        skin = WindowSkin(screen, w["hwnd"], theme, bd)
        log.info("skinning %s (%s) with %s", w["title"][:50], w["process"], theme.name)
        run([skin], a.seconds)
        if skin.frames:
            log.info("%d frames, %.1f ms per frame", skin.frames, skin.cost / skin.frames * 1000)
        if a.save and skin.last_output is not None:
            cv2.imencode(".png", skin.last_output[..., :3])[1].tofile(a.save)
    elif a.cmd == "taskbar-top":
        run([TaskbarTop(screen)], a.seconds)
    screen.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
