# Abacus - Gesture/Audio Control

Control a Windows PC with your hands and your voice. A webcam turns hand gestures into mouse,
scroll and window actions, and a voice assistant called **Abacus** takes spoken commands,
cleans up dictation and can operate apps and websites on your behalf.

The two halves run as one program: starting Gesture Control starts Abacus, and closing it stops
both. They also hand work to each other. Clicking into a search box with a gesture starts
dictation, and when Abacus needs the real mouse it first parks the gesture pointer.

## Gesture Control (`GestureControl/`)

| Hand | Gesture | Action |
|---|---|---|
| Right | Point the index finger | Move the pointer (tilt the finger and/or move the hand) |
| Right | Lift the middle finger | Click (twice quickly = double click) |
| Right | Open the hand | Let go of the pointer to re-centre |
| Right | Make a fist and hold still | Right click (the pointer stays free afterwards) |
| Right | Make a fist and move it | Drag-select from where the fist closed |
| Left | Point up / down | Scroll, continuously while held |
| Left | Point left / right | Previous / next tab, or previous / next app over the desktop |
| Left | Pinch / spread | Minimize / maximize the window |
| Both | Open palms, fingers outward | Alt+Tab view; move a hand to pick, tap to open |
| Either | Snap | Play / next track in Spotify |

How it works, and the decisions that mattered:

- **Hand tracking** is MediaPipe's HandLandmarker on the webcam feed (OpenCV, MJPG for 30 fps).
- **Hybrid pointer.** Aiming with the finger's 3-D angle is precise but tiring, and moving the
  whole hand covers distance but is shaky. The pointer adds both, with movement measured from
  the wrist so a tilt that pivots at the wrist is not counted twice. Each half has its own
  One Euro filter, and a 250 Hz glide thread keeps the cursor smooth between camera frames.
- **Clicking without moving.** An early forward-tap click dragged the pointer off target, so the
  click became a middle-finger lift, and the pointer freezes while the lift happens.
- **Calibration and learning.** `--calibrate` fits the smoothing and click thresholds to your
  hand. Settings are kept per desk setup (laptop alone vs. docked with the camera off to the
  side), and a learned camera angle switches on a "side view" mode for the docked case. Click
  thresholds keep adapting while you use it.

### On-screen feedback over every app (`GestureControl/desktop_overlay.py`)

A click-through layer drawn over the whole desktop shows what your hands and eyes are doing,
whatever app is in front. It needs no extension or plugin in any app: it is a few small
always-on-top Windows layers with per-pixel transparency (UpdateLayeredWindow), drawn with
OpenCV and PIL on its own thread, that never take focus and are left out of screenshots.

- **Cursor halo:** a scope ring that turns as you move and leaves a short trail when you move
  fast, then tightens into a crosshair while a click is made. Clicks ripple, right clicks ripple
  twice in another colour, and a fist fills an arc as it counts down to its right click.
- **Left hand:** chevrons stream up or down while you scroll, and arrows sweep for tab switches.
  A pinch shrinks viewfinder corners off the window it minimizes, and a reverse pinch opens them.
- **Eyes and head:** an almond around the ring for the eye pointer (its lids close as you hold
  your eyes shut to toggle it), and a compass with a heading arrow for head steering.
- **HUD:** a glass capsule showing which hands are in view, the mode, the last action and the
  camera position. It moves to the other edge when the pointer comes near it.
- **Adapts:** per-monitor DPI and multiple monitors, a contrast edge picked from the brightness
  under the pointer, the Windows light/dark theme and accent colour, a quiet compact mode over
  fullscreen apps, and no trail or spinning when Windows' animation effects are off.

`python GestureControl\desktop_overlay.py --demo` walks through it without a camera, and
`--no-overlay` turns it off. Settings are at the top of the file.

### Eyes and head (`GestureControl/eye_control.py`)

At start it asks where the camera is, and each position gets its own kind of hands-free pointer:

- **Front camera: eye tracking.** A one-minute calibration (C in the preview) learns where you
  are looking from your eyes and head together, and the pointer jumps to a steady look and then
  holds still while your right hand does the fine work. G switches between "jump" and "follow".
- **Side camera: head movement only.** From the side the far eye is hidden and gaze is unreliable,
  so the head steers the pointer like a mouse: a slow turn moves it a little, a quick turn moves
  it far. It works with no calibration; C learns your head range and blinks in about 40 seconds.
- **Blinks** (both views, after calibration): close both eyes about a second to switch the
  pointer on or off. With both eyes visible, a left wink clicks and a right wink right-clicks.
- Calibrations are kept per desk setup and camera position. FaceLandmarker runs on the same
  camera as the hands.

## Abacus voice assistant (`Abacus/`)

Say **"Abacus, ..."** followed by a command in one breath. See [`Abacus/README.md`](Abacus/README.md)
for the full command list.

- **Listening:** a small Vosk model spots the wake word cheaply, and faster-whisper
  (large-v3-turbo on the GPU) confirms it and transcribes the command. It understands English,
  Telugu and Tamil and replies in English.
- **Thinking:** commands go to Claude through the Claude Code CLI, kept warm as two
  long-running stream-json processes: a faster model for dictation clean-up and a stronger one
  with tools for real tasks.
- **Doing:** an MCP server gives the agent Windows tools built on UI Automation, so it can read
  and press controls in a window without taking over your mouse. Clicks, typing, Chrome
  automation and a browser extension that keeps interface changes ("hide Shorts on YouTube")
  are also available.
- **Smart dictation:** "Abacus, type ..." or holding Ctrl+Win removes filler words and
  self-corrections, then types the text in a style that suits the app it is going into.
- **Safety:** routine actions run directly. Anything risky is blocked or shown as a Yes/No
  dialog, and messages to other people are only drafted until you say "Abacus, send it".
- **Skins:** "make Spotify dark", "hide that sidebar", "move the taskbar to the top": Abacus
  redraws any desktop app's window as you see it (Windows Graphics Capture plus a click-through
  overlay), so it works on every app without a plugin and never restarts the app.
- **Kaya mode:** "enable Kaya mode" swaps in a second voice and personality. Its character
  file (`Abacus/kaya.md`) is personal and not included; write your own to use it.
- **Feedback:** a small click-through overlay shows when it is listening, the live transcript,
  and the reply, which is also spoken with a neural voice (edge-tts).

## Setup (Windows 10/11, Python 3.12)

```powershell
git clone https://github.com/Lokesh-Sai-Dasari/Abacus-Gesture-Audio-Control
cd Abacus-Gesture-Audio-Control
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Download the two models (they are not stored in the repo):

- `GestureControl/models/hand_landmarker.task` from
  [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)
- `GestureControl/models/face_landmarker.task` from
  [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models)
  (only needed for eye and head pointing; `--no-eyes` turns it off)
- `Abacus/models/vosk-model-small-en-us-0.15/` (unzipped) from
  [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models)

Abacus also needs the [Claude Code](https://claude.com/claude-code) CLI on your PATH, signed in.
For GPU transcription, also install `nvidia-cublas-cu12` and `nvidia-cudnn-cu12==9.*`;
without a GPU it falls back to a smaller model on the CPU.

Run:

```powershell
python GestureControl\gesture_control.py --calibrate   # first time: fit it to your hand
python GestureControl\gesture_control.py               # gestures + Abacus
python Abacus\abacus.py                                # voice only
```

Tests: `python GestureControl	ests	est_eye.py` and `python GestureControl	ests	est_view.py` and `python GestureControl	ests	est_overlay.py`.

Useful flags: `gesture_control.py --dry` (no input is sent), `--selftest` (camera and model check), `--front` / `--side` / `--no-eyes` / `--no-overlay`,
`abacus.py --check` (silent health check), `abacus.py --text "..."` (type a command instead of speaking).
Tuning constants are at the top of `gesture_control.py` and in `Abacus/config.py`.

## Notes

- Windows only: it uses Win32, UI Automation and Windows media controls directly.
- Abacus runs on your own Claude Code login, and edge-tts is an unofficial client for
  Microsoft's voices.
- Built with Claude Code as a coding assistant.

## License

MIT. See [LICENSE](LICENSE).
