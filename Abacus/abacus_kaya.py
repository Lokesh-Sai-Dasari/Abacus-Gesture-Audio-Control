"""Kaya mode: a second voice and personality for Abacus, switched on and off by voice.

    "Abacus, enable Kaya mode"    Kaya takes over: a low, warm, unhurried American woman's
                                  voice, her own way of talking, and she answers to "Kaya"
                                  (and still to "Abacus").
    "Kaya, disable Kaya mode"     back to Abacus.

The mode lasts until it is switched off or Abacus restarts: Abacus always starts as Abacus
(unless it is run with --kaya). Same assistant, same tools, same safety checks; only the voice,
the name and the manner change.

Everything Kaya-specific is in this file, in kaya.md (her character, given to the model) and in
the KAYA_* settings in config.py.

How the voice gets its detail. The neural voice service only takes a speed, a pitch and a
loudness per request; it has no "mood" setting. So a reply is not sent as one block:

  1. plan()       splits the reply into sentences and gives each its own slight speed, pitch and
                  loudness: a question lifts, a short line lands slower, a line ending in "..."
                  drops and trails off, the last sentence settles. A small, repeatable variation
                  keeps two similar sentences from sounding identical.
  2. render()     voices the sentences side by side, then joins them with pauses of different
                  lengths (longest after a trailing-off line).
  3. close_mic()  shapes the sound like a voice close to a good microphone: fuller low end, a
                  softer edge, and quiet syllables brought up a little. No echo.
"""
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config

HERE = Path(__file__).resolve().parent
CHARACTER_FILE = HERE / "kaya.md"
NAME = "Kaya"
WAKE_WORD = "kaya"            # in the Vosk small model's vocabulary (checked)
RENDER_VERSION = 1            # bump when the shaping below changes, so cached clips are remade

_on = False


def active() -> bool:
    return _on


def set_active(on: bool) -> None:
    global _on
    _on = bool(on)


# ---------------------------------------------------------------- hearing "Kaya"

# Whisper's spellings of "Kaya": Kaya, Kaia, Kaiya, Kayah, Khaya, Caya, Gaia, Gaya, Kayum, Kya...
KAYA = r"(?:[kgc]h?a+[iy]+[aeu]+[hm]?|k[iy]a+h?)"
# What Whisper must hear for a "kaya" wake to count.
CONFIRM = re.compile(rf"\b{KAYA}\b", re.I)
# "Kaya, open Chrome" -> "open Chrome". Not "Kaya mode off": there the name is part of the command.
_PREFIX = re.compile(rf"^\W*(?:hello|hey|hi)?[\s,]*{KAYA}\b(?!\W*mode\b)\W*", re.I)

_POLITE = r"(?:(?:okay|ok|please|now|hey|so|and)\s+)*"
_TAIL = r"(?:\s+(?:again|now|please|for now|for me|then))*"
_START = (r"(?:enable|turn on|switch on|start|activate|go into|go to|enter|switch to|change to|"
          r"put on|bring out|bring back|bring in)")
_STOP = (r"(?:disable|turn off|switch off|stop|end|deactivate|exit|leave|quit|get out of|"
         r"go out of|close)")
_MODE = rf"(?:the\s+)?{KAYA}(?:'s)?\s+mode"
ENABLE = re.compile(
    rf"^{_POLITE}(?:{_START}\s+{_MODE}|{_MODE}\s+on|(?:turn|switch)\s+{_MODE}\s+on){_TAIL}$", re.I)
DISABLE = re.compile(
    rf"^{_POLITE}(?:{_STOP}\s+{_MODE}|{_MODE}\s+off|(?:turn|switch)\s+{_MODE}\s+off"
    rf"|(?:go\s+|switch\s+|change\s+)?back to abacus(?:\s+mode)?"
    rf"|(?:{_START}\s+)?abacus mode"
    rf"|bring back abacus|bring abacus back){_TAIL}$", re.I)


def strip_name(text: str) -> str:
    """Remove a leading "Kaya," from a transcript."""
    return _PREFIX.sub("", text).strip()


def toggle(text: str) -> bool | None:
    """True / False if the command just switches Kaya mode on / off, else None."""
    plain = re.sub(r"[\s,.!?;:]+", " ", text.lower().replace("’", "'")).strip()
    if DISABLE.match(plain):
        return False
    if ENABLE.match(plain):
        return True
    return None


# ---------------------------------------------------------------- stock lines

# Short lines spoken without the model. Kept under 80 characters so the voice cache makes them
# instant from the second time on.
LINES = {
    "ack": ["On it.", "Mmm, give me a second.", "Leave it with me.", "Okay, watch this.",
            "One second, Loki.", "Consider it handled."],
    "not_caught": ["Mmm, say that again for me?", "I missed that. One more time?",
                   "Sorry, you lost me. Again?"],
    "mouse_on": ["Okay. I'll borrow your mouse when I need it."],
    "mouse_off": ["Hands off your mouse. I'll stay in the background."],
    "online": ["Hey, you. Kaya's here.", "Kaya online. Miss me?"],
    "kaya_on": ["Mmm, hi. It's Kaya. What are we getting into?",
                "Hey, you. Kaya here. I'm all ears.",
                "Well, hello, Loki. Kaya's got you now."],
    "kaya_already": ["I'm already here, Loki.", "Still me. I didn't go anywhere."],
}


# ---------------------------------------------------------------- persona

def persona(base: str) -> str:
    """The system prompt for Kaya mode: her character (kaya.md) in place of Abacus's, followed by
    Abacus's working rules (everything in persona.md from "How to reply:" on), unchanged."""
    character = CHARACTER_FILE.read_text("utf-8").strip()
    marker = "How to reply:"
    head, found, rules = base.partition(marker)
    if found:
        return f"{character}\n\n{marker}{rules}"
    return (f"{base.rstrip()}\n\nKaya mode is on. The following replaces the name, voice and "
            f"personality described above; every working rule above still applies.\n\n{character}\n")


# ---------------------------------------------------------------- the voice

@dataclass
class Phrase:
    text: str
    rate: int      # percent, relative to the voice's normal speed
    pitch: int     # Hz, relative to the voice's normal pitch
    volume: int    # percent
    pause: float   # seconds of silence after it

    def params(self) -> tuple[str, str, str]:
        return f"{self.rate:+d}%", f"{self.pitch:+d}Hz", f"{self.volume:+d}%"


_ABBREV = re.compile(r"\b(?:mr|mrs|ms|dr|vs|etc|e\.g|i\.e|[ap]\.m)\.$", re.I)
_CLOSERS = "\"')]” "


def _num(setting, default: int = 0) -> int:
    m = re.match(r"\s*([+-]?\d+)", str(setting))
    return int(m.group(1)) if m else default


def sentences(text: str) -> list[str]:
    """Split a reply where a speaker would stop: after . ! ? or a trailing "..."."""
    text = text.replace("…", "...")
    parts: list[str] = []
    for piece in re.split(r"(?<=[.!?])[\"')\]”]*\s+", text.strip()):
        if not piece:
            continue
        if parts and (_ABBREV.search(parts[-1]) or not re.search(r"\w", piece)):
            parts[-1] += " " + piece       # "2 a.m. You..." stays together; so does a stray "..."
        else:
            parts.append(piece)
    return [p for p in parts if re.search(r"\w", p)]


def plan(text: str) -> list[Phrase]:
    """Give each sentence of a reply its own delivery."""
    base_rate = _num(getattr(config, "KAYA_VOICE_RATE", "-10%"))
    base_pitch = _num(getattr(config, "KAYA_VOICE_PITCH", "-12Hz"))
    parts = sentences(text)
    if not getattr(config, "KAYA_EXPRESSIVE", True):
        return [Phrase(" ".join(parts), base_rate, base_pitch, 0, 0.0)] if parts else []
    phrases = []
    for i, s in enumerate(parts):
        end = s.rstrip(_CLOSERS)
        words = len(re.findall(r"[\w']+", s))
        rate = pitch = volume = 0
        pause = 0.18
        if end.endswith("..."):                 # trailing off: lower, slower, softer, and wait
            rate, pitch, volume, pause = -7, -3, -6, 0.42
        elif end.endswith("?"):                 # a question lifts, then leaves room for an answer
            rate, pitch, pause = -1, 4, 0.28
        elif end.endswith("!"):                 # brighter and a touch quicker
            rate, pitch, volume, pause = 3, 3, 3, 0.20
        if words <= 3 and not end.endswith("?"):
            rate -= 5                           # a short line ("Mmm, done.") is allowed to land
            pause += 0.10
        if len(parts) > 1 and i == len(parts) - 1 and not end.endswith("?"):
            rate -= 4                           # the last line settles
            pitch -= 2
        h = int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16)
        rate += h % 5 - 2                       # no two sentences delivered exactly alike,
        pitch += (h >> 8) % 5 - 2               # but the same sentence always sounds the same
        pause += ((h >> 16) % 9 - 4) / 100
        phrases.append(Phrase(s, base_rate + rate, base_pitch + pitch, volume, max(0.08, pause)))
    return phrases


def close_mic(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Warm, close-microphone tone: fuller lows, a softer edge, gently evened-out loudness."""
    n = pcm.size
    if n < sr // 10:
        return pcm
    # Tone curve, applied in one pass over the whole clip (so it adds no ringing or delay).
    freq = np.fft.rfftfreq(n, 1.0 / sr)
    octave = np.log2(np.maximum(freq, 1.0))

    def below(fc: float, width: float) -> np.ndarray:    # 1 well below fc, 0 well above
        return 1.0 / (1.0 + np.exp(4.0 * (octave - np.log2(fc)) / width))

    def around(fc: float, width: float) -> np.ndarray:   # bump centred on fc
        return np.exp(-0.5 * ((octave - np.log2(fc)) / width) ** 2)

    db = (3.0 * below(210, 1.0)             # body: lifts the voice's fundamental and chest tone
          - 30.0 * below(65, 0.35)          # nothing useful down here, only rumble
          - 1.5 * around(3000, 0.55)        # takes the hard edge off consonants
          - 4.0 * (1.0 - below(7500, 0.7))) # a softer top (the levelling below lifts "s" sounds)
    out = np.fft.irfft(np.fft.rfft(pcm) * 10.0 ** (db / 20.0), n).astype(np.float32)

    # Gentle levelling: syllables louder than the threshold are eased down, so soft word endings
    # sit closer to the loud ones, the way a voice near the microphone sounds.
    win = max(1, int(sr * 0.02))
    level = np.sqrt(np.convolve(out * out, np.ones(win, np.float32) / win, "same") + 1e-12)
    voiced = level[level > 1e-3]
    if voiced.size:
        threshold = float(np.percentile(voiced, 90)) * 10.0 ** (-10 / 20)
        gain = np.where(level > threshold, (level / threshold) ** (1 / 1.5 - 1.0), 1.0)
        smooth = np.hanning(max(3, int(sr * 0.05)))
        out = out * np.convolve(gain, smooth / smooth.sum(), "same").astype(np.float32)
    return out


def _fade(clip: np.ndarray, sr: int) -> np.ndarray:
    """A few milliseconds of fade at each end, so joined sentences never click."""
    k = min(int(sr * 0.008), clip.size // 2)
    if k > 0:
        clip = clip.copy()
        ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
        clip[:k] *= ramp
        clip[-k:] *= ramp[::-1]
    return clip


def say_as(text: str) -> str:
    """Respell words the voice gets wrong (config.KAYA_PRONOUNCE), for the voice only."""
    for word, spoken in (getattr(config, "KAYA_PRONOUNCE", None) or {}).items():
        text = re.sub(rf"{re.escape(word)}", spoken, text, flags=re.I)
    return text


def signature() -> str:
    """Everything that changes how a sentence sounds; part of the voice cache key."""
    return "|".join(str(getattr(config, k, None)) for k in (
        "KAYA_VOICE", "KAYA_VOICE_RATE", "KAYA_VOICE_PITCH", "KAYA_EXPRESSIVE",
        "KAYA_WARM_TONE", "KAYA_PRONOUNCE")) + f"|v{RENDER_VERSION}"


def render(text: str, synth, sr: int) -> np.ndarray:
    """The reply as audio samples (-1..1) at `sr`.

    synth(text, voice, rate, pitch, volume) -> samples: one request to the voice service."""
    voice = getattr(config, "KAYA_VOICE", "en-US-AvaNeural")
    text = say_as(text)
    phrases = plan(text)
    if not phrases:
        raise ValueError("nothing to say")

    def fetch(p: Phrase) -> np.ndarray:
        for attempt in (1, 2):                      # the service drops the odd request
            try:
                return synth(p.text, voice, *p.params())
            except Exception:
                if attempt == 2:
                    raise

    try:
        with ThreadPoolExecutor(max_workers=min(4, len(phrases))) as pool:
            clips = list(pool.map(fetch, phrases))
    except Exception:
        # Sentence-by-sentence failed; one plain request for the whole reply is better than
        # falling back to the Windows voice.
        whole = Phrase(text, _num(getattr(config, "KAYA_VOICE_RATE", "-10%")),
                       _num(getattr(config, "KAYA_VOICE_PITCH", "-12Hz")), 0, 0.0)
        phrases, clips = [whole], [fetch(whole)]
    parts: list[np.ndarray] = []
    for p, clip in zip(phrases, clips):
        parts += [_fade(clip, sr), np.zeros(int(sr * p.pause), np.float32)]
    pcm = np.concatenate(parts[:-1])
    if getattr(config, "KAYA_WARM_TONE", True):
        pcm = close_mic(pcm, sr)
    peak = float(np.max(np.abs(pcm))) or 1.0
    return (pcm / peak * 0.9).astype(np.float32)
