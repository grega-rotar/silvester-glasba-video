"""Fail when the sound in the finished video does not line up with the lyric times."""
import json, subprocess, sys
import numpy as np

SR = 8000


def load(path):
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"])
    return np.frombuffer(raw, np.int16) / 32768


d = json.load(open(sys.argv[1], encoding="utf-8"))
video, source = load(sys.argv[2]), load(d["audio"])
shift = d.get("trim", [0])[0] - d.get("lead", 0)
bad = 0
for part in (0.2, 0.5, 0.8):
    t = len(video) / SR * part
    x = video[int(t * SR):int((t + 5) * SR)]
    lo = max(0, int((t + shift - 5) * SR))
    y = source[lo:lo + 15 * SR]
    n = len(x) + len(y)
    c = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n)), n)[:len(y) - len(x)]
    off = (lo + int(np.argmax(np.abs(c)))) / SR - (t + shift)
    print(f"SYNC {sys.argv[1]} at {t:.0f}s: {off * 1000:+.0f} ms")
    bad |= abs(off) > 0.05
sys.exit(bad)
