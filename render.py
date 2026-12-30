"""Render one lyric video.

python render.py pesmi/<song>.json out.mp4          full video
python render.py pesmi/<song>.json out.png 12.5     one frame at 12.5 s

Two rows are always visible: the row being sung and the next one.
Row times in the JSON are seconds in the original recording.
"""
import json, os, subprocess, sys, wave
from multiprocessing import get_context

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, RATE = 1920, 1080, 60, 48000
SCROLL, GAP, DIM, SMALL = 0.6, 2.5, 0.56, 0.8


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def font(size):
    f = ImageFont.truetype("fonts/Fraunces.ttf", int(size))
    f.set_variation_by_axes([96, 650, 100, 0])
    return f


def sprite(text, size, colour=(255, 255, 255), shadow=0.12):
    """Premultiplied colour and coverage of text with a soft shadow."""
    f, pad = font(size), int(size * 0.6)
    w, h = int(f.getlength(text)) + 2 * pad, int(size * 1.5) + 2 * pad
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).text((w / 2, h / 2), text, font=f, anchor="mm", fill=255)
    a = np.asarray(mask, np.float32) / 255
    s = np.asarray(mask.filter(ImageFilter.GaussianBlur(size * shadow)), np.float32) / 255
    s = np.clip(s * 1.7, 0, 0.8)
    cover = 1 - (1 - a) * (1 - s)
    return np.dstack([a * c for c in colour[::-1]] + [cover]).astype(np.float32)


def paste(frame, spr, cx, cy, scale, opacity):
    if opacity <= 0.004:
        return
    h, w = spr.shape[:2]
    x0, y0 = cx - scale * w / 2, cy - scale * h / 2
    l, t = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    r, b = min(W, int(np.ceil(x0 + scale * w)) + 1), min(H, int(np.ceil(y0 + scale * h)) + 1)
    if r <= l or b <= t:
        return
    m = np.float32([[scale, 0, x0 - l], [0, scale, y0 - t]])
    s = cv2.warpAffine(spr, m, (r - l, b - t), flags=cv2.INTER_LINEAR) * opacity
    roi = frame[t:b, l:r].astype(np.float32)
    frame[t:b, l:r] = np.clip(roi * (1 - s[..., 3:]) + s[..., :3] + 0.5, 0, 255).astype(np.uint8)


class Song:
    def __init__(self, path):
        d = self.d = json.load(open(path, encoding="utf-8"))
        full = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                              "-of", "csv=p=0", d["audio"]]))
        self.a, b = d.get("trim", [0, full])
        self.music = min(b, full) - self.a
        self.lead = d.get("lead", 0)
        self.duration = self.lead + self.music
        shift = self.lead - self.a
        self.rows = [(s + shift, e + shift, t) for s, e, t in d["rows"]]
        for p, q in zip(self.rows, self.rows[1:]):
            assert p[0] < q[0], f"rows out of order: {p} {q}"
        assert self.rows[0][0] > 0 and self.rows[-1][1] <= self.duration + 0.3
        self.x, self.y = d["pos"]
        widest = max(font(100).getlength(r[2]) for r in self.rows) / 100
        self.size = min(d.get("size", 124), d["width"] / widest)
        self.step = self.size * 1.36
        self.sprites = [sprite(r[2], self.size) for r in self.rows]
        self.title = [sprite(t, min(self.size * 1.25, d["width"] / (font(100).getlength(t) / 100)))
                      for t in d["title"].split("\n")]
        self.credit = sprite(d["credit"], 30)
        n = len(self.rows)
        self.on, self.off, self.scroll = [], [], []
        for i, (s, e, _) in enumerate(self.rows):
            self.on.append(s - 0.30)
            after = self.rows[i + 1][0] if i + 1 < n else 1e9
            self.off.append(e + 0.4 if after - e > GAP else after - 0.30)
            before = self.rows[i - 1][1] if i else -1e9
            self.scroll.append(before + 0.5 if s - before > GAP else s - 0.45)
        self.title_out = min(5.0, max(1.2, self.rows[0][0] - 1.6))
        im = cv2.imread(d["background"])
        self.bg = cv2.convertScaleAbs(cv2.resize(im, (2208, 1242), interpolation=cv2.INTER_AREA), alpha=0.86)

    def frame(self, t):
        z = (1 + self.d.get("zoom", 0.08) * t / self.duration) * W / 2208
        m = np.float32([[z, 0, W / 2 - z * 1104], [0, z, H / 2 - z * 621]])
        f = cv2.warpAffine(self.bg, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = ease((t - self.title_out) / 0.7)
        seen = ease((t - 0.3) / 0.8) * (1 - out)
        for i, s in enumerate(self.title):
            y = self.y + (i - (len(self.title) - 1) / 2) * self.size * 1.5
            paste(f, s, self.x, y + 24 * (1 - ease((t - 0.3) / 0.8)) - 40 * out, 1, seen)
        paste(f, self.credit, W / 2, H - 46, 1, 0.8 * ease((t - 0.6) / 0.8) * (1 - ease((t - 7) / 0.8)))
        n = len(self.rows)
        # The final row lights up in place, so two rows stay on screen to the end.
        pos = sum(ease((t - self.scroll[i]) / SCROLL) for i in range(1, n - 1))
        shown = ease((t - self.title_out - 0.35) / 0.7) * (1 - ease((t - self.rows[-1][1] - 0.6) / 0.8))
        for i in range(max(0, int(pos) - 1), min(n, int(pos) + 4)):
            slot = i - pos
            vis = min(1.0, max(0.0, 1 + slot)) ** 1.6 if slot < 0 else min(1.0, max(0.0, 2 - slot))
            lit = ease((t - self.on[i]) / 0.4) * (1 - ease((t - self.off[i]) / 0.4))
            paste(f, self.sprites[i], self.x, self.y + (slot - 0.5) * self.step + 20 * (1 - ease((t - self.title_out - 0.35) / 0.7)),
                  SMALL + (1 - SMALL) * lit, vis * shown * (DIM + (1 - DIM) * lit))
        if t > self.duration - 1.2 or t < 0.6:
            f = cv2.convertScaleAbs(f, alpha=min(1, t / 0.6, max(0, (self.duration - t) / 1.2)))
        return f

    def audio(self, path):
        clean = "highpass=f=90,lowpass=f=6500,afftdn=nr=14:nt=s," if self.d.get("old") else ""
        raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", self.d["audio"], "-af",
                                       f"{clean}loudnorm=I=-14:TP=-1.5:LRA=11,aresample={RATE}",
                                       "-ac", "2", "-f", "s16le", "-"])
        x = np.frombuffer(raw, np.int16).reshape(-1, 2).astype(np.float32)
        x = x[int(self.a * RATE):int((self.a + self.music) * RATE)].copy()
        k = int(1.5 * RATE)
        x[-k:] *= np.linspace(1, 0, k)[:, None]
        x[:480] *= np.linspace(0, 1, 480)[:, None]
        x = np.vstack([np.zeros((int(self.lead * RATE), 2), np.float32), x]).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes(x.tobytes())


def part(path, k, first, last):
    cv2.setNumThreads(1)
    song = Song(path)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast",
                            "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", f"part{k}.mp4"], stdin=subprocess.PIPE)
    for i in range(first, last):
        enc.stdin.write(song.frame(i / FPS).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0


def main():
    song, out = Song(sys.argv[1]), sys.argv[2]
    if len(sys.argv) > 3:
        cv2.imwrite(out, song.frame(float(sys.argv[3])))
        return
    song.audio("a.wav")
    n, cores = int(song.duration * FPS), os.cpu_count()
    cuts = [n * k // cores for k in range(cores + 1)]
    jobs = [get_context("spawn").Process(target=part, args=(sys.argv[1], k, cuts[k], cuts[k + 1])) for k in range(cores)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    assert all(j.exitcode == 0 for j in jobs)
    with open("parts.txt", "w") as f:
        f.writelines(f"file part{k}.mp4\n" for k in range(cores))
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", "parts.txt", "-i", "a.wav",
                           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                           "-movflags", "+faststart", out])


if __name__ == "__main__":
    main()
