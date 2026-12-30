"""Align every single lyric row with the separated voice: python casi.py <song>"""
import json, re, subprocess, sys, unicodedata
import torch, torchaudio

name = sys.argv[1]
song = json.load(open(f"pesmi/{name}.json", encoding="utf-8"))
subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-i", song["audio"], "-ac", "2", "-ar", "44100", "in.wav"])
subprocess.check_call([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-o", "sep", "in.wav"], stderr=subprocess.DEVNULL)
subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-i", "sep/htdemucs/in/vocals.wav", "-ac", "1", "-ar", "16000", "v.wav"])
wav, sr = torchaudio.load("v.wav")
bundle = torchaudio.pipelines.MMS_FA
model, tokenizer, aligner = bundle.get_model(), bundle.get_tokenizer(), bundle.get_aligner()


def norm(word):
    return re.sub("[^a-z]", "", unicodedata.normalize("NFKD", word.lower()))


def align(a, b, rows):
    a = max(0, a)
    part = wav[:, int(a * sr):int(b * sr)]
    words = [[norm(w) for w in r.split() if norm(w)] for r in rows]
    with torch.inference_mode():
        emission, _ = model(part)
    spans = aligner(emission[0], tokenizer([w for r in words for w in r]))
    k = part.shape[1] / emission.shape[1] / sr
    out, i = [], 0
    for r in words:
        sp = [x for w in spans[i:i + len(r)] for x in w]
        i += len(r)
        out.append((round(a + sp[0].start * k, 2), round(a + sp[-1].end * k, 2),
                    round(sum(x.score * len(x) for x in sp) / sum(len(x) for x in sp), 2)))
    return out


blocks = song["lines"]
groups, cur = [], []
for bl in blocks:
    if cur and (bl[0] - cur[-1][1] > 2.5 or cur[-1][2].rstrip()[-1] in ".?!"):
        groups.append(cur)
        cur = []
    cur.append(bl)
groups.append(cur)
for g in groups:
    rows = [r for bl in g for r in bl[2].split("\\N")]
    whole = align(g[0][0] - 0.8, g[-1][1] + 0.8, rows)
    single = [x for bl in g for x in align(bl[0] - 0.5, bl[1] + 0.5, bl[2].split("\\N"))]
    for r, w, s in zip(rows, whole, single):
        print(f"@@ {name}|{w[0]}|{w[1]}|{w[2]}|{s[0]}|{s[1]}|{s[2]}|{r}", flush=True)
