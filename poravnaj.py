"""Second pass: separate the voice, re-listen in short windows, align known verses."""
import json, re, subprocess, sys, unicodedata
import torch, torchaudio
from faster_whisper import WhisperModel

name = sys.argv[1]
windows = json.load(open("okna.json", encoding="utf-8"))[name]
subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-i", sys.argv[2], "-ac", "2", "-ar", "44100", "in.wav"])
subprocess.check_call([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-o", "sep", "in.wav"], stderr=subprocess.DEVNULL)
subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-i", "sep/htdemucs/in/vocals.wav", "-ac", "1", "-ar", "16000", "v.wav"])
wav, sr = torchaudio.load("v.wav")
rms = [wav[0, i:i + sr].pow(2).mean().sqrt().item() for i in range(0, wav.shape[1], sr)]
print("@@", name, "voice level per second:", " ".join(f"{int(1000 * r)}" for r in rms), flush=True)

bundle = torchaudio.pipelines.MMS_FA
model, tokenizer, aligner = bundle.get_model(), bundle.get_tokenizer(), bundle.get_aligner()
whisper = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=4)


def norm(word):
    word = unicodedata.normalize("NFKD", word.lower())
    return re.sub("[^a-z]", "", word)


for a, b, hint, lines in windows:
    part = wav[:, int(a * sr):int(b * sr)]
    seg, _ = whisper.transcribe(part[0].numpy(), language="sl", beam_size=5, word_timestamps=True,
                                condition_on_previous_text=False, initial_prompt=hint or None)
    for s in seg:
        print(f"@@ {name} heard {a + s.start:6.1f}-{a + s.end:6.1f} [{s.avg_logprob:.2f}] {s.text.strip()} || "
              + " ".join(f"{w.word.strip()}@{a + w.start:.1f}" for w in s.words), flush=True)
    if lines:
        words = [[norm(w) for w in l.split() if norm(w)] for l in lines]
        flat = [w for l in words for w in l]
        with torch.inference_mode():
            emission, _ = model(part)
            spans = aligner(emission[0], tokenizer(flat))
        k = part.shape[1] / emission.shape[1] / sr
        i = 0
        for l, ws in zip(lines, words):
            sp = spans[i:i + len(ws)]
            i += len(ws)
            score = sum(x.score * len(x) for w in sp for x in w) / sum(len(x) for w in sp for x in w)
            print(f"@@ {name} align {a + sp[0][0].start * k:6.1f}-{a + sp[-1][-1].end * k:6.1f} ({score:.2f}) {l}", flush=True)
