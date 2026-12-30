"""Transcribe one song to JSON with word timestamps."""
import json, sys, wave
import numpy as np
from faster_whisper import WhisperModel

name, path = sys.argv[1:]
w = wave.open(path)
audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
model = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=4)
segments, info = model.transcribe(audio, language="sl", beam_size=5, word_timestamps=True,
                                  condition_on_previous_text=False)
out = []
for s in segments:
    out.append(dict(start=s.start, end=s.end, text=s.text.strip(),
                    words=[(x.start, x.end, x.word) for x in s.words]))
    print(f"@@ {name} {s.start:6.1f}-{s.end:6.1f} [{s.avg_logprob:.2f}] {s.text.strip()} || "
          + " ".join(f"{x.word.strip()}@{x.start:.1f}" for x in s.words), flush=True)
json.dump(out, open(f"{name}.json", "w"), ensure_ascii=False, indent=1)
