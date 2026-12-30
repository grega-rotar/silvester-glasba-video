"""Score alternative wordings of unclear lines against the separated voice."""
import json, re, subprocess, sys, unicodedata
import torch, torchaudio

name = sys.argv[1]
windows = json.load(open("izbire.json", encoding="utf-8"))[name]
subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-i", sys.argv[2], "-ac", "2", "-ar", "44100", "in.wav"])
subprocess.check_call([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-o", "sep", "in.wav"], stderr=subprocess.DEVNULL)
subprocess.check_call(["ffmpeg", "-loglevel", "error", "-y", "-i", "sep/htdemucs/in/vocals.wav", "-ac", "1", "-ar", "16000", "v.wav"])
wav, sr = torchaudio.load("v.wav")
rms = [wav[0, i:i + sr].pow(2).mean().sqrt().item() for i in range(0, wav.shape[1], sr)]
print("@@", name, "voice level per second:", " ".join(f"{int(1000 * r)}" for r in rms), flush=True)

bundle = torchaudio.pipelines.MMS_FA
model, tokenizer, aligner = bundle.get_model(), bundle.get_tokenizer(), bundle.get_aligner()
def norm(word):
    word = unicodedata.normalize("NFKD", word.lower())
    return re.sub("[^a-z]", "", word)


for a, b, options in windows:
    part = wav[:, int(a * sr):int(b * sr)]
    with torch.inference_mode():
        emission, _ = model(part)
    logp = torch.log_softmax(emission, dim=-1)
    k = part.shape[1] / emission.shape[1] / sr
    for text in options:
        words = [norm(w) for w in text.split()]
        spans = aligner(emission[0], tokenizer(words))
        flat = [x for w in spans for x in w]
        ids = torch.tensor([x.token for x in flat])
        ctc = torch.nn.functional.ctc_loss(logp.transpose(0, 1), ids[None], torch.tensor([logp.shape[1]]),
                                           torch.tensor([len(ids)]), blank=0, reduction="sum").item()
        score = sum(x.score * len(x) for x in flat) / sum(len(x) for x in flat)
        print(f"@@ {name} {a:5.1f} loss {ctc:6.1f} score {score:.2f} {a + flat[0].start * k:5.1f}-{a + flat[-1].end * k:5.1f} {text}", flush=True)
