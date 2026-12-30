"""Render one lyric video: python render.py pesmi/<song>.json out.mp4 [seconds]"""
import json, pathlib, subprocess, sys

FPS = 30
HEAD = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Text,Poppins,{size},&H00FFFFFF,&H00FFFFFF,&H50000000,&H00000000,-1,0,0,0,100,100,0,0,1,7,0,5,0,0,0,1
Style: Small,Poppins,34,&H20FFFFFF,&H20FFFFFF,&H50000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,2,60,60,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ts(s):
    cs = max(0, round(s * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass(song, duration):
    x, y = song.get("pos", [960, 540])
    size = song.get("size", 104)
    out = [HEAD.format(size=size)]

    def text(start, end, body, extra=""):
        base = f"{{\\pos({x},{y})\\fad(250,250){extra}"
        # Blurred copy underneath keeps the text readable on bright parts.
        out.append(f"Dialogue: 0,{ts(start)},{ts(end)},Text,,0,0,0,,{base}\\bord10\\blur12\\3a&H30&}}{body}\n")
        out.append(f"Dialogue: 1,{ts(start)},{ts(end)},Text,,0,0,0,,{base}\\bord0}}{body}\n")

    lines = song["lines"]
    first = lines[0][0] if lines else duration
    title_end = min(6.0, first - 0.3)
    if title_end > 1.2:
        text(0.3, title_end, song["title"], f"\\fs{int(size * 1.2)}")
    out.append(f"Dialogue: 0,{ts(0.3)},{ts(8)},Small,,0,0,0,,{{\\fad(400,600)}}{song['credit']}\n")
    for start, end, body in lines:
        assert 0 <= start < end <= duration + 0.5, (start, end, body)
        text(start, end, body)
    return "".join(out)


def main():
    song = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = sys.argv[2]
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", song["audio"]]
    full = float(subprocess.check_output(probe))
    a, b = song.get("trim", [0, full])
    lead = song.get("lead", 0)  # silent title card before the music
    music = min(b, full) - a
    duration = lead + music
    for l in song["lines"]:
        l[0], l[1] = l[0] - a + lead, l[1] - a + lead
    for p, q in zip(song["lines"], song["lines"][1:]):
        assert p[1] <= q[0] + 0.001, f"overlap: {p} {q}"
    pathlib.Path("t.ass").write_text(ass(song, duration), encoding="utf-8")
    shown = min(duration, float(sys.argv[3])) if len(sys.argv) > 3 else duration
    n = int(duration * FPS)
    zoom = song.get("zoom", 0.08)
    video = (f"[0:v]scale=3840:2160,zoompan=z='1+{zoom}*on/{n}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2'"
             f":d={n}:s=1920x1080:fps={FPS},eq=brightness=-0.04,ass=t.ass:fontsdir=fonts,"
             f"fade=t=in:d=0.6,fade=t=out:st={duration - 1.5}:d=1.5,format=yuv420p[v]")
    clean = "highpass=f=90,lowpass=f=6500,afftdn=nr=14:nt=s," if song.get("old") else ""
    audio = (f"[1:a]atrim={a}:{a + music},asetpts=PTS-STARTPTS,afade=t=in:d=0.05,{clean}loudnorm=I=-14:TP=-1.5:LRA=11,"
             f"aresample=48000,aformat=channel_layouts=stereo,adelay={int(lead * 1000)}:all=1,afade=t=out:st={duration - 1.5}:d=1.5[a]")
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "warning", "-i", song["background"], "-i", song["audio"],
                           "-filter_complex", f"{video};{audio}", "-map", "[v]", "-map", "[a]", "-t", str(shown),
                           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-c:a", "aac", "-b:a", "256k",
                           "-movflags", "+faststart", out])


main()
