"""Check decoded reward values and turn numbers on the first frame of every turn."""

import json, re, subprocess, tempfile
from pathlib import Path
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

ff = get_ffmpeg_exe()
root = Path(__file__).resolve().parents[1]
rows = [
    json.loads(line)
    for line in (root / "thinking-reward/scores.jsonl").read_text().splitlines()
]
ratings = [
    json.loads(line)
    for line in (root / "deepseek-pilot/ratings.jsonl").read_text().splitlines()
]


def video(*args):
    return subprocess.check_output([ff, "-threads", "2", "-v", "error", *args])


def ts(i):
    return f"0:{i // 60:02}:{i % 60:02}.00"


def check_video(p):
    cap = re.search(r"cap(\d+)", p.name)
    seed = int(re.search(r"seed(\d+)", p.name)[1])
    cap = cap[1] if cap else "1024"
    rr = [
        r
        for r in rows
        if re.search("cap" + cap + r"(?:-|/)", r["ep"])
        and r["ep"].endswith(f"/s{seed}-r0")
    ]
    if p.name.endswith("seed1-thinking.mp4"):
        metadata = video("-i", str(p), "-f", "ffmetadata", "-").decode()
        ix = [
            round(int(t) * int(a) / int(b))
            for a, b, t in re.findall(r"TIMEBASE=(\d+)/(\d+)\nSTART=(\d+)", metadata)
        ]
    else:
        judged = {r["turn"] for r in ratings if r["seed"] == seed}
        ix = []
        frame = 0
        for r in rr:
            ix.append(frame)
            frame += (
                (48 if r["turn"] in judged else 6)
                if p.parent.name == "deepseek-pilot"
                else 1
                if "thinking" in p.name
                else 12
            )
    assert len(ix) == len(rr)
    select = "+".join(f"eq(n\\,{n})" for n in ix)
    actual = video(
        "-i",
        str(p),
        "-vf",
        f"select={select},crop=800:66:0:ih-72,format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    )
    with tempfile.TemporaryDirectory() as d:
        ass = Path(d) / "expected.ass"
        header = """[Script Info]
ScriptType: v4.00+
PlayResX: 800
PlayResY: 66
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Line,DejaVu Sans,23,&H00EAF7FA,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,18,8,2,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        for i, r in enumerate(rr):
            line = "Thinking {thinking:+.2f}     Bonus {bonus:+.2f}     Penalty {penalty:+.2f}     Native + thinking {combined:+.2f}".format(
                **r
            )
            header += f"Dialogue: 0,{ts(i)},{ts(i + 1)},Line,,0,0,0,,{{\\pos(18,6)}}{line}\\NTurn {i + 1}\n"
        ass.write_text(header)
        ref = video(
            "-f",
            "lavfi",
            "-i",
            "color=c=0x203743:s=800x66:r=1",
            "-vf",
            f"ass={ass},format=gray",
            "-frames:v",
            str(len(rr)),
            "-f",
            "rawvideo",
            "-",
        )
    a = np.frombuffer(actual, np.uint8).reshape(len(rr), 66, 800) > 140
    b = np.frombuffer(ref, np.uint8).reshape(a.shape) > 140
    # First row covers all scores; second crop includes turn number only.
    for j in range(len(rr)):
        for ys, xs in [
            (slice(1, 30), slice(0, 800)),
            (slice(31, 50), slice(15, 76 if j < 9 else 87)),
        ]:
            u = a[j, ys, xs]
            v = b[j, ys, xs]
            miss = np.logical_xor(u, v).sum() / max(1, v.sum())
            if ys.start == 1:
                # A single wrong digit can be small relative to the whole line.
                error = (
                    np.logical_xor(u, v)[:, :800]
                    .reshape(u.shape[0], 40, 20)
                    .sum(axis=(0, 2))
                    .max()
                )
                if error > 12:
                    raise ValueError((str(p), j + 1, "score glyph", int(error)))
            if miss > 0.04:
                raise ValueError((str(p), j + 1, float(miss)))
    print(p, len(rr), flush=True)


if __name__ == "__main__":
    for folder in ("deepseek-pilot", "replays-8b"):
        for video_path in sorted((root / folder).glob("*.mp4")):
            check_video(video_path)
