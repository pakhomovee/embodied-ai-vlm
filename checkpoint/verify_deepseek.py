"""Verify text and inline Craftax PNG inference in one approved, two-call run."""
import base64
import hashlib
import io
import json
from pathlib import Path
import secrets

from PIL import Image, ImageDraw, ImageFont
from craftax_pilot.deepseek_relay import DeepSeekRun

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / ".runtime" / ("deepseek-check-" + secrets.token_hex(6))
    folder.mkdir(parents=True)
    report = {"live": True, "passed": False, "checks": []}
    destination = folder / "report.json"

    def save():
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(destination)

    def check(run, kind, content, expected):
        row = {"kind": kind, "expected": expected}
        report["checks"].append(row)
        save()
        reply = run.complete([{"role": "user", "content": content}], max_tokens=32)
        answer = reply["choices"][0]["message"]["content"].strip()
        row.update(answer=answer, passed=answer == expected, served_model=reply["model"],
                   usage=reply["usage"], api_ms=reply["relay_api_ms"])
        save()

    alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    marker = "".join(secrets.choice(alphabet) for _ in range(5))
    game = ROOT / "craftax_pilot/vm_results/smoke/reset.png"
    with Image.open(game) as frame:
        canvas = Image.new("RGB", (252, 312), "white")
        canvas.paste(frame.resize((252, 252), Image.Resampling.NEAREST), (0, 60))
    ImageDraw.Draw(canvas).text((126, 30), marker, anchor="mm", fill="black",
                                font=ImageFont.load_default(size=42))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    png = buf.getvalue()
    (folder / "challenge.png").write_bytes(png)
    report["image_sha256"] = hashlib.sha256(png).hexdigest()
    text_code = secrets.token_hex(3).upper()
    print(f"Verification report: {destination}", flush=True)
    try:
        with DeepSeekRun("Verify one text reply and one attached Craftax PNG with a random visual code", 2) as run:
            check(run, "text", "Reply with exactly " + text_code, text_code)
            check(run, "image", [
                {"type": "text", "text": "Read the five characters in the white header above the game. Return exactly those five characters."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}}
            ], marker)
        report["passed"] = all(r["passed"] for r in report["checks"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save()
    if not report["passed"]:
        raise SystemExit("DeepSeek responded but a verification answer did not match")


if __name__ == "__main__":
    main()
