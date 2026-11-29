"""Run on the host from the committed checkout. Bind flags from colab-worker help."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess

WORKER = "/root/.local/share/embodied-ai/colab-worker"


def help_for(cmd):
    result = subprocess.run([*cmd, "--help"], capture_output=True, text=True)
    return result.stdout + "\n" + result.stderr


def command(root, revision, worker=WORKER):
    cmd = [worker]
    help_text = help_for(cmd)
    if re.search(
        r"(?:^\s*run(?:\s|$)|\{[^}]*\brun\b[^}]*\}|\brun\s+(?:\[|--|<))",
        help_text,
        re.M | re.I,
    ):
        cmd.append("run")
        sub = help_for(cmd)
        if "usage" in sub.lower():
            help_text = sub

    def option(names):
        return next(
            (
                name
                for name in names
                if re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", help_text)
            ),
            None,
        )

    entry = option(
        [
            "--entrypoint",
            "--entry-point",
            "--script",
            "--python-file",
            "--entry",
            "--file",
        ]
    )
    if entry:
        cmd.extend([entry, "t4_smoke.py"])
    elif re.search(
        r"(?:\bSCRIPT(?:_PATH)?\b|\bENTRYPOINT\b|<script(?:\.py)?>|\bfile\.py\b)",
        help_text,
        re.I,
    ):
        cmd.append("t4_smoke.py")
    else:
        raise SystemExit(
            "Could not identify a Python entry argument in the host usage.\n"
            + help_text
        )
    for names, value in [
        (["--repo-dir", "--repo-path", "--repo"], str(root)),
        (["--revision", "--git-rev", "--rev", "--commit", "--ref"], revision),
        (["--accelerator", "--gpu-type"], "T4"),
    ]:
        flag = option(names)
        if flag:
            cmd.extend([flag, value])
    return cmd


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--revision", required=True)
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    actual = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != args.revision:
        raise SystemExit(f"Launch checkout is at {actual}, expected {args.revision}")
    cmd = command(root, args.revision)
    print(shlex.join(cmd), flush=True)
    if not args.print_only:
        os.chdir(root)
        os.execv(WORKER, cmd)
