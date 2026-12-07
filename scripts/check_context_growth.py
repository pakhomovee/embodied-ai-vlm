"""Per round: how much the prompt grew, and how much of that was the previous turn's output."""
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    print("==", run)
    for path in sorted(Path("runs", run).glob("*/steps.jsonl"))[:2]:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for a, b in zip(rows, rows[1:]):
            grew = b["prompt_tokens"] - a["prompt_tokens"]
            print(f"  {path.parent.name} step {b['step']}: prompt grew {grew} = previous output "
                  f"{a['completion_tokens']} + {grew - a['completion_tokens']} other | previous finish "
                  f"{a['finish_reason']}, answer {a['answer'][:40]!r}")
