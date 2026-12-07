"""Copy Qwen3.5's chat template, changed only so past assistant turns keep their thinking."""
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
template = source.read_text()
stock = "{%- if loop.index0 > ns.last_query_index %}"
if template.count(stock) != 1:
    raise SystemExit(f"expected the condition once, found {template.count(stock)}")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(template.replace(stock, "{%- if true %}"))
print(f"wrote {target}: '{stock}' -> '{{%- if true %}}'")
