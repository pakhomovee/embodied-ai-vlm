import base64
import hashlib
import io
import json
from pathlib import Path
from PIL import Image
from gpu_model import Generator, append

inputs=json.loads(Path("contexts.json").read_text())
print("16 fixed contexts x 2 decoding modes = 32 calls; 0 game actions",flush=True)
g=Generator()
for row in inputs["rows"]:
    img=base64.b64decode(inputs["images"][row["sha"]],validate=True)
    assert hashlib.sha256(img).hexdigest()==row["sha"]
    for mode in ("free","constrained"):
        reply=g.ask(row["prompt"],Image.open(io.BytesIO(img)).convert("RGB"),
                    inputs["vocabulary"] if mode=="constrained" else None,vocabulary=inputs["vocabulary"])
        if mode=="constrained":
            assert json.loads(reply["answer"])["action"] in inputs["vocabulary"]
        append("interface.jsonl",dict(id=row["id"],image_sha=row["sha"],mode=mode,**reply))
    print(row["id"],g.calls,flush=True)
