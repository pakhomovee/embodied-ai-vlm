# DeepSeek on the CPU worker

Run the existing crafting benchmark from the repository root with the local environment and development shards available:

```sh
.venv/bin/python -m checkpoint.api deepseek --out .runtime/deepseek-crafting.jsonl
```

The program waits for one Telegram approval covering up to 22 sequential calls. For a different program, import the client and declare the run purpose and call ceiling. Keep the context open for the full run, including live environment steps.

```python
from craftax_pilot.deepseek_relay import DeepSeekRun

with DeepSeekRun("Test action formatting on two saved observations", max_calls=2) as run:
    for observation in ("Facing a tree", "Facing water"):
        reply = run.complete([{"role": "user", "content": observation}], max_tokens=16)
        print(reply["choices"][0]["message"]["content"])
```

The relay supports text and inline base64 PNG, JPEG and WebP images with deepseek-flash and thinking disabled. One process owns each approval. The host checks the peak uncached RMB tariff and reserves the full input context and bounded output before each call. It releases unused reservation after receiving valid usage. The run can therefore stop below ¥15. A failed or ambiguous call closes the run. Approval buttons expire after one hour. Restarting a process or the relay requires a new approval. Relay elapsed time includes local transport and the pricing check. Measure provider latency using the relay's upstream timing field.
