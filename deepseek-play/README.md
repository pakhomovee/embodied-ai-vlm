# DeepSeek plays Craftax Classic

Uses the same observations, prompts, ten-turn history, planning and action format as `llm-play`, with DeepSeek Flash instead of local Qwen. The benchmark contains 25 completed games; see [DEEPSEEK_PLAY.md](DEEPSEEK_PLAY.md) for results.

## Run

Put your API key in `.env` as `DEEPSEEK_API_KEY=your-api-key`. The file is ignored by Git. An existing `DEEPSEEK_API_KEY` environment variable takes precedence.

```sh
(cd deepseek-play && uv sync)
(cd deepseek-play && uv run deepseek-play-viewer.py)
```

Open http://127.0.0.1:8765 and use Play or Step once. Each game is saved to `runs/` as JSONL. For a terminal-only run, use `(cd deepseek-play && uv run play.py)`; edit its constants to change the seed or step limit. API calls incur charges.

The viewer shows the cumulative estimated USD cost for planning and action requests, including completed requests preceding an error. Logs include each request's usage and estimated cost. The estimate uses DeepSeek Flash's peak rates as of December 12, 2026: $0.006 per million cached input tokens, $0.30 per million uncached input tokens, and $1.20 per million output tokens. Off-peak rates are lower, so actual charges can be lower; check [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing/) and update `RATES` in `play.py` if prices change. Failed or interrupted requests without usage reported cannot be included.

For the 30-game benchmark and results, run `(cd deepseek-play && uv run benchmark.py)`, then `(cd deepseek-play && uv run report_benchmark.py)` from the repository root. See [DEEPSEEK_PLAY.md](DEEPSEEK_PLAY.md).
