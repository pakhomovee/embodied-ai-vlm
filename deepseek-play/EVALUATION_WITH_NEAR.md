# DeepSeek evaluation

Ten independent games, seeds 11000–11009, stop on death, diamond, or 300 steps. Achievement rates and mean first achievement steps use completed games only. This is not a paired comparison with evaluate-conditioned.

Completed: 9/10. Incomplete: 1.

| Metric | Result |
| --- | ---: |
| Mean episode length | 219.2 |
| Diamond | 0.0% |
| Death without diamond | 66.7% |
| 300-step cap without diamond | 33.3% |

## Achievements

| Achievement | Games | Mean step |
| --- | ---: | ---: |
| collect wood | 100.0% | 2.7 |
| place table | 100.0% | 18.4 |
| eat cow | 77.8% | 115.0 |
| collect sapling | 0.0% | — |
| collect drink | 55.6% | 128.6 |
| make wood pickaxe | 100.0% | 19.4 |
| make wood sword | 77.8% | 30.1 |
| place plant | 0.0% | — |
| defeat zombie | 66.7% | 142.7 |
| collect stone | 100.0% | 25.4 |
| place stone | 33.3% | 248.3 |
| eat plant | 0.0% | — |
| defeat skeleton | 11.1% | 83.0 |
| make stone pickaxe | 88.9% | 49.5 |
| make stone sword | 66.7% | 82.5 |
| wake up | 11.1% | 248.0 |
| place furnace | 88.9% | 51.2 |
| collect coal | 88.9% | 68.0 |
| collect iron | 55.6% | 77.0 |
| collect diamond | 0.0% | — |
| make iron pickaxe | 33.3% | 165.7 |
| make iron sword | 0.0% | — |

## API usage

Includes reported usage from incomplete games and prior failed attempts. Costs use peak rates; requests without reported usage cannot be counted.

| Metric | Total |
| --- | ---: |
| Requests with usage | 2607 |
| prompt tokens | 6,740,502 |
| completion tokens | 94,294 |
| total tokens | 6,834,796 |
| prompt cache hit tokens | 5,083,392 |
| prompt cache miss tokens | 1,657,110 |
| Estimated cost | $0.640786 |

Incomplete seeds: 11003.

Logs and per-game output are in `deepseek-play/runs/evaluation-10/`. Run from the repository root: `uv run --project deepseek-play python deepseek-play/evaluate.py`.
