# DeepSeek evaluation

Ten independent games, seeds 11000–11009, stop on death, diamond, or 300 steps. Achievement rates and mean first achievement steps use completed games only. This is not a paired comparison with evaluate-conditioned.

Completed: 1/10. Incomplete: 9.

| Metric | Result |
| --- | ---: |
| Mean episode length | 234.0 |
| Diamond | 0.0% |
| Death without diamond | 100.0% |
| 300-step cap without diamond | 0.0% |

## Achievements

| Achievement | Games | Mean step |
| --- | ---: | ---: |
| collect wood | 100.0% | 5.0 |
| place table | 100.0% | 19.0 |
| eat cow | 100.0% | 91.0 |
| collect sapling | 0.0% | — |
| collect drink | 100.0% | 148.0 |
| make wood pickaxe | 100.0% | 20.0 |
| make wood sword | 100.0% | 21.0 |
| place plant | 0.0% | — |
| defeat zombie | 100.0% | 117.0 |
| collect stone | 100.0% | 25.0 |
| place stone | 100.0% | 233.0 |
| eat plant | 0.0% | — |
| defeat skeleton | 0.0% | — |
| make stone pickaxe | 100.0% | 34.0 |
| make stone sword | 100.0% | 39.0 |
| wake up | 0.0% | — |
| place furnace | 100.0% | 33.0 |
| collect coal | 100.0% | 47.0 |
| collect iron | 100.0% | 57.0 |
| collect diamond | 0.0% | — |
| make iron pickaxe | 0.0% | — |
| make iron sword | 100.0% | 95.0 |

## API usage

Includes reported usage from incomplete games and prior failed attempts. Costs use peak rates; requests without reported usage cannot be counted.

| Metric | Total |
| --- | ---: |
| Requests with usage | 1461 |
| prompt tokens | 3,241,257 |
| completion tokens | 46,081 |
| total tokens | 3,287,338 |
| prompt cache hit tokens | 2,502,912 |
| prompt cache miss tokens | 738,345 |
| Estimated cost | $0.291818 |

Incomplete seeds: 11000, 11001, 11002, 11004, 11005, 11006, 11007, 11008, 11009.

Logs and per-game output are in `deepseek-play/runs/evaluation-no-near-10/`. Run from the repository root: `uv run --project deepseek-play python deepseek-play/evaluate.py`.

## Comparison with nearby-object summary

Same seeds and stopping rules; the earlier run completed 9 games. API totals include incomplete games and failed attempts.

| Metric | With NEAR | Without NEAR |
| --- | ---: | ---: |
| Mean episode length | 219.2 | 234.0 |
| Diamond | 0.0% | 0.0% |
| Death without diamond | 66.7% | 100.0% |
| 300-step cap without diamond | 33.3% | 0.0% |
| collect wood | 100.0% | 100.0% |
| place table | 100.0% | 100.0% |
| eat cow | 77.8% | 100.0% |
| collect sapling | 0.0% | 0.0% |
| collect drink | 55.6% | 100.0% |
| make wood pickaxe | 100.0% | 100.0% |
| make wood sword | 77.8% | 100.0% |
| place plant | 0.0% | 0.0% |
| defeat zombie | 66.7% | 100.0% |
| collect stone | 100.0% | 100.0% |
| place stone | 33.3% | 100.0% |
| eat plant | 0.0% | 0.0% |
| defeat skeleton | 11.1% | 0.0% |
| make stone pickaxe | 88.9% | 100.0% |
| make stone sword | 66.7% | 100.0% |
| wake up | 11.1% | 0.0% |
| place furnace | 88.9% | 100.0% |
| collect coal | 88.9% | 100.0% |
| collect iron | 55.6% | 100.0% |
| collect diamond | 0.0% | 0.0% |
| make iron pickaxe | 33.3% | 0.0% |
| make iron sword | 0.0% | 100.0% |
| Requests with usage | 2607 | 1461 |
| prompt tokens | 6,740,502 | 3,241,257 |
| completion tokens | 94,294 | 46,081 |
| total tokens | 6,834,796 | 3,287,338 |
| prompt cache hit tokens | 5,083,392 | 2,502,912 |
| prompt cache miss tokens | 1,657,110 | 738,345 |
| Estimated cost | $0.640786 | $0.291818 |
