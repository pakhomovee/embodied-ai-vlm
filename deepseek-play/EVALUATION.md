# DeepSeek evaluation

Ten independent games, seeds 11000–11009, stop on death, diamond, or 300 steps. Achievement rates and mean first achievement steps use completed games only. This is not a paired comparison with evaluate-conditioned.

Completed: 10/10. Incomplete: 0.

| Metric | Result |
| --- | ---: |
| Mean episode length | 203.8 |
| Diamond | 0.0% |
| Death without diamond | 90.0% |
| 300-step cap without diamond | 10.0% |

## Achievements

| Achievement | Games | Mean step |
| --- | ---: | ---: |
| collect wood | 100.0% | 3.6 |
| place table | 100.0% | 28.7 |
| eat cow | 90.0% | 100.3 |
| collect sapling | 30.0% | 17.0 |
| collect drink | 90.0% | 73.1 |
| make wood pickaxe | 100.0% | 29.7 |
| make wood sword | 90.0% | 30.7 |
| place plant | 20.0% | 133.0 |
| defeat zombie | 60.0% | 105.7 |
| collect stone | 100.0% | 56.4 |
| place stone | 10.0% | 278.0 |
| eat plant | 0.0% | — |
| defeat skeleton | 10.0% | 142.0 |
| make stone pickaxe | 90.0% | 92.1 |
| make stone sword | 30.0% | 143.7 |
| wake up | 10.0% | 193.0 |
| place furnace | 80.0% | 87.8 |
| collect coal | 70.0% | 97.9 |
| collect iron | 50.0% | 141.0 |
| collect diamond | 0.0% | — |
| make iron pickaxe | 10.0% | 217.0 |
| make iron sword | 0.0% | — |

## API usage

Includes reported usage from incomplete games and prior failed attempts. Costs use peak rates; requests without reported usage cannot be counted.

| Metric | Total |
| --- | ---: |
| Requests with usage | 2449 |
| prompt tokens | 6,061,267 |
| completion tokens | 89,702 |
| total tokens | 6,150,969 |
| prompt cache hit tokens | 4,660,352 |
| prompt cache miss tokens | 1,400,915 |
| Estimated cost | $0.555879 |

Incomplete seeds: none.

Logs and per-game output are in `deepseek-play/runs/evaluation-no-near-10/`. Run from the repository root: `uv run --project deepseek-play python deepseek-play/evaluate.py`.

## Comparison with nearby-object summary

Same seeds and stopping rules; the earlier run completed 9 games. API totals include incomplete games and failed attempts.

| Metric | With NEAR | Without NEAR |
| --- | ---: | ---: |
| Mean episode length | 219.2 | 203.8 |
| Diamond | 0.0% | 0.0% |
| Death without diamond | 66.7% | 90.0% |
| 300-step cap without diamond | 33.3% | 10.0% |
| collect wood | 100.0% | 100.0% |
| place table | 100.0% | 100.0% |
| eat cow | 77.8% | 90.0% |
| collect sapling | 0.0% | 30.0% |
| collect drink | 55.6% | 90.0% |
| make wood pickaxe | 100.0% | 100.0% |
| make wood sword | 77.8% | 90.0% |
| place plant | 0.0% | 20.0% |
| defeat zombie | 66.7% | 60.0% |
| collect stone | 100.0% | 100.0% |
| place stone | 33.3% | 10.0% |
| eat plant | 0.0% | 0.0% |
| defeat skeleton | 11.1% | 10.0% |
| make stone pickaxe | 88.9% | 90.0% |
| make stone sword | 66.7% | 30.0% |
| wake up | 11.1% | 10.0% |
| place furnace | 88.9% | 80.0% |
| collect coal | 88.9% | 70.0% |
| collect iron | 55.6% | 50.0% |
| collect diamond | 0.0% | 0.0% |
| make iron pickaxe | 33.3% | 10.0% |
| make iron sword | 0.0% | 0.0% |
| Requests with usage | 2607 | 2449 |
| prompt tokens | 6,740,502 | 6,061,267 |
| completion tokens | 94,294 | 89,702 |
| total tokens | 6,834,796 | 6,150,969 |
| prompt cache hit tokens | 5,083,392 | 4,660,352 |
| prompt cache miss tokens | 1,657,110 | 1,400,915 |
| Estimated cost | $0.640786 | $0.555879 |

## Comparison of all observation variants

Same seeds and stopping rules. The near-only run uses the newer one-goal planning and lava instructions, so results also reflect prompt changes. API totals include incomplete games and failed attempts.

| Metric | Map + NEAR (9 games) | Map only | NEAR only |
| --- | ---: | ---: | ---: |
| Mean episode length | 219.2 | 203.8 | 234.0 |
| Diamond | 0.0% | 0.0% | 0.0% |
| Death without diamond | 66.7% | 90.0% | 100.0% |
| 300-step cap without diamond | 33.3% | 10.0% | 0.0% |
| collect wood | 100.0% | 100.0% | 100.0% |
| place table | 100.0% | 100.0% | 100.0% |
| eat cow | 77.8% | 90.0% | 100.0% |
| collect sapling | 0.0% | 30.0% | 0.0% |
| collect drink | 55.6% | 90.0% | 100.0% |
| make wood pickaxe | 100.0% | 100.0% | 100.0% |
| make wood sword | 77.8% | 90.0% | 100.0% |
| place plant | 0.0% | 20.0% | 0.0% |
| defeat zombie | 66.7% | 60.0% | 100.0% |
| collect stone | 100.0% | 100.0% | 100.0% |
| place stone | 33.3% | 10.0% | 100.0% |
| eat plant | 0.0% | 0.0% | 0.0% |
| defeat skeleton | 11.1% | 10.0% | 0.0% |
| make stone pickaxe | 88.9% | 90.0% | 100.0% |
| make stone sword | 66.7% | 30.0% | 100.0% |
| wake up | 11.1% | 10.0% | 0.0% |
| place furnace | 88.9% | 80.0% | 100.0% |
| collect coal | 88.9% | 70.0% | 100.0% |
| collect iron | 55.6% | 50.0% | 100.0% |
| collect diamond | 0.0% | 0.0% | 0.0% |
| make iron pickaxe | 33.3% | 10.0% | 0.0% |
| make iron sword | 0.0% | 0.0% | 100.0% |
| Requests with usage | 2607 | 2449 | 1461 |
| prompt tokens | 6,740,502 | 6,061,267 | 3,241,257 |
| completion tokens | 94,294 | 89,702 | 46,081 |
| total tokens | 6,834,796 | 6,150,969 | 3,287,338 |
| prompt cache hit tokens | 5,083,392 | 4,660,352 | 2,502,912 |
| prompt cache miss tokens | 1,657,110 | 1,400,915 | 738,345 |
| Estimated cost | $0.640786 | $0.555879 | $0.291818 |
