# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuyun56/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuyun56/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Approach

An offline Python 3 program (standard library only) that ranks
undervisited Roblox games by breakout potential.

For each game it builds momentum features from the snapshot:

- growth of daily visits: `g3 = ln((mean(last 3 days) + 5) / (mean(first 3 days) + 5))`
- least-squares slope of `ln(v + 1)` over the active tail (from the first
  positive day onward), plus the same slope over just the last 5 active days
- favourites per visit, average session length, the share of the last
  3 days contributed by the final day, the fraction of up-days, and the
  log levels of recent daily visits
- percentile versions of favourites-per-visit, recent visit level,
  session length and slope, computed over the snapshot's eligible games
  only (visits < 25000)

Those 15 features (including interaction and squared terms) feed a
logistic model fitted offline on the kit's 12 practice snapshots with
known outcomes. Games with predicted probability `p >= 0.30` are picked,
ordered by `p` descending with ties broken by id ascending, at most 10.

The pick threshold is deliberate: grading gives partial DCG-style credit
per correct pick, an empty list scores full marks when nothing breaks
out, and every wrong pick dilutes the score — so the program only names
games it is confident about, and returning `{"ranked": []}` is a valid,
meaningful answer.

## Input / output contract

Input: one JSON snapshot on stdin:

```json
{"snapshot_date": "2026-10-01", "games": [{"id": "g123", "name": "...", "visits": 8400, "favorites": 610, "avg_session_min": 9.2, "days_since_release": 12, "daily_visits": [210, 260, 300]}]}
```

Output: exactly one JSON object on stdout:

```json
{"ranked": ["g123"]}
```

At most 10 ids, each the id of a game in the snapshot with
visits < 25000, best pick first. The program never crashes on odd input
(missing fields, empty `daily_visits`, malformed entries) — in the worst
case it prints `{"ranked": []}`. No network, no file reads, no
randomness, no clock.

## How to run

```sh
python3 main.py < snapshot.json
```

Requires Python 3, standard library only.

## Practice results

Measured locally against the kit's practice snapshots and reference
outcomes, scored with the real grading rule (DCG-style gain over picks,
empty picks score 1.0 iff there are no breakouts; pass bar 0.4):

| Case | Score | Result |
|------|-------|--------|
| ex1  | 1.00  | outputs exactly `["g114"]` |
| p01  | 0.00  | below the bar |
| p02  | 0.61  | pass |
| p03  | 0.77  | pass |
| p04  | 0.55  | pass |
| p05  | 0.75  | pass |
| p06  | 0.45  | pass |
| p07  | 0.73  | pass |
| p08  | 0.93  | pass |
| p09  | 0.76  | pass |
| p10  | 1.00  | pass (correctly empty — no breakouts) |
| p11  | 0.00  | below the bar |
| p12  | 0.00  | below the bar |

9 of the 12 practice snapshots pass the 0.4 bar, plus the worked
example ex1 at full marks. Edge cases verified: empty games list, all
games at visits >= 25000, a game with a single day of `daily_visits`,
an empty `daily_visits`, and malformed entries all return
`{"ranked": []}` without crashing. A synthetic snapshot with 5,000
games ranks in about 1.4 s end to end (well under the 2 s cap);
practice-size snapshots take about 0.2–0.4 s.

## License

MIT — see `LICENSE`.
