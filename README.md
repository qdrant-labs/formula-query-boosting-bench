# Formula query boosting bench

A Go CLI that measures what formula-query boosts cost in relevance and what they buy in business signals, on the [WANDS](https://github.com/wayfair/wands) product search dataset. It runs against Qdrant Cloud and produces the numbers for the guide "Boosting marketplace search with formula queries".

The full design is in [`benchmark_design.md`](benchmark_design.md).

## What it tests

| Command | Question |
|---|---|
| `e1` | Does scaling the boost weight by the base score range make boosts comparable across a dense and a hybrid base? |
| `e2` | Does capping a popularity boost limit the damage from a large weight? |
| `e3` | Price: soft boost or hard filter? |
| `e4` | Does a personalization boost (favorite attribute) help? |
| `e5` | Does a recency boost help, and how fast should it fade? |
| `e6` | Does the candidate pool size change the result? |
| `e7` | In-stock: soft boost or hard filter? |

Every boost is swept over a weight grid (lambda: 0, 0.05, 0.1, 0.2, 0.5, 1, 2). Lambda 0 is the baseline. Relevance is nDCG@10 and each experiment adds a business metric (match rate).

WANDS has no price, stock or date, so the bench generates them with seed 42. E3 to E6 tie these signals to the relevance labels on purpose, at three strengths (`none`, `weak`, `strong`), so the results show how a boost behaves when the signal is, or is not, informative.

## Requirements

- Go (version in `go.mod`).
- A Qdrant Cloud cluster, version 1.19.1 or later, with Cloud Inference enabled for `mixedbread-ai/mxbai-embed-large-v1` and `prithivida/splade_pp_en_v1`.
- `git`, to clone WANDS.

## Setup

Set the cluster details in the environment. The CLI does not read `.env` itself.

```bash
export QDRANT_URL=https://<cluster-host>:6333   # or QDRANT_HOST=<cluster-host>
export QDRANT_API_KEY=<key>
go build -o bench .
```

`--host`, `--api-key`, `--port` (default 6334, gRPC), `--collection`, `--workers` (default 8) and `--out-dir` override the defaults. Run `./bench --help` for all flags.

## Run order

```bash
./bench fetch       # clone WANDS, record commit and license
./bench index       # create collection and payload indexes, upload products, cache query vectors
./bench scale       # measure S_D and S_H, derive the E2 cap
./bench e1          # ... through e7, one at a time
./bench merge       # runs.csv and runs.jsonl
./bench intervals   # intervals.csv
./bench readme      # results/RESULTS_README.md
```

`index` makes inference calls for every product, so it takes the longest. The experiments only send queries.

Payload indexes are required: Qdrant rejects a formula that reads a field without one.

## Other commands

| Command | What it does |
|---|---|
| `profiles` | Writes the generated shopper profiles to `results/profiles.json`. No Qdrant calls. |
| `dates --strength none\|weak\|strong` | Rewrites `created_at` on every product (payload only). E5 leaves the collection on `strong`. |
| `merge` | Concatenates the per-experiment files into `runs.csv` and `runs.jsonl`. |
| `intervals` | Mean and paired delta against lambda 0 per series, with 95% bootstrap intervals (1,000 resamples over queries, seed 42). |
| `readme` | Writes `results/RESULTS_README.md` from the recorded metadata. |

## Output

Everything goes to `results/`:

| File | Content |
|---|---|
| `e1.csv` ... `e7.csv` | One row per query and variant: `ndcg10`, `match_rate10`, `head_share10`, `n_results`, `correlation`. |
| `e1.jsonl` ... `e7.jsonl` | The same rows plus the returned product ids. |
| `runs.csv`, `runs.jsonl` | All experiments merged. |
| `intervals.csv` | Means and deltas with 95% intervals. |
| `meta.json` | Qdrant version, models, RRF k, S_D, S_H, cap, dataset commit, skip counts. |
| `profiles.json` | The shopper profiles at every strength. |
| `price_params.json` | Per-class price parameters. |
| `query_vectors.json` | Cached query embeddings. |
| `RESULTS_README.md` | Setup, method notes and deviations from the original spec. |

A run overwrites that experiment's files. The runs are not fully deterministic: the approximate search varies by about 0.001 in nDCG between identical runs.

## Layout

```
main.go                      entry point
cmd/root.go                  cobra commands and flags
internal/bench/
  config.go                  constants, options, version check
  data.go                    WANDS loading, synthetic signals, correlation strengths
  profiles.go                shopper profiles, nDCG
  qbuild.go                  query and formula builders
  run.go                     worker pool, scoring, CSV and JSONL output
  index.go                   collection, payload indexes, upload, query embedding
  experiments.go             E1 to E7
  intervals.go               bootstrap intervals
  readme.go                  RESULTS_README.md
```

Each experiment is one cobra subcommand and builds its requests with the helpers in `qbuild.go`. Requests run on a worker pool in `run.go`.
