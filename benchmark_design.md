# Formula query boosting bench: design

Purpose: produce the numbers for a Qdrant guide, "Boosting marketplace search with formula queries". The guide teaches how to combine similarity with business signals (popularity, rating, stock, price, recency, shopper preference) using the Query API `formula`. This bench measures what each boost costs in relevance and what it buys.

This document describes the bench as it was built and run. It started as a spec; section 9 lists where the build differs from that first plan. Results and exact counts are in `results/RESULTS_README.md`.

Principles:
- Do not tune variants to look good. Record every result, including bad ones. The guide needs the failure modes (a boost that swamps relevance) as much as the wins.
- Fixed seed (42) and fixed "now" everywhere. Never the wall clock.

## 1. Dataset

**WANDS** (Wayfair ANnotation Dataset): https://github.com/wayfair/wands. MIT license, checked from the `LICENSE` file. The commit hash is recorded in `meta.json`.

- 42,994 products, 480 queries, labels `Exact`, `Partial`, `Irrelevant`.
- Files are TSV with no header usage by name, so columns are read by position: `product.csv` (id, name, class, category hierarchy, description, features, rating count, average rating, review count), `query.csv`, `label.csv`.
- `label.csv` has 233,448 rows but 231,873 distinct (query, product) pairs. When a pair repeats, the last label wins.
- Only 379 of 480 queries have at least one Exact product.
- Gains for nDCG: Exact = 2, Partial = 1, Irrelevant = 0.

## 2. Signals

| Payload field | Source | Definition |
|---|---|---|
| `pop_norm` | real | `ln(1 + review_count) / ln(1 + max_review_count)`, in [0, 1] |
| `rating_norm` | real | `average_rating / 5`, in [0, 1] |
| `brand` | real, parsed | From the features string. WANDS has no usable brand (1 of 42,994 products), so brand is indexed but never used. |
| `attrs` | real, parsed | `key:value` keyword strings from the features string, restricted to categorical keys (color, style, primary and secondary product style, primary material, frame material, shape, wood tone, product type). The other features are numeric dimensions or compliance flags. |
| `price` | synthetic | Log-normal per product class. Median and sigma per class are drawn once and saved in `price_params.json`. |
| `in_stock` | synthetic | Bernoulli(0.85), independent of everything else. |
| `created_at` | synthetic | Age in days before a fixed "now" (2026-01-01T00:00:00Z), within 730 days. Correlated with the labels (section 3). |

Each synthetic signal has its own PCG stream of seed 42, so changing one does not shift the others.

Missing real values (no reviews, no rating) are set to 0 in the payload, and every formula passes `defaults` for each payload key it reads. Silent zeros hide bugs.

**Payload indexes.** One on every field a formula or filter reads (`pop_norm`, `rating_norm`, `price`, `in_stock`, `created_at`, `brand`, `attrs`). Qdrant refuses a formula that reads a field without an index, so a test of "no index" is not possible. It returns an error instead of a slower answer.

## 3. Planted correlation

The synthetic signals are independent of relevance unless we tie them to it. Random signals would make every boost look useless. Perfectly informative signals would make every boost look free. Real data sits in between and the bench does not know where. So it plants a known correlation between a signal and the labels, at three strengths, and sweeps it:

| Strength | Shopper profiles (E3, E4, E6) | Dates (E5) |
|---|---|---|
| none | Every profile is built from a random catalog sample. | Dates are uniform. |
| weak | Half of the queries get a profile built from their Exact products. The rest get a random one. | Exact products are about 2 months newer than the rest on average. |
| strong | Every profile is built from the query's Exact products. | Exact products are about 6 months newer on average. |

The effect size is our knob and its direction is known. Results show how the formula behaves under an assumed correlation. They do not measure how informative real preferences or real freshness are.

**Shopper profiles.** One per query. `pref_attr` is the most common `attrs` value among a sample of products (ties alphabetical, needs at least 2 products). `price_lo` and `price_hi` are the 20th and 80th percentile of `price` in that sample. The sample is the query's Exact products when the profile is informed, and a random catalog sample of the same size when not. A seeded coin per query decides which, and it uses the same draw at every strength, so the strengths are nested. Queries without Exact products get no profile. The `pref_brand` part is always empty (no brand data). All profiles are saved in `profiles.json`.

**Dates.** A product's age is 730 days times U^k, with U uniform. k depends on the best label the product has for any query. none: k = 1 for all. weak: k = 1.5 for Exact, 1.2 for Partial. strong: k = 3 for Exact, 1.5 for Partial. Other products are always uniform. A smaller k means newer.

## 4. Collection and pipeline

- Qdrant Cloud, one version throughout (recorded in `meta.json`). `formula` needs 1.14 or later. `min` and `max` need 1.19.1 or later, and the bench checks this before every experiment.
- One collection, two named vectors, both from Cloud Inference:
  - `dense`: `mixedbread-ai/mxbai-embed-large-v1`, 1024 dims, cosine.
  - `sparse`: `prithivida/splade_pp_en_v1`, IDF modifier.
- Query text is embedded as is, without the model's retrieval prompt prefix.
- **Base D** (dense only): one `prefetch` on `dense`.
- **Base H** (hybrid): a nested prefetch of `dense` and `sparse`, fused with RRF. **Qdrant's RRF default k is 2, not 60.** The bench sets k = 2 explicitly and records it.
- Both bases produce a candidate pool of `LIMIT = 100` unless an experiment says otherwise. The final query is a `formula` over the pool with `limit = 10`.
- Queries: all 480, embedded once. Cloud Inference embeds only inside a write or query, so the queries go through a scratch collection, are read back, and are cached in `query_vectors.json`. Requests then send the cached vectors.

Shape of every request (Base H):

```json
{
  "prefetch": {
    "prefetch": [
      { "query": [ ...dense... ], "using": "dense", "limit": 100 },
      { "query": { "indices": [ ... ], "values": [ ... ] }, "using": "sparse", "limit": 100 }
    ],
    "query": { "rrf": { "k": 2 } },
    "limit": 100
  },
  "query": { "formula": { ... }, "defaults": { ... } },
  "limit": 10
}
```

`$` is required in score keys and `defaults` sits next to `formula`, or Qdrant ignores them silently.

## 5. Score scale constant

Raw weights are not comparable across bases. Base D (cosine) and Base H (RRF) have very different score ranges. For each base, measured once over the 480 queries by `./bench scale`:

`S_base = mean over queries of (score at rank 1 minus score at rank 100 of the base pool)`

`S_D` and `S_H` are saved in `meta.json`. Variants labeled **scaled** use weight `lambda * S_base`. Variants labeled **raw** use `lambda`. Lambda grid, everywhere: 0, 0.05, 0.1, 0.2, 0.5, 1, 2. Lambda 0 is the baseline.

## 6. Metrics and statistics

Per query and variant:
- `ndcg10`: nDCG@10 with the gains above and a log2(rank + 1) discount. The ideal ranking uses all labeled products of the query. **Unjudged results count as 0.** This biases against boosts that surface unlabeled items.
- `match_rate10`: share of the returned products that satisfy the experiment's match predicate. It is the business-side number.
- `head_share10` (E2): share of the returned products whose `pop_norm` is in the top 5% of the catalog.

Both shares divide by the number of products returned, not by 10. This only matters for hard filters that return fewer than 10.

Statistics (`./bench intervals`): per series and metric, the mean and the delta against lambda 0, each with a 95% percentile bootstrap interval (1,000 resamples over queries, seed 42). The delta is paired: the same resampled queries are used for the variant and its baseline. A change is clear when the delta interval excludes zero. The gap between two variants (raw vs scaled, capped vs uncapped, boost vs filter) is not tested.

The approximate search is not deterministic: identical runs differ by about 0.001 in nDCG, which is also the noise level of the lambda 0 baselines.

## 7. Experiments

Every experiment runs on Base H unless stated. One cobra subcommand each.

**E1. Scale.** Popularity boost, raw versus scaled, on D and on H.
- Formula: `sum[ "$score", mult[ w, "pop_norm" ] ]`, `w = lambda` (raw) or `lambda * S_base` (scaled).
- Match predicate: `pop_norm` in the top 20% of the catalog.
- Question: does scaling put the curves of the two bases on the same footing?

**E2. Cap.** Uncapped versus capped popularity, scaled.
- Capped: `sum[ "$score", { "min": [ cap, mult[ w, "pop_norm" ] ] } ]`, with `cap = 0.5 * w_max`, where `w_max = 2 * S_H` is the largest weight in the grid.
- Also measures `head_share10`.

**E3. Price.** Filter versus boost, with a planted-correlation sweep over profiles.
- Filter: `price between price_lo and price_hi`, inside both inner prefetches and the outer query.
- Boost (scaled): `sum[ "$score", mult[ w, { "key": "price", "range": { "gte": price_lo, "lte": price_hi } } ] ]`.
- Match predicate: price inside the shopper's range. Also records how many queries the filter left with fewer than 10 results.
- Only the 379 queries with Exact products have a price range.

**E4. Personalization.** Boost on the favorite attribute, scaled, swept over profile strengths.
- Formula: `sum[ "$score", mult[ w, { "key": "attrs", "match": { "any": [pref_attr] } } ] ]`. The brand term exists in the code and is skipped for every query, because no profile has a brand.
- Match predicate: attrs contain `pref_attr`.
- Queries without a favorite attribute are excluded, so the query set differs by strength.

**E5. Recency.** Scaled, swept over date strengths.
- Formula: `sum[ "$score", mult[ w, { "exp_decay": { "x": { "datetime_key": "created_at" }, "target": { "datetime": "<fixed now>" }, "scale": SCALE, "midpoint": 0.5 } } ] ]`.
- `SCALE` in seconds, from 30, 90, 180 and 365 days, crossed with the lambda grid.
- The bench rewrites `created_at` for each strength (payload only, `./bench dates`) and leaves the collection on `strong`.
- Match predicate: created in the last 90 days.

**E6. Candidate pool.** Lambda 0.2, scaled, swept over profile strengths.
- Sweep `LIMIT` over 50, 100, 200, 500, applied to both inner prefetches and the RRF prefetch.
- Three variants: `baseline` (no boost), `boost` (profile attribute term plus in-stock as a soft term) and `filter` (in-stock as a hard filter, plus the same profile term).
- Match predicate: in stock AND the favorite attribute matches.
- Purpose: show that boosting can only reorder what retrieval returns.

**E7. In-stock.** Soft boost versus hard filter.
- Boost: `sum[ "$score", mult[ w, <in_stock condition> ] ]`, scaled, over the lambda grid. Filter: `in_stock = true` in the prefetches and the outer query.
- Match predicate: in stock.

## 8. Output

Per-query CSV for each experiment (`results/e1.csv` ... `e7.csv`), one row per (variant, base, weight, query):

```
experiment,variant,base,lambda,scale_days,limit,query_id,ndcg10,match_rate10,head_share10,n_results,correlation
```

Columns that do not apply to an experiment are empty. `correlation` is set for E3 to E6. A matching `.jsonl` per experiment holds the same row plus the top-10 `ids`, so metrics can be recomputed if a definition changes. `./bench merge` concatenates them into `runs.csv` and `runs.jsonl`, and `./bench intervals` writes `intervals.csv`.

`results/RESULTS_README.md` (from `./bench readme`) holds: Qdrant version, model names, RRF k, `S_D`, `S_H`, the cap, seeds, dataset commit and license check, counts of skipped queries per experiment, and the deviations below.

## 9. Changes from the first plan

- **Brand dropped.** WANDS has no usable brand, so E4 is attrs-only.
- **Planted correlation instead of circular profiles and uniform dates.** The first plan built profiles from Exact products only and drew dates uniformly. That made E4 look free and E5 look useless by construction. It was replaced by the none, weak and strong sweep. The first uniform-date E5 run is kept in `results/archive/e5_uniform_dates.*`, and the earlier E3, E4 and E6 runs in `results/archive/pre_sweep/`.
- **Latency experiment dropped.** Qdrant requires an index for every field a formula reads, so the with and without indexes comparison could not run as designed. The experiment was removed.
- **In-stock experiment added** as E7, replacing latency, with a soft boost versus a hard filter.
- **E6** gained the `baseline` and `filter` variants, because the plan mentioned a hard in-stock filter there.
- **Cached query vectors** instead of sending query text, for reproducibility and a lower inference cost.
- **Bootstrap intervals** are computed by the bench (`intervals`) instead of by the reader, and the deltas are paired.
