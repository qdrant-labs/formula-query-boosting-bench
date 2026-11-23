package bench

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// WriteReadme renders RESULTS_README.md from meta.json plus the fixed method notes.
func (e *Env) WriteReadme() error {
	m := e.Meta
	var b strings.Builder
	w := func(f string, a ...any) { fmt.Fprintf(&b, f+"\n", a...) }
	w("# Formula boosting bench: results\n")
	w("## Setup\n")
	w("- Qdrant version: %s (Qdrant Cloud)", m.QdrantVersion)
	w("- Dense model: `%s` (cloud inference, cosine, %d dims)", m.DenseModel, DenseDim)
	w("- Sparse model: `%s` (cloud inference, IDF modifier)", m.SparseModel)
	w("- RRF k: %d (set explicitly; Qdrant's default is 2, not 60)", m.RRFK)
	w("- S_D = %.6f, S_H = %.6f (mean of rank-1 minus rank-100 score over 480 queries)", m.SD, m.SH)
	w("- w_max = lambda_max * S_H = %.6f; E2 cap = 0.5 * w_max = %.6f", m.WMax, m.Cap)
	w("- Seed: %d (price, in_stock and created_at use separate PCG streams of this seed)", m.Seed)
	w("- Fixed \"now\": %s", m.Now)
	w("- Dataset: WANDS, commit `%s`, license: %s", m.DatasetCommit, m.DatasetLicense)
	w("- Brand: %s", m.Brand)
	w("- Candidate pool LIMIT: 100 unless E6 says otherwise; final limit 10")
	w("\n## Skipped queries\n")
	keys := make([]string, 0, len(m.Skips))
	for k := range m.Skips {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		w("- %s: %s", strings.ToUpper(k), m.Skips[k])
	}
	w("\n## Method notes\n")
	w("- nDCG@10 uses linear gains (Exact = 2, Partial = 1, Irrelevant = 0) and a log2(rank + 1) discount. The ideal ranking uses all labeled products of the query.")
	w("- **Unjudged results count as 0.** This biases against boosts that surface unlabeled items.")
	w("- **Planted correlation:** the data is a controlled simulation. Shopper profiles (E3, E4, E6) and creation dates (E5) are tied to the labels on purpose, at three strengths, so the direction of the effect is known and the effect size is our knob. Results show how the formula behaves under an assumed correlation. They do not measure how informative real preferences or real freshness are.")
	w("- Profile strength is the share of shoppers whose profile comes from their query's Exact products: none = 0 (every profile comes from a random catalog sample of the same size), weak = 0.5, strong = 1. The coin uses the same seeded draw at every strength, so the strengths are nested.")
	w("- Date strength sets how much newer relevant products tend to be. A product's age is 730 days times U^k, with U uniform. k depends on the best label the product has for any query. none: k = 1 for all (uniform). weak: k = 1.5 for Exact, 1.2 for Partial. strong: k = 3 for Exact, 1.5 for Partial. Products with other labels, or none, are always uniform. Mean ages in days: none 365 for all; weak 292, 332 and 365; strong 182, 292 and 365 (Exact, Partial, rest).")
	w("- The `correlation` column of the per-query CSV holds the strength for E3, E4, E5 and E6, and is empty otherwise.")
	w("- **Intervals:** `./bench intervals` reads `runs.csv` and writes `intervals.csv`. For every series (experiment, variant, base, lambda, fade scale, pool limit, correlation) and metric it gives the mean with a 95%% percentile bootstrap interval (%d resamples over queries, seed %d). It also gives the delta against lambda 0 with an interval from a paired bootstrap: the same resampled queries are used for the variant and its baseline. Filter variants have no lambda and compare with the boost at lambda 0. E6 compares with its own `baseline` variant. A change is clear when the delta interval excludes zero. The gap between two variants (raw vs scaled, capped vs uncapped, boost vs filter) is not tested.", Resamples, Seed)
	w("- Profile ties (most common brand or attribute) break alphabetically. A part needs at least 2 Exact products.")
	w("- `price`, `in_stock` and `created_at` are synthetic. Per-class price parameters are in `price_params.json`.")
	w("- `pop_norm` and `rating_norm` are 0 when WANDS has no reviews or rating, and formulas pass `defaults` for every payload key they read.")
	w("- `head_share10` and the E1/E2 match predicate use catalog quantiles: head = top 5%% of `pop_norm`, match = top 20%%.")
	w("\n## Deviations from the original spec\n")
	devs := []string{
		"`attrs` keeps only categorical keys: color, style, dsprimaryproductstyle, dssecondaryproductstyle, primarymaterial, framematerial, shape, dswoodtone, producttype. The other features are numeric dimensions or compliance flags.",
		"Query vectors (dense and sparse) are embedded once through cloud inference in a scratch collection, read back and cached in `query_vectors.json`. Requests send the cached sparse vector instead of `{\"text\": ...}`.",
		"Query text is embedded as-is, without the model's retrieval prompt prefix.",
		"`match_rate10` and `head_share10` divide by the number of products returned, not by 10. This only matters for hard filters that return fewer than 10.",
		"E6 runs three variants per LIMIT: `baseline` (no boost), `boost` (the spec'd formula with in-stock as a soft term) and `filter` (in-stock as a hard filter plus the profile boost), because the spec mentions a hard in-stock filter in E6.",
		"label.csv has 233,448 rows but 231,873 distinct (query, product) pairs; when a pair repeats, the last label wins. Only 379 of 480 queries have Exact products, so E3 excludes the other 101 (no price range).",
		"E7 (in-stock soft boost versus hard filter) is an addition to the spec, which listed it as optional E8. The spec's E7 (latency) was dropped.",
		"`created_at` deviates from the spec's uniform dates: it is correlated with the labels at three strengths (see Method notes), and E5 sweeps them. Shopper profiles (E3, E4, E6) are swept the same way. The first E5 run, with uniform dates, is kept in `archive/e5_uniform_dates.*`; the pre-sweep E3, E4 and E6 runs (strong profiles only) are kept in `archive/pre_sweep/`.",
		"Results are written per experiment (`e1.csv` ... `e7.csv`, with matching `.jsonl`); `merge` concatenates them into `runs.csv` and `runs.jsonl`, and `intervals` writes `intervals.csv`.",
	}
	for _, d := range m.Deviations {
		devs = append(devs, d)
	}
	for _, d := range devs {
		w("- %s", d)
	}
	return os.WriteFile(filepath.Join(e.OutDir, "RESULTS_README.md"), []byte(b.String()), 0o644)
}
