package bench

import (
	"encoding/csv"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
)

const Resamples = 1000

type series struct {
	exp, variant, base, lambda, scale, limit, corr string
	vals                                           map[string]map[int]float64 // metric -> query id -> value
}

func (s *series) key() string {
	return fmt.Sprint(s.exp, "|", s.variant, "|", s.base, "|", s.lambda, "|", s.scale, "|", s.limit, "|", s.corr)
}

// baselineKey names the series a row is compared against: the same series at lambda 0.
// Filter variants have no lambda and compare to the boost at lambda 0; E6 compares to its own baseline variant.
func (s *series) baselineKey() string {
	b := *s
	switch {
	case s.exp == "e6":
		b.variant, b.lambda = "baseline", "0"
	case s.lambda == "":
		b.variant, b.lambda = "boost", "0"
	default:
		b.lambda = "0"
	}
	if b.key() == s.key() {
		return ""
	}
	return b.key()
}

// bootstrap returns the mean and its 2.5th and 97.5th percentile over resamples of the query ids.
func bootstrap(ids []int, val func(int) float64, r *rand.Rand) (mean, lo, hi float64) {
	n := len(ids)
	for _, id := range ids {
		mean += val(id)
	}
	mean /= float64(n)
	means := make([]float64, Resamples)
	for i := range means {
		// One resample: draw n queries at random with replacement and average their values.
		var sum float64
		for range n {
			sum += val(ids[r.IntN(n)])
		}
		means[i] = sum / float64(n)
	}
	slices.Sort(means)
	return mean, means[int(0.025*Resamples)], means[int(0.975*Resamples)-1]
}

// Intervals writes intervals.csv: per series and metric, the mean and the paired delta against its baseline, both with
// 95% bootstrap intervals over queries.
func (e *Env) Intervals() error {
	f, err := os.Open(filepath.Join(e.OutDir, "runs.csv"))
	if err != nil {
		return err
	}
	cr := csv.NewReader(f)
	cr.FieldsPerRecord = -1 // E1 and E2 rows predate the correlation column
	recs, err := cr.ReadAll()
	f.Close()
	if err != nil {
		return err
	}
	metrics := []struct {
		name string
		col  int
	}{{"ndcg10", 7}, {"match_rate10", 8}, {"head_share10", 9}}

	// Step 1: group the per-query rows into series, one per (experiment, variant, base, lambda, scale, limit, correlation).
	// Each series keeps its scores as metric -> query id -> value.
	all := map[string]*series{}
	for _, rec := range recs[1:] {
		s := &series{exp: rec[0], variant: rec[1], base: rec[2], lambda: rec[3], scale: rec[4], limit: rec[5]}
		if len(rec) > 11 {
			s.corr = rec[11]
		}
		if all[s.key()] == nil {
			s.vals = map[string]map[int]float64{}
			all[s.key()] = s
		}
		s = all[s.key()]
		qid, _ := strconv.Atoi(rec[6])
		for _, m := range metrics {
			if rec[m.col] == "" {
				continue
			}
			v, err := strconv.ParseFloat(rec[m.col], 64)
			if err != nil {
				return err
			}
			if s.vals[m.name] == nil {
				s.vals[m.name] = map[int]float64{}
			}
			s.vals[m.name][qid] = v
		}
	}
	// Sorted keys fix the order of the random draws, so the same runs.csv always gives the same intervals.
	keys := make([]string, 0, len(all))
	for k := range all {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	out, err := os.Create(filepath.Join(e.OutDir, "intervals.csv"))
	if err != nil {
		return err
	}
	defer out.Close()
	w := csv.NewWriter(out)
	_ = w.Write([]string{"experiment", "variant", "base", "lambda", "scale_days", "limit", "correlation", "metric", "n_queries",
		"mean", "mean_lo", "mean_hi", "delta", "delta_lo", "delta_hi", "delta_n_queries"})
	g := func(v float64) string { return strconv.FormatFloat(v, 'f', 6, 64) }
	r := rand.New(rand.NewPCG(Seed, 7))
	// Step 2: for each series and metric, write one row with the mean and, when a baseline exists, the delta.
	for _, k := range keys {
		s := all[k]
		base := all[s.baselineKey()] // nil when the series is its own baseline
		for _, m := range metrics {
			vals := s.vals[m.name]
			if len(vals) == 0 {
				continue // the metric is not recorded for this experiment
			}
			ids := sortedIDs(vals)
			// Mean interval: resample the series' own queries and average their scores.
			mean, lo, hi := bootstrap(ids, func(id int) float64 { return vals[id] }, r)
			row := []string{s.exp, s.variant, s.base, s.lambda, s.scale, s.limit, s.corr, m.name, strconv.Itoa(len(ids)), g(mean), g(lo), g(hi), "", "", "", ""}
			if bv := baseValues(base, m.name); bv != nil {
				// Delta interval (paired): keep the queries scored in both series, then resample them with
				// val = variant score minus baseline score. A drawn query brings both scores, so queries that
				// are hard for both cancel out.
				var common []int
				for _, id := range ids {
					if _, ok := bv[id]; ok {
						common = append(common, id)
					}
				}
				d, dlo, dhi := bootstrap(common, func(id int) float64 { return vals[id] - bv[id] }, r)
				row[12], row[13], row[14], row[15] = g(d), g(dlo), g(dhi), strconv.Itoa(len(common))
			}
			_ = w.Write(row)
		}
	}
	w.Flush()
	return w.Error()
}

func baseValues(s *series, metric string) map[int]float64 {
	if s == nil {
		return nil
	}
	return s.vals[metric]
}

func sortedIDs(m map[int]float64) []int {
	ids := make([]int, 0, len(m))
	for id := range m {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	return ids
}
