package bench

import (
	"context"
	"fmt"
	"time"

	"github.com/qdrant/go-client/qdrant"
)

// MeasureScale computes S_base = mean over queries of (score at rank 1 - score at rank 100).
func (e *Env) MeasureScale(ctx context.Context) error {
	if err := e.CheckVersion(ctx); err != nil {
		return err
	}
	var sums [2]float64
	for b, hybrid := range []bool{false, true} {
		diffs := make([]float64, len(e.Cat.Queries))
		err := e.parallel(ctx, len(e.Cat.Queries), func(i int) error {
			res, err := e.QueryRetry(ctx, e.PoolRequest(e.Vecs[e.Cat.Queries[i].ID], hybrid))
			if err != nil {
				return err
			}
			if len(res) < BaseLimit {
				return fmt.Errorf("query %d: pool has %d results, want %d", e.Cat.Queries[i].ID, len(res), BaseLimit)
			}
			diffs[i] = float64(res[0].Score - res[BaseLimit-1].Score)
			return nil
		})
		if err != nil {
			return err
		}
		for _, d := range diffs {
			sums[b] += d
		}
		sums[b] /= float64(len(diffs))
	}
	fmt.Printf("S_D = %.6f\nS_H = %.6f\n", sums[0], sums[1])
	return e.UpdateMeta(func(m *Meta) {
		m.SD, m.SH = sums[0], sums[1]
		// Largest scaled weight in the grid is lambda_max * S_H; the E2 cap is half of it.
		m.WMax = Lambdas[len(Lambdas)-1] * sums[1]
		m.Cap = 0.5 * m.WMax
	})
}

func (e *Env) s(hybrid bool) float64 {
	if hybrid {
		return e.Meta.SH
	}
	return e.Meta.SD
}

// vecFor panics-free lookup; Load guarantees every query has vectors.
func (e *Env) job(exp, variant string, hybrid bool, qid int, req *qdrant.QueryPoints, match func(*Product) bool) Job {
	return Job{Experiment: exp, Variant: variant, Base: baseName(hybrid), QueryID: qid, Req: req, Match: match}
}

func (e *Env) E1(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	match := func(p *Product) bool { return p.PopNorm >= e.Cat.Pop80 }
	var jobs []Job
	for _, hybrid := range []bool{false, true} {
		for _, variant := range []string{"raw", "scaled"} {
			for _, l := range Lambdas {
				w := l
				if variant == "scaled" {
					w = l * e.s(hybrid)
				}
				for _, q := range e.Cat.Queries {
					req := e.Request(e.Vecs[q.ID], BaseSpec{Hybrid: hybrid, Limit: BaseLimit}, formula(popDefaults(), popBoost(w)), nil)
					j := e.job("e1", variant, hybrid, q.ID, req, match)
					j.Lambda = f64(l)
					jobs = append(jobs, j)
				}
			}
		}
	}
	_, err := e.Run(ctx, "e1", jobs)
	return err
}

func (e *Env) E2(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	match := func(p *Product) bool { return p.PopNorm >= e.Cat.Pop80 }
	var jobs []Job
	for _, variant := range []string{"uncapped", "capped"} {
		for _, l := range Lambdas {
			w := l * e.Meta.SH
			for _, q := range e.Cat.Queries {
				boost := popBoost(w)
				if variant == "capped" {
					boost = capAt(e.Meta.Cap, boost)
				}
				req := e.Request(e.Vecs[q.ID], BaseSpec{Hybrid: true, Limit: BaseLimit}, formula(popDefaults(), boost), nil)
				j := e.job("e2", variant, true, q.ID, req, match)
				j.Lambda, j.Head = f64(l), true
				jobs = append(jobs, j)
			}
		}
	}
	fmt.Printf("cap = %.6f (0.5 * w_max, w_max = %.6f)\n", e.Meta.Cap, e.Meta.WMax)
	_, err := e.Run(ctx, "e2", jobs)
	return err
}

func (e *Env) E3(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	var jobs []Job
	for _, st := range Strengths {
		for _, q := range e.Cat.Queries {
			pr := e.Profs[st.Name][q.ID]
			if !pr.HasPrice {
				continue
			}
			inRange := func(p *Product) bool { return p.Price >= pr.PriceLo && p.Price <= pr.PriceHi }
			pf := priceFilter(pr.PriceLo, pr.PriceHi)
			// Filter goes inside both inner prefetches and the outer query.
			req := e.Request(e.Vecs[q.ID], BaseSpec{Hybrid: true, Limit: BaseLimit, Filter: pf}, formula(nil), pf)
			j := e.job("e3", "filter", true, q.ID, req, inRange)
			j.Correlation = st.Name
			jobs = append(jobs, j)
			for _, l := range Lambdas {
				f := formula(nil, mult(cst(l*e.Meta.SH), cond(priceRange(pr.PriceLo, pr.PriceHi))))
				j := e.job("e3", "boost", true, q.ID, e.Request(e.Vecs[q.ID], BaseSpec{Hybrid: true, Limit: BaseLimit}, f, nil), inRange)
				j.Lambda, j.Correlation = f64(l), st.Name
				jobs = append(jobs, j)
			}
		}
	}
	rows, err := e.Run(ctx, "e3", jobs)
	if err != nil {
		return err
	}
	short := ShortCounts(rows)
	return e.UpdateMeta(func(m *Meta) {
		for _, st := range Strengths {
			// Queries without Exact products have no price range at any strength.
			n := 0
			for _, q := range e.Cat.Queries {
				if !e.Profs[st.Name][q.ID].HasPrice {
					n++
				}
			}
			msg := fmt.Sprintf("%d queries without Exact products (no price range); the filter variant returned fewer than 10 results for %d queries", n, short[st.Name+"/filter"])
			fmt.Printf("E3/%s: %s\n", st.Name, msg)
			m.Skips["e3/"+st.Name] = msg
		}
		delete(m.Skips, "e3")
	})
}

// profileMatch is the E4/E6 predicate: brand equals pref_brand OR attrs contain pref_attr.
func profileMatch(pr Profile) func(*Product) bool {
	return func(p *Product) bool {
		if pr.Brand != "" && p.Brand == pr.Brand {
			return true
		}
		if pr.Attr != "" {
			for _, a := range p.Attrs {
				if a == pr.Attr {
					return true
				}
			}
		}
		return false
	}
}

// profileQueries returns queries with at least one profile part and the skip counts.
func (e *Env) profileQueries(st Strength) (qs []Query, noBrand, noAttr, neither int) {
	for _, q := range e.Cat.Queries {
		pr := e.Profs[st.Name][q.ID]
		if pr.Brand == "" {
			noBrand++
		}
		if pr.Attr == "" {
			noAttr++
		}
		if pr.Brand == "" && pr.Attr == "" {
			neither++
			continue
		}
		qs = append(qs, q)
	}
	return
}

func (e *Env) recordProfileSkips(key string, st Strength, noBrand, noAttr, neither int) error {
	msg := fmt.Sprintf("no brand part: %d, no attr part: %d, neither (query excluded): %d, of %d queries", noBrand, noAttr, neither, len(e.Cat.Queries))
	fmt.Printf("%s/%s: %s\n", key, st.Name, msg)
	return e.UpdateMeta(func(m *Meta) { m.Skips[key+"/"+st.Name] = msg; delete(m.Skips, key) })
}

func (e *Env) E4(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	var jobs []Job
	for _, st := range Strengths {
		qs, nb, na, nn := e.profileQueries(st)
		if err := e.recordProfileSkips("e4", st, nb, na, nn); err != nil {
			return err
		}
		for _, l := range Lambdas {
			for _, q := range qs {
				pr := e.Profs[st.Name][q.ID]
				f := formula(nil, profileTerms(l*e.Meta.SH, pr)...)
				j := e.job("e4", "profile", true, q.ID, e.Request(e.Vecs[q.ID], BaseSpec{Hybrid: true, Limit: BaseLimit}, f, nil), profileMatch(pr))
				j.Lambda, j.Correlation = f64(l), st.Name
				jobs = append(jobs, j)
			}
		}
	}
	_, err := e.Run(ctx, "e4", jobs)
	return err
}

// E5 sweeps the date correlation strength. The created_at payload in the collection is
// rewritten for each strength, and the collection is left on the last one (strong).
func (e *Env) E5(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	cutoff := e.Cat.Now.Add(-90 * 24 * time.Hour)
	match := func(p *Product) bool { return p.CreatedAt.After(cutoff) }
	// The synthetic dates start 730 days before "now", so that is the fallback for a missing created_at.
	defaults := map[string]any{"created_at": e.Cat.Now.Add(-730 * 24 * time.Hour).Format(time.RFC3339)}
	var all []Row
	for _, st := range Strengths {
		e.Cat.AssignCreatedAt(st)
		if err := e.RefreshCreatedAt(ctx); err != nil {
			return err
		}
		var jobs []Job
		for _, d := range RecencyDays {
			for _, l := range Lambdas {
				for _, q := range e.Cat.Queries {
					f := formula(defaults, recencyBoost(l*e.Meta.SH, d))
					j := e.job("e5", "recency", true, q.ID, e.Request(e.Vecs[q.ID], BaseSpec{Hybrid: true, Limit: BaseLimit}, f, nil), match)
					j.Lambda, j.ScaleDays, j.Correlation = f64(l), intp(d), st.Name
					jobs = append(jobs, j)
				}
			}
		}
		rows, err := e.Execute(ctx, "e5/"+st.Name, jobs)
		if err != nil {
			return err
		}
		all = append(all, rows...)
	}
	return e.write("e5", all)
}

func (e *Env) E6(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	const lambda = 0.2
	w := lambda * e.Meta.SH
	var jobs []Job
	for _, st := range Strengths {
		qs, nb, na, nn := e.profileQueries(st)
		if err := e.recordProfileSkips("e6", st, nb, na, nn); err != nil {
			return err
		}
		for _, lim := range PoolLimits {
			for _, q := range qs {
				pr := e.Profs[st.Name][q.ID]
				pm := profileMatch(pr)
				match := func(p *Product) bool { return p.InStock && pm(p) }
				vec := e.Vecs[q.ID]
				add := func(variant string, l float64, b BaseSpec, f *qdrant.Formula, outer *qdrant.Filter) {
					j := e.job("e6", variant, true, q.ID, e.Request(vec, b, f, outer), match)
					j.Lambda, j.Limit, j.Correlation = f64(l), intp(lim), st.Name
					jobs = append(jobs, j)
				}
				b := BaseSpec{Hybrid: true, Limit: lim}
				add("baseline", 0, b, formula(nil), nil)
				// Soft boost: in-stock is one more term in the formula.
				boost := append(profileTerms(w, pr), mult(cst(w), cond(qdrant.NewMatchBool("in_stock", true))))
				add("boost", lambda, b, formula(nil, boost...), nil)
				// Hard filter on stock, with the same profile boost.
				bf := BaseSpec{Hybrid: true, Limit: lim, Filter: inStockFilter()}
				add("filter", lambda, bf, formula(nil, profileTerms(w, pr)...), inStockFilter())
			}
		}
	}
	_, err := e.Run(ctx, "e6", jobs)
	return err
}

// E7 compares in-stock as a soft boost versus a hard filter.
func (e *Env) E7(ctx context.Context) error {
	if err := e.RequireScale(); err != nil {
		return err
	}
	match := func(p *Product) bool { return p.InStock }
	var jobs []Job
	for _, q := range e.Cat.Queries {
		vec := e.Vecs[q.ID]
		sf := inStockFilter()
		jobs = append(jobs, e.job("e7", "filter", true, q.ID,
			e.Request(vec, BaseSpec{Hybrid: true, Limit: BaseLimit, Filter: sf}, formula(nil), sf), match))
		for _, l := range Lambdas {
			f := formula(nil, mult(cst(l*e.Meta.SH), cond(qdrant.NewMatchBool("in_stock", true))))
			j := e.job("e7", "boost", true, q.ID, e.Request(vec, BaseSpec{Hybrid: true, Limit: BaseLimit}, f, nil), match)
			j.Lambda = f64(l)
			jobs = append(jobs, j)
		}
	}
	rows, err := e.Run(ctx, "e7", jobs)
	if err != nil {
		return err
	}
	short := ShortCounts(rows)["/filter"]
	return e.UpdateMeta(func(m *Meta) {
		m.Skips["e7"] = fmt.Sprintf("the in-stock filter returned fewer than 10 results for %d queries", short)
	})
}
