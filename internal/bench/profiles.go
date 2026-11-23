package bench

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
)

// Profile is a synthetic shopper built from the query's Exact products.
// This is circular by design: the preference is plausible, so it should not hurt relevance.
type Profile struct {
	Brand    string // empty when no brand has >=2 Exact products
	Attr     string // empty when no attribute has >=2 Exact products
	HasPrice bool
	PriceLo  float64 // 20th percentile of Exact prices
	PriceHi  float64 // 80th percentile
}

func mostCommon(counts map[string]int) string {
	best, bestN := "", 1 // needs at least 2
	for k, n := range counts {
		// ties break alphabetically so the profile is deterministic
		if n > bestN || (n == bestN && best != "" && k < best) {
			best, bestN = k, n
		}
	}
	return best
}

// BuildProfiles builds one profile per query. With probability s.ProfileRho the profile comes
// from the query's Exact products. Otherwise it comes from a random sample of catalog
// products of the same size, which carries no information about relevance. The coin uses the
// same seeded draw at every strength, so the strengths are nested. Queries without Exact
// products get no profile at any strength.
func BuildProfiles(c *Catalog, s Strength) map[int]Profile {
	out := map[int]Profile{}
	for _, q := range c.Queries {
		var exact []uint64
		for pid, g := range c.Gains[q.ID] {
			if g == 2 && c.Products[pid] != nil {
				exact = append(exact, pid)
			}
		}
		sort.Slice(exact, func(i, j int) bool { return exact[i] < exact[j] })
		r := rand.New(rand.NewPCG(Seed, 1000+uint64(q.ID)))
		informed := r.Float64() < s.ProfileRho
		sample := exact
		if !informed {
			sample = make([]uint64, 0, len(exact))
			for _, i := range r.Perm(len(c.Order))[:len(exact)] {
				sample = append(sample, c.Order[i])
			}
		}
		out[q.ID] = profileOf(c, sample)
	}
	return out
}

// profileOf takes the favorite brand and attribute (needs >=2 products) and the 20th to 80th
// price percentile of a product set.
func profileOf(c *Catalog, ids []uint64) Profile {
	brands, attrs := map[string]int{}, map[string]int{}
	prices := make([]float64, 0, len(ids))
	for _, id := range ids {
		p := c.Products[id]
		prices = append(prices, p.Price)
		if p.Brand != "" {
			brands[p.Brand]++
		}
		for _, a := range p.Attrs {
			attrs[a]++
		}
	}
	pr := Profile{Brand: mostCommon(brands), Attr: mostCommon(attrs)}
	if len(prices) > 0 {
		sort.Float64s(prices)
		pr.HasPrice = true
		pr.PriceLo, pr.PriceHi = percentile(prices, 0.2), percentile(prices, 0.8)
	}
	return pr
}

// NDCG10 uses linear gains (Exact=2, Partial=1) and a log2(rank+1) discount.
// Unjudged products count as 0.
func NDCG10(ids []uint64, gains map[uint64]int) float64 {
	dcg := func(gs []int) float64 {
		s := 0.0
		for i, g := range gs {
			if i >= TopK {
				break
			}
			s += float64(g) / math.Log2(float64(i)+2)
		}
		return s
	}
	got := make([]int, len(ids))
	for i, id := range ids {
		got[i] = gains[id]
	}
	ideal := make([]int, 0, len(gains))
	for _, g := range gains {
		ideal = append(ideal, g)
	}
	sort.Sort(sort.Reverse(sort.IntSlice(ideal)))
	d := dcg(ideal)
	if d == 0 {
		return 0
	}
	return dcg(got) / d
}

// ProfileOut is one strength's profile for a query, as written to results/profiles.json.
type ProfileOut struct {
	PrefBrand    string   `json:"pref_brand"` // empty: skipped, no brand with >=2 products
	PrefAttr     string   `json:"pref_attr"`  // empty: skipped, no attribute with >=2 products
	PriceLo      *float64 `json:"price_lo"`   // null: query has no Exact products
	PriceHi      *float64 `json:"price_hi"`
	SkippedParts []string `json:"skipped_parts,omitempty"`
}

type ProfileRow struct {
	QueryID    int                   `json:"query_id"`
	Query      string                `json:"query"`
	ExactCount int                   `json:"exact_products"`
	Profiles   map[string]ProfileOut `json:"profiles"` // by strength name
}

// WriteProfiles saves the generated shopper profiles, for every strength, so they can be inspected and cited.
func (e *Env) WriteProfiles() error {
	rows := make([]ProfileRow, 0, len(e.Cat.Queries))
	for _, q := range e.Cat.Queries {
		r := ProfileRow{QueryID: q.ID, Query: q.Text, Profiles: map[string]ProfileOut{}}
		for _, g := range e.Cat.Gains[q.ID] {
			if g == 2 {
				r.ExactCount++
			}
		}
		for _, s := range Strengths {
			pr := e.Profs[s.Name][q.ID]
			o := ProfileOut{PrefBrand: pr.Brand, PrefAttr: pr.Attr}
			if pr.HasPrice {
				lo, hi := pr.PriceLo, pr.PriceHi
				o.PriceLo, o.PriceHi = &lo, &hi
			} else {
				o.SkippedParts = append(o.SkippedParts, "price")
			}
			if pr.Brand == "" {
				o.SkippedParts = append(o.SkippedParts, "brand")
			}
			if pr.Attr == "" {
				o.SkippedParts = append(o.SkippedParts, "attr")
			}
			r.Profiles[s.Name] = o
		}
		rows = append(rows, r)
	}
	b, err := json.MarshalIndent(rows, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(e.OutDir, "profiles.json"), b, 0o644)
}
