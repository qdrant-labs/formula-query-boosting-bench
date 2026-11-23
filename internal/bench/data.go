package bench

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

type Product struct {
	ID          uint64
	Name        string
	Class       string
	Description string
	Brand       string
	Attrs       []string
	PopNorm     float64
	RatingNorm  float64
	Price       float64
	InStock     bool
	CreatedAt   time.Time
}

type Query struct {
	ID   int
	Text string
}

type PriceParam struct {
	Median float64 `json:"median"`
	Sigma  float64 `json:"sigma"`
}

type Catalog struct {
	Products    map[uint64]*Product
	Order       []uint64 // ascending product id
	Queries     []Query
	Gains       map[int]map[uint64]int // query -> product -> gain (Exact=2, Partial=1, Irrelevant=0)
	PriceParams map[string]PriceParam
	Pop80       float64 // pop_norm at the 80th percentile of the catalog (top 20% = >=)
	Pop95       float64
	Best        map[uint64]int // best gain per product over all queries; absent when unlabeled
	Now         time.Time
}

// attrKeys are the categorical WANDS feature keys kept in `attrs`. The rest of the
// features are numeric dimensions or compliance flags that make useless preferences.
var attrKeys = map[string]bool{
	"color": true, "style": true, "dsprimaryproductstyle": true, "dssecondaryproductstyle": true,
	"primarymaterial": true, "framematerial": true, "shape": true, "dswoodtone": true, "producttype": true,
}

func readTSV(path string) ([][]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.Comma = '\t'
	r.LazyQuotes = true
	r.FieldsPerRecord = -1
	var rows [][]string
	for {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		rows = append(rows, rec)
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("%s is empty", path)
	}
	return rows[1:], nil // drop header
}

func LoadCatalog(dataDir string) (*Catalog, error) {
	dir := filepath.Join(dataDir, "wands", "dataset")
	c := &Catalog{Products: map[uint64]*Product{}, Gains: map[int]map[uint64]int{}, PriceParams: map[string]PriceParam{}}
	c.Now, _ = time.Parse(time.RFC3339, NowStr)

	prows, err := readTSV(filepath.Join(dir, "product.csv"))
	if err != nil {
		return nil, err
	}
	// Columns: id, name, class, category hierarchy, description, features, rating_count, average_rating, review_count
	var maxReviews float64
	reviews := map[uint64]float64{}
	for _, r := range prows {
		if len(r) < 9 {
			return nil, fmt.Errorf("product row has %d columns, want 9", len(r))
		}
		id, _ := strconv.ParseUint(r[0], 10, 64)
		p := &Product{ID: id, Name: r[1], Class: r[2], Description: r[4]}
		p.Brand, p.Attrs = parseFeatures(r[5])
		rc, _ := strconv.ParseFloat(r[8], 64) // empty -> 0
		ar, _ := strconv.ParseFloat(r[7], 64)
		reviews[id] = rc
		maxReviews = math.Max(maxReviews, rc)
		p.RatingNorm = ar / 5
		c.Products[id] = p
		c.Order = append(c.Order, id)
	}
	sort.Slice(c.Order, func(i, j int) bool { return c.Order[i] < c.Order[j] })
	pops := make([]float64, 0, len(c.Order))
	for _, id := range c.Order {
		p := c.Products[id]
		p.PopNorm = math.Log1p(reviews[id]) / math.Log1p(maxReviews)
		pops = append(pops, p.PopNorm)
	}
	sort.Float64s(pops)
	c.Pop80, c.Pop95 = percentile(pops, 0.80), percentile(pops, 0.95)

	qrows, err := readTSV(filepath.Join(dir, "query.csv"))
	if err != nil {
		return nil, err
	}
	for _, r := range qrows {
		id, _ := strconv.Atoi(r[0])
		c.Queries = append(c.Queries, Query{ID: id, Text: r[1]})
	}
	lrows, err := readTSV(filepath.Join(dir, "label.csv"))
	if err != nil {
		return nil, err
	}
	gain := map[string]int{"Exact": 2, "Partial": 1, "Irrelevant": 0}
	for _, r := range lrows {
		qid, _ := strconv.Atoi(r[1])
		pid, _ := strconv.ParseUint(r[2], 10, 64)
		g, ok := gain[strings.TrimSpace(r[3])]
		if !ok {
			return nil, fmt.Errorf("unknown label %q", r[3])
		}
		if c.Gains[qid] == nil {
			c.Gains[qid] = map[uint64]int{}
		}
		c.Gains[qid][pid] = g
	}
	// created_at depends on the labels, so synthesize runs after they are loaded.
	c.synthesize()
	c.AssignCreatedAt(StrongStrength())
	return c, nil
}

// parseFeatures reads "key : value|key:value" pairs. Keys carry stray spaces in WANDS.
func parseFeatures(s string) (brand string, attrs []string) {
	seen := map[string]bool{}
	for _, kv := range strings.Split(s, "|") {
		k, v, ok := strings.Cut(kv, ":")
		if !ok {
			continue
		}
		k, v = strings.ToLower(strings.TrimSpace(k)), strings.ToLower(strings.TrimSpace(v))
		if v == "" {
			continue
		}
		switch {
		case k == "brand":
			brand = v
		case attrKeys[k]:
			a := k + ":" + v
			if !seen[a] {
				seen[a] = true
				attrs = append(attrs, a)
			}
		}
	}
	return
}

// Strength is how strongly the synthetic signals are tied to the labels. We plant a known
// correlation on purpose: the data is a controlled simulation, so the effect size is our knob.
type Strength struct {
	Name string
	// ProfileRho is the share of shoppers whose profile is built from their query's Exact
	// products. The other shoppers get a profile built from a random catalog sample of the
	// same size, so their preference says nothing about relevance.
	ProfileRho float64
	// DateSkew maps the best label a product has (2 Exact, 1 Partial) to an exponent k.
	// Age is 730 days * U^k with U uniform in [0, 1), so k > 1 pulls it toward "recent".
	// Products with any other label, or none, are uniform (k = 1).
	DateSkew map[int]float64
}

var Strengths = []Strength{
	{Name: "none", ProfileRho: 0, DateSkew: map[int]float64{}},
	{Name: "weak", ProfileRho: 0.5, DateSkew: map[int]float64{2: 1.5, 1: 1.2}},
	{Name: "strong", ProfileRho: 1, DateSkew: map[int]float64{2: 3, 1: 1.5}},
}

// StrongStrength is what the collection holds after `index` or a plain `dates` run.
func StrongStrength() Strength { return Strengths[len(Strengths)-1] }

func StrengthByName(n string) (Strength, error) {
	for _, s := range Strengths {
		if s.Name == n {
			return s, nil
		}
	}
	return Strength{}, fmt.Errorf("unknown strength %q (none, weak or strong)", n)
}

// synthesize fills price, in_stock and created_at. Each signal has its own seeded stream,
// so changing one does not shift the others.
func (c *Catalog) synthesize() {
	// Price: log-normal per product class. Median and sigma are drawn once per class and recorded.
	classes := map[string]bool{}
	for _, p := range c.Products {
		classes[p.Class] = true
	}
	names := make([]string, 0, len(classes))
	for k := range classes {
		names = append(names, k)
	}
	sort.Strings(names)
	rp := rand.New(rand.NewPCG(Seed, 1))
	for _, n := range names {
		median := math.Exp(math.Log(30) + rp.Float64()*(math.Log(600)-math.Log(30))) // 30..600, log-uniform
		c.PriceParams[n] = PriceParam{Median: median, Sigma: 0.3 + 0.4*rp.Float64()} // sigma 0.3..0.7
	}
	rPrice := rand.New(rand.NewPCG(Seed, 2))
	rStock := rand.New(rand.NewPCG(Seed, 3))
	c.Best = map[uint64]int{} // best gain per product over all queries
	for _, gains := range c.Gains {
		for pid, g := range gains {
			if cur, ok := c.Best[pid]; !ok || g > cur {
				c.Best[pid] = g
			}
		}
	}
	for _, id := range c.Order {
		p := c.Products[id]
		pp := c.PriceParams[p.Class]
		p.Price = math.Round(math.Exp(math.Log(pp.Median)+pp.Sigma*rPrice.NormFloat64())*100) / 100
		p.InStock = rStock.Float64() < 0.85
	}
}

// AssignCreatedAt draws every product's creation date for the given strength. The uniform
// draws come from the same seeded stream for every strength, so the strengths are nested:
// a product that is recent under "weak" is at least as recent under "strong".
func (c *Catalog) AssignCreatedAt(s Strength) {
	r := rand.New(rand.NewPCG(Seed, 4))
	for _, id := range c.Order {
		k, ok := s.DateSkew[c.Best[id]]
		if !ok {
			k = 1
		}
		age := math.Pow(r.Float64(), k) * 730 * 24 * float64(time.Hour)
		c.Products[id].CreatedAt = c.Now.Add(-time.Duration(age))
	}
}

// percentile uses linear interpolation on a sorted slice.
func percentile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	pos := q * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	return sorted[lo] + (sorted[hi]-sorted[lo])*(pos-float64(lo))
}
