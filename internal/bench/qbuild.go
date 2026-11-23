package bench

import (
	"github.com/qdrant/go-client/qdrant"
)

// QueryVec is the cached embedding of one query text.
type QueryVec struct {
	Dense     []float32 `json:"dense"`
	SparseIdx []uint32  `json:"sparse_idx"`
	SparseVal []float32 `json:"sparse_val"`
}

func u64(n int) *uint64 { v := uint64(n); return &v }

// BaseSpec describes the retrieval under the formula.
type BaseSpec struct {
	Hybrid bool
	Limit  int
	Filter *qdrant.Filter // applied inside every prefetch
}

func (e *Env) basePrefetch(qv QueryVec, b BaseSpec) *qdrant.PrefetchQuery {
	dense := &qdrant.PrefetchQuery{
		Query:  qdrant.NewQueryDense(qv.Dense),
		Using:  qdrant.PtrOf("dense"),
		Limit:  u64(b.Limit),
		Filter: b.Filter,
	}
	if !b.Hybrid {
		return dense
	}
	return &qdrant.PrefetchQuery{
		Prefetch: []*qdrant.PrefetchQuery{
			dense,
			{
				Query:  qdrant.NewQuerySparse(qv.SparseIdx, qv.SparseVal),
				Using:  qdrant.PtrOf("sparse"),
				Limit:  u64(b.Limit),
				Filter: b.Filter,
			},
		},
		// K is set explicitly so the recorded value is not an assumption about the default.
		Query: qdrant.NewQueryRRF(&qdrant.Rrf{K: qdrant.PtrOf(e.RRFK)}),
		Limit: u64(b.Limit),
	}
}

// Request wraps a base in a formula query. outerFilter applies to the final formula stage.
func (e *Env) Request(qv QueryVec, b BaseSpec, f *qdrant.Formula, outerFilter *qdrant.Filter) *qdrant.QueryPoints {
	return &qdrant.QueryPoints{
		CollectionName: e.Collection,
		Prefetch:       []*qdrant.PrefetchQuery{e.basePrefetch(qv, b)},
		Query:          qdrant.NewQueryFormula(f),
		Filter:         outerFilter,
		Limit:          u64(TopK),
	}
}

// PoolRequest returns the base candidate pool itself (no formula), used to measure S_base.
func (e *Env) PoolRequest(qv QueryVec, hybrid bool) *qdrant.QueryPoints {
	b := BaseSpec{Hybrid: hybrid, Limit: BaseLimit}
	p := e.basePrefetch(qv, b)
	req := &qdrant.QueryPoints{CollectionName: e.Collection, Limit: u64(BaseLimit)}
	if hybrid {
		req.Prefetch, req.Query = p.Prefetch, p.Query
	} else {
		req.Query, req.Using = p.Query, p.Using
	}
	return req
}

// Formula expression helpers.

func sum(xs ...*qdrant.Expression) *qdrant.Expression {
	return qdrant.NewExpressionSum(&qdrant.SumExpression{Sum: xs})
}
func mult(xs ...*qdrant.Expression) *qdrant.Expression {
	return qdrant.NewExpressionMult(&qdrant.MultExpression{Mult: xs})
}
func cst(v float64) *qdrant.Expression            { return qdrant.NewExpressionConstant(float32(v)) }
func variable(k string) *qdrant.Expression        { return qdrant.NewExpressionVariable(k) }
func cond(c *qdrant.Condition) *qdrant.Expression { return qdrant.NewExpressionCondition(c) }
func capAt(c float64, x *qdrant.Expression) *qdrant.Expression {
	return qdrant.NewExpressionMin(&qdrant.MinExpression{Min: []*qdrant.Expression{cst(c), x}})
}

var score = variable("$score")

// formula builds sum[$score, terms...]. defaults maps payload keys read as variables to fallbacks.
func formula(defaults map[string]any, terms ...*qdrant.Expression) *qdrant.Formula {
	f := &qdrant.Formula{Expression: sum(append([]*qdrant.Expression{score}, terms...)...)}
	if len(defaults) > 0 {
		f.Defaults = qdrant.NewValueMap(defaults)
	}
	return f
}

func popDefaults() map[string]any { return map[string]any{"pop_norm": 0} }

func popBoost(w float64) *qdrant.Expression { return mult(cst(w), variable("pop_norm")) }

func priceRange(lo, hi float64) *qdrant.Condition {
	return qdrant.NewRange("price", &qdrant.Range{Gte: &lo, Lte: &hi})
}

func priceFilter(lo, hi float64) *qdrant.Filter {
	return &qdrant.Filter{Must: []*qdrant.Condition{priceRange(lo, hi)}}
}

func inStockFilter() *qdrant.Filter {
	return &qdrant.Filter{Must: []*qdrant.Condition{qdrant.NewMatchBool("in_stock", true)}}
}

// profileTerms builds the E4 brand/attr boost terms; parts the profile lacks are skipped.
func profileTerms(w float64, pr Profile) []*qdrant.Expression {
	var t []*qdrant.Expression
	if pr.Brand != "" {
		t = append(t, mult(cst(w), cond(qdrant.NewMatchKeyword("brand", pr.Brand))))
	}
	if pr.Attr != "" {
		t = append(t, mult(cst(w), cond(qdrant.NewMatchKeywords("attrs", pr.Attr))))
	}
	return t
}

func recencyBoost(w float64, days int) *qdrant.Expression {
	return mult(cst(w), qdrant.NewExpressionExpDecay(&qdrant.DecayParamsExpression{
		X:        qdrant.NewExpressionDatetimeKey("created_at"),
		Target:   qdrant.NewExpressionDatetime(NowStr),
		Scale:    qdrant.PtrOf(float32(days * 86400)),
		Midpoint: qdrant.PtrOf(float32(0.5)),
	}))
}
