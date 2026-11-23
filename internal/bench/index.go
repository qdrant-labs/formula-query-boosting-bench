package bench

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/qdrant/go-client/qdrant"
)

// Fetch clones WANDS and records the commit hash and the license check.
func (e *Env) Fetch() error {
	dir := filepath.Join(e.DataDir, "wands")
	if _, err := os.Stat(dir); err != nil {
		if out, err := exec.Command("git", "clone", "--depth", "1", "https://github.com/wayfair/wands.git", dir).CombinedOutput(); err != nil {
			return fmt.Errorf("git clone: %w\n%s", err, out)
		}
	}
	commit, err := exec.Command("git", "-C", dir, "rev-parse", "HEAD").Output()
	if err != nil {
		return err
	}
	lic, err := os.ReadFile(filepath.Join(dir, "LICENSE"))
	if err != nil {
		return err
	}
	l := "NOT MIT: check manually"
	if strings.Contains(string(lic), "MIT License") {
		l = "MIT (LICENSE file checked)"
	}
	return e.UpdateMeta(func(m *Meta) { m.DatasetCommit, m.DatasetLicense = strings.TrimSpace(string(commit)), l })
}

// Load reads the catalog, the cached query vectors and builds the profiles.
func (e *Env) Load(needVecs bool) error {
	c, err := LoadCatalog(e.DataDir)
	if err != nil {
		return fmt.Errorf("load WANDS (run `fetch` first?): %w", err)
	}
	e.Cat = c
	e.Profs = map[string]map[int]Profile{}
	for _, st := range Strengths {
		e.Profs[st.Name] = BuildProfiles(c, st)
	}
	if needVecs {
		b, err := os.ReadFile(filepath.Join(e.OutDir, "query_vectors.json"))
		if err != nil {
			return fmt.Errorf("query vectors missing (run `index` first): %w", err)
		}
		if err := json.Unmarshal(b, &e.Vecs); err != nil {
			return err
		}
	}
	return nil
}

func vectorsConfig() (*qdrant.VectorsConfig, *qdrant.SparseVectorConfig) {
	return qdrant.NewVectorsConfigMap(map[string]*qdrant.VectorParams{
			"dense": {Size: DenseDim, Distance: qdrant.Distance_Cosine},
		}), qdrant.NewSparseVectorsConfig(map[string]*qdrant.SparseVectorParams{
			"sparse": {Modifier: qdrant.Modifier_Idf.Enum()},
		})
}

func (e *Env) ensureCollection(ctx context.Context, name string) error {
	ok, err := e.Client.CollectionExists(ctx, name)
	if err != nil || ok {
		return err
	}
	v, s := vectorsConfig()
	return e.Client.CreateCollection(ctx, &qdrant.CreateCollection{CollectionName: name, VectorsConfig: v, SparseVectorsConfig: s})
}

// indexFields lists every payload field a formula or filter reads.
var indexFields = []struct {
	Name string
	Type qdrant.FieldType
}{
	{"pop_norm", qdrant.FieldType_FieldTypeFloat},
	{"rating_norm", qdrant.FieldType_FieldTypeFloat},
	{"price", qdrant.FieldType_FieldTypeFloat},
	{"in_stock", qdrant.FieldType_FieldTypeBool},
	{"created_at", qdrant.FieldType_FieldTypeDatetime},
	{"brand", qdrant.FieldType_FieldTypeKeyword},
	{"attrs", qdrant.FieldType_FieldTypeKeyword},
}

func (e *Env) CreateIndexes(ctx context.Context) error {
	for _, f := range indexFields {
		_, err := e.Client.CreateFieldIndex(ctx, &qdrant.CreateFieldIndexCollection{
			CollectionName: e.Collection, FieldName: f.Name, FieldType: f.Type.Enum(), Wait: qdrant.PtrOf(true),
		})
		if err != nil {
			return fmt.Errorf("index %s: %w", f.Name, err)
		}
	}
	return nil
}

func doc(text, model string) *qdrant.Vector {
	return qdrant.NewVectorDocument(&qdrant.Document{Text: text, Model: model})
}

func retry[T any](f func() (T, error)) (T, error) {
	var v T
	var err error
	for a := 0; a < 4; a++ {
		if v, err = f(); err == nil {
			return v, nil
		}
		time.Sleep(time.Duration(a+1) * time.Second)
	}
	return v, err
}

func productText(p *Product) string {
	d := p.Description
	if len(d) > 1500 {
		d = d[:1500]
	}
	return p.Name + ". " + p.Class + ". " + d
}

func (e *Env) productPoint(p *Product) *qdrant.PointStruct {
	attrs := make([]any, len(p.Attrs))
	for i, a := range p.Attrs {
		attrs[i] = a
	}
	pl := map[string]any{
		"product_name":  p.Name,
		"product_class": p.Class,
		"pop_norm":      p.PopNorm,
		"rating_norm":   p.RatingNorm,
		"attrs":         attrs,
		"price":         p.Price,
		"in_stock":      p.InStock,
		"created_at":    p.CreatedAt.UTC().Format(time.RFC3339),
	}
	if p.Brand != "" {
		pl["brand"] = p.Brand
	}
	t := productText(p)
	return &qdrant.PointStruct{
		Id: qdrant.NewIDNum(p.ID),
		Vectors: qdrant.NewVectorsMap(map[string]*qdrant.Vector{
			"dense": doc(t, DenseModel), "sparse": doc(t, SparseModel),
		}),
		Payload: qdrant.NewValueMap(pl),
	}
}

// BuildIndex creates the collection and payload indexes, upserts the catalog with cloud
// inference, then embeds the 480 queries once and caches the vectors on disk.
func (e *Env) BuildIndex(ctx context.Context, batch int) error {
	if err := e.CheckVersion(ctx); err != nil {
		return err
	}
	if err := e.ensureCollection(ctx, e.Collection); err != nil {
		return err
	}
	// Indexes first so they are built incrementally while points load.
	if err := e.CreateIndexes(ctx); err != nil {
		return err
	}
	var batches [][]*qdrant.PointStruct
	var cur []*qdrant.PointStruct
	withBrand := 0
	for _, id := range e.Cat.Order {
		p := e.Cat.Products[id]
		if p.Brand != "" {
			withBrand++
		}
		cur = append(cur, e.productPoint(p))
		if len(cur) == batch {
			batches, cur = append(batches, cur), nil
		}
	}
	if len(cur) > 0 {
		batches = append(batches, cur)
	}
	if err := e.parallel(ctx, len(batches), func(i int) error {
		_, err := retry(func() (*qdrant.UpdateResult, error) {
			return e.Client.Upsert(ctx, &qdrant.UpsertPoints{CollectionName: e.Collection, Wait: qdrant.PtrOf(true), Points: batches[i]})
		})
		return err
	}); err != nil {
		return err
	}
	n, _ := e.Client.Count(ctx, &qdrant.CountPoints{CollectionName: e.Collection, Exact: qdrant.PtrOf(true)})
	fmt.Printf("collection holds %d points; %d/%d products have a brand\n", n, withBrand, len(e.Cat.Order))
	cov := fmt.Sprintf("%d of %d products have a parsed brand", withBrand, len(e.Cat.Order))
	if withBrand < len(e.Cat.Order)/10 {
		cov += ": WANDS has no usable brand field, E4 uses attrs only"
	}
	if err := e.UpdateMeta(func(m *Meta) { m.Brand = cov }); err != nil {
		return err
	}
	pp, _ := json.MarshalIndent(e.Cat.PriceParams, "", "  ")
	if err := os.WriteFile(filepath.Join(e.OutDir, "price_params.json"), pp, 0o644); err != nil {
		return err
	}
	return e.cacheQueryVectors(ctx)
}

// cacheQueryVectors embeds each query text through cloud inference by upserting it into a
// scratch collection, then reads the vectors back. That is how we "embed once": no model runs locally.
func (e *Env) cacheQueryVectors(ctx context.Context) error {
	if err := e.ensureCollection(ctx, e.QueriesCol); err != nil {
		return err
	}
	var pts []*qdrant.PointStruct
	for _, q := range e.Cat.Queries {
		pts = append(pts, &qdrant.PointStruct{
			Id:      qdrant.NewIDNum(uint64(q.ID)),
			Vectors: qdrant.NewVectorsMap(map[string]*qdrant.Vector{"dense": doc(q.Text, DenseModel), "sparse": doc(q.Text, SparseModel)}),
		})
	}
	for i := 0; i < len(pts); i += 64 {
		chunk := pts[i:min(i+64, len(pts))]
		if _, err := retry(func() (*qdrant.UpdateResult, error) {
			return e.Client.Upsert(ctx, &qdrant.UpsertPoints{CollectionName: e.QueriesCol, Wait: qdrant.PtrOf(true), Points: chunk})
		}); err != nil {
			return err
		}
	}
	got, err := e.Client.Scroll(ctx, &qdrant.ScrollPoints{
		CollectionName: e.QueriesCol, Limit: qdrant.PtrOf(uint32(len(pts) + 1)), WithVectors: qdrant.NewWithVectors(true),
	})
	if err != nil {
		return err
	}
	out := map[int]QueryVec{}
	for _, r := range got {
		vs := r.GetVectors().GetVectors().GetVectors()
		// Newer servers fill the typed Dense/Sparse messages; older ones the flat Data/Indices fields.
		d, sp := vs["dense"], vs["sparse"]
		qv := QueryVec{Dense: d.GetDense().GetData()}
		if len(qv.Dense) == 0 {
			qv.Dense = d.GetData()
		}
		qv.SparseVal, qv.SparseIdx = sp.GetSparse().GetValues(), sp.GetSparse().GetIndices()
		if len(qv.SparseIdx) == 0 {
			qv.SparseVal, qv.SparseIdx = sp.GetData(), sp.GetIndices().GetData()
		}
		if len(qv.Dense) != DenseDim || len(qv.SparseIdx) == 0 || len(qv.SparseIdx) != len(qv.SparseVal) {
			return fmt.Errorf("query %d: bad cached vectors (dense %d, sparse %d/%d)", r.GetId().GetNum(), len(qv.Dense), len(qv.SparseIdx), len(qv.SparseVal))
		}
		out[int(r.GetId().GetNum())] = qv
	}
	if len(out) != len(pts) {
		return fmt.Errorf("cached %d query vectors, want %d", len(out), len(pts))
	}
	b, _ := json.Marshal(out)
	return os.WriteFile(filepath.Join(e.OutDir, "query_vectors.json"), b, 0o644)
}

// parallel runs fn(0..n-1) on e.Workers goroutines and returns the first error.
func (e *Env) parallel(ctx context.Context, n int, fn func(int) error) error {
	var wg sync.WaitGroup
	var once sync.Once
	var first error
	ch := make(chan int)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	for w := 0; w < e.Workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range ch {
				if err := fn(i); err != nil {
					once.Do(func() { first = err; cancel() })
				}
			}
		}()
	}
	for i := 0; i < n; i++ {
		select {
		case ch <- i:
		case <-ctx.Done():
		}
		if ctx.Err() != nil {
			break
		}
	}
	close(ch)
	wg.Wait()
	return first
}

// RefreshCreatedAt rewrites only the created_at payload of every product, so a change
// to how the synthetic dates are generated does not need a new upload or new inference.
func (e *Env) RefreshCreatedAt(ctx context.Context) error {
	const chunk = 500
	n := (len(e.Cat.Order) + chunk - 1) / chunk
	return e.parallel(ctx, n, func(i int) error {
		ids := e.Cat.Order[i*chunk : min((i+1)*chunk, len(e.Cat.Order))]
		ops := make([]*qdrant.PointsUpdateOperation, len(ids))
		for j, id := range ids {
			ops[j] = qdrant.NewPointsUpdateSetPayload(&qdrant.PointsUpdateOperation_SetPayload{
				Payload:        qdrant.NewValueMap(map[string]any{"created_at": e.Cat.Products[id].CreatedAt.UTC().Format(time.RFC3339)}),
				PointsSelector: qdrant.NewPointsSelector(qdrant.NewIDNum(id)),
			})
		}
		_, err := retry(func() ([]*qdrant.UpdateResult, error) {
			return e.Client.UpdateBatch(ctx, &qdrant.UpdateBatchPoints{CollectionName: e.Collection, Wait: qdrant.PtrOf(true), Operations: ops})
		})
		return err
	})
}
