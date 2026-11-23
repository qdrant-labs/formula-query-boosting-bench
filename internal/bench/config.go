package bench

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/qdrant/go-client/qdrant"
)

const (
	Seed        = 42
	DenseModel  = "mixedbread-ai/mxbai-embed-large-v1"
	SparseModel = "prithivida/splade_pp_en_v1"
	DenseDim    = 1024
	TopK        = 10
	BaseLimit   = 100
	// Fixed "now": recency and synthetic created_at are relative to it, never to wall-clock.
	NowStr = "2026-01-01T00:00:00Z"
	// min/max expressions need this Qdrant version.
	MinQdrantVersion = "1.19.1"
)

var (
	Lambdas     = []float64{0, 0.05, 0.1, 0.2, 0.5, 1, 2}
	RecencyDays = []int{30, 90, 180, 365}
	PoolLimits  = []int{50, 100, 200, 500}
)

// Options come from the root command's persistent flags.
type Options struct {
	Host       string
	Port       int
	APIKey     string
	Collection string
	QueriesCol string
	DataDir    string
	OutDir     string
	Workers    int
	RRFK       uint32
}

// Meta accumulates everything RESULTS_README.md needs. Each command adds its part.
type Meta struct {
	QdrantVersion  string            `json:"qdrant_version,omitempty"`
	DenseModel     string            `json:"dense_model"`
	SparseModel    string            `json:"sparse_model"`
	RRFK           uint32            `json:"rrf_k"`
	SD             float64           `json:"S_D,omitempty"`
	SH             float64           `json:"S_H,omitempty"`
	WMax           float64           `json:"w_max,omitempty"`
	Cap            float64           `json:"cap,omitempty"`
	Seed           int               `json:"seed"`
	Now            string            `json:"now"`
	DatasetCommit  string            `json:"dataset_commit,omitempty"`
	DatasetLicense string            `json:"dataset_license,omitempty"`
	Brand          string            `json:"brand_coverage,omitempty"`
	Skips          map[string]string `json:"skips,omitempty"`
	Deviations     []string          `json:"deviations,omitempty"`
}

type Env struct {
	Options
	Client *qdrant.Client
	Cat    *Catalog
	Vecs   map[int]QueryVec
	Profs  map[string]map[int]Profile // by strength name
	Meta   Meta

	mu sync.Mutex
}

func NewEnv(o Options) (*Env, error) {
	if o.Host == "" {
		return nil, fmt.Errorf("set --host or QDRANT_HOST (Qdrant Cloud cluster hostname)")
	}
	c, err := qdrant.NewClient(&qdrant.Config{
		Host:     o.Host,
		Port:     o.Port,
		APIKey:   o.APIKey,
		UseTLS:   true,
		PoolSize: uint(max(o.Workers, 3)),
	})
	if err != nil {
		return nil, err
	}
	e := &Env{Options: o, Client: c}
	if err := os.MkdirAll(o.OutDir, 0o755); err != nil {
		return nil, err
	}
	e.loadMeta()
	return e, nil
}

func (e *Env) metaPath() string { return filepath.Join(e.OutDir, "meta.json") }

func (e *Env) loadMeta() {
	e.Meta = Meta{}
	if b, err := os.ReadFile(e.metaPath()); err == nil {
		_ = json.Unmarshal(b, &e.Meta)
	}
	e.Meta.DenseModel, e.Meta.SparseModel = DenseModel, SparseModel
	e.Meta.RRFK, e.Meta.Seed, e.Meta.Now = e.RRFK, Seed, NowStr
	if e.Meta.Skips == nil {
		e.Meta.Skips = map[string]string{}
	}
}

// UpdateMeta mutates the meta and persists it.
func (e *Env) UpdateMeta(f func(*Meta)) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	f(&e.Meta)
	b, _ := json.MarshalIndent(e.Meta, "", "  ")
	return os.WriteFile(e.metaPath(), b, 0o644)
}

// CheckVersion records the server version and enforces the minimum.
func (e *Env) CheckVersion(ctx context.Context) error {
	h, err := e.Client.HealthCheck(ctx)
	if err != nil {
		return err
	}
	v := h.GetVersion()
	older, err := versionLess(v, MinQdrantVersion)
	if err != nil {
		return err
	}
	if older {
		return fmt.Errorf("qdrant %s is older than required %s", v, MinQdrantVersion)
	}
	return e.UpdateMeta(func(m *Meta) { m.QdrantVersion = v })
}

// parseVersion reads "major.minor.patch" and ignores any pre-release or build
// suffix such as "-dev" or "-rc1".
func parseVersion(v string) ([3]int, error) {
	var out [3]int
	core, _, _ := strings.Cut(v, "-")
	parts := strings.Split(core, ".")
	if len(parts) != 3 {
		return out, fmt.Errorf("version %q is not major.minor.patch", v)
	}
	for i, p := range parts {
		n, err := strconv.Atoi(p)
		if err != nil {
			return out, fmt.Errorf("version %q: %w", v, err)
		}
		out[i] = n
	}
	return out, nil
}

// versionLess reports whether version a is older than version b.
func versionLess(a, b string) (bool, error) {
	va, err := parseVersion(a)
	if err != nil {
		return false, err
	}
	vb, err := parseVersion(b)
	if err != nil {
		return false, err
	}
	return slices.Compare(va[:], vb[:]) < 0, nil
}

// RequireScale loads S_D and S_H, which `scale` must have produced.
func (e *Env) RequireScale() error {
	if e.Meta.SD == 0 || e.Meta.SH == 0 {
		return fmt.Errorf("S_D / S_H missing: run the `scale` command first")
	}
	return nil
}
