package cmd

import (
	"context"
	"fmt"
	"net/url"
	"os"

	"github.com/spf13/cobra"

	"github.com/qdrant-labs/formula-boosting-bench/internal/bench"
)

var opts bench.Options

var root = &cobra.Command{
	Use:           "bench",
	Short:         "Formula query boosting bench on WANDS (Qdrant Cloud)",
	SilenceUsage:  true,
	SilenceErrors: true,
}

// hostFromEnv accepts QDRANT_HOST, or derives the hostname from QDRANT_URL.
func hostFromEnv() string {
	if h := os.Getenv("QDRANT_HOST"); h != "" {
		return h
	}
	if u, err := url.Parse(os.Getenv("QDRANT_URL")); err == nil && u.Hostname() != "" {
		return u.Hostname()
	}
	return ""
}

func init() {
	f := root.PersistentFlags()
	f.StringVar(&opts.Host, "host", "", "Qdrant Cloud hostname, without scheme or port (env QDRANT_HOST or QDRANT_URL)")
	f.IntVar(&opts.Port, "port", 6334, "gRPC port")
	f.StringVar(&opts.APIKey, "api-key", "", "API key (env QDRANT_API_KEY)")
	f.StringVar(&opts.Collection, "collection", "wands_boost", "products collection")
	f.StringVar(&opts.QueriesCol, "queries-collection", "wands_queries", "scratch collection used to embed the queries once")
	f.StringVar(&opts.DataDir, "data-dir", "data", "directory holding the WANDS clone")
	f.StringVar(&opts.OutDir, "out-dir", "results", "output directory")
	f.IntVar(&opts.Workers, "workers", 8, "concurrent requests")
	f.Uint32Var(&opts.RRFK, "rrf-k", 2, "RRF k (Qdrant's default is 2)")

	root.AddCommand(
		simple("fetch", "Clone WANDS, record commit hash and license check", false, false, func(_ context.Context, e *bench.Env) error { return e.Fetch() }),
		indexCmd(),
		simple("scale", "Measure S_D and S_H, and derive the E2 cap", true, true, func(ctx context.Context, e *bench.Env) error { return e.MeasureScale(ctx) }),
		exp("e1", "Scale: popularity boost, raw vs scaled, on D and H", (*bench.Env).E1),
		exp("e2", "Cap: capped vs uncapped popularity boost on H", (*bench.Env).E2),
		exp("e3", "Price: filter vs boost on H", (*bench.Env).E3),
		exp("e4", "Personalization boost on H", (*bench.Env).E4),
		exp("e5", "Recency boost on H, sweeping decay scale", (*bench.Env).E5),
		exp("e6", "Candidate pool size sweep on H", (*bench.Env).E6),
		exp("e7", "In-stock soft boost vs hard filter on H", (*bench.Env).E7),
		simple("profiles", "Write the generated shopper profiles to results/profiles.json (no Qdrant calls)", true, false, func(_ context.Context, e *bench.Env) error { return e.WriteProfiles() }),
		datesCmd(),
		simple("merge", "Concatenate per-experiment files into runs.csv and runs.jsonl", false, false, func(_ context.Context, e *bench.Env) error { return e.MergeRuns() }),
		simple("intervals", "Write intervals.csv: means and paired deltas vs lambda 0 with 95% bootstrap intervals, from runs.csv", false, false, func(_ context.Context, e *bench.Env) error { return e.Intervals() }),
		simple("readme", "Write RESULTS_README.md from recorded metadata", false, false, func(_ context.Context, e *bench.Env) error { return e.WriteReadme() }),
	)
}

// newEnv builds the environment; commands that read the catalog also load it.
func newEnv(load, vecs bool) (*bench.Env, error) {
	// Read the environment here, not in the flag defaults, so --help never prints the API key.
	if opts.Host == "" {
		opts.Host = hostFromEnv()
	}
	if opts.APIKey == "" {
		opts.APIKey = os.Getenv("QDRANT_API_KEY")
	}
	e, err := bench.NewEnv(opts)
	if err != nil {
		return nil, err
	}
	if load {
		if err := e.Load(vecs); err != nil {
			return nil, err
		}
	}
	return e, nil
}

func simple(use, short string, load, vecs bool, fn func(context.Context, *bench.Env) error) *cobra.Command {
	return &cobra.Command{Use: use, Short: short, RunE: func(c *cobra.Command, _ []string) error {
		e, err := newEnv(load, vecs)
		if err != nil {
			return err
		}
		defer e.Client.Close()
		return fn(c.Context(), e)
	}}
}

// exp wires an experiment: it needs the catalog, cached vectors and a version check.
func exp(use, short string, fn func(*bench.Env, context.Context) error) *cobra.Command {
	return simple(use, short, true, true, func(ctx context.Context, e *bench.Env) error {
		if err := e.CheckVersion(ctx); err != nil {
			return err
		}
		return fn(e, ctx)
	})
}

func indexCmd() *cobra.Command {
	var batch int
	c := &cobra.Command{Use: "index", Short: "Create collection and payload indexes, upload products, embed and cache queries", RunE: func(c *cobra.Command, _ []string) error {
		e, err := newEnv(true, false)
		if err != nil {
			return err
		}
		defer e.Client.Close()
		return e.BuildIndex(c.Context(), batch)
	}}
	c.Flags().IntVar(&batch, "batch", 32, "points per upsert (each point runs two inference calls)")
	return c
}

func datesCmd() *cobra.Command {
	var name string
	c := &cobra.Command{Use: "dates", Short: "Rewrite created_at on every product for one correlation strength (payload only)", RunE: func(c *cobra.Command, _ []string) error {
		st, err := bench.StrengthByName(name)
		if err != nil {
			return err
		}
		e, err := newEnv(true, false)
		if err != nil {
			return err
		}
		defer e.Client.Close()
		e.Cat.AssignCreatedAt(st)
		return e.RefreshCreatedAt(c.Context())
	}}
	c.Flags().StringVar(&name, "strength", "strong", "date correlation strength: none, weak or strong")
	return c
}

func Execute() {
	if err := root.ExecuteContext(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}
