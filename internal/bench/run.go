package bench

import (
	"bufio"
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"github.com/qdrant/go-client/qdrant"
)

// Job is one (experiment, variant, base, weight, query) request plus how to score it.
type Job struct {
	Experiment  string
	Variant     string
	Base        string
	Lambda      *float64
	ScaleDays   *int
	Limit       *int
	QueryID     int
	Req         *qdrant.QueryPoints
	Match       func(*Product) bool // the experiment's "match" predicate
	Head        bool                // also record head_share10 (top 5% pop_norm)
	Correlation string              // strength of the planted correlation (none, weak, strong); empty when not used
}

type Row struct {
	Job
	NDCG, MatchRate, HeadShare float64
	IDs                        []uint64
}

func f64(v float64) *float64 { return &v }
func intp(v int) *int        { return &v }

func baseName(hybrid bool) string {
	if hybrid {
		return "H"
	}
	return "D"
}

// QueryRetry retries transient failures; permanent errors surface after 3 attempts.
func (e *Env) QueryRetry(ctx context.Context, req *qdrant.QueryPoints) ([]*qdrant.ScoredPoint, error) {
	var err error
	for a := 0; a < 3; a++ {
		var res []*qdrant.ScoredPoint
		if res, err = e.Client.Query(ctx, req); err == nil {
			return res, nil
		}
		time.Sleep(time.Duration(a+1) * 500 * time.Millisecond)
	}
	return nil, err
}

func idsOf(res []*qdrant.ScoredPoint) []uint64 {
	ids := make([]uint64, len(res))
	for i, r := range res {
		ids[i] = r.GetId().GetNum()
	}
	return ids
}

// Run executes the jobs and writes results/<name>.csv and .jsonl.
func (e *Env) Run(ctx context.Context, name string, jobs []Job) ([]Row, error) {
	rows, err := e.Execute(ctx, name, jobs)
	if err != nil {
		return nil, err
	}
	return rows, e.write(name, rows)
}

// Execute runs the jobs with a worker pool. Rows keep job order. Any request error aborts
// the run: no silent gaps.
func (e *Env) Execute(ctx context.Context, name string, jobs []Job) ([]Row, error) {
	rows := make([]Row, len(jobs))
	var done int
	var mu sync.Mutex
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var firstErr error
	ch := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < e.Workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range ch {
				j := jobs[i]
				res, err := e.QueryRetry(ctx, j.Req)
				if err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("%s/%s q%d: %w", j.Experiment, j.Variant, j.QueryID, err)
						cancel()
					}
					mu.Unlock()
					continue
				}
				rows[i] = e.score(j, idsOf(res))
				mu.Lock()
				done++
				if done%500 == 0 {
					fmt.Printf("%s: %d/%d requests\n", name, done, len(jobs))
				}
				mu.Unlock()
			}
		}()
	}
	for i := range jobs {
		select {
		case ch <- i:
		case <-ctx.Done():
		}
	}
	close(ch)
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return rows, nil
}

func (e *Env) score(j Job, ids []uint64) Row {
	r := Row{Job: j, IDs: ids, NDCG: NDCG10(ids, e.Cat.Gains[j.QueryID])}
	if len(ids) == 0 {
		return r
	}
	var match, head int
	for _, id := range ids {
		p := e.Cat.Products[id]
		if j.Match != nil && j.Match(p) {
			match++
		}
		if p.PopNorm >= e.Cat.Pop95 {
			head++
		}
	}
	// Share of the products actually returned (a hard filter can return fewer than 10).
	r.MatchRate = float64(match) / float64(len(ids))
	r.HeadShare = float64(head) / float64(len(ids))
	return r
}

func (e *Env) write(name string, rows []Row) error {
	cf, err := os.Create(filepath.Join(e.OutDir, name+".csv"))
	if err != nil {
		return err
	}
	defer cf.Close()
	jf, err := os.Create(filepath.Join(e.OutDir, name+".jsonl"))
	if err != nil {
		return err
	}
	defer jf.Close()
	cw := csv.NewWriter(cf)
	jw := bufio.NewWriter(jf)
	defer jw.Flush()
	defer cw.Flush()
	_ = cw.Write(csvHeader)
	for _, r := range rows {
		rec := csvRecord(r)
		_ = cw.Write(rec)
		obj := map[string]any{}
		for i, h := range csvHeader {
			obj[h] = rec[i]
		}
		obj["ids"] = r.IDs
		b, _ := json.Marshal(obj)
		_, _ = jw.Write(append(b, '\n'))
	}
	return nil
}

var csvHeader = []string{"experiment", "variant", "base", "lambda", "scale_days", "limit", "query_id", "ndcg10", "match_rate10", "head_share10", "n_results", "correlation"}

func csvRecord(r Row) []string {
	opt := func(p any) string {
		switch v := p.(type) {
		case *float64:
			if v != nil {
				return strconv.FormatFloat(*v, 'g', -1, 64)
			}
		case *int:
			if v != nil {
				return strconv.Itoa(*v)
			}
		}
		return ""
	}
	head := ""
	if r.Head {
		head = strconv.FormatFloat(r.HeadShare, 'f', 6, 64)
	}
	match := ""
	if r.Match != nil {
		match = strconv.FormatFloat(r.MatchRate, 'f', 6, 64)
	}
	return []string{r.Experiment, r.Variant, r.Base, opt(r.Lambda), opt(r.ScaleDays), opt(r.Limit),
		strconv.Itoa(r.QueryID), strconv.FormatFloat(r.NDCG, 'f', 6, 64), match, head, strconv.Itoa(len(r.IDs)), r.Correlation}
}

// MergeRuns concatenates the per-experiment files into runs.csv and runs.jsonl.
func (e *Env) MergeRuns() error {
	var cw *csv.Writer
	out, err := os.Create(filepath.Join(e.OutDir, "runs.csv"))
	if err != nil {
		return err
	}
	defer out.Close()
	cw = csv.NewWriter(out)
	_ = cw.Write(csvHeader)
	jout, err := os.Create(filepath.Join(e.OutDir, "runs.jsonl"))
	if err != nil {
		return err
	}
	defer jout.Close()
	for _, n := range []string{"e1", "e2", "e3", "e4", "e5", "e6", "e7"} {
		f, err := os.Open(filepath.Join(e.OutDir, n+".csv"))
		if err != nil {
			continue // experiment not run
		}
		recs, _ := csv.NewReader(f).ReadAll()
		f.Close()
		if len(recs) > 1 {
			_ = cw.WriteAll(recs[1:])
		}
		if b, err := os.ReadFile(filepath.Join(e.OutDir, n+".jsonl")); err == nil {
			_, _ = jout.Write(b)
		}
	}
	cw.Flush()
	return cw.Error()
}

// ShortCounts reports, per correlation strength and variant, how many queries returned fewer than 10 results.
func ShortCounts(rows []Row) map[string]int {
	m := map[string]int{}
	for _, r := range rows {
		if len(r.IDs) < TopK {
			m[r.Correlation+"/"+r.Variant]++
		}
	}
	return m
}
