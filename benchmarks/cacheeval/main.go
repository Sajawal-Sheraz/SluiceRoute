// Command cacheeval measures how often the semantic cache would serve a wrong
// answer.
//
// pairs.jsonl holds prompt pairs labelled same (a paraphrase: a cached answer
// is correct) or different (a near miss: a cached answer would be wrong). For
// each similarity threshold it reports the paraphrase hit rate and the wrong-hit
// rate, with and without the guard that rejects number, negation and opposite
// mismatches.
//
//	go run ./benchmarks/cacheeval -embed-url http://localhost:11434/v1 -model all-minilm
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/cache"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
)

type pair struct {
	A    string `json:"a"`
	B    string `json:"b"`
	Same bool   `json:"same"`
	Kind string `json:"kind"`
}

type scored struct {
	pair
	sim      float64
	conflict string
}

func main() {
	path := flag.String("pairs", "benchmarks/cacheeval/pairs.jsonl", "labelled prompt pairs")
	url := flag.String("embed-url", "http://localhost:11434/v1", "OpenAI-compatible embeddings base URL")
	model := flag.String("model", "all-minilm", "embedding model")
	key := flag.String("api-key", os.Getenv("SLUICE_EMBED_API_KEY"), "embeddings API key")
	flag.Parse()

	pairs, err := load(*path)
	if err != nil {
		fail(err)
	}
	emb := cache.NewHTTPEmbedder(config.Embedder{BaseURL: *url, Model: *model, APIKey: *key, Timeout: 30 * time.Second}, nil)
	ctx := context.Background()

	var rows []scored
	var latencies []float64
	for _, p := range pairs {
		start := time.Now()
		a, err := emb.Embed(ctx, cacheText(p.A))
		if err != nil {
			fail(err)
		}
		latencies = append(latencies, float64(time.Since(start).Microseconds())/1000)
		b, err := emb.Embed(ctx, cacheText(p.B))
		if err != nil {
			fail(err)
		}
		rows = append(rows, scored{pair: p, sim: cosine(a, b), conflict: cache.Conflict(cacheText(p.A), cacheText(p.B))})
	}

	slices.Sort(latencies)
	fmt.Printf("cacheeval: %s, %d paraphrase pairs, %d near-miss pairs, embed p50 %.1f ms\n\n",
		*model, count(rows, true), count(rows, false), latencies[len(latencies)/2])
	fmt.Println("| Threshold | Paraphrase hits | Wrong hits (no guard) | Wrong hits (with guard) |")
	fmt.Println("|---:|---:|---:|---:|")
	for t := 0.80; t <= 0.981; t += 0.02 {
		var hits, wrongRaw, wrongGuard int
		for _, r := range rows {
			above := r.sim >= t
			switch {
			case r.Same && above && r.conflict == "":
				hits++
			case !r.Same && above:
				wrongRaw++
				if r.conflict == "" {
					wrongGuard++
				}
			}
		}
		fmt.Printf("| %.2f | %s | %s | %s |\n", t,
			ratio(hits, count(rows, true)), ratio(wrongRaw, count(rows, false)), ratio(wrongGuard, count(rows, false)))
	}

	fmt.Println("\nNear misses by kind (similarity, and whether the guard catches them):")
	byKind := map[string][]scored{}
	for _, r := range rows {
		if !r.Same {
			byKind[r.Kind] = append(byKind[r.Kind], r)
		}
	}
	kinds := make([]string, 0, len(byKind))
	for k := range byKind {
		kinds = append(kinds, k)
	}
	slices.Sort(kinds)
	for _, k := range kinds {
		var sims []float64
		caught := 0
		for _, r := range byKind[k] {
			sims = append(sims, r.sim)
			if r.conflict != "" {
				caught++
			}
		}
		slices.Sort(sims)
		fmt.Printf("- %-9s n=%-2d similarity %.2f–%.2f (median %.2f), guard catches %d\n",
			k, len(sims), sims[0], sims[len(sims)-1], sims[len(sims)/2], caught)
	}

	var falseRejects []string
	for _, r := range rows {
		if r.Same && r.conflict != "" {
			falseRejects = append(falseRejects, fmt.Sprintf("%q / %q (%s)", r.A, r.B, r.conflict))
		}
	}
	fmt.Printf("\nParaphrases wrongly rejected by the guard: %d\n", len(falseRejects))
	for _, f := range falseRejects {
		fmt.Println("  -", f)
	}
}

// cacheText applies the cache's own normalization to a prompt.
func cacheText(s string) string { return strings.Join(strings.Fields(s), " ") }

func load(path string) ([]pair, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []pair
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var p pair
		if err := json.Unmarshal(sc.Bytes(), &p); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		out = append(out, p)
	}
	return out, sc.Err()
}

func cosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / math.Sqrt(na*nb)
}

func count(rows []scored, same bool) int {
	n := 0
	for _, r := range rows {
		if r.Same == same {
			n++
		}
	}
	return n
}

func ratio(n, d int) string { return fmt.Sprintf("%d/%d (%.0f%%)", n, d, 100*float64(n)/float64(d)) }

func fail(err error) {
	fmt.Fprintln(os.Stderr, "cacheeval:", err)
	os.Exit(1)
}
