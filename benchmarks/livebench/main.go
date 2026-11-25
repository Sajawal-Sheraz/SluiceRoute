// Command livebench runs a mixed workload against real models, once straight
// to the baseline (frontier) model and once through SluiceRoute, and compares
// cost, time to first token, and optionally answer quality.
//
// Start SluiceRoute first, then:
//
//	go run ./benchmarks/livebench -config configs/config.example.yaml -judge
//
// Costs use the prices in the config and the token usage each upstream
// reports. The workload's composition drives the result; see workload.jsonl.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

type item struct {
	ID     string `json:"id"`
	Kind   string `json:"kind"`
	Prompt string `json:"prompt"`
}

type run struct {
	Mode       string  `json:"mode"`
	ID         string  `json:"id"`
	Kind       string  `json:"kind"`
	Tier       string  `json:"tier"`
	Provider   string  `json:"provider"`
	Cache      string  `json:"cache"`
	TTFTms     float64 `json:"ttft_ms"`
	TotalMs    float64 `json:"total_ms"`
	Prompt     int     `json:"prompt_tokens"`
	Completion int     `json:"completion_tokens"`
	CostUSD    float64 `json:"cost_usd"`
	Answer     string  `json:"answer"`
	Error      string  `json:"error,omitempty"`
	Judged     bool    `json:"judged"`
	Pass       bool    `json:"pass"`
}

type opts struct {
	cfg       config.Config
	baseline  config.Provider
	proxyURL  string
	maxTokens int
	extra     map[string]any
	client    *http.Client
}

func main() {
	cfgPath := flag.String("config", "configs/config.example.yaml", "SluiceRoute config, for provider URLs and prices")
	workload := flag.String("workload", "benchmarks/livebench/workload.jsonl", "workload file")
	proxyURL := flag.String("proxy", "http://localhost:8080/v1", "SluiceRoute base URL")
	maxTokens := flag.Int("max-tokens", 400, "max_tokens for every request")
	extraJSON := flag.String("extra", `{"reasoning_effort":"none"}`, "extra JSON fields added to every request")
	judge := flag.Bool("judge", false, "ask the baseline model to grade each answer PASS or FAIL")
	out := flag.String("out", "", "write per-request results as JSON to this file")
	flag.Parse()

	cfg, err := config.Load(*cfgPath)
	if err != nil {
		fail(err)
	}
	baseline, _ := cfg.Provider(cfg.BaselineProvider)
	var extra map[string]any
	if err := json.Unmarshal([]byte(*extraJSON), &extra); err != nil {
		fail(fmt.Errorf("-extra: %w", err))
	}
	o := opts{cfg: cfg, baseline: baseline, proxyURL: *proxyURL, maxTokens: *maxTokens, extra: extra,
		client: &http.Client{Timeout: 5 * time.Minute}}

	items, err := load(*workload)
	if err != nil {
		fail(err)
	}

	// Warm every model so cold loads do not count against either side.
	for _, p := range cfg.Providers {
		_, _ = o.call(p.BaseURL, p.APIKey, p.Model, "Say OK.", nil)
	}

	var runs []run
	for _, mode := range []string{"baseline", "sluiceroute"} {
		for i, it := range items {
			var r run
			if mode == "baseline" {
				r, err = o.call(baseline.BaseURL, baseline.APIKey, baseline.Model, it.Prompt, nil)
				r.Tier, r.Provider = "baseline", baseline.Name
			} else {
				r, err = o.call(o.proxyURL, "", "auto", it.Prompt, nil)
			}
			r.Mode, r.ID, r.Kind = mode, it.ID, it.Kind
			if err != nil {
				r.Error = err.Error()
			}
			r.CostUSD = o.price(r)
			runs = append(runs, r)
			fmt.Fprintf(os.Stderr, "%-11s %2d/%d %-4s %-10s %-8s %-5s ttft=%6.0fms cost=$%.6f %s\n",
				mode, i+1, len(items), it.ID, r.Kind, r.Tier, r.Cache, r.TTFTms, r.CostUSD, r.Error)
		}
	}

	if *judge {
		for i := range runs {
			if runs[i].Error != "" {
				continue
			}
			runs[i].Judged = true
			runs[i].Pass = o.grade(prompt(items, runs[i].ID), runs[i].Answer)
		}
	}

	report(runs, *judge)
	if *out != "" {
		b, _ := json.MarshalIndent(runs, "", "  ")
		if err := os.WriteFile(*out, b, 0o644); err != nil {
			fail(err)
		}
	}
}

// call streams one chat request and measures time to the first content token.
func (o opts) call(baseURL, apiKey, model, prompt string, overrides map[string]any) (run, error) {
	body := map[string]any{
		"model": model, "stream": true, "temperature": 0, "max_tokens": o.maxTokens,
		"stream_options": map[string]any{"include_usage": true},
		"messages":       []map[string]string{{"role": "user", "content": prompt}},
	}
	for k, v := range o.extra {
		body[k] = v
	}
	for k, v := range overrides {
		body[k] = v
	}
	b, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost,
		strings.TrimRight(baseURL, "/")+"/chat/completions", strings.NewReader(string(b)))
	if err != nil {
		return run{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	start := time.Now()
	resp, err := o.client.Do(req)
	if err != nil {
		return run{}, err
	}
	defer resp.Body.Close()
	r := run{
		Tier:     resp.Header.Get("X-Sluice-Tier"),
		Provider: resp.Header.Get("X-Sluice-Provider"),
		Cache:    resp.Header.Get("X-Sluice-Cache"),
	}
	if resp.StatusCode != http.StatusOK {
		return r, fmt.Errorf("status %d", resp.StatusCode)
	}
	var acc openai.Accumulator
	events := openai.NewEventReader(resp.Body)
	for {
		ev, err := events.Next()
		if err != nil {
			return r, fmt.Errorf("stream: %w", err)
		}
		if string(ev) == openai.Done {
			break
		}
		acc.Add(ev)
		if r.TTFTms == 0 && acc.Content() != "" {
			r.TTFTms = ms(time.Since(start))
		}
	}
	r.TotalMs = ms(time.Since(start))
	r.Answer = acc.Content()
	if acc.Usage != nil {
		r.Prompt, r.Completion = acc.Usage.PromptTokens, acc.Usage.CompletionTokens
	}
	return r, nil
}

// price charges a request at the prices of the provider that served it. Cache
// hits cost nothing.
func (o opts) price(r run) float64 {
	if r.Cache == "HIT" || r.Error != "" {
		return 0
	}
	p, ok := o.cfg.Provider(r.Provider)
	if !ok {
		return 0
	}
	return (float64(r.Prompt)*p.InputUSDPer1M + float64(r.Completion)*p.OutputUSDPer1M) / 1e6
}

func (o opts) grade(question, answer string) bool {
	q := "You are grading an assistant's answer. Reply with exactly one word: PASS if the answer is " +
		"correct and adequately addresses the question, FAIL otherwise. An answer cut off by a length " +
		"limit can still PASS if what it says is correct and useful.\n\nQuestion:\n" + question +
		"\n\nAnswer:\n" + answer
	r, err := o.call(o.baseline.BaseURL, o.baseline.APIKey, o.baseline.Model, q, map[string]any{"max_tokens": 8})
	return err == nil && strings.Contains(strings.ToUpper(r.Answer), "PASS")
}

func report(runs []run, judged bool) {
	type agg struct {
		n, errors, pass, judged int
		cost                    float64
		ttft                    []float64
		tiers                   map[string]int
	}
	by := map[string]*agg{}
	for _, r := range runs {
		a := by[r.Mode]
		if a == nil {
			a = &agg{tiers: map[string]int{}}
			by[r.Mode] = a
		}
		a.n++
		if r.Error != "" {
			a.errors++
			continue
		}
		a.cost += r.CostUSD
		a.ttft = append(a.ttft, r.TTFTms)
		a.tiers[r.Tier]++
		if r.Judged {
			a.judged++
			if r.Pass {
				a.pass++
			}
		}
	}
	base := by["baseline"]
	fmt.Println()
	fmt.Println("| Mode | Requests | Errors | Cost | vs baseline | TTFT p50 | TTFT p95 | Served by | Judge pass |")
	fmt.Println("|---|---:|---:|---:|---:|---:|---:|---|---:|")
	for _, mode := range []string{"baseline", "sluiceroute"} {
		a := by[mode]
		if a == nil {
			continue
		}
		slices.Sort(a.ttft)
		var tiers []string
		for t, n := range a.tiers {
			tiers = append(tiers, fmt.Sprintf("%s %d", t, n))
		}
		slices.Sort(tiers)
		pass := "-"
		if judged && a.judged > 0 {
			pass = fmt.Sprintf("%d/%d (%.0f%%)", a.pass, a.judged, 100*float64(a.pass)/float64(a.judged))
		}
		delta := "-"
		if base != nil && base.cost > 0 && mode != "baseline" {
			delta = fmt.Sprintf("−%.0f%%", 100*(1-a.cost/base.cost))
		}
		fmt.Printf("| %s | %d | %d | $%.4f | %s | %.0f ms | %.0f ms | %s | %s |\n",
			mode, a.n, a.errors, a.cost, delta, pct(a.ttft, 50), pct(a.ttft, 95), strings.Join(tiers, ", "), pass)
	}

	fmt.Println("\nTTFT p50 by request kind (baseline → sluiceroute):")
	for _, kind := range []string{"simple", "hard", "paraphrase", "repeat"} {
		var b, s []float64
		for _, r := range runs {
			if r.Kind != kind || r.Error != "" {
				continue
			}
			if r.Mode == "baseline" {
				b = append(b, r.TTFTms)
			} else {
				s = append(s, r.TTFTms)
			}
		}
		slices.Sort(b)
		slices.Sort(s)
		fmt.Printf("- %-10s %6.0f ms → %6.0f ms\n", kind, pct(b, 50), pct(s, 50))
	}
}

func prompt(items []item, id string) string {
	for _, it := range items {
		if it.ID == id {
			return it.Prompt
		}
	}
	return ""
}

func load(path string) ([]item, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []item
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var it item
		if err := json.Unmarshal(sc.Bytes(), &it); err != nil {
			return nil, err
		}
		out = append(out, it)
	}
	return out, sc.Err()
}

func pct(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	return sorted[int(float64(len(sorted)-1)*p/100)]
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func fail(err error) {
	fmt.Fprintln(os.Stderr, "livebench:", err)
	os.Exit(1)
}
