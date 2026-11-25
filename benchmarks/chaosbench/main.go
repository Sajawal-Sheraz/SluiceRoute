// Command chaosbench measures what clients see when upstream providers fail.
//
// It starts fault-injecting fake upstreams in process and sends the same
// streaming workload twice: straight to the flaky provider, and through
// SluiceRoute with a healthy fallback behind it. No model or network is needed,
// and a fixed seed makes runs repeatable.
//
//	go run ./benchmarks/chaosbench -n 1000 -fault-rate 0.2
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/breaker"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/cache"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/chaos"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/proxy"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/router"
)

const reply = "Your order shipped yesterday and should arrive within three business days."

type options struct {
	n           int
	concurrency int
	faultRate   float64
	dropRate    float64
	firstToken  time.Duration
	ttft        time.Duration
	clientWait  time.Duration
	seed        uint64
	jsonOut     string
}

type result struct {
	ok     bool
	reason string
	ttft   time.Duration
}

type summary struct {
	Scenario    string         `json:"scenario"`
	Requests    int            `json:"requests"`
	Errors      int            `json:"errors"`
	ErrorRate   float64        `json:"error_rate"`
	ErrorsBy    map[string]int `json:"errors_by_reason"`
	TTFTp50Ms   float64        `json:"ttft_p50_ms"`
	TTFTp95Ms   float64        `json:"ttft_p95_ms"`
	TTFTp99Ms   float64        `json:"ttft_p99_ms"`
	UpstreamHit map[string]int `json:"upstream_requests"`
}

func main() {
	var o options
	flag.IntVar(&o.n, "n", 1000, "requests per scenario")
	flag.IntVar(&o.concurrency, "c", 32, "concurrent clients")
	flag.Float64Var(&o.faultRate, "fault-rate", 0.2, "share of primary requests that fail before the first token (split 50% 429, 25% 503, 25% stall)")
	flag.Float64Var(&o.dropRate, "drop-rate", 0, "share of primary streams cut after the first token")
	flag.DurationVar(&o.firstToken, "first-token", 40*time.Millisecond, "healthy upstream time to first token")
	flag.DurationVar(&o.ttft, "ttft-timeout", 300*time.Millisecond, "router TTFT deadline")
	flag.DurationVar(&o.clientWait, "client-timeout", 5*time.Second, "how long a client waits for a first token")
	flag.Uint64Var(&o.seed, "seed", 42, "fault RNG seed")
	flag.StringVar(&o.jsonOut, "json", "", "also write results as JSON to this file")
	flag.Parse()

	results := []summary{
		runDirect(o),
		runRouted(o),
		runCached(o),
	}
	printTable(o, results)
	if o.jsonOut != "" {
		b, _ := json.MarshalIndent(results, "", "  ")
		if err := os.WriteFile(o.jsonOut, b, 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
}

func primaryConfig(o options) chaos.Config {
	return chaos.Config{
		Reply:            reply,
		FirstTokenDelay:  o.firstToken,
		TokenDelay:       time.Millisecond,
		StallFor:         time.Minute,
		RateLimitRatio:   o.faultRate * 0.5,
		ServerErrorRatio: o.faultRate * 0.25,
		StallRatio:       o.faultRate * 0.25,
		DropRatio:        o.dropRate,
		Seed:             o.seed,
	}
}

// runDirect is the baseline: clients call the flaky provider themselves.
func runDirect(o options) summary {
	primary := chaos.New(primaryConfig(o))
	srv := httptest.NewServer(primary)
	defer srv.Close()
	res := drive(o, srv.URL+"/v1/chat/completions", func(i int) string { return fmt.Sprintf("Where is order %d?", i) })
	s := summarize("direct to flaky provider", res)
	s.UpstreamHit = map[string]int{"primary": int(primary.Requests())}
	return s
}

// runRouted puts SluiceRoute in front, with a healthy fallback provider.
func runRouted(o options) summary {
	primary := chaos.New(primaryConfig(o))
	fallback := chaos.New(chaos.Config{Reply: reply, FirstTokenDelay: o.firstToken, TokenDelay: time.Millisecond})
	url, stop := startRouter(o, primary, fallback, config.CacheOff)
	defer stop()
	res := drive(o, url, func(i int) string { return fmt.Sprintf("Where is order %d?", i) })
	s := summarize("through SluiceRoute", res)
	s.UpstreamHit = map[string]int{"primary": int(primary.Requests()), "fallback": int(fallback.Requests())}
	return s
}

// runCached replays a small set of prompts so most requests hit the cache.
func runCached(o options) summary {
	primary := chaos.New(chaos.Config{Reply: reply, FirstTokenDelay: o.firstToken, TokenDelay: time.Millisecond})
	fallback := chaos.New(chaos.Config{Reply: reply})
	url, stop := startRouter(o, primary, fallback, config.CacheExact)
	defer stop()
	distinct := max(o.n/10, 1)
	// Warm the cache sequentially, then measure.
	warm := o
	warm.n, warm.concurrency = distinct, 1
	drive(warm, url, func(i int) string { return fmt.Sprintf("What is the status of ticket %d?", i) })
	time.Sleep(100 * time.Millisecond) // let async write-backs land
	res := drive(o, url, func(i int) string { return fmt.Sprintf("What is the status of ticket %d?", i%distinct) })
	s := summarize("SluiceRoute cache hits", res)
	s.UpstreamHit = map[string]int{"primary": int(primary.Requests() - int64(distinct))}
	return s
}

func startRouter(o options, primary, fallback *chaos.Server, cacheMode string) (string, func()) {
	ps := httptest.NewServer(primary)
	fs := httptest.NewServer(fallback)
	cfg := config.Default()
	cfg.TTFTTimeout = o.ttft
	cfg.Providers = []config.Provider{
		{Name: "primary", BaseURL: ps.URL + "/v1", Model: "primary", InputUSDPer1M: 1, OutputUSDPer1M: 1},
		{Name: "fallback", BaseURL: fs.URL + "/v1", Model: "fallback", InputUSDPer1M: 1, OutputUSDPer1M: 1},
	}
	cfg.Tiers = config.Tiers{Fast: []string{"primary", "fallback"}, Frontier: []string{"primary", "fallback"}}
	cfg.BaselineProvider = "primary"
	// 20% failures must not trip the breaker in this scenario; the point is
	// per-request failover. Breaker behavior has its own tests.
	cfg.Breaker.FailureRatio = 0.9
	cfg.Cache.Mode = cacheMode

	var c *cache.Cache
	if cacheMode != config.CacheOff {
		c = cache.New(cfg.Cache, cache.NewMemoryStore(cfg.Cache.MaxEntries, cfg.Cache.TTL), nil)
	}
	h := proxy.New(proxy.Options{
		Config:   cfg,
		Router:   router.New(cfg.Router),
		Dialer:   &proxy.Dialer{Client: proxy.NewHTTPClient(), TTFTTimeout: cfg.TTFTTimeout, RequestTimeout: cfg.RequestTimeout},
		Breakers: breaker.NewSet(cfg.Breaker, []string{"primary", "fallback"}, nil),
		Cache:    c,
		Logger:   slog.New(slog.NewJSONHandler(io.Discard, nil)),
	})
	rs := httptest.NewServer(h.Routes())
	return rs.URL + "/v1/chat/completions", func() { rs.Close(); ps.Close(); fs.Close() }
}

// drive sends o.n streaming requests with o.concurrency workers.
func drive(o options, url string, prompt func(int) string) []result {
	client := proxy.NewHTTPClient()
	out := make([]result, o.n)
	jobs := make(chan int)
	var wg sync.WaitGroup
	for range o.concurrency {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				out[i] = stream(client, url, prompt(i), o.clientWait)
			}
		}()
	}
	for i := range o.n {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	return out
}

func stream(client *http.Client, url, prompt string, wait time.Duration) result {
	body, _ := json.Marshal(map[string]any{
		"model": "auto", "stream": true, "temperature": 0,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	firstToken := time.AfterFunc(wait, cancel)
	defer firstToken.Stop()

	start := time.Now()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(string(body)))
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return result{reason: "connection"}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return result{reason: fmt.Sprintf("http_%d", resp.StatusCode)}
	}
	var acc openai.Accumulator
	var ttft time.Duration
	events := openai.NewEventReader(resp.Body)
	for {
		ev, err := events.Next()
		if err != nil {
			if ttft == 0 {
				return result{reason: "no_first_token"}
			}
			return result{reason: "stream_cut", ttft: ttft}
		}
		if string(ev) == openai.Done {
			break
		}
		if strings.Contains(string(ev), `"error"`) {
			return result{reason: "stream_cut", ttft: ttft}
		}
		acc.Add(ev)
		if ttft == 0 && acc.Content() != "" {
			ttft = time.Since(start)
			firstToken.Stop()
		}
	}
	if acc.Content() != reply {
		return result{reason: "wrong_content", ttft: ttft}
	}
	return result{ok: true, ttft: ttft}
}

func summarize(name string, res []result) summary {
	s := summary{Scenario: name, Requests: len(res), ErrorsBy: map[string]int{}}
	var ttfts []float64
	for _, r := range res {
		if !r.ok {
			s.Errors++
			s.ErrorsBy[r.reason]++
		}
		if r.ttft > 0 {
			ttfts = append(ttfts, float64(r.ttft.Microseconds())/1000)
		}
	}
	s.ErrorRate = float64(s.Errors) / float64(len(res))
	slices.Sort(ttfts)
	s.TTFTp50Ms, s.TTFTp95Ms, s.TTFTp99Ms = pct(ttfts, 50), pct(ttfts, 95), pct(ttfts, 99)
	return s
}

func pct(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(float64(len(sorted)-1) * p / 100)
	return sorted[i]
}

func printTable(o options, rs []summary) {
	fmt.Printf("chaosbench: %d streaming requests per scenario, %d concurrent, primary fault rate %.0f%% (drop %.0f%%), TTFT deadline %v, healthy first token %v\n\n",
		o.n, o.concurrency, o.faultRate*100, o.dropRate*100, o.ttft, o.firstToken)
	fmt.Println("| Scenario | Client errors | TTFT p50 | TTFT p95 | TTFT p99 | Upstream requests |")
	fmt.Println("|---|---:|---:|---:|---:|---|")
	for _, r := range rs {
		errs := fmt.Sprintf("%d (%.1f%%)", r.Errors, r.ErrorRate*100)
		if len(r.ErrorsBy) > 0 {
			var parts []string
			for k, v := range r.ErrorsBy {
				parts = append(parts, fmt.Sprintf("%s %d", k, v))
			}
			slices.Sort(parts)
			errs += " — " + strings.Join(parts, ", ")
		}
		var ups []string
		for k, v := range r.UpstreamHit {
			ups = append(ups, fmt.Sprintf("%s %d", k, v))
		}
		slices.Sort(ups)
		fmt.Printf("| %s | %s | %.1f ms | %.1f ms | %.1f ms | %s |\n",
			r.Scenario, errs, r.TTFTp50Ms, r.TTFTp95Ms, r.TTFTp99Ms, strings.Join(ups, ", "))
	}
}
