package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/breaker"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/cache"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/chaos"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/metrics"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/router"
)

type env struct {
	small, large, backup *chaos.Server
	handler              *Handler
	server               *httptest.Server
}

func newEnv(t *testing.T, cacheMode string) *env {
	t.Helper()
	e := &env{}
	cfg := config.Default()
	cfg.TTFTTimeout = 150 * time.Millisecond
	cfg.RequestTimeout = 2 * time.Second
	for _, p := range []struct {
		name string
		srv  **chaos.Server
		in   float64
		out  float64
	}{
		{"small", &e.small, 0.1, 0.4},
		{"large", &e.large, 3, 15},
		{"backup", &e.backup, 2, 10},
	} {
		*p.srv = chaos.New(chaos.Config{Reply: "answer from " + p.name})
		s := httptest.NewServer(*p.srv)
		t.Cleanup(s.Close)
		cfg.Providers = append(cfg.Providers, config.Provider{
			Name: p.name, BaseURL: s.URL + "/v1", Model: p.name + "-model",
			InputUSDPer1M: p.in, OutputUSDPer1M: p.out,
		})
	}
	cfg.Tiers = config.Tiers{Fast: []string{"small", "backup"}, Frontier: []string{"large", "backup"}}
	cfg.BaselineProvider = "large"
	cfg.Cache.Mode = cacheMode
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}

	var c *cache.Cache
	if cacheMode != config.CacheOff {
		c = cache.New(cfg.Cache, cache.NewMemoryStore(100, time.Hour), nil)
	}
	e.handler = New(Options{
		Config:   cfg,
		Router:   router.New(cfg.Router),
		Dialer:   &Dialer{Client: NewHTTPClient(), TTFTTimeout: cfg.TTFTTimeout, RequestTimeout: cfg.RequestTimeout},
		Breakers: breaker.NewSet(cfg.Breaker, []string{"small", "large", "backup"}, nil),
		Cache:    c,
		Metrics:  metrics.New(),
	})
	e.server = httptest.NewServer(e.handler.Routes())
	t.Cleanup(e.server.Close)
	return e
}

func (e *env) get(t *testing.T, path string) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(t.Context(), http.MethodGet, e.server.URL+path, http.NoBody)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func (e *env) post(t *testing.T, body string, header ...string) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(t.Context(), http.MethodPost, e.server.URL+"/v1/chat/completions", strings.NewReader(body))
	for i := 0; i+1 < len(header); i += 2 {
		req.Header.Set(header[i], header[i+1])
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func body(prompt string, stream bool) string {
	b, _ := json.Marshal(map[string]any{
		"model": "auto", "stream": stream,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	})
	return string(b)
}

const (
	easy = "What are your opening hours?"
	hard = "Implement a lock-free queue in Go and analyze the trade-offs step by step."
)

// readSSE returns the streamed content, whether [DONE] arrived, and any error event.
func readSSE(t *testing.T, resp *http.Response) (content string, done bool, errEvent string) {
	t.Helper()
	defer resp.Body.Close()
	var acc openai.Accumulator
	r := openai.NewEventReader(resp.Body)
	for {
		d, err := r.Next()
		if err != nil {
			return acc.Content(), false, errEvent
		}
		if string(d) == openai.Done {
			return acc.Content(), true, errEvent
		}
		if bytes.Contains(d, []byte(`"error"`)) {
			errEvent = string(d)
			continue
		}
		acc.Add(d)
	}
}

func completionContent(t *testing.T, resp *http.Response) string {
	t.Helper()
	defer resp.Body.Close()
	var c openai.ChatCompletion
	if err := json.NewDecoder(resp.Body).Decode(&c); err != nil {
		t.Fatal(err)
	}
	return c.Choices[0].Message.Content
}

func TestRoutesEasyAndHardPrompts(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	resp := e.post(t, body(easy, true))
	if resp.Header.Get(HeaderTier) != config.TierFast || resp.Header.Get(HeaderProvider) != "small" {
		t.Errorf("easy prompt: tier=%s provider=%s", resp.Header.Get(HeaderTier), resp.Header.Get(HeaderProvider))
	}
	if got, done, _ := readSSE(t, resp); got != "answer from small" || !done {
		t.Errorf("stream: %q done=%v", got, done)
	}

	resp = e.post(t, body(hard, false))
	if resp.Header.Get(HeaderTier) != config.TierFrontier || resp.Header.Get(HeaderProvider) != "large" {
		t.Errorf("hard prompt: tier=%s provider=%s", resp.Header.Get(HeaderTier), resp.Header.Get(HeaderProvider))
	}
	if got := completionContent(t, resp); got != "answer from large" {
		t.Errorf("completion: %q", got)
	}
}

func TestForceTier(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	resp := e.post(t, body(easy, false), HeaderForceTier, config.TierFrontier)
	resp.Body.Close()
	if resp.Header.Get(HeaderProvider) != "large" {
		t.Errorf("forced frontier went to %s", resp.Header.Get(HeaderProvider))
	}
	resp = e.post(t, strings.Replace(body(hard, false), `"auto"`, `"fast"`, 1))
	resp.Body.Close()
	if resp.Header.Get(HeaderProvider) != "small" {
		t.Errorf("model=fast went to %s", resp.Header.Get(HeaderProvider))
	}
}

func TestStreamFailoverIsInvisibleToClient(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	e.small.Script(chaos.RateLimit)
	resp := e.post(t, body(easy, true))
	if resp.StatusCode != http.StatusOK || resp.Header.Get(HeaderFailover) != "true" ||
		resp.Header.Get(HeaderProvider) != "backup" {
		t.Fatalf("status=%d headers=%v", resp.StatusCode, resp.Header)
	}
	if got, done, ev := readSSE(t, resp); got != "answer from backup" || !done || ev != "" {
		t.Errorf("client saw %q done=%v err=%q", got, done, ev)
	}
}

func TestMidStreamDropEndsWithErrorEvent(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	e.small.Script(chaos.Drop)
	resp := e.post(t, body(easy, true)) //nolint:bodyclose // readSSE closes it
	_, done, ev := readSSE(t, resp)
	if done || !strings.Contains(ev, "interrupted") {
		t.Errorf("done=%v error event=%q", done, ev)
	}
	if e.backup.Requests() != 0 {
		t.Error("no retry once bytes have been sent")
	}
}

func TestAllProvidersFail(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	e.small.Script(chaos.ServerError)
	e.backup.Script(chaos.RateLimit)
	resp := e.post(t, body(easy, true))
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(string(b), "small: bad_status") {
		t.Errorf("status=%d body=%s", resp.StatusCode, b)
	}
	if resp.Header.Get("Content-Type") != "application/json" {
		t.Error("errors before the first byte must be plain JSON, not SSE")
	}
}

func TestCacheHitStreamsAndCompletes(t *testing.T) {
	e := newEnv(t, config.CacheExact)
	resp := e.post(t, body(easy, true))
	if resp.Header.Get(HeaderCache) != cache.Miss {
		t.Fatalf("first request should miss, got %s", resp.Header.Get(HeaderCache))
	}
	readSSE(t, resp)
	e.handler.Wait()

	resp = e.post(t, body(easy, true))
	if resp.Header.Get(HeaderCache) != cache.Hit || resp.Header.Get(HeaderTier) != TierCache {
		t.Fatalf("second request should hit: %v", resp.Header)
	}
	if got, done, _ := readSSE(t, resp); got != "answer from small" || !done {
		t.Errorf("cached stream: %q done=%v", got, done)
	}

	resp = e.post(t, body(easy, false))
	if got := completionContent(t, resp); got != "answer from small" || resp.Header.Get(HeaderCache) != cache.Hit {
		t.Errorf("cached completion: %q", got)
	}
	if e.small.Requests() != 1 {
		t.Errorf("upstream called %d times, want 1", e.small.Requests())
	}
}

func TestCacheBypassHeader(t *testing.T) {
	e := newEnv(t, config.CacheExact)
	resp := e.post(t, body(easy, false), "Cache-Control", "no-cache")
	resp.Body.Close()
	if resp.Header.Get(HeaderCache) != cache.Bypass {
		t.Errorf("got %s", resp.Header.Get(HeaderCache))
	}
	e.handler.Wait()
	resp = e.post(t, body(easy, false))
	resp.Body.Close()
	if resp.Header.Get(HeaderCache) != cache.Miss {
		t.Error("a bypassed request must not be stored")
	}
}

func TestBadRequest(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	resp := e.post(t, `{"model":"auto"`)
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(b), "invalid_request_error") {
		t.Errorf("status=%d body=%s", resp.StatusCode, b)
	}
	if e.small.Requests()+e.large.Requests() != 0 {
		t.Error("invalid requests must not reach a provider")
	}
}

func TestRequestID(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	resp := e.post(t, body(easy, false), HeaderRequestID, "abc-123")
	resp.Body.Close()
	if resp.Header.Get(HeaderRequestID) != "abc-123" {
		t.Errorf("request id not echoed: %q", resp.Header.Get(HeaderRequestID))
	}
}

func TestHealthAndModels(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	resp := e.get(t, "/healthz")
	var health struct {
		Status    string            `json:"status"`
		Providers map[string]string `json:"providers"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&health)
	resp.Body.Close()
	if health.Status != "ok" || health.Providers["small"] != "closed" {
		t.Errorf("health = %+v", health)
	}

	resp = e.get(t, "/v1/models")
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	for _, id := range []string{`"auto"`, `"fast"`, `"frontier"`} {
		if !strings.Contains(string(b), id) {
			t.Errorf("models list missing %s: %s", id, b)
		}
	}
}

func TestCost(t *testing.T) {
	p := config.Provider{InputUSDPer1M: 3, OutputUSDPer1M: 15}
	got := cost(p, openai.Usage{PromptTokens: 1_000_000, CompletionTokens: 100_000})
	if got < 4.4999 || got > 4.5001 {
		t.Errorf("cost = %v, want 4.5", got)
	}
}

func TestUsageChunkOnlyWhenRequested(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	count := func(b string) int {
		resp := e.post(t, b)
		defer resp.Body.Close()
		n := 0
		r := openai.NewEventReader(resp.Body)
		for {
			d, err := r.Next()
			if err != nil || string(d) == openai.Done {
				return n
			}
			if openai.IsUsageOnly(d) {
				n++
			}
		}
	}
	if n := count(body(easy, true)); n != 0 {
		t.Errorf("client did not ask for usage but got %d usage chunks", n)
	}
	withUsage := strings.Replace(body(easy, true), `"stream":true`, `"stream":true,"stream_options":{"include_usage":true}`, 1)
	if n := count(withUsage); n != 1 {
		t.Errorf("client asked for usage, got %d usage chunks", n)
	}
}

func TestMetricsEndpoint(t *testing.T) {
	e := newEnv(t, config.CacheOff)
	e.small.Script(chaos.RateLimit)
	resp := e.post(t, body(easy, false))
	resp.Body.Close()
	resp = e.get(t, "/metrics")
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	for _, want := range []string{
		`sluice_failovers_total{tier="fast"} 1`,
		`sluice_upstream_attempts_total{outcome="bad_status",provider="small"} 1`,
		"sluice_saved_usd_total",
	} {
		if !strings.Contains(string(b), want) {
			t.Errorf("metrics missing %q", want)
		}
	}
}
