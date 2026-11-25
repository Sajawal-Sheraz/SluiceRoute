package metrics

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
)

func TestObserve(t *testing.T) {
	m := New()
	m.Observe(Request{
		Tier: "fast", Provider: "small", Cache: "MISS", Status: 200,
		TTFT:     120 * time.Millisecond,
		Attempts: []Attempt{{"primary", "ttft_timeout"}, {"small", "ok"}},
		Failover: true, Routed: true, Score: 0.2,
		PromptTokens: 100, CompletionTokens: 50,
		CostUSD: 0.001, BaselineUSD: 0.004, Upstream: true,
	})
	m.Observe(Request{Tier: "cache", Provider: "small", Cache: "HIT", CacheDetail: "semantic", Status: 200, BaselineUSD: 0.004})

	if got := testutil.ToFloat64(m.savedUSD); got < 0.0069 || got > 0.0071 {
		t.Errorf("saved = %v, want 0.007", got)
	}
	if got := testutil.ToFloat64(m.failovers.WithLabelValues("fast")); got != 1 {
		t.Errorf("failovers = %v", got)
	}
	if got := testutil.ToFloat64(m.attempts.WithLabelValues("primary", "ttft_timeout")); got != 1 {
		t.Errorf("attempts = %v", got)
	}
	if got := testutil.ToFloat64(m.tokens.WithLabelValues("small", "completion")); got != 50 {
		t.Errorf("completion tokens = %v", got)
	}
	if got := testutil.ToFloat64(m.cacheLookups.WithLabelValues("HIT", "semantic")); got != 1 {
		t.Errorf("cache hits = %v", got)
	}
}

func TestNilMetricsIsNoop(t *testing.T) {
	var m *Metrics
	m.Observe(Request{Tier: "fast"})
	m.BreakerState("x", 1)
}

func TestHandlerExposition(t *testing.T) {
	m := New()
	m.BreakerState("small", 1)
	m.Observe(Request{Tier: "fast", Provider: "small", Cache: "BYPASS", CacheDetail: "tools", Status: 503})
	rec := httptest.NewRecorder()
	m.Handler().ServeHTTP(rec, httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/metrics", http.NoBody))
	body, _ := io.ReadAll(rec.Body)
	for _, want := range []string{
		`sluice_breaker_state{provider="small"} 1`,
		`sluice_requests_total{cache="BYPASS",provider="small",status="5xx",tier="fast"} 1`,
		"go_goroutines",
	} {
		if !strings.Contains(string(body), want) {
			t.Errorf("exposition missing %q", want)
		}
	}
}
