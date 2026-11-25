// Package metrics exposes the router's Prometheus metrics.
package metrics

import (
	"net/http"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Metrics holds every collector. A nil *Metrics is valid and records nothing.
type Metrics struct {
	registry *prometheus.Registry

	requests        *prometheus.CounterVec
	ttft            *prometheus.HistogramVec
	attempts        *prometheus.CounterVec
	failovers       *prometheus.CounterVec
	midStreamErrors *prometheus.CounterVec
	tokens          *prometheus.CounterVec
	costUSD         *prometheus.CounterVec
	baselineUSD     prometheus.Counter
	savedUSD        prometheus.Counter
	cacheLookups    *prometheus.CounterVec
	routeScore      prometheus.Histogram
	breakerState    *prometheus.GaugeVec
}

// New registers all collectors on a fresh registry.
func New() *Metrics {
	reg := prometheus.NewRegistry()
	reg.MustRegister(collectors.NewGoCollector(), collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}))
	f := func(c prometheus.Collector) { reg.MustRegister(c) }

	m := &Metrics{
		registry: reg,
		requests: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_requests_total",
			Help: "Chat completion requests by serving tier, provider, cache result and status code.",
		}, []string{"tier", "provider", "cache", "status"}),
		ttft: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "sluice_ttft_seconds",
			Help:    "Time from request arrival to the first token sent to the client.",
			Buckets: []float64{.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30},
		}, []string{"tier"}),
		attempts: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_upstream_attempts_total",
			Help: "Upstream attempts by provider and outcome.",
		}, []string{"provider", "outcome"}),
		failovers: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_failovers_total",
			Help: "Requests served by a provider other than the first in their chain.",
		}, []string{"tier"}),
		midStreamErrors: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_mid_stream_errors_total",
			Help: "Streams that broke after the first byte reached the client.",
		}, []string{"provider"}),
		tokens: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_tokens_total",
			Help: "Tokens processed upstream, by provider and kind (prompt or completion).",
		}, []string{"provider", "kind"}),
		costUSD: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_cost_usd_total",
			Help: "Estimated spend at each provider's configured prices.",
		}, []string{"provider"}),
		baselineUSD: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "sluice_baseline_cost_usd_total",
			Help: "What the same traffic would have cost on the baseline provider.",
		}),
		savedUSD: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "sluice_saved_usd_total",
			Help: "Baseline cost minus actual cost.",
		}),
		cacheLookups: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "sluice_cache_lookups_total",
			Help: "Cache lookups by result (HIT, MISS, BYPASS) and hit kind or bypass reason.",
		}, []string{"result", "detail"}),
		routeScore: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "sluice_route_score",
			Help:    "Complexity scores of routed requests.",
			Buckets: prometheus.LinearBuckets(0, 0.1, 11),
		}),
		breakerState: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "sluice_breaker_state",
			Help: "Circuit breaker state per provider: 0 closed, 1 open, 2 half-open.",
		}, []string{"provider"}),
	}
	for _, c := range []prometheus.Collector{
		m.requests, m.ttft, m.attempts, m.failovers, m.midStreamErrors, m.tokens,
		m.costUSD, m.baselineUSD, m.savedUSD, m.cacheLookups, m.routeScore, m.breakerState,
	} {
		f(c)
	}
	return m
}

// Handler serves the /metrics endpoint.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.registry, promhttp.HandlerOpts{})
}

// Registry exposes the registry, for tests.
func (m *Metrics) Registry() *prometheus.Registry { return m.registry }

// Request is everything recorded about one finished request.
type Request struct {
	Tier             string
	Provider         string
	Cache            string
	CacheDetail      string
	Status           int
	TTFT             time.Duration
	Attempts         []Attempt
	Failover         bool
	MidStream        bool
	Routed           bool
	Score            float64
	PromptTokens     int
	CompletionTokens int
	CostUSD          float64
	BaselineUSD      float64
	Upstream         bool // tokens were processed by a provider, not the cache
}

// Attempt is one upstream attempt.
type Attempt struct {
	Provider string
	Outcome  string
}

// Observe records a finished request.
func (m *Metrics) Observe(r Request) {
	if m == nil {
		return
	}
	m.requests.WithLabelValues(r.Tier, r.Provider, r.Cache, statusLabel(r.Status)).Inc()
	if r.TTFT > 0 {
		m.ttft.WithLabelValues(r.Tier).Observe(r.TTFT.Seconds())
	}
	for _, a := range r.Attempts {
		m.attempts.WithLabelValues(a.Provider, a.Outcome).Inc()
	}
	if r.Failover {
		m.failovers.WithLabelValues(r.Tier).Inc()
	}
	if r.MidStream {
		m.midStreamErrors.WithLabelValues(r.Provider).Inc()
	}
	m.cacheLookups.WithLabelValues(r.Cache, r.CacheDetail).Inc()
	if r.Routed {
		m.routeScore.Observe(r.Score)
	}
	if r.Upstream {
		m.tokens.WithLabelValues(r.Provider, "prompt").Add(float64(r.PromptTokens))
		m.tokens.WithLabelValues(r.Provider, "completion").Add(float64(r.CompletionTokens))
		m.costUSD.WithLabelValues(r.Provider).Add(r.CostUSD)
	}
	if r.BaselineUSD > 0 {
		m.baselineUSD.Add(r.BaselineUSD)
		if saved := r.BaselineUSD - r.CostUSD; saved > 0 {
			m.savedUSD.Add(saved)
		}
	}
}

// BreakerState records a provider's breaker state (0 closed, 1 open, 2 half-open).
func (m *Metrics) BreakerState(provider string, state int) {
	if m == nil {
		return
	}
	m.breakerState.WithLabelValues(provider).Set(float64(state))
}

func statusLabel(code int) string {
	switch {
	case code >= 500:
		return "5xx"
	case code == 499:
		return "499"
	case code >= 400:
		return "4xx"
	default:
		return "2xx"
	}
}
