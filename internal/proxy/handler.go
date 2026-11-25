// Package proxy serves the OpenAI-compatible API: it consults the cache, routes
// the request to a tier, and forwards it down that tier's failover chain.
package proxy

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/breaker"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/cache"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/metrics"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/router"
)

// Response headers that explain how a request was served.
const (
	HeaderCache      = "X-Sluice-Cache"
	HeaderTier       = "X-Sluice-Tier"
	HeaderProvider   = "X-Sluice-Provider"
	HeaderFailover   = "X-Sluice-Failover"
	HeaderSimilarity = "X-Sluice-Similarity"
	HeaderForceTier  = "X-Sluice-Force-Tier"
	HeaderRequestID  = "X-Request-Id"
)

// TierCache is reported as the tier of a request answered from the cache.
const TierCache = "cache"

const (
	writeBackTimeout = 5 * time.Second
	cachedChunkBytes = 48
)

// Options are the handler's dependencies.
type Options struct {
	Config   config.Config
	Router   *router.Router
	Dialer   *Dialer
	Breakers *breaker.Set
	Cache    *cache.Cache     // nil disables caching
	Metrics  *metrics.Metrics // nil disables metrics
	Logger   *slog.Logger
}

// Handler serves the router's HTTP API.
type Handler struct {
	cfg      config.Config
	router   *router.Router
	dialer   *Dialer
	breakers *breaker.Set
	cache    *cache.Cache
	metrics  *metrics.Metrics
	log      *slog.Logger
	chains   map[string][]Upstream
	baseline config.Provider

	writeBacks sync.WaitGroup
}

// New builds a handler.
func New(o Options) *Handler {
	h := &Handler{
		cfg:      o.Config,
		router:   o.Router,
		dialer:   o.Dialer,
		breakers: o.Breakers,
		cache:    o.Cache,
		metrics:  o.Metrics,
		log:      o.Logger,
		chains:   map[string][]Upstream{},
	}
	if h.log == nil {
		h.log = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	for tier, names := range map[string][]string{
		config.TierFast:     o.Config.Tiers.Fast,
		config.TierFrontier: o.Config.Tiers.Frontier,
	} {
		for _, n := range names {
			p, _ := o.Config.Provider(n)
			h.chains[tier] = append(h.chains[tier], Upstream{Provider: p, Breaker: o.Breakers.Get(n)})
		}
	}
	h.baseline, _ = o.Config.Provider(o.Config.BaselineProvider)
	return h
}

// Routes returns the HTTP routes.
func (h *Handler) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", h.chat)
	mux.HandleFunc("GET /v1/models", h.models)
	mux.HandleFunc("GET /healthz", h.health)
	if h.metrics != nil {
		mux.Handle("GET /metrics", h.metrics.Handler())
	}
	return mux
}

// Wait blocks until background cache writes have finished.
func (h *Handler) Wait() { h.writeBacks.Wait() }

// record is one request's log line.
type record struct {
	start       time.Time
	id          string
	stream      bool
	cache       cache.Result
	decision    router.Decision
	provider    string
	attempts    []Attempt
	ttft        time.Duration
	usage       openai.Usage
	estimated   bool
	status      int
	midStream   bool
	clientGone  bool
	errText     string
	costUSD     float64
	baselineUSD float64
	// writeBackQueued is set once a cache write owns the slot reserved for it.
	writeBackQueued bool
}

func (h *Handler) chat(w http.ResponseWriter, r *http.Request) {
	rec := &record{start: time.Now(), id: requestID(r), status: http.StatusOK}
	w.Header().Set(HeaderRequestID, rec.id)
	defer func() { h.logRequest(rec) }()

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, h.cfg.MaxBodyBytes))
	if err != nil {
		h.fail(w, rec, http.StatusRequestEntityTooLarge, "request body too large", "invalid_request_error")
		return
	}
	req, err := openai.ParseChatRequest(body)
	if err != nil {
		h.fail(w, rec, http.StatusBadRequest, err.Error(), "invalid_request_error")
		return
	}
	rec.stream = req.Stream

	rec.cache = cache.Result{Status: cache.Bypass, Reason: "disabled"}
	if h.cache != nil {
		res, err := h.cache.Lookup(r.Context(), req, r.Header)
		if err != nil {
			h.log.Warn("cache lookup failed", "request_id", rec.id, "error", err)
		}
		rec.cache = res
		if res.Status == cache.Hit {
			h.serveCached(w, rec, res.Entry)
			return
		}
		if res.Status == cache.Miss {
			// Reserve the write-back now, so Wait covers it even if it is
			// called the moment the client has its answer.
			h.writeBacks.Add(1)
			defer func() {
				if !rec.writeBackQueued {
					h.writeBacks.Done()
				}
			}()
		}
	}

	forced := r.Header.Get(HeaderForceTier)
	if forced == "" {
		forced = req.Model
	}
	rec.decision = h.router.Route(req, forced)
	chain := h.chains[rec.decision.Tier]
	if len(chain) == 0 {
		// Only one tier is configured; it serves everything.
		for _, c := range h.chains {
			chain = c
		}
	}

	if req.Stream {
		h.serveStream(w, r, req, rec, chain)
	} else {
		h.serveComplete(w, r, req, rec, chain)
	}
}

func (h *Handler) serveStream(w http.ResponseWriter, r *http.Request, req *openai.ChatRequest, rec *record, chain []Upstream) {
	s, attempts, err := h.dialer.OpenStream(r.Context(), req, chain)
	rec.attempts = attempts
	if err != nil {
		h.upstreamFailed(w, rec, err)
		return
	}
	defer s.Close()
	rec.provider, rec.ttft = s.Provider.Name, s.TTFT

	h.setRouteHeaders(w, rec)
	openai.SetStreamHeaders(w.Header())
	w.WriteHeader(http.StatusOK)

	wantsUsage := req.WantsUsage()
	var acc openai.Accumulator
	for _, ev := range s.Prefix {
		acc.Add(ev)
		if openai.WriteEvent(w, ev) != nil {
			rec.clientGone = true
			return
		}
	}
	for {
		ev, err := s.Next()
		if err != nil {
			if r.Context().Err() != nil {
				rec.clientGone = true
				return
			}
			// Bytes are already with the client, so there is nothing to retry
			// on. Tell the client the answer is incomplete, then close.
			rec.midStream, rec.errText = true, err.Error()
			_ = openai.WriteEvent(w, openai.ErrorBody("upstream stream interrupted: "+s.Provider.Name, "upstream_error"))
			return
		}
		if string(ev) == openai.Done {
			_ = openai.WriteEvent(w, ev)
			break
		}
		acc.Add(ev)
		if !wantsUsage && openai.IsUsageOnly(ev) {
			continue // requested for cost accounting, not by the client
		}
		if openai.WriteEvent(w, ev) != nil {
			rec.clientGone = true
			return
		}
	}

	rec.usage, rec.estimated = usageOf(acc.Usage, req, acc.Content())
	h.price(rec, s.Provider)
	if acc.Cacheable() {
		h.writeBack(rec, cache.Entry{
			Content: acc.Content(), FinishReason: acc.FinishReason, Model: acc.Model,
			Provider: s.Provider.Name, Usage: rec.usage,
		})
	}
}

func (h *Handler) serveComplete(w http.ResponseWriter, r *http.Request, req *openai.ChatRequest, rec *record, chain []Upstream) {
	resp, attempts, err := h.dialer.Complete(r.Context(), req, chain)
	rec.attempts = attempts
	if err != nil {
		h.upstreamFailed(w, rec, err)
		return
	}
	rec.provider, rec.ttft = resp.Provider.Name, resp.Latency

	h.setRouteHeaders(w, rec)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(resp.Body)

	var c openai.ChatCompletion
	_ = json.Unmarshal(resp.Body, &c)
	content := ""
	if len(c.Choices) > 0 {
		content = c.Choices[0].Message.Content
	}
	rec.usage, rec.estimated = usageOf(c.Usage, req, content)
	h.price(rec, resp.Provider)
	if len(c.Choices) == 1 && c.Choices[0].FinishReason == "stop" && content != "" &&
		len(c.Choices[0].Message.ToolCalls) == 0 {
		h.writeBack(rec, cache.Entry{
			Content: content, FinishReason: "stop", Model: c.Model,
			Provider: resp.Provider.Name, Usage: rec.usage,
		})
	}
}

func (h *Handler) serveCached(w http.ResponseWriter, rec *record, e *cache.Entry) {
	rec.provider = e.Provider
	rec.usage = e.Usage
	rec.baselineUSD = cost(h.baseline, e.Usage)
	w.Header().Set(HeaderCache, cache.Hit)
	w.Header().Set(HeaderTier, TierCache)
	w.Header().Set(HeaderProvider, e.Provider)
	w.Header().Set(HeaderFailover, "false")
	w.Header().Set(HeaderSimilarity, fmt.Sprintf("%.4f", rec.cache.Similarity))

	id := "chatcmpl-cache-" + randomHex(12)
	created := time.Now().Unix()
	if !rec.stream {
		w.Header().Set("Content-Type", "application/json")
		usage := e.Usage
		_ = json.NewEncoder(w).Encode(openai.ChatCompletion{
			ID: id, Object: "chat.completion", Created: created, Model: e.Model,
			Choices: []openai.Choice{{
				Message:      openai.ResponseMessage{Role: "assistant", Content: e.Content},
				FinishReason: e.FinishReason,
			}},
			Usage: &usage,
		})
		rec.ttft = time.Since(rec.start)
		return
	}
	openai.SetStreamHeaders(w.Header())
	w.WriteHeader(http.StatusOK)
	for i, c := range openai.StreamChunks(id, e.Model, created, e.Content, e.FinishReason, cachedChunkBytes) {
		if openai.WriteEvent(w, c) != nil {
			rec.clientGone = true
			return
		}
		if i == 1 {
			rec.ttft = time.Since(rec.start)
		}
	}
	_ = openai.WriteEvent(w, []byte(openai.Done))
}

func (h *Handler) writeBack(rec *record, e cache.Entry) {
	if h.cache == nil || rec.cache.Status != cache.Miss {
		return
	}
	res := rec.cache
	rec.writeBackQueued = true
	go func() {
		defer h.writeBacks.Done()
		ctx, cancel := context.WithTimeout(context.Background(), writeBackTimeout)
		defer cancel()
		if err := h.cache.Put(ctx, res, e); err != nil {
			h.log.Warn("cache write failed", "request_id", rec.id, "error", err)
		}
	}()
}

func (h *Handler) setRouteHeaders(w http.ResponseWriter, rec *record) {
	w.Header().Set(HeaderCache, rec.cache.Status)
	w.Header().Set(HeaderTier, rec.decision.Tier)
	w.Header().Set(HeaderProvider, rec.provider)
	w.Header().Set(HeaderFailover, fmt.Sprint(len(rec.attempts) > 1))
}

func (h *Handler) upstreamFailed(w http.ResponseWriter, rec *record, err error) {
	var ce *ClientError
	switch {
	case errors.As(err, &ce):
		rec.status, rec.provider, rec.errText = ce.Status, ce.Provider, err.Error()
		h.setRouteHeaders(w, rec)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(ce.Status)
		_, _ = w.Write(ce.Body)
	case errors.Is(err, context.Canceled):
		rec.clientGone, rec.status = true, 499
	default:
		parts := make([]string, len(rec.attempts))
		for i, a := range rec.attempts {
			parts[i] = a.Provider + ": " + a.Outcome
		}
		h.setRouteHeaders(w, rec)
		h.fail(w, rec, http.StatusServiceUnavailable,
			"all upstream providers failed ("+strings.Join(parts, ", ")+")", "upstream_error")
	}
}

func (h *Handler) fail(w http.ResponseWriter, rec *record, status int, msg, kind string) {
	rec.status, rec.errText = status, msg
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(openai.ErrorBody(msg, kind))
}

func (h *Handler) price(rec *record, p config.Provider) {
	rec.costUSD = cost(p, rec.usage)
	rec.baselineUSD = cost(h.baseline, rec.usage)
}

// cost prices usage at a provider's rates.
func cost(p config.Provider, u openai.Usage) float64 {
	return (float64(u.PromptTokens)*p.InputUSDPer1M + float64(u.CompletionTokens)*p.OutputUSDPer1M) / 1e6
}

// usageOf returns reported usage, or an estimate when the upstream sent none.
func usageOf(u *openai.Usage, req *openai.ChatRequest, completion string) (openai.Usage, bool) {
	if u != nil && u.TotalTokens > 0 {
		return *u, false
	}
	var est openai.Usage
	for _, m := range req.Messages {
		est.PromptTokens += openai.EstimateTokens(m.Text())
	}
	est.CompletionTokens = openai.EstimateTokens(completion)
	est.TotalTokens = est.PromptTokens + est.CompletionTokens
	return est, true
}

func (h *Handler) logRequest(rec *record) {
	outcomes := make([]string, len(rec.attempts))
	for i, a := range rec.attempts {
		outcomes[i] = a.Provider + ":" + a.Outcome
	}
	tier := rec.decision.Tier
	if rec.cache.Status == cache.Hit {
		tier = TierCache
	}
	attrs := []any{
		"request_id", rec.id,
		"status", rec.status,
		"stream", rec.stream,
		"cache", rec.cache.Status,
		"tier", tier,
		"provider", rec.provider,
		"attempts", outcomes,
		"ttft_ms", rec.ttft.Milliseconds(),
		"latency_ms", time.Since(rec.start).Milliseconds(),
		"prompt_tokens", rec.usage.PromptTokens,
		"completion_tokens", rec.usage.CompletionTokens,
		"usage_estimated", rec.estimated,
		"cost_usd", rec.costUSD,
		"baseline_usd", rec.baselineUSD,
	}
	if rec.cache.Reason != "" {
		attrs = append(attrs, "cache_reason", rec.cache.Reason)
	}
	if rec.cache.Similarity > 0 {
		attrs = append(attrs, "similarity", rec.cache.Similarity)
	}
	if rec.decision.Tier != "" {
		attrs = append(attrs, "score", rec.decision.Score, "reasons", rec.decision.Reasons)
	}
	if rec.midStream {
		attrs = append(attrs, "mid_stream_error", true)
	}
	if rec.clientGone {
		attrs = append(attrs, "client_gone", true)
	}
	if rec.errText != "" {
		attrs = append(attrs, "error", rec.errText)
	}
	level := slog.LevelInfo
	if rec.status >= 500 || rec.midStream {
		level = slog.LevelWarn
	}
	h.log.Log(context.Background(), level, "request", attrs...)

	detail := rec.cache.Reason
	if rec.cache.Status == cache.Hit {
		detail = rec.cache.Kind
	}
	attempts := make([]metrics.Attempt, len(rec.attempts))
	for i, a := range rec.attempts {
		attempts[i] = metrics.Attempt{Provider: a.Provider, Outcome: a.Outcome}
	}
	h.metrics.Observe(metrics.Request{
		Tier:             tier,
		Provider:         rec.provider,
		Cache:            rec.cache.Status,
		CacheDetail:      detail,
		Status:           rec.status,
		TTFT:             rec.ttft,
		Attempts:         attempts,
		Failover:         rec.provider != "" && len(rec.attempts) > 1,
		MidStream:        rec.midStream,
		Routed:           rec.decision.Tier != "" && !rec.decision.Forced,
		Score:            rec.decision.Score,
		PromptTokens:     rec.usage.PromptTokens,
		CompletionTokens: rec.usage.CompletionTokens,
		CostUSD:          rec.costUSD,
		BaselineUSD:      rec.baselineUSD,
		Upstream:         rec.cache.Status != cache.Hit && rec.provider != "",
	})
}

func (h *Handler) models(w http.ResponseWriter, _ *http.Request) {
	type model struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		OwnedBy string `json:"owned_by"`
	}
	data := []model{{"auto", "model", "sluiceroute"}}
	for _, t := range []string{config.TierFast, config.TierFrontier} {
		if len(h.chains[t]) > 0 {
			data = append(data, model{t, "model", "sluiceroute"})
		}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
}

func (h *Handler) health(w http.ResponseWriter, r *http.Request) {
	providers := map[string]string{}
	for _, p := range h.cfg.Providers {
		providers[p.Name] = h.breakers.Get(p.Name).State().String()
	}
	status, code := "ok", http.StatusOK
	if p, ok := h.cache.Pinger(); ok {
		if err := p.Ping(r.Context()); err != nil {
			status, code = "cache unavailable: "+err.Error(), http.StatusServiceUnavailable
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"status": status, "providers": providers})
}

func requestID(r *http.Request) string {
	if id := r.Header.Get(HeaderRequestID); id != "" && len(id) <= 128 {
		return id
	}
	return randomHex(8)
}

func randomHex(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}
