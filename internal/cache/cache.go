// Package cache stores completed answers and serves them again for identical or,
// in semantic mode, near-identical prompts.
//
// A cached answer is only reused when everything except the final user message
// is identical: same requested model, same system prompt and history, same
// sampling parameters. Only the final user message is compared by meaning. That
// keeps follow-up questions ("and in Paris?") from matching across unrelated
// conversations.
package cache

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

// Lookup outcomes, also used as the X-Sluice-Cache header value.
const (
	Hit    = "HIT"
	Miss   = "MISS"
	Bypass = "BYPASS"
)

// Hit kinds.
const (
	KindExact    = "exact"
	KindSemantic = "semantic"
)

// Entry is one cached answer.
type Entry struct {
	// Prompt is the final user message the answer was generated for.
	Prompt       string       `json:"prompt"`
	Content      string       `json:"content"`
	FinishReason string       `json:"finish_reason"`
	Model        string       `json:"model"`
	Provider     string       `json:"provider"`
	Usage        openai.Usage `json:"usage"`
	CreatedAt    time.Time    `json:"created_at"`
}

// Key identifies a request for caching.
type Key struct {
	// Namespace hashes everything that must match exactly.
	Namespace string
	// Exact hashes the namespace plus the normalized final user message.
	Exact string
	// Text is the final user message, as embedded in semantic mode.
	Text string
}

// Store persists entries. Implementations must be safe for concurrent use.
type Store interface {
	GetExact(ctx context.Context, exact string) (*Entry, error)
	// Nearest returns the most similar entry in the namespace and its cosine
	// similarity, or nil if the namespace is empty.
	Nearest(ctx context.Context, namespace string, vec []float32) (*Entry, float64, error)
	Put(ctx context.Context, key Key, vec []float32, e Entry) error
}

// Embedder turns text into a vector. Vectors are compared by cosine similarity.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// Result describes a lookup.
type Result struct {
	Status     string // Hit, Miss or Bypass
	Reason     string // why a request bypassed the cache or a near match was rejected
	Kind       string // KindExact or KindSemantic on a hit
	Similarity float64
	Entry      *Entry
	Key        Key
	// Vector is the embedding of Key.Text, reused when storing the answer.
	Vector []float32
}

// Cache combines a store with eligibility rules and, in semantic mode, an
// embedder.
type Cache struct {
	cfg      config.Cache
	store    Store
	embedder Embedder
	now      func() time.Time
}

// New returns a cache. embedder may be nil in exact mode.
func New(cfg config.Cache, store Store, embedder Embedder) *Cache {
	return &Cache{cfg: cfg, store: store, embedder: embedder, now: time.Now}
}

// Mode returns the configured mode.
func (c *Cache) Mode() string { return c.cfg.Mode }

// Eligible reports whether a request may be served from or stored in the cache,
// and if not, why.
func (c *Cache) Eligible(req *openai.ChatRequest, h http.Header) (bool, string) {
	switch {
	case c == nil || c.cfg.Mode == config.CacheOff:
		return false, "disabled"
	case noCache(h):
		return false, "cache_control"
	case req.Temperature != nil && *req.Temperature > c.cfg.MaxTemperature:
		return false, "temperature"
	case req.N != nil && *req.N > 1:
		return false, "n"
	case req.UsesTools():
		return false, "tools"
	}
	last := req.LastUserIndex()
	if last < 0 || last != len(req.Messages)-1 {
		return false, "not_user_turn"
	}
	for _, m := range req.Messages {
		if m.HasNonText() {
			return false, "non_text"
		}
	}
	if strings.TrimSpace(req.Messages[last].Text()) == "" {
		return false, "empty_prompt"
	}
	return true, ""
}

func noCache(h http.Header) bool {
	for _, v := range h.Values("Cache-Control") {
		v = strings.ToLower(v)
		if strings.Contains(v, "no-cache") || strings.Contains(v, "no-store") {
			return true
		}
	}
	return false
}

// KeyFor builds the cache key of an eligible request.
func KeyFor(req *openai.ChatRequest) Key {
	last := req.LastUserIndex()
	type msg struct {
		Role string `json:"r"`
		Name string `json:"n,omitempty"`
		Text string `json:"t"`
	}
	history := make([]msg, 0, last)
	for _, m := range req.Messages[:last] {
		history = append(history, msg{Role: m.Role, Name: m.Name, Text: m.Text()})
	}
	ns, _ := json.Marshal(struct {
		Model          string          `json:"model"`
		History        []msg           `json:"history"`
		Temperature    *float64        `json:"temperature,omitempty"`
		TopP           *float64        `json:"top_p,omitempty"`
		MaxTokens      *int            `json:"max_tokens,omitempty"`
		Seed           *int64          `json:"seed,omitempty"`
		Stop           json.RawMessage `json:"stop,omitempty"`
		ResponseFormat json.RawMessage `json:"response_format,omitempty"`
	}{req.Model, history, req.Temperature, req.TopP, req.MaxTokens, req.Seed, req.Stop, req.ResponseFormat})

	text := normalize(req.Messages[last].Text())
	namespace := hash(ns)
	return Key{
		Namespace: namespace,
		Exact:     hash([]byte(namespace + "\x00" + strings.ToLower(text))),
		Text:      text,
	}
}

func normalize(s string) string { return strings.Join(strings.Fields(s), " ") }

func hash(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:16])
}

// Lookup checks the cache for an eligible request. Store and embedder errors
// are returned with a Miss result so the caller can serve the request anyway.
func (c *Cache) Lookup(ctx context.Context, req *openai.ChatRequest, h http.Header) (Result, error) {
	if ok, reason := c.Eligible(req, h); !ok {
		return Result{Status: Bypass, Reason: reason}, nil
	}
	key := KeyFor(req)
	res := Result{Status: Miss, Key: key}

	e, err := c.store.GetExact(ctx, key.Exact)
	if err != nil {
		return res, err
	}
	if e != nil && c.fresh(e) {
		res.Status, res.Kind, res.Similarity, res.Entry = Hit, KindExact, 1, e
		return res, nil
	}
	if c.cfg.Mode != config.CacheSemantic {
		return res, nil
	}

	vec, err := c.embedder.Embed(ctx, key.Text)
	if err != nil {
		return res, err
	}
	res.Vector = vec
	e, sim, err := c.store.Nearest(ctx, key.Namespace, vec)
	if err != nil || e == nil || !c.fresh(e) {
		return res, err
	}
	res.Similarity = sim
	if sim < c.cfg.Similarity {
		return res, nil
	}
	if reason := Conflict(key.Text, e.Prompt); reason != "" {
		res.Reason = "guard:" + reason
		return res, nil
	}
	res.Status, res.Kind, res.Entry = Hit, KindSemantic, e
	return res, nil
}

// Put stores an answer for a request that missed. In semantic mode the vector
// from the lookup is reused; if the lookup could not embed, the text is
// embedded now.
func (c *Cache) Put(ctx context.Context, res Result, e Entry) error {
	if res.Status != Miss {
		return errors.New("cache: only a miss can be stored")
	}
	e.Prompt = res.Key.Text
	if e.CreatedAt.IsZero() {
		e.CreatedAt = c.now()
	}
	vec := res.Vector
	if c.cfg.Mode == config.CacheSemantic && vec == nil {
		var err error
		if vec, err = c.embedder.Embed(ctx, res.Key.Text); err != nil {
			return err
		}
	}
	return c.store.Put(ctx, res.Key, vec, e)
}

func (c *Cache) fresh(e *Entry) bool {
	return c.now().Sub(e.CreatedAt) < c.cfg.TTL
}

// Pinger is implemented by stores that can report their own health.
type Pinger interface {
	Ping(ctx context.Context) error
}

// Pinger returns the store's health check, if it has one.
func (c *Cache) Pinger() (Pinger, bool) {
	if c == nil {
		return nil, false
	}
	p, ok := c.store.(Pinger)
	return p, ok
}
