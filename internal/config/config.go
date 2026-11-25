// Package config loads and validates the SluiceRoute YAML configuration.
package config

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"regexp"
	"time"

	"gopkg.in/yaml.v3"
)

// Tier names. A request is served by exactly one tier, or by the cache.
const (
	TierFast     = "fast"
	TierFrontier = "frontier"
)

// Cache modes.
const (
	CacheOff      = "off"
	CacheExact    = "exact"
	CacheSemantic = "semantic"
)

// Cache stores.
const (
	StoreMemory = "memory"
	StoreRedis  = "redis"
)

// Config is the complete router configuration.
type Config struct {
	Listen string `yaml:"listen"`
	// TTFTTimeout is how long a streaming upstream may take to send its first token
	// before the router gives up on it and tries the next provider.
	TTFTTimeout time.Duration `yaml:"ttft_timeout"`
	// RequestTimeout bounds a whole upstream attempt for non-streaming requests.
	RequestTimeout time.Duration `yaml:"request_timeout"`
	MaxBodyBytes   int64         `yaml:"max_body_bytes"`
	// BaselineProvider is the model every request would have used without routing.
	// Savings are reported against its prices. Defaults to the first frontier provider.
	BaselineProvider string `yaml:"baseline_provider"`

	Providers []Provider `yaml:"providers"`
	Tiers     Tiers      `yaml:"tiers"`
	Router    Router     `yaml:"router"`
	Cache     Cache      `yaml:"cache"`
	Breaker   Breaker    `yaml:"breaker"`
}

// Provider is one OpenAI-compatible upstream endpoint serving one model.
type Provider struct {
	Name           string  `yaml:"name"`
	BaseURL        string  `yaml:"base_url"`
	APIKey         string  `yaml:"api_key"`
	Model          string  `yaml:"model"`
	InputUSDPer1M  float64 `yaml:"input_usd_per_1m"`
	OutputUSDPer1M float64 `yaml:"output_usd_per_1m"`
}

// Tiers lists provider names per tier, in failover order.
type Tiers struct {
	Fast     []string `yaml:"fast"`
	Frontier []string `yaml:"frontier"`
}

// Router tunes the complexity scorer.
type Router struct {
	// Threshold is the score at or above which a prompt goes to the frontier tier.
	Threshold float64 `yaml:"threshold"`
	// LongPromptTokens is the estimated prompt size that alone counts as complex.
	LongPromptTokens int `yaml:"long_prompt_tokens"`
}

// Cache configures response caching.
type Cache struct {
	Mode       string        `yaml:"mode"`
	Store      string        `yaml:"store"`
	TTL        time.Duration `yaml:"ttl"`
	MaxEntries int           `yaml:"max_entries"`
	// Similarity is the minimum cosine similarity for a semantic hit.
	Similarity float64 `yaml:"similarity"`
	// MaxTemperature: requests sampled hotter than this are never cached.
	MaxTemperature float64  `yaml:"max_temperature"`
	RedisURL       string   `yaml:"redis_url"`
	Embedder       Embedder `yaml:"embedder"`
}

// Embedder is an OpenAI-compatible /v1/embeddings endpoint.
type Embedder struct {
	BaseURL string        `yaml:"base_url"`
	APIKey  string        `yaml:"api_key"`
	Model   string        `yaml:"model"`
	Timeout time.Duration `yaml:"timeout"`
}

// Breaker configures the per-provider circuit breaker.
type Breaker struct {
	Window       time.Duration `yaml:"window"`
	MinRequests  int           `yaml:"min_requests"`
	FailureRatio float64       `yaml:"failure_ratio"`
	OpenFor      time.Duration `yaml:"open_for"`
}

// Default returns a configuration with every optional field set.
func Default() Config {
	return Config{
		Listen:         ":8080",
		TTFTTimeout:    1500 * time.Millisecond,
		RequestTimeout: 120 * time.Second,
		MaxBodyBytes:   4 << 20,
		Router: Router{
			Threshold:        0.5,
			LongPromptTokens: 1500,
		},
		Cache: Cache{
			Mode:           CacheOff,
			Store:          StoreMemory,
			TTL:            24 * time.Hour,
			MaxEntries:     10_000,
			Similarity:     0.94,
			MaxTemperature: 0.7,
			Embedder:       Embedder{Timeout: 2 * time.Second},
		},
		Breaker: Breaker{
			Window:       30 * time.Second,
			MinRequests:  5,
			FailureRatio: 0.5,
			OpenFor:      15 * time.Second,
		},
	}
}

// Load reads a YAML file, expands ${VAR} references from the environment,
// applies defaults and validates the result.
func Load(path string) (Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("read config: %w", err)
	}
	return Parse(raw)
}

// Parse is Load for an in-memory document.
func Parse(raw []byte) (Config, error) {
	cfg := Default()
	dec := yaml.NewDecoder(bytes.NewReader(expandEnv(raw)))
	dec.KnownFields(true)
	if err := dec.Decode(&cfg); err != nil {
		return Config{}, fmt.Errorf("parse config: %w", err)
	}
	if cfg.BaselineProvider == "" && len(cfg.Tiers.Frontier) > 0 {
		cfg.BaselineProvider = cfg.Tiers.Frontier[0]
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

var envRef = regexp.MustCompile(`\$\{([A-Za-z_][A-Za-z0-9_]*)\}`)

// expandEnv replaces ${VAR} with its value. A bare $ is left alone so that
// literal dollar signs in prompts or keys survive.
func expandEnv(raw []byte) []byte {
	return envRef.ReplaceAllFunc(raw, func(m []byte) []byte {
		return []byte(os.Getenv(string(envRef.FindSubmatch(m)[1])))
	})
}

// Provider returns the provider with the given name.
func (c *Config) Provider(name string) (Provider, bool) {
	for _, p := range c.Providers {
		if p.Name == name {
			return p, true
		}
	}
	return Provider{}, false
}

// Validate reports every problem in the configuration at once.
func (c *Config) Validate() error {
	var errs []error
	add := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }

	if c.TTFTTimeout <= 0 {
		add("ttft_timeout must be positive")
	}
	if c.RequestTimeout <= 0 {
		add("request_timeout must be positive")
	}
	if c.MaxBodyBytes <= 0 {
		add("max_body_bytes must be positive")
	}

	if len(c.Providers) == 0 {
		add("at least one provider is required")
	}
	seen := map[string]bool{}
	for i, p := range c.Providers {
		switch {
		case p.Name == "":
			add("providers[%d]: name is required", i)
		case seen[p.Name]:
			add("providers[%d]: duplicate name %q", i, p.Name)
		}
		seen[p.Name] = true
		if p.BaseURL == "" {
			add("provider %q: base_url is required", p.Name)
		}
		if p.Model == "" {
			add("provider %q: model is required", p.Name)
		}
		if p.InputUSDPer1M < 0 || p.OutputUSDPer1M < 0 {
			add("provider %q: prices must not be negative", p.Name)
		}
	}

	if len(c.Tiers.Fast) == 0 && len(c.Tiers.Frontier) == 0 {
		add("tiers: at least one of fast or frontier needs a provider")
	}
	for tier, names := range map[string][]string{TierFast: c.Tiers.Fast, TierFrontier: c.Tiers.Frontier} {
		for _, n := range names {
			if !seen[n] {
				add("tiers.%s: unknown provider %q", tier, n)
			}
		}
	}
	if c.BaselineProvider != "" && !seen[c.BaselineProvider] {
		add("baseline_provider: unknown provider %q", c.BaselineProvider)
	}

	if c.Router.Threshold < 0 || c.Router.Threshold > 1 {
		add("router.threshold must be between 0 and 1")
	}
	if c.Router.LongPromptTokens <= 0 {
		add("router.long_prompt_tokens must be positive")
	}

	cc := c.Cache
	switch cc.Mode {
	case CacheOff, CacheExact, CacheSemantic:
	default:
		add("cache.mode must be off, exact or semantic, got %q", cc.Mode)
	}
	if cc.Mode != CacheOff {
		switch cc.Store {
		case StoreMemory:
		case StoreRedis:
			if cc.RedisURL == "" {
				add("cache.redis_url is required when cache.store is redis")
			}
		default:
			add("cache.store must be memory or redis, got %q", cc.Store)
		}
		if cc.TTL <= 0 {
			add("cache.ttl must be positive")
		}
		if cc.MaxEntries <= 0 {
			add("cache.max_entries must be positive")
		}
	}
	if cc.Mode == CacheSemantic {
		if cc.Similarity <= 0 || cc.Similarity > 1 {
			add("cache.similarity must be in (0, 1]")
		}
		if cc.Embedder.BaseURL == "" || cc.Embedder.Model == "" {
			add("cache.embedder.base_url and cache.embedder.model are required for semantic mode")
		}
	}

	b := c.Breaker
	if b.Window <= 0 || b.OpenFor <= 0 {
		add("breaker.window and breaker.open_for must be positive")
	}
	if b.MinRequests <= 0 {
		add("breaker.min_requests must be positive")
	}
	if b.FailureRatio <= 0 || b.FailureRatio > 1 {
		add("breaker.failure_ratio must be in (0, 1]")
	}

	if len(errs) > 0 {
		return fmt.Errorf("invalid config: %w", errors.Join(errs...))
	}
	return nil
}
