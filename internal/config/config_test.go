package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const minimal = `
providers:
  - name: small
    base_url: http://localhost:11434/v1
    model: qwen3:1.7b
  - name: large
    base_url: http://localhost:11434/v1
    model: qwen3:14b
    input_usd_per_1m: 3
    output_usd_per_1m: 15
tiers:
  fast: [small, large]
  frontier: [large]
`

func TestParseAppliesDefaults(t *testing.T) {
	cfg, err := Parse([]byte(minimal))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Listen != ":8080" || cfg.TTFTTimeout != 1500*time.Millisecond {
		t.Errorf("defaults not applied: listen=%q ttft=%v", cfg.Listen, cfg.TTFTTimeout)
	}
	if cfg.BaselineProvider != "large" {
		t.Errorf("baseline should default to the first frontier provider, got %q", cfg.BaselineProvider)
	}
	if cfg.Cache.Mode != CacheOff {
		t.Errorf("cache should be off by default, got %q", cfg.Cache.Mode)
	}
	p, ok := cfg.Provider("large")
	if !ok || p.OutputUSDPer1M != 15 {
		t.Errorf("provider lookup failed: %+v %v", p, ok)
	}
}

func TestParseDurationsAndEnv(t *testing.T) {
	t.Setenv("SLUICE_TEST_KEY", "sk-test")
	doc := minimal + `
ttft_timeout: 800ms
cache:
  mode: exact
  ttl: 1h
`
	doc = strings.Replace(doc, "model: qwen3:14b", "model: qwen3:14b\n    api_key: ${SLUICE_TEST_KEY}", 1)
	cfg, err := Parse([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.TTFTTimeout != 800*time.Millisecond || cfg.Cache.TTL != time.Hour {
		t.Errorf("durations: ttft=%v ttl=%v", cfg.TTFTTimeout, cfg.Cache.TTL)
	}
	if p, _ := cfg.Provider("large"); p.APIKey != "sk-test" {
		t.Errorf("env not expanded: %q", p.APIKey)
	}
}

func TestBareDollarIsKept(t *testing.T) {
	got := string(expandEnv([]byte("key: $abc and ${UNSET_SLUICE_VAR}")))
	if got != "key: $abc and " {
		t.Errorf("got %q", got)
	}
}

func TestValidateReportsAllErrors(t *testing.T) {
	doc := `
providers:
  - name: a
    base_url: http://x
    model: m
  - name: a
    model: m
tiers:
  fast: [missing]
router:
  threshold: 2
cache:
  mode: semantic
  store: redis
`
	_, err := Parse([]byte(doc))
	if err == nil {
		t.Fatal("expected an error")
	}
	for _, want := range []string{
		`duplicate name "a"`,
		"base_url is required",
		`unknown provider "missing"`,
		"router.threshold",
		"redis_url is required",
		"embedder.base_url",
	} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error does not mention %q:\n%v", want, err)
		}
	}
}

func TestUnknownFieldIsRejected(t *testing.T) {
	_, err := Parse([]byte(minimal + "\ntimeout_ttft: 1s\n"))
	if err == nil || !strings.Contains(err.Error(), "timeout_ttft") {
		t.Errorf("expected unknown field error, got %v", err)
	}
}

func TestShippedConfigsAreValid(t *testing.T) {
	t.Setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
	for _, name := range []string{"config.example.yaml", "config.docker.yaml"} {
		path := filepath.Join("..", "..", "configs", name)
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("%s missing: %v", name, err)
		}
		if _, err := Load(path); err != nil {
			t.Errorf("%s must be valid: %v", name, err)
		}
	}
}
