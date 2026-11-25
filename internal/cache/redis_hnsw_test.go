package cache

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
)

// These tests need a Redis with vector search (Redis 8, or Redis Stack 7):
//
//	docker run -d -p 6379:6379 redis:8.2
//	SLUICE_TEST_REDIS_URL=redis://localhost:6379/0 go test ./internal/cache/
func redisStore(t *testing.T) *RedisStore {
	t.Helper()
	url := os.Getenv("SLUICE_TEST_REDIS_URL")
	if url == "" {
		t.Skip("SLUICE_TEST_REDIS_URL not set")
	}
	ns := fmt.Sprintf("sluicetest%d", time.Now().UnixNano())
	s, err := NewRedisStore(t.Context(), url, ns, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx := context.Background()
		_ = s.client.Do(ctx, "FT.DROPINDEX", s.index, "DD").Err()
		_ = s.Close()
	})
	return s
}

func TestRedisExactRoundTrip(t *testing.T) {
	s := redisStore(t)
	ctx := t.Context()
	k := KeyFor(req(t, "", user("opening hours?")))
	if e, err := s.GetExact(ctx, k.Exact); e != nil || err != nil {
		t.Fatalf("empty store returned %+v %v", e, err)
	}
	if err := s.Put(ctx, k, nil, Entry{Content: "9-5", Provider: "small"}); err != nil {
		t.Fatal(err)
	}
	e, err := s.GetExact(ctx, k.Exact)
	if err != nil || e == nil || e.Content != "9-5" {
		t.Fatalf("got %+v %v", e, err)
	}
	ttl := s.client.TTL(ctx, s.prefix+k.Exact).Val()
	if ttl <= 0 || ttl > time.Hour {
		t.Errorf("ttl = %v", ttl)
	}
}

func TestRedisSemanticThroughCache(t *testing.T) {
	s := redisStore(t)
	cfg := cacheCfg(config.CacheSemantic)
	c := New(cfg, s, &bagEmbedder{})
	ctx := t.Context()

	res, err := c.Lookup(ctx, req(t, "", user("Nearest returns nothing before the index exists")), nil)
	if err != nil || res.Status != Miss {
		t.Fatalf("lookup on an empty store: %+v %v", res, err)
	}
	res, _ = c.Lookup(ctx, req(t, "", user("how do I reset my API key")), nil)
	if err := c.Put(ctx, res, Entry{Content: "Go to settings."}); err != nil {
		t.Fatal(err)
	}
	res, err = c.Lookup(ctx, req(t, "", user("how do I reset my API key please")), nil)
	if err != nil || res.Status != Hit || res.Kind != KindSemantic {
		t.Fatalf("expected semantic hit: %+v %v", res, err)
	}
	if res.Similarity < 0.75 || res.Similarity >= 1 {
		t.Errorf("similarity = %v", res.Similarity)
	}

	other, _ := c.Lookup(ctx, req(t, "", [2]string{"system", "be brief"}, user("how do I reset my API key")), nil)
	if other.Status != Miss {
		t.Error("vector search must stay inside the namespace")
	}
}

func TestRedisIndexIsSharedAcrossReplicas(t *testing.T) {
	a := redisStore(t)
	ctx := t.Context()
	k := KeyFor(req(t, "", user("shared")))
	if err := a.Put(ctx, k, []float32{1, 0, 0}, Entry{Content: "x"}); err != nil {
		t.Fatal(err)
	}
	// A second replica on the same namespace finds the index and its dimension.
	b := &RedisStore{client: a.client, index: a.index, prefix: a.prefix, ttl: time.Hour}
	e, sim, err := b.Nearest(ctx, k.Namespace, []float32{0.9, 0.1, 0})
	if err != nil || e == nil || sim < 0.98 {
		t.Fatalf("replica lookup: %+v %v %v", e, sim, err)
	}
	if _, _, err := b.Nearest(ctx, k.Namespace, []float32{1, 0}); err == nil {
		t.Error("a dimension mismatch must be an error, not a silent miss")
	}
}

func TestEscapeTag(t *testing.T) {
	if got := escapeTag("ab-c.d"); got != `ab\-c\.d` {
		t.Errorf("got %q", got)
	}
}
