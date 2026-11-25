package cache

import (
	"context"
	"encoding/json"
	"errors"
	"hash/fnv"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

// bagEmbedder hashes words into a small vector: prompts sharing most words
// score high, which is enough to exercise the semantic path deterministically.
type bagEmbedder struct {
	calls int
	err   error
}

func (b *bagEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	b.calls++
	if b.err != nil {
		return nil, b.err
	}
	v := make([]float32, 64)
	for _, w := range strings.Fields(strings.ToLower(text)) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(strings.Trim(w, "?.!,")))
		v[h.Sum32()%64]++
	}
	return v, nil
}

func cacheCfg(mode string) config.Cache {
	c := config.Default().Cache
	c.Mode = mode
	c.Similarity = 0.75
	return c
}

func req(t testing.TB, extra string, msgs ...[2]string) *openai.ChatRequest {
	t.Helper()
	ms := make([]map[string]string, len(msgs))
	for i, m := range msgs {
		ms[i] = map[string]string{"role": m[0], "content": m[1]}
	}
	b, _ := json.Marshal(map[string]any{"model": "auto", "messages": ms})
	if extra != "" {
		b = []byte(strings.TrimSuffix(string(b), "}") + "," + extra + "}")
	}
	r, err := openai.ParseChatRequest(b)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func user(s string) [2]string { return [2]string{"user", s} }

func TestEligibility(t *testing.T) {
	c := New(cacheCfg(config.CacheExact), NewMemoryStore(10, time.Hour), nil)
	cases := []struct {
		name   string
		r      *openai.ChatRequest
		header http.Header
		reason string
	}{
		{"plain", req(t, "", user("hi")), nil, ""},
		{"cool temperature", req(t, `"temperature":0.2`, user("hi")), nil, ""},
		{"hot temperature", req(t, `"temperature":1.0`, user("hi")), nil, "temperature"},
		{"n", req(t, `"n":2`, user("hi")), nil, "n"},
		{"tools", req(t, `"tools":[{"type":"function"}]`, user("hi")), nil, "tools"},
		{"no-cache", req(t, "", user("hi")), http.Header{"Cache-Control": {"no-cache"}}, "cache_control"},
		{"tool turn", req(t, "", user("hi"), [2]string{"tool", "{}"}), nil, "not_user_turn"},
		{"blank", req(t, "", user("   ")), nil, "empty_prompt"},
	}
	for _, tc := range cases {
		ok, reason := c.Eligible(tc.r, tc.header)
		if reason != tc.reason || ok != (tc.reason == "") {
			t.Errorf("%s: got (%v, %q), want reason %q", tc.name, ok, reason, tc.reason)
		}
	}
	if ok, reason := New(cacheCfg(config.CacheOff), nil, nil).Eligible(req(t, "", user("hi")), nil); ok || reason != "disabled" {
		t.Error("off mode must bypass")
	}
}

func TestKeyFor(t *testing.T) {
	sys := [2]string{"system", "You are a support bot."}
	a := KeyFor(req(t, "", sys, user("How do I   reset my password?")))
	b := KeyFor(req(t, "", sys, user("how do i reset my password?")))
	if a.Exact != b.Exact {
		t.Error("case and whitespace must not change the exact key")
	}
	c := KeyFor(req(t, "", [2]string{"system", "You are a pirate."}, user("How do I reset my password?")))
	if c.Namespace == a.Namespace {
		t.Error("a different system prompt must change the namespace")
	}
	d := KeyFor(req(t, `"max_tokens":5`, sys, user("How do I reset my password?")))
	if d.Namespace == a.Namespace {
		t.Error("different sampling parameters must change the namespace")
	}
	e := KeyFor(req(t, "", sys, user("Reset password"), [2]string{"assistant", "Which account?"}, user("The admin one")))
	f := KeyFor(req(t, "", sys, user("Delete account"), [2]string{"assistant", "Which account?"}, user("The admin one")))
	if e.Namespace == f.Namespace {
		t.Error("the same follow-up in different conversations must not share a namespace")
	}
}

func TestExactHitAndTTL(t *testing.T) {
	store := NewMemoryStore(10, time.Hour)
	c := New(cacheCfg(config.CacheExact), store, nil)
	now := time.Unix(1_700_000_000, 0)
	c.now, store.now = func() time.Time { return now }, func() time.Time { return now }
	ctx := context.Background()

	r := req(t, "", user("What are your opening hours?"))
	res, err := c.Lookup(ctx, r, nil)
	if err != nil || res.Status != Miss {
		t.Fatalf("first lookup: %+v %v", res, err)
	}
	if err := c.Put(ctx, res, Entry{Content: "9 to 5", FinishReason: "stop"}); err != nil {
		t.Fatal(err)
	}
	res, _ = c.Lookup(ctx, req(t, "", user("what are your opening   hours?")), nil)
	if res.Status != Hit || res.Kind != KindExact || res.Entry.Content != "9 to 5" {
		t.Fatalf("expected exact hit: %+v", res)
	}
	now = now.Add(2 * time.Hour)
	if res, _ = c.Lookup(ctx, r, nil); res.Status != Miss {
		t.Error("expired entries must miss")
	}
	if store.Len() != 0 {
		t.Error("expired entry should be evicted on read")
	}
}

func TestLRUEviction(t *testing.T) {
	store := NewMemoryStore(2, time.Hour)
	ctx := context.Background()
	put := func(text string) Key {
		k := KeyFor(req(t, "", user(text)))
		_ = store.Put(ctx, k, nil, Entry{Content: text, CreatedAt: time.Now()})
		return k
	}
	a, b := put("a"), put("b")
	_, _ = store.GetExact(ctx, a.Exact) // a is now most recent
	put("c")
	if e, _ := store.GetExact(ctx, b.Exact); e != nil {
		t.Error("least recently used entry should be evicted")
	}
	if e, _ := store.GetExact(ctx, a.Exact); e == nil {
		t.Error("recently used entry should survive")
	}
}

func TestSemanticHit(t *testing.T) {
	emb := &bagEmbedder{}
	c := New(cacheCfg(config.CacheSemantic), NewMemoryStore(10, time.Hour), emb)
	ctx := context.Background()

	res, _ := c.Lookup(ctx, req(t, "", user("how do I reset my API key")), nil)
	if err := c.Put(ctx, res, Entry{Content: "Go to settings."}); err != nil {
		t.Fatal(err)
	}
	if emb.calls != 1 {
		t.Errorf("the lookup vector should be reused for the write, embed calls = %d", emb.calls)
	}
	res, _ = c.Lookup(ctx, req(t, "", user("how do I reset my API key please")), nil)
	if res.Status != Hit || res.Kind != KindSemantic || res.Similarity >= 1 {
		t.Fatalf("expected semantic hit: %+v", res)
	}
	res, _ = c.Lookup(ctx, req(t, "", user("what is the weather in Lisbon")), nil)
	if res.Status != Miss {
		t.Errorf("unrelated prompt must miss: %+v", res)
	}
}

func TestSemanticGuardRejectsNearMiss(t *testing.T) {
	c := New(cacheCfg(config.CacheSemantic), NewMemoryStore(10, time.Hour), &bagEmbedder{})
	ctx := context.Background()
	res, _ := c.Lookup(ctx, req(t, "", user("show revenue for Q3 2026")), nil)
	_ = c.Put(ctx, res, Entry{Content: "Q3: $4M"})
	res, _ = c.Lookup(ctx, req(t, "", user("show revenue for Q4 2026")), nil)
	if res.Status != Miss || res.Reason != "guard:numbers" {
		t.Errorf("Q3 vs Q4 must not hit: %+v", res)
	}
}

func TestSemanticNamespaceIsolation(t *testing.T) {
	c := New(cacheCfg(config.CacheSemantic), NewMemoryStore(10, time.Hour), &bagEmbedder{})
	ctx := context.Background()
	res, _ := c.Lookup(ctx, req(t, "", [2]string{"system", "Answer in French."}, user("what is the capital of Peru")), nil)
	_ = c.Put(ctx, res, Entry{Content: "Lima (en français)"})
	res, _ = c.Lookup(ctx, req(t, "", [2]string{"system", "Answer in Spanish."}, user("what is the capital of Peru")), nil)
	if res.Status != Miss {
		t.Error("a different system prompt must never share answers")
	}
}

func TestEmbedErrorIsAMiss(t *testing.T) {
	c := New(cacheCfg(config.CacheSemantic), NewMemoryStore(10, time.Hour), &bagEmbedder{err: errors.New("down")})
	res, err := c.Lookup(context.Background(), req(t, "", user("hi")), nil)
	if err == nil || res.Status != Miss {
		t.Errorf("embedder failure should report an error and a miss: %+v %v", res, err)
	}
}

func TestPutRequiresMiss(t *testing.T) {
	c := New(cacheCfg(config.CacheExact), NewMemoryStore(10, time.Hour), nil)
	if err := c.Put(context.Background(), Result{Status: Bypass}, Entry{}); err == nil {
		t.Error("storing a bypassed request must fail")
	}
}
