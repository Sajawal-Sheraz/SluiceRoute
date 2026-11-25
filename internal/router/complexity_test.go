package router

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

func newRouter() *Router {
	return New(config.Router{Threshold: 0.5, LongPromptTokens: 1500})
}

func chat(t testing.TB, extra string, msgs ...string) *openai.ChatRequest {
	t.Helper()
	ms := make([]map[string]string, len(msgs))
	for i, m := range msgs {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		ms[i] = map[string]string{"role": role, "content": m}
	}
	b, _ := json.Marshal(map[string]any{"model": "auto", "messages": ms})
	if extra != "" {
		b = []byte(strings.TrimSuffix(string(b), "}") + "," + extra + "}")
	}
	req, err := openai.ParseChatRequest(b)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func TestRouting(t *testing.T) {
	cases := []struct {
		name   string
		prompt string
		tier   string
	}{
		{"faq", "How do I reset my password?", config.TierFast},
		{"translation", "Translate 'good morning' into French.", config.TierFast},
		{"classification", "Classify the sentiment of: 'the delivery was late again'. One word.", config.TierFast},
		// A reasoning word inside a simple question must not tip it over.
		{"simple question with marker", "What is a design pattern?", config.TierFast},
		{"implementation", "Implement an LRU cache in Go and analyze the time complexity of each operation.", config.TierFrontier},
		{"code review", "Refactor this function and explain why it deadlocks:\n```go\nfunc f() { mu.Lock(); g() }\n```", config.TierFrontier},
		{"multi part", "Design a rate limiter.\n1. Pick an algorithm\n2. Handle bursts\n3. Make it distributed", config.TierFrontier},
		{"single task verb", "Implement a trie in Python.", config.TierFrontier},
		{"write a script", "Write a bash script that rotates log files.", config.TierFrontier},
		{"two reasoning cues", "Compare Redis and Memcached and recommend one.", config.TierFrontier},
		{"one reasoning cue", "What is the time complexity of a hash map lookup?", config.TierFast},
		{"rewrite is not write", "Rewrite this more politely: 'Send me the report now.'", config.TierFast},
		{"sql", "Optimize this query: SELECT * FROM orders o JOIN users u ON u.id = o.user_id WHERE u.country = 'CA'", config.TierFrontier},
	}
	r := newRouter()
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d := r.Route(chat(t, "", c.prompt), "")
			if d.Tier != c.tier {
				t.Errorf("tier = %s (score %.2f, reasons %v), want %s", d.Tier, d.Score, d.Reasons, c.tier)
			}
		})
	}
}

func TestLongPromptGoesToFrontier(t *testing.T) {
	d := newRouter().Route(chat(t, "", strings.Repeat("Summarize this report. ", 400)), "")
	if d.Tier != config.TierFrontier || d.Reasons[0] != "long_prompt" {
		t.Errorf("got %+v", d)
	}
}

func TestForcedTier(t *testing.T) {
	r := newRouter()
	d := r.Route(chat(t, "", "Implement a compiler, step by step."), config.TierFast)
	if d.Tier != config.TierFast || !d.Forced {
		t.Errorf("force fast ignored: %+v", d)
	}
	d = r.Route(chat(t, "", "hi"), "bogus")
	if d.Forced {
		t.Error("an unknown tier name must not force")
	}
}

func TestReasonsExplainScore(t *testing.T) {
	d := newRouter().Route(chat(t, `"tools":[{"type":"function","function":{"name":"f"}}]`,
		"Compare these two approaches step by step."), "")
	want := []string{"reasoning:compare", "reasoning:step by step", "tools"}
	if strings.Join(d.Reasons, ",") != strings.Join(want, ",") {
		t.Errorf("reasons = %v, want %v", d.Reasons, want)
	}
	if d.Score < 0.799 || d.Score > 0.801 {
		t.Errorf("score = %v, want 0.8", d.Score)
	}
}

func TestOnlyLastUserMessageCountsForMarkers(t *testing.T) {
	// The earlier hard question was already answered; the follow-up is trivial.
	req := chat(t, "", "Implement a B-tree in Rust.", "Here it is: ...", "Thanks! What is the file extension for Rust?")
	d := newRouter().Route(req, "")
	if d.Tier != config.TierFast {
		t.Errorf("follow-up should be fast: %+v", d)
	}
}

func TestDeterministic(t *testing.T) {
	r := newRouter()
	req := chat(t, "", "Analyze the trade-offs of event sourcing step by step.")
	first := r.Route(req, "")
	for range 50 {
		if got := r.Route(req, ""); got.Score != first.Score || got.Tier != first.Tier {
			t.Fatal("routing is not deterministic")
		}
	}
}

func BenchmarkRoute(b *testing.B) {
	r := newRouter()
	req := chat(b, "", strings.Repeat("Refactor this service and explain the trade-offs. ", 40))
	b.ResetTimer()
	for b.Loop() {
		r.Route(req, "")
	}
}
