// Package chaos is a fake OpenAI-compatible upstream that injects faults: rate
// limits, server errors, stalls before the first token, and connections dropped
// mid-stream. It backs the failover tests and the benchmark.
package chaos

import (
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

// Fault is what the server does to one request.
type Fault string

// Faults.
const (
	None        Fault = "none"
	RateLimit   Fault = "rate_limit"   // 429 before any body
	ServerError Fault = "server_error" // 503 before any body
	Stall       Fault = "stall"        // headers and a role chunk, then silence
	Drop        Fault = "drop"         // half the answer, then the connection dies
)

// Config controls the server. Ratios are probabilities in [0, 1] and are
// checked in the order rate limit, server error, stall, drop.
type Config struct {
	Model           string
	Reply           string
	FirstTokenDelay time.Duration
	TokenDelay      time.Duration
	// StallFor is how long a stalled request hangs before answering normally.
	StallFor time.Duration

	RateLimitRatio   float64
	ServerErrorRatio float64
	StallRatio       float64
	DropRatio        float64
	Seed             uint64
}

// Server is the fake upstream. It is safe for concurrent use.
type Server struct {
	cfg Config

	mu     sync.Mutex
	rng    *rand.Rand
	script []Fault

	requests atomic.Int64
	counts   sync.Map // Fault -> *atomic.Int64
}

// New returns a server with cfg. Empty Model and Reply get defaults.
func New(cfg Config) *Server {
	if cfg.Model == "" {
		cfg.Model = "chaos-model"
	}
	if cfg.Reply == "" {
		cfg.Reply = "The quick brown fox jumps over the lazy dog."
	}
	if cfg.StallFor == 0 {
		cfg.StallFor = 30 * time.Second
	}
	return &Server{cfg: cfg, rng: rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x5eed))}
}

// Script makes the next requests use these faults, in order, before falling
// back to the configured ratios. It makes tests deterministic.
func (s *Server) Script(faults ...Fault) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.script = append(s.script, faults...)
}

// Requests returns how many requests the server has received.
func (s *Server) Requests() int64 { return s.requests.Load() }

// Count returns how many requests got fault f.
func (s *Server) Count(f Fault) int64 {
	if v, ok := s.counts.Load(f); ok {
		return v.(*atomic.Int64).Load()
	}
	return 0
}

func (s *Server) next() Fault {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.script) > 0 {
		f := s.script[0]
		s.script = s.script[1:]
		return f
	}
	r := s.rng.Float64()
	for _, c := range []struct {
		ratio float64
		fault Fault
	}{
		{s.cfg.RateLimitRatio, RateLimit},
		{s.cfg.ServerErrorRatio, ServerError},
		{s.cfg.StallRatio, Stall},
		{s.cfg.DropRatio, Drop},
	} {
		if r < c.ratio {
			return c.fault
		}
		r -= c.ratio
	}
	return None
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost || !strings.HasSuffix(r.URL.Path, "/chat/completions") {
		http.NotFound(w, r)
		return
	}
	s.requests.Add(1)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return
	}
	req, err := openai.ParseChatRequest(raw)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	fault := s.next()
	v, _ := s.counts.LoadOrStore(fault, new(atomic.Int64))
	v.(*atomic.Int64).Add(1)

	switch fault {
	case RateLimit:
		w.Header().Set("Retry-After", "1")
		writeError(w, http.StatusTooManyRequests, "rate limit exceeded")
		return
	case ServerError:
		writeError(w, http.StatusServiceUnavailable, "upstream overloaded")
		return
	}

	model := req.Model
	if model == "" {
		model = s.cfg.Model
	}
	id := fmt.Sprintf("chatcmpl-chaos-%d", s.requests.Load())
	prompt := 0
	for _, m := range req.Messages {
		prompt += openai.EstimateTokens(m.Text())
	}
	usage := &openai.Usage{PromptTokens: prompt, CompletionTokens: openai.EstimateTokens(s.cfg.Reply)}
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens

	if !req.Stream {
		delay := s.cfg.FirstTokenDelay
		if fault == Stall {
			delay = s.cfg.StallFor
		}
		if !sleep(r, delay) {
			return
		}
		if fault == Drop {
			panic(http.ErrAbortHandler)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(openai.ChatCompletion{
			ID: id, Object: "chat.completion", Created: time.Now().Unix(), Model: model,
			Choices: []openai.Choice{{
				Message:      openai.ResponseMessage{Role: "assistant", Content: s.cfg.Reply},
				FinishReason: "stop",
			}},
			Usage: usage,
		})
		return
	}

	openai.SetStreamHeaders(w.Header())
	w.WriteHeader(http.StatusOK)
	chunks := openai.StreamChunks(id, model, time.Now().Unix(), s.cfg.Reply, "stop", 8)
	_ = openai.WriteEvent(w, chunks[0]) // role chunk arrives at once, like real providers

	first := s.cfg.FirstTokenDelay
	if fault == Stall {
		first = s.cfg.StallFor
	}
	if !sleep(r, first) {
		return
	}
	body := chunks[1:]
	for i, c := range body {
		if fault == Drop && i == len(body)/2 {
			panic(http.ErrAbortHandler)
		}
		if i > 0 && !sleep(r, s.cfg.TokenDelay) {
			return
		}
		_ = openai.WriteEvent(w, c)
	}
	var opts struct {
		IncludeUsage bool `json:"include_usage"`
	}
	if so, ok := req.Raw["stream_options"]; ok && json.Unmarshal(so, &opts) == nil && opts.IncludeUsage {
		u, _ := json.Marshal(openai.Chunk{ID: id, Object: "chat.completion.chunk", Model: model,
			Choices: []openai.ChunkChoice{}, Usage: usage})
		_ = openai.WriteEvent(w, u)
	}
	_ = openai.WriteEvent(w, []byte(openai.Done))
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = w.Write(openai.ErrorBody(msg, "server_error"))
}

// sleep waits for d or until the client goes away, reporting which.
func sleep(r *http.Request, d time.Duration) bool {
	if d <= 0 {
		return r.Context().Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-r.Context().Done():
		return false
	}
}
