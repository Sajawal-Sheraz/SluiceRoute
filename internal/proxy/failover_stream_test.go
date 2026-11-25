package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/breaker"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/chaos"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

var testBreaker = config.Breaker{Window: time.Minute, MinRequests: 3, FailureRatio: 0.5, OpenFor: time.Minute}

type fakeUpstream struct {
	chaos *chaos.Server
	up    Upstream
}

func newFake(t *testing.T, name string, cfg chaos.Config) *fakeUpstream {
	t.Helper()
	cfg.Reply = "answer from " + name
	s := chaos.New(cfg)
	srv := httptest.NewServer(s)
	t.Cleanup(srv.Close)
	return &fakeUpstream{
		chaos: s,
		up: Upstream{
			Provider: config.Provider{Name: name, BaseURL: srv.URL + "/v1", Model: name + "-model"},
			Breaker:  breaker.New(testBreaker, nil),
		},
	}
}

func chain(fs ...*fakeUpstream) []Upstream {
	out := make([]Upstream, len(fs))
	for i, f := range fs {
		out[i] = f.up
	}
	return out
}

func newDialer() *Dialer {
	return &Dialer{Client: NewHTTPClient(), TTFTTimeout: 150 * time.Millisecond, RequestTimeout: 2 * time.Second}
}

func streamReq(t *testing.T, stream bool) *openai.ChatRequest {
	t.Helper()
	b, _ := json.Marshal(map[string]any{
		"model": "auto", "stream": stream,
		"messages": []map[string]string{{"role": "user", "content": "hello"}},
	})
	req, err := openai.ParseChatRequest(b)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func drain(t *testing.T, s *Stream) (string, error) {
	t.Helper()
	defer s.Close()
	var acc openai.Accumulator
	for _, p := range s.Prefix {
		acc.Add(p)
	}
	for {
		d, err := s.Next()
		if err != nil {
			return acc.Content(), err
		}
		if string(d) == openai.Done {
			return acc.Content(), nil
		}
		acc.Add(d)
	}
}

func TestStreamFailsOverBeforeFirstByte(t *testing.T) {
	cases := []struct {
		fault   chaos.Fault
		outcome string
	}{
		{chaos.RateLimit, OutcomeStatus},
		{chaos.ServerError, OutcomeStatus},
		{chaos.Stall, OutcomeTTFT},
	}
	for _, c := range cases {
		t.Run(string(c.fault), func(t *testing.T) {
			primary := newFake(t, "primary", chaos.Config{})
			fallback := newFake(t, "fallback", chaos.Config{})
			primary.chaos.Script(c.fault)

			s, attempts, err := newDialer().OpenStream(context.Background(), streamReq(t, true), chain(primary, fallback))
			if err != nil {
				t.Fatal(err)
			}
			got, err := drain(t, s)
			if err != nil || got != "answer from fallback" {
				t.Fatalf("got %q, %v", got, err)
			}
			if len(attempts) != 2 || attempts[0].Outcome != c.outcome || attempts[1].Outcome != OutcomeOK {
				t.Fatalf("attempts = %+v", attempts)
			}
		})
	}
}

func TestRoleOnlyChunkDoesNotCountAsFirstToken(t *testing.T) {
	// A stalled chaos stream sends the role chunk immediately; TTFT must still fire.
	primary := newFake(t, "primary", chaos.Config{})
	primary.chaos.Script(chaos.Stall)
	start := time.Now()
	_, attempts, err := newDialer().OpenStream(context.Background(), streamReq(t, true), chain(primary))
	if !errors.Is(err, ErrAllFailed) || attempts[0].Outcome != OutcomeTTFT {
		t.Fatalf("err=%v attempts=%+v", err, attempts)
	}
	if time.Since(start) > time.Second {
		t.Error("the TTFT deadline did not cut the stalled attempt")
	}
}

func TestReasoningCountsAsFirstToken(t *testing.T) {
	for _, field := range []string{"reasoning", "reasoning_content"} {
		t.Run(field, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				openai.SetStreamHeaders(w.Header())
				_ = openai.WriteEvent(w, []byte(`{"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`))
				_ = openai.WriteEvent(w, []byte(`{"choices":[{"index":0,"delta":{"content":"","`+field+`":"Okay"}}]}`))
				// The visible answer starts long after the TTFT deadline.
				time.Sleep(300 * time.Millisecond)
				_ = openai.WriteEvent(w, []byte(`{"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}`))
				_ = openai.WriteEvent(w, []byte(openai.Done))
			}))
			defer srv.Close()
			up := Upstream{
				Provider: config.Provider{Name: "thinker", BaseURL: srv.URL, Model: "m"},
				Breaker:  breaker.New(testBreaker, nil),
			}
			s, attempts, err := newDialer().OpenStream(context.Background(), streamReq(t, true), []Upstream{up})
			if err != nil {
				t.Fatalf("a model that is thinking is not stalled: %v %+v", err, attempts)
			}
			if got, err := drain(t, s); err != nil || got != "Hi" {
				t.Errorf("got %q, %v", got, err)
			}
		})
	}
}

func TestPrefixKeepsRoleChunk(t *testing.T) {
	f := newFake(t, "only", chaos.Config{})
	s, _, err := newDialer().OpenStream(context.Background(), streamReq(t, true), chain(f))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if len(s.Prefix) != 2 {
		t.Fatalf("prefix should hold the role chunk and the first token, got %d events", len(s.Prefix))
	}
	if s.TTFT <= 0 || s.Provider.Name != "only" {
		t.Errorf("stream metadata: %+v", s)
	}
}

func TestMidStreamDropIsReportedNotRetried(t *testing.T) {
	primary := newFake(t, "primary", chaos.Config{})
	fallback := newFake(t, "fallback", chaos.Config{})
	primary.chaos.Script(chaos.Drop)
	s, _, err := newDialer().OpenStream(context.Background(), streamReq(t, true), chain(primary, fallback))
	if err != nil {
		t.Fatal(err)
	}
	_, err = drain(t, s)
	if err == nil {
		t.Fatal("a mid-stream drop must surface as an error")
	}
	if fallback.chaos.Requests() != 0 {
		t.Error("bytes may already be with the client; the fallback must not be called")
	}
}

func TestClientErrorIsNotFailedOver(t *testing.T) {
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write(openai.ErrorBody("max_tokens too large", "invalid_request_error"))
	}))
	defer bad.Close()
	fallback := newFake(t, "fallback", chaos.Config{})
	up := Upstream{
		Provider: config.Provider{Name: "bad", BaseURL: bad.URL, Model: "m"},
		Breaker:  breaker.New(testBreaker, nil),
	}
	_, _, err := newDialer().OpenStream(context.Background(), streamReq(t, true), []Upstream{up, fallback.up})
	var ce *ClientError
	if !errors.As(err, &ce) || ce.Status != http.StatusBadRequest {
		t.Fatalf("err = %v", err)
	}
	if fallback.chaos.Requests() != 0 {
		t.Error("a request error must go back to the client, not to the next provider")
	}
	if up.Breaker.State() != breaker.Closed {
		t.Error("a 400 is not the provider's fault")
	}
}

func TestOpenBreakerIsSkipped(t *testing.T) {
	primary := newFake(t, "primary", chaos.Config{})
	fallback := newFake(t, "fallback", chaos.Config{})
	for range 3 {
		primary.up.Breaker.Failure()
	}
	s, attempts, err := newDialer().OpenStream(context.Background(), streamReq(t, true), chain(primary, fallback))
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
	if attempts[0].Outcome != OutcomeBreakerOpen || primary.chaos.Requests() != 0 {
		t.Errorf("open breaker must skip the provider: %+v", attempts)
	}
}

func TestBreakerTripsAfterRepeatedFailures(t *testing.T) {
	primary := newFake(t, "primary", chaos.Config{RateLimitRatio: 1})
	fallback := newFake(t, "fallback", chaos.Config{})
	d := newDialer()
	for range 5 {
		s, _, err := d.OpenStream(context.Background(), streamReq(t, true), chain(primary, fallback))
		if err != nil {
			t.Fatal(err)
		}
		s.Close()
	}
	if got := primary.chaos.Requests(); got != 3 {
		t.Errorf("primary got %d requests; the breaker should open after 3 failures", got)
	}
}

func TestAllFail(t *testing.T) {
	a := newFake(t, "a", chaos.Config{ServerErrorRatio: 1})
	b := newFake(t, "b", chaos.Config{RateLimitRatio: 1})
	_, attempts, err := newDialer().OpenStream(context.Background(), streamReq(t, true), chain(a, b))
	if !errors.Is(err, ErrAllFailed) || len(attempts) != 2 {
		t.Fatalf("err=%v attempts=%+v", err, attempts)
	}
}

func TestClientCancelDoesNotTripBreaker(t *testing.T) {
	f := newFake(t, "slow", chaos.Config{FirstTokenDelay: time.Second})
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(20*time.Millisecond, cancel)
	d := &Dialer{Client: NewHTTPClient(), TTFTTimeout: 5 * time.Second, RequestTimeout: 5 * time.Second}
	for range 4 {
		_, _, err := d.OpenStream(ctx, streamReq(t, true), chain(f))
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v", err)
		}
	}
	if f.up.Breaker.State() != breaker.Closed {
		t.Error("client disconnects must not count against the provider")
	}
}

func TestCompleteFailsOver(t *testing.T) {
	primary := newFake(t, "primary", chaos.Config{})
	fallback := newFake(t, "fallback", chaos.Config{})
	primary.chaos.Script(chaos.ServerError)
	resp, attempts, err := newDialer().Complete(context.Background(), streamReq(t, false), chain(primary, fallback))
	if err != nil {
		t.Fatal(err)
	}
	var c openai.ChatCompletion
	if err := json.Unmarshal(resp.Body, &c); err != nil {
		t.Fatal(err)
	}
	if c.Choices[0].Message.Content != "answer from fallback" || len(attempts) != 2 {
		t.Errorf("content=%q attempts=%+v", c.Choices[0].Message.Content, attempts)
	}
	if c.Model != "fallback-model" {
		t.Errorf("the request must be rewritten to the provider's model, got %q", c.Model)
	}
}

func TestCompleteTimeout(t *testing.T) {
	primary := newFake(t, "primary", chaos.Config{})
	fallback := newFake(t, "fallback", chaos.Config{})
	primary.chaos.Script(chaos.Stall)
	d := &Dialer{Client: NewHTTPClient(), TTFTTimeout: time.Second, RequestTimeout: 100 * time.Millisecond}
	_, attempts, err := d.Complete(context.Background(), streamReq(t, false), chain(primary, fallback))
	if err != nil {
		t.Fatal(err)
	}
	if attempts[0].Outcome != OutcomeTimeout {
		t.Errorf("attempts = %+v", attempts)
	}
}

func TestAuthHeader(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Get("Authorization")
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srv.Close()
	up := Upstream{
		Provider: config.Provider{Name: "p", BaseURL: srv.URL + "/", APIKey: "sk-123", Model: "m"},
		Breaker:  breaker.New(testBreaker, nil),
	}
	_, _, _ = newDialer().Complete(context.Background(), streamReq(t, false), []Upstream{up})
	if got != "Bearer sk-123" {
		t.Errorf("Authorization = %q", got)
	}
}
