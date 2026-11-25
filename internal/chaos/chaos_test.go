package chaos

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

const body = `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`

func post(t *testing.T, ctx context.Context, url, b string) *http.Response {
	t.Helper()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/chat/completions", strings.NewReader(b))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func readAll(t *testing.T, resp *http.Response) (string, error) {
	t.Helper()
	defer resp.Body.Close()
	var acc openai.Accumulator
	r := openai.NewEventReader(resp.Body)
	for {
		d, err := r.Next()
		if err != nil {
			return acc.Content(), err
		}
		if string(d) == openai.Done {
			return acc.Content(), nil
		}
		acc.Add(d)
	}
}

func TestScriptedFaults(t *testing.T) {
	s := New(Config{Reply: "hello there, general"})
	s.Script(RateLimit, ServerError, None, Drop)
	srv := httptest.NewServer(s)
	defer srv.Close()
	ctx := context.Background()

	for _, want := range []int{http.StatusTooManyRequests, http.StatusServiceUnavailable} {
		resp := post(t, ctx, srv.URL, body)
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Fatalf("status = %d, want %d", resp.StatusCode, want)
		}
	}

	resp := post(t, ctx, srv.URL, body) //nolint:bodyclose // readAll closes it
	got, err := readAll(t, resp)
	if err != nil || got != "hello there, general" {
		t.Fatalf("clean stream: %q, %v", got, err)
	}

	resp = post(t, ctx, srv.URL, body) //nolint:bodyclose // readAll closes it
	if resp.StatusCode != http.StatusOK {
		t.Fatal("a drop starts as a healthy stream")
	}
	got, err = readAll(t, resp)
	if err == nil || got == "hello there, general" {
		t.Fatalf("drop should cut the stream: %q, %v", got, err)
	}
	if s.Requests() != 4 || s.Count(Drop) != 1 {
		t.Errorf("counters: requests=%d drops=%d", s.Requests(), s.Count(Drop))
	}
}

func TestStallHoldsFirstToken(t *testing.T) {
	s := New(Config{StallFor: time.Hour})
	s.Script(Stall)
	srv := httptest.NewServer(s)
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	resp := post(t, ctx, srv.URL, body)
	r := openai.NewEventReader(resp.Body)
	if _, err := r.Next(); err != nil {
		t.Fatalf("role chunk should arrive: %v", err)
	}
	_, err := r.Next()
	if err == nil || !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		t.Fatalf("second event should never arrive, got err=%v", err)
	}
	resp.Body.Close()
}

func TestNonStreamingAndRatios(t *testing.T) {
	s := New(Config{RateLimitRatio: 1})
	srv := httptest.NewServer(s)
	defer srv.Close()
	resp := post(t, context.Background(), srv.URL, strings.Replace(body, `"stream":true`, `"stream":false`, 1))
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests || !strings.Contains(string(b), "rate limit") {
		t.Fatalf("ratio 1 must always rate limit: %d %s", resp.StatusCode, b)
	}

	s = New(Config{Reply: "ok"})
	srv2 := httptest.NewServer(s)
	defer srv2.Close()
	resp = post(t, context.Background(), srv2.URL, strings.Replace(body, `"stream":true`, `"stream":false`, 1))
	b, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(b), `"content":"ok"`) {
		t.Fatalf("non-stream reply: %d %s", resp.StatusCode, b)
	}
}
