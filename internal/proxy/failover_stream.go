package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/breaker"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

// Attempt outcomes, as reported in logs and metrics.
const (
	OutcomeOK          = "ok"
	OutcomeBreakerOpen = "breaker_open"
	OutcomeStatus      = "bad_status"
	OutcomeTTFT        = "ttft_timeout"
	OutcomeTimeout     = "timeout"
	OutcomeConnError   = "conn_error"
	OutcomeBadStream   = "bad_stream"
)

const maxErrorBody = 64 << 10

// errTTFT is the cancellation cause when the first token is late.
var errTTFT = errors.New("no first token before the ttft deadline")

// Upstream is a provider together with its breaker.
type Upstream struct {
	Provider config.Provider
	Breaker  *breaker.Breaker
}

// Attempt records one try against one upstream.
type Attempt struct {
	Provider string        `json:"provider"`
	Outcome  string        `json:"outcome"`
	Status   int           `json:"status,omitempty"`
	Error    string        `json:"error,omitempty"`
	Duration time.Duration `json:"duration_ns"`
}

// ClientError is a 4xx the upstream returned because of the request itself.
// Retrying it elsewhere would fail the same way, so it goes back to the client.
type ClientError struct {
	Provider string
	Status   int
	Body     []byte
}

func (e *ClientError) Error() string {
	return fmt.Sprintf("%s rejected the request with status %d", e.Provider, e.Status)
}

// ErrAllFailed means every upstream in the chain failed or was skipped.
var ErrAllFailed = errors.New("all upstream providers failed")

// requestErrors are statuses caused by the request rather than the provider.
func isClientStatus(code int) bool {
	return code == http.StatusBadRequest ||
		code == http.StatusRequestEntityTooLarge ||
		code == http.StatusUnprocessableEntity
}

// Dialer sends a chat request down a failover chain.
type Dialer struct {
	Client         *http.Client
	TTFTTimeout    time.Duration
	RequestTimeout time.Duration
}

// NewHTTPClient returns a pooled client suited to long-lived streams. It has no
// overall timeout: deadlines are set per attempt.
func NewHTTPClient() *http.Client {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.MaxIdleConns = 256
	t.MaxIdleConnsPerHost = 64
	t.IdleConnTimeout = 90 * time.Second
	t.ResponseHeaderTimeout = 0
	t.ForceAttemptHTTP2 = true
	return &http.Client{Transport: t}
}

// Stream is an upstream stream that has already produced its first token.
// Nothing has been written to the client yet when it is returned.
type Stream struct {
	Provider config.Provider
	// Prefix holds the events received up to and including the first token.
	Prefix [][]byte
	TTFT   time.Duration

	events *openai.EventReader
	body   io.ReadCloser
	cancel context.CancelCauseFunc
}

// Next returns the next event payload after Prefix.
func (s *Stream) Next() ([]byte, error) { return s.events.Next() }

// Close releases the upstream connection.
func (s *Stream) Close() {
	s.cancel(context.Canceled)
	_ = s.body.Close()
}

// OpenStream tries each upstream in order until one delivers its first token
// within the TTFT deadline. Failures at this stage are invisible to the client.
func (d *Dialer) OpenStream(ctx context.Context, req *openai.ChatRequest, chain []Upstream) (*Stream, []Attempt, error) {
	var attempts []Attempt
	for _, up := range chain {
		if err := ctx.Err(); err != nil {
			return nil, attempts, err
		}
		if !up.Breaker.Allow() {
			attempts = append(attempts, Attempt{Provider: up.Provider.Name, Outcome: OutcomeBreakerOpen})
			continue
		}
		start := time.Now()
		s, a, err := d.tryStream(ctx, req, up)
		a.Duration = time.Since(start)
		attempts = append(attempts, a)
		if err == nil {
			up.Breaker.Success()
			return s, attempts, nil
		}
		var ce *ClientError
		if errors.As(err, &ce) {
			up.Breaker.Success() // the provider answered sensibly
			return nil, attempts, err
		}
		if ctx.Err() != nil {
			return nil, attempts, ctx.Err() // the client left; not the provider's fault
		}
		up.Breaker.Failure()
	}
	return nil, attempts, ErrAllFailed
}

func (d *Dialer) tryStream(parent context.Context, req *openai.ChatRequest, up Upstream) (*Stream, Attempt, error) {
	a := Attempt{Provider: up.Provider.Name}
	ctx, cancel := context.WithCancelCause(parent)
	timer := time.AfterFunc(d.TTFTTimeout, func() { cancel(errTTFT) })
	start := time.Now()
	fail := func(outcome string, err error) (*Stream, Attempt, error) {
		timer.Stop()
		if errors.Is(context.Cause(ctx), errTTFT) {
			outcome, err = OutcomeTTFT, errTTFT
		}
		cancel(err)
		a.Outcome, a.Error = outcome, err.Error()
		return nil, a, err
	}

	resp, err := d.send(ctx, req, up.Provider)
	if err != nil {
		return fail(OutcomeConnError, err)
	}
	a.Status = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
		_ = resp.Body.Close()
		if isClientStatus(resp.StatusCode) {
			timer.Stop()
			cancel(context.Canceled)
			a.Outcome = OutcomeStatus
			return nil, a, &ClientError{Provider: up.Provider.Name, Status: resp.StatusCode, Body: body}
		}
		return fail(OutcomeStatus, fmt.Errorf("status %d: %s", resp.StatusCode, firstLine(body)))
	}

	events := openai.NewEventReader(resp.Body)
	var prefix [][]byte
	for {
		data, err := events.Next()
		if err != nil {
			_ = resp.Body.Close()
			if errors.Is(err, io.EOF) {
				err = errors.New("stream ended before the first token")
			}
			return fail(OutcomeBadStream, err)
		}
		if bytes.Equal(data, []byte(openai.Done)) {
			_ = resp.Body.Close()
			return fail(OutcomeBadStream, errors.New("stream ended before the first token"))
		}
		if msg, ok := streamError(data); ok {
			_ = resp.Body.Close()
			return fail(OutcomeBadStream, errors.New(msg))
		}
		prefix = append(prefix, data)
		if hasFirstToken(data) {
			break
		}
	}
	if !timer.Stop() {
		// The deadline fired while the token was being read.
		_ = resp.Body.Close()
		return fail(OutcomeTTFT, errTTFT)
	}
	a.Outcome = OutcomeOK
	return &Stream{
		Provider: up.Provider,
		Prefix:   prefix,
		TTFT:     time.Since(start),
		events:   events,
		body:     resp.Body,
		cancel:   cancel,
	}, a, nil
}

// hasFirstToken reports whether a chunk carries generated output: text,
// reasoning, a tool call or a finish reason. A role-only opening chunk does not
// count, because a provider can send it and then stall.
func hasFirstToken(data []byte) bool {
	var c openai.Chunk
	if err := json.Unmarshal(data, &c); err != nil {
		return false
	}
	for _, ch := range c.Choices {
		d := ch.Delta
		if d.Content != "" || d.Reasoning != "" || d.ReasoningContent != "" || len(d.ToolCalls) > 0 ||
			(ch.FinishReason != nil && *ch.FinishReason != "") {
			return true
		}
	}
	return false
}

// streamError detects an {"error": ...} event, which some providers send with
// status 200 when they fail after accepting a stream.
func streamError(data []byte) (string, bool) {
	var e struct {
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(data, &e) != nil || e.Error == nil {
		return "", false
	}
	return "upstream error event: " + e.Error.Message, true
}

// Response is a complete non-streaming upstream response.
type Response struct {
	Provider config.Provider
	Body     []byte
	Latency  time.Duration
}

// Complete is OpenStream for stream=false: each attempt is bounded by the
// request timeout and its body is read in full before anything is returned.
func (d *Dialer) Complete(ctx context.Context, req *openai.ChatRequest, chain []Upstream) (*Response, []Attempt, error) {
	var attempts []Attempt
	for _, up := range chain {
		if err := ctx.Err(); err != nil {
			return nil, attempts, err
		}
		if !up.Breaker.Allow() {
			attempts = append(attempts, Attempt{Provider: up.Provider.Name, Outcome: OutcomeBreakerOpen})
			continue
		}
		start := time.Now()
		resp, a, err := d.tryComplete(ctx, req, up)
		a.Duration = time.Since(start)
		attempts = append(attempts, a)
		if err == nil {
			up.Breaker.Success()
			resp.Latency = a.Duration
			return resp, attempts, nil
		}
		var ce *ClientError
		if errors.As(err, &ce) {
			up.Breaker.Success()
			return nil, attempts, err
		}
		if ctx.Err() != nil {
			return nil, attempts, ctx.Err()
		}
		up.Breaker.Failure()
	}
	return nil, attempts, ErrAllFailed
}

func (d *Dialer) tryComplete(parent context.Context, req *openai.ChatRequest, up Upstream) (*Response, Attempt, error) {
	a := Attempt{Provider: up.Provider.Name}
	ctx, cancel := context.WithTimeout(parent, d.RequestTimeout)
	defer cancel()
	fail := func(outcome string, err error) (*Response, Attempt, error) {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) && parent.Err() == nil {
			outcome = OutcomeTimeout
		}
		a.Outcome, a.Error = outcome, err.Error()
		return nil, a, err
	}

	resp, err := d.send(ctx, req, up.Provider)
	if err != nil {
		return fail(OutcomeConnError, err)
	}
	defer resp.Body.Close()
	a.Status = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
		if isClientStatus(resp.StatusCode) {
			a.Outcome = OutcomeStatus
			return nil, a, &ClientError{Provider: up.Provider.Name, Status: resp.StatusCode, Body: body}
		}
		return fail(OutcomeStatus, fmt.Errorf("status %d: %s", resp.StatusCode, firstLine(body)))
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fail(OutcomeConnError, err)
	}
	var c openai.ChatCompletion
	if err := json.Unmarshal(body, &c); err != nil || len(c.Choices) == 0 {
		return fail(OutcomeBadStream, errors.New("upstream returned an invalid completion"))
	}
	a.Outcome = OutcomeOK
	return &Response{Provider: up.Provider, Body: body}, a, nil
}

func (d *Dialer) send(ctx context.Context, req *openai.ChatRequest, p config.Provider) (*http.Response, error) {
	body, err := req.Body(p.Model)
	if err != nil {
		return nil, err
	}
	url := strings.TrimRight(p.BaseURL, "/") + "/chat/completions"
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	hr.Header.Set("Content-Type", "application/json")
	if req.Stream {
		hr.Header.Set("Accept", "text/event-stream")
	}
	if p.APIKey != "" {
		hr.Header.Set("Authorization", "Bearer "+p.APIKey)
	}
	resp, err := d.Client.Do(hr)
	if err != nil {
		var ne net.Error
		if errors.As(err, &ne) && ne.Timeout() {
			return nil, fmt.Errorf("timeout: %w", err)
		}
		return nil, err
	}
	return resp, nil
}

func firstLine(b []byte) string {
	s := strings.TrimSpace(string(b))
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		s = s[:i]
	}
	if len(s) > 200 {
		s = s[:200]
	}
	return s
}
