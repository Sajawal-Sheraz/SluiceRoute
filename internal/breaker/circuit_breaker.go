// Package breaker implements a per-provider circuit breaker.
//
// A breaker is Closed while a provider is healthy. When the failure ratio over a
// sliding window crosses the configured limit it trips to Open and the provider
// is skipped. After a cool-down it becomes Half-Open and lets a single probe
// request through: success closes it, failure opens it again.
package breaker

import (
	"sync"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
)

// State is a breaker state.
type State int

// Breaker states.
const (
	Closed State = iota
	Open
	HalfOpen
)

func (s State) String() string {
	switch s {
	case Closed:
		return "closed"
	case Open:
		return "open"
	case HalfOpen:
		return "half_open"
	}
	return "unknown"
}

const buckets = 10

type bucket struct {
	start     time.Time
	successes int
	failures  int
}

// Breaker guards one provider. It is safe for concurrent use.
type Breaker struct {
	cfg config.Breaker
	now func() time.Time

	mu         sync.Mutex
	state      State
	window     [buckets]bucket
	openedAt   time.Time
	probeSince time.Time // zero when no half-open probe is in flight
	onChange   func(State)
}

// New returns a closed breaker. now may be nil to use the wall clock.
func New(cfg config.Breaker, now func() time.Time) *Breaker {
	if now == nil {
		now = time.Now
	}
	return &Breaker{cfg: cfg, now: now}
}

// OnChange registers a callback invoked (under the breaker's lock) on every
// state transition. It must not call back into the breaker.
func (b *Breaker) OnChange(fn func(State)) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.onChange = fn
}

// State returns the current state, applying any time-based transition.
func (b *Breaker) State() State {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.advance(b.now())
	return b.state
}

// Allow reports whether a request may be sent to the provider now. In the
// half-open state only one probe is allowed at a time; a probe that never
// reports back is abandoned after the open_for interval.
func (b *Breaker) Allow() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()
	b.advance(now)
	switch b.state {
	case Closed:
		return true
	case HalfOpen:
		if b.probeSince.IsZero() || now.Sub(b.probeSince) >= b.cfg.OpenFor {
			b.probeSince = now
			return true
		}
	}
	return false
}

// Success records a healthy response.
func (b *Breaker) Success() { b.record(true) }

// Failure records a failed attempt: a retryable status, a timeout or a
// connection error.
func (b *Breaker) Failure() { b.record(false) }

func (b *Breaker) record(ok bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := b.now()
	b.advance(now)

	switch b.state {
	case HalfOpen:
		b.probeSince = time.Time{}
		if ok {
			b.window = [buckets]bucket{}
			b.setState(Closed)
		} else {
			b.trip(now)
		}
		return
	case Open:
		// A request admitted before the trip finished late; it carries no news.
		return
	}

	bk := b.bucket(now)
	if ok {
		bk.successes++
		return
	}
	bk.failures++
	var total, failed int
	for _, w := range b.window {
		if now.Sub(w.start) < b.cfg.Window {
			total += w.successes + w.failures
			failed += w.failures
		}
	}
	if total >= b.cfg.MinRequests && float64(failed)/float64(total) >= b.cfg.FailureRatio {
		b.trip(now)
	}
}

func (b *Breaker) bucket(now time.Time) *bucket {
	width := b.cfg.Window / buckets
	if width <= 0 {
		width = 1
	}
	start := now.Truncate(width)
	bk := &b.window[(start.UnixNano()/int64(width))%buckets]
	if !bk.start.Equal(start) {
		*bk = bucket{start: start}
	}
	return bk
}

func (b *Breaker) trip(now time.Time) {
	b.openedAt = now
	b.window = [buckets]bucket{}
	b.setState(Open)
}

func (b *Breaker) advance(now time.Time) {
	if b.state == Open && now.Sub(b.openedAt) >= b.cfg.OpenFor {
		b.probeSince = time.Time{}
		b.setState(HalfOpen)
	}
}

func (b *Breaker) setState(s State) {
	if b.state == s {
		return
	}
	b.state = s
	if b.onChange != nil {
		b.onChange(s)
	}
}

// Set holds one breaker per provider name.
type Set struct {
	byName map[string]*Breaker
}

// NewSet creates a closed breaker for each name.
func NewSet(cfg config.Breaker, names []string, now func() time.Time) *Set {
	s := &Set{byName: make(map[string]*Breaker, len(names))}
	for _, n := range names {
		s.byName[n] = New(cfg, now)
	}
	return s
}

// Get returns the breaker for name, or nil if there is none.
func (s *Set) Get(name string) *Breaker { return s.byName[name] }
