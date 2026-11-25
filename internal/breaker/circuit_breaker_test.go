package breaker

import (
	"sync"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
)

type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) add(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

var cfg = config.Breaker{
	Window:       10 * time.Second,
	MinRequests:  4,
	FailureRatio: 0.5,
	OpenFor:      5 * time.Second,
}

func newBreaker() (*Breaker, *clock) {
	c := &clock{t: time.Unix(1_700_000_000, 0)}
	return New(cfg, c.now), c
}

func TestTripsAtFailureRatio(t *testing.T) {
	b, _ := newBreaker()
	b.Success()
	b.Success()
	b.Failure()
	if b.State() != Closed {
		t.Fatal("below min_requests the breaker must stay closed")
	}
	b.Failure() // 2 of 4 failed = 0.5
	if b.State() != Open || b.Allow() {
		t.Fatalf("expected open, got %v", b.State())
	}
}

func TestFewFailuresAmongManySuccessesStayClosed(t *testing.T) {
	b, _ := newBreaker()
	for range 20 {
		b.Success()
	}
	for range 5 {
		b.Failure()
	}
	if b.State() != Closed {
		t.Error("a 20% failure rate must not trip a 50% breaker")
	}
}

func TestOldFailuresLeaveTheWindow(t *testing.T) {
	b, c := newBreaker()
	b.Failure()
	b.Failure()
	b.Failure()
	c.add(11 * time.Second)
	b.Failure()
	b.Success()
	b.Success()
	b.Success()
	if b.State() != Closed {
		t.Error("failures older than the window must not count")
	}
}

func TestHalfOpenProbe(t *testing.T) {
	b, c := newBreaker()
	for range 4 {
		b.Failure()
	}
	c.add(5 * time.Second)
	if b.State() != HalfOpen {
		t.Fatalf("expected half-open after open_for, got %v", b.State())
	}
	if !b.Allow() {
		t.Fatal("first probe must be allowed")
	}
	if b.Allow() {
		t.Fatal("only one probe at a time")
	}
	b.Success()
	if b.State() != Closed || !b.Allow() {
		t.Fatal("successful probe must close the breaker")
	}
}

func TestFailedProbeReopens(t *testing.T) {
	b, c := newBreaker()
	for range 4 {
		b.Failure()
	}
	c.add(5 * time.Second)
	b.Allow()
	b.Failure()
	if b.State() != Open {
		t.Fatalf("failed probe must reopen, got %v", b.State())
	}
	c.add(4 * time.Second)
	if b.Allow() {
		t.Error("cool-down restarts after a failed probe")
	}
}

func TestAbandonedProbeIsReplaced(t *testing.T) {
	b, c := newBreaker()
	for range 4 {
		b.Failure()
	}
	c.add(5 * time.Second)
	if !b.Allow() {
		t.Fatal("probe not allowed")
	}
	// The probe's caller disappeared without reporting.
	c.add(5 * time.Second)
	if !b.Allow() {
		t.Error("an abandoned probe must not block the provider forever")
	}
}

func TestOnChange(t *testing.T) {
	b, c := newBreaker()
	var seen []State
	b.OnChange(func(s State) { seen = append(seen, s) })
	for range 4 {
		b.Failure()
	}
	c.add(5 * time.Second)
	b.Allow()
	b.Success()
	want := []State{Open, HalfOpen, Closed}
	if len(seen) != len(want) {
		t.Fatalf("transitions = %v, want %v", seen, want)
	}
	for i := range want {
		if seen[i] != want[i] {
			t.Fatalf("transitions = %v, want %v", seen, want)
		}
	}
}

func TestConcurrentUse(t *testing.T) {
	b := New(cfg, nil)
	var wg sync.WaitGroup
	for i := range 64 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				if b.Allow() {
					if i%3 == 0 {
						b.Failure()
					} else {
						b.Success()
					}
				}
				_ = b.State()
			}
		}()
	}
	wg.Wait()
}

func TestSet(t *testing.T) {
	s := NewSet(cfg, []string{"a", "b"}, nil)
	if s.Get("a") == nil || s.Get("b") == nil || s.Get("c") != nil {
		t.Error("set lookup wrong")
	}
	if s.Get("a") == s.Get("b") {
		t.Error("providers must not share a breaker")
	}
}
