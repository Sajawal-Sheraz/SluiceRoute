package cache

import (
	"container/list"
	"context"
	"math"
	"sync"
	"time"
)

// MemoryStore keeps entries in process with least-recently-used eviction.
// Semantic search is a linear scan of the namespace, which stays well under a
// millisecond for tens of thousands of 384-dimension vectors.
type MemoryStore struct {
	mu         sync.Mutex
	maxEntries int
	ttl        time.Duration
	now        func() time.Time
	lru        *list.List // of *memItem, most recent at the front
	byExact    map[string]*list.Element
	byNS       map[string]map[*memItem]struct{}
}

type memItem struct {
	key   Key
	vec   []float32
	entry Entry
}

// NewMemoryStore returns an empty store holding at most maxEntries entries.
func NewMemoryStore(maxEntries int, ttl time.Duration) *MemoryStore {
	return &MemoryStore{
		maxEntries: maxEntries,
		ttl:        ttl,
		now:        time.Now,
		lru:        list.New(),
		byExact:    map[string]*list.Element{},
		byNS:       map[string]map[*memItem]struct{}{},
	}
}

// Len returns the number of stored entries.
func (s *MemoryStore) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lru.Len()
}

// GetExact implements Store.
func (s *MemoryStore) GetExact(_ context.Context, exact string) (*Entry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	el, ok := s.byExact[exact]
	if !ok {
		return nil, nil
	}
	it := el.Value.(*memItem)
	if s.expired(it) {
		s.remove(el)
		return nil, nil
	}
	s.lru.MoveToFront(el)
	e := it.entry
	return &e, nil
}

// Nearest implements Store.
func (s *MemoryStore) Nearest(_ context.Context, namespace string, vec []float32) (*Entry, float64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var best *memItem
	bestSim := math.Inf(-1)
	for it := range s.byNS[namespace] {
		if it.vec == nil || s.expired(it) {
			continue
		}
		if sim := cosine(vec, it.vec); sim > bestSim {
			best, bestSim = it, sim
		}
	}
	if best == nil {
		return nil, 0, nil
	}
	s.lru.MoveToFront(s.byExact[best.key.Exact])
	e := best.entry
	return &e, bestSim, nil
}

// Put implements Store.
func (s *MemoryStore) Put(_ context.Context, key Key, vec []float32, e Entry) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if el, ok := s.byExact[key.Exact]; ok {
		s.remove(el)
	}
	it := &memItem{key: key, vec: normalized(vec), entry: e}
	s.byExact[key.Exact] = s.lru.PushFront(it)
	if s.byNS[key.Namespace] == nil {
		s.byNS[key.Namespace] = map[*memItem]struct{}{}
	}
	s.byNS[key.Namespace][it] = struct{}{}
	for s.lru.Len() > s.maxEntries {
		s.remove(s.lru.Back())
	}
	return nil
}

func (s *MemoryStore) expired(it *memItem) bool {
	return s.now().Sub(it.entry.CreatedAt) >= s.ttl
}

func (s *MemoryStore) remove(el *list.Element) {
	it := s.lru.Remove(el).(*memItem)
	delete(s.byExact, it.key.Exact)
	if ns := s.byNS[it.key.Namespace]; ns != nil {
		delete(ns, it)
		if len(ns) == 0 {
			delete(s.byNS, it.key.Namespace)
		}
	}
}

func normalized(v []float32) []float32 {
	if v == nil {
		return nil
	}
	var n float64
	for _, x := range v {
		n += float64(x) * float64(x)
	}
	if n == 0 {
		return v
	}
	inv := float32(1 / math.Sqrt(n))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x * inv
	}
	return out
}

// cosine assumes b is normalized; a is normalized here.
func cosine(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(-1)
	}
	a = normalized(a)
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}
