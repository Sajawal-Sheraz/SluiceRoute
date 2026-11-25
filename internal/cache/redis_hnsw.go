package cache

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/redis/go-redis/v9"
)

// RedisStore keeps entries in Redis (8.x, or Redis Stack 7.x) and finds near
// matches with an HNSW vector index, so several router replicas share one
// cache. Entries expire with the configured TTL; size is bounded by Redis's
// own maxmemory policy.
type RedisStore struct {
	client *redis.Client
	index  string
	prefix string
	ttl    time.Duration

	mu  sync.Mutex
	dim int // vector dimension of the index, 0 until created
}

// NewRedisStore connects to url (redis://host:port/db). Keys are written under
// "<namespace>:e:" and the index is named "<namespace>:idx".
func NewRedisStore(ctx context.Context, url, namespace string, ttl time.Duration) (*RedisStore, error) {
	opts, err := redis.ParseURL(url)
	if err != nil {
		return nil, fmt.Errorf("redis url: %w", err)
	}
	opts.Protocol = 2 // flat replies for FT.SEARCH
	client := redis.NewClient(opts)
	if err := client.Ping(ctx).Err(); err != nil {
		_ = client.Close()
		return nil, fmt.Errorf("redis: %w", err)
	}
	return &RedisStore{client: client, index: namespace + ":idx", prefix: namespace + ":e:", ttl: ttl}, nil
}

// Close closes the connection pool.
func (s *RedisStore) Close() error { return s.client.Close() }

// Ping implements Pinger.
func (s *RedisStore) Ping(ctx context.Context) error { return s.client.Ping(ctx).Err() }

// GetExact implements Store.
func (s *RedisStore) GetExact(ctx context.Context, exact string) (*Entry, error) {
	raw, err := s.client.HGet(ctx, s.prefix+exact, "entry").Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var e Entry
	if err := json.Unmarshal(raw, &e); err != nil {
		return nil, fmt.Errorf("decode cached entry: %w", err)
	}
	return &e, nil
}

// Put implements Store.
func (s *RedisStore) Put(ctx context.Context, key Key, vec []float32, e Entry) error {
	raw, err := json.Marshal(e)
	if err != nil {
		return err
	}
	fields := map[string]any{"ns": key.Namespace, "entry": raw}
	if vec != nil {
		if err := s.ensureIndex(ctx, len(vec)); err != nil {
			return err
		}
		fields["vec"] = encodeVector(normalized(vec))
	}
	k := s.prefix + key.Exact
	_, err = s.client.TxPipelined(ctx, func(p redis.Pipeliner) error {
		p.Del(ctx, k)
		p.HSet(ctx, k, fields)
		p.Expire(ctx, k, s.ttl)
		return nil
	})
	return err
}

// Nearest implements Store.
func (s *RedisStore) Nearest(ctx context.Context, namespace string, vec []float32) (*Entry, float64, error) {
	s.mu.Lock()
	dim := s.dim
	s.mu.Unlock()
	if dim == 0 {
		if err := s.loadIndex(ctx); err != nil {
			return nil, 0, err
		}
		s.mu.Lock()
		dim = s.dim
		s.mu.Unlock()
		if dim == 0 {
			return nil, 0, nil // nothing has been stored with a vector yet
		}
	}
	if len(vec) != dim {
		return nil, 0, fmt.Errorf("embedding has %d dimensions, index has %d", len(vec), dim)
	}
	query := fmt.Sprintf("(@ns:{%s})=>[KNN 1 @vec $B AS dist]", escapeTag(namespace))
	res, err := s.client.Do(ctx, "FT.SEARCH", s.index, query,
		"PARAMS", "2", "B", encodeVector(normalized(vec)),
		"RETURN", "2", "entry", "dist",
		"DIALECT", "2").Slice()
	if err != nil {
		return nil, 0, fmt.Errorf("vector search: %w", err)
	}
	// Reply: [total, key, [field, value, ...], ...]
	if len(res) < 3 {
		return nil, 0, nil
	}
	fields, ok := res[2].([]any)
	if !ok {
		return nil, 0, errors.New("vector search: unexpected reply")
	}
	var e Entry
	dist := math.NaN()
	for i := 0; i+1 < len(fields); i += 2 {
		name, _ := fields[i].(string)
		val, _ := fields[i+1].(string)
		switch name {
		case "entry":
			if err := json.Unmarshal([]byte(val), &e); err != nil {
				return nil, 0, fmt.Errorf("decode cached entry: %w", err)
			}
		case "dist":
			if dist, err = strconv.ParseFloat(val, 64); err != nil {
				return nil, 0, fmt.Errorf("vector search distance: %w", err)
			}
		}
	}
	if math.IsNaN(dist) {
		return nil, 0, errors.New("vector search: no distance in reply")
	}
	// Redis reports cosine distance, 1 - cosine similarity.
	return &e, 1 - dist, nil
}

func (s *RedisStore) ensureIndex(ctx context.Context, dim int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dim == dim {
		return nil
	}
	if s.dim != 0 {
		return fmt.Errorf("embedding has %d dimensions, index has %d", dim, s.dim)
	}
	err := s.client.Do(ctx, "FT.CREATE", s.index, "ON", "HASH", "PREFIX", "1", s.prefix,
		"SCHEMA", "ns", "TAG", "vec", "VECTOR", "HNSW", "6",
		"TYPE", "FLOAT32", "DIM", strconv.Itoa(dim), "DISTANCE_METRIC", "COSINE").Err()
	if err != nil && !strings.Contains(strings.ToLower(err.Error()), "index already exists") {
		return fmt.Errorf("create vector index: %w", err)
	}
	if err != nil {
		// Created by another replica, or by an earlier run: check it matches.
		if err := s.loadIndexLocked(ctx); err != nil {
			return err
		}
		if s.dim != dim {
			return fmt.Errorf("existing index %s has %d dimensions, embeddings have %d", s.index, s.dim, dim)
		}
		return nil
	}
	s.dim = dim
	return nil
}

func (s *RedisStore) loadIndex(ctx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.loadIndexLocked(ctx)
}

// loadIndexLocked reads the vector dimension of an existing index. A missing
// index leaves dim at 0.
func (s *RedisStore) loadIndexLocked(ctx context.Context) error {
	info, err := s.client.Do(ctx, "FT.INFO", s.index).Slice()
	if err != nil {
		msg := strings.ToLower(err.Error())
		if strings.Contains(msg, "unknown index") || strings.Contains(msg, "no such index") {
			return nil
		}
		return fmt.Errorf("read vector index: %w", err)
	}
	if d := findDim(info); d > 0 {
		s.dim = d
	}
	return nil
}

// findDim walks an FT.INFO reply looking for the vector field's dimension.
// The reply layout differs across Redis versions, so it searches nested arrays
// for a "dim" key instead of relying on positions.
func findDim(v any) int {
	arr, ok := v.([]any)
	if !ok {
		return 0
	}
	for i, x := range arr {
		if s, ok := x.(string); ok && strings.EqualFold(s, "dim") && i+1 < len(arr) {
			switch d := arr[i+1].(type) {
			case int64:
				return int(d)
			case string:
				n, _ := strconv.Atoi(d)
				return n
			}
		}
		if d := findDim(x); d > 0 {
			return d
		}
	}
	return 0
}

func encodeVector(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

// escapeTag escapes characters that are special in a TAG query.
func escapeTag(s string) string {
	var b strings.Builder
	for _, r := range s {
		word := r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_'
		if !word {
			b.WriteByte('\\')
		}
		b.WriteRune(r)
	}
	return b.String()
}
