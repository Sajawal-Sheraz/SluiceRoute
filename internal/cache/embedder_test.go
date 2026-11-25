package cache

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
)

func TestHTTPEmbedder(t *testing.T) {
	var got struct {
		Model string `json:"model"`
		Input string `json:"input"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/embeddings" || r.Header.Get("Authorization") != "Bearer k" {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&got)
		_, _ = w.Write([]byte(`{"data":[{"embedding":[0.5,0.25,-1]}]}`))
	}))
	defer srv.Close()

	e := NewHTTPEmbedder(config.Embedder{BaseURL: srv.URL + "/v1/", APIKey: "k", Model: "all-minilm", Timeout: time.Second}, nil)
	vec, err := e.Embed(context.Background(), "hello")
	if err != nil {
		t.Fatal(err)
	}
	if len(vec) != 3 || vec[2] != -1 || got.Model != "all-minilm" || got.Input != "hello" {
		t.Errorf("vec=%v request=%+v", vec, got)
	}
}

func TestHTTPEmbedderErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("x") == "" && r.Header.Get("X-Empty") == "" {
			http.Error(w, "model not found", http.StatusNotFound)
		}
	}))
	defer srv.Close()
	e := NewHTTPEmbedder(config.Embedder{BaseURL: srv.URL, Model: "m"}, nil)
	if _, err := e.Embed(context.Background(), "x"); err == nil {
		t.Error("a 404 must be an error")
	}

	release := make(chan struct{})
	slow := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer close(release)
	defer slow.Close()
	e = NewHTTPEmbedder(config.Embedder{BaseURL: slow.URL, Model: "m", Timeout: 50 * time.Millisecond}, nil)
	start := time.Now()
	if _, err := e.Embed(context.Background(), "x"); err == nil || time.Since(start) > time.Second {
		t.Errorf("timeout not applied: %v after %v", err, time.Since(start))
	}
}
