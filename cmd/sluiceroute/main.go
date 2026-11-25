// Command sluiceroute runs the OpenAI-compatible routing proxy.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/breaker"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/cache"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/metrics"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/proxy"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/router"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "dev"

const shutdownGrace = 30 * time.Second

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "sluiceroute:", err)
		os.Exit(1)
	}
}

func run() error {
	configPath := flag.String("config", envOr("SLUICE_CONFIG", "config.yaml"), "path to the YAML config")
	logLevel := flag.String("log-level", envOr("SLUICE_LOG_LEVEL", "info"), "debug, info, warn or error")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.Parse()
	if *showVersion {
		fmt.Println(version)
		return nil
	}

	var level slog.Level
	if err := level.UnmarshalText([]byte(*logLevel)); err != nil {
		return fmt.Errorf("invalid -log-level: %w", err)
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: level}))

	cfg, err := config.Load(*configPath)
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	client := proxy.NewHTTPClient()
	names := make([]string, len(cfg.Providers))
	for i, p := range cfg.Providers {
		names[i] = p.Name
	}
	m := metrics.New()
	breakers := breaker.NewSet(cfg.Breaker, names, nil)
	for _, n := range names {
		m.BreakerState(n, int(breaker.Closed))
		breakers.Get(n).OnChange(func(s breaker.State) {
			m.BreakerState(n, int(s))
			log.Warn("circuit breaker changed state", "provider", n, "state", s.String())
		})
	}

	c, closeCache, err := buildCache(ctx, cfg.Cache, client)
	if err != nil {
		return err
	}
	defer closeCache()

	h := proxy.New(proxy.Options{
		Config:   cfg,
		Router:   router.New(cfg.Router),
		Dialer:   &proxy.Dialer{Client: client, TTFTTimeout: cfg.TTFTTimeout, RequestTimeout: cfg.RequestTimeout},
		Breakers: breakers,
		Cache:    c,
		Metrics:  m,
		Logger:   log,
	})

	srv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           h.Routes(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	log.Info("listening", "addr", cfg.Listen, "version", version,
		"providers", len(cfg.Providers), "cache", cfg.Cache.Mode)

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}
	log.Info("shutting down")
	sctx, cancel := context.WithTimeout(context.Background(), shutdownGrace)
	defer cancel()
	err = srv.Shutdown(sctx)
	h.Wait()
	if err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func buildCache(ctx context.Context, cfg config.Cache, client *http.Client) (*cache.Cache, func(), error) {
	if cfg.Mode == config.CacheOff {
		return nil, func() {}, nil
	}
	var store cache.Store
	closeStore := func() {}
	switch cfg.Store {
	case config.StoreMemory:
		store = cache.NewMemoryStore(cfg.MaxEntries, cfg.TTL)
	case config.StoreRedis:
		rs, err := cache.NewRedisStore(ctx, cfg.RedisURL, "sluice", cfg.TTL)
		if err != nil {
			return nil, nil, err
		}
		store, closeStore = rs, func() { _ = rs.Close() }
	default:
		return nil, nil, fmt.Errorf("cache store %q is not supported", cfg.Store)
	}
	var emb cache.Embedder
	if cfg.Mode == config.CacheSemantic {
		emb = cache.NewHTTPEmbedder(cfg.Embedder, client)
	}
	return cache.New(cfg, store, emb), closeStore, nil
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
