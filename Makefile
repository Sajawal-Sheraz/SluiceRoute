BIN := bin/sluiceroute

.PHONY: build test lint check run clean bench-chaos bench-cache

build:
	go build -trimpath -ldflags="-s -w" -o $(BIN) ./cmd/sluiceroute

test:
	go test -race ./...

lint:
	golangci-lint run

check: lint test

run: build
	./$(BIN) -config configs/config.example.yaml

bench-chaos:
	go run ./benchmarks/chaosbench -n 1000 -fault-rate 0.2

bench-cache:
	go run ./benchmarks/cacheeval

clean:
	rm -rf bin
