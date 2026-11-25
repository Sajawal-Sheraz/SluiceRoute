BIN := bin/sluiceroute

.PHONY: build test lint check run clean bench-chaos bench-cache docker-build docker-up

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

docker-build:
	docker build -t sluiceroute .

docker-up:
	docker compose up --build

clean:
	rm -rf bin
