BIN := bin/sluiceroute

.PHONY: build test lint check run clean

build:
	go build -trimpath -ldflags="-s -w" -o $(BIN) ./cmd/sluiceroute

test:
	go test -race ./...

lint:
	golangci-lint run

check: lint test

run: build
	./$(BIN) -config configs/config.example.yaml

clean:
	rm -rf bin
