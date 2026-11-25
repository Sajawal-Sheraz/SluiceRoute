# syntax=docker/dockerfile:1

FROM golang:1.26-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG VERSION=dev
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X main.version=${VERSION}" \
    -o /out/sluiceroute ./cmd/sluiceroute

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/sluiceroute /sluiceroute
COPY configs/config.example.yaml /etc/sluiceroute/config.yaml
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/sluiceroute"]
CMD ["-config", "/etc/sluiceroute/config.yaml"]
