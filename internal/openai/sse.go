package openai

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"unicode/utf8"
)

// Done is the payload of the final event in an OpenAI stream.
const Done = "[DONE]"

// EventReader reads Server-Sent Events and returns the data payload of each.
// Comment lines and other fields (event, id, retry) are ignored.
type EventReader struct {
	r *bufio.Reader
}

// NewEventReader wraps r.
func NewEventReader(r io.Reader) *EventReader {
	return &EventReader{r: bufio.NewReaderSize(r, 32<<10)}
}

// Next returns the next event's data. Multi-line data fields are joined with
// "\n" as the SSE spec requires. It returns io.EOF when the stream ends cleanly
// between events and io.ErrUnexpectedEOF when it ends inside an event.
func (e *EventReader) Next() ([]byte, error) {
	var data []byte
	inEvent := false
	for {
		line, err := e.r.ReadBytes('\n')
		if len(line) > 0 {
			line = bytes.TrimRight(line, "\r\n")
			if len(line) == 0 {
				if inEvent {
					return data, nil
				}
				continue
			}
			if v, ok := bytes.CutPrefix(line, []byte("data:")); ok {
				v = bytes.TrimPrefix(v, []byte(" "))
				if inEvent {
					data = append(data, '\n')
				}
				data = append(data, v...)
				inEvent = true
			}
		}
		if err != nil {
			if err == io.EOF && inEvent {
				// Some servers omit the blank line after the last event.
				if bytes.Equal(data, []byte(Done)) {
					return data, nil
				}
				return data, io.ErrUnexpectedEOF
			}
			return nil, err
		}
	}
}

// WriteEvent writes one data event and flushes it to the client.
func WriteEvent(w io.Writer, data []byte) error {
	if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
		return err
	}
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
	return nil
}

// SetStreamHeaders sets the headers of an SSE response.
func SetStreamHeaders(h http.Header) {
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
}

// Accumulator rebuilds a complete response from streamed chunks, for caching
// and cost accounting.
type Accumulator struct {
	ID           string
	Model        string
	Created      int64
	FinishReason string
	Usage        *Usage
	ToolCalls    bool
	content      strings.Builder
	choices      int
}

// Add consumes one chunk payload. Payloads that are not chunks are ignored.
func (a *Accumulator) Add(data []byte) {
	var c Chunk
	if err := json.Unmarshal(data, &c); err != nil {
		return
	}
	if a.ID == "" {
		a.ID, a.Model, a.Created = c.ID, c.Model, c.Created
	}
	if c.Usage != nil {
		a.Usage = c.Usage
	}
	for _, ch := range c.Choices {
		if ch.Index+1 > a.choices {
			a.choices = ch.Index + 1
		}
		if ch.Index != 0 {
			continue
		}
		a.content.WriteString(ch.Delta.Content)
		if isSet(ch.Delta.ToolCalls) {
			a.ToolCalls = true
		}
		if ch.FinishReason != nil && *ch.FinishReason != "" {
			a.FinishReason = *ch.FinishReason
		}
	}
}

// Content returns the text generated so far for choice 0.
func (a *Accumulator) Content() string { return a.content.String() }

// Cacheable reports whether the stream finished normally with a single plain
// text answer.
func (a *Accumulator) Cacheable() bool {
	return a.FinishReason == "stop" && !a.ToolCalls && a.choices <= 1 && a.content.Len() > 0
}

// Completion converts the accumulated stream into a non-streaming response.
func (a *Accumulator) Completion() ChatCompletion {
	return ChatCompletion{
		ID:      a.ID,
		Object:  "chat.completion",
		Created: a.Created,
		Model:   a.Model,
		Choices: []Choice{{
			Message:      ResponseMessage{Role: "assistant", Content: a.Content()},
			FinishReason: a.FinishReason,
		}},
		Usage: a.Usage,
	}
}

// StreamChunks renders a complete answer as the chunk payloads an upstream
// would have streamed: a role chunk, content chunks of about chunkSize bytes
// split on rune boundaries, and a finish chunk. The caller writes [DONE].
func StreamChunks(id, model string, created int64, content, finishReason string, chunkSize int) [][]byte {
	if chunkSize <= 0 {
		chunkSize = 64
	}
	base := func(d Delta, finish *string) []byte {
		b, _ := json.Marshal(Chunk{
			ID: id, Object: "chat.completion.chunk", Created: created, Model: model,
			Choices: []ChunkChoice{{Delta: d, FinishReason: finish}},
		})
		return b
	}
	out := [][]byte{base(Delta{Role: "assistant"}, nil)}
	for len(content) > 0 {
		n := min(chunkSize, len(content))
		for n < len(content) && !utf8.RuneStart(content[n]) {
			n++
		}
		out = append(out, base(Delta{Content: content[:n]}, nil))
		content = content[n:]
	}
	if finishReason == "" {
		finishReason = "stop"
	}
	return append(out, base(Delta{}, &finishReason))
}
