package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"
)

func TestParseKeepsUnknownFields(t *testing.T) {
	body := []byte(`{"model":"auto","messages":[{"role":"user","content":"hi"}],` +
		`"stream":true,"logprobs":true,"user":"u-1"}`)
	req, err := ParseChatRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	if !req.Stream || req.Model != "auto" {
		t.Fatalf("parsed wrong: %+v", req)
	}
	out, err := req.Body("qwen3:1.7b")
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if got["model"] != "qwen3:1.7b" || got["logprobs"] != true || got["user"] != "u-1" {
		t.Errorf("forwarded body lost fields: %s", out)
	}
}

func TestParseRejectsEmptyMessages(t *testing.T) {
	if _, err := ParseChatRequest([]byte(`{"model":"x","messages":[]}`)); err == nil {
		t.Error("expected error")
	}
	if _, err := ParseChatRequest([]byte(`{`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestMessageText(t *testing.T) {
	cases := map[string]string{
		`"plain"`: "plain",
		`[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"b"}]`: "a\nb",
		`null`: "",
	}
	for raw, want := range cases {
		m := Message{Role: "user", Content: json.RawMessage(raw)}
		if got := m.Text(); got != want {
			t.Errorf("Text(%s) = %q, want %q", raw, got, want)
		}
	}
	img := Message{Content: json.RawMessage(`[{"type":"image_url","image_url":{"url":"x"}}]`)}
	if !img.HasNonText() {
		t.Error("image content should be reported as non-text")
	}
}

func TestUsesTools(t *testing.T) {
	req, _ := ParseChatRequest([]byte(`{"messages":[{"role":"user","content":"x"}],"tools":null}`))
	if req.UsesTools() {
		t.Error("null tools must not count")
	}
	req, _ = ParseChatRequest([]byte(`{"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function"}]}`))
	if !req.UsesTools() {
		t.Error("tools should be detected")
	}
}

func TestEventReader(t *testing.T) {
	stream := ": keep-alive\n\n" +
		"data: {\"a\":1}\n\n" +
		"event: ping\ndata: line1\ndata: line2\r\n\r\n" +
		"data: [DONE]"
	r := NewEventReader(strings.NewReader(stream))
	var got []string
	for {
		d, err := r.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, string(d))
		if string(d) == Done {
			break
		}
	}
	want := []string{`{"a":1}`, "line1\nline2", Done}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestEventReaderTruncatedEvent(t *testing.T) {
	r := NewEventReader(strings.NewReader("data: {\"partial\""))
	if _, err := r.Next(); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Errorf("got %v, want ErrUnexpectedEOF", err)
	}
}

func TestStreamChunksRoundTrip(t *testing.T) {
	content := "Héllo, wörld! This answer is long enough to be split into several chunks."
	chunks := StreamChunks("id-1", "m", 7, content, "", 10)
	var acc Accumulator
	for _, c := range chunks {
		acc.Add(c)
	}
	if acc.Content() != content {
		t.Errorf("round trip lost content: %q", acc.Content())
	}
	if !acc.Cacheable() || acc.FinishReason != "stop" || acc.ID != "id-1" {
		t.Errorf("accumulator state wrong: %+v", acc)
	}
	completion := acc.Completion()
	if completion.Choices[0].Message.Content != content {
		t.Error("completion content mismatch")
	}
}

func TestAccumulatorToolCallsNotCacheable(t *testing.T) {
	var acc Accumulator
	acc.Add([]byte(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0}]}}]}`))
	acc.Add([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`))
	if acc.Cacheable() {
		t.Error("tool-call responses must not be cacheable")
	}
}

func TestWriteEvent(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteEvent(&buf, []byte(Done)); err != nil {
		t.Fatal(err)
	}
	if buf.String() != "data: [DONE]\n\n" {
		t.Errorf("got %q", buf.String())
	}
}

func TestEstimateTokens(t *testing.T) {
	if EstimateTokens("") != 0 || EstimateTokens("abcd") != 1 || EstimateTokens("abcde") != 2 {
		t.Error("estimate wrong")
	}
}

func TestStreamBodyRequestsUsage(t *testing.T) {
	req, _ := ParseChatRequest([]byte(`{"messages":[{"role":"user","content":"x"}],"stream":true}`))
	if req.WantsUsage() {
		t.Error("client did not ask for usage")
	}
	out, _ := req.Body("m")
	if !bytes.Contains(out, []byte(`"stream_options":{"include_usage":true}`)) {
		t.Errorf("upstream body should request usage: %s", out)
	}

	req, _ = ParseChatRequest([]byte(`{"messages":[{"role":"user","content":"x"}],"stream":true,` +
		`"stream_options":{"include_usage":true,"continuous_usage_stats":false}}`))
	out, _ = req.Body("m")
	if !req.WantsUsage() || !bytes.Contains(out, []byte(`"continuous_usage_stats":false`)) {
		t.Errorf("client stream_options must be kept: %s", out)
	}

	req, _ = ParseChatRequest([]byte(`{"messages":[{"role":"user","content":"x"}]}`))
	if out, _ = req.Body("m"); bytes.Contains(out, []byte("stream_options")) {
		t.Error("non-streaming requests must not get stream_options")
	}
}

func TestIsUsageOnly(t *testing.T) {
	if !IsUsageOnly([]byte(`{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`)) {
		t.Error("usage chunk not detected")
	}
	if IsUsageOnly([]byte(`{"choices":[{"index":0,"delta":{"content":"x"}}],"usage":{"total_tokens":3}}`)) {
		t.Error("a content chunk is not usage-only")
	}
}
