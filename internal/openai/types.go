// Package openai holds the subset of the OpenAI chat completions wire format that
// the router reads, rewrites or synthesizes. Unknown request fields pass through
// untouched.
package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// Message is one chat message. Content is kept raw because it can be a string,
// an array of content parts, or null (assistant tool calls).
type Message struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content,omitempty"`
	Name       string          `json:"name,omitempty"`
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
}

// Text returns the message's text: the string content, or the text parts of an
// array content joined by newlines. Non-text parts (images, audio) are skipped.
func (m Message) Text() string {
	if len(m.Content) == 0 || bytes.Equal(m.Content, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(m.Content, &s); err == nil {
		return s
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(m.Content, &parts); err != nil {
		return ""
	}
	texts := make([]string, 0, len(parts))
	for _, p := range parts {
		if p.Type == "text" {
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// HasNonText reports whether the content includes parts other than text.
func (m Message) HasNonText() bool {
	var parts []struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(m.Content, &parts); err != nil {
		return false
	}
	for _, p := range parts {
		if p.Type != "text" {
			return true
		}
	}
	return false
}

// ChatRequest is a parsed /v1/chat/completions request. Raw keeps every field,
// including ones this package does not model, so the request can be forwarded
// with only the model changed.
type ChatRequest struct {
	Model          string          `json:"model"`
	Messages       []Message       `json:"messages"`
	Stream         bool            `json:"stream"`
	Temperature    *float64        `json:"temperature,omitempty"`
	TopP           *float64        `json:"top_p,omitempty"`
	N              *int            `json:"n,omitempty"`
	MaxTokens      *int            `json:"max_tokens,omitempty"`
	Seed           *int64          `json:"seed,omitempty"`
	Stop           json.RawMessage `json:"stop,omitempty"`
	ResponseFormat json.RawMessage `json:"response_format,omitempty"`
	Tools          json.RawMessage `json:"tools,omitempty"`
	ToolChoice     json.RawMessage `json:"tool_choice,omitempty"`
	Functions      json.RawMessage `json:"functions,omitempty"`
	FunctionCall   json.RawMessage `json:"function_call,omitempty"`

	Raw map[string]json.RawMessage `json:"-"`
}

// ParseChatRequest decodes and minimally validates a request body.
func ParseChatRequest(body []byte) (*ChatRequest, error) {
	var req ChatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, fmt.Errorf("invalid JSON body: %w", err)
	}
	if err := json.Unmarshal(body, &req.Raw); err != nil {
		return nil, fmt.Errorf("invalid JSON body: %w", err)
	}
	if len(req.Messages) == 0 {
		return nil, errors.New("messages must not be empty")
	}
	return &req, nil
}

// UsesTools reports whether the request defines tools or functions.
func (r *ChatRequest) UsesTools() bool {
	return isSet(r.Tools) || isSet(r.Functions) || isSet(r.ToolChoice) || isSet(r.FunctionCall)
}

func isSet(raw json.RawMessage) bool {
	return len(raw) > 0 && !bytes.Equal(raw, []byte("null"))
}

// LastUserIndex returns the index of the last user message, or -1.
func (r *ChatRequest) LastUserIndex() int {
	for i := len(r.Messages) - 1; i >= 0; i-- {
		if r.Messages[i].Role == "user" {
			return i
		}
	}
	return -1
}

// WantsUsage reports whether a streaming client asked for the final usage
// chunk via stream_options.include_usage.
func (r *ChatRequest) WantsUsage() bool {
	var opts struct {
		IncludeUsage bool `json:"include_usage"`
	}
	raw, ok := r.Raw["stream_options"]
	return ok && json.Unmarshal(raw, &opts) == nil && opts.IncludeUsage
}

// Body returns the request JSON with the model replaced. For streaming
// requests it also asks the upstream for a usage chunk, so cost accounting
// uses real token counts; Stream callers strip that chunk again if the client
// did not ask for it.
func (r *ChatRequest) Body(model string) ([]byte, error) {
	out := make(map[string]json.RawMessage, len(r.Raw)+1)
	for k, v := range r.Raw {
		out[k] = v
	}
	m, err := json.Marshal(model)
	if err != nil {
		return nil, err
	}
	out["model"] = m
	if r.Stream {
		opts := map[string]json.RawMessage{}
		if raw, ok := r.Raw["stream_options"]; ok {
			_ = json.Unmarshal(raw, &opts)
		}
		opts["include_usage"] = json.RawMessage("true")
		if out["stream_options"], err = json.Marshal(opts); err != nil {
			return nil, err
		}
	}
	return json.Marshal(out)
}

// IsUsageOnly reports whether a chunk carries usage and no choices: the extra
// final chunk sent when include_usage is set.
func IsUsageOnly(data []byte) bool {
	var c Chunk
	return json.Unmarshal(data, &c) == nil && c.Usage != nil && len(c.Choices) == 0
}

// Usage is token accounting reported by the upstream.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ChatCompletion is a non-streaming response.
type ChatCompletion struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
	Usage   *Usage   `json:"usage,omitempty"`
}

// Choice is one non-streaming completion choice.
type Choice struct {
	Index        int             `json:"index"`
	Message      ResponseMessage `json:"message"`
	FinishReason string          `json:"finish_reason"`
}

// ResponseMessage is an assistant message in a response.
type ResponseMessage struct {
	Role      string          `json:"role"`
	Content   string          `json:"content"`
	ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
}

// Chunk is one streaming response event.
type Chunk struct {
	ID      string        `json:"id"`
	Object  string        `json:"object"`
	Created int64         `json:"created"`
	Model   string        `json:"model"`
	Choices []ChunkChoice `json:"choices"`
	Usage   *Usage        `json:"usage,omitempty"`
}

// ChunkChoice is one choice delta in a streaming event.
type ChunkChoice struct {
	Index        int     `json:"index"`
	Delta        Delta   `json:"delta"`
	FinishReason *string `json:"finish_reason"`
}

// Delta is the incremental message content of a chunk.
type Delta struct {
	Role      string          `json:"role,omitempty"`
	Content   string          `json:"content,omitempty"`
	ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
	// Reasoning models stream their thinking separately from the answer:
	// Ollama and OpenRouter use "reasoning", DeepSeek and vLLM "reasoning_content".
	Reasoning        string `json:"reasoning,omitempty"`
	ReasoningContent string `json:"reasoning_content,omitempty"`
}

// ErrorBody is the OpenAI error envelope.
func ErrorBody(message, kind string) []byte {
	b, _ := json.Marshal(map[string]any{
		"error": map[string]any{"message": message, "type": kind, "code": nil},
	})
	return b
}

// EstimateTokens approximates a token count as one token per four characters.
// It is used only when the upstream does not report usage.
func EstimateTokens(s string) int {
	n := len([]rune(s))
	if n == 0 {
		return 0
	}
	return (n + 3) / 4
}
