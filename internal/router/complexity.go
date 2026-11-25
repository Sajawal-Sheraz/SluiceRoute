// Package router scores how demanding a chat request is and picks a tier.
//
// The scorer is deliberately rule-based: every point of score comes from a named
// signal, the signals are returned with the decision, and the same request always
// gets the same tier. That makes routing explainable in logs and testable without
// a model.
package router

import (
	"regexp"
	"strings"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
)

// Signal weights. A score is the sum of the signals that fire, clamped to [0, 1].
const (
	weightLongPrompt   = 0.6
	weightMediumPrompt = 0.25
	weightCode         = 0.35
	weightSchema       = 0.25
	weightTask         = 0.55 // one generation or problem-solving task is enough
	weightReasoning    = 0.3
	weightExtraMarker  = 0.2 // two reasoning cues together reach the threshold
	maxExtraMarkers    = 2
	weightMultiPart    = 0.2
	weightTools        = 0.3
	weightLongChat     = 0.15
	weightSimpleTask   = -0.15

	longChatMessages = 6
	simpleTaskTokens = 60
)

// Decision is the router's verdict for one request.
type Decision struct {
	Tier    string
	Score   float64
	Reasons []string
	Forced  bool
}

// Router scores requests. It is safe for concurrent use.
type Router struct {
	cfg config.Router
}

// New returns a router with the given settings.
func New(cfg config.Router) *Router { return &Router{cfg: cfg} }

var (
	codeFence = regexp.MustCompile("```")
	schemaRe  = regexp.MustCompile(`(?i)\b(create\s+table|select\s+.+\s+from|json\s+schema|"\$schema"|"properties"\s*:|interface\s+\w+\s*\{|type\s+\w+\s+struct)`)
	// A task marker asks the model to produce or fix something non-trivial.
	taskRe = regexp.MustCompile(`(?i)\b(implement|write\b[^.?!\n]{0,40}?\b(function|program|class|script|query|tests?|middleware|dockerfile|module|parser|service|api|algorithm)|design|architect|refactor|debug|find the bug|fix (the|this|my) (bug|code)|prove|derive|optimi[sz]e)\b`)
	// A reasoning marker asks for analysis; one alone is often a simple question.
	reasoningRe = regexp.MustCompile(`(?i)\b(step[- ]by[- ]step|trade-?offs?|compare|analy[sz]e|explain (why|how)|difference between|pros and cons|when to use|recommend|discuss|with examples?|edge cases?|algorithm|complexity|concurren\w+|consistency)\b`)
	simpleRe    = regexp.MustCompile(`(?i)^\s*(translate|classify|extract|summari[sz]e|rewrite|fix the (typo|grammar)|what is|what's|who is|define|convert|format|list)\b|\b(yes or no|one word|one sentence)\b`)
	listItemRe  = regexp.MustCompile(`(?m)^\s*(\d+[.)]|[-*])\s+\S`)
)

// Route scores req. forced, if it names a tier, overrides the score.
func (r *Router) Route(req *openai.ChatRequest, forced string) Decision {
	switch forced {
	case config.TierFast, config.TierFrontier:
		return Decision{Tier: forced, Score: -1, Reasons: []string{"forced"}, Forced: true}
	}
	score, reasons := r.Score(req)
	tier := config.TierFast
	if score >= r.cfg.Threshold {
		tier = config.TierFrontier
	}
	return Decision{Tier: tier, Score: score, Reasons: reasons}
}

// Score returns the complexity score and the signals that produced it.
func (r *Router) Score(req *openai.ChatRequest) (float64, []string) {
	var all strings.Builder
	for _, m := range req.Messages {
		all.WriteString(m.Text())
		all.WriteByte('\n')
	}
	text := all.String()
	last := ""
	if i := req.LastUserIndex(); i >= 0 {
		last = req.Messages[i].Text()
	}

	var score float64
	var reasons []string
	add := func(w float64, reason string) {
		score += w
		reasons = append(reasons, reason)
	}

	tokens := openai.EstimateTokens(text)
	switch {
	case tokens >= r.cfg.LongPromptTokens:
		add(weightLongPrompt, "long_prompt")
	case tokens >= r.cfg.LongPromptTokens/2:
		add(weightMediumPrompt, "medium_prompt")
	}
	if codeFence.MatchString(text) {
		add(weightCode, "code_block")
	}
	if schemaRe.MatchString(text) {
		add(weightSchema, "schema")
	}
	if task := taskRe.FindString(last); task != "" {
		add(weightTask, "task:"+strings.ToLower(strings.Fields(task)[0]))
	}
	if markers := distinct(reasoningRe.FindAllString(last, -1)); len(markers) > 0 {
		add(weightReasoning, "reasoning:"+markers[0])
		for _, m := range markers[1:min(len(markers), 1+maxExtraMarkers)] {
			add(weightExtraMarker, "reasoning:"+m)
		}
	}
	if len(listItemRe.FindAllString(last, -1)) >= 3 {
		add(weightMultiPart, "multi_part")
	}
	if req.UsesTools() {
		add(weightTools, "tools")
	}
	if len(req.Messages) >= longChatMessages {
		add(weightLongChat, "long_conversation")
	}
	if simpleRe.MatchString(last) && openai.EstimateTokens(last) <= simpleTaskTokens {
		add(weightSimpleTask, "simple_task")
	}

	return min(max(score, 0), 1), reasons
}

func distinct(matches []string) []string {
	seen := make(map[string]bool, len(matches))
	out := matches[:0:0]
	for _, m := range matches {
		m = strings.ToLower(m)
		if !seen[m] {
			seen[m] = true
			out = append(out, m)
		}
	}
	return out
}
