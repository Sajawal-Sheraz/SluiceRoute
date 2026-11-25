package cache

import (
	"regexp"
	"slices"
	"strings"
)

// Embeddings are good at "same topic" and bad at "same question". Two prompts
// that differ only in a number or a negation usually score above any useful
// similarity threshold, yet need different answers. Conflict catches those
// cases cheaply before a semantic hit is served.

var (
	numberRe   = regexp.MustCompile(`\d+(?:[.,]\d+)*`)
	wordRe     = regexp.MustCompile(`[\p{L}\p{N}']+`)
	negations  = map[string]bool{"not": true, "no": true, "never": true, "without": true, "none": true, "nor": true, "cannot": true}
	opposites  = [][2]string{{"before", "after"}, {"increase", "decrease"}, {"min", "max"}, {"minimum", "maximum"}, {"enable", "disable"}, {"add", "remove"}, {"buy", "sell"}, {"import", "export"}, {"encrypt", "decrypt"}, {"upload", "download"}, {"first", "last"}, {"largest", "smallest"}, {"highest", "lowest"}, {"more", "less"}, {"above", "below"}}
	oppositeOf = func() map[string]string {
		m := map[string]string{}
		for _, p := range opposites {
			m[p[0]], m[p[1]] = p[1], p[0]
		}
		return m
	}()
)

// Conflict returns a non-empty reason when two prompts that embed close
// together still ask different questions.
func Conflict(query, cached string) string {
	if !slices.Equal(numbers(query), numbers(cached)) {
		return "numbers"
	}
	qw, cw := words(query), words(cached)
	if negated(qw) != negated(cw) {
		return "negation"
	}
	for w := range qw {
		if o, ok := oppositeOf[w]; ok && cw[o] && !cw[w] {
			return "opposite:" + w + "/" + o
		}
	}
	return ""
}

func numbers(s string) []string {
	ns := numberRe.FindAllString(s, -1)
	for i, n := range ns {
		ns[i] = strings.ReplaceAll(n, ",", "")
	}
	slices.Sort(ns)
	return slices.Compact(ns)
}

func words(s string) map[string]bool {
	out := map[string]bool{}
	for _, w := range wordRe.FindAllString(strings.ToLower(s), -1) {
		out[w] = true
	}
	return out
}

func negated(ws map[string]bool) bool {
	n := 0
	for w := range ws {
		if negations[w] || strings.HasSuffix(w, "n't") {
			n++
		}
	}
	return n%2 == 1
}
