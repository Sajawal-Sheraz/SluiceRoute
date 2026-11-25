package cache

import "testing"

func TestConflict(t *testing.T) {
	cases := []struct {
		a, b string
		want string
	}{
		// Must stay hits: paraphrases.
		{"How do I reset my API key?", "Steps to regenerate my API token", ""},
		{"What's your refund policy?", "Can I get a refund?", ""},
		{"Is shipping free over $50?", "Do you ship for free above $50?", ""},
		{"I can't log in", "I cannot sign in", ""},
		{"Price for 1,000 units", "price of 1000 units", ""},

		// Must be rejected.
		{"Show revenue for Q3", "Show revenue for Q4", "numbers"},
		{"Convert 5 km to miles", "Convert 50 km to miles", "numbers"},
		{"Cancel my order", "Don't cancel my order", "negation"},
		{"Should I take this with food?", "Should I not take this with food?", "negation"},
		{"How do I enable 2FA?", "How do I disable 2FA?", "opposite:enable/disable"},
		{"Events before 1900", "Events after 1900", "opposite:before/after"},
	}
	for _, c := range cases {
		if got := Conflict(c.a, c.b); got != c.want {
			t.Errorf("Conflict(%q, %q) = %q, want %q", c.a, c.b, got, c.want)
		}
	}
}

func TestConflictIsSymmetric(t *testing.T) {
	pairs := [][2]string{
		{"enable logging", "disable logging"},
		{"cancel", "do not cancel"},
		{"top 5", "top 10"},
	}
	for _, p := range pairs {
		if (Conflict(p[0], p[1]) == "") != (Conflict(p[1], p[0]) == "") {
			t.Errorf("asymmetric result for %q / %q", p[0], p[1])
		}
	}
}
