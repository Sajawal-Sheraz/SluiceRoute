// Command routereval scores labelled prompts with the router and reports how
// often each tier is chosen correctly.
//
// prompts.jsonl labels each prompt with the tier a person would pick: "fast"
// for lookups, short rewrites and classification, "frontier" for code,
// design, debugging and multi-step reasoning. It is kept separate from the
// live benchmark's workload so router changes are not tuned on that workload.
//
//	go run ./benchmarks/routereval [-v]
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/Sajawal-Sheraz/SluiceRoute/internal/config"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/openai"
	"github.com/Sajawal-Sheraz/SluiceRoute/internal/router"
)

type labelled struct {
	Tier   string `json:"tier"`
	Prompt string `json:"prompt"`
}

func main() {
	path := flag.String("prompts", "benchmarks/routereval/prompts.jsonl", "labelled prompts")
	threshold := flag.Float64("threshold", config.Default().Router.Threshold, "router threshold")
	verbose := flag.Bool("v", false, "print every misrouted prompt")
	flag.Parse()

	raw, err := os.ReadFile(*path)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	cfg := config.Default().Router
	cfg.Threshold = *threshold
	r := router.New(cfg)

	counts := map[[2]string]int{} // {want, got}
	var misses []string
	sc := bufio.NewScanner(bytes.NewReader(raw))
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var l labelled
		if err := json.Unmarshal(sc.Bytes(), &l); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		body, _ := json.Marshal(map[string]any{"messages": []map[string]string{{"role": "user", "content": l.Prompt}}})
		req, err := openai.ParseChatRequest(body)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		d := r.Route(req, "")
		counts[[2]string{l.Tier, d.Tier}]++
		if d.Tier != l.Tier {
			misses = append(misses, fmt.Sprintf("want %-8s got %-8s %.2f %v  %q", l.Tier, d.Tier, d.Score, d.Reasons, l.Prompt))
		}
	}

	ff, fh := counts[[2]string{"fast", "fast"}], counts[[2]string{"fast", "frontier"}]
	hf, hh := counts[[2]string{"frontier", "fast"}], counts[[2]string{"frontier", "frontier"}]
	total := ff + fh + hf + hh
	fmt.Printf("routereval: %d prompts, threshold %.2f, accuracy %.0f%%\n\n", total, *threshold, 100*float64(ff+hh)/float64(total))
	fmt.Println("| Labelled | Routed fast | Routed frontier |")
	fmt.Println("|---|---:|---:|")
	fmt.Printf("| fast | %d | %d |\n", ff, fh)
	fmt.Printf("| frontier | %d | %d |\n", hf, hh)
	if *verbose {
		fmt.Println()
		for _, m := range misses {
			fmt.Println(m)
		}
	}
}
