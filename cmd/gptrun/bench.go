package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"gptrun/internal/hodge"
	"gptrun/internal/version"
)

// A public item is one multiple-choice question scored the way
// lm-evaluation-harness scores arc_challenge. The context ends at "Answer:".
// Each choice is a continuation with a leading space. Nothing is generated.
type pubItem struct {
	ID      string   `json:"id"`
	Stem    string   `json:"stem"`
	Labels  []string `json:"labels"`
	Choices []string `json:"choices"`
	Gold    int      `json:"gold"`
}

type pubHit struct {
	ID       string    `json:"id"`
	Gold     int       `json:"gold"`
	Pick     int       `json:"pick"`
	PickNorm int       `json:"pick_norm"`
	OK       bool      `json:"ok"`
	OKNorm   bool      `json:"ok_norm"`
	Seconds  float64   `json:"seconds"`
	NLL      []float64 `json:"nll"`
	NTok     []int     `json:"ntok"`
}

type pubTask struct {
	Task    string   `json:"task"`
	N       int      `json:"n"`
	Acc     float64  `json:"acc"`
	AccNorm float64  `json:"acc_norm"`
	Hits    []pubHit `json:"hits"`
}

type pubReport struct {
	Version  string    `json:"version"`
	Model    string    `json:"model"`
	Protocol string    `json:"protocol"`
	When     string    `json:"when"`
	Tasks    []pubTask `json:"tasks"`
}

const benchUsage = `gptrun bench --config FILE [-system FILE] [-task LIST] [-data DIR] [-limit N] [-out FILE]

Scores public multiple-choice sets by loglikelihood, the way lm-eval does.
The prompt is the system text (-system, a file or the words, or MODELRUN_SYSTEM).
The question is the user turn: the stem and the labeled choices. Each choice
is then the continuation " <choice>" on the answer channel. acc is the highest
loglikelihood. acc_norm divides that by the number of characters in the choice.
An item is ok when either one matches the key.
The default tasks are arc-challenge, arc-easy, and openbookqa.
`

const benchProtocol = "system prompt; answer channel; continuation is a leading space plus the choice; ok when acc or acc_norm matches the key"

func benchCmd(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	config := fs.String("config", "", "checkpoint .yaml")
	sysFlag := fs.String("system", "", "system prompt, or a .md/.txt file")
	tasks := fs.String("task", "arc-challenge,arc-easy,openbookqa", "comma-separated task names")
	data := fs.String("data", filepath.Join("eval", "public"), "directory of the public sets")
	limit := fs.Int("limit", 0, "score at most N items of each task, 0 means all")
	out := fs.String("out", "", "report path")
	fs.Usage = func() { fmt.Fprint(os.Stderr, benchUsage) }
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *config == "" {
		fs.Usage()
		return fmt.Errorf("gptrun bench: --config is needed")
	}
	var names []string
	for _, t := range strings.Split(*tasks, ",") {
		t = strings.TrimSpace(t)
		if t != "" {
			names = append(names, t)
		}
	}
	if len(names) == 0 {
		return fmt.Errorf("gptrun bench: no tasks")
	}
	if *sysFlag != "" {
		if _, err := hodge.UseSystem(*sysFlag); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "%s  bench  %s\n", version.String(), *config)
	if err := hodge.Prepare(*config); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "system  %s\n", oneLine(hodge.System(), 120))
	rep := pubReport{
		Version:  version.Short(),
		Model:    *config,
		Protocol: benchProtocol,
		When:     time.Now().Format(time.RFC3339),
	}
	for _, name := range names {
		items, err := loadTask(*data, name)
		if err != nil {
			return err
		}
		if *limit > 0 && *limit < len(items) {
			items = items[:*limit]
		}
		task, err := scoreTask(*config, name, items)
		if err != nil {
			return err
		}
		rep.Tasks = append(rep.Tasks, task)
		fmt.Printf("\n%s  n %d  acc %5.1f%%  acc_norm %5.1f%%  either %5.1f%%\n",
			name, task.N, 100*task.Acc, 100*task.AccNorm, 100*eitherOf(task))
	}
	if *out == "" {
		stamp := time.Now().Format("20060102-150405")
		*out = filepath.Join("eval", "results", "bench-"+stamp+".json")
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(rep, "", "  ")
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	fmt.Printf("report  %s\n", *out)
	return nil
}

func scoreTask(model, name string, items []pubItem) (pubTask, error) {
	task := pubTask{Task: name}
	var ok, okn int
	for i, it := range items {
		t0 := time.Now()
		nll := make([]float64, len(it.Choices))
		ntok := make([]int, len(it.Choices))
		for c, choice := range it.Choices {
			v, n, err := hodge.ChatNLL(model, itemUser(it), " "+choice)
			if err != nil {
				return task, fmt.Errorf("%s %s: %w", name, it.ID, err)
			}
			nll[c] = v
			ntok[c] = n
		}
		pick, pickNorm := harnessRank(nll, it.Choices)
		hit := pubHit{
			ID: it.ID, Gold: it.Gold, Pick: pick, PickNorm: pickNorm,
			OK: pick == it.Gold, OKNorm: pickNorm == it.Gold,
			Seconds: time.Since(t0).Seconds(), NLL: nll, NTok: ntok,
		}
		if hit.OK {
			ok++
		}
		if hit.OKNorm {
			okn++
		}
		task.Hits = append(task.Hits, hit)
		mark := "MISS"
		if hit.OK || hit.OKNorm {
			mark = "ok  "
		}
		fmt.Printf("%3d/%d  %s  %-16s %5.1fs  gold %d  acc %d  acc_norm %d\n",
			i+1, len(items), mark, it.ID, hit.Seconds, it.Gold, hit.Pick, hit.PickNorm)
	}
	task.N = len(items)
	if task.N > 0 {
		task.Acc = float64(ok) / float64(task.N)
		task.AccNorm = float64(okn) / float64(task.N)
	}
	return task, nil
}

func eitherOf(task pubTask) float64 {
	if task.N == 0 {
		return 0
	}
	n := 0
	for _, h := range task.Hits {
		if h.OK || h.OKNorm {
			n++
		}
	}
	return float64(n) / float64(task.N)
}

// harnessRank picks the choice. nll is negative log likelihood, so the
// lowest total wins. That pick is acc. pickNorm divides by the choice's
// character count. ARC does not use that second number. The leading space
// on the continuation is not part of the count.
func harnessRank(nll []float64, choices []string) (pick, pickNorm int) {
	pick, pickNorm = -1, -1
	best, bestN := math.Inf(1), math.Inf(1)
	for i, v := range nll {
		if v < best {
			best = v
			pick = i
		}
		n := utf8.RuneCountInString(choices[i])
		if n < 1 {
			n = 1
		}
		if norm := v / float64(n); norm < bestN {
			bestN = norm
			pickNorm = i
		}
	}
	return pick, pickNorm
}

func itemUser(it pubItem) string {
	var b strings.Builder
	b.WriteString(strings.TrimSpace(it.Stem))
	b.WriteByte('\n')
	for i, choice := range it.Choices {
		fmt.Fprintf(&b, "%s. %s\n", itemLabel(it, i), strings.TrimSpace(choice))
	}
	return strings.TrimRight(b.String(), "\n")
}

func itemLabel(it pubItem, i int) string {
	if i >= 0 && i < len(it.Labels) && strings.TrimSpace(it.Labels[i]) != "" {
		return strings.TrimSpace(it.Labels[i])
	}
	if i >= 0 && i < 26 {
		return string(rune('A' + i))
	}
	return "?"
}

func oneLine(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > n {
		s = s[:n] + "..."
	}
	return s
}

func loadTask(root, name string) ([]pubItem, error) {
	switch name {
	case "arc-challenge":
		p, err := findNamed(root, "ARC-Challenge-Test.jsonl")
		if err != nil {
			return nil, err
		}
		return loadAI2(p)
	case "arc-easy":
		p, err := findNamed(root, "ARC-Easy-Test.jsonl")
		if err != nil {
			return nil, err
		}
		return loadAI2(p)
	case "openbookqa":
		p := filepath.Join(root, "obqa", "OpenBookQA-V1-Sep2018", "Data", "Main", "test.jsonl")
		return loadAI2(p)
	default:
		return nil, fmt.Errorf("gptrun bench: unknown task %q", name)
	}
}

func findNamed(root, name string) (string, error) {
	var hit string
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() && d.Name() == name {
			hit = p
			return filepath.SkipAll
		}
		return nil
	})
	if err != nil && hit == "" {
		return "", err
	}
	if hit == "" {
		return "", fmt.Errorf("gptrun bench: %s is not under %s", name, root)
	}
	return hit, nil
}

type ai2Choice struct {
	Text  string `json:"text"`
	Label string `json:"label"`
}

type ai2Line struct {
	ID       string `json:"id"`
	Question struct {
		Stem    string      `json:"stem"`
		Choices []ai2Choice `json:"choices"`
	} `json:"question"`
	AnswerKey string `json:"answerKey"`
}

func loadAI2(path string) ([]pubItem, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var items []pubItem
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	line := 0
	for sc.Scan() {
		line++
		text := strings.TrimSpace(sc.Text())
		if text == "" {
			continue
		}
		var row ai2Line
		if err := json.Unmarshal([]byte(text), &row); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		labels := make([]string, len(row.Question.Choices))
		choices := make([]string, len(row.Question.Choices))
		for i, c := range row.Question.Choices {
			labels[i] = c.Label
			choices[i] = c.Text
		}
		gold := goldIndex(row.AnswerKey, labels)
		if gold < 0 {
			return nil, fmt.Errorf("%s:%d: answer %q is not in %v", path, line, row.AnswerKey, labels)
		}
		items = append(items, pubItem{
			ID:      row.ID,
			Stem:    strings.TrimSpace(row.Question.Stem),
			Labels:  labels,
			Choices: choices,
			Gold:    gold,
		})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(items) == 0 {
		return nil, fmt.Errorf("%s: no items", path)
	}
	return items, nil
}

func goldIndex(key string, labels []string) int {
	key = strings.TrimSpace(key)
	for i, l := range labels {
		if strings.EqualFold(l, key) {
			return i
		}
	}
	n, err := strconv.Atoi(key)
	if err == nil && n >= 1 && n <= len(labels) {
		return n - 1
	}
	return -1
}
