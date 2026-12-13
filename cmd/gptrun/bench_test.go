package main

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestPublicSetsLoad(t *testing.T) {
	root := filepath.Join("..", "..", "eval", "public")
	want := map[string]int{
		"arc-challenge": 1172,
		"arc-easy":      2376,
		"openbookqa":    500,
	}
	for name, n := range want {
		items, err := loadTask(root, name)
		if err != nil {
			t.Fatal(name, err)
		}
		if len(items) != n {
			t.Fatalf("%s: got %d items, want %d", name, len(items), n)
		}
		if items[0].Gold < 0 || items[0].Gold >= len(items[0].Choices) {
			t.Fatalf("%s: gold %d", name, items[0].Gold)
		}
	}
}

func TestGoldIndex(t *testing.T) {
	labels := []string{"A", "B", "C", "D"}
	if goldIndex("B", labels) != 1 {
		t.Fatal("letter")
	}
	if goldIndex("3", labels) != 2 {
		t.Fatal("number")
	}
	if goldIndex("E", labels) != -1 {
		t.Fatal("missing")
	}
}

func TestItemUserIsTheQuestion(t *testing.T) {
	it := pubItem{
		Stem:    "Which effect follows?",
		Labels:  []string{"A", "B", "C", "D"},
		Choices: []string{"density falls", "years grow", "days shorten", "gravity rises"},
	}
	q := itemUser(it)
	if strings.Contains(q, "Question:") || strings.Contains(q, "Answer:") {
		t.Fatal(q)
	}
	if !strings.Contains(q, "Which effect follows?") || !strings.Contains(q, "C. days shorten") {
		t.Fatal(q)
	}
}

func TestEitherScoreIsOk(t *testing.T) {
	task := pubTask{N: 2, Hits: []pubHit{
		{OK: true, OKNorm: false},
		{OK: false, OKNorm: true},
	}}
	if eitherOf(task) != 1 {
		t.Fatal(eitherOf(task))
	}
}

func TestHarnessRank(t *testing.T) {
	// The short choice has the better total. The long choice wins once the
	// loglikelihood is divided by the character count, which is acc_norm.
	choices := []string{"short text", "a much longer choice text"}
	nll := []float64{10, 15}
	pick, norm := harnessRank(nll, choices)
	if pick != 0 {
		t.Fatalf("acc %d", pick)
	}
	if norm != 1 {
		t.Fatalf("acc_norm %d", norm)
	}
	p, n := harnessRank(nil, nil)
	if p != -1 || n != -1 {
		t.Fatalf("empty %d %d", p, n)
	}
}
