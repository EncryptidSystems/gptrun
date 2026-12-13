package embeddb

import (
	"math"
	"os"
	"testing"
)

func TestHodge5EmbedAndSearch(t *testing.T) {
	model := DefaultModel()
	if _, err := os.Stat(model); err != nil {
		t.Skip(err)
	}
	w, err := OpenWeight(model)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	if w.Dim() != 2560 || w.Rows() != 563206 {
		t.Fatalf("dim %d rows %d", w.Dim(), w.Rows())
	}
	a, err := w.Embed("how do I reset my password in france")
	if err != nil {
		t.Fatal(err)
	}
	b, err := w.Embed("the password reset steps for france")
	if err != nil {
		t.Fatal(err)
	}
	c, err := w.Embed("quantum chromodynamics lattice spacing")
	if err != nil {
		t.Fatal(err)
	}
	if norm(a) < 0.99 || norm(a) > 1.01 {
		t.Fatalf("norm %v", norm(a))
	}
	ab, ac := dot(a, b), dot(a, c)
	if ab <= ac {
		t.Fatalf("password pair %v is not closer than qcd %v", ab, ac)
	}
	dir := t.TempDir()
	s, err := Open(dir + "/rag.edb")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.IndexText(w, "notes", "Reset the password in France from the account page."); err != nil {
		t.Fatal(err)
	}
	if _, err := s.IndexText(w, "physics", "Lattice QCD measures the spacing of the quantum chromodynamics grid."); err != nil {
		t.Fatal(err)
	}
	hits, err := Query(s, w, "password reset france", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) == 0 || hits[0].Source != "notes" {
		t.Fatalf("%+v", hits)
	}
}

func TestTokenAttentionPicksTheMatchingPiece(t *testing.T) {
	q := [][]float32{{1, 0}, {0, 1}}
	hit := [][]float32{{1, 0}, {0, 1}}
	miss := [][]float32{{0.7, 0.7}}
	if got := tokenAttention(q, hit); got < 0.99 {
		t.Fatalf("match %v", got)
	}
	if got := tokenAttention(q, miss); got > 0.75 {
		t.Fatalf("mean-like passage scored %v", got)
	}
}

func norm(v []float32) float64 {
	return math.Sqrt(dot(v, v))
}

func dot(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}
