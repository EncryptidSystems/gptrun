package embeddb

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPutSearchRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "rag.edb")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Model = "hodge-5"
	if err := s.Put("a", "alpha password reset in france", []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := s.Put("b", "beta lattice qcd spectrum", []float32{0, 1}); err != nil {
		t.Fatal(err)
	}
	if err := s.Put("a", "alpha password reset in france", []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if s.Len() != 2 {
		t.Fatalf("len %d", s.Len())
	}
	if err := s.Save(); err != nil {
		t.Fatal(err)
	}
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if s2.Model != "hodge-5" || s2.Dim != 2 || s2.Len() != 2 {
		t.Fatalf("model %q dim %d len %d", s2.Model, s2.Dim, s2.Len())
	}
	hits := s2.Search([]float32{1, 0}, "password", 2)
	if len(hits) == 0 || hits[0].Source != "a" {
		t.Fatalf("%+v", hits)
	}
	if math.Abs(hits[0].Cos-1) > 1e-5 {
		t.Fatalf("cos %v", hits[0].Cos)
	}
	other := s2.Search([]float32{0, 1}, "zzzz-unrelated", 2)
	if len(other) == 0 || other[0].Source != "b" {
		t.Fatalf("%+v", other)
	}
}

func TestDropSourceKeepsTheOtherNote(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "memory.edb")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Model = "hodge-5"
	if err := s.Put("plants", "the fern needs shade", []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := s.Put("code", "write the program in python", []float32{0, 1}); err != nil {
		t.Fatal(err)
	}
	if s.DropSource("plants") != 1 || s.Len() != 1 {
		t.Fatalf("len %d", s.Len())
	}
	notes := s.Notes()
	if len(notes) != 1 || notes[0].Source != "code" || notes[0].Text != "write the program in python" {
		t.Fatalf("%+v", notes)
	}
	if err := s.Save(); err != nil {
		t.Fatal(err)
	}
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if s2.Len() != 1 || s2.Notes()[0].Source != "code" {
		t.Fatalf("%+v", s2.Notes())
	}
}

func TestBM25Formula(t *testing.T) {
	s := NewBM25Scorer()
	got := s.Score(2, 10, 10, 100, 5)
	if got <= 0 {
		t.Fatal(got)
	}
	if s.Score(0, 10, 10, 100, 5) != 0 {
		t.Fatal("zero tf")
	}
	// A document frequency past the collection used to return a negative
	// weight and invert the ranking.
	if s.Score(3, 10, 10, 10, 40) != 0 {
		t.Fatal("df above N")
	}
	short := s.Score(1, 2, 20, 10, 1)
	long := s.Score(1, 80, 20, 10, 1)
	if long >= short {
		t.Fatalf("length norm short %v long %v", short, long)
	}
}

func TestRepeatedQueryWordDoesNotBuryTheRareTerm(t *testing.T) {
	dir := t.TempDir()
	s, err := Open(filepath.Join(dir, "rag.edb"))
	if err != nil {
		t.Fatal(err)
	}
	one := []float32{1, 0}
	put := func(src, text string) {
		t.Helper()
		if err := s.Put(src, text, one); err != nil {
			t.Fatal(err)
		}
	}
	put("heat", "heat equation")
	put("long", strings.Repeat("integer ", 80))
	for i := 0; i < 8; i++ {
		put(fmt.Sprintf("pad-%d", i), "integer number theory notes about primes")
	}
	q := "heat " + strings.Repeat("integer ", 20)
	hits := s.Search(one, q, 3)
	if len(hits) == 0 || hits[0].Source != "heat" {
		t.Fatalf("%+v", hits)
	}
}

func TestFactRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "rag.edb")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	fact := []byte(`{"id":"pole","bound":63,"sites":[{"layer":1,"neuron":0,"proj":"k","trit":1}]}`)
	if err := s.PutFact("note", "pole aligned bounds on the circle", []float32{1, 0}, fact); err != nil {
		t.Fatal(err)
	}
	if err := s.Put("plain", "a passage with no adapter at all", []float32{0, 1}); err != nil {
		t.Fatal(err)
	}
	if err := s.Save(); err != nil {
		t.Fatal(err)
	}
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	hits := s2.Search([]float32{1, 0}, "pole", 1)
	if len(hits) != 1 || string(hits[0].Fact) != string(fact) {
		t.Fatalf("%q", hits[0].Fact)
	}
	plain := s2.Search([]float32{0, 1}, "passage", 1)
	if len(plain) != 1 || len(plain[0].Fact) != 0 {
		t.Fatalf("%q", plain[0].Fact)
	}
}

func TestNoteLargerThan64KiB(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "memory.edb")
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("a", 70<<10) + " fern"
	if err := s.Put("plants", text, []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := s.Save(); err != nil {
		t.Fatal(err)
	}
	magic, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(magic) < 4 || string(magic[:4]) != udbMagic {
		t.Fatalf("magic %q", magic[:4])
	}
	s2, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	notes := s2.Notes()
	if len(notes) != 1 || notes[0].Text != text {
		t.Fatalf("len %d", len(notes))
	}
}

func TestLegacyEDB1BecomesUltimateDB(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "rag.edb")
	if err := os.WriteFile(path, legacyEDB1("hodge-5", "plants", "the fern needs shade", []float32{1, 0}), 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.Model != "hodge-5" || s.Len() != 1 || s.Notes()[0].Text != "the fern needs shade" {
		t.Fatalf("%+v", s.Notes())
	}
	magic, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(magic[:4]) != udbMagic {
		t.Fatalf("magic %q", magic[:4])
	}
}

func legacyEDB1(model, source, text string, vec []float32) []byte {
	var buf bytes.Buffer
	buf.WriteString(storeMagic)
	binary.Write(&buf, binary.LittleEndian, uint32(1))
	binary.Write(&buf, binary.LittleEndian, uint32(len(vec)))
	binary.Write(&buf, binary.LittleEndian, uint32(len(model)))
	buf.WriteString(model)
	binary.Write(&buf, binary.LittleEndian, uint32(1))
	binary.Write(&buf, binary.LittleEndian, uint64(1))
	binary.Write(&buf, binary.LittleEndian, uint32(len(source)))
	buf.WriteString(source)
	binary.Write(&buf, binary.LittleEndian, uint32(len(text)))
	buf.WriteString(text)
	binary.Write(&buf, binary.LittleEndian, vec)
	return buf.Bytes()
}
