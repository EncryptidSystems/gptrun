package namk

import (
	"math"
	"os"
	"strings"
	"testing"
)

func TestFamily(t *testing.T) {
	for _, n := range []int{3, 9, 15, 21, 27, 63} {
		if !Family(n) {
			t.Fatalf("%d", n)
		}
		if Next(n) != n+6 {
			t.Fatalf("next %d = %d", n, Next(n))
		}
	}
	for _, n := range []int{0, 1, 6, 12, 64} {
		if Family(n) {
			t.Fatalf("not a bound %d", n)
		}
	}
	if Next(0) != 3 || Next(4) != 9 || Canon(63) != 63 || Canon(10) != 15 {
		t.Fatalf("next %d canon %d %d", Next(0), Canon(63), Canon(10))
	}
}

func TestPoles(t *testing.T) {
	for _, n := range []int{3, 9, 15, 21, 27, 63} {
		lo, hi := Rails(n)
		if math.Abs(math.Cos(hi)+1) > 1e-6 || math.Abs(math.Sin(hi)) > 1e-6 {
			t.Fatalf("south %d cos %v sin %v", n, math.Cos(hi), math.Sin(hi))
		}
		if math.Abs(math.Cos(0)-1) > 1e-9 {
			t.Fatal("north")
		}
		mid := hi / 2
		// ±nπ/2 is an equatorial extremum. The sign of the sine follows n.
		if math.Abs(math.Cos(mid)) > 1e-6 || math.Abs(math.Abs(math.Sin(mid))-1) > 1e-6 {
			t.Fatalf("equator %d cos %v sin %v", n, math.Cos(mid), math.Sin(mid))
		}
		if ClampPhase(hi+10, n) != hi || ClampPhase(lo-10, n) != lo {
			t.Fatalf("clamp %d", n)
		}
		if Snap(0.1, n) != 0 {
			t.Fatalf("snap origin %d", n)
		}
		_ = lo
	}
}

func TestSpellings(t *testing.T) {
	tab := []struct {
		n int
		s string
	}{
		{3, "10"},
		{9, "100"},
		{15, "1TT0"},
		{21, "1T10"},
		{27, "1000"},
		{63, "1T100"},
	}
	for _, c := range tab {
		if got := Format(Encode(c.n)); got != c.s {
			t.Fatalf("%d %s got %s", c.n, c.s, got)
		}
		if Value(Encode(c.n)) != c.n || Value(Neg(Encode(c.n))) != -c.n {
			t.Fatalf("value %d", c.n)
		}
	}
	for v := -100; v <= 100; v++ {
		if Value(Encode(v)) != v {
			t.Fatalf("round %d", v)
		}
	}
}

func TestCarry(t *testing.T) {
	// 1+1 carries T and +1. T+T carries 1 and T. A 0 or an opposite digit kills it.
	if d, c := AddDigit(1, 1); d != T || c != 1 {
		t.Fatalf("%d %d", d, c)
	}
	if d, c := AddDigit(T, T); d != 1 || c != T {
		t.Fatalf("%d %d", d, c)
	}
	if d, c := AddDigit(1, T); d != 0 || c != 0 {
		t.Fatalf("cancel %d %d", d, c)
	}
	if d, c := AddDigit(0, 1); d != 1 || c != 0 {
		t.Fatalf("die %d %d", d, c)
	}
	// [1,1,0] + 1 propagates through the matching digit and stops on 0's neighbor.
	got := Add([]Trit{1, 1, 0}, []Trit{1})
	if Format(got) != "1TT" || Value(got) != 5 {
		t.Fatalf("prop %s %d", Format(got), Value(got))
	}
	died := Add([]Trit{1, 0, 1}, []Trit{1})
	if Format(died) != "11T" || Value(died) != 11 {
		t.Fatalf("died %s %d", Format(died), Value(died))
	}
	a, b := Encode(21), Encode(-15)
	if Value(Add(a, Neg(a))) != 0 {
		t.Fatal("negation")
	}
	if Value(Neg(Add(a, b))) != Value(Add(Neg(a), Neg(b))) {
		t.Fatal("negation commutes")
	}
}

func TestInjectKeepsUntouchedBits(t *testing.T) {
	k := []float32{0.5, -0.25, 0, 1}
	v := []float32{0.5, -0.25, 0, 1}
	before := append([]float32(nil), k...)
	f := Fact{Bound: DefaultBound, Sites: []Site{{Layer: 0, Neuron: 0, Proj: "k", Trit: 1}}}
	if !Inject(k, v, f, 0, 30) {
		t.Fatal("expected a write")
	}
	// 1+1 at neuron 0 carries T, then dies on the opposite digit at neuron 1.
	if k[0] != -0.5 || k[1] != 0 || k[2] != 0 || k[3] != 1 {
		t.Fatalf("%v", k)
	}
	if math.Float32bits(k[3]) != math.Float32bits(before[3]) {
		t.Fatal("untouched key bits")
	}
	for i := range v {
		if math.Float32bits(v[i]) != math.Float32bits(before[i]) {
			t.Fatal("value row was written")
		}
	}
	z := []float32{0, 0}
	Inject(z, nil, f, 0, 1)
	if z[0] != 1 || z[1] != 0 {
		t.Fatalf("zero cell %v", z)
	}
}

func TestComposeAndRemove(t *testing.T) {
	a := Fact{ID: "a", Bound: 9, Sites: []Site{{Layer: 1, Neuron: 0, Proj: "k", Trit: 1}}}
	b := Fact{ID: "b", Bound: 63, Sites: []Site{
		{Layer: 1, Neuron: 0, Proj: "k", Trit: 1},
		{Layer: 1, Neuron: 2, Proj: "v", Trit: T},
	}}
	c := Compose([]Fact{a, b})
	if c.Bound != 63 || len(c.Sites) != 2 {
		t.Fatalf("%+v", c)
	}
	left := Without(c, a)
	if len(left.Sites) != 1 || left.Sites[0].Proj != "v" {
		t.Fatalf("%+v", left)
	}
}

func TestFromNote(t *testing.T) {
	text := "Neuron-Addressable Modular Knowledge\nA note.\n\nAbstract\nThe family is closed under addition of 6.\n\n1. Pole-Aligned Bounds\nRails land on the south pole.\n\n2. Exact Carry Propagation\nCarry dies on a zero.\n"
	facts := FromNote(text)
	if len(facts) != 4 {
		t.Fatalf("%d", len(facts))
	}
	if facts[2].ID != "1-pole-aligned-bounds" || facts[2].Sites[0].Proj != "k" {
		t.Fatalf("%+v", facts[2])
	}
	if facts[3].Sites[0].Proj != "v" || facts[3].Layer() != 3 {
		t.Fatalf("%+v", facts[3])
	}
	if !facts[2].Uses(2, 30) || facts[2].Uses(3, 30) {
		t.Fatal("layer")
	}
}

func (f Fact) Layer() int {
	if len(f.Sites) == 0 {
		return -1
	}
	return f.Sites[0].Layer
}

func TestDocxNote(t *testing.T) {
	const path = `C:\Users\grego\Downloads\Neuron_Addressable_Modular_Knowledge.docx`
	if _, err := os.Stat(path); err != nil {
		t.Skip(path)
	}
	text, err := DocxText(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "Pole-Aligned") || !strings.Contains(text, "balanced") {
		n := len(text)
		if n > 400 {
			n = 400
		}
		t.Fatalf("missing body\n%s", text[:n])
	}
	facts := FromNote(text)
	if len(facts) < 8 {
		t.Fatalf("%d facts", len(facts))
	}
	var pole bool
	for _, f := range facts {
		if f.ID == "1-pole-aligned-bounds" && len(f.Sites) > 0 && f.Bound == DefaultBound {
			pole = true
		}
	}
	if !pole {
		t.Fatal("pole section was not addressed")
	}
}
