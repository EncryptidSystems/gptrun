package decode

import (
	"sort"
	"strings"
	"testing"

	"gptrun/internal/mrhq"
	"gptrun/internal/wb"
)

func TestIntegerFrontiersAgree(t *testing.T) {
	body := strings.Repeat("the cat sat on the mat and the dog ran past ", 30)
	m := wb.Train(body[:len(body)-200], 4)
	prompt := body[len(body)-240 : len(body)-200]
	const k, length = 6, 5
	flt := Float(m, prompt, k, length, MaxExp)
	ih := IntHeap(m, prompt, k, length, MaxExp)
	if len(flt) != k || len(ih) != k {
		t.Fatalf("complete float %d int %d", len(flt), len(ih))
	}
	gap := ih[0].Bits - flt[0].Bits
	if gap < -1e-9 || gap > 0.05 {
		t.Fatalf("quantised best is %g bits from the float best (%g vs %g)", gap, ih[0].Bits, flt[0].Bits)
	}
	if flt[0].Text != ih[0].Text && gap > 1.0/Scale {
		t.Fatalf("top continuation changed by %g bits: %q vs %q", gap, flt[0].Text, ih[0].Text)
	}
	want := keys(ih)
	for i, rad := range mrhq.PaperRadices() {
		gotH := MRH(m, prompt, k, length, MaxExp, rad)
		if len(gotH) != k {
			t.Fatalf("radix %v complete %d", rad, len(gotH))
		}
		got := keys(gotH)
		for j := range want {
			if got[j] != want[j] {
				t.Fatalf("radix %d key %d: mrh %d heap %d", i, j, got[j], want[j])
			}
		}
	}
	g := Greedy(m, prompt, length)
	b := Beam(m, prompt, length, 5)
	if flt[0].Bits-1e-9 > b.Bits || b.Bits-1e-9 > g.Bits {
		t.Fatalf("costs exact %g beam %g greedy %g", flt[0].Bits, b.Bits, g.Bits)
	}
	t.Logf("exact %.4f bits  quantised %.4f (%g)  beam %.4f  greedy %.4f  top1 same %v",
		flt[0].Bits, ih[0].Bits, gap, b.Bits, g.Bits, flt[0].Text == ih[0].Text)
}

// fork is a character model whose best first step is not the best continuation.
// 'a' is cheaper at the root and expensive afterwards. 'b' then 'a' is the optimum.
type fork struct{}

func (fork) Vocab() int { return 2 }
func (fork) Char(i int) rune {
	if i == 0 {
		return 'a'
	}
	return 'b'
}
func (fork) Bits(before string) []float64 {
	r := []rune(before)
	last := rune(0)
	if len(r) > 0 {
		last = r[len(r)-1]
	}
	switch last {
	case 0:
		return []float64{1, 1.1}
	case 'a':
		return []float64{10, 10}
	case 'b':
		return []float64{0.1, 3}
	default:
		return []float64{1, 1}
	}
}

func TestExactBeatsGreedy(t *testing.T) {
	const k, length = 4, 2
	flt := Float(fork{}, "", k, length, MaxExp)
	ih := IntHeap(fork{}, "", k, length, MaxExp)
	g := Greedy(fork{}, "", length)
	b := Beam(fork{}, "", length, 5)
	if len(flt) != k || len(ih) != k {
		t.Fatalf("complete float %d int %d", len(flt), len(ih))
	}
	if flt[0].Text != "ba" || ih[0].Text != "ba" {
		t.Fatalf("best float %q int %q", flt[0].Text, ih[0].Text)
	}
	if g.Text != "aa" || g.Bits < flt[0].Bits {
		t.Fatalf("greedy %q %.3f exact %.3f", g.Text, g.Bits, flt[0].Bits)
	}
	if b.Text != "ba" || flt[0].Bits-1e-9 > b.Bits || b.Bits-1e-9 > g.Bits {
		t.Fatalf("beam %q %.3f exact %.3f greedy %.3f", b.Text, b.Bits, flt[0].Bits, g.Bits)
	}
	want := keys(ih)
	for i, rad := range mrhq.PaperRadices() {
		gotH := MRH(fork{}, "", k, length, MaxExp, rad)
		if len(gotH) == 0 || gotH[0].Text != "ba" {
			t.Fatalf("radix %d best %+v", i, gotH)
		}
		got := keys(gotH)
		for j := range want {
			if got[j] != want[j] {
				t.Fatalf("radix %d key %d: mrh %d heap %d", i, j, got[j], want[j])
			}
		}
	}
	if ih[0].Bits-flt[0].Bits > 1.0/Scale {
		t.Fatalf("quantised continuation drifted by %g bits", ih[0].Bits-flt[0].Bits)
	}
	t.Logf("exact %q %.3f bits  greedy %q %.3f  quantised gap %.4f",
		flt[0].Text, flt[0].Bits, g.Text, g.Bits, ih[0].Bits-flt[0].Bits)
}

func TestHalfEvenStep(t *testing.T) {
	if Step(0.5/Scale) != 0 || Step(1.5/Scale) != 2 || Step(2.5/Scale) != 2 {
		t.Fatalf("steps %d %d %d", Step(0.5/Scale), Step(1.5/Scale), Step(2.5/Scale))
	}
	if Step(100) != Window {
		t.Fatalf("cap %d", Step(100))
	}
}

func keys(h []Hit) []int32 {
	k := make([]int32, len(h))
	for i := range h {
		k[i] = h[i].Key
	}
	sort.Slice(k, func(i, j int) bool { return k[i] < k[j] })
	return k
}
