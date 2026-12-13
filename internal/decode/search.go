// Best-first decoding from the decoding note. A continuation's cost is the
// sum of −log2 p under a character model. Those costs are nonnegative, so the
// first K complete continuations popped by uniform-cost search are the K
// best. The integer frontier quantises each step as the nearest 1/64 bit,
// half to even, and caps a step at 30 bits, so the key stays inside the
// multi-radix window. The frontier is the shipped multi-radix heap.
//
// The checkpoint sampler is unchanged. The note measured the queue and the
// quantisation. It did not measure whether the most probable continuation is
// a better reply than a sample.
package decode

import (
	"container/heap"
	"math"
	"sort"

	"gptrun/internal/mrhq"
)

const (
	// Scale is the quantisation: one key unit is 1/64 bit.
	Scale = 64
	// CapBits is the per-step cap.
	CapBits = 30
	// MaxExp is the note's expansion cap.
	MaxExp = 60000
)

// Window is the integer key window C.
const Window = mrhq.Window

// Scorer is the frozen character model. Bits is −log2 p of the next
// character after before, one entry per alphabet index.
type Scorer interface {
	Vocab() int
	Char(i int) rune
	Bits(before string) []float64
}

// Hit is one complete continuation.
type Hit struct {
	Bits float64
	Text string
	Key  int32
}

type node struct {
	key  int32
	seq  int
	bits float64
	text string
	n    int
}

// Step is the integer cost of one character: round-half-to-even of
// Scale·bits, capped at Window.
func Step(bits float64) int32 {
	r := math.RoundToEven(float64(Scale) * bits)
	if r < 0 || math.IsNaN(r) {
		return 0
	}
	if r > float64(Window) || math.IsInf(r, 1) {
		return Window
	}
	return int32(r)
}

// Greedy is the best character at each step.
func Greedy(sc Scorer, prompt string, length int) Hit {
	s := ""
	var c float64
	for n := 0; n < length; n++ {
		b := sc.Bits(prompt + s)
		if len(b) == 0 {
			break
		}
		y := 0
		for i := 1; i < len(b); i++ {
			if b[i] < b[y] {
				y = i
			}
		}
		s += string(sc.Char(y))
		c += b[y]
	}
	return Hit{Bits: c, Text: s}
}

type pref struct {
	bits float64
	text string
}

// Beam keeps the width best prefixes at each length and returns the best
// complete continuation among them.
func Beam(sc Scorer, prompt string, length, width int) Hit {
	if width < 1 {
		width = 1
	}
	B := []pref{{}}
	for n := 0; n < length; n++ {
		var cand []pref
		for _, p := range B {
			b := sc.Bits(prompt + p.text)
			for _, y := range bestIdx(b, width) {
				cand = append(cand, pref{bits: p.bits + b[y], text: p.text + string(sc.Char(y))})
			}
		}
		if len(cand) == 0 {
			break
		}
		sort.SliceStable(cand, func(i, j int) bool { return cand[i].bits < cand[j].bits })
		if len(cand) > width {
			cand = cand[:width]
		}
		B = cand
	}
	if len(B) == 0 {
		return Hit{}
	}
	return Hit{Bits: B[0].bits, Text: B[0].text}
}

func bestIdx(b []float64, w int) []int {
	if w > len(b) {
		w = len(b)
	}
	used := make([]bool, len(b))
	idx := make([]int, 0, w)
	for len(idx) < w {
		bi := -1
		for i := range b {
			if used[i] {
				continue
			}
			if bi < 0 || b[i] < b[bi] {
				bi = i
			}
		}
		if bi < 0 {
			break
		}
		used[bi] = true
		idx = append(idx, bi)
	}
	return idx
}

// Float is uniform-cost search on the true bit cost.
func Float(sc Scorer, prompt string, k, length, maxExp int) []Hit {
	h := &fheap{}
	return search(sc, prompt, k, length, maxExp, false, func(n node) { heap.Push(h, n) }, func() node { return heap.Pop(h).(node) }, func() int { return h.Len() })
}

// IntHeap is uniform-cost search on the quantised cost, ordered by a binary heap.
func IntHeap(sc Scorer, prompt string, k, length, maxExp int) []Hit {
	h := &iheap{}
	return search(sc, prompt, k, length, maxExp, true, func(n node) { heap.Push(h, n) }, func() node { return heap.Pop(h).(node) }, func() int { return h.Len() })
}

// MRH is the same integer-cost search with the shipped multi-radix heap as
// the frontier. Equal keys leave in the heap's own order. The multiset of
// integer costs matches IntHeap when the search is not cut off by maxExp.
func MRH(sc Scorer, prompt string, k, length, maxExp int, radices []int32) []Hit {
	q := &bags{q: mrhq.NewMRH(radices, Window), st: map[int32][]node{}}
	return search(sc, prompt, k, length, maxExp, true, q.push, q.pop, func() int { return q.n })
}

type bags struct {
	q  *mrhq.MRH
	st map[int32][]node
	n  int
}

func (b *bags) push(n node) {
	b.q.Insert(n.key)
	b.st[n.key] = append(b.st[n.key], n)
	b.n++
}

func (b *bags) pop() node {
	k := b.q.Extract()
	s := b.st[k]
	n := s[len(s)-1]
	b.st[k] = s[:len(s)-1]
	b.n--
	return n
}

func search(sc Scorer, prompt string, k, length, maxExp int, quant bool, push func(node), pop func() node, size func() int) []Hit {
	if k < 1 || length < 1 || sc == nil || sc.Vocab() < 1 {
		return nil
	}
	if maxExp < 1 {
		maxExp = MaxExp
	}
	push(node{})
	var out []Hit
	exp := 0
	seq := 0
	for size() > 0 && len(out) < k && exp < maxExp {
		it := pop()
		if it.n == length {
			out = append(out, Hit{Bits: it.bits, Text: it.text, Key: it.key})
			continue
		}
		exp++
		bits := sc.Bits(prompt + it.text)
		V := sc.Vocab()
		if len(bits) < V {
			V = len(bits)
		}
		for y := 0; y < V; y++ {
			seq++
			nd := node{seq: seq, bits: it.bits + bits[y], text: it.text + string(sc.Char(y)), n: it.n + 1}
			if quant {
				nd.key = it.key + Step(bits[y])
			}
			push(nd)
		}
	}
	return out
}

type fheap []node

func (h fheap) Len() int { return len(h) }
func (h fheap) Less(i, j int) bool {
	if h[i].bits != h[j].bits {
		return h[i].bits < h[j].bits
	}
	return h[i].seq < h[j].seq
}
func (h fheap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *fheap) Push(x interface{}) { *h = append(*h, x.(node)) }
func (h *fheap) Pop() interface{} {
	o := *h
	n := len(o)
	x := o[n-1]
	*h = o[:n-1]
	return x
}

type iheap []node

func (h iheap) Len() int { return len(h) }
func (h iheap) Less(i, j int) bool {
	if h[i].key != h[j].key {
		return h[i].key < h[j].key
	}
	return h[i].seq < h[j].seq
}
func (h iheap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *iheap) Push(x interface{}) { *h = append(*h, x.(node)) }
func (h *iheap) Pop() interface{} {
	o := *h
	n := len(o)
	x := o[n-1]
	*h = o[:n-1]
	return x
}
