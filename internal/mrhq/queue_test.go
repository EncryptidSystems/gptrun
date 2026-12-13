package mrhq

import (
	"encoding/binary"
	"math/rand"
	"testing"
)

func TestQueuesExtractTheSameKeys(t *testing.T) {
	const C int32 = Window
	rng := rand.New(rand.NewSource(20261123))
	traces := legalTraces(rng, C)
	makers := []func() Queue{
		func() Queue { return &BHeap{} },
		func() Queue { return &CHeap{} },
	}
	for _, r := range PaperRadices() {
		rad := append([]int32(nil), r...)
		makers = append(makers, func() Queue { return NewMRH(rad, C) })
	}
	ref := replay(traces, makers[0])
	for i, mk := range makers[1:] {
		got := replay(traces, mk)
		if len(got) != len(ref) {
			t.Fatalf("queue %d extracted %d keys, heap %d", i, len(got), len(ref))
		}
		for j := range ref {
			if got[j] != ref[j] {
				t.Fatalf("queue %d key %d: got %d want %d", i, j, got[j], ref[j])
			}
		}
	}
}

// legalTraces records insert keys that lie in [last extracted, last+C].
func legalTraces(rng *rand.Rand, C int32) [][]int32 {
	var traces [][]int32
	for n := 0; n < 20; n++ {
		var ops []int32
		mu := int32(0)
		live := 1
		pending := map[int32]int{0: 1}
		for k := 0; k < 500; k++ {
			if live > 1 && rng.Intn(4) == 0 {
				ops = append(ops, -1)
				mn := minPending(pending)
				pending[mn]--
				if pending[mn] == 0 {
					delete(pending, mn)
				}
				live--
				mu = mn
				continue
			}
			key := mu + int32(rng.Intn(int(C)+1))
			ops = append(ops, key)
			pending[key]++
			live++
		}
		traces = append(traces, ops)
	}
	return traces
}

func minPending(p map[int32]int) int32 {
	var mn int32
	first := true
	for k, n := range p {
		if n == 0 {
			continue
		}
		if first || k < mn {
			mn = k
			first = false
		}
	}
	return mn
}

func replay(tr [][]int32, mk func() Queue) []int32 {
	var out []int32
	for _, t := range tr {
		q := mk()
		q.Insert(0)
		for _, x := range t {
			if x < 0 {
				out = append(out, q.Extract())
			} else {
				q.Insert(x)
			}
		}
	}
	return out
}

func TestReadKeepsTheExtractMark(t *testing.T) {
	var raw []byte
	put := func(v int32) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], uint32(v))
		raw = append(raw, b[:]...)
	}
	put(1)
	put(Window)
	put(3)
	put(-1)
	put(40)
	put(-1)
	tr, C := Read(raw)
	if C != Window || len(tr) != 1 || len(tr[0]) != 3 || tr[0][0] != -1 || tr[0][2] != -1 {
		t.Fatalf("trace %+v C %d", tr, C)
	}
}
