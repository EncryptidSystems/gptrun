// Queue replay from the multi-radix decoding note. Insert and Extract of the
// multi-radix heap are the paper-definition frontier in the shipped replay:
// frontier-relative digits, one overflow bucket, and one bucket redistributed
// on extract-min. Keys are nonnegative. An extract recorded in a trace is the
// int32 value -1.
package mrhq

import (
	"container/heap"
	"encoding/binary"
	"fmt"
	"os"
	"time"
)

// Queue is the replay interface: Insert a key, Extract the next key.
type Queue interface {
	Insert(k int32)
	Extract() int32
}

// BHeap is the hand-written binary min-heap from the replay.
type BHeap struct{ a []int32 }

func (h *BHeap) Insert(k int32) {
	h.a = append(h.a, k)
	i := len(h.a) - 1
	for i > 0 {
		p := (i - 1) / 2
		if h.a[p] <= h.a[i] {
			break
		}
		h.a[p], h.a[i] = h.a[i], h.a[p]
		i = p
	}
}

func (h *BHeap) Extract() int32 {
	top := h.a[0]
	n := len(h.a) - 1
	h.a[0] = h.a[n]
	h.a = h.a[:n]
	i := 0
	for {
		l, r, m := 2*i+1, 2*i+2, i
		if l < n && h.a[l] < h.a[m] {
			m = l
		}
		if r < n && h.a[r] < h.a[m] {
			m = r
		}
		if m == i {
			break
		}
		h.a[m], h.a[i] = h.a[i], h.a[m]
		i = m
	}
	return top
}

type ih []int32

func (h ih) Len() int            { return len(h) }
func (h ih) Less(i, j int) bool  { return h[i] < h[j] }
func (h ih) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *ih) Push(x interface{}) { *h = append(*h, x.(int32)) }
func (h *ih) Pop() interface{} {
	o := *h
	n := len(o)
	x := o[n-1]
	*h = o[:n-1]
	return x
}

// CHeap is the container/heap wrapper from the replay.
type CHeap struct{ h ih }

func (c *CHeap) Insert(k int32) { heap.Push(&c.h, k) }
func (c *CHeap) Extract() int32 { return heap.Pop(&c.h).(int32) }

// MRH is the multi-radix heap from the replay. Levels 0..k-1 are digit
// buckets. Level k is the single overflow bucket.
type MRH struct {
	r   []int32
	pi  []int32
	k   int
	mu  int32
	b   [][][]int32
	cnt []int
}

// NewMRH builds MRH(r; C). The product of the radices must be at least C+1.
func NewMRH(r []int32, C int32) *MRH {
	m := &MRH{r: append([]int32(nil), r...), k: len(r), pi: []int32{1}}
	for _, x := range r {
		m.pi = append(m.pi, m.pi[len(m.pi)-1]*x)
	}
	if m.pi[m.k] < C+1 {
		panic("radix product too small")
	}
	for _, x := range r {
		m.b = append(m.b, make([][]int32, x))
	}
	m.b = append(m.b, make([][]int32, 1))
	m.cnt = make([]int, m.k+1)
	return m
}

func (m *MRH) d(x int32, j int) int32 { return (x / m.pi[j]) % m.r[j] }

func (m *MRH) locate(kap int32, h int) (int, int32) {
	if h == m.k {
		if kap/m.pi[m.k] != m.mu/m.pi[m.k] {
			return m.k, 0
		}
		h = m.k - 1
	}
	for j := h; j >= 1; j-- {
		if dk := m.d(kap, j); dk != m.d(m.mu, j) {
			return j, dk
		}
	}
	return 0, m.d(kap, 0)
}

func (m *MRH) Insert(kap int32) {
	j, t := m.locate(kap, m.k)
	m.b[j][t] = append(m.b[j][t], kap)
	m.cnt[j]++
}

func (m *MRH) Extract() int32 {
	d0 := m.d(m.mu, 0)
	if len(m.b[0][d0]) == 0 {
		js := 0
		for m.cnt[js] == 0 {
			js++
		}
		var ts int32
		if js < m.k {
			ts = m.d(m.mu, js) + 1
			for len(m.b[js][ts]) == 0 {
				ts++
			}
		}
		bk := m.b[js][ts]
		m.b[js][ts] = nil
		m.cnt[js] -= len(bk)
		mn := bk[0]
		for _, x := range bk {
			if x < mn {
				mn = x
			}
		}
		m.mu = mn
		if js == 0 {
			m.b[0][ts] = bk
			m.cnt[0] += len(bk)
		} else {
			hh := js - 1
			if hh > m.k-1 {
				hh = m.k - 1
			}
			for _, x := range bk {
				j, t := m.locate(x, hh)
				m.b[j][t] = append(m.b[j][t], x)
				m.cnt[j]++
			}
			bk = bk[:0]
		}
		d0 = m.d(m.mu, 0)
	}
	bb := m.b[0][d0]
	x := bb[len(bb)-1]
	m.b[0][d0] = bb[:len(bb)-1]
	m.cnt[0]--
	m.mu = x
	return x
}

// Read decodes a trace file body: int32 count, int32 C, then each trace as
// int32 length and that many int32 operations. Little-endian.
func Read(raw []byte) ([][]int32, int32) {
	if len(raw) < 8 {
		panic("mrhq: short trace")
	}
	n := int(int32(binary.LittleEndian.Uint32(raw[0:])))
	C := int32(binary.LittleEndian.Uint32(raw[4:]))
	off := 8
	tr := make([][]int32, n)
	for i := 0; i < n; i++ {
		if off+4 > len(raw) {
			panic("mrhq: short trace")
		}
		l := int(int32(binary.LittleEndian.Uint32(raw[off:])))
		off += 4
		if l < 0 || off+4*l > len(raw) {
			panic("mrhq: short trace")
		}
		tr[i] = make([]int32, l)
		for j := 0; j < l; j++ {
			tr[i][j] = int32(binary.LittleEndian.Uint32(raw[off:]))
			off += 4
		}
	}
	return tr, C
}

// Load reads a trace file.
func Load(path string) ([][]int32, int32) {
	raw, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	return Read(raw)
}

// Run replays every trace on a fresh queue. The queue is seeded with Insert(0).
// An operation below zero extracts. The checksum is the sum of extracted keys.
func Run(tr [][]int32, mk func() Queue) (time.Duration, int, int64) {
	ops := 0
	var chk int64
	t0 := time.Now()
	for _, t := range tr {
		q := mk()
		q.Insert(0)
		for _, x := range t {
			if x < 0 {
				chk += int64(q.Extract())
			} else {
				q.Insert(x)
			}
			ops++
		}
	}
	return time.Since(t0), ops, chk
}

// PaperRadices are the four tuples timed in the decoding note. Each product
// is 2048, which covers the integer window C = 64·30.
func PaperRadices() [][]int32 {
	twos := make([]int32, 11)
	for i := range twos {
		twos[i] = 2
	}
	return [][]int32{
		twos,
		{2, 4, 8, 32},
		{16, 16, 8},
		{64, 32},
	}
}

// Window is the integer cost window of the decoding note: round(64·bits),
// each step capped at 30 bits.
const Window int32 = 64 * 30

// FormatReport is the replay's one line per queue.
func FormatReport(name string, ops int, median, min, max float64, ok bool) string {
	return fmt.Sprintf("%-28s ops=%d median_ns_per_op=%.2f min=%.2f max=%.2f checksum_ok=%v",
		name, ops, median, min, max, ok)
}
