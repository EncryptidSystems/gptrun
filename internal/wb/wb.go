// Witten–Bell character model, the frozen expert and the decoding model of
// the routing note. Order 0 starts from the uniform distribution on the
// alphabet. Each higher order interpolates its counts with the order below:
// (count(y) + T·p) / (n + T), where T is the number of symbols seen in that
// context.
package wb

import (
	"math"
	"sort"
)

// Model is one Witten–Bell character model.
type Model struct {
	Order int
	chars []rune
	index map[rune]int
	cnt   []map[string]map[int]int
}

// New builds an empty model. The alphabet is the sorted unique runes of chars.
func New(chars []rune, order int) *Model {
	if order < 0 {
		order = 0
	}
	seen := map[rune]struct{}{}
	var uniq []rune
	for _, c := range chars {
		if _, ok := seen[c]; ok {
			continue
		}
		seen[c] = struct{}{}
		uniq = append(uniq, c)
	}
	sort.Slice(uniq, func(i, j int) bool { return uniq[i] < uniq[j] })
	m := &Model{
		Order: order,
		chars: uniq,
		index: make(map[rune]int, len(uniq)),
		cnt:   make([]map[string]map[int]int, order+1),
	}
	for i, c := range uniq {
		m.index[c] = i
	}
	for k := range m.cnt {
		m.cnt[k] = map[string]map[int]int{}
	}
	return m
}

// Vocab is the alphabet size.
func (m *Model) Vocab() int { return len(m.chars) }

// Char is alphabet entry i.
func (m *Model) Char(i int) rune { return m.chars[i] }

// Index is the alphabet position of r.
func (m *Model) Index(r rune) (int, bool) {
	i, ok := m.index[r]
	return i, ok
}

// Alphabet is a copy of the sorted alphabet.
func (m *Model) Alphabet() []rune { return append([]rune(nil), m.chars...) }

// Observe records that y followed before. Only the last Order runes of before
// are read. y outside the alphabet is ignored.
func (m *Model) Observe(before string, y rune) {
	id, ok := m.index[y]
	if !ok {
		return
	}
	r := []rune(before)
	for k := 0; k <= m.Order; k++ {
		if k > len(r) {
			break
		}
		ctx := ""
		if k > 0 {
			ctx = string(r[len(r)-k:])
		}
		b := m.cnt[k][ctx]
		if b == nil {
			b = map[int]int{}
			m.cnt[k][ctx] = b
		}
		b[id]++
	}
}

// Train observes text[t] for each t in [0, len(text)), from the preceding
// characters. The alphabet is the characters that occur in text.
func Train(text string, order int) *Model {
	r := []rune(text)
	m := New(r, order)
	for t := 0; t < len(r); t++ {
		lo := t - m.Order
		if lo < 0 {
			lo = 0
		}
		m.Observe(string(r[lo:t]), r[t])
	}
	return m
}

// Prob is the model's distribution on the next character after before.
func (m *Model) Prob(before string) []float64 {
	r := []rune(before)
	V := len(m.chars)
	vec := make([]float64, V)
	if V == 0 {
		return vec
	}
	u := 1 / float64(V)
	for i := range vec {
		vec[i] = u
	}
	for k := 0; k <= m.Order; k++ {
		if k > len(r) {
			break
		}
		ctx := ""
		if k > 0 {
			ctx = string(r[len(r)-k:])
		}
		c := m.cnt[k][ctx]
		if len(c) == 0 {
			continue
		}
		n := 0
		for _, v := range c {
			n += v
		}
		T := len(c)
		next := make([]float64, V)
		den := float64(n + T)
		tf := float64(T)
		for i := range next {
			next[i] = (float64(c[i]) + tf*vec[i]) / den
		}
		vec = next
	}
	return vec
}

// Bits is −log2 of Prob. A zero probability is +Inf.
func (m *Model) Bits(before string) []float64 {
	p := m.Prob(before)
	bits := make([]float64, len(p))
	for i, x := range p {
		if x <= 0 {
			bits[i] = math.Inf(1)
			continue
		}
		bits[i] = -math.Log2(x)
	}
	return bits
}
