package hes

import (
	"math"
	"sort"
)

// The calibrated read (Calibrated Reads from Eikonal Memory). A read at v
// returns the payload of the item that owns v. The posterior that this owner
// is the item the query refers to is a ratio: the owner's target prior times
// the query kernel at its source, over the same quantity for every competing
// item averaged over the sources that would not have taken v. The ownership
// product cancels, so the ratio needs no sum over the whole memory. The Bayes
// mixture uses that posterior as the weight on the owner's payload.

// Stream is the law the posterior is taken under. Pi is the age distribution
// over ages 0..K-1 (0 is the newest write) and must sum to 1; a nil Pi is
// uniform. Offset and Weight are the writer's offset classes; empty means a
// single class at offset 0. Lambda is the head start. When Finite is set the
// kernel is zero past Reach, and only the finitely many competitors inside
// that reach are summed.
type Stream struct {
	Theta, Eps, Lambda float64
	Pi                 []float64
	Offset, Weight     []float64
	Reach              float64
	Finite             bool
	// Q is the query kernel Q(v|s). Nil is the exact key, 1 when v = s.
	Q func(v, s int) float64
}

// Owner is the item that owns the query vertex: its write index (0 is the
// oldest), its offset, the distance from its source to the query, and the
// kernel at that source.
type Owner struct {
	Index  int
	Offset float64
	Rho    float64
	Q      float64
}

// QueryMass is one query vertex: vertices in distance order, with prefix sums
// of the source mass and of the source mass times the kernel.
type QueryMass struct {
	dist []int
	pPre []float64
	qPre []float64
	p0   float64
	qbar float64
}

// NewQueryMass sorts the vertices by distance from v under the base metric.
// p and p0 nil are uniform. qAt(s) is Q(v|s); nil is zero.
func NewQueryMass(g *Graph, v int, p, p0 []float64, qAt func(s int) float64) QueryMass {
	d := g.Distances(v, nil)
	idx := make([]int, g.N)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool {
		if d[idx[a]] != d[idx[b]] {
			return d[idx[a]] < d[idx[b]]
		}
		return idx[a] < idx[b]
	})
	m := QueryMass{
		dist: make([]int, g.N),
		pPre: make([]float64, g.N+1),
		qPre: make([]float64, g.N+1),
	}
	for k, s := range idx {
		m.dist[k] = d[s]
		ps := 1 / float64(g.N)
		if p != nil && s < len(p) {
			ps = p[s]
		}
		var qs float64
		if qAt != nil {
			qs = qAt(s)
		}
		m.pPre[k+1] = m.pPre[k] + ps
		m.qPre[k+1] = m.qPre[k] + ps*qs
	}
	m.qbar = m.qPre[g.N]
	m.p0 = 1 / float64(g.N)
	switch {
	case p0 != nil && v >= 0 && v < len(p0):
		m.p0 = p0[v]
	case p != nil && v >= 0 && v < len(p):
		m.p0 = p[v]
	}
	return m
}

// open is the source mass and the kernel mass strictly inside radius r.
func (m QueryMass) open(r float64) (pIn, qIn float64) {
	if r <= 0 || len(m.dist) == 0 {
		return 0, 0
	}
	k := sort.Search(len(m.dist), func(i int) bool { return float64(m.dist[i]) >= r })
	return m.pPre[k], m.qPre[k]
}

// closed is the source mass and the kernel mass at distance ≤ r, empty for r < 0.
func (m QueryMass) closed(r float64) (pIn, qIn float64) {
	if r < 0 || len(m.dist) == 0 {
		return 0, 0
	}
	k := sort.Search(len(m.dist), func(i int) bool { return float64(m.dist[i]) > r })
	return m.pPre[k], m.qPre[k]
}

// psi is the expected kernel at v over the sources and offsets of one
// competitor that leave the owner in place. openBall is the later-item ball;
// earlier items use the closed ball. radius(c) is that ball's radius at
// offset class c. A competitor that cannot leave the owner in place
// contributes 0, which is also the value once a later item's ball covers the
// kernel's reach.
func (m QueryMass) psi(openBall bool, radius func(float64) float64, off, w []float64) float64 {
	var num, den float64
	for i, c := range off {
		var pIn, qIn float64
		if openBall {
			pIn, qIn = m.open(radius(c))
		} else {
			pIn, qIn = m.closed(radius(c))
		}
		num += w[i] * (m.qbar - qIn)
		den += w[i] * (1 - pIn)
	}
	if den <= 0 {
		return 0
	}
	return num / den
}

func (st Stream) pi(age, K int) float64 {
	if age < 0 || age >= K {
		return 0
	}
	if len(st.Pi) == 0 {
		return 1 / float64(K)
	}
	if age >= len(st.Pi) {
		return 0
	}
	return st.Pi[age]
}

func (st Stream) at(v, s int) float64 {
	if st.Q != nil {
		return st.Q(v, s)
	}
	if v == s {
		return 1
	}
	return 0
}

func (st Stream) classes() (off, w []float64) {
	if len(st.Offset) == 0 {
		return []float64{0}, []float64{1}
	}
	off = st.Offset
	if len(st.Weight) != len(off) {
		w = make([]float64, len(off))
		u := 1 / float64(len(off))
		for i := range w {
			w[i] = u
		}
		return off, w
	}
	var s float64
	for _, x := range st.Weight {
		s += x
	}
	w = append([]float64(nil), st.Weight...)
	if s > 0 {
		for i := range w {
			w[i] /= s
		}
	}
	return off, w
}

func offsetSpan(off []float64) float64 {
	if len(off) == 0 {
		return 0
	}
	mn, mx := off[0], off[0]
	for _, c := range off[1:] {
		if c < mn {
			mn = c
		}
		if c > mx {
			mx = c
		}
	}
	return mx - mn
}

// Posterior is the probability that the owner is the query's target, given
// the query vertex, that this item owns it, and the owner's source and offset.
// K is the number of writes. Ages outside 0..K-1 are omitted.
func Posterior(K int, o Owner, m QueryMass, st Stream) float64 {
	if K < 1 || o.Index < 0 || o.Index >= K {
		return 0
	}
	a := K - 1 - o.Index
	num := st.Theta * st.pi(a, K) * o.Q
	D := (1-st.Theta)*m.p0 + num
	off, w := st.classes()
	bar := offsetSpan(off)
	newer, older := a, o.Index
	if st.Finite && st.Lambda > 0 {
		mp := int(math.Floor((st.Reach - o.Rho + bar) / st.Lambda))
		mm := int(math.Floor((o.Rho + bar) / st.Lambda))
		if mp < 0 {
			mp = 0
		}
		if mm < 0 {
			mm = 0
		}
		if mp < newer {
			newer = mp
		}
		if mm < older {
			older = mm
		}
	}
	for step := 1; step <= newer; step++ {
		D += st.Theta * st.pi(a-step, K) * m.psi(true, func(c float64) float64 {
			return o.Rho + st.Lambda*float64(step) + o.Offset - c
		}, off, w)
	}
	for step := 1; step <= older; step++ {
		D += st.Theta * st.pi(a+step, K) * m.psi(false, func(c float64) float64 {
			return o.Rho - st.Lambda*float64(step) + o.Offset - c
		}, off, w)
	}
	if older < o.Index {
		var tail float64
		for age := a + older + 1; age < K; age++ {
			tail += st.pi(age, K)
		}
		D += st.Theta * m.qbar * tail
	}
	if D <= 0 {
		return 0
	}
	return num / D
}

// Omega is the mixture weight (1-ε) times the posterior. ε outside [0,1] is clipped.
func Omega(K int, o Owner, m QueryMass, st Stream) float64 {
	e := st.Eps
	if e < 0 {
		e = 0
	}
	if e > 1 {
		e = 1
	}
	return (1 - e) * Posterior(K, o, m, st)
}

// ClassRetention is the probability that an item written at offset class
// still owns its source after age further writes, with earlier writes already
// in the field. tables are the source balls; weight nil weights them equally.
// A smaller offset is retained at least as well at every age.
func ClassRetention(tables []Ball, weight []float64, offsets, w []float64, class, lambda float64, earlier, age int) float64 {
	if len(tables) == 0 || age < 0 || earlier < 0 {
		return 0
	}
	off, ww := (&Stream{Offset: offsets, Weight: w}).classes()
	var S, tot float64
	for i, b := range tables {
		wt := 1.0
		if weight != nil && i < len(weight) {
			wt = weight[i]
		}
		tot += wt
		prod := 1.0
		for m := 1; m <= age; m++ {
			var ev float64
			for k, c := range off {
				ev += ww[k] * b.Open(lambda*float64(m)+class-c)
			}
			prod *= 1 - ev
		}
		for m := 1; m <= earlier; m++ {
			var ev float64
			for k, c := range off {
				ev += ww[k] * b.Closed(class-c-lambda*float64(m))
			}
			prod *= 1 - ev
		}
		S += wt * prod
	}
	if tot == 0 {
		return 0
	}
	return S / tot
}
