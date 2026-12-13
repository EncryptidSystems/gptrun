// Eikonal expert routing from the routing note. An expert owns the vertices
// where its arrival b_e + d(s_e, v) is smallest. Ties keep the smallest
// expert index. The learned router inside a checkpoint is a different rule
// and is left alone: the note found this ownership rule does not improve
// bits per character over a hash of the last two characters. What it does
// provide is a load the ownership law predicts, and, once the offsets are
// balanced, a more even load.
package route

import (
	"math"
	"math/rand"
	"sort"

	"gptrun/internal/hes"
)

// Winner is the expert of least cost. Ties keep the smallest index.
// An empty row returns -1.
func Winner(cost []float64) int {
	if len(cost) == 0 {
		return -1
	}
	best, bi := cost[0], 0
	for e := 1; e < len(cost); e++ {
		if cost[e] < best {
			best, bi = cost[e], e
		}
	}
	return bi
}

// Assign is Winner on each row. b is added to column e; nil means no offset.
func Assign(cost [][]float64, b []float64) []int {
	out := make([]int, len(cost))
	for i, row := range cost {
		if len(b) == 0 {
			out[i] = Winner(row)
			continue
		}
		c := make([]float64, len(row))
		for e := range row {
			add := 0.0
			if e < len(b) {
				add = b[e]
			}
			c[e] = row[e] + add
		}
		out[i] = Winner(c)
	}
	return out
}

// Costs is the geodesic cost of each position under each expert source.
// rows[s][v] is d(s, v). vert[i] is the vertex of position i. src[e] is
// expert e's source.
func Costs(rows [][]int, vert, src []int) [][]float64 {
	out := make([][]float64, len(vert))
	for i, v := range vert {
		out[i] = make([]float64, len(src))
		for e, s := range src {
			out[i][e] = float64(rows[s][v])
		}
	}
	return out
}

// Loads is the fraction of the marked positions assigned to each expert.
// A nil mask counts every position.
func Loads(assign []int, experts int, mask []bool) []float64 {
	l := make([]float64, experts)
	n := 0
	for i, e := range assign {
		if mask != nil && (i >= len(mask) || !mask[i]) {
			continue
		}
		if e >= 0 && e < experts {
			l[e]++
		}
		n++
	}
	if n == 0 {
		return l
	}
	for e := range l {
		l[e] /= float64(n)
	}
	return l
}

// Stats is the note's load summary: max/mean, coefficient of variation, and
// min/mean. Mean is 1/E for a distribution, so max/mean is max·E.
type Stats struct {
	MaxOverMean float64
	CV          float64
	MinOverMean float64
}

// Summarize reports Stats for a load vector.
func Summarize(l []float64) Stats {
	if len(l) == 0 {
		return Stats{}
	}
	var sum float64
	mn, mx := l[0], l[0]
	for _, x := range l {
		sum += x
		if x < mn {
			mn = x
		}
		if x > mx {
			mx = x
		}
	}
	mean := sum / float64(len(l))
	if mean == 0 {
		return Stats{}
	}
	var v float64
	for _, x := range l {
		d := x - mean
		v += d * d
	}
	v /= float64(len(l))
	return Stats{MaxOverMean: mx / mean, CV: math.Sqrt(v) / mean, MinOverMean: mn / mean}
}

// Balance chooses additive expert offsets so the loads of score's rows are
// closer to equal. score[i][e] is a cost, lower wins. The procedure is the
// note's: 600 decaying-step updates (or iters, when positive), and the
// offsets that posted the lowest maximum load are the ones returned. The
// zero vector is a candidate, so the returned loads are at least as even as
// the unweighted assignment on these rows.
func Balance(score [][]float64, iters int) []float64 {
	if len(score) == 0 || len(score[0]) == 0 {
		return nil
	}
	if iters <= 0 {
		iters = 600
	}
	E := len(score[0])
	b := make([]float64, E)
	var dev []float64
	for _, row := range score {
		var mean float64
		n := len(row)
		for _, s := range row {
			mean += s
		}
		mean /= float64(n)
		for _, s := range row {
			d := s - mean
			if d < 0 {
				d = -d
			}
			dev = append(dev, d)
		}
	}
	scale := median(dev)
	best := math.Inf(1)
	bestb := append([]float64(nil), b...)
	for k := 0; k < iters; k++ {
		a := Assign(score, b)
		l := Loads(a, E, nil)
		mm := 0.0
		for _, x := range l {
			if x > mm {
				mm = x
			}
		}
		mm *= float64(E)
		if mm < best {
			best = mm
			bestb = append([]float64(nil), b...)
		}
		step := (0.2 / (1 + float64(k)/50)) * scale
		for e := range b {
			b[e] += step * (l[e]*float64(E) - 1)
		}
	}
	return bestb
}

func median(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	s := append([]float64(nil), x...)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// ExpectedLoad is the ownership law's expected fraction of query vertices
// owned by each expert. Expert e is the e-th expert added: its key is −λ·e,
// so e = 0 is the oldest and e = experts−1 is the newest. Sources are drawn
// i.i.d. from p (nil is uniform). Queries are drawn from q (nil is uniform).
// The probability an expert owns v is OwnProb of the laws note, averaged
// over the source.
func ExpectedLoad(g *hes.Graph, p, q []float64, experts int, lambda float64) []float64 {
	pred := make([]float64, experts)
	if g == nil || experts < 1 || g.N == 0 {
		return pred
	}
	for v := 0; v < g.N; v++ {
		qv := massAt(q, v, g.N)
		if qv == 0 {
			continue
		}
		ball := hes.NewBall(g, v, nil, p)
		ds := g.Distances(v, nil)
		for s := 0; s < g.N; s++ {
			ps := massAt(p, s, g.N)
			if ps == 0 {
				continue
			}
			rho := float64(ds[s])
			w := qv * ps
			for e := 0; e < experts; e++ {
				pred[e] += w * hes.OwnProb(ball, rho, lambda, experts-1-e, e+1)
			}
		}
	}
	return pred
}

func massAt(p []float64, i, n int) float64 {
	if p == nil {
		return 1 / float64(n)
	}
	if i < 0 || i >= len(p) {
		return 0
	}
	return p[i]
}

// SimLoad is the note's Monte Carlo: trials independent source draws, keys
// −λ·e, ownership by the least arrival, tallied under q. It is the check on
// ExpectedLoad, not a second routing rule.
func SimLoad(g *hes.Graph, p, q []float64, experts int, lambda float64, trials int, rng *rand.Rand) []float64 {
	mc := make([]float64, experts)
	if g == nil || experts < 1 || trials < 1 || g.N == 0 {
		return mc
	}
	rows := make([][]int, g.N)
	for s := 0; s < g.N; s++ {
		rows[s] = g.Distances(s, nil)
	}
	acc := make([]float64, experts)
	for t := 0; t < trials; t++ {
		src := make([]int, experts)
		for e := range src {
			src[e] = Pick(rng, p, g.N)
		}
		for e := range acc {
			acc[e] = 0
		}
		for v := 0; v < g.N; v++ {
			qv := massAt(q, v, g.N)
			if qv == 0 {
				continue
			}
			best, bi := math.Inf(1), 0
			for e, s := range src {
				a := -lambda*float64(e) + float64(rows[s][v])
				if a < best {
					best, bi = a, e
				}
			}
			acc[bi] += qv
		}
		for e := range mc {
			mc[e] += acc[e]
		}
	}
	for e := range mc {
		mc[e] /= float64(trials)
	}
	return mc
}

// Pick draws an index from p. A nil p is uniform on n. The last positive
// mass catches a rounding gap at the end of the distribution.
func Pick(rng *rand.Rand, p []float64, n int) int {
	if n < 1 {
		return 0
	}
	u := rng.Float64()
	if p == nil {
		i := int(u * float64(n))
		if i >= n {
			i = n - 1
		}
		return i
	}
	var c float64
	last := 0
	for i := 0; i < n && i < len(p); i++ {
		if p[i] > 0 {
			last = i
		}
		c += p[i]
		if u < c {
			return i
		}
	}
	return last
}
