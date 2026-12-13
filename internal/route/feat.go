package route

import (
	"math"
	"math/rand"
	"sort"
)

// Bins is the hashed n-gram width of the routing note.
const Bins = 256

// The experiment's FNV-1a basis is the 19-digit constant in its source, not
// the 20-digit basis of the published FNV-1a. The prime is the usual one.
const (
	fnvBasis = uint64(1469598103934665603)
	fnvPrime = uint64(1099511628211)
)

// Hash is that FNV-1a over the Unicode code points of s.
func Hash(s string) uint64 {
	x := fnvBasis
	for _, ch := range s {
		x ^= uint64(ch)
		x *= fnvPrime
	}
	return x
}

// HashExpert is the note's hash router: the last two characters, modulo E.
func HashExpert(lastTwo string, experts int) int {
	if experts < 1 {
		return 0
	}
	return int(Hash(lastTwo) % uint64(experts))
}

// Features is the decayed bag of hashed character n-grams, n = 1..4, decay
// 0.8, one row per rune of text. Row t sees the prefix ending at t.
func Features(text string) [][]float64 {
	r := []rune(text)
	feat := make([]float64, Bins)
	out := make([][]float64, len(r))
	for t := 0; t < len(r); t++ {
		for i := range feat {
			feat[i] *= 0.8
		}
		for n := 1; n <= 4; n++ {
			if t-n+1 < 0 {
				continue
			}
			g := string(r[t-n+1 : t+1])
			feat[Hash(g)%Bins] += 1
		}
		out[t] = append([]float64(nil), feat...)
	}
	return out
}

// Cuts are the interior training quantiles that bin one projected axis onto
// side buckets. The quantile is the linear one: position q·(n−1) interpolated
// between the two surrounding sorted samples, q = k/side.
func Cuts(xs []float64, side int) []float64 {
	if side < 2 || len(xs) == 0 {
		return nil
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	n := len(s)
	cuts := make([]float64, side-1)
	for k := 1; k < side; k++ {
		pos := float64(k) / float64(side) * float64(n-1)
		lo := int(math.Floor(pos))
		hi := lo + 1
		if hi >= n {
			hi = n - 1
		}
		f := pos - float64(lo)
		cuts[k-1] = s[lo]*(1-f) + s[hi]*f
	}
	return cuts
}

// Bin is the left-insertion bucket of x into sorted cuts. It lies in
// 0..len(cuts).
func Bin(cuts []float64, x float64) int {
	return sort.Search(len(cuts), func(i int) bool { return cuts[i] >= x })
}

// Map is the note's key map: a fixed projection of the n-gram bag into the
// plane, then training-quantile bins onto a side×side grid.
type Map struct {
	Side int
	W    [][2]float64
	Cut  [2][]float64
}

// Project returns the two coordinates of one feature row.
func (m Map) Project(feat []float64) (float64, float64) {
	var z0, z1 float64
	n := len(feat)
	if n > len(m.W) {
		n = len(m.W)
	}
	for i := 0; i < n; i++ {
		z0 += feat[i] * m.W[i][0]
		z1 += feat[i] * m.W[i][1]
	}
	return z0, z1
}

// Vertex is the grid vertex of one feature row.
func (m Map) Vertex(feat []float64) int {
	z0, z1 := m.Project(feat)
	side := m.Side
	if side < 1 {
		side = 1
	}
	return Bin(m.Cut[0], z0)*side + Bin(m.Cut[1], z1)
}

// FitMap draws a Gaussian projection and sets the cuts from the training
// rows. W has one row per feature bin.
func FitMap(train [][]float64, bins, side int, rng *rand.Rand) Map {
	if bins < 1 {
		bins = Bins
	}
	if side < 1 {
		side = 1
	}
	m := Map{Side: side, W: make([][2]float64, bins)}
	for i := range m.W {
		m.W[i][0] = rng.NormFloat64()
		m.W[i][1] = rng.NormFloat64()
	}
	z0 := make([]float64, len(train))
	z1 := make([]float64, len(train))
	for i, row := range train {
		z0[i], z1[i] = m.Project(row)
	}
	m.Cut[0] = Cuts(z0, side)
	m.Cut[1] = Cuts(z1, side)
	return m
}

// Centroids is Lloyd's method in the plane. Empty clusters are reseeded to a
// training point. Ties in the assignment keep the smallest centroid index.
// The result has k rows when the input has at least one point and k ≥ 1.
func Centroids(pts [][2]float64, k, iters int, rng *rand.Rand) [][2]float64 {
	if k < 1 || len(pts) == 0 {
		return nil
	}
	if iters <= 0 {
		iters = 30
	}
	if k > len(pts) {
		k = len(pts)
	}
	perm := rng.Perm(len(pts))
	c := make([][2]float64, k)
	for i := 0; i < k; i++ {
		c[i] = pts[perm[i]]
	}
	asg := make([]int, len(pts))
	for iter := 0; iter < iters; iter++ {
		stable := true
		for i, p := range pts {
			b := 0
			best := dist2(p, c[0])
			for e := 1; e < k; e++ {
				d := dist2(p, c[e])
				if d < best {
					best, b = d, e
				}
			}
			if asg[i] != b {
				stable = false
				asg[i] = b
			}
		}
		if iter > 0 && stable {
			break
		}
		sum := make([][2]float64, k)
		cnt := make([]int, k)
		for i, p := range pts {
			e := asg[i]
			sum[e][0] += p[0]
			sum[e][1] += p[1]
			cnt[e]++
		}
		for e := range c {
			if cnt[e] == 0 {
				c[e] = pts[rng.Intn(len(pts))]
				continue
			}
			c[e][0] = sum[e][0] / float64(cnt[e])
			c[e][1] = sum[e][1] / float64(cnt[e])
		}
	}
	return c
}

func dist2(a, b [2]float64) float64 {
	dx := a[0] - b[0]
	dy := a[1] - b[1]
	return dx*dx + dy*dy
}

// Sources keeps the first E distinct vertices of want, then draws further
// distinct vertices from p until E are collected or the draw gives up.
func Sources(want []int, experts, n int, p []float64, rng *rand.Rand) []int {
	if experts < 1 || n < 1 {
		return nil
	}
	seen := map[int]bool{}
	var out []int
	add := func(v int) {
		if v < 0 || v >= n || seen[v] || len(out) >= experts {
			return
		}
		seen[v] = true
		out = append(out, v)
	}
	for _, v := range want {
		add(v)
	}
	for guard := 0; len(out) < experts && guard < experts*n+8; guard++ {
		add(Pick(rng, p, n))
	}
	return out
}
