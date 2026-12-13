package hes

import (
	"math"
	"math/rand"
	"strconv"
	"testing"

	"gptrun/internal/rhfl"
)

func geoPi(K int, r float64) []float64 {
	p := make([]float64, K)
	var s float64
	for a := 0; a < K; a++ {
		p[a] = math.Pow(r, float64(a))
		s += p[a]
	}
	for a := range p {
		p[a] /= s
	}
	return p
}

func allDist(g *Graph) [][]int {
	d := make([][]int, g.N)
	for s := 0; s < g.N; s++ {
		d[s] = g.Distances(s, nil)
	}
	return d
}

func allBalls(g *Graph) []Ball {
	b := make([]Ball, g.N)
	for s := 0; s < g.N; s++ {
		b[s] = NewBall(g, s, nil, nil)
	}
	return b
}

// enumPosterior is the definition: the target prior times the kernel, averaged
// over every source and offset assignment in which j owns v and sits at sigma.
func enumPosterior(dist [][]int, K, v, j, sigma, ownerCls int, lambda float64, classes, w, pi []float64, theta, p0 float64, Q func(v, s int) float64) (float64, bool) {
	N := len(dist)
	C := len(classes)
	free := make([]int, 0, K-1)
	for i := 0; i < K; i++ {
		if i != j {
			free = append(free, i)
		}
	}
	base := N * C
	total := 1
	for range free {
		total *= base
	}
	var wJ, wAll float64
	src := make([]int, K)
	cls := make([]int, K)
	birth := make([]float64, K)
	for n := 0; n < total; n++ {
		x := n
		wt := 1.0
		src[j], cls[j] = sigma, ownerCls
		for _, i := range free {
			state := x % base
			x /= base
			src[i] = state % N
			cls[i] = state / N
			wt *= w[cls[i]]
		}
		for i := 0; i < K; i++ {
			birth[i] = -lambda*float64(i) + classes[cls[i]]
		}
		best, own := math.Inf(1), -1
		for i := 0; i < K; i++ {
			a := birth[i] + float64(dist[src[i]][v])
			if a < best || (a == best && (own < 0 || i < own)) {
				best, own = a, i
			}
		}
		if own != j {
			continue
		}
		wJ += theta * pi[K-1-j] * Q(v, sigma) * wt
		wAll += wJterm(theta, p0, pi, Q, v, j, src, wt, K)
	}
	if wAll == 0 {
		return 0, false
	}
	return wJ / wAll, true
}

func wJterm(theta, p0 float64, pi []float64, Q func(int, int) float64, v, j int, src []int, wt float64, K int) float64 {
	s := (1-theta)*p0*wt + theta*pi[K-1-j]*Q(v, src[j])*wt
	for i := 0; i < K; i++ {
		if i == j {
			continue
		}
		s += theta * pi[K-1-i] * Q(v, src[i]) * wt
	}
	return s
}

func massAt(g *Graph, dist [][]int, v int, Q func(int, int) float64) QueryMass {
	return NewQueryMass(g, v, nil, nil, func(s int) float64 { return Q(v, s) })
}

func TestExactPosteriorByHand(t *testing.T) {
	// Newest of 4, exact key, uniform ages, query on its source.
	// g = 0.125 / (0.5/16 + 0.125 + 0.5*(1/16)*0.75)
	g := torus(t, []int{4, 4}, 20, 1)
	K, N := 4, g.N
	pi := make([]float64, K)
	for i := range pi {
		pi[i] = 1 / float64(K)
	}
	st := Stream{Theta: 0.5, Lambda: 40, Pi: pi, Finite: true, Reach: 0}
	m := NewQueryMass(g, 3, nil, nil, func(s int) float64 {
		if s == 3 {
			return 1
		}
		return 0
	})
	got := Posterior(K, Owner{Index: K - 1, Rho: 0, Q: 1}, m, st)
	want := 0.125 / (0.5/float64(N) + 0.125 + 0.5*(1/float64(N))*0.75)
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("got %g want %g", got, want)
	}
}

func TestPosteriorMatchesEnumeration(t *testing.T) {
	g := torus(t, []int{8}, 25, 2)
	dist := allDist(g)
	cases := []struct {
		name    string
		K       int
		lambda  float64
		classes []float64
		w       []float64
		reach   float64
		ball    bool
		finite  bool
	}{
		{"exact", 4, 80, []float64{0}, []float64{1}, 0, false, true},
		{"exact full sum", 4, 80, []float64{0}, []float64{1}, 0, false, false},
		{"two offsets", 3, 60, []float64{0, 40}, []float64{0.7, 0.3}, 0, false, true},
		{"ball kernel", 3, 200, []float64{0}, []float64{1}, float64(g.Base), true, true},
		{"ball kernel full sum", 3, 200, []float64{0}, []float64{1}, float64(g.Base), true, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			Q := func(v, s int) float64 {
				if v == s {
					return 1
				}
				return 0
			}
			if tc.ball {
				Q = ballQ(dist, tc.reach)
			}
			pi := geoPi(tc.K, 0.8)
			theta := 0.6
			p0 := 1 / float64(g.N)
			checked := 0
			for v := 0; v < g.N; v += 3 {
				for j := 0; j < tc.K; j++ {
					for _, sigma := range []int{0, g.N / 2} {
						for ownerCls := 0; ownerCls < len(tc.classes); ownerCls++ {
							gotE, ok := enumPosterior(dist, tc.K, v, j, sigma, ownerCls, tc.lambda, tc.classes, tc.w, pi, theta, p0, Q)
							if !ok {
								continue
							}
							rho := float64(dist[sigma][v])
							m := massAt(g, dist, v, Q)
							st := Stream{
								Theta: theta, Lambda: tc.lambda, Pi: pi,
								Offset: tc.classes, Weight: tc.w,
								Reach: tc.reach, Finite: tc.finite,
								Q: Q,
							}
							got := Posterior(tc.K, Owner{Index: j, Offset: tc.classes[ownerCls], Rho: rho, Q: Q(v, sigma)}, m, st)
							if math.Abs(got-gotE) > 1e-9 {
								t.Fatalf("v %d j %d sigma %d: formula %g enumeration %g", v, j, sigma, got, gotE)
							}
							checked++
						}
					}
				}
			}
			if checked < 4 {
				t.Fatalf("only %d comparable conditionings", checked)
			}
		})
	}
}

func ballQ(dist [][]int, R float64) func(v, s int) float64 {
	n := len(dist)
	cnt := make([]int, n)
	for s := 0; s < n; s++ {
		for v := 0; v < n; v++ {
			if float64(dist[s][v]) <= R {
				cnt[s]++
			}
		}
	}
	return func(v, s int) float64 {
		if s < 0 || s >= n || cnt[s] == 0 || float64(dist[s][v]) > R {
			return 0
		}
		return 1 / float64(cnt[s])
	}
}

func TestClassRetentionMatchesEnumeration(t *testing.T) {
	g := torus(t, []int{2, 2}, 30, 4)
	dist := allDist(g)
	classes := []float64{0, 40}
	w := []float64{0.25, 0.75}
	lambda := 50.0
	earlier, age := 2, 2
	tabs := allBalls(g)
	for _, class := range classes {
		cls := 0
		if class == 40 {
			cls = 1
		}
		got := ClassRetention(tabs, nil, classes, w, class, lambda, earlier, age)
		want := enumRetention(dist, lambda, classes, w, cls, earlier, age)
		if math.Abs(got-want) > 1e-9 {
			t.Fatalf("class %g: formula %g enumeration %g", class, got, want)
		}
	}
}

func enumRetention(dist [][]int, lambda float64, classes, w []float64, ownerCls, earlier, age int) float64 {
	N := len(dist)
	C := len(classes)
	item := earlier
	base := N * C
	total := 1
	for i := 0; i < earlier+age; i++ {
		total *= base
	}
	var hit, tot float64
	for sItem := 0; sItem < N; sItem++ {
		for n := 0; n < total; n++ {
			x := n
			wt := 1.0
			src := make([]int, earlier+1+age)
			cls := make([]int, len(src))
			src[item], cls[item] = sItem, ownerCls
			for i := range src {
				if i == item {
					continue
				}
				state := x % base
				x /= base
				src[i] = state % N
				cls[i] = state / N
				wt *= w[cls[i]]
			}
			bItem := -lambda*float64(item) + classes[ownerCls]
			owns := true
			for i := range src {
				if i == item {
					continue
				}
				a := -lambda*float64(i) + classes[cls[i]] + float64(dist[src[i]][sItem])
				if a < bItem || (a == bItem && i < item) {
					owns = false
					break
				}
			}
			tot += wt
			if owns {
				hit += wt
			}
		}
	}
	return hit / tot
}

func TestPriorityIsMonotone(t *testing.T) {
	g := torus(t, []int{6, 6}, 40, 5)
	tabs := allBalls(g)
	classes := []float64{0, 80}
	w := []float64{0.5, 0.5}
	for age := 0; age <= 10; age++ {
		lo := ClassRetention(tabs, nil, classes, w, 0, 30, 12, age)
		hi := ClassRetention(tabs, nil, classes, w, 80, 30, 12, age)
		if lo < hi-1e-12 {
			t.Fatalf("age %d: offset 0 survives %g, offset 80 survives %g", age, lo, hi)
		}
	}
}

func TestOmegaAtReadsTheField(t *testing.T) {
	h, err := NewHES(Options{Dims: []int{8, 8}, Weight: 30, Jitter: 0.2, Seed: 9, Lambda: 70, Salience: -1, Classes: 1, RotN: 1})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		if _, err := h.Write(Item{IDs: []int{100 + i}, Text: strconv.Itoa(i)}); err != nil {
			t.Fatal(err)
		}
	}
	K := h.Writes()
	pi := geoPi(K, 0.7)
	st := Stream{Theta: 0.6, Eps: 0.2, Pi: pi, Finite: true, Reach: 0}
	st.Lambda = float64(h.Lambda())
	checked := 0
	for v := 0; v < h.G.N; v++ {
		pid := h.F.P[v]
		if pid < 0 {
			continue
		}
		g1, w1, ok := h.OmegaAt(v, st)
		if !ok {
			t.Fatal("index missing")
		}
		src := h.F.SrcOf[pid]
		rho := float64(h.F.T[v] - h.F.BirthOf[pid])
		if src == v && rho != 0 {
			t.Fatalf("query is the source, field distance %g", rho)
		}
		if src >= 0 && h.F.P[src] == pid {
			if d := float64(h.F.T[src] - h.F.BirthOf[pid]); d != 0 {
				t.Fatalf("source %d still owned, field distance %g", src, d)
			}
		}
		q := 0.0
		if src == v {
			q = 1
		}
		m := NewQueryMass(h.G, v, nil, nil, func(s int) float64 {
			if s == v {
				return 1
			}
			return 0
		})
		o := Owner{Index: h.F.IndexOf[pid], Offset: float64(h.F.OffsetOf[pid]), Rho: rho, Q: q}
		g2 := Posterior(K, o, m, st)
		w2 := Omega(K, o, m, st)
		if math.Abs(g1-g2) > 1e-12 || math.Abs(w1-w2) > 1e-12 {
			t.Fatalf("v %d: field %g/%g manual %g/%g", v, g1, w1, g2, w2)
		}
		checked++
		if checked > 8 {
			break
		}
	}
	if checked == 0 {
		t.Fatal("no owned vertex")
	}
	path := t.TempDir() + "/c.hes"
	if err := h.Save(path); err != nil {
		t.Fatal(err)
	}
	h2, err := LoadHES(path)
	if err != nil {
		t.Fatal(err)
	}
	for v := 0; v < h.G.N; v++ {
		if h.F.P[v] < 0 {
			continue
		}
		a, _, ok1 := h.OmegaAt(v, st)
		b, _, ok2 := h2.OmegaAt(v, st)
		if !ok1 || !ok2 || math.Abs(a-b) > 1e-12 {
			t.Fatalf("load v %d: %g %v vs %g %v", v, a, ok1, b, ok2)
		}
		break
	}
}

type predHit struct {
	y, pay int
	omega  float64
	pM     []float64
}

func (h predHit) nll(omega float64) float64 {
	p := rhfl.Mix(h.pM, h.pay, omega)
	x := p[h.y]
	if x < 1e-12 {
		x = 1e-12
	}
	return -math.Log(x)
}

func (h predHit) hit(omega float64) bool {
	p := rhfl.Mix(h.pM, h.pay, omega)
	m := 0
	for i, x := range p {
		if x > p[m] {
			m = i
		}
	}
	return m == h.y
}

func meanNLL(hs []predHit, omegaOf func(predHit) float64) float64 {
	if len(hs) == 0 {
		return 0
	}
	var s float64
	for _, h := range hs {
		s += h.nll(omegaOf(h))
	}
	return s / float64(len(hs))
}

func accOf(hs []predHit, omegaOf func(predHit) float64) float64 {
	if len(hs) == 0 {
		return 0
	}
	n := 0
	for _, h := range hs {
		if h.hit(omegaOf(h)) {
			n++
		}
	}
	return float64(n) / float64(len(hs))
}

func tuneAlpha(hs []predHit) float64 {
	bestA, best := 0.0, math.Inf(1)
	for i := 0; i <= 20; i++ {
		a := float64(i) / 20
		n := meanNLL(hs, func(predHit) float64 { return a })
		if n < best {
			best, bestA = n, a
		}
	}
	return bestA
}

func drawPi(rng *rand.Rand, pi []float64) int {
	u := rng.Float64()
	var s float64
	for i, p := range pi {
		s += p
		if u <= s {
			return i
		}
	}
	return len(pi) - 1
}

func drawP(rng *rand.Rand, p []float64) int {
	return drawPi(rng, p)
}

func biasedModel(V int) []float64 {
	p := make([]float64, V)
	p[0] = 0.45
	share := 0.55 / float64(V-1)
	for i := 1; i < V; i++ {
		p[i] = share
	}
	return p
}

// specStream draws the note's own stream: i.i.d. sources, constant offsets,
// a target chosen by age, exact keys, and the payload law the mixture assumes.
func specStream(rng *rand.Rand, g *Graph) []predHit {
	const (
		K     = 16
		V     = 8
		lam   = 90
		theta = 0.65
		eps   = 0.12
	)
	pM := biasedModel(V)
	f, _ := NewEik(g, S5)
	src := make([]int, 0, K)
	birth := make([]int, 0, K)
	tok := make([]int, 0, K)
	var hits []predHit
	for i := 0; i < K; i++ {
		if i >= 5 {
			Kc := i
			pi := geoPi(Kc, 0.72)
			H := -1
			if rng.Float64() < theta {
				H = Kc - 1 - drawPi(rng, pi)
			}
			v := rng.Intn(g.N)
			if H >= 0 {
				v = src[H]
			}
			pid := f.P[v]
			if pid >= 0 {
				j, _ := strconv.Atoi(f.Payload[pid])
				y := drawP(rng, pM)
				if H == j && rng.Float64() >= eps {
					y = tok[j]
				}
				st := Stream{Theta: theta, Eps: eps, Lambda: lam, Pi: pi, Finite: true, Reach: 0}
				m := NewQueryMass(g, v, nil, nil, func(s int) float64 {
					if s == v {
						return 1
					}
					return 0
				})
				q := 0.0
				if src[j] == v {
					q = 1
				}
				o := Owner{Index: j, Rho: float64(f.T[v] - birth[j]), Q: q}
				hits = append(hits, predHit{
					y: y, pay: tok[j], omega: Omega(Kc, o, m, st),
					pM: append([]float64(nil), pM...),
				})
			}
		}
		s := rng.Intn(g.N)
		b := -lam * i
		src = append(src, s)
		birth = append(birth, b)
		tok = append(tok, rng.Intn(V))
		if _, err := f.March(s, b, g.W, strconv.Itoa(i), nil); err != nil {
			panic(err)
		}
	}
	return hits
}

// zipfStream repeats a few contexts. Sources and surprise offsets are
// correlated, which the note's independence assumption does not cover.
// fit, when non-nil, is filled from the queries; when nil, st is the plug-in
// used to score.
func zipfStream(rng *rand.Rand, g *Graph, st *Stream, fit *zipfFit) []predHit {
	const (
		K      = 22
		nCtx   = 8
		lam    = 80
		bar    = 100
		pFresh = 0.22
		pHit   = 0.55
		V      = 12
	)
	ctxSrc := make([]int, nCtx)
	ctxTok := make([]int, nCtx)
	for c := 0; c < nCtx; c++ {
		ctxSrc[c] = c * (g.N / nCtx)
		ctxTok[c] = c % V
	}
	zip := make([]float64, nCtx)
	var zs float64
	for c := 0; c < nCtx; c++ {
		zip[c] = 1 / float64(c+1)
		zs += zip[c]
	}
	for c := range zip {
		zip[c] /= zs
	}
	f, _ := NewEik(g, S5)
	var src, birth, tok, off []int
	last := map[int]int{}
	counts := make([]float64, V)
	var hits []predHit
	Q := func(v, s int) float64 {
		p := (1 - pHit) / float64(g.N)
		if v == s {
			p += pHit
		}
		return p
	}
	for i := 0; i < K; i++ {
		fresh := rng.Float64() < pFresh
		c := -1
		var s, y, offset int
		if fresh {
			s = rng.Intn(g.N)
			y = rng.Intn(V)
			offset = 0
		} else {
			c = drawPi(rng, zip)
			s = ctxSrc[c]
			y = ctxTok[c]
			if prev, ok := last[c]; ok && i-prev <= 4 {
				offset = bar
			}
		}
		if i >= 6 {
			H := -1
			if c >= 0 {
				if prev, ok := last[c]; ok {
					H = prev
				}
			}
			v := s
			if rng.Float64() >= pHit {
				v = rng.Intn(g.N)
			}
			pid := f.P[v]
			if pid >= 0 {
				j, _ := strconv.Atoi(f.Payload[pid])
				if fit != nil {
					fit.n++
					if H >= 0 {
						fit.targets++
						age := i - 1 - H
						for len(fit.ages) <= age {
							fit.ages = append(fit.ages, 0)
						}
						fit.ages[age]++
						if H == j {
							fit.owned++
							if y != tok[j] {
								fit.slips++
							}
						}
					}
				}
				var use Stream
				if st != nil {
					use = *st
					use.Lambda = lam
					use.Pi = fitPi(use.Pi, i)
					use.Q = Q
				}
				pM := laplace(counts)
				var omega float64
				if st != nil {
					m := NewQueryMass(g, v, nil, nil, func(s int) float64 { return Q(v, s) })
					o := Owner{Index: j, Offset: float64(off[j]), Rho: float64(f.T[v] - birth[j]), Q: Q(v, src[j])}
					omega = Omega(i, o, m, use)
				}
				hits = append(hits, predHit{y: y, pay: tok[j], omega: omega, pM: pM})
			}
		}
		b := -lam*i + offset
		src = append(src, s)
		birth = append(birth, b)
		tok = append(tok, y)
		off = append(off, offset)
		counts[y]++
		if c >= 0 {
			last[c] = i
		}
		if _, err := f.March(s, b, g.W, strconv.Itoa(i), nil); err != nil {
			panic(err)
		}
	}
	if fit != nil {
		var n0, n1 int
		for _, o := range off {
			if o == 0 {
				n0++
			} else {
				n1++
			}
		}
		fit.off0, fit.off1 = n0, n1
	}
	return hits
}

type zipfFit struct {
	n, targets, owned, slips int
	ages                     []int
	off0, off1               int
}

func (f zipfFit) stream(K int) Stream {
	theta := float64(f.targets+1) / float64(f.n+2)
	eps := 0.0
	if f.owned+2 > 0 {
		eps = float64(f.slips+1) / float64(f.owned+2)
	}
	return Stream{
		Theta: theta, Eps: eps,
		Pi:     fitPiCounts(f.ages, K),
		Offset: []float64{0, 100},
		Weight: []float64{float64(f.off0), float64(f.off1)},
	}
}

func fitPi(pi []float64, K int) []float64 {
	if K <= 0 {
		return nil
	}
	if len(pi) == K {
		return pi
	}
	p := make([]float64, K)
	var s float64
	for a := 0; a < K; a++ {
		if a < len(pi) {
			p[a] = pi[a]
		}
		s += p[a]
	}
	if s <= 0 {
		u := 1 / float64(K)
		for a := range p {
			p[a] = u
		}
		return p
	}
	for a := range p {
		p[a] /= s
	}
	return p
}

func fitPiCounts(counts []int, K int) []float64 {
	p := make([]float64, K)
	var s float64
	for a := 0; a < K; a++ {
		c := 0.5
		if a < len(counts) {
			c += float64(counts[a])
		}
		p[a] = c
		s += c
	}
	for a := range p {
		p[a] /= s
	}
	return p
}

func laplace(counts []float64) []float64 {
	p := make([]float64, len(counts))
	var s float64
	for i, c := range counts {
		p[i] = c + 0.5
		s += p[i]
	}
	for i := range p {
		p[i] /= s
	}
	return p
}

func splitStreams(rng *rand.Rand, g *Graph, n int, draw func(*rand.Rand, *Graph) []predHit) (train, test []predHit) {
	for i := 0; i < n; i++ {
		train = append(train, draw(rng, g)...)
	}
	for i := 0; i < n; i++ {
		test = append(test, draw(rng, g)...)
	}
	return train, test
}

func TestCalibratedImprovesTheNotesStream(t *testing.T) {
	rng := rand.New(rand.NewSource(20261123))
	g := torus(t, []int{8, 8}, 40, 11)
	train, test := splitStreams(rng, g, 24, specStream)
	alpha := tuneAlpha(train)
	model := meanNLL(test, func(predHit) float64 { return 0 })
	constant := meanNLL(test, func(predHit) float64 { return alpha })
	cal := meanNLL(test, func(h predHit) float64 { return h.omega })
	accM := accOf(test, func(predHit) float64 { return 0 })
	accC := accOf(test, func(predHit) float64 { return alpha })
	accK := accOf(test, func(h predHit) float64 { return h.omega })
	t.Logf("notes stream  n %d  α %.2f", len(test), alpha)
	t.Logf("  nll   model %.3f  constant %.3f  calibrated %.3f", model, constant, cal)
	t.Logf("  acc   model %.3f  constant %.3f  calibrated %.3f", accM, accC, accK)
	if !(cal < model-0.05) {
		t.Fatalf("calibrated nll %.3f is not below the model %.3f", cal, model)
	}
	if cal > constant+0.02 {
		t.Fatalf("calibrated nll %.3f is worse than the tuned constant %.3f (α %.2f)", cal, constant, alpha)
	}
}

func TestCalibratedOnARepeatedStream(t *testing.T) {
	rng := rand.New(rand.NewSource(20261124))
	g := torus(t, []int{8, 8}, 40, 12)
	var pooled zipfFit
	var train []predHit
	for i := 0; i < 20; i++ {
		var one zipfFit
		train = append(train, zipfStream(rng, g, nil, &one)...)
		pooled.n += one.n
		pooled.targets += one.targets
		pooled.owned += one.owned
		pooled.slips += one.slips
		pooled.off0 += one.off0
		pooled.off1 += one.off1
		for a, c := range one.ages {
			for len(pooled.ages) <= a {
				pooled.ages = append(pooled.ages, 0)
			}
			pooled.ages[a] += c
		}
	}
	st := pooled.stream(22)
	alpha := tuneAlpha(train)
	// Rescore the train hits' omega with the fitted stream by drawing a fresh
	// test under that stream. The train slice above was scored at omega 0
	// because st was nil, which is what the constant's tuner needs: it ignores
	// omega and only reads pM, y and pay. Test draws use the fit.
	var test []predHit
	for i := 0; i < 20; i++ {
		test = append(test, zipfStream(rng, g, &st, nil)...)
	}
	model := meanNLL(test, func(predHit) float64 { return 0 })
	constant := meanNLL(test, func(predHit) float64 { return alpha })
	cal := meanNLL(test, func(h predHit) float64 { return h.omega })
	accM := accOf(test, func(predHit) float64 { return 0 })
	accC := accOf(test, func(predHit) float64 { return alpha })
	accK := accOf(test, func(h predHit) float64 { return h.omega })
	t.Logf("repeated contexts  n %d  θ %.2f  ε %.2f  α %.2f  offsets %d/%d",
		len(test), st.Theta, st.Eps, alpha, pooled.off0, pooled.off1)
	t.Logf("  nll   model %.3f  constant %.3f  calibrated %.3f", model, constant, cal)
	t.Logf("  acc   model %.3f  constant %.3f  calibrated %.3f", accM, accC, accK)
	if !(cal < model-0.05) {
		t.Fatalf("calibrated nll %.3f is not below the model %.3f", cal, model)
	}
}
