package route

import (
	"math"
	"math/rand"
	"strings"
	"testing"

	"gptrun/internal/hes"
	"gptrun/internal/wb"
)

func TestWinnerKeepsTheSmallestIndex(t *testing.T) {
	if Winner([]float64{3, 3, 2}) != 2 || Winner([]float64{1, 1, 4}) != 0 {
		t.Fatal("tie break")
	}
}

func TestBalanceDoesNotWorsenThePeak(t *testing.T) {
	var score [][]float64
	for i := 0; i < 400; i++ {
		score = append(score, []float64{
			float64(i % 5),
			float64((i+1)%5) + 0.5,
			float64((i+2)%5) + 1,
			float64((i+3)%5) + 1.5,
		})
	}
	plain := Summarize(Loads(Assign(score, nil), 4, nil))
	b := Balance(score, 600)
	got := Summarize(Loads(Assign(score, b), 4, nil))
	if got.MaxOverMean > plain.MaxOverMean+1e-9 {
		t.Fatalf("balanced peak %g worse than %g offsets %v", got.MaxOverMean, plain.MaxOverMean, b)
	}
}

func TestNewestOwnsEverythingPastTheDiameter(t *testing.T) {
	g, err := hes.Grid(2, 10, 10, 1)
	if err != nil {
		t.Fatal(err)
	}
	pred := ExpectedLoad(g, nil, nil, 2, 25)
	if math.Abs(pred[0]) > 1e-12 || math.Abs(pred[1]-1) > 1e-12 {
		t.Fatalf("load %v", pred)
	}
}

func TestExpectedLoadMatchesEnumeration(t *testing.T) {
	g, err := hes.Grid(2, 10, 12, 3)
	if err != nil {
		t.Fatal(err)
	}
	for _, lam := range []float64{0, 15} {
		pred := ExpectedLoad(g, nil, nil, 2, lam)
		enum := enumerate(g, 2, lam)
		for e := range pred {
			if math.Abs(pred[e]-enum[e]) > 1e-9 {
				t.Fatalf("λ %g expert %d pred %g enum %g", lam, e, pred[e], enum[e])
			}
		}
		var s float64
		for _, x := range pred {
			s += x
		}
		if math.Abs(s-1) > 1e-9 {
			t.Fatalf("λ %g load sums to %g", lam, s)
		}
	}
	rng := rand.New(rand.NewSource(1))
	mc := SimLoad(g, nil, nil, 2, 15, 2000, rng)
	pred := ExpectedLoad(g, nil, nil, 2, 15)
	for e := range pred {
		if math.Abs(pred[e]-mc[e]) > 0.04 {
			t.Fatalf("expert %d pred %g mc %g", e, pred[e], mc[e])
		}
	}
}

func enumerate(g *hes.Graph, experts int, lambda float64) []float64 {
	rows := make([][]int, g.N)
	for s := 0; s < g.N; s++ {
		rows[s] = g.Distances(s, nil)
	}
	acc := make([]float64, experts)
	var ntuple float64
	var walk func(src []int)
	walk = func(src []int) {
		if len(src) == experts {
			ntuple++
			for v := 0; v < g.N; v++ {
				best, bi := math.Inf(1), 0
				for e, s := range src {
					a := -lambda*float64(e) + float64(rows[s][v])
					if a < best {
						best, bi = a, e
					}
				}
				acc[bi]++
			}
			return
		}
		for s := 0; s < g.N; s++ {
			next := append(append([]int{}, src...), s)
			walk(next)
		}
	}
	walk(nil)
	for e := range acc {
		acc[e] /= ntuple * float64(g.N)
	}
	return acc
}

func TestRoutersOnOneAlphabet(t *testing.T) {
	const n = 700 + 180 + 1
	for _, tc := range []struct {
		name, a, b string
	}{
		{"two phrases", "the cat sat on the mat ", "and the dog ran past "},
		{"one phrase", "the cat sat on the mat ", "the cat sat on the mat "},
	} {
		t.Run(tc.name, func(t *testing.T) {
			measureRouters(t, corpus(n, tc.a, tc.b))
		})
	}
}

func measureRouters(t *testing.T, text string) {
	const (
		trainN = 700
		testN  = 180
		t0     = 24
		order  = 3
		E      = 4
		side   = 6
	)
	feat := Features(text)
	var pos []int
	var trainRows [][]float64
	var trainMask []bool
	for t := t0; t < trainN+testN; t++ {
		pos = append(pos, t)
		trainMask = append(trainMask, t < trainN)
		if t < trainN {
			trainRows = append(trainRows, feat[t])
		}
	}
	rng := rand.New(rand.NewSource(0))
	km := FitMap(trainRows, Bins, side, rng)
	vert := make([]int, len(pos))
	var trainVert []int
	for i, t := range pos {
		vert[i] = km.Vertex(feat[t])
		if trainMask[i] {
			trainVert = append(trainVert, vert[i])
		}
	}
	g, err := hes.Grid(side, 80, 120, 1)
	if err != nil {
		t.Fatal(err)
	}
	rows := make([][]int, g.N)
	for s := 0; s < g.N; s++ {
		rows[s] = g.Distances(s, nil)
	}
	p := vertexLaw(trainVert, g.N)
	placeZ := make([][2]float64, len(trainRows))
	for i, row := range trainRows {
		z0, z1 := km.Project(row)
		placeZ[i] = [2]float64{z0, z1}
	}
	var want []int
	for _, c := range Centroids(placeZ, E, 40, rng) {
		want = append(want, Bin(km.Cut[0], c[0])*side+Bin(km.Cut[1], c[1]))
	}
	srcPlace := Sources(want, E, g.N, p, rng)
	srcRand := Sources(nil, E, g.N, p, rng)
	if len(srcPlace) != E || len(srcRand) != E {
		t.Fatalf("sources place %v rand %v", srcPlace, srcRand)
	}
	costPlace := Costs(rows, vert, srcPlace)
	costRand := Costs(rows, vert, srcRand)
	bal := Balance(trainCosts(costPlace, trainMask), 600)
	assign := map[string][]int{
		"hash":      hashAssign(text, pos, E),
		"eik-rand":  Assign(costRand, nil),
		"eik-place": Assign(costPlace, nil),
		"eik-bal":   Assign(costPlace, bal),
	}
	dense := bitsAt(text, pos, trainMask, order, nil)
	bpc := map[string]float64{}
	t.Logf("dense %.4f bits/char", dense)
	for _, name := range []string{"hash", "eik-rand", "eik-place", "eik-bal"} {
		bpc[name] = bitsAt(text, pos, trainMask, order, assign[name])
		st := Summarize(Loads(assign[name], E, trainMask))
		te := Summarize(Loads(assign[name], E, negate(trainMask)))
		t.Logf("%s %.4f bits/char  train max/mean %.3f  test max/mean %.3f cv %.3f",
			name, bpc[name], st.MaxOverMean, te.MaxOverMean, te.CV)
		if math.IsNaN(bpc[name]) || bpc[name] <= 0 || bpc[name] > 16 {
			t.Fatalf("%s bits/char %g", name, bpc[name])
		}
	}
	placePeak := Summarize(Loads(assign["eik-place"], E, trainMask)).MaxOverMean
	balPeak := Summarize(Loads(assign["eik-bal"], E, trainMask)).MaxOverMean
	if balPeak > placePeak+1e-9 {
		t.Fatalf("eik-bal train peak %g above eik-place %g", balPeak, placePeak)
	}
	// These strings repeat. Order 3 cannot tell the two "the " sites apart.
	// The decayed n-gram key can, so a placed expert is sharper than one model.
	if bpc["eik-place"] >= dense*0.6 {
		t.Fatalf("placed experts %.4f did not beat dense %.4f", bpc["eik-place"], dense)
	}
}

func corpus(n int, a, b string) string {
	var buf strings.Builder
	for buf.Len() < n {
		buf.WriteString(a)
		buf.WriteString(b)
	}
	return buf.String()[:n]
}

func vertexLaw(vert []int, n int) []float64 {
	p := make([]float64, n)
	if len(vert) == 0 {
		return p
	}
	for _, v := range vert {
		p[v]++
	}
	for i := range p {
		p[i] /= float64(len(vert))
	}
	return p
}

func trainCosts(cost [][]float64, train []bool) [][]float64 {
	var out [][]float64
	for i, row := range cost {
		if train[i] {
			out = append(out, row)
		}
	}
	return out
}

func hashAssign(text string, pos []int, experts int) []int {
	a := make([]int, len(pos))
	for i, t := range pos {
		a[i] = HashExpert(text[t-1:t+1], experts)
	}
	return a
}

func negate(m []bool) []bool {
	out := make([]bool, len(m))
	for i, v := range m {
		out[i] = !v
	}
	return out
}

// bitsAt trains one Witten–Bell model per expert on the training positions
// and returns test bits per character. A nil assignment is the dense model.
func bitsAt(text string, pos []int, train []bool, order int, assign []int) float64 {
	experts := 1
	for _, e := range assign {
		if e+1 > experts {
			experts = e + 1
		}
	}
	models := make([]*wb.Model, experts)
	for e := range models {
		models[e] = wb.New([]rune(text), order)
	}
	for i, t := range pos {
		if !train[i] {
			continue
		}
		e := 0
		if assign != nil {
			e = assign[i]
		}
		lo := t + 1 - order
		if lo < 0 {
			lo = 0
		}
		models[e].Observe(text[lo:t+1], rune(text[t+1]))
	}
	var nll float64
	var n int
	for i, t := range pos {
		if train[i] {
			continue
		}
		e := 0
		if assign != nil {
			e = assign[i]
		}
		lo := t + 1 - order
		if lo < 0 {
			lo = 0
		}
		y, ok := models[e].Index(rune(text[t+1]))
		if !ok {
			return math.Inf(1)
		}
		nll += models[e].Bits(text[lo : t+1])[y]
		n++
	}
	if n == 0 {
		return 0
	}
	return nll / float64(n)
}
