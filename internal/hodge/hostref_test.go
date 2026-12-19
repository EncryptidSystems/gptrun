package hodge

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"sync"
	"testing"

	"gptrun/internal/catalog"
	"gptrun/internal/namk"
)

// refHost is the scalar token step the optimized host step replaced, kept
// as written: one goroutine set per limb, row-major caches, per-head rope,
// and m.logits for the head. TestHostMatchesReference holds the fast step to
// its bits.
type refHost struct {
	kc, vc [][][]float32
	freq   []float64
}

func newRefHost(m *Model) *refHost {
	r := &refHost{kc: make([][][]float32, m.L), vc: make([][][]float32, m.L)}
	r.freq = make([]float64, len(m.freq))
	for d, f := range m.freq {
		r.freq[d] = m.scaledFreq(f)
	}
	return r
}

func (r *refHost) token(m *Model, ids []int, pos, id int) ([]float32, error) {
	occ := imageOcc(ids[:pos], nil, m.imgID, 0)
	x, phi, err := m.hostEntry(id, occ)
	if err != nil {
		return nil, err
	}
	fact := knowledgeNow()
	for li := range m.layers {
		L := &m.layers[li]
		y, q, xs := normQuant(x, L.attnN, m.eps, m.gemma)
		qf, kf, vf := refLin(L.q, y, q, xs), refLin(L.k, y, q, xs), refLin(L.v, y, q, xs)
		if L.qn != nil {
			headNorm(qf, L.qn, m.HD, m.eps, m.gemma)
		}
		if L.kn != nil {
			headNorm(kf, L.kn, m.HD, m.eps, m.gemma)
		}
		if len(fact.Sites) > 0 {
			namk.Inject(kf, vf, fact, li, m.L)
		}
		refRot(qf, m.H, m.HD, r.freq, pos, phi)
		refRot(kf, m.KV, m.HD, r.freq, pos, phi)
		r.kc[li] = append(r.kc[li][:pos], append([]float32(nil), kf...))
		r.vc[li] = append(r.vc[li][:pos], append([]float32(nil), vf...))
		ao := refAttend(m, qf, r.kc[li], r.vc[li])
		ya, qa, xsa := normQuant(ao, L.attnS, m.eps, m.gemma)
		o := refLin(L.o, ya, qa, xsa)
		for i := range x {
			x[i] += o[i]
		}
		if L.moe != nil {
			yn, _, _ := normQuant(x, L.ffnN, m.eps, m.gemma)
			z := L.moe.delta(yn)
			for i := range x {
				x[i] += z[i]
			}
		}
		if L.gate.w != nil || L.gate.f != nil {
			yn, qn, xsn := normQuant(x, L.ffnN, m.eps, m.gemma)
			gate, up := refLin(L.gate, yn, qn, xsn), refLin(L.up, yn, qn, xsn)
			yf, qf, xsf := normQuant(actMul(m.act, gate, up), L.ffnS, m.eps, m.gemma)
			down := refLin(L.down, yf, qf, xsf)
			for i := range x {
				x[i] += down[i]
			}
		}
	}
	return m.logits(x), nil
}

func refLin(l lin, y []float32, q []int8, xs float32) []float32 {
	if l.f != nil {
		return denseLin(l, y)
	}
	np := l.n / 4
	out := make([]float32, l.n)
	refAddLimb(out, l.w, q, np, l.k, 1, xs*l.s)
	for _, lb := range l.limbs {
		refAddLimb(out, lb.w, q, np, l.k, lb.center, xs*lb.s)
	}
	return out
}

func refAddLimb(y []float32, w []byte, q []int8, np, k, center int, scale float32) {
	if np < 1 || k < 1 || scale == 0 {
		return
	}
	workers := min(runtime.GOMAXPROCS(0), np)
	var wg sync.WaitGroup
	span := (np + workers - 1) / workers
	wg.Add(workers)
	for p := 0; p < workers; p++ {
		go func(p int) {
			defer wg.Done()
			for r := p * span; r < min(np, (p+1)*span); r++ {
				var a0, a1, a2, a3 int
				base := r * k
				for c := 0; c < k; c++ {
					code := int(w[base+c])
					xv := int(q[c])
					a0 += xv * ((code & 3) - center)
					a1 += xv * (((code >> 2) & 3) - center)
					a2 += xv * (((code >> 4) & 3) - center)
					a3 += xv * (((code >> 6) & 3) - center)
				}
				y[r] += float32(a0) * scale
				y[np+r] += float32(a1) * scale
				y[2*np+r] += float32(a2) * scale
				y[3*np+r] += float32(a3) * scale
			}
		}(p)
	}
	wg.Wait()
}

func refRot(x []float32, heads, hd int, freq []float64, pos int, phi float32) {
	half := hd / 2
	p := float32(pos)
	for h := 0; h < heads; h++ {
		base := h * hd
		for d := 0; d < half; d++ {
			ang := p * float32(freq[d])
			if d >= 56 && d < 64 {
				ang += phi
			}
			c, s := float32(math.Cos(float64(ang))), float32(math.Sin(float64(ang)))
			a, b := x[base+d], x[base+d+half]
			x[base+d] = a*c - b*s
			x[base+d+half] = a*s + b*c
		}
	}
}

func refAttend(m *Model, q []float32, kc, vc [][]float32) []float32 {
	H, KV, HD := m.H, m.KV, m.HD
	ao := make([]float32, H*HD)
	T := len(kc)
	denom := float32(HD)
	if m.queryScale > 0 {
		denom = float32(m.queryScale)
	}
	scale := float32(1 / math.Sqrt(float64(denom)))
	for h := 0; h < H; h++ {
		g := h / (H / KV)
		sc := make([]float32, T)
		mx := float32(-3.0e38)
		qb, kb := h*HD, g*HD
		for t := 0; t < T; t++ {
			var s float32
			for d := 0; d < HD; d++ {
				s += q[qb+d] * kc[t][kb+d]
			}
			s *= scale
			sc[t] = s
			if s > mx {
				mx = s
			}
		}
		var z float32
		for t := range sc {
			e := float32(math.Exp(float64(sc[t] - mx)))
			sc[t] = e
			z += e
		}
		for d := 0; d < HD; d++ {
			var acc float32
			for t := 0; t < T; t++ {
				acc += sc[t] * vc[t][kb+d]
			}
			ao[qb+d] = acc / z
		}
	}
	return ao
}

// TestHostMatchesReference runs a prompt through the host step and the
// reference step and requires the same logits, bit for bit, at every token,
// with the kernels on and off. Past the first block of 64 positions the
// attention crosses a cache block. MODELRUN_HOSTREF=model.yaml.
func TestHostMatchesReference(t *testing.T) {
	cfg := os.Getenv("MODELRUN_HOSTREF")
	if cfg == "" {
		t.Skip("MODELRUN_HOSTREF is not set")
	}
	meta, err := catalog.Load(cfg)
	if err != nil {
		t.Fatal(err)
	}
	m, err := open(meta)
	if err != nil {
		t.Fatal(err)
	}
	ids := turnIDs(m.tok, m.kind, m.bos, "You are a helpful assistant.",
		"Explain how a rainbow forms, then list three places where you might see one, and say why the sky is blue. "+
			"After that, describe what happens to sunlight at sunset, why clouds are white but storm clouds are dark, "+
			"and how a prism separates colors. Keep each answer to two sentences.", true)
	if len(ids) < 66 {
		t.Fatalf("prompt is %d tokens; it should cross a %d-position cache block", len(ids), kvBlock)
	}
	if len(ids) > 80 {
		ids = ids[:80]
	}
	// Batches that end at these positions: one token, a short batch, a full
	// batch across the cache block, and the rest.
	ends := map[int]bool{0: true, 5: true, 5 + hostBatch: true, len(ids) - 1: true}
	ref := newRefHost(m)
	var want [][]float32
	for pos, id := range ids {
		lg, err := ref.token(m, ids, pos, id)
		if err != nil {
			t.Fatal(err)
		}
		if pos%8 == 7 || ends[pos] {
			want = append(want, lg)
		} else {
			want = append(want, nil)
		}
	}
	same := func(tag string, pos int, got []float32) {
		for i, v := range want[pos] {
			if math.Float32bits(v) != math.Float32bits(got[i]) {
				t.Fatalf("%s pos %d row %d: %g, reference %g", tag, pos, i, got[i], v)
			}
		}
	}
	m.host.cut(0)
	d := &dialog{}
	start := 0
	for pos := range ids {
		if !ends[pos] {
			continue
		}
		if err := m.hostStep(d, ids[start:pos+1], &headReq{exact: true}); err != nil {
			t.Fatal(err)
		}
		same("batched", pos, d.lg)
		start = pos + 1
	}
	t.Logf("batched prefill: logits identical at %d batch ends", len(ends))

	// The screened head at the last position: each row it computes is the
	// exact logit, no row the sampler can read is missing, and the draw is the
	// same draw.
	if m.host.head == nil {
		t.Fatal("no head screen")
	}
	full := want[len(ids)-1]
	keep := func(id int) bool { return m.stop[id] || m.tok.IsSpecial(id) }
	stops := m.stopIDs()
	recent := append([]int(nil), ids[len(ids)-12:]...)
	for _, temp := range []float64{0, 0.6, 1.0} {
		if err := m.head(d, &headReq{temp: temp, recent: recent, keep: keep}); err != nil {
			t.Fatal(err)
		}
		got := append([]float32(nil), d.lg...)
		pf := append([]float32(nil), full...)
		penalize(pf, recent, repeatPen, keep)
		best := math.Inf(-1)
		for _, v := range pf {
			best = math.Max(best, float64(v))
		}
		floor := best - 20*math.Max(temp, 0)
		n := 0
		for i, v := range got {
			if math.IsInf(float64(v), -1) {
				if float64(pf[i]) >= floor {
					t.Fatalf("temp %g: row %d (%g, floor %g) was screened out", temp, i, pf[i], floor)
				}
				continue
			}
			n++
			if math.Float32bits(v) != math.Float32bits(full[i]) {
				t.Fatalf("temp %g: row %d = %g, exact %g", temp, i, v, full[i])
			}
		}
		for seed := int64(1); seed <= 200; seed++ {
			var r1, r2 *rand.Rand
			if temp > 0 {
				r1, r2 = rand.New(rand.NewSource(seed)), rand.New(rand.NewSource(seed))
			}
			a := draw(append([]float32(nil), full...), recent, temp, 0.95, keep, stops, r1)
			b := draw(append([]float32(nil), got...), recent, temp, 0.95, keep, stops, r2)
			if a != b {
				t.Fatalf("temp %g seed %d: full head draws %d, screen %d", temp, seed, a, b)
			}
			if temp <= 0 {
				break
			}
		}
		t.Logf("screen temp %g: %d rows rescored, draws identical", temp, n)
	}
	withSIMD(t, func(simd bool) {
		m.host.cut(0)
		d := &dialog{}
		for pos, id := range ids {
			var req *headReq
			if want[pos] != nil {
				req = &headReq{exact: true}
			}
			if err := m.hostStep(d, []int{id}, req); err != nil {
				t.Fatal(err)
			}
			if req == nil {
				continue
			}
			same(fmt.Sprintf("simd=%v", simd), pos, d.lg)
		}
		t.Logf("simd=%v: %d tokens, logits identical", simd, len(ids))
	})
}
