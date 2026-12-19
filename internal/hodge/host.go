package hodge

import (
	"encoding/binary"
	"fmt"
	"math"
	"time"

	"gptrun/internal/namk"
)

// hostRT is the token step. Weights stay in the checkpoint buffers. One
// token runs at a time: the next token's attention reads this token's cache.
// A packed linear is the trit plane plus its further digit limbs. A dense
// linear is the bf16 matrix. Neither one asks Dawn to run.
//
// The step runs on a persistent worker pool (hostpool.go) with the kernels in
// hostk.go. Every kernel keeps the arithmetic of the scalar loop it replaced,
// so the logits are the same bits with or without MODELRUN_SIMD=off.
type hostRT struct {
	ctx     int
	kv      []int
	n       int           // cache rows held, the same in every layer
	kt      [][][]float32 // [layer][block]: keys, [kvHead][dim][kvBlock]
	vb      [][][]float32 // [layer][block]: values, [kvBlock][KV*HD]
	x       []float32
	freq    []float64
	last    *dialog
	lastPos int
	pool    *hostPool
	scr     [][]float32 // per worker: attention value sums
	att     []float32   // attention weights, [token][head][position]
	iscr    [][]int32   // per part: packed row sums
	head    *hostScreen
	// linBytes is the linear weight bytes one token reads.
	linBytes int
}

// kvBlock is the number of positions in one cache block.
const kvBlock = 64

func (m *Model) cached() []int {
	if m.gpu != nil {
		return m.gpu.kv
	}
	if m.host != nil {
		return m.host.kv
	}
	return nil
}

func (m *Model) bootHost() error {
	h := &hostRT{ctx: 4096, pool: workPool()}
	h.kt = make([][][]float32, m.L)
	h.vb = make([][][]float32, m.L)
	h.freq = make([]float64, len(m.freq))
	for d, f := range m.freq {
		h.freq[d] = m.scaledFreq(f)
	}
	h.scr = make([][]float32, h.pool.n)
	h.iscr = make([][]int32, h.pool.n)
	m.host = h
	simd := "scalar"
	if useAVX2 {
		simd = "avx2"
	}
	var packed int
	for i := range m.layers {
		L := &m.layers[i]
		for _, l := range []*lin{&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down} {
			packed += len(l.w) + len(l.f)
			for _, lb := range l.limbs {
				packed += len(lb.w)
			}
		}
	}
	h.linBytes = packed
	logf("weights on host  %d layers  ctx %d  %d threads  %s  linears %d MB a token", m.L, h.ctx, h.pool.n, simd, packed>>20)
	if err := m.bootHostHead(); err != nil {
		return err
	}
	return nil
}

// scaledFreq is rope.wgsl's freq: 0 none, 1 linear, 2 llama3.
func (m *Model) scaledFreq(f float64) float64 {
	factor := m.ropeFactor
	if factor == 0 {
		factor = 1
	}
	low, high, orig := m.ropeLow, m.ropeHigh, m.ropeOrig
	if low == 0 {
		low = 1
	}
	if high == 0 {
		high = 4
	}
	if orig == 0 {
		orig = 8192
	}
	switch m.ropeScale {
	case 1:
		return f / factor
	case 2:
		wl := 6.283185307179586 / f
		if wl > orig/low {
			return f / factor
		}
		if wl >= orig/high {
			span := high - low
			if span == 0 {
				span = 1
			}
			sm := (orig/wl - low) / span
			return (1-sm)*f/factor + sm*f
		}
	}
	return f
}

func (h *hostRT) cut(n int) {
	if n < 0 {
		n = 0
	}
	if n < len(h.kv) {
		h.kv = h.kv[:n]
	}
	if n < h.n {
		h.n = n
	}
}

// hostBatch is the most prompt tokens one pass over the weights carries.
const hostBatch = 64

func (m *Model) hostStep(d *dialog, ids []int, req *headReq) error {
	if m.host == nil {
		return fmt.Errorf("no runtime")
	}
	d.lg = nil
	if err := m.hostRestore(d); err != nil {
		return err
	}
	for len(ids) > 0 {
		if interrupted.Load() {
			return ErrInterrupted
		}
		n := min(len(ids), hostBatch)
		var r *headReq
		if n == len(ids) {
			r = req
		}
		if err := m.hostTokens(d, ids[:n], r); err != nil {
			return err
		}
		ids = ids[n:]
	}
	return nil
}

func (m *Model) hostRestore(d *dialog) error {
	h := m.host
	c := commonPrefix(h.kv, d.ids[:d.pos])
	if c == d.pos {
		return nil
	}
	again := append([]int(nil), d.ids[c:d.pos]...)
	logf("replaying %d tokens another chat wrote over", len(again))
	h.cut(c)
	d.ids, d.pos = d.ids[:c], c
	for len(again) > 0 {
		n := min(len(again), hostBatch)
		if err := m.hostTokens(d, again[:n], nil); err != nil {
			return err
		}
		again = again[n:]
	}
	return nil
}

// linJob is one packed linear applied to each token of a batch:
// y[t] = W q[t] * xs[t].
type linJob struct {
	l    *lin
	q    [][]int8
	xs   []float32
	y    [][]float32
	sumq []int32
}

// hostTokens runs ids, which follow d.pos, through every layer together. A
// token's arithmetic is the one-token step's: the batch shares only the reads
// of the weights. Token t attends to the cache through its own position.
func (m *Model) hostTokens(d *dialog, ids []int, req *headReq) error {
	h := m.host
	B := len(ids)
	pos0 := d.pos
	if pos0+B > h.ctx {
		return fmt.Errorf("context full (%d)", h.ctx)
	}
	h.cut(pos0)
	X := make([][]float32, B)
	cs := make([][]float32, B)
	facts := make([]namk.Fact, B)
	seen := append([]int(nil), d.ids[:pos0]...)
	for t, id := range ids {
		occ := imageOcc(seen, nil, m.imgID, 0)
		x, phi, err := m.hostEntry(id, occ)
		if err != nil {
			return err
		}
		X[t] = x
		cs[t] = h.ropeTable(pos0+t, phi, m.HD)
		facts[t] = knowledgeNow()
		seen = append(seen, id)
	}
	Y := make([][]float32, B)
	Q := make([][]int8, B)
	XS := make([]float32, B)
	// each runs per-token work: on the pool when the batch has several tokens
	// (each token's work is its own), inline for one. f must not start a
	// region itself.
	each := func(f func(t int)) {
		if B == 1 {
			f(0)
			return
		}
		h.pool.forRange(B, 1, func(_, lo, hi int) {
			for t := lo; t < hi; t++ {
				f(t)
			}
		})
	}
	quantAll := func(src [][]float32, w []float32) {
		each(func(t int) { Y[t], Q[t], XS[t] = normQuant(src[t], w, m.eps, m.gemma) })
	}
	addAll := func(dst, src [][]float32, what string, li int) error {
		for t := range dst {
			if len(src[t]) != len(dst[t]) {
				return fmt.Errorf("layer %d %s is %d, hidden is %d", li, what, len(src[t]), len(dst[t]))
			}
			x, s := dst[t], src[t]
			for i := range x {
				x[i] += s[i]
			}
		}
		return nil
	}
	tk := hostClock()
	for li := range m.layers {
		if interrupted.Load() {
			return ErrInterrupted
		}
		L := &m.layers[li]
		quantAll(X, L.attnN)
		tk.lap(&hostProf.n1)
		QF, KF, VF, err := m.lin3(L, Y, Q, XS)
		tk.lap(&hostProf.lin)
		if err != nil {
			return err
		}
		m.hostGrow(li, pos0+B-1)
		each(func(t int) {
			qf, kf, vf := QF[t], KF[t], VF[t]
			if L.qn != nil {
				headNorm(qf, L.qn, m.HD, m.eps, m.gemma)
			}
			if L.kn != nil {
				headNorm(kf, L.kn, m.HD, m.eps, m.gemma)
			}
			if len(facts[t].Sites) > 0 {
				namk.Inject(kf, vf, facts[t], li, m.L)
			}
			rotate(qf, m.H, m.HD, cs[t])
			rotate(kf, m.KV, m.HD, cs[t])
			m.hostStore(li, pos0+t, kf, vf)
		})
		tk.lap(&hostProf.rope)
		AO := m.hostAttend(li, QF, pos0)
		tk.lap(&hostProf.attn)
		quantAll(AO, L.attnS)
		tk.lap(&hostProf.n2)
		O, err := m.linB(&L.o, Y, Q, XS)
		tk.lap(&hostProf.lin)
		if err != nil {
			return err
		}
		if err := addAll(X, O, "output", li); err != nil {
			return err
		}
		tk.lap(&hostProf.add)
		if L.moe != nil {
			Z := make([][]float32, B)
			for t := range X {
				yn, _, _ := normQuant(X[t], L.ffnN, m.eps, m.gemma)
				Z[t] = L.moe.delta(yn)
			}
			tk.lap(&hostProf.moe)
			if err := addAll(X, Z, "chart", li); err != nil {
				return err
			}
		}
		if L.gate.w != nil || L.gate.f != nil {
			quantAll(X, L.ffnN)
			tk.lap(&hostProf.n3)
			G, U, err := m.lin2(&L.gate, &L.up, Y, Q, XS)
			if err != nil {
				return err
			}
			tk.lap(&hostProf.lin)
			A := make([][]float32, B)
			if B == 1 {
				A[0] = h.actMulPar(m.act, G[0], U[0])
			} else {
				each(func(t int) { A[t] = actMul(m.act, G[t], U[t]) })
			}
			tk.lap(&hostProf.act)
			quantAll(A, L.ffnS)
			tk.lap(&hostProf.n4)
			Dn, err := m.linB(&L.down, Y, Q, XS)
			tk.lap(&hostProf.lin)
			if err != nil {
				return err
			}
			if err := addAll(X, Dn, "down", li); err != nil {
				return err
			}
			tk.lap(&hostProf.add)
		} else if L.moe == nil {
			return fmt.Errorf("layer %d has no feed-forward", li)
		}
	}
	h.n = pos0 + B
	x := X[B-1]
	h.x = x
	h.kv = append(h.kv[:pos0], ids...)
	d.ids = append(d.ids[:pos0], ids...)
	d.pos = pos0 + B
	h.last, h.lastPos = d, d.pos
	if req != nil {
		return m.hostLogits(d, x, req)
	}
	return nil
}

func packedOK(l *lin) bool { return l.w != nil && l.f == nil }

// lin3 is q, k, v: one region when all three are packed.
func (m *Model) lin3(L *layer, Y [][]float32, Q [][]int8, XS []float32) (qf, kf, vf [][]float32, err error) {
	if packedOK(&L.q) && packedOK(&L.k) && packedOK(&L.v) {
		js := []linJob{m.job(&L.q, Q, XS), m.job(&L.k, Q, XS), m.job(&L.v, Q, XS)}
		if err := m.packedJobs(js); err != nil {
			return nil, nil, nil, err
		}
		return js[0].y, js[1].y, js[2].y, nil
	}
	if qf, err = m.linB(&L.q, Y, Q, XS); err != nil {
		return
	}
	if kf, err = m.linB(&L.k, Y, Q, XS); err != nil {
		return
	}
	vf, err = m.linB(&L.v, Y, Q, XS)
	return
}

// lin2 is gate and up: one region when both are packed.
func (m *Model) lin2(a, b *lin, Y [][]float32, Q [][]int8, XS []float32) (ya, yb [][]float32, err error) {
	if packedOK(a) && packedOK(b) {
		js := []linJob{m.job(a, Q, XS), m.job(b, Q, XS)}
		if err := m.packedJobs(js); err != nil {
			return nil, nil, err
		}
		return js[0].y, js[1].y, nil
	}
	if ya, err = m.linB(a, Y, Q, XS); err != nil {
		return
	}
	yb, err = m.linB(b, Y, Q, XS)
	return
}

// linB is one linear on every token of the batch.
func (m *Model) linB(l *lin, Y [][]float32, Q [][]int8, XS []float32) ([][]float32, error) {
	if packedOK(l) {
		js := []linJob{m.job(l, Q, XS)}
		if err := m.packedJobs(js); err != nil {
			return nil, err
		}
		return js[0].y, nil
	}
	out := make([][]float32, len(Y))
	for t := range Y {
		var err error
		if out[t], err = m.applyLin(*l, Y[t], Q[t], XS[t]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *Model) job(l *lin, Q [][]int8, XS []float32) linJob {
	j := linJob{l: l, q: Q, xs: XS, y: make([][]float32, len(Q)), sumq: make([]int32, len(Q))}
	for t := range Q {
		j.y[t] = make([]float32, l.n)
		j.sumq[t] = sum8(Q[t])
	}
	return j
}

func sum8(q []int8) int32 {
	var s int32
	for _, v := range q {
		s += int32(v)
	}
	return s
}

func (m *Model) hostEntry(id, occ int) ([]float32, float32, error) {
	if sl, ok := m.visionAt(id, occ); ok {
		if len(sl.x) != m.D {
			return nil, 0, fmt.Errorf("image token %d is %d wide, hidden is %d", id, len(sl.x), m.D)
		}
		return append([]float32(nil), sl.x...), sl.phi, nil
	}
	if id < 0 || id >= m.Vocab {
		return nil, 0, fmt.Errorf("token %d is outside the embedding", id)
	}
	return m.row(id), 0, nil
}

func (m *Model) hostHead(d *dialog, req *headReq) error {
	h := m.host
	if h == nil {
		return fmt.Errorf("no runtime")
	}
	if d.pos == 0 {
		return fmt.Errorf("head: no token")
	}
	if h.last != d || h.lastPos != d.pos || h.x == nil {
		last := d.ids[d.pos-1]
		d.ids, d.pos = d.ids[:d.pos-1], d.pos-1
		return m.hostStep(d, []int{last}, req)
	}
	return m.hostLogits(d, h.x, req)
}

// ropeTable is the cos and sin of each rotary pair at pos: the same float32
// angle and rounding the per-head loop used.
func (h *hostRT) ropeTable(pos int, phi float32, hd int) []float32 {
	half := hd / 2
	cs := make([]float32, 2*half)
	p := float32(pos)
	for d := 0; d < half; d++ {
		ang := p * float32(h.freq[d])
		if d >= 56 && d < 64 {
			ang += phi
		}
		cs[2*d] = float32(math.Cos(float64(ang)))
		cs[2*d+1] = float32(math.Sin(float64(ang)))
	}
	return cs
}

func rotate(x []float32, heads, hd int, cs []float32) {
	half := hd / 2
	for hh := 0; hh < heads; hh++ {
		base := hh * hd
		for d := 0; d < half; d++ {
			c, s := cs[2*d], cs[2*d+1]
			a, b := x[base+d], x[base+d+half]
			x[base+d] = a*c - b*s
			x[base+d+half] = a*s + b*c
		}
	}
}

// hostGrow allocates the cache blocks of layer li through position pos.
func (m *Model) hostGrow(li, pos int) {
	h := m.host
	W := m.KV * m.HD
	for len(h.kt[li]) <= pos/kvBlock {
		h.kt[li] = append(h.kt[li], make([]float32, W*kvBlock))
		h.vb[li] = append(h.vb[li], make([]float32, W*kvBlock))
	}
}

// hostStore writes position pos of layer li, whose block hostGrow allocated.
// Tokens of one batch store concurrently: each writes only its own position.
func (m *Model) hostStore(li, pos int, k, v []float32) {
	h := m.host
	W := m.KV * m.HD
	b, t := pos/kvBlock, pos%kvBlock
	kt := h.kt[li][b]
	for i, kv := range k[:W] {
		kt[i*kvBlock+t] = kv
	}
	copy(h.vb[li][b][t*W:(t+1)*W], v[:W])
}

// hostAttend is grouped-query attention for each token of a batch: token t
// reads the first pos0+t+1 cache rows of layer li. It runs in three regions,
// so that the four query heads of a key-value group share each read of the
// cache:
//
//  1. scores, one task per (token, group, block of kvBlock positions): each
//     head's column-order dot, then the scale;
//  2. softmax, one task per (token, head): the max, then exp and the sum in
//     position order;
//  3. values, one task per (token, group, 32 dimensions): for each head and
//     dimension, the weighted sum in position order, then the division.
//
// Every head's arithmetic is the scalar loop's, in the same order.
func (m *Model) hostAttend(li int, qs [][]float32, pos0 int) [][]float32 {
	h := m.host
	H, KV, HD := m.H, m.KV, m.HD
	W := KV * HD
	G := H / KV // query heads per group
	B := len(qs)
	aos := make([][]float32, B)
	for t := range aos {
		aos[t] = make([]float32, H*HD)
	}
	denom := float32(HD)
	if m.queryScale > 0 {
		denom = float32(m.queryScale)
	}
	scale := float32(1 / math.Sqrt(float64(denom)))
	kts, vbs := h.kt[li], h.vb[li]
	Tmax := pos0 + B
	need := B * H * Tmax
	if cap(h.att) < need {
		h.att = make([]float32, need+H*kvBlock)
	}
	sc := h.att[:need]
	row := func(tok, hh int) []float32 { return sc[(tok*H+hh)*Tmax : (tok*H+hh+1)*Tmax] }
	z := make([]float32, B*H)

	tk := hostClock()
	// 1. Scores.
	nb := (Tmax + kvBlock - 1) / kvBlock
	h.pool.forRange(B*KV*nb, 1, func(_, lo, hi int) {
		for it := lo; it < hi; it++ {
			tok, rest := it/(KV*nb), it%(KV*nb)
			g, b := rest/nb, rest%nb
			T := pos0 + tok + 1
			if b*kvBlock >= T {
				continue
			}
			n := min(kvBlock, T-b*kvBlock)
			slab := kts[b][g*HD*kvBlock:]
			for hh := g * G; hh < (g+1)*G; hh++ {
				s := row(tok, hh)[b*kvBlock : b*kvBlock+n]
				colDot(s, slab, qs[tok][hh*HD:(hh+1)*HD], HD, n, kvBlock)
				for i := range s {
					s[i] *= scale
				}
			}
		}
	})
	tk.lap(&hostProf.a1)
	// 2. Softmax weights.
	h.pool.forRange(B*H, 1, func(_, lo, hi int) {
		for it := lo; it < hi; it++ {
			tok, hh := it/H, it%H
			s := row(tok, hh)[:pos0+tok+1]
			mx := float32(-3.0e38)
			for _, v := range s {
				if v > mx {
					mx = v
				}
			}
			z[it] = expSoft(s, mx)
		}
	})
	tk.lap(&hostProf.a2)
	// 3. Values. With four heads a group, accV4 carries sixteen dimensions of
	// all four through a cache block at a time.
	dc := 32
	if G == 4 && HD%16 == 0 {
		dc = 16
	}
	nd := (HD + dc - 1) / dc
	h.pool.forRange(B*KV*nd, 1, func(w, lo, hi int) {
		buf := h.scr[w]
		if cap(buf) < G*dc {
			buf = make([]float32, G*dc)
			h.scr[w] = buf
		}
		for it := lo; it < hi; it++ {
			tok, rest := it/(KV*nd), it%(KV*nd)
			g, c := rest/nd, rest%nd
			d0, d1 := c*dc, min((c+1)*dc, HD)
			T := pos0 + tok + 1
			acc := buf[:G*(d1-d0)]
			for i := range acc {
				acc[i] = 0
			}
			w0 := sc[(tok*H+g*G)*Tmax:] // the group's four weight rows, Tmax apart
			if dc == 16 {
				for b := 0; b*kvBlock < T; b++ {
					n := min(kvBlock, T-b*kvBlock)
					accV4(acc, vbs[b][g*HD+d0:], W, w0[b*kvBlock:], Tmax, n)
				}
			} else {
				for t := 0; t < T; t++ {
					v := vbs[t/kvBlock][(t%kvBlock)*W+g*HD+d0 : (t%kvBlock)*W+g*HD+d1]
					for k := 0; k < G; k++ {
						axpy(acc[k*(d1-d0):(k+1)*(d1-d0)], v, row(tok, g*G+k)[t])
					}
				}
			}
			for k := 0; k < G; k++ {
				hh := g*G + k
				zz := z[tok*H+hh]
				out := aos[tok][hh*HD+d0 : hh*HD+d1]
				a := acc[k*(d1-d0) : (k+1)*(d1-d0)]
				for i := range out {
					out[i] = a[i] / zz
				}
			}
		}
	})
	tk.lap(&hostProf.a3)
	return aos
}

func (m *Model) applyLin(l lin, y []float32, q []int8, xs float32) ([]float32, error) {
	if l.f != nil {
		if len(y) != l.k {
			return nil, fmt.Errorf("linear %d wants %d floats, got %d", l.n, l.k, len(y))
		}
		return denseLin(l, y), nil
	}
	if l.w == nil {
		return nil, fmt.Errorf("linear %d has no weights", l.n)
	}
	if len(q) != l.k {
		return nil, fmt.Errorf("linear %d wants %d codes, got %d", l.n, l.k, len(q))
	}
	if m.host == nil {
		return packedLin(l, q, xs), nil
	}
	js := []linJob{m.job(&l, [][]int8{q}, []float32{xs})}
	if err := m.packedJobs(js); err != nil {
		return nil, err
	}
	return js[0].y[0], nil
}

func (m *Model) linear(l lin, q []int8, xs float32) ([]float32, error) {
	return m.applyLin(l, nil, q, xs)
}

// packedJobs runs packed linears in one region, split by packed row. A chunk
// does every limb of its rows, in limb order, for every token, so each output
// is the scalar loop's chain of float adds.
func (m *Model) packedJobs(js []linJob) error {
	total := 0
	for i := range js {
		l := js[i].l
		for _, q := range js[i].q {
			if len(q) != l.k {
				return fmt.Errorf("linear %d wants %d codes, got %d", l.n, l.k, len(q))
			}
		}
		if l.n%4 != 0 || len(l.w) < (l.n/4)*l.k {
			return fmt.Errorf("linear %d×%d packed plane is %d bytes", l.n, l.k, len(l.w))
		}
		for _, lb := range l.limbs {
			if len(lb.w) < (l.n/4)*l.k {
				return fmt.Errorf("linear %d×%d limb is %d bytes", l.n, l.k, len(lb.w))
			}
		}
		total += l.n / 4
	}
	h := m.host
	h.pool.forRange(total, 8, func(part, lo, hi int) {
		base := 0
		for i := range js {
			j := &js[i]
			np := j.l.n / 4
			a, b := max(lo-base, 0), min(hi-base, np)
			base += np
			if a >= b {
				continue
			}
			buf := h.iscr[part]
			if len(buf) < 8*(b-a) {
				buf = make([]int32, 8*(b-a)+64)
				h.iscr[part] = buf
			}
			packedRows(j, a, b, buf)
		}
	})
	return nil
}

// tileBytes is the weight bytes a batch reads per tile: it stays in L2 while
// every token of the batch uses it.
const tileBytes = 96 << 10

// packedRows adds packed rows [a, b) of every limb of j into j.y, tile by
// tile; within a tile the limbs run in order and each token in turn.
func packedRows(j *linJob, a, b int, buf []int32) {
	l := j.l
	np, k := l.n/4, l.k
	if np < 1 || k < 1 {
		return
	}
	step := b - a
	if len(j.q) > 1 {
		step = max(1, tileBytes/k)
	}
	for t0 := a; t0 < b; t0 += step {
		t1 := min(t0+step, b)
		n := t1 - t0
		put := func(t int, o []int32, center int, scale float32) {
			off := int32(center) * j.sumq[t]
			y := j.y[t]
			for r := t0; r < t1; r++ {
				o := o[4*(r-t0) : 4*(r-t0)+4]
				y[r] += float32(o[0]-off) * scale
				y[np+r] += float32(o[1]-off) * scale
				y[2*np+r] += float32(o[2]-off) * scale
				y[3*np+r] += float32(o[3]-off) * scale
			}
		}
		add := func(w []byte, center int, ls float32) {
			w = w[t0*k : t1*k]
			// Tokens go in pairs through one pass over the tile; a token
			// whose scale is 0 adds nothing and is skipped.
			pend := -1
			for t := range j.q {
				if j.xs[t]*ls == 0 {
					continue
				}
				if pend < 0 {
					pend = t
					continue
				}
				b0, b1 := buf[:4*n], buf[4*n:8*n]
				tern2Rows(w, j.q[pend], j.q[t], k, n, b0, b1)
				put(pend, b0, center, j.xs[pend]*ls)
				put(t, b1, center, j.xs[t]*ls)
				pend = -1
			}
			if pend >= 0 {
				ternRows(w, j.q[pend], k, n, buf[:4*n])
				put(pend, buf[:4*n], center, j.xs[pend]*ls)
			}
		}
		add(l.w, 1, l.s)
		for _, lb := range l.limbs {
			add(lb.w, lb.center, lb.s)
		}
	}
}

// packedLin is hodgelinear.wgsl. Byte k of packed row r holds the 2-bit codes
// of output rows r, r+NP, r+2NP, r+3NP. Limb 0's zero code is 1. Each further
// limb adds (code - center) * its scale. The integer dot is exact.
func packedLin(l lin, q []int8, xs float32) []float32 {
	j := linJob{l: &l, q: [][]int8{q}, xs: []float32{xs}, y: [][]float32{make([]float32, l.n)}, sumq: []int32{sum8(q)}}
	np := l.n / 4
	packedRows(&j, 0, np, make([]int32, 8*np))
	return j.y[0]
}

// denseLin is dense.wgsl: bf16 pairs, low half of each u32 is the even column.
func denseLin(l lin, x []float32) []float32 {
	y := make([]float32, l.n)
	workPool().forRange(l.n, 1, func(_, lo, hi int) {
		rowBytes := l.k * 2
		for r := lo; r < hi; r++ {
			acc := bf16Row(l.f[r*rowBytes:(r+1)*rowBytes], x)
			if len(l.bias) >= (r+1)*2 {
				acc += bf16At(l.bias, r)
			}
			y[r] = acc
		}
	})
	return y
}

func bf16At(b []byte, i int) float32 {
	w := binary.LittleEndian.Uint32(b[4*(i/2):])
	if i&1 == 1 {
		return math.Float32frombits(w & 0xffff0000)
	}
	return math.Float32frombits(w << 16)
}

// normQuant is norm.wgsl MODE 0. An all-ones gain is the identity, then the
// absmax int8 quant. xs is the dequant scale 1/s.
func normQuant(v, w []float32, eps float64, gemma bool) (y []float32, q []int8, xs float32) {
	if w == nil || unit(w) {
		y = append([]float32(nil), v...)
	} else {
		y = rms(v, w, eps, gemma)
	}
	q, xs = quant(y)
	return y, q, xs
}

func actMul(act string, a, b []float32) []float32 {
	o := make([]float32, len(a))
	actInto(act, o, a, b[:len(a)])
	return o
}

func actInto(act string, o, a, b []float32) {
	if act == "relu2" {
		b = b[:len(a)]
		o = o[:len(a)]
		for i, g := range a {
			if g < 0 {
				g = 0
			}
			o[i] = float32(g*g) * b[i]
		}
		return
	}
	fn := gateFn(act)
	for i := range a {
		o[i] = fn(a[i]) * b[i]
	}
}

// actMulPar is one token's actMul on the pool: in decode the other cores sit
// spinning between regions, and they just wrote a and b. Each element's
// arithmetic is actMul's. (A norm stays on one core: its sum of squares is
// one sequential pass, and splitting the rest measured slower.)
const parBlock = 512

func (h *hostRT) actMulPar(act string, a, b []float32) []float32 {
	o := make([]float32, len(a))
	b = b[:len(a)]
	h.pool.forRange(len(a), parBlock, func(_, lo, hi int) {
		actInto(act, o[lo:hi], a[lo:hi], b[lo:hi])
	})
	return o
}

// hostProf adds up where the token step's time goes when hostTiming is set
// (tests only).
var hostProf hostProfile

// hostProfile: n1..n4 are the four norms of a layer (attention in, attention
// sub, feed-forward in, feed-forward sub); a1..a3 attention's three regions;
// scr, keep, resc the head screen's passes.
type hostProfile struct {
	lin, attn, moe, head, rope, add, act time.Duration
	n1, n2, n3, n4                       time.Duration
	a1, a2, a3                           time.Duration
	scr, keep, resc                      time.Duration
}

var hostTiming bool

type hostTick struct{ t time.Time }

func hostClock() hostTick {
	if !hostTiming {
		return hostTick{}
	}
	return hostTick{time.Now()}
}

func (k *hostTick) lap(acc *time.Duration) {
	if !hostTiming {
		return
	}
	now := time.Now()
	*acc += now.Sub(k.t)
	k.t = now
}
