package hodge

import (
	"math"
	"os"
	"sync/atomic"
	"time"
)

// The host head. The tied embedding is vocab x hidden bf16; on hodge-5o that
// is 2.9 GB a token, most of what a token reads. As on the device (head.go),
// the head runs as a screen and an exact pass that together hand the sampler
// what the full head hands it:
//
//  1. Each column j is scaled by a power of two c[j] near the column's RMS
//     (exact in floating point), and each scaled row w' = w/c is quantized to
//     six bits, q in [-31, 31] with the row scale s = max|w'|/31: 0.75 bytes a
//     weight. y' = y*c, quantized to int16, is dotted with the codes in exact
//     integers: ap[r] = I[r] * s[r] * sy, and |logit[r] - ap[r]| <= e[r], where
//     e[r] bounds three things:
//       - the row's rounding: min(||y'||_1 * max|w'-sq|, ||y'||_2 * ||w'-sq||_2)
//       - y's rounding: sy/2 * s[r] * sum|q[r]|
//       - the f32 rounding of the exact dot: 2(D+2)u * min(||y||_1 max|w|, ||y||_2 ||w||_2)
//     On hodge-5o the column scale makes six bits as tight as eight bits per
//     row were: a few hundred rows survive a greedy cut.
//  2. Every row whose upper bound ap+e reaches the sampler's cut is computed
//     exactly, with the full head's own loop (bf16Rows8 is bf16Dot on eight
//     rows). Every other row is below the cut; it is -Inf in the logits.
//
// The cut is the best penalized lower bound for the argmax, then 20
// temperatures under the rescored best for a draw: dist's window. A token
// whose window holds too many rows falls back to the full head.
// MODELRUN_HEAD=exact always runs the full head.

type hostScreen struct {
	dp   int       // columns padded to a multiple of 64
	lo   []byte    // V * dp/2: nibble plane (u6Pack)
	hi   []byte    // V * dp/4: 2-bit plane
	col  []float64 // column scale, a power of two
	s    []float32 // row scale: max|w'| / 31
	dl   []float32 // max |w' - s q|, rounded up
	r2   []float32 // ||w' - s q||_2, rounded up
	amax []float32 // max |w|
	w2   []float32 // ||w||_2, rounded up
	s1   []float32 // s * sum|q|, rounded up

	ub   []float64
	pen  []bool
	part [][]int32
	keep [][]int32
	y16  []int16

	// The fallback record at temp: an average of 1 (fell back) and 0.
	temp    float64
	fall    float64
	skipped int
}

// maxHostCand is the most rows the exact pass takes before the full head is
// cheaper. A rescored row is one 2D-byte read; the full head reads them all,
// in order.
func (m *Model) maxHostCand() int { return max(m.Vocab*3/5, 4096) }

func (m *Model) bootHostHead() error {
	if os.Getenv("MODELRUN_HEAD") == "exact" || m.Vocab < 16384 || m.D < 32 || len(m.embed) < m.Vocab*m.D*2 {
		return nil
	}
	t0 := time.Now()
	h := m.host
	V, D := m.Vocab, m.D
	dp := (D + 63) &^ 63
	sc := &hostScreen{
		dp: dp, lo: make([]byte, V*dp/2), hi: make([]byte, V*dp/4), col: make([]float64, D),
		s: make([]float32, V), dl: make([]float32, V), r2: make([]float32, V),
		amax: make([]float32, V), w2: make([]float32, V), s1: make([]float32, V),
		ub: make([]float64, V), pen: make([]bool, V),
		part: make([][]int32, h.pool.n),
		y16:  make([]int16, dp),
	}
	emb := m.embed
	bf := func(row []byte, j int) float64 {
		return float64(math.Float32frombits(uint32(row[2*j])<<16 | uint32(row[2*j+1])<<24))
	}
	// Column RMS, summed per block of rows and then over blocks in order.
	const cblk = 4096
	nb := (V + cblk - 1) / cblk
	parts := make([][]float64, nb)
	h.pool.forRange(nb, 1, func(_, b0, b1 int) {
		for bi := b0; bi < b1; bi++ {
			ss := make([]float64, D)
			for r := bi * cblk; r < min(V, (bi+1)*cblk); r++ {
				row := emb[r*D*2 : (r+1)*D*2]
				for j := range ss {
					v := bf(row, j)
					ss[j] += v * v
				}
			}
			parts[bi] = ss
		}
	})
	for j := range sc.col {
		t := 0.0
		for _, ss := range parts {
			t += ss[j]
		}
		rms := math.Sqrt(t / float64(V))
		sc.col[j] = 1
		if rms > 0 && !math.IsInf(rms, 0) && !math.IsNaN(rms) {
			sc.col[j] = math.Exp2(math.Round(math.Log2(rms)))
		}
	}
	inv := make([]float64, D)
	for j, c := range sc.col {
		inv[j] = 1 / c // exact: a power of two
	}
	up := func(v float64) float32 { return math.Nextafter32(float32(v), float32(math.Inf(1))) }
	h.pool.forRange(V, 64, func(_, lo, hi int) {
		w := make([]float64, D)
		u := make([]uint8, dp)
		for r := lo; r < hi; r++ {
			row := emb[r*D*2 : (r+1)*D*2]
			var amax, wmax, w2 float64
			for j := range w {
				v := bf(row, j)
				a := math.Abs(v)
				if a > amax {
					amax = a
				}
				w2 += v * v
				w[j] = v * inv[j]
				if a := math.Abs(w[j]); a > wmax {
					wmax = a
				}
			}
			for j := D; j < dp; j++ {
				u[j] = 32 // code 0
			}
			if amax == 0 || math.IsNaN(amax) || math.IsInf(amax, 0) || math.IsNaN(w2) {
				// A zero row is exactly 0 and needs no bound. A row that is not a
				// number is never pruned: its bound is +Inf.
				for j := range u[:D] {
					u[j] = 32
				}
				if amax != 0 {
					sc.dl[r], sc.r2[r] = float32(math.Inf(1)), float32(math.Inf(1))
				}
				u6Pack(u, sc.lo[r*dp/2:(r+1)*dp/2], sc.hi[r*dp/4:(r+1)*dp/4])
				continue
			}
			s := float32(wmax / 31)
			s64 := float64(s)
			is := 1 / s64
			var dl, e2, q1 float64
			for j, v := range w {
				c := math.Round(v * is)
				if c > 31 {
					c = 31
				} else if c < -31 {
					c = -31
				}
				u[j] = uint8(int(c) + 32)
				e := math.Abs(v - c*s64)
				if e > dl {
					dl = e
				}
				e2 += e * e
				q1 += math.Abs(c)
			}
			u6Pack(u, sc.lo[r*dp/2:(r+1)*dp/2], sc.hi[r*dp/4:(r+1)*dp/4])
			sc.s[r] = s
			sc.dl[r] = up(dl * (1 + 1e-12))
			sc.r2[r] = up(math.Sqrt(e2) * (1 + 1e-12))
			sc.amax[r] = up(amax)
			sc.w2[r] = up(math.Sqrt(w2) * (1 + 1e-12))
			sc.s1[r] = up(s64 * q1 * (1 + 1e-12))
		}
	})
	h.head = sc
	logf("head screen  6-bit %d bytes  %s", len(sc.lo)+len(sc.hi), time.Since(t0).Round(time.Millisecond))
	return nil
}

// hostLogits leaves the sampler's logits for the hidden state x in d.lg.
func (m *Model) hostLogits(d *dialog, x []float32, req *headReq) error {
	y := rms(x, m.final, m.eps, m.gemma)
	sc := m.host.head
	if sc == nil || req == nil || req.exact {
		d.lg = m.fullHead(d.lg, y)
		return nil
	}
	// At a high temperature dist's window can hold most of the vocabulary,
	// and then the screen only adds its own read to the full head's. While
	// recent tokens at this temperature fell back, the full head runs
	// directly; every few tokens the screen is tried again.
	if req.temp != sc.temp {
		sc.temp, sc.fall, sc.skipped = req.temp, 0, 0
	}
	if sc.fall > 0.6 && sc.skipped < screenRetry {
		sc.skipped++
		d.lg = m.fullHead(d.lg, y)
		return nil
	}
	sc.skipped = 0
	ok := m.screen(d, y, req)
	fell := 0.0
	if !ok {
		fell = 1
		d.lg = m.fullHead(d.lg, y)
	}
	sc.fall = 0.75*sc.fall + 0.25*fell
	return nil
}

// screenRetry is how many tokens run the full head directly, once the
// screen kept falling back, before it is tried again.
const screenRetry = 8

// fullHead is every row exactly, eight rows per kernel call.
func (m *Model) fullHead(dst, y []float32) []float32 {
	V, D := m.Vocab, m.D
	if len(dst) != V {
		dst = make([]float32, V)
	}
	emb := m.embed
	m.host.pool.forRange(V, 8, func(_, lo, hi int) {
		var rows [8][]byte
		var out [8]float32
		r := lo
		for ; r+8 <= hi; r += 8 {
			for i := range rows {
				rows[i] = emb[(r+i)*D*2 : (r+i+1)*D*2]
			}
			bf16Rows8(&rows, y, &out)
			copy(dst[r:r+8], out[:])
		}
		for ; r < hi; r++ {
			dst[r] = bf16Dot(emb[r*D*2:(r+1)*D*2], y)
		}
	})
	return dst
}

// rescore writes the exact logit of each listed row into lg, a part per
// contiguous piece of the list.
func (m *Model) rescoreHost(lg []float32, y []float32, lists [][]int32) {
	var all []int32
	for _, l := range lists {
		all = append(all, l...)
	}
	if len(all) == 0 {
		return
	}
	D := m.D
	emb := m.embed
	m.host.pool.forRange(len(all), 8, func(_, lo, hi int) {
		var rows [8][]byte
		var out [8]float32
		i := lo
		for ; i+8 <= hi; i += 8 {
			for k := range rows {
				r := int(all[i+k])
				rows[k] = emb[r*D*2 : (r+1)*D*2]
			}
			bf16Rows8(&rows, y, &out)
			for k := range rows {
				lg[all[i+k]] = out[k]
			}
		}
		for ; i < hi; i++ {
			r := int(all[i])
			lg[r] = bf16Dot(emb[r*D*2:(r+1)*D*2], y)
		}
	})
}

// screen fills d.lg with the rows the sampler can read, exactly, and -Inf
// elsewhere. False means the full head should run.
func (m *Model) screen(d *dialog, y []float32, req *headReq) bool {
	sc := m.host.head
	pool := m.host.pool
	V, D := m.Vocab, m.D
	dp := sc.dp
	tk := hostClock()
	// y1, y2 are y's norms (the f32 rounding term); c1, c2 are y' = y*col's.
	var y1, y2, c1, c2, cmax float64
	for j, v := range y {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return false
		}
		y1 += math.Abs(f)
		y2 += f * f
		c := f * sc.col[j]
		c1 += math.Abs(c)
		c2 += c * c
		cmax = math.Max(cmax, math.Abs(c))
	}
	y1 *= 1 + 1e-9
	y2 = math.Sqrt(y2) * (1 + 1e-9)
	c1 *= 1 + 1e-9
	c2 = math.Sqrt(c2) * (1 + 1e-9)
	sy := cmax / 16383
	if sy == 0 || math.IsInf(c2, 0) {
		return false
	}
	var ysum int64
	for j, v := range y {
		c := math.Round(float64(v) * sc.col[j] / sy)
		c = math.Max(-16383, math.Min(16383, c))
		sc.y16[j] = int16(c)
		ysum += int64(c)
	}
	off := 32 * ysum
	half := sy / 2 * (1 + 1e-6)
	g := 2 * float64(D+2) * 0x1p-24
	var marked []int
	for _, id := range req.recent {
		if id >= 0 && id < V && !sc.pen[id] && (req.keep == nil || !req.keep(id)) {
			sc.pen[id] = true
			marked = append(marked, id)
		}
	}
	defer func() {
		for _, id := range marked {
			sc.pen[id] = false
		}
	}()
	// Results are kept per block of rows, not per worker: a worker runs
	// several chunks, and the lists keep row order.
	const blk = 256
	nb := (V + blk - 1) / blk
	bests := make([]float64, nb)
	pool.forRange(nb, 1, func(part, b0, b1 int) {
		buf := sc.part[part]
		if cap(buf) < blk {
			buf = make([]int32, blk)
			sc.part[part] = buf
		}
		buf = buf[:blk]
		for bi := b0; bi < b1; bi++ {
			b := math.Inf(-1)
			r0 := bi * blk
			n := min(blk, V-r0)
			u6Rows(sc.lo[r0*dp/2:(r0+n)*dp/2], sc.hi[r0*dp/4:(r0+n)*dp/4], sc.y16, dp, n, buf)
			for i := 0; i < n; i++ {
				r := r0 + i
				ap := float64(int64(buf[i])-off) * float64(sc.s[r]) * sy
				e := math.Min(c1*float64(sc.dl[r]), c2*float64(sc.r2[r])) +
					g*math.Min(y1*float64(sc.amax[r]), y2*float64(sc.w2[r])) +
					half*float64(sc.s1[r])
				e = e*(1+1e-6) + 1e-12*math.Abs(ap) + 1e-30
				sc.ub[r] = ap + e
				lo := ap - e
				if sc.pen[r] {
					lo = penalized(lo)
				}
				b = max(b, lo)
			}
			bests[bi] = b
		}
	})
	best := math.Inf(-1)
	for _, b := range bests {
		best = max(best, b)
	}
	if math.IsNaN(best) || math.IsInf(best, 0) {
		return false
	}
	tk.lap(&hostProf.scr)
	cut1 := cutUnder(best)
	if !m.keepHost(cut1, math.Inf(1)) {
		return false
	}
	if len(d.lg) != V {
		d.lg = make([]float32, V)
	}
	lg := d.lg
	ninf := float32(math.Inf(-1))
	pool.forRange(V, 1024, func(_, lo, hi int) {
		for i := lo; i < hi; i++ {
			lg[i] = ninf
		}
	})
	first := append([][]int32(nil), sc.keep...)
	tk.lap(&hostProf.keep)
	m.rescoreHost(lg, y, first)
	tk.lap(&hostProf.resc)
	if req.temp <= 0 {
		return true
	}
	trueBest := math.Inf(-1)
	for _, l := range first {
		for _, r := range l {
			v := float64(lg[r])
			if math.IsNaN(v) || math.IsInf(v, 0) {
				continue
			}
			if sc.pen[r] {
				v = penalized(v)
			}
			trueBest = max(trueBest, v)
		}
	}
	cut2, wider := widerCut(cut1, trueBest, req.temp)
	if !wider {
		return true
	}
	// first holds sc.keep's arrays; the refill must not write over them.
	for i := range sc.keep {
		sc.keep[i] = nil
	}
	if !m.keepHost(cut2, cut1) {
		return false
	}
	m.rescoreHost(lg, y, sc.keep)
	return true
}

// keepHost fills sc.keep, one list per block of rows in row order, with the
// rows whose upper bound is in [cut, below). False means too many rows to
// rescore.
func (m *Model) keepHost(cut, below float64) bool {
	sc := m.host.head
	pool := m.host.pool
	limit := m.maxHostCand()
	const blk = 8192
	nb := (m.Vocab + blk - 1) / blk
	if len(sc.keep) != nb {
		sc.keep = make([][]int32, nb)
	}
	var count atomic.Int64
	pool.forRange(nb, 1, func(_, b0, b1 int) {
		for bi := b0; bi < b1; bi++ {
			l := sc.keep[bi][:0]
			for r := bi * blk; r < min(m.Vocab, (bi+1)*blk); r++ {
				if u := sc.ub[r]; u >= cut && u < below {
					l = append(l, int32(r))
				}
			}
			sc.keep[bi] = l
			if count.Add(int64(len(l))) > int64(limit) {
				return
			}
		}
	})
	return count.Load() <= int64(limit)
}
