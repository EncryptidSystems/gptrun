package hodge

import (
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"gptrun/internal/rt"
)

func cutShader(t *testing.T, path, mark string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	s := string(b)
	i := strings.Index(s, mark)
	if i < 0 {
		t.Fatalf("%s has no %s", path, mark)
	}
	return s[:i]
}

func appendU32(b []byte, v uint32) []byte {
	var a [4]byte
	binary.LittleEndian.PutUint32(a[:], v)
	return append(b, a[:]...)
}

func appendF32(b []byte, v float32) []byte {
	return appendU32(b, math.Float32bits(v))
}

func setU32(b []byte, i int, v uint32) {
	binary.LittleEndian.PutUint32(b[i*4:], v)
}

func appendAxis(b []byte, a axisMap) ([]byte, int) {
	off := len(b)
	b = appendU32(b, uint32(a.n))
	b = appendU32(b, uint32(a.g))
	for _, i := range a.i0 {
		b = appendU32(b, uint32(i))
	}
	for _, i := range a.i1 {
		b = appendU32(b, uint32(i))
	}
	for _, w := range a.w0 {
		b = appendF32(b, w)
	}
	return b, off
}

func pad4(b []byte) []byte {
	for len(b)%4 != 0 {
		b = append(b, 0)
	}
	return b
}

func packFFN(f *moeFFN) []byte {
	b := make([]byte, 26*4)
	putOff := func(slot int, buf []byte) ([]byte, int) {
		off := len(buf)
		return buf, off
	}
	_ = putOff
	off := len(b)
	for i := 0; i < f.D; i++ {
		for e := 0; e < f.experts; e++ {
			b = appendF32(b, f.router[e*f.D+i])
		}
	}
	setU32(b, 15, uint32(off))
	off = len(b)
	for _, v := range f.rbias {
		b = appendF32(b, v)
	}
	setU32(b, 16, uint32(off))
	off = len(b)
	for _, v := range f.guBias {
		b = appendF32(b, v)
	}
	setU32(b, 17, uint32(off))
	off = len(b)
	for _, v := range f.dnBias {
		b = appendF32(b, v)
	}
	setU32(b, 18, uint32(off))
	has := len(f.sub) == f.F && !unit(f.sub)
	if has {
		off = len(b)
		for _, v := range f.sub {
			b = appendF32(b, v)
		}
		setU32(b, 19, uint32(off))
	}
	var o int
	b, o = appendAxis(b, f.lift.d)
	setU32(b, 20, uint32(o))
	b, o = appendAxis(b, f.lift.two)
	setU32(b, 21, uint32(o))
	b, o = appendAxis(b, f.lift.f)
	setU32(b, 22, uint32(o))
	b, o = appendAxis(b, f.lift.dout)
	setU32(b, 23, uint32(o))

	type plane struct {
		w      []byte
		s      float32
		center int
	}
	gu := []plane{{f.gu.w, f.gu.s, 1}}
	for _, lb := range f.gu.limbs {
		gu = append(gu, plane{lb.w, lb.s, lb.center})
	}
	dn := []plane{{f.down.w, f.down.s, 1}}
	for _, lb := range f.down.limbs {
		dn = append(dn, plane{lb.w, lb.s, lb.center})
	}
	// Limb headers first, byte offsets patched after the bytes are placed.
	guAt := len(b)
	for range gu {
		b = appendU32(b, 0)
		b = appendU32(b, 0)
		b = appendU32(b, 0)
		b = appendU32(b, 0)
	}
	dnAt := len(b)
	for range dn {
		b = appendU32(b, 0)
		b = appendU32(b, 0)
		b = appendU32(b, 0)
		b = appendU32(b, 0)
	}
	place := func(at int, ps []plane) {
		for i, p := range ps {
			b = pad4(b)
			byteOff := len(b)
			b = append(b, p.w...)
			base := at + i*16
			binary.LittleEndian.PutUint32(b[base:], uint32(byteOff))
			binary.LittleEndian.PutUint32(b[base+4:], math.Float32bits(p.s))
			binary.LittleEndian.PutUint32(b[base+8:], uint32(int32(p.center)))
		}
	}
	place(guAt, gu)
	place(dnAt, dn)
	b = pad4(b)
	setU32(b, 24, uint32(guAt))
	setU32(b, 25, uint32(dnAt))
	setU32(b, 0, uint32(f.D))
	setU32(b, 1, uint32(f.F))
	setU32(b, 2, uint32(f.experts))
	setU32(b, 3, uint32(f.topK))
	setU32(b, 4, math.Float32bits(f.alpha))
	setU32(b, 5, math.Float32bits(f.limit))
	eb := math.Float64bits(f.eps)
	setU32(b, 6, uint32(eb))
	setU32(b, 7, uint32(eb>>32))
	flags := uint32(0)
	if f.gemma {
		flags |= 1
	}
	if has {
		flags |= 2
	}
	setU32(b, 8, flags)
	setU32(b, 9, uint32(f.gu.rows))
	setU32(b, 10, uint32(f.gu.cols))
	setU32(b, 11, uint32(f.down.rows))
	setU32(b, 12, uint32(f.down.cols))
	setU32(b, 13, uint32(len(gu)))
	setU32(b, 14, uint32(len(dn)))
	return b
}

func patBytes(e, rows, cols int) []byte {
	b := make([]byte, e*(rows/4)*cols)
	for i := range b {
		b[i] = byte(i*17 + 9)
	}
	return b
}

func patF(n int, s float32) []float32 {
	o := make([]float32, n)
	for i := range o {
		o[i] = float32(i%23)*s - 0.05
	}
	return o
}

func synthChart(D, F, E, K, guR, guC, dnR, dnC int, gemma, withSub, withLimb bool) *moeFFN {
	f := &moeFFN{
		experts: E, topK: K, D: D, F: F, two: 2 * F,
		alpha: gptAlpha, limit: gptLimit, eps: 1e-5, gemma: gemma,
		gu:     gridW{rows: guR, cols: guC, w: patBytes(E, guR, guC), s: 0.02},
		down:   gridW{rows: dnR, cols: dnC, w: patBytes(E, dnR, dnC), s: 0.015},
		guBias: patF(E*2*F, 0.01),
		dnBias: patF(E*D, 0.01),
		router: patF(E*D, 0.002),
		rbias:  patF(E, 0.1),
		lift:   liftsFrom(D, F, guR, guC, dnR, dnC),
	}
	if withSub {
		f.sub = patF(F, 0.02)
		for i := range f.sub {
			f.sub[i] += 0.7
		}
	}
	if withLimb {
		f.gu.limbs = []limb{{w: patBytes(E, guR, guC), s: 0.001, center: 3}}
		f.down.limbs = []limb{{w: patBytes(E, dnR, dnC), s: 0.001, center: 2}}
	}
	return f
}

type chartPipes struct {
	dot, pick, gd, up, silu, rms, gf, down, gather          uint32
	dotG, pickG, gdG, upG, siluG, rmsG, gfG, downG, gatherG uint32
	y, wr, scratch, job, pack                               uint32
}

func loadChart(t *testing.T, d *rt.Dev) chartPipes {
	t.Helper()
	src := cutShader(t, `C:\Users\grego\gotmp\fma.wgsl`, "@group") +
		cutShader(t, `C:\Users\grego\gotmp\soft2.wgsl`, "@compute") +
		func() string {
			b, err := os.ReadFile(`C:\Users\grego\gotmp\chart.wgsl`)
			if err != nil {
				t.Fatal(err)
			}
			return string(b)
		}()
	if err := d.Shader("chart", src); err != nil {
		t.Fatal(err)
	}
	kinds := []byte{rt.KindUniDyn, rt.KindRO, rt.KindRO, rt.KindRW, rt.KindRW}
	var c chartPipes
	var err error
	ents := []struct {
		name string
		p, g *uint32
	}{
		{"dot", &c.dot, &c.dotG},
		{"pick", &c.pick, &c.pickG},
		{"gd", &c.gd, &c.gdG},
		{"up", &c.up, &c.upG},
		{"silu", &c.silu, &c.siluG},
		{"rms", &c.rms, &c.rmsG},
		{"gf", &c.gf, &c.gfG},
		{"down", &c.down, &c.downG},
		{"gather", &c.gather, &c.gatherG},
	}
	for _, e := range ents {
		*e.p, err = d.Pipe(e.name, "chart", e.name, "", kinds)
		if err != nil {
			t.Fatal(e.name, err)
		}
	}
	return c
}

func bindChart(t *testing.T, d *rt.Dev, c *chartPipes, f *moeFFN, x []float32) {
	t.Helper()
	bindChartTag(t, d, c, f, x, "")
}

func bindChartTag(t *testing.T, d *rt.Dev, c *chartPipes, f *moeFFN, x []float32, tag string) {
	t.Helper()
	pk := packFFN(f)
	var err error
	if c.pack, err = d.Buf(tag+"pack", pk, len(pk)); err != nil {
		t.Fatal(err)
	}
	if c.y, err = d.Buf(tag+"y", f32bytes(x), len(x)*4); err != nil {
		t.Fatal(err)
	}
	if c.wr, err = d.Buf(tag+"wr", make([]byte, f.D*4), f.D*4); err != nil {
		t.Fatal(err)
	}
	ns := 3*f.F + 16 + 256
	if c.scratch, err = d.Buf(tag+"scratch", make([]byte, ns*4), ns*4); err != nil {
		t.Fatal(err)
	}
	job := make([]byte, f.topK*256)
	for tslot := 0; tslot < f.topK; tslot++ {
		binary.LittleEndian.PutUint32(job[tslot*256:], uint32(tslot))
	}
	if c.job, err = d.Buf(tag+"job", job, len(job)); err != nil {
		t.Fatal(err)
	}
	binds := []rt.Bind{{Buf: tag + "job", Size: 16}, {Buf: tag + "pack"}, {Buf: tag + "y"}, {Buf: tag + "wr"}, {Buf: tag + "scratch"}}
	groups := []struct {
		name, pipe string
		id         *uint32
	}{
		{"dot", "dot", &c.dotG},
		{"pick", "pick", &c.pickG},
		{"gd", "gd", &c.gdG},
		{"up", "up", &c.upG},
		{"silu", "silu", &c.siluG},
		{"rms", "rms", &c.rmsG},
		{"gf", "gf", &c.gfG},
		{"down", "down", &c.downG},
		{"gather", "gather", &c.gatherG},
	}
	for _, g := range groups {
		*g.id, err = d.Group(tag+g.name, g.pipe, binds)
		if err != nil {
			t.Fatal(g.name, err)
		}
	}
}

func chartOps(c chartPipes, f *moeFFN) []rt.Op {
	ops := []rt.Op{
		{Tag: rt.OpDispatch, Pipe: c.dot, Group: c.dotG, X: 1, Y: 1, Z: 1},
		{Tag: rt.OpDispatch, Pipe: c.pick, Group: c.pickG, X: 1, Y: 1, Z: 1},
		{Tag: rt.OpDispatch, Pipe: c.gd, Group: c.gdG, X: 1, Y: 1, Z: 1},
	}
	siluX := uint32((f.F + 255) / 256)
	for tslot := 0; tslot < f.topK; tslot++ {
		dyn := uint32(tslot * 256)
		ops = append(ops,
			rt.Op{Tag: rt.OpDispatch, Pipe: c.up, Group: c.upG, X: 1, Y: 1, Z: 1, Dyn: dyn},
			rt.Op{Tag: rt.OpDispatch, Pipe: c.silu, Group: c.siluG, X: siluX, Y: 1, Z: 1},
			rt.Op{Tag: rt.OpDispatch, Pipe: c.rms, Group: c.rmsG, X: 1, Y: 1, Z: 1},
			rt.Op{Tag: rt.OpDispatch, Pipe: c.gf, Group: c.gfG, X: 1, Y: 1, Z: 1},
			rt.Op{Tag: rt.OpDispatch, Pipe: c.down, Group: c.downG, X: 1, Y: 1, Z: 1, Dyn: dyn},
		)
	}
	return ops
}

func traceHost(f *moeFFN, x []float32) (idx []int, wt, xg, g, u, h []float32) {
	logits := make([]float32, f.experts)
	for e := 0; e < f.experts; e++ {
		row := f.router[e*f.D : (e+1)*f.D]
		var s float32
		for i, v := range x {
			s += row[i] * v
		}
		logits[e] = s + f.rbias[e]
	}
	idx, wt = moeTopK(logits, f.topK)
	xg = f.lift.d.down(x)
	e := idx[len(idx)-1]
	fine := f.lift.two.up(f.gu.applyCol(e, xg))
	bias := f.guBias[e*f.two : (e+1)*f.two]
	g = make([]float32, f.F)
	u = make([]float32, f.F)
	for r := 0; r < f.F; r++ {
		g[r] = fine[2*r] + bias[2*r]
		u[r] = fine[2*r+1] + bias[2*r+1]
	}
	h = moeSwiGLU(g, u, f.alpha, f.limit)
	if len(f.sub) == len(h) && !unit(f.sub) {
		h = rms(h, f.sub, f.eps, f.gemma)
	}
	return idx, wt, xg, g, u, h
}

func cmpBits(t *testing.T, name string, got, want []float32) {
	t.Helper()
	miss := 0
	for i := range want {
		if i >= len(got) || math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			miss++
			if miss <= 3 {
				gb := uint32(0)
				if i < len(got) {
					gb = math.Float32bits(got[i])
				}
				t.Logf("%s[%d] got %x want %x", name, i, gb, math.Float32bits(want[i]))
			}
		}
	}
	if miss != 0 {
		t.Logf("%s %d/%d differ", name, miss, len(want))
	}
}

func cmpDelta(t *testing.T, d *rt.Dev, c chartPipes, f *moeFFN, x []float32) {
	t.Helper()
	want := f.delta(x)
	ns := 3*f.F + 16 + 256
	out, err := d.Run(chartOps(c, f), []rt.Get{{Buf: c.wr, N: f.D * 4}, {Buf: c.scratch, N: ns * 4}})
	if err != nil {
		t.Fatal(err)
	}
	got := f32s(out[:f.D*4])
	sc := f32s(out[f.D*4:])
	idx, wt, xg, g, u, h := traceHost(f, x)
	sH := 2 * f.F
	sIdx, sWt, sXg := 3*f.F, 3*f.F+8, 3*f.F+16
	gotIdx := make([]float32, f.topK)
	for tslot := 0; tslot < f.topK; tslot++ {
		gi := math.Float32bits(sc[sIdx+tslot])
		if gi != uint32(idx[tslot]) {
			t.Logf("idx[%d] got %d want %d", tslot, gi, idx[tslot])
		}
		gotIdx[tslot] = sc[sWt+tslot]
	}
	cmpBits(t, "wt", gotIdx, wt)
	cmpBits(t, "xg", sc[sXg:sXg+len(xg)], xg)
	cmpBits(t, "h", sc[sH:sH+f.F], h)
	_ = g
	_ = u
	miss, down, up := 0, 0, 0
	for i := range want {
		if math.Float32bits(got[i]) == math.Float32bits(want[i]) {
			continue
		}
		miss++
		gb, wb := math.Float32bits(got[i]), math.Float32bits(want[i])
		if gb+1 == wb {
			down++
		} else if wb+1 == gb {
			up++
		}
		if miss <= 4 {
			t.Logf("z[%d] got %x %g want %x %g", i, math.Float32bits(got[i]), got[i], math.Float32bits(want[i]), want[i])
		}
	}
	if miss != 0 {
		t.Fatalf("%d/%d outputs differ (%d one ulp down, %d one ulp up)", miss, len(want), down, up)
	}
}

func TestChartGPU(t *testing.T) {
	d := openDev(t)
	c := loadChart(t, d)

	tie := synthChart(32, 32, 4, 2, 8, 8, 8, 8, false, false, false)
	tie.rbias[1] = 2
	tie.rbias[3] = 2
	x0 := make([]float32, tie.D)
	bindChart(t, d, &c, tie, x0)
	cmpDelta(t, d, c, tie, x0)

	// A second shape needs fresh buffers. Rebuild on a new device so names do not collide.
}

func TestChartGPUSub(t *testing.T) {
	d := openDev(t)
	base := loadChart(t, d)
	x := patF(32, 0.03)
	cases := []struct {
		name             string
		gemma, sub, limb bool
	}{
		{"plain", false, false, false},
		{"limb", false, false, true},
		{"sub", true, true, false},
		{"all", true, true, true},
	}
	for _, cs := range cases {
		cs := cs
		f := synthChart(32, 48, 4, 2, 8, 12, 12, 8, cs.gemma, cs.sub, cs.limb)
		c := base
		bindChartTag(t, d, &c, f, x, cs.name)
		t.Run(cs.name, func(t *testing.T) {
			cmpDelta(t, d, c, f, x)
		})
	}
}

func TestChartGPUBig(t *testing.T) {
	d := openDev(t)
	c := loadChart(t, d)
	const D, F, E = 2560, 6912, 128
	guR, guC := gridSize(D), gridSize(2*F)
	dnR, dnC := gridSize(F), gridSize(D)
	f := synthChart(D, F, E, 4, guR, guC, dnR, dnC, true, true, true)
	x := patF(D, 0.01)
	bindChart(t, d, &c, f, x)
	cmpDelta(t, d, c, f, x)
	ops := chartOps(c, f)
	phase := func(name string, part []rt.Op) {
		t.Helper()
		if _, err := d.Run(part, nil); err != nil {
			t.Fatal(err)
		}
		const reps = 4
		t0 := time.Now()
		for i := 0; i < reps; i++ {
			if _, err := d.Run(part, nil); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("phase %s %s", name, time.Since(t0)/reps)
	}
	bucket := map[uint32][]rt.Op{}
	for _, op := range ops {
		bucket[op.Pipe] = append(bucket[op.Pipe], op)
	}
	for _, name := range []struct {
		n string
		p uint32
	}{
		{"dot", c.dot}, {"pick", c.pick}, {"gd", c.gd},
		{"up", c.up}, {"silu", c.silu}, {"rms", c.rms}, {"gf", c.gf}, {"down", c.down},
	} {
		phase(name.n, bucket[name.p])
	}
	gops := make([]rt.Op, 4)
	for i := range gops {
		gops[i] = rt.Op{Tag: rt.OpDispatch, Pipe: c.gather, Group: c.gatherG, X: 1, Y: 1, Z: 1}
	}
	phase("gatherx4", gops)
	if _, err := d.Run(ops, nil); err != nil {
		t.Fatal(err)
	}
	const reps = 6
	t0 := time.Now()
	for i := 0; i < reps; i++ {
		if _, err := d.Run(ops, nil); err != nil {
			t.Fatal(err)
		}
	}
	gpu := time.Since(t0) / reps
	t1 := time.Now()
	for i := 0; i < reps; i++ {
		_ = f.delta(x)
	}
	cpu := time.Since(t1) / reps
	t.Logf("layer gpu %s  cpu %s  gu %dx%d dn %dx%d", gpu, cpu, guR, guC, dnR, dnC)
	if gpu >= cpu+250*time.Microsecond {
		t.Logf("gpu chart %s stays off the reply path; cpu %s", gpu, cpu)
	}
}
