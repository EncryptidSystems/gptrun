package hodge

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"

	"gptrun/internal/rt"
)

// TestChartDenorm reports whether this GPU keeps f32 subnormals through a
// multiply and a store. The chart's sigmoid is a subnormal for a large
// negative gate, and the host keeps that bit.
func TestChartDenorm(t *testing.T) {
	d := openDev(t)
	src := `
@group(0) @binding(0) var<storage, read_write> b: array<u32>;
@compute @workgroup_size(1)
fn main() {
  // Round-trip the smallest f32 subnormal through storage as f32 bits.
  let s = bitcast<f32>(1u);
  b[0] = bitcast<u32>(s);
  b[1] = bitcast<u32>(s * 1.0);
  b[2] = bitcast<u32>(s + 0.0);
  let e = exp(-100.0);
  b[3] = bitcast<u32>(e);
  b[4] = bitcast<u32>(bitcast<f32>(0x00000001u));
}
`
	if err := d.Shader("denorm", src); err != nil {
		t.Fatal(err)
	}
	id, err := d.Buf("b", make([]byte, 32), 32)
	if err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("denorm", "denorm", "main", "", []byte{rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Group("denorm", "denorm", []rt.Bind{{Buf: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	out, err := d.Run([]rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: g, X: 1, Y: 1, Z: 1}}, []rt.Get{{Buf: id, N: 20}})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 5; i++ {
		u := binary.LittleEndian.Uint32(out[i*4:])
		t.Logf("b[%d]=%08x %g", i, u, math.Float32frombits(u))
	}
	host := math.Float32bits(float32(math.Exp(-100)))
	t.Logf("host exp(-100) %08x", host)
}

func TestChartFMA(t *testing.T) {
	d := openDev(t)
	src, err := os.ReadFile(`C:\Users\grego\gotmp\fma.wgsl`)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.Shader("fma", string(src)); err != nil {
		t.Fatal(err)
	}
	const n = 256
	rng := rand.New(rand.NewSource(3))
	in := make([]byte, n*6*4)
	type triple struct{ x, y, z float64 }
	vals := make([]triple, n)
	for i := 0; i < n; i++ {
		x := rng.NormFloat64()
		y := rng.NormFloat64()
		z := rng.NormFloat64()
		if x == 0 || y == 0 || z == 0 {
			x, y, z = 1.1, 1.2, 0.3
		}
		vals[i] = triple{x, y, z}
		putU64(in[(i*6+0)*4:], math.Float64bits(x))
		putU64(in[(i*6+2)*4:], math.Float64bits(y))
		putU64(in[(i*6+4)*4:], math.Float64bits(z))
	}
	if _, err := d.Buf("inn", in, len(in)); err != nil {
		t.Fatal(err)
	}
	outN := n * 2 * 4
	oid, err := d.Buf("outt", make([]byte, outN), outN)
	if err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("fma", "fma", "probe", "", []byte{rt.KindRO, rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Group("fma", "fma", []rt.Bind{{Buf: "inn"}, {Buf: "outt"}})
	if err != nil {
		t.Fatal(err)
	}
	out, err := d.Run([]rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: g, X: n / 64, Y: 1, Z: 1}}, []rt.Get{{Buf: oid, N: outN}})
	if err != nil {
		t.Fatal(err)
	}
	miss := 0
	for i := 0; i < n; i++ {
		got := binary.LittleEndian.Uint64(out[i*8:])
		want := math.Float64bits(math.FMA(vals[i].x, vals[i].y, vals[i].z))
		if got != want {
			miss++
			if miss <= 5 {
				t.Logf("fma %g %g %g got %x want %x", vals[i].x, vals[i].y, vals[i].z, got, want)
			}
		}
	}
	if miss != 0 {
		t.Fatalf("fma miss %d/%d", miss, n)
	}
}

func putU64(b []byte, v uint64) {
	binary.LittleEndian.PutUint64(b, v)
}

func TestChartExpSig(t *testing.T) {
	d := openDev(t)
	a, err := os.ReadFile(`C:\Users\grego\gotmp\fma.wgsl`)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(`C:\Users\grego\gotmp\soft2.wgsl`)
	if err != nil {
		t.Fatal(err)
	}
	alpha := math.Float32bits(float32(1.702))
	src := string(a) + "\n" + string(b)
	src = replaceAll(src, "ALPHA_BITS", itoa(alpha))
	if err := d.Shader("esig", src); err != nil {
		t.Fatal(err)
	}
	const n = 128
	rng := rand.New(rand.NewSource(4))
	in := make([]byte, n*4)
	gs := make([]float32, n)
	for i := 0; i < n; i++ {
		g := float32(rng.NormFloat64() * 6)
		if i%5 == 0 {
			g = float32(-40 - rng.Float64()*40)
		}
		gs[i] = g
		binary.LittleEndian.PutUint32(in[i*4:], math.Float32bits(g))
	}
	if _, err := d.Buf("inn", in, len(in)); err != nil {
		t.Fatal(err)
	}
	outN := n * 3 * 4
	oid, err := d.Buf("outt", make([]byte, outN), outN)
	if err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("esig", "esig", "esig", "", []byte{rt.KindRO, rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	grp, err := d.Group("esig", "esig", []rt.Bind{{Buf: "inn"}, {Buf: "outt"}})
	if err != nil {
		t.Fatal(err)
	}
	out, err := d.Run([]rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: grp, X: n / 64, Y: 1, Z: 1}}, []rt.Get{{Buf: oid, N: outN}})
	if err != nil {
		t.Fatal(err)
	}
	missE, missS := 0, 0
	af := float32(1.702)
	for i := 0; i < n; i++ {
		gotE := binary.LittleEndian.Uint64(out[i*12:])
		wantE := math.Float64bits(math.Exp(float64(gs[i])))
		if gotE != wantE && !(math.IsInf(math.Float64frombits(gotE), 0) && math.IsInf(math.Exp(float64(gs[i])), 0)) {
			missE++
			if missE <= 4 {
				t.Logf("exp %g got %x want %x", gs[i], gotE, wantE)
			}
		}
		gotS := binary.LittleEndian.Uint32(out[i*12+8:])
		wantS := math.Float32bits(float32(1 / (1 + math.Exp(float64(-af*gs[i])))))
		if gotS != wantS {
			missS++
			if missS <= 4 {
				t.Logf("sig %g got %x want %x", gs[i], gotS, wantS)
			}
		}
	}
	if missE != 0 || missS != 0 {
		t.Fatalf("exp miss %d sig miss %d / %d", missE, missS, n)
	}
	// The first submit pays for pipeline creation. Time the repeats.
	t0 := time.Now()
	const reps = 5
	for r := 0; r < reps; r++ {
		if _, err := d.Run([]rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: grp, X: n / 64, Y: 1, Z: 1}}, nil); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("%d sigmoids x %d: %s", n, reps, time.Since(t0)/reps)

	const big = 27648
	inB := make([]byte, big*4)
	for i := 0; i < big; i++ {
		binary.LittleEndian.PutUint32(inB[i*4:], math.Float32bits(float32(i%17)*0.2-1))
	}
	if _, err := d.Buf("innB", inB, len(inB)); err != nil {
		t.Fatal(err)
	}
	outB := big * 3 * 4
	if _, err := d.Buf("outB", make([]byte, outB), outB); err != nil {
		t.Fatal(err)
	}
	grpB, err := d.Group("esigB", "esig", []rt.Bind{{Buf: "innB"}, {Buf: "outB"}})
	if err != nil {
		t.Fatal(err)
	}
	opB := []rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: grpB, X: big / 64, Y: 1, Z: 1}}
	if _, err := d.Run(opB, nil); err != nil {
		t.Fatal(err)
	}
	t1 := time.Now()
	const repsB = 8
	for r := 0; r < repsB; r++ {
		if _, err := d.Run(opB, nil); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("%d sigmoids: %s", big, time.Since(t1)/repsB)
}

func replaceAll(s, old, new string) string {
	for {
		i := indexOf(s, old)
		if i < 0 {
			return s
		}
		s = s[:i] + new + s[i+len(old):]
	}
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func itoa(v uint32) string {
	const hex = "0123456789abcdef"
	b := []byte{'0', 'x', '0', '0', '0', '0', '0', '0', '0', '0', 'u'}
	for i := 0; i < 8; i++ {
		b[9-i] = hex[v&0xf]
		v >>= 4
	}
	return string(b)
}
