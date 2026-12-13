package hodge

import (
	"math"
	"math/rand"
	"os"
	"testing"
	"time"

	"gptrun/internal/rt"
)

func openDev(t *testing.T) *rt.Dev {
	t.Helper()
	if _, err := os.Stat(rt.Exe()); err != nil {
		t.Skip(err)
	}
	d, err := rt.Open()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(d.Close)
	return d
}

func TestProbeRoundTrip(t *testing.T) {
	d := openDev(t)
	src := `
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(1)
fn main() { o[0] = o[0] + 1.0; }
`
	if err := d.Shader("rtprobe", src); err != nil {
		t.Fatal(err)
	}
	oid, err := d.Buf("o", make([]byte, 16), 16)
	if err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("rt", "rtprobe", "main", "", []byte{rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Group("rt", "rt", []rt.Bind{{Buf: "o"}})
	if err != nil {
		t.Fatal(err)
	}
	op := []rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: g, X: 1, Y: 1, Z: 1}}
	many := make([]rt.Op, 72)
	for i := range many {
		many[i] = op[0]
	}
	if _, err := d.Run(op, nil); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	for i := 0; i < 72; i++ {
		if _, err := d.Run(op, nil); err != nil {
			t.Fatal(err)
		}
	}
	split := time.Since(t0)
	t1 := time.Now()
	if _, err := d.Run(many, nil); err != nil {
		t.Fatal(err)
	}
	fused := time.Since(t1)
	out, err := d.Run(nil, []rt.Get{{Buf: oid, N: 4}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("72 submits %s  one submit of 72 %s  o=%v", split, fused, f32s(out))
}

func TestCPUDeltaCost(t *testing.T) {
	const D, F, E = 2560, 6912, 128
	f := &moeFFN{
		experts: E, topK: 4, D: D, F: F, two: 2 * F,
		alpha: gptAlpha, limit: gptLimit,
		gu:    gridW{rows: 160, cols: 216, w: bytesCenter(E, 160, 216), s: 0.02},
		down:  gridW{rows: 216, cols: 160, w: bytesCenter(E, 216, 160), s: 0.02},
		guBias: fill(E*2*F, 0.01),
		dnBias: fill(E*D, 0.01),
		router: fill(E*D, 0.001),
		rbias:  fill(E, 0.1),
		lift:   liftsFrom(D, F, 160, 216, 216, 160),
		sub:    fill(F, 0.8),
		eps:    1e-5,
	}
	// A second limb, the shape hodge stores.
	f.gu.limbs = []limb{{w: bytesCenter(E, 160, 216), s: 0.001, center: 1}}
	f.down.limbs = []limb{{w: bytesCenter(E, 216, 160), s: 0.001, center: 3}}
	x := fill(D, 0.25)
	for i := range x {
		x[i] = float32(i%17) * 0.01
	}
	z := f.delta(x)
	if len(z) != D {
		t.Fatal(len(z))
	}
	t0 := time.Now()
	const reps = 4
	for i := 0; i < reps; i++ {
		z = f.delta(x)
	}
	t.Logf("one layer delta %s  z0 %v", time.Since(t0)/reps, z[0])
}

func TestProbeChartFloor(t *testing.T) {
	d := openDev(t)
	// One layer's worth of the parallel work, plus a sequential f32 sum of F*topK
	// and a sequential integer loop standing in for a soft-f64 add.
	src := `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> r: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3u) {
  if (wg.x == 0u) {
    // 128 router dots of length 2560.
    if (tid < 128u) {
      var s = 0.0;
      for (var i = 0u; i < 2560u; i++) {
        s = s + r[tid * 2560u + i] * x[i];
      }
      o[tid] = s;
    }
    // sequential f32 sum, one thread, 27648 terms.
    if (tid == 0u) {
      var s = 0.0;
      for (var i = 0u; i < 27648u; i++) {
        s = s + x[i % 2560u] * x[i % 2560u];
      }
      o[200] = s;
    }
    // soft-add stand-in: ~40 integer ops, 27648 times, one thread.
    if (tid == 1u) {
      var a = 1u;
      var b = 2u;
      for (var i = 0u; i < 27648u; i++) {
        let s = a + b;
        let c = (a & b) | ((a | b) & ~s); // carry-ish
        a = s ^ (c << 1u);
        b = (b << 1u) | (b >> 31u);
        a = a + (i & 7u);
      }
      o[201] = f32(a);
    }
  } else {
    // hardware exp, 4*6912 values over the other workgroups.
    let i = (wg.x - 1u) * 256u + tid;
    if (i < 27648u) {
      let g = x[i % 2560u];
      o[256u + i] = 1.0 / (1.0 + exp(-1.702 * min(g, 7.0)));
    }
  }
}
`
	if err := d.Shader("floor", src); err != nil {
		t.Fatal(err)
	}
	x := fill(2560, 0.2)
	r := fill(128*2560, 0.001)
	if _, err := d.Buf("x", f32bytes(x), len(x)*4); err != nil {
		t.Fatal(err)
	}
	if _, err := d.Buf("r", f32bytes(r), len(r)*4); err != nil {
		t.Fatal(err)
	}
	// o needs 256 + 27648 floats
	n := (256 + 27648) * 4
	if _, err := d.Buf("o", make([]byte, n), n); err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("floor", "floor", "main", "", []byte{rt.KindRO, rt.KindRO, rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Group("floor", "floor", []rt.Bind{{Buf: "x"}, {Buf: "r"}, {Buf: "o"}})
	if err != nil {
		t.Fatal(err)
	}
	// wg 0 does router+sums. wg 1.. covers 27648/256 = 108 workgroups. 109 total.
	op := []rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: g, X: 109, Y: 1, Z: 1}}
	if _, err := d.Run(op, nil); err != nil {
		t.Fatal(err)
	}
	const reps = 20
	t0 := time.Now()
	for i := 0; i < reps; i++ {
		if _, err := d.Run(op, nil); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("one layer floor (router + f32 sum + fake softadd + hw exp) %s", time.Since(t0)/reps)
}

func TestProbeF64(t *testing.T) {
	d := openDev(t)
	src := "enable f64;\n@compute @workgroup_size(1)\nfn main() {}\n"
	t.Logf("enable f64: %v", d.Shader("f64probe", src))
}

func TestProbeDotContract(t *testing.T) {
	d := openDev(t)
	const n = 256
	src := `
override N: u32;
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(1)
fn main() {
  var s = 0.0;
  for (var i = 0u; i < N; i++) {
    s = s + a[i] * b[i];
  }
  o[0] = s;
  var t = 0.0;
  for (var i = 0u; i < N; i++) {
    let p = bitcast<f32>(bitcast<u32>(a[i] * b[i]));
    t = bitcast<f32>(bitcast<u32>(t + p));
  }
  o[1] = t;
}
`
	if err := d.Shader("dotprobe", src); err != nil {
		t.Fatal(err)
	}
	av := make([]float32, n)
	bv := make([]float32, n)
	ab, bb := f32bytes(av), f32bytes(bv)
	if _, err := d.Buf("a", ab, len(ab)); err != nil {
		t.Fatal(err)
	}
	if _, err := d.Buf("b", bb, len(bb)); err != nil {
		t.Fatal(err)
	}
	oid, err := d.Buf("o", make([]byte, 16), 16)
	if err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("dot", "dotprobe", "main", "N=256", []byte{rt.KindRO, rt.KindRO, rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Group("dot", "dot", []rt.Bind{{Buf: "a"}, {Buf: "b"}, {Buf: "o"}})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(1))
	var missPlain, missCast, ntrial int
	for trial := 0; trial < 40; trial++ {
		for i := 0; i < n; i++ {
			av[i] = rng.Float32()*4 - 2
			bv[i] = rng.Float32()*4 - 2
		}
		if err := d.Write("a", 0, f32bytes(av)); err != nil {
			t.Fatal(err)
		}
		if err := d.Write("b", 0, f32bytes(bv)); err != nil {
			t.Fatal(err)
		}
		out, err := d.Run([]rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: g, X: 1, Y: 1, Z: 1}}, []rt.Get{{Buf: oid, N: 8}})
		if err != nil {
			t.Fatal(err)
		}
		got := f32s(out)
		var s float32
		for i := 0; i < n; i++ {
			s += av[i] * bv[i]
		}
		ntrial++
		if got[0] != s {
			missPlain++
		}
		if got[1] != s {
			missCast++
		}
	}
	t.Logf("plain mismatches %d/%d  bitcast mismatches %d/%d", missPlain, ntrial, missCast, ntrial)
}

func TestProbeExp(t *testing.T) {
	d := openDev(t)
	src := `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let x = a[gid.x];
  let alpha = 1.702;
  let g = min(x, 7.0);
  o[gid.x] = exp(x);
  o[gid.x + 4096u] = f32(1.0 / (1.0 + exp(-alpha * g)));
}
`
	if err := d.Shader("expprobe", src); err != nil {
		t.Fatal(err)
	}
	const n = 4096
	av := make([]float32, n)
	rng := rand.New(rand.NewSource(2))
	for i := 0; i < n; i++ {
		// Cover the SwiGLU gate and the softmax difference.
		switch i % 4 {
		case 0:
			av[i] = rng.Float32()*80 - 70
		case 1:
			av[i] = rng.Float32()*14 - 7
		case 2:
			av[i] = -rng.Float32() * 40
		default:
			av[i] = float32(i-2048) * 0.01
		}
	}
	if _, err := d.Buf("a", f32bytes(av), n*4); err != nil {
		t.Fatal(err)
	}
	oid, err := d.Buf("o", make([]byte, n*2*4), n*2*4)
	if err != nil {
		t.Fatal(err)
	}
	p, err := d.Pipe("exp", "expprobe", "main", "", []byte{rt.KindRO, rt.KindRW})
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Group("exp", "exp", []rt.Bind{{Buf: "a"}, {Buf: "o"}})
	if err != nil {
		t.Fatal(err)
	}
	out, err := d.Run([]rt.Op{{Tag: rt.OpDispatch, Pipe: p, Group: g, X: n / 256, Y: 1, Z: 1}}, []rt.Get{{Buf: oid, N: n * 2 * 4}})
	if err != nil {
		t.Fatal(err)
	}
	got := f32s(out)
	alpha := float32(1.702)
	limit := float32(7)
	var missExp, missSig int
	for i := 0; i < n; i++ {
		wantE := float32(math.Exp(float64(av[i])))
		if got[i] != wantE && !(math.IsNaN(float64(got[i])) && math.IsNaN(float64(wantE))) {
			missExp++
			if missExp <= 5 {
				t.Logf("exp x=%v gpu=%v host=%v", av[i], got[i], wantE)
			}
		}
		g := av[i]
		if g > limit {
			g = limit
		}
		wantS := float32(1 / (1 + math.Exp(float64(-alpha*g))))
		if got[n+i] != wantS {
			missSig++
			if missSig <= 5 {
				t.Logf("sig g=%v gpu=%v host=%v", g, got[n+i], wantS)
			}
		}
	}
	t.Logf("exp mismatches %d/%d  sigmoid mismatches %d/%d", missExp, n, missSig, n)
}
