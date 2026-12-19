package hodge

import (
	"math"
	"math/rand"
	"testing"
)

// withSIMD runs f with the assembly kernels on and then off.
func withSIMD(t *testing.T, f func(simd bool)) {
	t.Helper()
	was := useAVX2
	defer func() { setSIMD(was) }()
	if was {
		setSIMD(true)
		f(true)
	}
	setSIMD(false)
	f(false)
}

func TestTernRowsMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, k := range []int{7, 32, 46, 240, 2560, 6912 + 5} {
		rows := 13
		w := make([]byte, rows*k)
		rng.Read(w)
		q := make([]int8, k)
		for i := range q {
			q[i] = int8(rng.Intn(256) - 128)
		}
		want := make([]int32, 4*rows)
		for r := 0; r < rows; r++ {
			for c := 0; c < k; c++ {
				code := int32(w[r*k+c])
				for j := 0; j < 4; j++ {
					want[4*r+j] += int32(q[c]) * ((code >> (2 * j)) & 3)
				}
			}
		}
		withSIMD(t, func(simd bool) {
			got := make([]int32, 4*rows)
			for i := range got {
				got[i] = 99 // the kernel overwrites
			}
			ternRows(w, q, k, rows, got)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("k=%d simd=%v out[%d]=%d want %d", k, simd, i, got[i], want[i])
				}
			}
		})
	}
}

func TestI8RowsMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, k := range []int{5, 32, 2560, 2560 + 17} {
		rows := 9
		w := make([]int8, rows*k)
		for i := range w {
			w[i] = int8(rng.Intn(255) - 127)
		}
		y := make([]int16, k)
		for i := range y {
			y[i] = int16(rng.Intn(2*16383+1) - 16383)
		}
		withSIMD(t, func(simd bool) {
			got := make([]int32, rows)
			i8Rows(w, y, k, rows, got)
			for r := 0; r < rows; r++ {
				var a int64
				for c := 0; c < k; c++ {
					a += int64(w[r*k+c]) * int64(y[c])
				}
				if int64(got[r]) != a {
					t.Fatalf("k=%d simd=%v row %d = %d want %d", k, simd, r, got[r], a)
				}
			}
		})
	}
}

func randBF16Row(rng *rand.Rand, k int) []byte {
	b := make([]byte, 2*k)
	for j := 0; j < k; j++ {
		f := float32(rng.NormFloat64() * 0.05)
		u := math.Float32bits(f) >> 16
		b[2*j], b[2*j+1] = byte(u), byte(u>>8)
	}
	return b
}

func TestBF16Rows8MatchesDot(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, k := range []int{3, 8, 2560, 2565} {
		var rows [8][]byte
		for i := range rows {
			rows[i] = randBF16Row(rng, k)
		}
		y := make([]float32, k)
		for i := range y {
			y[i] = float32(rng.NormFloat64())
		}
		withSIMD(t, func(simd bool) {
			var out [8]float32
			bf16Rows8(&rows, y, &out)
			for i := range rows {
				want := bf16Dot(rows[i], y)
				if math.Float32bits(out[i]) != math.Float32bits(want) {
					t.Fatalf("k=%d simd=%v lane %d = %g want %g", k, simd, i, out[i], want)
				}
			}
		})
	}
}

func TestAxpyColDotMatchScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for _, n := range []int{1, 8, 37, 128} {
		x := make([]float32, n)
		base := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
			base[i] = float32(rng.NormFloat64())
		}
		a := float32(rng.NormFloat64())
		withSIMD(t, func(simd bool) {
			got := append([]float32(nil), base...)
			axpy(got, x, a)
			for i := range got {
				if want := base[i] + a*x[i]; math.Float32bits(got[i]) != math.Float32bits(want) {
					t.Fatalf("axpy n=%d simd=%v [%d]", n, simd, i)
				}
			}
		})
	}
	const hd, stride = 128, 64
	kt := make([]float32, hd*stride)
	for i := range kt {
		kt[i] = float32(rng.NormFloat64())
	}
	q := make([]float32, hd)
	for i := range q {
		q[i] = float32(rng.NormFloat64())
	}
	for _, n := range []int{1, 8, 31, 32, 45, 64} {
		withSIMD(t, func(simd bool) {
			s := make([]float32, n)
			colDot(s, kt, q, hd, n, stride)
			for tt := 0; tt < n; tt++ {
				var want float32
				for d := 0; d < hd; d++ {
					want += q[d] * kt[d*stride+tt]
				}
				if math.Float32bits(s[tt]) != math.Float32bits(want) {
					t.Fatalf("colDot n=%d simd=%v t=%d: %g want %g", n, simd, tt, s[tt], want)
				}
			}
		})
	}
}

func TestQuantMatchesFormula(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	inf := float32(math.Inf(1))
	nan := float32(math.NaN())
	cases := [][]float32{
		{0, 0, 0},
		{1, -1, 0.5, -0.5, 0.25},
		{127.5, -128.5, 3, nan},
		{inf, 1, -2},
		{float32(math.Copysign(0, -1)), 1e-7, -1e-7},
	}
	for range 50 {
		v := make([]float32, 300)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.Intn(6)-3)))
		}
		cases = append(cases, v)
	}
	// Exact halves: v*s lands on k+0.5.
	half := make([]float32, 256)
	for i := range half {
		half[i] = float32(i-128) + 0.5
	}
	half = append(half, 127)
	cases = append(cases, half)
	for ci, v := range cases {
		q, xs := quant(v)
		mx := float32(1e-5)
		for _, x := range v {
			if a := float32(math.Abs(float64(x))); a > mx {
				mx = a
			}
		}
		s := 127 / mx
		if xs != 1/s {
			t.Fatalf("case %d scale %g want %g", ci, xs, 1/s)
		}
		for i, x := range v {
			want := int8(math.Max(-128, math.Min(127, math.Round(float64(x*s)))))
			if q[i] != want && !math.IsNaN(float64(x*s)) {
				t.Fatalf("case %d [%d] %g: %d want %d", ci, i, x, q[i], want)
			}
		}
	}
	if n := physicalCores(); n <= 0 {
		t.Logf("physical cores unknown")
	} else {
		t.Logf("physical cores %d, pool %d", n, defaultThreads())
	}
}

func TestU6RowsMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	for _, dp := range []int{64, 2560} {
		rows := 11
		lo := make([]byte, rows*dp/2)
		hi := make([]byte, rows*dp/4)
		codes := make([][]uint8, rows)
		for r := range codes {
			codes[r] = make([]uint8, dp)
			for c := range codes[r] {
				codes[r][c] = uint8(rng.Intn(64))
			}
			u6Pack(codes[r], lo[r*dp/2:(r+1)*dp/2], hi[r*dp/4:(r+1)*dp/4])
			for c := range codes[r] {
				if got := u6At(lo[r*dp/2:], hi[r*dp/4:], c); got != int32(codes[r][c]) {
					t.Fatalf("u6At(%d) = %d want %d", c, got, codes[r][c])
				}
			}
		}
		y := make([]int16, dp)
		for i := range y {
			y[i] = int16(rng.Intn(2*16383+1) - 16383)
		}
		withSIMD(t, func(simd bool) {
			got := make([]int32, rows)
			u6Rows(lo, hi, y, dp, rows, got)
			for r := range codes {
				var a int64
				for c, u := range codes[r] {
					a += int64(u) * int64(y[c])
				}
				if int64(got[r]) != a {
					t.Fatalf("dp=%d simd=%v row %d = %d want %d", dp, simd, r, got[r], a)
				}
			}
		})
	}
}

func TestAccV4MatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const vstride, wstride = 40, 70
	for _, n := range []int{1, 5, 64} {
		v := make([]float32, n*vstride)
		w := make([]float32, 4*wstride)
		base := make([]float32, 64)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		for i := range w {
			w[i] = float32(rng.Float64())
		}
		for i := range base {
			base[i] = float32(rng.NormFloat64())
		}
		want := append([]float32(nil), base...)
		for tt := 0; tt < n; tt++ {
			for k := 0; k < 4; k++ {
				for i := 0; i < 16; i++ {
					want[k*16+i] += w[k*wstride+tt] * v[tt*vstride+i]
				}
			}
		}
		withSIMD(t, func(simd bool) {
			got := append([]float32(nil), base...)
			accV4(got, v, vstride, w, wstride, n)
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("n=%d simd=%v [%d] %g want %g", n, simd, i, got[i], want[i])
				}
			}
		})
	}
}

// quantRef is quant as first written: math.Round and the clamp.
func quantRef(y []float32) ([]int8, float32) {
	mx := float32(1e-5)
	for _, v := range y {
		if a := float32(math.Abs(float64(v))); a > mx {
			mx = a
		}
	}
	s := 127 / mx
	q := make([]int8, len(y))
	for i, v := range y {
		f := math.Round(float64(v * s))
		q[i] = int8(int32(math.Max(-128, math.Min(127, f))))
	}
	return q, 1 / s
}

func TestQuantVectorMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	cases := [][]float32{}
	for _, n := range []int{1, 7, 8, 9, 31, 2560, 6912} {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.Intn(9)-4)))
		}
		cases = append(cases, v)
		// Ties: values whose product lands on k+0.5.
		w := make([]float32, n)
		for i := range w {
			w[i] = float32(rng.Intn(255)-127) + 0.5
		}
		w[0] = 127
		cases = append(cases, w)
	}
	odd := make([]float32, 40)
	for i := range odd {
		odd[i] = float32(rng.NormFloat64())
	}
	odd[3], odd[17] = nan, -0.0
	cases = append(cases, odd)
	oi := append([]float32(nil), odd...)
	oi[20] = -inf
	cases = append(cases, oi)
	cases = append(cases, make([]float32, 24)) // all zero: the 1e-5 floor
	tiny := make([]float32, 16)
	for i := range tiny {
		tiny[i] = float32(rng.NormFloat64()) * 1e-7
	}
	cases = append(cases, tiny)
	for ci, v := range cases {
		wq, ws := quantRef(v)
		withSIMD(t, func(simd bool) {
			q, s := quant(v)
			if math.Float32bits(s) != math.Float32bits(ws) {
				t.Fatalf("case %d simd=%v: scale %g want %g", ci, simd, s, ws)
			}
			for i := range q {
				if q[i] != wq[i] {
					t.Fatalf("case %d simd=%v: q[%d]=%d want %d (v=%g)", ci, simd, i, q[i], wq[i], v[i])
				}
			}
		})
	}
}

func TestExpSoftMatchesMathExp(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for _, n := range []int{1, 3, 4, 7, 64, 1001, 4096} {
		s := make([]float32, n)
		for i := range s {
			switch rng.Intn(8) {
			case 0:
				s[i] = -float32(rng.Float64() * 300) // through the -200 floor
			case 1:
				s[i] = -float32(88 + rng.Float64()*20) // float32 subnormal results
			case 2:
				s[i] = -float32(rng.Float64() * 1e-6)
			default:
				s[i] = float32(rng.NormFloat64() * 4)
			}
		}
		if n > 8 {
			s[1], s[2], s[5] = nan, -inf, -200
			s[6] = float32(math.Nextafter32(-200, 0))
		}
		mx := float32(-3.0e38)
		for _, v := range s {
			if v > mx {
				mx = v
			}
		}
		want := append([]float32(nil), s...)
		var wz float32
		for i := range want {
			e := float32(math.Exp(float64(want[i] - mx)))
			want[i] = e
			wz += e
		}
		withSIMD(t, func(simd bool) {
			got := append([]float32(nil), s...)
			z := expSoft(got, mx)
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("n=%d simd=%v [%d] x=%g: %g (%08x) want %g (%08x)", n, simd, i, s[i]-mx, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
				}
			}
			if math.Float32bits(z) != math.Float32bits(wz) {
				t.Fatalf("n=%d simd=%v z %g want %g", n, simd, z, wz)
			}
		})
	}
	// Dense sweep of the reduced range.
	s := make([]float32, 1<<20)
	for i := range s {
		s[i] = -float32(i) * (210.0 / float32(len(s)))
	}
	want := make([]float32, len(s))
	for i := range s {
		want[i] = float32(math.Exp(float64(s[i] - 0)))
	}
	got := append([]float32(nil), s...)
	expSoft(got, 0)
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("sweep [%d] x=%g: %08x want %08x", i, s[i], math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
	_ = inf
}

func TestTern2RowsMatchesTernRows(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	for _, k := range []int{5, 32, 70, 2560, 6912 + 17} {
		const rows = 7
		w := make([]byte, rows*k)
		rng.Read(w)
		q0 := make([]int8, k)
		q1 := make([]int8, k)
		for i := range q0 {
			q0[i] = int8(rng.Intn(256) - 128)
			q1[i] = int8(rng.Intn(256) - 128)
		}
		w0 := make([]int32, 4*rows)
		w1 := make([]int32, 4*rows)
		was := useAVX2
		setSIMD(false)
		ternRows(w, q0, k, rows, w0)
		ternRows(w, q1, k, rows, w1)
		setSIMD(was)
		withSIMD(t, func(simd bool) {
			g0 := make([]int32, 4*rows)
			g1 := make([]int32, 4*rows)
			for i := range g0 {
				g0[i], g1[i] = -1, -1
			}
			tern2Rows(w, q0, q1, k, rows, g0, g1)
			for i := range g0 {
				if g0[i] != w0[i] || g1[i] != w1[i] {
					t.Fatalf("k=%d simd=%v [%d]: %d %d want %d %d", k, simd, i, g0[i], g1[i], w0[i], w1[i])
				}
			}
		})
	}
}
