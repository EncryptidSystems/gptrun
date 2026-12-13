package hodge

import (
	"math"
	"os"
	"testing"

	"gptrun/internal/rt"
)

// TestHeadNormGPU checks the Dawn per-head norm against headNorm. It does not
// load a Hodge checkpoint. Two heads and two tokens: a whole-vector norm, or a
// shader that ignores the token, fails this.
func TestHeadNormGPU(t *testing.T) {
	if _, err := os.Stat(rt.Exe()); err != nil {
		t.Skip(err)
	}
	src, err := ownKernel("headnorm.wgsl")
	if err != nil {
		t.Fatal(err)
	}
	dev, err := rt.Open()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	if err := dev.Shader("headnorm.wgsl", src); err != nil {
		t.Fatal(err)
	}

	const hd, heads, tokens = 128, 2, 2
	const eps = 1e-5
	w := make([]float32, hd)
	for i := range w {
		w[i] = 0.25 + float32(i%7)*0.1
	}
	x := make([]float32, tokens*heads*hd)
	for i := range x {
		x[i] = float32(int(i%11)-5) * 0.3
	}
	// One head is zero so the empty sum is just eps.
	for i := 0; i < hd; i++ {
		x[hd+i] = 0
	}

	check := func(gemma bool, tag string) {
		t.Helper()
		gem := "0"
		if gemma {
			gem = "1"
		}
		pipe, err := dev.Pipe("hn-"+tag, "headnorm.wgsl", "main",
			"HD=128 HEADS=2 EPS=1e-5 GEMMA="+gem, []byte{rt.KindRW, rt.KindRO})
		if err != nil {
			t.Fatal(err)
		}
		xb := f32bytes(x)
		id, err := dev.Buf("hnx-"+tag, xb, len(xb))
		if err != nil {
			t.Fatal(err)
		}
		wb := f32bytes(w)
		if _, err := dev.Buf("hnw-"+tag, wb, len(wb)); err != nil {
			t.Fatal(err)
		}
		grp, err := dev.Group("hn-"+tag, "hn-"+tag, []rt.Bind{{Buf: "hnx-" + tag}, {Buf: "hnw-" + tag}})
		if err != nil {
			t.Fatal(err)
		}
		out, err := dev.Run([]rt.Op{{
			Tag: rt.OpDispatch, Pipe: pipe, Group: grp, X: heads, Y: tokens, Z: 1,
		}}, []rt.Get{{Buf: id, N: len(xb)}})
		if err != nil {
			t.Fatal(err)
		}
		got := f32s(out)
		want := append([]float32(nil), x...)
		for tok := 0; tok < tokens; tok++ {
			off := tok * heads * hd
			headNorm(want[off:off+heads*hd], w, hd, eps, gemma)
		}
		for i := range want {
			if d := math.Abs(float64(got[i] - want[i])); d > 1e-4 {
				t.Fatalf("%s [%d] got %g want %g", tag, i, got[i], want[i])
			}
		}
	}
	check(false, "w")
	check(true, "gemma")
}
