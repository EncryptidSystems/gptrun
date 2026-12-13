package hodge

import (
	"math"
	"testing"
	"time"
)

func TestDeltaParBitsAndTime(t *testing.T) {
	const D, F, E, K = 2560, 6912, 128, 4
	f := synthChart(D, F, E, K, 160, 216, 216, 160, false, true, true)
	xs := [][]float32{
		patF(D, 0.03),
		make([]float32, D),
		patF(D, 1.5),
	}
	for n, x := range xs {
		seq := f.deltaSeq(x)
		par := f.deltaPar(x)
		for i := range seq {
			if math.Float32bits(seq[i]) != math.Float32bits(par[i]) {
				t.Fatalf("x%d z[%d] seq %x par %x", n, i, math.Float32bits(seq[i]), math.Float32bits(par[i]))
			}
		}
	}
	g := synthChart(D, F, E, K, 160, 216, 216, 160, true, true, true)
	x := xs[0]
	seq := g.deltaSeq(x)
	par := g.deltaPar(x)
	for i := range seq {
		if math.Float32bits(seq[i]) != math.Float32bits(par[i]) {
			t.Fatalf("gemma z[%d] seq %x par %x", i, math.Float32bits(seq[i]), math.Float32bits(par[i]))
		}
	}
	if testing.Short() {
		return
	}
	const reps = 12
	f.deltaSeq(x)
	f.deltaPar(x)
	t0 := time.Now()
	for i := 0; i < reps; i++ {
		_ = f.deltaSeq(x)
	}
	seqT := time.Since(t0) / reps
	t1 := time.Now()
	for i := 0; i < reps; i++ {
		_ = f.deltaPar(x)
	}
	parT := time.Since(t1) / reps
	t.Logf("delta seq %s par %s", seqT, parT)
	if parT*10 >= seqT*9 {
		t.Fatalf("parallel %s is not faster than sequential %s", parT, seqT)
	}
}
