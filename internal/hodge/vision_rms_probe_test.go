package hodge

import (
	"math"
	"testing"

	"hodgemix/tower"
)

func TestProbeProjectorMatchesEmbeddingRMS(t *testing.T) {
	const path = `C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.ternary.safetensors`
	v, err := loadVision(path, 2560)
	if err != nil {
		t.Fatal(err)
	}
	X, err := tower.ProbeVision(8)
	if err != nil {
		t.Fatal(err)
	}
	var ss float64
	for i := 0; i < 8; i++ {
		f := make([]float32, v.df)
		for j := 0; j < v.df; j++ {
			f[j] = float32(X[i*v.df+j])
		}
		y, err := tower.Map(v.W, v.D, v.df, v.meanF, v.meanRow, f)
		if err != nil {
			t.Fatal(err)
		}
		ss += rowRMS(y)
	}
	got := ss / 8
	if math.Abs(got-v.rms) > 0.15 {
		t.Fatalf("probe map rms %.4g, stored embedding rms %.4g", got, v.rms)
	}
}

func TestScaleSampleHitsTheTarget(t *testing.T) {
	rows := [][]float32{{30, 0}, {0, 40}}
	scaleSample(rows, 0.5)
	var ss float64
	for _, row := range rows {
		for _, v := range row {
			ss += float64(v) * float64(v)
		}
	}
	got := math.Sqrt(ss / 4)
	if math.Abs(got-0.5) > 1e-5 {
		t.Fatalf("sample rms %.6g", got)
	}
	if rows[0][1] != 0 || rows[1][0] != 0 {
		t.Fatalf("zeros moved: %v %v", rows[0], rows[1])
	}
}

func rowRMS(row []float32) float64 {
	var ss float64
	for _, v := range row {
		ss += float64(v) * float64(v)
	}
	if len(row) == 0 {
		return 0
	}
	return math.Sqrt(ss / float64(len(row)))
}
