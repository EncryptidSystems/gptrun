package hodge

import "testing"

func TestPackedLinTernary(t *testing.T) {
	// N=4, K=4, one packed row. Byte bits 0-1, 2-3, 4-5, 6-7 are output rows
	// 0, 1, 2, 3. Code 1 is weight 0. Code 2 is weight +1.
	zero := []byte{0x55, 0x55, 0x55, 0x55}
	q := []int8{1, 2, 3, 4}
	y := packedLin(lin{n: 4, k: 4, w: zero, s: 2}, q, 0.5)
	for i, v := range y {
		if v != 0 {
			t.Fatalf("zero row %d = %g", i, v)
		}
	}
	plus := []byte{0x56, 0x56, 0x56, 0x56}
	y = packedLin(lin{n: 4, k: 4, w: plus, s: 2}, q, 0.5)
	if y[0] != 10 || y[1] != 0 || y[2] != 0 || y[3] != 0 {
		t.Fatalf("plus %v", y)
	}
	// A second limb with center 0 and scale 1 adds code 1 on every row.
	// 0x55 is code 1 in each pair of bits, so each row gains sum(q)*xs*1 = 5.
	y = packedLin(lin{n: 4, k: 4, w: plus, s: 2, limbs: []limb{{w: zero, s: 1, center: 0}}}, q, 0.5)
	if y[0] != 15 || y[1] != 5 || y[2] != 5 || y[3] != 5 {
		t.Fatalf("limb %v", y)
	}
}

func TestNormQuantSkipsOnes(t *testing.T) {
	v := []float32{3, -4}
	y, q, xs := normQuant(v, []float32{1, 1}, 1e-5, false)
	if y[0] != 3 || y[1] != -4 {
		t.Fatalf("unit gain changed the vector: %v", y)
	}
	if xs <= 0 || q[0] == 0 && q[1] == 0 {
		t.Fatalf("quant %v scale %g", q, xs)
	}
}
