package hodge

import "testing"

func TestRewindDropsTheRefusal(t *testing.T) {
	d := &dialog{pos: 40, lg: []float32{1}}
	d.rewind(12)
	if d.pos != 12 || d.lg != nil {
		t.Fatalf("pos %d lg %v", d.pos, d.lg)
	}
	d.rewind(40)
	if d.pos != 12 {
		t.Fatal(d.pos)
	}
}
