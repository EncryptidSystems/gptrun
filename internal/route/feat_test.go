package route

import "testing"

func TestHashUsesTheExperimentBasis(t *testing.T) {
	if Hash("") != 1469598103934665603 {
		t.Fatalf("basis %d", Hash(""))
	}
	x := uint64(1469598103934665603)
	x ^= uint64('a')
	x *= 1099511628211
	if Hash("a") != x {
		t.Fatalf("Hash(a) %d", Hash("a"))
	}
}
