package wb

import (
	"strings"
	"testing"
)

func TestRepeatedCyclePrefersTheNextCharacter(t *testing.T) {
	m := Train(strings.Repeat("abc", 40), 2)
	bits := m.Bits("ab")
	c, ok := m.Index('c')
	if !ok {
		t.Fatal("no c")
	}
	for i, b := range bits {
		if i != c && b <= bits[c] {
			t.Fatalf("char %q bits %g, c %g", m.Char(i), b, bits[c])
		}
	}
	if bits[c] > 0.05 {
		t.Fatalf("c costs %g bits after a long cycle", bits[c])
	}
}

func TestEmptyContextStaysFinite(t *testing.T) {
	m := Train("ab", 1)
	bits := m.Bits("")
	for _, b := range bits {
		if b < 0 || b > 8 {
			t.Fatalf("bits %g", b)
		}
	}
}
