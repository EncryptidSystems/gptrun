package hodge

import (
	"encoding/binary"
	"math"
	"testing"

	"hodgemix/hptn"
)

func putBF16(b []byte, v float32) {
	binary.LittleEndian.PutUint16(b, uint16(math.Float32bits(v)>>16))
}

func TestEntryKeepsAOneRowTable(t *testing.T) {
	m := &Model{D: 2, Vocab: 1, embed: make([]byte, 4)}
	putBF16(m.embed[0:], 1)
	putBF16(m.embed[2:], 0)
	got, err := m.entryRows([]int{0})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := m.embRows([]int{0})
	if err != nil {
		t.Fatal(err)
	}
	if got[0][0] != raw[0][0] || got[0][1] != raw[0][1] {
		t.Fatalf("one-row entry %v, table %v", got[0], raw[0])
	}
	if got[0][0] == 0 && got[0][1] == 0 {
		t.Fatal("one-row entry is the zero code")
	}
}

func TestEntryKeepsTheStoredRow(t *testing.T) {
	m := &Model{D: 2, Vocab: 2, embed: make([]byte, 8)}
	putBF16(m.embed[0:], 1)
	putBF16(m.embed[2:], 0)
	putBF16(m.embed[4:], 0)
	putBF16(m.embed[6:], 1)
	raw, err := m.embRows([]int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	mu, s, ok, err := hptn.Calibrate([][]float32{raw[0], raw[1]})
	if err != nil || !ok {
		t.Fatalf("calibrate ok %v %v", ok, err)
	}
	coded, err := hptn.ApplyRow(raw[0], mu, s)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.entryRows([]int{0})
	if err != nil {
		t.Fatal(err)
	}
	var differed bool
	for j := range raw[0] {
		if math.Abs(float64(got[0][j]-raw[0][j])) > 1e-5 {
			t.Fatalf("entry %v, stored %v", got[0], raw[0])
		}
		if math.Abs(float64(coded[j]-raw[0][j])) > 1e-5 {
			differed = true
		}
	}
	if !differed {
		t.Fatal("fixture pole code matches the stored row, so this test would not catch it")
	}
	m.slots = map[int]slotRow{9: {x: []float32{4, 1}}}
	slot, err := m.entryRows([]int{9})
	if err != nil {
		t.Fatal(err)
	}
	if slot[0][0] != 4 || slot[0][1] != 1 {
		t.Fatalf("slot %v", slot[0])
	}
}
