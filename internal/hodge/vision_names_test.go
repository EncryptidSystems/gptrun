package hodge

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestVisionTensorNames(t *testing.T) {
	f, err := os.Open(`C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.ternary.safetensors`)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var nb [8]byte
	if _, err := f.Read(nb[:]); err != nil {
		t.Fatal(err)
	}
	n := binary.LittleEndian.Uint64(nb[:])
	hj := make([]byte, n)
	if _, err := f.Read(hj); err != nil {
		t.Fatal(err)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(hj, &hdr); err != nil {
		t.Fatal(err)
	}
	for name := range hdr {
		l := strings.ToLower(name)
		if strings.Contains(l, "vision") || strings.Contains(l, "image") || strings.Contains(l, "audio") || strings.Contains(l, "embed") {
			t.Log(name)
		}
	}
}
