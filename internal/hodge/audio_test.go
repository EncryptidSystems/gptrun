package hodge

import (
	"encoding/binary"
	"math"
	"testing"

	"hodgemix/tower"
)

func TestWAVRoundTripTone(t *testing.T) {
	pcm := func(hz float64) []byte {
		const n = 3200
		payload := make([]byte, n*2)
		for i := 0; i < n; i++ {
			v := int16(16000 * math.Sin(2*math.Pi*hz*float64(i)/tower.SampleRate))
			binary.LittleEndian.PutUint16(payload[2*i:], uint16(v))
		}
		// RIFF header + fmt + data
		fmtc := make([]byte, 16)
		binary.LittleEndian.PutUint16(fmtc[0:], 1)
		binary.LittleEndian.PutUint16(fmtc[2:], 1)
		binary.LittleEndian.PutUint32(fmtc[4:], tower.SampleRate)
		binary.LittleEndian.PutUint32(fmtc[8:], tower.SampleRate*2)
		binary.LittleEndian.PutUint16(fmtc[12:], 2)
		binary.LittleEndian.PutUint16(fmtc[14:], 16)
		body := append([]byte("fmt "), 0, 0, 0, 0)
		binary.LittleEndian.PutUint32(body[4:], 16)
		body = append(body, fmtc...)
		data := append([]byte("data"), 0, 0, 0, 0)
		binary.LittleEndian.PutUint32(data[4:], uint32(len(payload)))
		data = append(data, payload...)
		chunk := append(body, data...)
		h := make([]byte, 12)
		copy(h, "RIFF")
		binary.LittleEndian.PutUint32(h[4:], uint32(4+len(chunk)))
		copy(h[8:], "WAVE")
		return append(h, chunk...)
	}
	a, rate, err := parseWAV(pcm(440))
	if err != nil {
		t.Fatal(err)
	}
	if rate != tower.SampleRate || len(a) != 3200 {
		t.Fatalf("rate %d n %d", rate, len(a))
	}
	fa, pa, err := tower.Audio(a)
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := parseWAV(pcm(880))
	if err != nil {
		t.Fatal(err)
	}
	fb, pb, err := tower.Audio(b)
	if err != nil {
		t.Fatal(err)
	}
	if len(fa) == 0 || len(fa[0]) != tower.AudFeat || len(fb) != len(fa) {
		t.Fatalf("tokens %d %d", len(fa), len(fb))
	}
	var diff float64
	for i := range fa[0] {
		d := float64(fa[0][i] - fb[0][i])
		diff += d * d
	}
	if diff == 0 {
		t.Fatal("440 Hz and 880 Hz encoded to the same token")
	}
	if pa[0] == pb[0] {
		t.Fatalf("decoded phases are both %g", pa[0])
	}
	// The readout of the first band decodes back inside the seed disc.
	R := complex(float64(fa[0][0]), float64(fa[0][1]))
	if u, ok := tower.Disc(R); ok && real(u)*real(u)+imag(u)*imag(u) >= 1 {
		t.Fatalf("decoded band left the disc: %v", u)
	}
}
