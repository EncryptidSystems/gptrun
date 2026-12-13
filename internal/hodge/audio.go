package hodge

// Audio. Mono PCM goes through the checkpoint's audio tower and
// bnzmix.embed_audio, the same map an image uses. Tokens start one
// vision range past the text embedding.

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"

	"hodgemix/tower"
)

// audioSlots encodes a wav into reserved token ids after the vision range.
func (m *Model) audioSlots(path string) ([]int, error) {
	pcm, rate, err := wavPCM(path)
	if err != nil {
		return nil, err
	}
	if rate != tower.SampleRate {
		pcm = resample(pcm, rate, tower.SampleRate)
	}
	tab, err := loadAudio(m.path, m.D)
	if err != nil {
		return nil, err
	}
	feats, phi, err := tower.Audio(pcm)
	if err != nil {
		return nil, err
	}
	rows, err := projectRows(tab, feats, phi)
	if err != nil {
		return nil, err
	}
	ids, err := m.installRows(rows, m.Vocab+tower.VisSlots, 0)
	if err != nil {
		return nil, err
	}
	logf("audio %s  %d Hz  %d samples  %d tokens  %s", path, tower.SampleRate, len(pcm), len(ids), tower.AudEmbed)
	return ids, nil
}

// wavPCM reads a PCM or float wav as mono samples and the file's rate.
func wavPCM(path string) ([]float32, int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	return parseWAV(b)
}

func parseWAV(b []byte) ([]float32, int, error) {
	if len(b) < 12 || string(b[0:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, 0, fmt.Errorf("not a wav file")
	}
	var format, channels, bits uint16
	var rate int
	var data []byte
	off := 12
	for off+8 <= len(b) {
		id := string(b[off : off+4])
		n := int(binary.LittleEndian.Uint32(b[off+4 : off+8]))
		off += 8
		if n < 0 || off+n > len(b) {
			return nil, 0, fmt.Errorf("wav chunk %s overruns the file", id)
		}
		chunk := b[off : off+n]
		off += n
		if n%2 == 1 && off < len(b) {
			off++
		}
		switch id {
		case "fmt ":
			if len(chunk) < 16 {
				return nil, 0, fmt.Errorf("wav fmt is short")
			}
			format = binary.LittleEndian.Uint16(chunk[0:2])
			channels = binary.LittleEndian.Uint16(chunk[2:4])
			rate = int(binary.LittleEndian.Uint32(chunk[4:8]))
			bits = binary.LittleEndian.Uint16(chunk[14:16])
		case "data":
			data = chunk
		}
	}
	if data == nil || channels < 1 || rate <= 0 {
		return nil, 0, fmt.Errorf("wav has no pcm")
	}
	if format != 1 && format != 3 {
		return nil, 0, fmt.Errorf("wav format %d is not pcm or float", format)
	}
	bps := int(bits) / 8
	if bps < 1 || bps > 4 {
		return nil, 0, fmt.Errorf("wav sample width %d", bits)
	}
	frame := bps * int(channels)
	if frame == 0 || len(data) < frame {
		return nil, 0, fmt.Errorf("wav data is short")
	}
	n := len(data) / frame
	pcm := make([]float32, n)
	for i := 0; i < n; i++ {
		var s float64
		for c := 0; c < int(channels); c++ {
			p := data[i*frame+c*bps : i*frame+(c+1)*bps]
			s += wavSample(format, bits, p)
		}
		pcm[i] = float32(s / float64(channels))
	}
	return pcm, rate, nil
}

func wavSample(format, bits uint16, p []byte) float64 {
	if format == 3 && bits == 32 && len(p) >= 4 {
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(p)))
	}
	switch bits {
	case 8:
		return float64(int(p[0])-128) / 128
	case 16:
		v := int16(binary.LittleEndian.Uint16(p))
		return float64(v) / 32768
	case 24:
		u := uint32(p[0]) | uint32(p[1])<<8 | uint32(p[2])<<16
		if u&0x800000 != 0 {
			u |= 0xFF000000
		}
		return float64(int32(u)) / 8388608
	case 32:
		return float64(int32(binary.LittleEndian.Uint32(p))) / 2147483648
	default:
		return 0
	}
}

func resample(x []float32, from, to int) []float32 {
	if from == to || len(x) == 0 {
		return x
	}
	n := int(float64(len(x)) * float64(to) / float64(from))
	if n < 1 {
		n = 1
	}
	out := make([]float32, n)
	for i := range out {
		src := float64(i) * float64(from) / float64(to)
		j := int(src)
		if j >= len(x)-1 {
			out[i] = x[len(x)-1]
			continue
		}
		t := float32(src - float64(j))
		out[i] = x[j]*(1-t) + x[j+1]*t
	}
	return out
}
