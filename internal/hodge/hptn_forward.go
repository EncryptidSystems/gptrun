package hodge

import (
	"encoding/binary"
	"fmt"
	"math"

	"gptrun/internal/rt"
)

func (m *Model) embedGain() float32 {
	if !m.embedScale || m.D < 1 {
		return 1
	}
	return float32(math.Sqrt(float64(m.D)))
}

func scaleRow(row []float32, sc float32) []float32 {
	if sc == 1 {
		return append([]float32(nil), row...)
	}
	o := make([]float32, len(row))
	for i, v := range row {
		o[i] = v * sc
	}
	return o
}

// entryRows is the layer-0 vector of each id. Text is the stored embedding,
// with Gemma's sqrt(D) gain when that model asks for it. The pole code is not
// applied: the layers were mixed on these rows. An installed tower slot is
// copied as its own cell.
func (m *Model) entryRows(ids []int) ([][]float32, error) {
	return m.entryRowsFrom(ids, 0)
}

// entryRowsFrom is entryRows. seen is how many times the image placeholder
// already appeared before ids.
func (m *Model) entryRowsFrom(ids []int, seen int) ([][]float32, error) {
	var text []int
	hit := make([]slotRow, len(ids))
	use := make([]bool, len(ids))
	for i, id := range ids {
		sl, ok := m.visionAt(id, seen+imageOcc(nil, ids, m.imgID, i))
		if ok {
			hit[i] = sl
			use[i] = true
			continue
		}
		if id < 0 || id >= m.Vocab {
			return nil, fmt.Errorf("token %d is outside the embedding", id)
		}
		text = append(text, id)
	}
	raw, err := m.embRows(text)
	if err != nil {
		return nil, err
	}
	sc := m.embedGain()
	out := make([][]float32, len(ids))
	for i, id := range ids {
		if use[i] {
			out[i] = hit[i].x
			continue
		}
		out[i] = scaleRow(raw[id], sc)
	}
	return out, nil
}

func packRows(rows [][]float32) []byte {
	if len(rows) == 0 {
		return nil
	}
	d := len(rows[0])
	b := make([]byte, len(rows)*d*4)
	for i, row := range rows {
		for j, v := range row {
			binary.LittleEndian.PutUint32(b[(i*d+j)*4:], math.Float32bits(v))
		}
	}
	return b
}

func entryWrite(buf uint32, row []float32) rt.Write {
	return rt.Write{Buf: buf, Data: packRows([][]float32{row})}
}
