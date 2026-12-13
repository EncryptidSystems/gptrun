package hodge

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"gptrun/internal/namk"
	"gptrun/internal/rt"
)

// Armed knowledge is the adapter for the question now being answered.
// An empty fact leaves every submit exactly as it was.
var (
	knowMu sync.Mutex
	know   namk.Fact
)

// ArmKnowledge replaces the adapter. An empty fact clears it.
// The base weights are not touched.
func ArmKnowledge(f namk.Fact) {
	knowMu.Lock()
	know = f
	knowMu.Unlock()
	if len(f.Sites) > 0 {
		logf("namk %d sites  bound %d  %s", len(f.Sites), f.Bound, f.ID)
	}
}

func knowledgeNow() namk.Fact {
	knowMu.Lock()
	defer knowMu.Unlock()
	return know
}

// runPre runs ops. When this layer is addressed, the key and value projections
// are edited after they are written and before rope copies them into the cache.
// A layer that is not addressed is one submit, the same one the caller built.
func (m *Model) runPre(fact namk.Fact, writes []rt.Write, ops []rt.Op, layer int, gets []rt.Get) ([]byte, error) {
	g := m.gpu
	if len(fact.Sites) == 0 || g.kf == 0 || !fact.Uses(layer, m.L) {
		return g.dev.Run2(writes, ops, gets, true)
	}
	cut := -1
	for i, op := range ops {
		if op.Pipe == g.ropeP && (op.Tag == rt.OpDispatch || op.Tag == 0) {
			cut = i
			break
		}
	}
	if cut < 0 {
		return g.dev.Run2(writes, ops, gets, true)
	}
	n := m.KV * m.HD * 4
	raw, err := g.dev.Run2(writes, ops[:cut], []rt.Get{{Buf: g.kf, N: n}, {Buf: g.vf, N: n}}, true)
	if err != nil {
		return nil, err
	}
	if err := m.patchKV(layer, fact, raw); err != nil {
		return nil, err
	}
	return g.dev.Run2(nil, ops[cut:], gets, true)
}

func (m *Model) patchKV(layer int, fact namk.Fact, raw []byte) error {
	n := m.KV * m.HD
	if n == 0 || len(raw) < n*8 {
		return fmt.Errorf("namk: k/v is %d bytes", len(raw))
	}
	k := decodeF32(nil, raw[:n*4], n)
	v := decodeF32(nil, raw[n*4:n*8], n)
	if !namk.Inject(k, v, fact, layer, m.L) {
		return nil
	}
	if err := m.gpu.dev.Write("kf", 0, f32b(k)); err != nil {
		return err
	}
	return m.gpu.dev.Write("vf", 0, f32b(v))
}

// stepArmed is the dense token path with the adapter applied between the
// key/value projection and rope. It runs only while a fact is armed, so the
// fused submit in stepN stays the unarmed path.
func (m *Model) stepArmed(d *dialog, ids []int, req *headReq) error {
	g := m.gpu
	if len(g.spans) != m.L {
		return fmt.Errorf("namk: layer map is %d, model is %d", len(g.spans), m.L)
	}
	fact := knowledgeNow()
	pos0 := d.pos
	seen := imageOcc(d.ids[:d.pos], nil, m.imgID, 0)
	rows, err := m.entryRowsFrom(ids, seen)
	if err != nil {
		return err
	}
	rec := make([]byte, g.stride)
	g.ran(d, ids)
	for t := range ids {
		if interrupted.Load() {
			return ErrInterrupted
		}
		clear(rec)
		binary.LittleEndian.PutUint32(rec[0:], uint32(pos0+t))
		if sl, ok := m.visionAt(ids[t], seen+imageOcc(nil, ids, m.imgID, t)); ok {
			binary.LittleEndian.PutUint32(rec[8:], math.Float32bits(sl.phi))
		}
		writes := []rt.Write{{Buf: g.stepID, Data: rec}}
		for li, sp := range g.spans {
			ops := make([]rt.Op, 0, 1+sp.end-sp.start)
			if li == 0 {
				writes = append(writes, entryWrite(g.xBuf, rows[t]))
			}
			ops = append(ops, g.tok[sp.start:sp.end]...)
			last := req != nil && t == len(ids)-1 && li == len(g.spans)-1
			if _, err := m.runPre(fact, writes, ops, li, nil); err != nil {
				return err
			}
			writes = nil
			if last {
				return m.runHead(d, nil, nil, req)
			}
		}
	}
	return nil
}
