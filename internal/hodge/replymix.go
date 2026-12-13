package hodge

import (
	"gptrun/internal/hes"
	"gptrun/internal/rhfl"
)

// replyHold is one reply's calibrated mixture. passage is the owner payload
// as token ids. said is how far this reply has followed it. omega is the
// mixture weight. The checkpoint is not written.
type replyHold struct {
	passage []int
	said    []int
	omega   float64
}

// replyStream is the plug-in from the repeated-context fit (θ ≈ 0.57, ε ≈ 0.03).
// OmegaAt replaces Lambda with the field's own λ. A nil age prior is uniform
// and a nil kernel is the exact key, so a query that is not the owner's source
// gets weight 0 and the draw stays on the model.
var replyStream = hes.Stream{Theta: 0.57, Eps: 0.03}

// mixNext is the calibrated read on one draw. It returns lg unchanged unless
// omega is positive and said is a non-empty strict prefix of passage. The
// empty prefix is not mixed: the first token of a reply stays the model's, so
// an old passage cannot open the answer. A diverged reply stays on the model
// too. The returned slice is lg itself whenever the mixture is not applied.
func mixNext(lg []float32, passage, said []int, omega float64) []float32 {
	if omega <= 0 || len(said) == 0 || len(said) >= len(passage) {
		return lg
	}
	for i, id := range said {
		if passage[i] != id {
			return lg
		}
	}
	return rhfl.MixLogits(lg, passage[len(said)], omega)
}

// follow records id when it is the next passage token. Any other id drops the
// weight, and later draws in this reply stay on the model.
func (h *replyHold) follow(id int) {
	if h == nil || h.omega <= 0 || len(h.said) >= len(h.passage) {
		return
	}
	if h.passage[len(h.said)] != id {
		h.omega = 0
		return
	}
	h.said = append(h.said, id)
}

// pickOwner is the owner recall with the greatest positive weight. A recall
// that does not own its query vertex is not a candidate. Equal weights keep
// the earlier recall.
func pickOwner(got []hes.Recall, weight func(hes.Recall) (float64, bool)) (int, float64, bool) {
	best := -1
	bestW := 0.0
	for i, r := range got {
		if !r.Owner || r.Payload == "" || r.Query < 0 {
			continue
		}
		w, ok := weight(r)
		if !ok || w <= bestW {
			continue
		}
		best, bestW = i, w
	}
	return best, bestW, best >= 0
}

// armOwner points this reply at the owning passage when the caller has armed
// the mixture. It uses OmegaAt, so the recall order that packed the prompt
// stays as it was. No owner leaves a hold already chosen by an earlier read
// of this same turn in place.
func (m *Model) armOwner(h *hes.HES, got []hes.Recall) {
	if m == nil || !m.mixOn || h == nil {
		return
	}
	i, w, ok := pickOwner(got, func(r hes.Recall) (float64, bool) {
		_, ow, ok := h.OmegaAt(r.Query, replyStream)
		return ow, ok
	})
	if !ok {
		return
	}
	ids := m.pieces(got[i].Payload)
	if len(ids) < 2 {
		return
	}
	m.reply = &replyHold{passage: append([]int(nil), ids...), omega: w}
	logf("hes mix  omega %.3f  %d tokens  %q", w, len(ids), snippet(got[i].Payload))
}
