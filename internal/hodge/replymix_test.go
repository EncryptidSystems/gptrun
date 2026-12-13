package hodge

import (
	"math"
	"testing"

	"gptrun/internal/hes"
)

func sameSlice(a, b []float32) bool {
	return len(a) > 0 && len(b) > 0 && &a[0] == &b[0]
}

func TestMixNextLeavesTheModel(t *testing.T) {
	lg := []float32{1, 2, 3, 4}
	passage := []int{1, 2, 3}
	for _, tc := range []struct {
		name string
		said []int
		w    float64
	}{
		{"zero weight", []int{1}, 0},
		{"negative weight", []int{1}, -0.2},
		{"empty reply", nil, 0.5},
		{"diverged", []int{9}, 0.5},
		{"finished passage", []int{1, 2, 3}, 0.5},
	} {
		got := mixNext(lg, passage, tc.said, tc.w)
		if !sameSlice(got, lg) {
			t.Fatalf("%s: logits were replaced", tc.name)
		}
		for i, v := range lg {
			if got[i] != v {
				t.Fatalf("%s: logit %d changed", tc.name, i)
			}
		}
	}
}

func TestMixNextRaisesTheNextPassageToken(t *testing.T) {
	lg := []float32{0, 0, 0}
	out := mixNext(lg, []int{1, 2}, []int{1}, 0.5)
	if sameSlice(out, lg) {
		t.Fatal("an aligned prefix left the logits untouched")
	}
	if out[2] <= out[0] || out[2] <= out[1] {
		t.Fatalf("next passage token logit %g, others %g %g", out[2], out[0], out[1])
	}
	for i, v := range lg {
		if v != 0 {
			t.Fatalf("source logit %d changed to %g", i, v)
		}
	}
}

func TestMixNextLiftsAScreenedPayload(t *testing.T) {
	inf := float32(math.Inf(-1))
	lg := []float32{inf, 3, inf}
	out := mixNext(lg, []int{7, 0}, []int{7}, 0.8)
	if math.IsInf(float64(out[0]), -1) {
		t.Fatal("the passage token stayed below the sampler cut")
	}
	if out[0] <= out[1] || out[0] <= out[2] {
		t.Fatalf("passage token %g did not lead the draw (%g %g)", out[0], out[1], out[2])
	}
}

func TestFollowStopsAfterAMiss(t *testing.T) {
	h := &replyHold{passage: []int{4, 5, 6}, omega: 0.4}
	h.follow(4)
	if h.omega == 0 || len(h.said) != 1 || h.said[0] != 4 {
		t.Fatalf("match: omega %g said %v", h.omega, h.said)
	}
	lg := []float32{0, 0, 0, 0, 0, 0, 0}
	mixed := mixNext(lg, h.passage, h.said, h.omega)
	if mixed[5] <= mixed[0] {
		t.Fatalf("continuation logit %g, model %g", mixed[5], mixed[0])
	}
	h.follow(0)
	if h.omega != 0 {
		t.Fatalf("a miss kept weight %g", h.omega)
	}
	if got := mixNext(lg, h.passage, h.said, h.omega); !sameSlice(got, lg) {
		t.Fatal("a diverged reply was still mixed")
	}
}

func TestPickOwnerUsesTheHeavierOwner(t *testing.T) {
	got := []hes.Recall{
		{Payload: "no", Query: 1},
		{Owner: true, Payload: "low", Query: 2},
		{Owner: true, Payload: "high", Query: 3},
		{Owner: true, Payload: "", Query: 4},
	}
	i, w, ok := pickOwner(got, func(r hes.Recall) (float64, bool) {
		switch r.Payload {
		case "low":
			return 0.2, true
		case "high":
			return 0.8, true
		default:
			return 1, false
		}
	})
	if !ok || got[i].Payload != "high" || w != 0.8 {
		t.Fatalf("picked %v %g %v", i, w, ok)
	}
	if _, _, ok := pickOwner(got, func(hes.Recall) (float64, bool) { return 0, true }); ok {
		t.Fatal("a zero weight armed a mixture")
	}
}

func TestReplyStreamTrustsTheSource(t *testing.T) {
	h, err := hes.NewHES(hes.Options{Dims: []int{8, 8}, Weight: 30, Jitter: 0.2, Seed: 9, Lambda: 70, Salience: -1, Classes: 1, RotN: 1})
	if err != nil {
		t.Fatal(err)
	}
	info, err := h.Write(hes.Item{IDs: []int{7, 8, 9}, Text: "the ferry leaves at dawn"})
	if err != nil {
		t.Fatal(err)
	}
	_, w, ok := h.OmegaAt(info.Vertex, replyStream)
	if !ok || w <= 0 {
		t.Fatalf("source weight %g ok %v", w, ok)
	}
}
