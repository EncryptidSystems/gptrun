package hodge

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"

	"gptrun/internal/catalog"
)

// TestHostBench times the host token step on a real checkpoint and records or
// checks what it produced.
//
//	MODELRUN_HOSTBENCH=model.yaml          the checkpoint
//	MODELRUN_HOSTBENCH_N=32                decode steps
//	MODELRUN_HOSTBENCH_REF=ref.json        compare against (or, with _WRITE=1, record) ids and logits
//	MODELRUN_HOSTBENCH_TEMP=0.6            sample at this temperature (default greedy)
//	MODELRUN_HOSTBENCH_LONG=1500           put a document of about this many words before the question
//	MODELRUN_HOSTBENCH_EXACT=1             the full head every token
func TestHostBench(t *testing.T) {
	cfg := os.Getenv("MODELRUN_HOSTBENCH")
	if cfg == "" {
		t.Skip("MODELRUN_HOSTBENCH is not set")
	}
	n := 32
	if s := os.Getenv("MODELRUN_HOSTBENCH_N"); s != "" {
		json.Unmarshal([]byte(s), &n)
	}
	meta, err := catalog.Load(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	m, err := open(meta)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("open %s  linears %d MB a token", time.Since(t0).Round(time.Millisecond), m.host.linBytes>>20)
	d := &dialog{}
	user := "Explain how a rainbow forms."
	if v := os.Getenv("MODELRUN_HOSTBENCH_LONG"); v != "" {
		// A long document before the question: prefill and long-context decode.
		var words int
		json.Unmarshal([]byte(v), &words)
		var b []byte
		for len(b) < words*6 {
			b = append(b, "Light from the sun is white, a mixture of every visible color. When it enters a raindrop it slows and bends, and each color bends by a slightly different amount. "...)
		}
		user = string(b) + "\n\nNow, explain how a rainbow forms."
	}
	ids := turnIDs(m.tok, m.kind, m.bos, "You are a helpful assistant.", user, true)
	t0 = time.Now()
	hostTiming = true
	hostProf = hostProfile{}
	if err := m.prefill(d, ids); err != nil {
		t.Fatal(err)
	}
	pre := time.Since(t0)
	t.Logf("prefill %d tokens  %s  %.1f tok/s", len(ids), pre.Round(time.Millisecond), float64(len(ids))/pre.Seconds())
	{
		ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }
		p := hostProf
		t.Logf("prefill total: lin %.0f  attn %.0f  norms %.0f  rope/store %.0f  add %.0f  act %.0f  head %.0f ms", ms(p.lin), ms(p.attn), ms(p.n1+p.n2+p.n3+p.n4), ms(p.rope), ms(p.add), ms(p.act), ms(p.head))
		t.Logf("prefill attention: scores %.0f  softmax %.0f  values %.0f ms", ms(p.a1), ms(p.a2), ms(p.a3))
	}
	hostTiming = false

	type rec struct {
		IDs    []int     `json:"ids"`
		Hashes []uint64  `json:"hashes"`
		First  []float32 `json:"first,omitempty"`
	}
	var got rec
	keep := func(id int) bool { return m.stop[id] || m.tok.IsSpecial(id) }
	ends := m.stopIDs()
	var recent []int
	exact := os.Getenv("MODELRUN_HOSTBENCH_EXACT") == "1"
	temp := 0.0
	if v := os.Getenv("MODELRUN_HOSTBENCH_TEMP"); v != "" {
		json.Unmarshal([]byte(v), &temp)
	}
	var rng *rand.Rand
	if temp > 0 {
		rng = rand.New(rand.NewSource(1))
	}
	var headT, stepT time.Duration
	hostTiming = true
	defer func() { hostTiming = false }()
	hostProf = hostProfile{}
	t0 = time.Now()
	for i := 0; i < n; i++ {
		th := time.Now()
		if err := m.head(d, &headReq{temp: temp, recent: recent, keep: keep, exact: exact}); err != nil {
			t.Fatal(err)
		}
		headT += time.Since(th)
		lg := append([]float32(nil), d.lg...)
		if i == 0 {
			got.First = lg
		}
		got.Hashes = append(got.Hashes, hashLogits(lg))
		id := draw(lg, recent, temp, m.topP, keep, ends, rng)
		got.IDs = append(got.IDs, id)
		recent = remember(recent, id, repeatLast)
		ts := time.Now()
		if err := m.step(d, []int{id}, nil); err != nil {
			t.Fatal(err)
		}
		stepT += time.Since(ts)
	}
	el := time.Since(t0)
	t.Logf("decode %d tokens  %s  %.2f tok/s  (layers %.1f ms/tok, head %.1f ms/tok)", n, el.Round(time.Millisecond),
		float64(n)/el.Seconds(), ms(stepT)/float64(n), ms(headT)/float64(n))
	t.Logf("text %q", m.show(got.IDs))
	f := func(d time.Duration) float64 { return ms(d) / float64(n) }
	t.Logf("per decode token: lin %.1f  attn %.1f  moe %.1f  norm %.1f  rope/store %.1f  add %.1f  act %.1f ms",
		f(hostProf.lin), f(hostProf.attn), f(hostProf.moe), f(hostProf.n1+hostProf.n2+hostProf.n3+hostProf.n4), f(hostProf.rope), f(hostProf.add), f(hostProf.act))
	t.Logf("norms: attnN %.2f  attnS %.2f  ffnN %.2f  ffnS %.2f ms", f(hostProf.n1), f(hostProf.n2), f(hostProf.n3), f(hostProf.n4))
	t.Logf("head: screen %.1f  keep/reset %.1f  rescore %.1f ms", f(hostProf.scr), f(hostProf.keep), f(hostProf.resc))

	ref := os.Getenv("MODELRUN_HOSTBENCH_REF")
	if ref == "" {
		return
	}
	if os.Getenv("MODELRUN_HOSTBENCH_WRITE") == "1" {
		b, _ := json.Marshal(got)
		if err := os.WriteFile(ref, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	b, err := os.ReadFile(ref)
	if err != nil {
		t.Fatal(err)
	}
	var want rec
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	same := 0
	for i := 0; i < min(len(want.IDs), len(got.IDs)); i++ {
		if want.IDs[i] != got.IDs[i] {
			break
		}
		same++
	}
	bits := 0
	for i := 0; i < min(len(want.Hashes), len(got.Hashes)); i++ {
		if want.Hashes[i] == got.Hashes[i] {
			bits++
		}
	}
	// The first step's logits: largest difference on the rows both computed.
	var worst, scale float64
	for i := range want.First {
		a, b := float64(want.First[i]), float64(got.First[i])
		if math.IsInf(a, 0) || math.IsInf(b, 0) {
			continue
		}
		worst = math.Max(worst, math.Abs(a-b))
		scale = math.Max(scale, math.Abs(a))
	}
	t.Logf("vs ref: %d/%d ids agree in a row, %d/%d logit hashes equal, first-step max |diff| %.3g (max |logit| %.3g)",
		same, len(want.IDs), bits, len(want.Hashes), worst, scale)
	if same < min(len(want.IDs), len(got.IDs)) {
		t.Errorf("ids diverge at step %d", same)
	}
	_ = binary.LittleEndian
}
