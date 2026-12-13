package hodge

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"gptrun/internal/rt"
	"math"
	"os"
	"sort"
	"strings"
	"testing"
)

// TestWPProbe is the weight-programming probe. For each prompt it renders the
// first turn the way `gptrun run -system FILE --config CFG text` does, runs
// the exact head, and reports the mass on tool-call starts ({ and its
// variants) at the first reply token, the top tokens, and a greedy reply.
//
//	WP_PROBE=1 WP_CFG=model.yaml WP_SYS=system.md WP_PROMPTS=prompts.txt go test -run WPProbe -v ./internal/hodge
func TestWPProbe(t *testing.T) {
	if os.Getenv("WP_PROBE") == "" {
		t.Skip()
	}
	cfg := os.Getenv("WP_CFG")
	sysb, err := os.ReadFile(os.Getenv("WP_SYS"))
	if err != nil {
		t.Fatal(err)
	}
	sys := strings.TrimSpace(string(sysb))
	prompts := readLines(t, os.Getenv("WP_PROMPTS"))
	gen := 40
	fmt.Sscan(os.Getenv("WP_GEN"), &gen)
	if err := Prepare(cfg); err != nil {
		t.Fatal(err)
	}
	m := live
	brace := braceIDs(m)
	var tot float64
	for _, p := range prompts {
		ids := wpTurn(m, sys, p)
		if os.Getenv("WP_STEPS") != "" {
			show := ids
			if len(show) > 6 {
				show = show[len(show)-6:]
			}
			var tail []string
			for _, id := range show {
				tail = append(tail, fmt.Sprintf("%d:%q", id, m.tok.Decode([]int{id}, true)))
			}
			fmt.Printf("  tail %s\n", strings.Join(tail, " | "))
		}
		d := &dialog{}
		req := &headReq{exact: true}
		if err := m.step(d, ids, req); err != nil {
			t.Fatal(err)
		}
		lp := logSoft(d.lg)
		var pb float64
		for _, id := range brace {
			pb += math.Exp(lp[id])
		}
		tot += pb
		top := topN(lp, 5)
		var tops []string
		for _, id := range top {
			tops = append(tops, fmt.Sprintf("%q %.3f", m.tok.Decode([]int{id}, true), math.Exp(lp[id])))
		}
		var out []int
		steps := os.Getenv("WP_STEPS") != ""
		for i := 0; i < gen; i++ {
			if steps {
				lp := logSoft(d.lg)
				top := topN(lp, 4)
				var tops []string
				for _, id := range top {
					tops = append(tops, fmt.Sprintf("%d:%q %.2f", id, m.tok.Decode([]int{id}, true), math.Exp(lp[id])))
				}
				fmt.Printf("  step %d %s\n", i, strings.Join(tops, " | "))
			}
			id := argmax(d.lg)
			if m.stop[id] {
				break
			}
			out = append(out, id)
			if err := m.feed(d, id, req); err != nil {
				t.Fatal(err)
			}
		}
		fmt.Printf("WP\t%.4f\t%q\n  top %s\n  greedy %q\n", pb, p, strings.Join(tops, ", "), m.tok.Decode(out, true))
		if os.Getenv("WP_PIECES") != "" {
			var parts []string
			for _, id := range out {
				parts = append(parts, fmt.Sprintf("%d:%q", id, m.tok.Decode([]int{id}, true)))
			}
			fmt.Printf("  pieces %s\n", strings.Join(parts, " | "))
		}
	}
	fmt.Printf("WP mean P({) %.4f over %d prompts\n", tot/float64(len(prompts)), len(prompts))
}

func readLines(t *testing.T, path string) []string {
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if s := strings.TrimSpace(sc.Text()); s != "" && !strings.HasPrefix(s, "#") {
			out = append(out, s)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

// braceIDs is every token whose text, leading space trimmed, starts with {.
func braceIDs(m *Model) []int {
	var ids []int
	for id := 0; id < m.Vocab && id < m.tok.Size(); id++ {
		s := strings.TrimLeft(string(m.tok.Bytes(id)), " \n\t")
		if strings.HasPrefix(s, "{") {
			ids = append(ids, id)
		}
	}
	return ids
}

func logSoft(lg []float32) []float64 {
	mx := math.Inf(-1)
	for _, v := range lg {
		mx = math.Max(mx, float64(v))
	}
	var z float64
	for _, v := range lg {
		z += math.Exp(float64(v) - mx)
	}
	lz := mx + math.Log(z)
	out := make([]float64, len(lg))
	for i, v := range lg {
		out[i] = float64(v) - lz
	}
	return out
}

func topN(lp []float64, n int) []int {
	idx := make([]int, len(lp))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return lp[idx[a]] > lp[idx[b]] })
	return idx[:n]
}

func argmax(lg []float32) int {
	b := 0
	for i, v := range lg {
		if v > lg[b] {
			b = i
		}
	}
	return b
}

// wpCut is the number of token ops through the last layer's attention
// sub-norm: after them y holds that layer's o_proj input and x the residual
// before that o_proj adds into it. It follows record().
func wpCut(g *gpuRT) int {
	n := 0
	for li := range g.layers {
		L := &g.layers[li]
		n += 1 + len(L.qkv) + len(L.head) + 1 + 1 + 1
		if li == len(g.layers)-1 {
			return n
		}
		n += len(L.o) + 1 + len(L.gateUp) + 1 + len(L.down)
	}
	return n
}

// wpPartial runs id at d's position through the last layer's sub-norm and
// returns z (the last o_proj's input) and the residual before that o_proj.
// The cache rows it writes are the ones the full step writes again.
func (m *Model) wpPartial(d *dialog, id int) ([]float32, []float32, error) {
	g := m.gpu
	if err := m.restore(d); err != nil {
		return nil, nil, err
	}
	ch, row, err := g.chunk(id)
	if err != nil {
		return nil, nil, err
	}
	recs := make([]byte, g.stride)
	binary.LittleEndian.PutUint32(recs, uint32(d.pos))
	binary.LittleEndian.PutUint32(recs[4:], uint32(row))
	cut := wpCut(g)
	ops := []rt.Op{{Tag: rt.OpDispatch, Pipe: g.embedP, Group: ch.embedG, X: g.embedX, Y: 1, Z: 1}}
	ops = append(ops, g.tok[:cut]...)
	A := m.H * m.HD
	out, err := g.dev.Run2([]rt.Write{{Buf: g.stepID, Data: recs}}, ops,
		[]rt.Get{{Buf: g.yBuf, N: A * 4}, {Buf: g.xBuf, N: m.D * 4}}, true)
	if err != nil {
		return nil, nil, err
	}
	z := decodeF32(nil, out[:A*4], A)
	x := decodeF32(nil, out[A*4:], m.D)
	// The cache now holds this position for d; the full step rewrites it.
	return z, x, nil
}

func (m *Model) wpX() ([]float32, error) {
	out, err := m.gpu.dev.Run2(nil, nil, []rt.Get{{Buf: m.gpu.xBuf, N: m.D * 4}}, true)
	if err != nil {
		return nil, err
	}
	return decodeF32(nil, out, m.D), nil
}

// TestWPDump writes, for each prompt file kind:path in WP_SETS, a record at
// the first reply position and at each of WP_GEN greedy reply positions:
// kind, prompt, pos, P({), lse, z, residual before the last o_proj, final x.
func TestWPDump(t *testing.T) {
	if os.Getenv("WP_DUMP") == "" {
		t.Skip()
	}
	sysb, err := os.ReadFile(os.Getenv("WP_SYS"))
	if err != nil {
		t.Fatal(err)
	}
	sys := strings.TrimSpace(string(sysb))
	gen := 24
	fmt.Sscan(os.Getenv("WP_GEN"), &gen)
	if err := Prepare(os.Getenv("WP_CFG")); err != nil {
		t.Fatal(err)
	}
	m := live
	brace := braceIDs(m)
	f, err := os.Create(os.Getenv("WP_DUMP"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	defer w.Flush()
	put := func(v ...any) {
		for _, x := range v {
			if err := binary.Write(w, binary.LittleEndian, x); err != nil {
				t.Fatal(err)
			}
		}
	}
	req := &headReq{exact: true}
	pi := 0
	for _, set := range strings.Split(os.Getenv("WP_SETS"), ";") {
		kv := strings.SplitN(set, "=", 2)
		var kind int32
		fmt.Sscan(kv[0], &kind)
		for _, p := range readLines(t, kv[1]) {
			ids := wpTurn(m, sys, p)
			d := &dialog{}
			if err := m.step(d, ids[:len(ids)-1], nil); err != nil {
				t.Fatal(err)
			}
			next := ids[len(ids)-1]
			var reply []int
			for i := 0; i <= gen; i++ {
				z, hp, err := m.wpPartial(d, next)
				if err != nil {
					t.Fatal(err)
				}
				if err := m.step(d, []int{next}, req); err != nil {
					t.Fatal(err)
				}
				hf, err := m.wpX()
				if err != nil {
					t.Fatal(err)
				}
				lp := logSoft(d.lg)
				var pb float64
				for _, id := range brace {
					pb += math.Exp(lp[id])
				}
				lse := float64(d.lg[0]) - lp[0]
				k := kind
				if i > 0 {
					k = kind + 10 // a reply position under this prompt kind
				}
				put(k, int32(pi), int32(d.pos-1), float32(pb), float32(lse), z, hp, hf)
				next = argmax(d.lg)
				if m.stop[next] {
					break
				}
				reply = append(reply, next)
			}
			fmt.Printf("WPD\t%d\t%d\t%q\t%q\n", kind, pi, p, m.tok.Decode(reply, true))
			pi++
		}
	}
	// The brace ids, so the analysis reads the same rows.
	bf, err := os.Create(os.Getenv("WP_DUMP") + ".brace")
	if err != nil {
		t.Fatal(err)
	}
	defer bf.Close()
	for _, id := range brace {
		fmt.Fprintln(bf, id)
	}
}

// wpTurn is the first turn as gptrun renders it, plus WP_PREFIX: reply text
// forced before the measured position, such as {"type":"tool_call","tool":"
// to read the tool-name choice.
//
// A prompt with " ||| " is a conversation: user, assistant, user, ... turns,
// with \n for a newline, rendered the way gptrun renders a chat (render).
func wpTurn(m *Model, sys, prompt string) []int {
	var ids []int
	if strings.Contains(prompt, " ||| ") {
		var turns []Turn
		for i, c := range strings.Split(prompt, " ||| ") {
			role := "user"
			if i%2 == 1 {
				role = "assistant"
			}
			turns = append(turns, Turn{Role: role, Content: strings.ReplaceAll(c, `\n`, "\n")})
		}
		var err error
		if ids, err = m.render(sys, turns); err != nil {
			panic(err)
		}
	} else {
		ids = turnIDs(m.tok, m.kind, m.bos, sys, prompt, true)
	}
	if pre := os.Getenv("WP_PREFIX"); pre != "" {
		ids = append(ids, m.tok.Encode(pre, false)...)
	}
	return ids
}

// TestWPBody compares the bench-format ranking at the answer colon, and at
// the first token where the gold and picked choices diverge, with every layer
// against the dense body only (layers 0–29). It writes nothing.
//
//	WP_BODY=1 WP_CFG=model.yaml go test -run TestWPBody -v -count=1 ./internal/hodge
func TestWPBody(t *testing.T) {
	if os.Getenv("WP_BODY") == "" {
		t.Skip()
	}
	if err := Prepare(os.Getenv("WP_CFG")); err != nil {
		t.Fatal(err)
	}
	m := live
	want := map[string]bool{
		"ACTAAP_2014_5_8": true, "Mercury_7116288": true, "AKDE&ED_2008_4_25": true,
		"MCAS_2002_8_11": true, "Mercury_412202": true, "Mercury_LBS10610": true,
		"Mercury_407327": true, "Mercury_7212993": true, "Mercury_400687": true,
		"Mercury_7186568": true,
	}
	type hit struct {
		ID       string `json:"id"`
		Gold     int    `json:"gold"`
		PickNorm int    `json:"pick_norm"`
	}
	var rep struct {
		Tasks []struct {
			Hits []hit `json:"hits"`
		} `json:"tasks"`
	}
	rb, err := os.ReadFile(`C:\Users\grego\gptrun\eval\results\hodge-5o-wp-arc-40.json`)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(rb, &rep); err != nil {
		t.Fatal(err)
	}
	type item struct {
		id, stem, gold, pick string
	}
	byID := map[string]hit{}
	for _, h := range rep.Tasks[0].Hits {
		if want[h.ID] {
			byID[h.ID] = h
		}
	}
	var items []item
	f, err := os.Open(`C:\Users\grego\gptrun\eval\public\arc\ARC-V1-Feb2018-2\ARC-Challenge\ARC-Challenge-Test.jsonl`)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		var row struct {
			ID       string `json:"id"`
			Question struct {
				Stem    string `json:"stem"`
				Choices []struct {
					Text string `json:"text"`
				} `json:"choices"`
			} `json:"question"`
		}
		if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
			t.Fatal(err)
		}
		h, ok := byID[row.ID]
		if !ok {
			continue
		}
		items = append(items, item{
			id: row.ID, stem: row.Question.Stem,
			gold: row.Question.Choices[h.Gold].Text,
			pick: row.Question.Choices[h.PickNorm].Text,
		})
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if len(items) != len(want) {
		t.Fatalf("found %d of %d items", len(items), len(want))
	}
	fmt.Printf("WPBODY layers %d\n", m.L)
	g := m.gpu
	fullL := g.layers
	var fullB []batchLayer
	if g.batch != nil {
		fullB = g.batch.layers
	}
	set := func(n int) {
		g.layers = fullL[:n]
		if g.batch != nil {
			g.batch.layers = fullB[:n]
		}
		g.record()
		g.kv = nil
		g.last = nil
		g.lastPos = 0
	}
	defer set(len(fullL))
	run := func(tag string) {
		fmt.Printf("WPBODY === %s (%d layers) ===\n", tag, len(g.layers))
		for _, it := range items {
			wpBodyOne(m, it.id, "Question: "+strings.TrimSpace(it.stem)+"\nAnswer:", it.gold, it.pick)
		}
	}
	run("full")
	set(30)
	run("body")
}

func wpBodyOne(m *Model, id, ctx, gold, pick string) {
	kidsG := m.tok.Encode(" "+strings.TrimSpace(gold), true)
	kidsP := m.tok.Encode(" "+strings.TrimSpace(pick), true)
	if len(kidsG) == 0 || len(kidsP) == 0 {
		fmt.Printf("WPBODY %s empty continuation\n", id)
		return
	}
	ids := append(append([]int{}, m.bos...), m.tok.Encode(ctx, true)...)
	d := &dialog{}
	req := &headReq{exact: true}
	if err := m.step(d, ids, req); err != nil {
		fmt.Printf("WPBODY %s step %v\n", id, err)
		return
	}
	wpBodyAt(m, id, "colon", d.lg, kidsG, kidsP, 0)
	n := 0
	for n < len(kidsG) && n < len(kidsP) && kidsG[n] == kidsP[n] {
		if err := m.feed(d, kidsG[n], req); err != nil {
			fmt.Printf("WPBODY %s feed %v\n", id, err)
			return
		}
		n++
	}
	if n < len(kidsG) && n < len(kidsP) {
		wpBodyAt(m, id, fmt.Sprintf("div@%d", n), d.lg, kidsG, kidsP, n)
	}
}

func wpBodyAt(m *Model, id, where string, lg []float32, kidsG, kidsP []int, at int) {
	lp := logSoft(lg)
	top := topN(lp, 5)
	var tops []string
	for _, tid := range top {
		tops = append(tops, fmt.Sprintf("%d:%q %.3f", tid, m.tok.Decode([]int{tid}, true), math.Exp(lp[tid])))
	}
	best := lg[top[0]]
	g, p := kidsG[at], kidsP[at]
	fmt.Printf("WPBODY %s %s gold %d:%q pick %d:%q  gold-pick %+.2f  gold-best %+.2f  top %s\n",
		id, where,
		g, m.tok.Decode([]int{g}, true),
		p, m.tok.Decode([]int{p}, true),
		lg[g]-lg[p], lg[g]-best,
		strings.Join(tops, " | "))
}
