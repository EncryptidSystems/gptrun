package hodge

import (
	"encoding/binary"
	"math"
	"sort"
	"sync"
	"testing"

	"gptrun/internal/tokenizers"
	"hodgemix/tower"
)

func TestVisionNearestTokens(t *testing.T) {
	const (
		path = `C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.ternary.safetensors`
		tokp = `C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`
		D    = 2560
	)
	v, err := loadVision(path, D)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizers.Load(tokp)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := readNamed(path, func(n string) bool { return n == "model.embed_tokens.weight" })
	if err != nil {
		t.Fatal(err)
	}
	emb := raw["model.embed_tokens.weight"]
	if emb.dtype != "BF16" || len(emb.shape) != 2 || emb.shape[1] != D {
		t.Fatalf("embed %s %v", emb.dtype, emb.shape)
	}
	V := emb.shape[0]
	colors := []struct {
		name string
		rgb  []float32
	}{
		{"red", flat(1, 0, 0)},
		{"green", flat(0, 1, 0)},
		{"blue", flat(0, 0, 1)},
		{"white", flat(1, 1, 1)},
	}
	rows := map[string][]float32{}
	for _, c := range colors {
		rows[c.name] = oneVisionRow(t, v, c.rgb)
	}
	for _, c := range colors {
		top := nearest(emb.b, V, D, rows[c.name], 8)
		t.Logf("%s row", c.name)
		for _, h := range top {
			t.Logf("  cos %.4f  %d %q", h.cos, h.id, tok.Decode([]int{h.id}, true))
		}
	}
	diff := make([]float32, D)
	for i := range diff {
		diff[i] = rows["red"][i] - rows["blue"][i]
	}
	top := nearest(emb.b, V, D, diff, 8)
	t.Logf("red minus blue")
	for _, h := range top {
		t.Logf("  cos %.4f  %d %q", h.cos, h.id, tok.Decode([]int{h.id}, true))
	}
	for _, word := range []string{"red", "Red", "blue", "green", "white"} {
		ids := tok.Encode(word, false)
		if len(ids) == 0 {
			t.Logf("%s encodes empty", word)
			continue
		}
		id := ids[0]
		q := rowAt(emb.b, id, D)
		t.Logf("%q id %d cos red %.4f blue %.4f green %.4f", word, id, cosine(rows["red"], q), cosine(rows["blue"], q), cosine(rows["green"], q))
	}
}

func oneVisionRow(t *testing.T, v *visionTab, rgb []float32) []float32 {
	t.Helper()
	feats, _, err := tower.Vision(rgb, 64, 64)
	if err != nil {
		t.Fatal(err)
	}
	mapped := make([][]float32, len(feats))
	for i, f := range feats {
		y, err := tower.Map(v.W, v.D, v.df, v.meanF, v.meanRow, f)
		if err != nil {
			t.Fatal(err)
		}
		mapped[i] = y
	}
	scaleSample(mapped, v.rms)
	return mapped[0]
}

func flat(r, g, b float32) []float32 {
	o := make([]float32, 64*64*3)
	for i := 0; i < len(o); i += 3 {
		o[i], o[i+1], o[i+2] = r, g, b
	}
	return o
}

type hit struct {
	id  int
	cos float64
}

func nearest(emb []byte, V, D int, q []float32, k int) []hit {
	qn := 0.0
	for _, v := range q {
		qn += float64(v) * float64(v)
	}
	qn = math.Sqrt(qn)
	type local struct{ best []hit }
	ncpu := 8
	parts := make([]local, ncpu)
	var wg sync.WaitGroup
	step := (V + ncpu - 1) / ncpu
	for p := 0; p < ncpu; p++ {
		wg.Add(1)
		go func(p, lo, hi int) {
			defer wg.Done()
			if hi > V {
				hi = V
			}
			best := make([]hit, 0, k)
			consider := func(h hit) {
				best = append(best, h)
				sort.Slice(best, func(i, j int) bool { return best[i].cos > best[j].cos })
				if len(best) > k {
					best = best[:k]
				}
			}
			for id := lo; id < hi; id++ {
				off := id * D * 2
				var d, rn float64
				for j := 0; j < D; j++ {
					u := binary.LittleEndian.Uint16(emb[off+2*j:])
					v := float64(math.Float32frombits(uint32(u) << 16))
					d += v * float64(q[j])
					rn += v * v
				}
				rn = math.Sqrt(rn)
				c := 0.0
				if qn > 0 && rn > 0 {
					c = d / (qn * rn)
				}
				if len(best) < k || c > best[len(best)-1].cos {
					consider(hit{id, c})
				}
			}
			parts[p].best = best
		}(p, p*step, (p+1)*step)
	}
	wg.Wait()
	var all []hit
	for _, p := range parts {
		all = append(all, p.best...)
	}
	sort.Slice(all, func(i, j int) bool { return all[i].cos > all[j].cos })
	if len(all) > k {
		all = all[:k]
	}
	return all
}

func rowAt(emb []byte, id, D int) []float32 {
	o := make([]float32, D)
	off := id * D * 2
	for j := 0; j < D; j++ {
		u := binary.LittleEndian.Uint16(emb[off+2*j:])
		o[j] = math.Float32frombits(uint32(u) << 16)
	}
	return o
}

func cosine(a, b []float32) float64 {
	var d, na, nb float64
	for i := range a {
		d += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return d / math.Sqrt(na*nb)
}
