package hodge

import (
	"math"
	"testing"

	"gptrun/internal/catalog"
	"gptrun/internal/tokenizers"
)

// TestPatchLayout checks the channel-last flatten. Pixel (py, px) sits at
// ((py*patch+px)*3) and is stored as (v-0.5)*2.
func TestPatchLayout(t *testing.T) {
	const patch = 16
	rgb := make([]float32, patch*patch*3)
	rgb[0], rgb[1], rgb[2] = 1, 0, 0
	rgb[(1*patch+0)*3+0] = 0
	rgb[(1*patch+0)*3+1] = 1
	rgb[(1*patch+0)*3+2] = 0
	flat, xs, ys := gemmaPatches(rgb, patch, patch, patch)
	if len(xs) != 1 || xs[0] != 0 || ys[0] != 0 {
		t.Fatalf("patches %d pos %v %v", len(xs), xs, ys)
	}
	if flat[0] != 1 || flat[1] != -1 || flat[2] != -1 {
		t.Fatalf("origin patch %v %v %v", flat[0], flat[1], flat[2])
	}
	at := (1*patch + 0) * 3
	if flat[at] != -1 || flat[at+1] != 1 || flat[at+2] != -1 {
		t.Fatalf("row1 patch %v %v %v", flat[at], flat[at+1], flat[at+2])
	}
	tw, th := towerCanvas(8, 8, 48, 196)
	if tw != 48 || th != 48 {
		t.Fatalf("8x8 canvas %dx%d", tw, th)
	}
}

// TestVisionTowerSeparatesColors runs the on-disk Gemma tower on flat
// 8×8 red, green, and blue. The three rows must not share a direction.
// HODGE_COLOR is not required. This does not load the language model.
func TestVisionTowerSeparatesColors(t *testing.T) {
	meta, err := catalog.Load(`C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.yaml`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{path: meta.Path, cfgPath: meta.Config, D: 2560}
	tw, err := cachedTower(findVisionFile(m.path), m.cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	rows := map[string]slotRow{}
	probe := tw
	for _, name := range []string{"red", "green", "blue"} {
		got, err := tw.embed(fillRGB(name), 8, 8, m.D, m.path)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 1 || len(got[0].x) != m.D {
			t.Fatalf("%s rows %d width %d", name, len(got), len(got[0].x))
		}
		var tail float64
		for _, v := range got[0].x[1536:] {
			tail += float64(v) * float64(v)
		}
		if tail != 0 {
			t.Fatalf("%s tail energy %g", name, tail)
		}
		var lead float64
		for _, v := range got[0].x[:1536] {
			lead += float64(v) * float64(v)
		}
		if lead == 0 {
			t.Fatalf("%s leading channels are zero", name)
		}
		rows[name] = got[0]
	}
	if probe.nLayer != 16 || probe.hidden != 768 || probe.textW != 1536 || probe.pool != 3 {
		t.Fatalf("tower layers %d hidden %d text %d pool %d", probe.nLayer, probe.hidden, probe.textW, probe.pool)
	}
	q := probe.blocks[0].q
	t.Logf("q clip in %g %g out %g %g", q.inMin, q.inMax, q.outMin, q.outMax)
	t.Logf("q norm0 %g ln0 %g", probe.blocks[0].qn[0], probe.blocks[0].inNorm[0])
	if q.inMin >= -1 || q.inMax <= 1 || q.inMin >= q.inMax {
		t.Fatalf("q clip range %g %g", q.inMin, q.inMax)
	}
	for _, pair := range [][2]string{{"red", "green"}, {"red", "blue"}, {"green", "blue"}} {
		c := rowCosine(rows[pair[0]].x, rows[pair[1]].x)
		t.Logf("%s·%s %.6f", pair[0], pair[1], c)
		if c > 0.99 {
			t.Errorf("%s and %s cosine %.6f", pair[0], pair[1], c)
		}
	}
}

// TestTowerNearGemmaColor compares the projector output with the Gemma
// language rows for the color words. The projector width is that embedding.
func TestTowerNearGemmaColor(t *testing.T) {
	meta, err := catalog.Load(`C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.yaml`)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizers.Load(`C:\Users\grego\models\gemma\gemma4\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	words := []string{"red", "green", "blue", "yellow", "white", "black"}
	rows := map[string][]float32{}
	for _, w := range words {
		id := tok.ID(w)
		enc := tok.Encode(" "+w, false)
		t.Logf("%s id %d encode %v", w, id, enc)
		if id < 0 && len(enc) == 1 {
			id = enc[0]
		}
		if id < 0 || id >= 262144 {
			t.Fatalf("%s has no gemma row", w)
		}
		row, err := readBF16Row(visionTowerDisk, "model.language_model.embed_tokens.weight", id, 1536)
		if err != nil {
			t.Fatal(err)
		}
		rows[w] = row
	}
	m := &Model{path: meta.Path, cfgPath: meta.Config, D: 2560}
	tw, err := cachedTower(findVisionFile(m.path), m.cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"red", "green", "blue"} {
		got, err := tw.embed(fillRGB(name), 8, 8, m.D, m.path)
		if err != nil || len(got) != 1 {
			t.Fatalf("%s tower %v len %d", name, err, len(got))
		}
		near := rankVision(t, name, got[0].x[:1536], words, rows)
		if near != name {
			t.Errorf("%s nearest %s", name, near)
		}
	}
}

func rankVision(t *testing.T, label string, feat []float32, words []string, rows map[string][]float32) string {
	t.Helper()
	best, bestC := "", -2.0
	for _, w := range words {
		c := rowCosine(feat, rows[w])
		t.Logf("  %s %-6s %.4f", label, w, c)
		if c > bestC {
			best, bestC = w, c
		}
	}
	t.Logf("  %s nearest %s", label, best)
	return best
}

func rowCosine(a, b []float32) float64 {
	var d, na, nb float64
	for i := range a {
		d += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return d / math.Sqrt(na*nb)
}
