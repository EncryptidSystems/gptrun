package hodge

import (
	"math"
	"path/filepath"
	"testing"

	"gptrun/internal/avtower"
	"gptrun/internal/tokenizers"
	"hodgemix/tower"
)

func TestCheckpointVisionProjects(t *testing.T) {
	const path = `C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.ternary.safetensors`
	m := &Model{path: path, D: 2560}
	png := filepath.Join(t.TempDir(), "red.png")
	if err := writeFlatPNG(png, "red"); err != nil {
		t.Fatal(err)
	}
	rows, w, h, err := m.encodeImage(png)
	if err != nil {
		t.Fatal(err)
	}
	if w != 8 || h != 8 || len(rows) != tower.VisSlots {
		t.Fatalf("image %dx%d tokens %d", w, h, len(rows))
	}
	var energy float64
	for _, v := range rows[0].x {
		energy += float64(v) * float64(v)
	}
	if len(rows[0].x) != 2560 || energy == 0 {
		t.Fatalf("row width %d energy %g", len(rows[0].x), energy)
	}
}

func TestColorLayoutNearest(t *testing.T) {
	const (
		path = `C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.ternary.safetensors`
		tokp = `C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`
		D    = 2560
	)
	rms, err := textRowRMS(path, tower.VisEmbed)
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
	V := emb.shape[0]
	words := []string{"red", "green", "blue", "yellow", "white", "color"}
	ids := map[string]int{}
	for _, w := range words {
		enc := tok.Encode(w, false)
		if len(enc) == 0 {
			t.Fatalf("%s encodes empty", w)
		}
		ids[w] = enc[0]
	}
	for _, name := range []string{"red", "green", "blue"} {
		pix := fillRGB(name)
		b, err := avtower.EncodeVideo(pix, 1, 8, 8, 3)
		if err != nil {
			t.Fatal(err)
		}
		feats, _, err := b.Cochain()
		if err != nil {
			t.Fatal(err)
		}
		means, err := b.TokenMean(feats)
		if err != nil {
			t.Fatal(err)
		}
		lead := leading(D, feats[0])
		tile := tiled(D, means[0])
		scaleSample([][]float32{lead}, rms)
		scaleSample([][]float32{tile}, rms)
		t.Logf("%s mean %v  lead rms %.3f tile rms %.3f", name, means[0], vecRMS(lead), vecRMS(tile))
		for _, layout := range []struct {
			name string
			row  []float32
		}{{"lead", lead}, {"tile", tile}} {
			top := nearest(emb.b, V, D, layout.row, 5)
			t.Logf("  %s nearest", layout.name)
			for _, h := range top {
				t.Logf("    cos %.4f  %d %q", h.cos, h.id, tok.Decode([]int{h.id}, true))
			}
			for _, w := range words {
				q := rowAt(emb.b, ids[w], D)
				t.Logf("    cos %-6s %.4f", w, cosine(layout.row, q))
			}
		}
	}
}

func TestColorPiece(t *testing.T) {
	lead, body, fam, ok := colorPiece(" Red")
	if !ok || lead != " " || body != "Red" || fam != 0 {
		t.Fatalf("%q %q %d %v", lead, body, fam, ok)
	}
	if got := lead + matchCase(body, colorName[1]); got != " Green" {
		t.Fatal(got)
	}
	if got := matchCase("YELLOW", "blue"); got != "BLUE" {
		t.Fatal(got)
	}
	if got := matchCase("yellow", "green"); got != "green" {
		t.Fatal(got)
	}
	if _, _, _, ok := colorPiece("Answer"); ok {
		t.Fatal("answer is not a color word")
	}
	if chromaFamily([3]float32{0, 0.5, 0}) != 1 || chromaFamily([3]float32{0, 0, 0.5}) != 2 || chromaFamily([3]float32{0.5, 0, 0}) != 0 {
		t.Fatal("channel")
	}
}

func TestFlatCochainMeans(t *testing.T) {
	for _, name := range []string{"red", "green", "blue"} {
		pix := fillRGB(name)
		batch, err := avtower.EncodeVideo(pix, 1, 8, 8, 3)
		if err != nil {
			t.Fatal(err)
		}
		feats, _, err := batch.Cochain()
		if err != nil {
			t.Fatal(err)
		}
		r, g, b := channelMean(feats[0])
		t.Logf("%s cochain mean %.4f %.4f %.4f", name, r, g, b)
	}
}

func TestChannelMean(t *testing.T) {
	f := make([]float32, 2*8*8*3)
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			f[(y*8+x)*3+1] = 1
		}
	}
	r, g, b := channelMean(f)
	if r != 0 || b != 0 || g < 0.49 || g > 0.51 {
		t.Fatalf("green tubelet mean %v %v %v", r, g, b)
	}
}

func fillRGB(name string) []float32 {
	var r, g, b float32
	switch name {
	case "red":
		r = 1
	case "green":
		g = 1
	case "blue":
		b = 1
	}
	o := make([]float32, 8*8*3)
	for i := 0; i < len(o); i += 3 {
		o[i], o[i+1], o[i+2] = r, g, b
	}
	return o
}

func leading(d int, f []float32) []float32 {
	y := make([]float32, d)
	n := len(f)
	if n > d {
		n = d
	}
	copy(y, f[:n])
	return y
}

func tiled(d int, f []float32) []float32 {
	y := make([]float32, d)
	if len(f) == 0 {
		return y
	}
	for i := range y {
		y[i] = f[i%len(f)]
	}
	return y
}

func vecRMS(y []float32) float64 {
	var s float64
	for _, v := range y {
		s += float64(v) * float64(v)
	}
	if len(y) == 0 {
		return 0
	}
	return math.Sqrt(s / float64(len(y)))
}
