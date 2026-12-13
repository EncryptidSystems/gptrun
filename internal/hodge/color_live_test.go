package hodge

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gptrun/internal/catalog"
)

// TestLiveColors asks the loaded model the color of three flat images.
// HODGE_COLOR=1. One load, three prefills.
func TestLiveColors(t *testing.T) {
	if os.Getenv("HODGE_COLOR") == "" {
		t.Skip("HODGE_COLOR is not set")
	}
	meta, err := catalog.Load(`C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.yaml`)
	if err != nil {
		t.Fatal(err)
	}
	m, err := open(meta)
	if err != nil {
		t.Fatal(err)
	}
	m.sys = "You are a helpful assistant."
	testExact = true
	defer func() { testExact = false }()
	SetLog(func(s string) {
		if strings.Contains(s, "embed_vision") || strings.Contains(s, "color word") {
			t.Log(s)
		}
	})
	opt := Opt{N: 12, Temp: 0, TempSet: true}
	q := "What color is this? Answer with one word."
	dir := t.TempDir()
	want := []string{"red", "green", "blue", "yellow"}
	wantID := map[string]int{}
	for _, w := range want {
		enc := m.tok.Encode(w, false)
		if len(enc) == 0 {
			t.Fatalf("%s encodes empty", w)
		}
		wantID[w] = enc[0]
	}
	for _, name := range []string{"red", "green", "blue"} {
		path := filepath.Join(dir, name+".png")
		if err := writeFlatPNG(path, name); err != nil {
			t.Fatal(err)
		}
		opt.Image = path
		turns := []Turn{{Role: "user", Content: q}}
		d, err := m.begin(turns, opt)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.head(d, &headReq{exact: true}); err != nil {
			t.Fatal(err)
		}
		top := topLogits(d.lg, 8)
		t.Logf("%s first token", name)
		for _, h := range top {
			t.Logf("  %8.3f  %d %q", h.v, h.id, m.tok.Decode([]int{h.id}, true))
		}
		for _, w := range want {
			id := wantID[w]
			rank := 1
			for _, v := range d.lg {
				if v > d.lg[id] {
					rank++
				}
			}
			t.Logf("  %-6s logit %8.3f  rank %d", w, d.lg[id], rank)
		}
		text, err := m.answerGen(d, opt, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s => %s", name, strings.ReplaceAll(text, "\n", "\\n"))
		if !strings.Contains(strings.ToLower(text), name) {
			t.Errorf("%s reply %q", name, text)
		}
	}
}

func writeFlatPNG(path, name string) error {
	pix := fillRGB(name)
	img := image.NewNRGBA(image.Rect(0, 0, 8, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			i := 3 * (y*8 + x)
			img.SetNRGBA(x, y, color.NRGBA{
				R: uint8(pix[i] * 255),
				G: uint8(pix[i+1] * 255),
				B: uint8(pix[i+2] * 255),
				A: 255,
			})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, img)
}

type logitHit struct {
	id int
	v  float32
}

func topLogits(lg []float32, k int) []logitHit {
	best := make([]logitHit, 0, k)
	for id, v := range lg {
		if len(best) < k || v > best[len(best)-1].v {
			best = append(best, logitHit{id, v})
			for i := len(best) - 1; i > 0 && best[i].v > best[i-1].v; i-- {
				best[i], best[i-1] = best[i-1], best[i]
			}
			if len(best) > k {
				best = best[:k]
			}
		}
	}
	return best
}
