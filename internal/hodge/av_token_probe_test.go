package hodge

import (
	"os"
	"strings"
	"testing"

	"gptrun/internal/avtower"
	"gptrun/internal/catalog"
	"hodgemix/tower"
)

// TestAVMarkerCombo places the tower row on the vocabulary's own image and
// audio ids. Encode splits those markers; ID does not. HODGE_AV=1. One load.
func TestAVMarkerCombo(t *testing.T) {
	if os.Getenv("HODGE_AV") == "" {
		t.Skip("HODGE_AV is not set")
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
	img := m.atom(t, "<|image|>")
	boi, eoi := m.atom(t, "<|image>"), m.atom(t, "<image|>")
	visRMS, err := textRowRMS(m.path, tower.VisEmbed)
	if err != nil {
		t.Fatal(err)
	}
	// Gemma's patch embed is 2*(pixel-0.5) on a [0,1] image: 0 and 255 sit on
	// opposite rails and 128 is the zero. The tower's [0,1] mean leaves the
	// off channels at 0, which is that midpoint, so a pure color loses the
	// "off" trit. This frame is the one that answered the question.
	turn, eturn := m.atom(t, "<|turn>"), m.atom(t, "<turn|>")
	q := "What color is this? Answer with one word."
	frame := m.cat(turn, "user\n\n", boi, img, eoi, "\n\n", q, eturn, "\n", turn, "model\n")
	t.Logf("frame => %s", oneLine(m.tok.Decode(frame, true)))
	for _, name := range []string{"red", "green", "blue"} {
		pix := fillRGB(name)
		batch, err := avtower.EncodeVideo(pix, 1, 8, 8, 3)
		if err != nil {
			t.Fatal(err)
		}
		cochain, phase, err := batch.Cochain()
		if err != nil {
			t.Fatal(err)
		}
		// Center the decoded tubelet on the midpoint. 0 and 1 sit on opposite
		// rails; a padded frame is black, not the zero trit. The 3-wide mean
		// of the real cells already failed this frame.
		signed := make([][]float32, len(cochain))
		var nz int
		for _, d := range batch.Codes.D {
			if d != 0 {
				nz++
			}
		}
		for i, row := range cochain {
			s := make([]float32, len(row))
			for j, v := range row {
				s[j] = 2*v - 1
			}
			signed[i] = s
		}
		t.Logf("video %s trits nonzero %d head %v pad %v", name, nz, signed[0][:3], signed[0][192:195])
		if _, err := m.installCochain(m.D, visRMS, signed, phase, img, 1); err != nil {
			t.Fatal(err)
		}
		got, err := m.genIDs(frame, 12)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		t.Logf("video %s signed-field => %s", name, oneLine(got))
	}
}

func (m *Model) atom(t *testing.T, piece string) int {
	t.Helper()
	id := m.tok.ID(piece)
	if id < 0 || m.tok.Decode([]int{id}, true) != piece {
		t.Fatalf("%s is not one token", piece)
	}
	return id
}

func (m *Model) cat(parts ...any) []int {
	var ids []int
	for _, p := range parts {
		switch x := p.(type) {
		case []int:
			ids = append(ids, x...)
		case int:
			ids = append(ids, x)
		case string:
			ids = append(ids, m.tok.Encode(x, true)...)
		}
	}
	return ids
}

func (m *Model) genIDs(ids []int, n int) (string, error) {
	d := &dialog{}
	if err := m.prefill(d, ids); err != nil {
		return "", err
	}
	return m.generate(d, Opt{N: n, Temp: 0, TempSet: true}, nil)
}

func oneLine(s string) string { return strings.ReplaceAll(s, "\n", "\\n") }
