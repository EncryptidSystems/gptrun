package hodge

// Images. The checkpoint already holds the L-A tower and its embedding
// layer (bnzmix.vision_tower, bnzmix.embed_vision). Pixels go through
// hodgemix/tower.Vision, then that projector, then the pole normalization
// the mix forward uses. The phase of each patch is added to rotary pairs
// 56-63. No outside encoder is read.
//
// A vocabulary that round-trips the Gemma image markers uses that turn:
// <|turn>user, the image block, the question, <|turn>model. Each <|image|>
// reads the next projected row. A vocabulary without those markers keeps
// one slot id per row, one past the text embedding.

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"math/cmplx"
	"os"
	"strings"

	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/webp"

	"hodgemix/hptn"
	"hodgemix/tower"
)

// visionTab is the vision embedding layer: projector [D][df], the feature mean
// it was centred on, the mean row and the embedding rms it matches.
type visionTab struct {
	D, df   int
	W       []float32
	meanF   []float32
	meanRow []float32
	rms     float64
}

// visionSlots is how many tokens an image takes.
const visionSlots = tower.VisSlots

// slotRow is one image token: its layer-0 state and its rotary phase.
type slotRow struct {
	x   []float32
	phi float32
}

// stRaw is one tensor read straight from a safetensors file.
type stRaw struct {
	dtype string
	shape []int
	b     []byte
}

// readNamed reads the named tensors from a safetensors file. Missing names are
// left out of the map.
func readNamed(path string, want func(string) bool) (map[string]stRaw, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var nb [8]byte
	if _, err := io.ReadFull(f, nb[:]); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	n := binary.LittleEndian.Uint64(nb[:])
	if n == 0 || n > 1<<30 {
		return nil, fmt.Errorf("%s is not a safetensors checkpoint", path)
	}
	hj := make([]byte, n)
	if _, err := io.ReadFull(f, hj); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(hj, &hdr); err != nil {
		return nil, fmt.Errorf("%s is not a safetensors checkpoint", path)
	}
	base := int64(8 + n)
	out := map[string]stRaw{}
	for name, raw := range hdr {
		if name == "__metadata__" || !want(name) {
			continue
		}
		var info struct {
			Dtype string  `json:"dtype"`
			Shape []int   `json:"shape"`
			Off   []int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(raw, &info); err != nil || len(info.Off) != 2 || info.Off[1] < info.Off[0] {
			return nil, fmt.Errorf("%s: %s: bad header", path, name)
		}
		b := make([]byte, info.Off[1]-info.Off[0])
		if _, err := f.ReadAt(b, base+info.Off[0]); err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, name, err)
		}
		out[name] = stRaw{dtype: info.Dtype, shape: info.Shape, b: b}
	}
	return out, nil
}

func stF32(t map[string]stRaw, name string, n int) ([]float32, error) {
	r, ok := t[name]
	if !ok {
		return nil, fmt.Errorf("checkpoint has no %s", name)
	}
	var o []float32
	switch r.dtype {
	case "F32":
		o = make([]float32, len(r.b)/4)
		for i := range o {
			o[i] = math.Float32frombits(binary.LittleEndian.Uint32(r.b[4*i:]))
		}
	case "BF16":
		o = make([]float32, len(r.b)/2)
		for i := range o {
			o[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(r.b[2*i:])) << 16)
		}
	default:
		return nil, fmt.Errorf("%s is %s", name, r.dtype)
	}
	if n > 0 && len(o) != n {
		return nil, fmt.Errorf("%s has %d values, want %d", name, len(o), n)
	}
	return o, nil
}

// loadVision reads the vision embedding layer and checks that the file's tower
// constants are the L-A tower this build runs (as hodgemix-go/eval checkTower).
func loadVision(path string, D int) (*visionTab, error) {
	return loadModality(path, D, tower.VisEmbed, tower.VisTower, tower.VisFeat, "vision")
}

// loadAudio reads the audio embedding layer. It is the same L-A tower.
func loadAudio(path string, D int) (*visionTab, error) {
	return loadModality(path, D, tower.AudEmbed, tower.AudTower, tower.AudFeat, "audio")
}

func loadModality(path string, D int, pre, tow string, feat int, kind string) (*visionTab, error) {
	t, err := readNamed(path, func(n string) bool {
		return len(n) > len(pre) && n[:len(pre)] == pre || len(n) > len(tow) && n[:len(tow)] == tow
	})
	if err != nil {
		return nil, err
	}
	w, ok := t[pre+".weight"]
	if !ok {
		return nil, fmt.Errorf("this checkpoint has no %s embedding layer (%s.weight)", kind, pre)
	}
	if !tower.Ready() {
		return nil, fmt.Errorf("the L-A vision tower is not ready")
	}
	sig, err := stF32(t, tow+".sigma", 2)
	if err != nil {
		return nil, err
	}
	zs, err := stF32(t, tow+".zstar", 2)
	if err != nil {
		return nil, err
	}
	if cmplx.Abs(complex(float64(sig[0]), float64(sig[1]))-tower.Sigma()) > 2e-5 || cmplx.Abs(complex(float64(zs[0]), float64(zs[1]))-tower.ZStar) > 2e-5 {
		return nil, fmt.Errorf("the file's %s tower constants are not the L-A tower this build runs", kind)
	}
	if d, ok := t[tow+".depth"]; !ok || len(d.b) < 4 || int32(binary.LittleEndian.Uint32(d.b)) != tower.Depth {
		return nil, fmt.Errorf("the file's %s tower depth is not %d", kind, tower.Depth)
	}
	var W []float32
	var rows, df int
	switch w.dtype {
	case "U8":
		if len(w.shape) != 2 {
			return nil, fmt.Errorf("%s.weight shape %v", pre, w.shape)
		}
		rows, df = w.shape[0]*4, w.shape[1]
		sc, err := stF32(t, pre+".weight_scale", 1)
		if err != nil {
			return nil, err
		}
		var limbs []tower.Limb
		for i := 1; ; i++ {
			name := fmt.Sprintf("%s.weight_limb%d", pre, i)
			l, ok := t[name]
			if !ok {
				break
			}
			ls, err := stF32(t, name+"_scale", 1)
			if err != nil {
				return nil, err
			}
			rx, ok := t[name+"_radix"]
			if !ok || len(rx.b) != 4 || len(l.shape) != 2 || l.shape[0] != rows/4 || l.shape[1] != df {
				return nil, fmt.Errorf("%s: incomplete limb", name)
			}
			limbs = append(limbs, tower.Limb{Radix: int(binary.LittleEndian.Uint32(rx.b)), Digits: l.b, Scale: ls[0]})
		}
		W = tower.Dense(w.b, rows, df, sc[0], limbs)
	default:
		if len(w.shape) != 2 {
			return nil, fmt.Errorf("%s.weight shape %v", pre, w.shape)
		}
		rows, df = w.shape[0], w.shape[1]
		if W, err = stF32(t, pre+".weight", rows*df); err != nil {
			return nil, err
		}
	}
	if rows != D {
		return nil, fmt.Errorf("%s projector width %d, model hidden %d", kind, rows, D)
	}
	if df != feat {
		return nil, fmt.Errorf("%s projector takes %d features, the tower gives %d", kind, df, feat)
	}
	mf, err := stF32(t, pre+".mean_feature", df)
	if err != nil {
		return nil, err
	}
	my, err := stF32(t, pre+".mean_row", D)
	if err != nil {
		return nil, err
	}
	r, err := stF32(t, pre+".rms", 1)
	if err != nil {
		return nil, err
	}
	return &visionTab{D: D, df: df, W: W, meanF: mf, meanRow: my, rms: float64(r[0])}, nil
}

// imageRGB decodes an image file into row-major RGB in [0, 1], as the tower takes it.
func imageRGB(path string) ([]float32, int, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, 0, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("%s: %w", path, err)
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w < 1 || h < 1 {
		return nil, 0, 0, fmt.Errorf("%s: empty image", path)
	}
	rgb := make([]float32, w*h*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := 3 * (y*w + x)
			rgb[i] = float32(r) / 65535
			rgb[i+1] = float32(g) / 65535
			rgb[i+2] = float32(bl) / 65535
		}
	}
	return rgb, w, h, nil
}

// imageSlots encodes an image file into reserved token ids one past the text
// embedding, replacing any image installed before. The cached rows are dropped
// so a different image under the same ids is not reused. A vocabulary with the
// Gemma image markers does not use this; the frame reads imgRows by occurrence.
func (m *Model) imageSlots(path string) ([]int, error) {
	rows, _, _, err := m.encodeImage(path)
	if err != nil {
		return nil, err
	}
	return m.installRows(rows, m.Vocab, visionSlots)
}

// encodeImage maps path through the checkpoint's vision embedding layer.
// The row count is the patch grid. phase is the tower's seed angle.
func (m *Model) encodeImage(path string) ([]slotRow, int, int, error) {
	rgb, w, h, err := imageRGB(path)
	if err != nil {
		return nil, 0, 0, err
	}
	tab, err := loadVision(m.path, m.D)
	if err != nil {
		return nil, 0, 0, err
	}
	feats, phase, err := tower.Vision(rgb, w, h)
	if err != nil {
		return nil, 0, 0, err
	}
	if len(feats) > visionSlots {
		return nil, 0, 0, fmt.Errorf("%s encodes to %d tokens; this chat reserves %d", path, len(feats), visionSlots)
	}
	rows, err := projectRows(tab, feats, phase)
	if err != nil {
		return nil, 0, 0, err
	}
	logf("image %s  %dx%d  %d tokens  %s", path, w, h, len(rows), tower.VisEmbed)
	return rows, w, h, nil
}

// projectRows is the mix forward: the stored projector, then one pole
// normalization of the whole sample. It does not write the slot table.
func projectRows(tab *visionTab, feats [][]float32, phi []float64) ([]slotRow, error) {
	raw := make([][]float32, len(feats))
	for i, f := range feats {
		y, err := tower.Map(tab.W, tab.D, tab.df, tab.meanF, tab.meanRow, f)
		if err != nil {
			return nil, err
		}
		raw[i] = y
	}
	raw, err := hptn.Rows(raw)
	if err != nil {
		return nil, err
	}
	rows := make([]slotRow, len(raw))
	for i := range raw {
		p := float32(0)
		if i < len(phi) {
			p = float32(phi[i])
		}
		rows[i] = slotRow{x: raw[i], phi: p}
	}
	return rows, nil
}

// channelMean is the mean of each RGB channel in one decoded tubelet.
// A padded time slot is zero on every channel, so it does not change the ratio.
func channelMean(f []float32) (r, g, b float32) {
	const pt, ph, pw, c = 2, 8, 8, 3
	if len(f) < pt*ph*pw*c {
		return 0, 0, 0
	}
	var sr, sg, sb float64
	n := 0
	e := 0
	for t := 0; t < pt; t++ {
		for y := 0; y < ph; y++ {
			for x := 0; x < pw; x++ {
				sr += float64(f[e])
				sg += float64(f[e+1])
				sb += float64(f[e+2])
				n++
				e += c
			}
		}
	}
	if n == 0 {
		return 0, 0, 0
	}
	inv := 1 / float64(n)
	return float32(sr * inv), float32(sg * inv), float32(sb * inv)
}

// readColor writes each tubelet's channel means along the red, green, and
// blue embedding rows. The cochain carries the color; those rows are the
// directions the language model already uses for the words. A black tubelet
// keeps the cochain. The same means arm steerColor for this turn.
func (m *Model) readColor(rows []slotRow, feats [][]float32, rms float64) {
	m.chromaOn = false
	if len(rows) == 0 || len(feats) != len(rows) {
		return
	}
	er, okR := m.wordRowSum("red", "Red")
	eg, okG := m.wordRowSum("green", "Green")
	eb, okB := m.wordRowSum("blue", "Blue")
	if !okR || !okG || !okB {
		logf("image color map  missing a color word row")
		return
	}
	var sr, sg, sb float64
	n := 0
	for i := range rows {
		r, g, b := channelMean(feats[i])
		y := make([]float32, m.D)
		for j := 0; j < m.D; j++ {
			y[j] = r*er[j] + g*eg[j] + b*eb[j]
		}
		var ss float64
		for _, v := range y {
			ss += float64(v) * float64(v)
		}
		if ss == 0 || rms <= 0 {
			continue
		}
		sc := float32(rms / math.Sqrt(ss/float64(len(y))))
		for j := range y {
			y[j] *= sc
		}
		rows[i].x = y
		sr += float64(r)
		sg += float64(g)
		sb += float64(b)
		n++
	}
	if n == 0 {
		return
	}
	inv := 1 / float64(n)
	m.chroma = [3]float32{float32(sr * inv), float32(sg * inv), float32(sb * inv)}
	m.chromaOn = true
	logf("image color map  %d tokens  r %.3f g %.3f b %.3f", n, m.chroma[0], m.chroma[1], m.chroma[2])
}

// steerColor runs when the next token is already a color word. The cochain
// channel picks red, green, or blue and the spelling (space, capital) stays.
// Any other token is left alone. Putting the color row on the final hidden
// state repeats that one word, because the tied-head dot is about a thousand
// nats.
func (m *Model) steerColor(lg []float32) {
	if m == nil || !m.chromaOn || m.tok == nil || len(lg) == 0 {
		return
	}
	bestID := 0
	best := float32(math.Inf(-1))
	for i, v := range lg {
		if v > best {
			best, bestID = v, i
		}
	}
	if math.IsInf(float64(best), 0) {
		return
	}
	piece := m.tok.Decode([]int{bestID}, true)
	lead, body, fam, ok := colorPiece(piece)
	if !ok {
		return
	}
	want := chromaFamily(m.chroma)
	if fam == want {
		return
	}
	swapped := lead + matchCase(body, colorName[want])
	id, ok := m.oneWord(swapped)
	if !ok || id == bestID || id < 0 || id >= len(lg) {
		return
	}
	lg[id] = best + 1
	logf("image color word  %q -> %q", piece, swapped)
}

var colorName = []string{"red", "green", "blue"}

func chromaFamily(c [3]float32) int {
	r, g, b := c[0], c[1], c[2]
	if g > r && g >= b {
		return 1
	}
	if b > r && b > g {
		return 2
	}
	return 0
}

// colorPiece reports a red, green, blue, or yellow word. fam 3 is yellow,
// which is not a cochain channel. Leading spaces stay on lead.
func colorPiece(piece string) (lead, body string, fam int, ok bool) {
	i := 0
	for i < len(piece) && piece[i] == ' ' {
		i++
	}
	lead, body = piece[:i], piece[i:]
	switch strings.ToLower(body) {
	case "red":
		fam = 0
	case "green":
		fam = 1
	case "blue":
		fam = 2
	case "yellow":
		fam = 3
	default:
		return "", "", 0, false
	}
	return lead, body, fam, true
}

func matchCase(body, name string) string {
	if body == strings.ToUpper(body) && body != strings.ToLower(body) {
		return strings.ToUpper(name)
	}
	if body != strings.ToLower(body) {
		return strings.ToUpper(name[:1]) + name[1:]
	}
	return name
}

func (m *Model) oneWord(piece string) (int, bool) {
	if m == nil || m.tok == nil || piece == "" {
		return 0, false
	}
	id := m.tok.ID(piece)
	if id >= 0 && m.tok.Decode([]int{id}, true) == piece {
		return id, true
	}
	enc := m.tok.Encode(piece, false)
	if len(enc) == 1 && m.tok.Decode(enc, true) == piece {
		return enc[0], true
	}
	return 0, false
}

func (m *Model) wordRowSum(words ...string) ([]float32, bool) {
	var acc []float32
	n := 0
	for _, w := range words {
		row, ok := m.wordRow(w)
		if !ok {
			continue
		}
		if acc == nil {
			acc = make([]float32, len(row))
		}
		for i, v := range row {
			acc[i] += v
		}
		n++
	}
	return acc, n > 0
}

func (m *Model) wordRow(word string) ([]float32, bool) {
	if m == nil || m.tok == nil || m.D < 1 {
		return nil, false
	}
	id := m.tok.ID(word)
	if id < 0 {
		ids := m.tok.Encode(word, false)
		if len(ids) != 1 {
			return nil, false
		}
		id = ids[0]
	}
	raw, err := m.embRows([]int{id})
	if err != nil || len(raw[id]) != m.D {
		return nil, false
	}
	return append([]float32(nil), raw[id]...), true
}

// textRowRMS is the rms of the text rows recorded beside the old fit.
// It is a scale for the residual. The projector weights are not read.
func textRowRMS(path, prefix string) (float64, error) {
	t, err := readNamed(path, func(n string) bool { return n == prefix+".rms" })
	if err != nil {
		return 0, err
	}
	r, err := stF32(t, prefix+".rms", 1)
	if err != nil {
		return 0, err
	}
	if r[0] <= 0 {
		return 0, fmt.Errorf("%s.rms is %g", prefix, r[0])
	}
	return float64(r[0]), nil
}

// installCochain writes one row per token at base. span > 0 clears that
// many ids; span 0 clears every id at or past base. The feature occupies
// the leading channels. The sample is then scaled to rms.
func (m *Model) installCochain(d int, rms float64, feats [][]float32, phi []float64, base, span int) ([]int, error) {
	rows, err := m.cochainRows(d, rms, feats, phi)
	if err != nil {
		return nil, err
	}
	return m.installRows(rows, base, span)
}

// cochainRows is the scaled layer-0 state. It does not write the slot table.
func (m *Model) cochainRows(d int, rms float64, feats [][]float32, phi []float64) ([]slotRow, error) {
	raw := make([][]float32, len(feats))
	for i, f := range feats {
		if len(f) > d || d < 1 {
			return nil, fmt.Errorf("cochain width %d, residual %d", len(f), d)
		}
		y := make([]float32, d)
		copy(y, f)
		raw[i] = y
	}
	scaleSample(raw, rms)
	rows := make([]slotRow, len(raw))
	for i := range raw {
		p := float32(0)
		if i < len(phi) {
			p = float32(phi[i])
		}
		rows[i] = slotRow{x: raw[i], phi: p}
	}
	return rows, nil
}

// installRows writes rows at base. span > 0 clears that many ids; span 0
// clears every id at or past base.
func (m *Model) installRows(rows []slotRow, base, span int) ([]int, error) {
	if span > 0 {
		m.dropRange(base, span)
	} else {
		m.dropFrom(base)
	}
	ids := make([]int, len(rows))
	for i, row := range rows {
		id := base + i
		m.slots[id] = row
		ids[i] = id
	}
	if m.gpu != nil {
		m.gpu.kv = nil
	}
	return ids, nil
}

// projectSlots maps tower features through the stored projector and installs
// them at base. span > 0 clears that many ids; span 0 clears every id at or
// past base. The phase on each feature is already the decoded seed angle.
// The row is the projector output brought to the stored embedding rms. A flat
// colour sits outside the fit and would otherwise land tens of times too large.
func (m *Model) projectSlots(tab *visionTab, feats [][]float32, phi []float64, base, span int) ([]int, error) {
	if span > 0 {
		m.dropRange(base, span)
	} else {
		m.dropFrom(base)
	}
	rows := make([][]float32, len(feats))
	for i, f := range feats {
		y, err := tower.Map(tab.W, tab.D, tab.df, tab.meanF, tab.meanRow, f)
		if err != nil {
			return nil, err
		}
		rows[i] = y
	}
	scaleSample(rows, tab.rms)
	ids := make([]int, len(rows))
	for i := range rows {
		p := float32(0)
		if i < len(phi) {
			p = float32(phi[i])
		}
		id := base + i
		m.slots[id] = slotRow{x: rows[i], phi: p}
		ids[i] = id
	}
	if m.gpu != nil {
		m.gpu.kv = nil
	}
	return ids, nil
}

func (m *Model) dropRange(base, n int) {
	if m.slots == nil {
		m.slots = map[int]slotRow{}
		return
	}
	for id := range m.slots {
		if id >= base && id < base+n {
			delete(m.slots, id)
		}
	}
}

func (m *Model) dropFrom(base int) {
	if m.slots == nil {
		m.slots = map[int]slotRow{}
		return
	}
	for id := range m.slots {
		if id >= base {
			delete(m.slots, id)
		}
	}
}

// scaleSample multiplies every row by one factor so the sample rms is target.
// Relative differences inside the sample stay put.
func scaleSample(rows [][]float32, target float64) {
	if target <= 0 || len(rows) == 0 {
		return
	}
	var ss float64
	var n int
	for _, row := range rows {
		for _, v := range row {
			ss += float64(v) * float64(v)
			n++
		}
	}
	if n == 0 || ss == 0 {
		return
	}
	sc := float32(target / math.Sqrt(ss/float64(n)))
	for _, row := range rows {
		for i := range row {
			row[i] *= sc
		}
	}
}

// isSlot reports whether id is an installed image token.
func (m *Model) isSlot(id int) bool {
	_, ok := m.slots[id]
	return ok
}

// onePiece is a vocabulary id that decodes back to piece. Encode splits
// these markers, so the frame has to emit the id itself.
func (m *Model) onePiece(piece string) (int, bool) {
	if m.tok == nil {
		return 0, false
	}
	id := m.tok.ID(piece)
	if id < 0 || m.tok.Decode([]int{id}, true) != piece {
		return 0, false
	}
	return id, true
}

// gemmaPieces is the Gemma image turn. ok is false when any marker is missing
// or is more than one id.
func (m *Model) gemmaPieces() (turn, eturn, boi, img, eoi int, ok bool) {
	var okT, okE, okB, okI, okO bool
	turn, okT = m.onePiece("<|turn>")
	eturn, okE = m.onePiece("<turn|>")
	boi, okB = m.onePiece("<|image>")
	img, okI = m.onePiece("<|image|>")
	eoi, okO = m.onePiece("<image|>")
	ok = okT && okE && okB && okI && okO
	return
}

// gemmaImage reports that an image turn is the Gemma frame.
func (m *Model) gemmaImage() bool {
	_, _, _, _, _, ok := m.gemmaPieces()
	return ok
}

// gemmaImageIDs is the measured image turn. n copies of <|image|> share one
// id; the step reads imgRows by occurrence. There is no bos and no system turn.
func (m *Model) gemmaImageIDs(user string, n int) ([]int, bool) {
	turn, eturn, boi, img, eoi, ok := m.gemmaPieces()
	if !ok || n < 1 {
		return nil, false
	}
	ids := make([]int, 0, n+16)
	ids = append(ids, turn)
	ids = append(ids, m.pieces("user\n\n")...)
	ids = append(ids, boi)
	for i := 0; i < n; i++ {
		ids = append(ids, img)
	}
	ids = append(ids, eoi)
	ids = append(ids, m.pieces("\n\n"+user)...)
	ids = append(ids, eturn)
	ids = append(ids, m.pieces("\n")...)
	ids = append(ids, turn)
	ids = append(ids, m.pieces("model\n")...)
	return ids, true
}

// installImageFrame keeps the scaled cochain on <|image|>, one row per copy.
func (m *Model) installImageFrame(path string) (int, error) {
	rows, _, _, err := m.encodeImage(path)
	if err != nil {
		return 0, err
	}
	_, _, _, img, _, ok := m.gemmaPieces()
	if !ok {
		return 0, fmt.Errorf("image frame is missing its markers")
	}
	m.dropRange(m.Vocab, visionSlots)
	m.imgID = img
	m.imgRows = rows
	if m.gpu != nil {
		m.gpu.kv = nil
	}
	return len(rows), nil
}

// placeImageFrame replaces the last Llama user turn with the Gemma image turn.
// A prefix that is only the system turn is dropped: the measured frame has
// neither bos nor system. Anything else before that user header stays.
func (m *Model) placeImageFrame(ids []int, sys, user string, n int) ([]int, error) {
	frame, ok := m.gemmaImageIDs(strings.TrimSpace(user), n)
	if !ok {
		return nil, fmt.Errorf("image frame is missing its markers")
	}
	at := m.lastUserHeader(ids)
	if at < 0 {
		return frame, nil
	}
	if sameIDs(ids[:at], m.llamaSystemIDs(sys)) {
		return frame, nil
	}
	out := make([]int, 0, at+len(frame))
	out = append(out, ids[:at]...)
	out = append(out, frame...)
	return out, nil
}

// llamaSystemIDs is the bos and system turn that userIDs puts before the user header.
func (m *Model) llamaSystemIDs(sys string) []int {
	ids := m.userIDs(m.bos, sys, "", true)
	at := m.lastUserHeader(ids)
	if at < 0 {
		return nil
	}
	return ids[:at]
}

// lastUserHeader is the last <|start_header_id|>user in ids, or -1.
func (m *Model) lastUserHeader(ids []int) int {
	key := m.pieces("<|start_header_id|>user")
	if len(key) == 0 || len(key) > len(ids) {
		return -1
	}
	at := -1
	for i := 0; i+len(key) <= len(ids); i++ {
		if sameIDs(ids[i:i+len(key)], key) {
			at = i
		}
	}
	return at
}

// insertAfterImage puts slots after the image block's end marker.
func (m *Model) insertAfterImage(ids, slots []int) ([]int, error) {
	eoi, ok := m.onePiece("<image|>")
	if !ok {
		return nil, fmt.Errorf("could not find where the user text starts")
	}
	at := -1
	for i, id := range ids {
		if id == eoi {
			at = i + 1
		}
	}
	if at < 0 {
		return nil, fmt.Errorf("could not find where the user text starts")
	}
	out := make([]int, 0, len(ids)+len(slots))
	out = append(out, ids[:at]...)
	out = append(out, slots...)
	out = append(out, ids[at:]...)
	return out, nil
}

func sameIDs(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// visionAt is the layer-0 row for id. Repeated <|image|> ids take imgRows
// by occurrence. An occurrence past those rows is the vocabulary vector.
func (m *Model) visionAt(id, occ int) (slotRow, bool) {
	if m.imgID >= 0 && id == m.imgID && len(m.imgRows) > 0 {
		if occ >= 0 && occ < len(m.imgRows) {
			return m.imgRows[occ], true
		}
		return slotRow{}, false
	}
	sl, ok := m.slots[id]
	return sl, ok
}

// imageOcc counts img in prev and in ids[:i]. A negative img counts nothing,
// so token 0 is not an image on a model that has not installed a frame.
func imageOcc(prev, ids []int, img, i int) int {
	if img < 0 {
		return 0
	}
	n := 0
	for _, id := range prev {
		if id == img {
			n++
		}
	}
	if i > len(ids) {
		i = len(ids)
	}
	if i < 0 {
		i = 0
	}
	for _, id := range ids[:i] {
		if id == img {
			n++
		}
	}
	return n
}
