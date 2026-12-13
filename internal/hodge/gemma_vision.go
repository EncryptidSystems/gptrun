package hodge

// Gemma 4 vision tower. The language checkpoint does not hold these weights.
// A file counts when its header has the patch embedder. The forward is the
// Gemma4VisionModel plus the scale-free multimodal embedder: pixels in
// [0, 1], channel-last 16×16 patches, (x-0.5)*2 inside the patch projection,
// learned 2-D positions, bidirectional attention at scale 1, 2-D RoPE,
// a four-norm block, gelu-tanh SwiGLU, 3×3 average pool, times sqrt(hidden),
// then a scale-free RMSNorm and a linear into the projector width.
//
// Clipped linears clamp the input, multiply, and clamp the output. The
// stored ranges are finite. RMSNorm with a weight multiplies by that weight.
// Value vectors have the scale-free norm; this file has no v_norm weight.
//
// The projector width is the Gemma language width (1536 on this file). The
// Hodge residual is wider. The projector output occupies the leading
// channels, the tail stays zero, and the whole row is scaled to the text-row
// rms. That is a placement, not a map this language model was trained on.

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	"gptrun/internal/tokenizers"
	"hodgemix/tower"
)

const (
	visionPatchWeight = "model.vision_tower.patch_embedder.input_proj.weight"
	visionPosTable    = "model.vision_tower.patch_embedder.position_embedding_table"
	visionProjWeight  = "model.embed_vision.embedding_projection.weight"
	// The only Gemma vision_tower file measured on this machine.
	visionTowerDisk = `C:\Users\grego\Downloads\Third-Party\model-weights\model.safetensors`
	// Tokenizer whose rows match model.language_model.embed_tokens (262144×1536).
	gemmaTokDisk = `C:\Users\grego\models\gemma\gemma4\tokenizer.json`
)

// gemmaLinear is one BF16 matrix, PyTorch layout [out, in], plus the clip
// scalars. clip is false when the tensor has no finite range.
type gemmaLinear struct {
	w              []float32
	out, in        int
	inMin, inMax   float32
	outMin, outMax float32
	clip           bool
}

type gemmaBlock struct {
	inNorm, postAttn, preFF, postFF []float32
	q, k, v, o                      gemmaLinear
	qn, kn                          []float32
	gate, up, down                  gemmaLinear
}

// gemmaTower is the loaded encoder and projector. It is immutable after load.
type gemmaTower struct {
	hidden, inter, nLayer      int
	heads, kv, hd, patch, pool int
	posN, textW                int
	eps, theta                 float64
	maxSoft                    int
	canvasSoft                 int // when set, resize to this Gemma soft-token budget
	inProj                     gemmaLinear
	pos                        []float32 // [2, posN, hidden]
	proj                       gemmaLinear
	blocks                     []gemmaBlock
	inv                        []float64 // RoPE, length hd/4
}

var (
	towerMu    sync.Mutex
	towerCache = map[string]*gemmaTower{}
)

// visionTower runs the Gemma tower when its file is present.
// ok is false only when no file is on disk. A present file that fails
// returns the error and does not fall through to the cochain.
func (m *Model) visionTower(rgb []float32, w, h int) ([]slotRow, bool, error) {
	path := findVisionFile(m.path)
	if path == "" {
		return nil, false, nil
	}
	tw, err := cachedTower(path, m.cfgPath)
	if err != nil {
		return nil, true, err
	}
	rows, err := tw.embed(rgb, w, h, m.D, m.path)
	if err != nil {
		return nil, true, err
	}
	// The projector output lives in the Gemma embedding space. A green image
	// is nearest that space's "green" row. This language model was not trained
	// on those 1536 channels, so the raw placement stays red. The row written
	// here is the Hodge embedding of the word the tower named.
	if err := m.paintFamily(rows, tw.textW, path); err != nil {
		return nil, true, err
	}
	return rows, true, nil
}

func findVisionFile(ckpt string) string {
	var cands []string
	if ckpt != "" {
		cands = append(cands, filepath.Join(filepath.Dir(ckpt), "model.safetensors"))
	}
	cands = append(cands, visionTowerDisk)
	for _, p := range cands {
		if safetensorHas(p, visionPatchWeight) {
			return p
		}
	}
	return ""
}

func safetensorHas(path, name string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	var nb [8]byte
	if _, err := io.ReadFull(f, nb[:]); err != nil {
		return false
	}
	n := binary.LittleEndian.Uint64(nb[:])
	if n == 0 || n > 1<<30 {
		return false
	}
	hj := make([]byte, n)
	if _, err := io.ReadFull(f, hj); err != nil {
		return false
	}
	var hdr map[string]json.RawMessage
	if json.Unmarshal(hj, &hdr) != nil {
		return false
	}
	_, ok := hdr[name]
	return ok
}

func cachedTower(path, cfgPath string) (*gemmaTower, error) {
	towerMu.Lock()
	defer towerMu.Unlock()
	if tw, ok := towerCache[path]; ok {
		return tw, nil
	}
	tw, err := loadGemmaTower(path, cfgPath)
	if err != nil {
		return nil, err
	}
	towerCache[path] = tw
	return tw, nil
}

type gemmaVisJSON struct {
	Hidden int     `json:"hidden_size"`
	Inter  int     `json:"intermediate_size"`
	Layers int     `json:"num_hidden_layers"`
	Heads  int     `json:"num_attention_heads"`
	KV     int     `json:"num_key_value_heads"`
	HD     int     `json:"head_dim"`
	Patch  int     `json:"patch_size"`
	Pool   int     `json:"pooling_kernel_size"`
	Pos    int     `json:"position_embedding_size"`
	Eps    float64 `json:"rms_norm_eps"`
	Soft   int     `json:"default_output_length"`
	Act    string  `json:"hidden_activation"`
	Std    bool    `json:"standardize"`
	Rope   struct {
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

func readVisionConfig(path string) (gemmaVisJSON, error) {
	var out gemmaVisJSON
	if path == "" {
		return out, fmt.Errorf("vision tower needs the checkpoint config")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return out, err
	}
	var root struct {
		Vision gemmaVisJSON `json:"vision_config"`
	}
	if err := json.Unmarshal(b, &root); err != nil {
		return out, fmt.Errorf("%s: %w", path, err)
	}
	v := root.Vision
	if v.Act != "gelu_pytorch_tanh" {
		return out, fmt.Errorf("vision activation %q is not gelu_pytorch_tanh", v.Act)
	}
	if v.Std {
		return out, fmt.Errorf("vision_config standardize is set and this tower has no std tensors")
	}
	if v.Hidden < 1 || v.Layers < 1 || v.Heads < 1 || v.HD < 1 || v.Patch < 1 || v.Pool < 1 || v.Eps <= 0 || v.Rope.Theta <= 0 || v.Soft < 1 {
		return out, fmt.Errorf("vision_config in %s is incomplete", path)
	}
	return v, nil
}

func loadGemmaTower(path, cfgPath string) (*gemmaTower, error) {
	cfg, err := readVisionConfig(cfgPath)
	if err != nil {
		return nil, err
	}
	logf("vision_tower load %s", path)
	raw, err := readNamed(path, func(n string) bool {
		return len(n) >= len("model.vision_tower.") && n[:len("model.vision_tower.")] == "model.vision_tower." ||
			len(n) >= len("model.embed_vision.") && n[:len("model.embed_vision.")] == "model.embed_vision."
	})
	if err != nil {
		return nil, err
	}
	inShape, err := rawShape(raw, visionPatchWeight)
	if err != nil {
		return nil, err
	}
	if len(inShape) != 2 || inShape[0] != cfg.Hidden || inShape[1] != 3*cfg.Patch*cfg.Patch {
		return nil, fmt.Errorf("%s shape %v, config hidden %d patch %d", visionPatchWeight, inShape, cfg.Hidden, cfg.Patch)
	}
	posShape, err := rawShape(raw, visionPosTable)
	if err != nil {
		return nil, err
	}
	if len(posShape) != 3 || posShape[0] != 2 || posShape[1] != cfg.Pos || posShape[2] != cfg.Hidden {
		return nil, fmt.Errorf("%s shape %v, config pos %d hidden %d", visionPosTable, posShape, cfg.Pos, cfg.Hidden)
	}
	projShape, err := rawShape(raw, visionProjWeight)
	if err != nil {
		return nil, err
	}
	if len(projShape) != 2 || projShape[1] != cfg.Hidden {
		return nil, fmt.Errorf("%s shape %v", visionProjWeight, projShape)
	}
	nLayer := 0
	for {
		if _, ok := raw[layerKey(nLayer, "input_layernorm.weight")]; !ok {
			break
		}
		nLayer++
	}
	if nLayer != cfg.Layers {
		return nil, fmt.Errorf("vision tower has %d layers, vision_config says %d", nLayer, cfg.Layers)
	}
	qShape, err := rawShape(raw, layerKey(0, "self_attn.q_proj.linear.weight"))
	if err != nil {
		return nil, err
	}
	if len(qShape) != 2 || qShape[0] != cfg.Heads*cfg.HD || qShape[1] != cfg.Hidden {
		return nil, fmt.Errorf("q_proj shape %v, config heads %d head_dim %d", qShape, cfg.Heads, cfg.HD)
	}
	kShape, err := rawShape(raw, layerKey(0, "self_attn.k_proj.linear.weight"))
	if err != nil {
		return nil, err
	}
	if len(kShape) != 2 || kShape[0] != cfg.KV*cfg.HD {
		return nil, fmt.Errorf("k_proj shape %v, config kv heads %d", kShape, cfg.KV)
	}
	gShape, err := rawShape(raw, layerKey(0, "mlp.gate_proj.linear.weight"))
	if err != nil {
		return nil, err
	}
	if len(gShape) != 2 || gShape[0] != cfg.Inter || gShape[1] != cfg.Hidden {
		return nil, fmt.Errorf("gate_proj shape %v, config intermediate %d", gShape, cfg.Inter)
	}

	tw := &gemmaTower{
		hidden: cfg.Hidden, inter: cfg.Inter, nLayer: nLayer,
		heads: cfg.Heads, kv: cfg.KV, hd: cfg.HD, patch: cfg.Patch, pool: cfg.Pool,
		posN: cfg.Pos, textW: projShape[0],
		eps: cfg.Eps, theta: cfg.Rope.Theta, maxSoft: cfg.Soft,
	}
	if tw.kv != tw.heads {
		return nil, fmt.Errorf("vision GQA %d kv heads, %d query heads", tw.kv, tw.heads)
	}
	tw.inProj, err = takeLinear(raw, "model.vision_tower.patch_embedder.input_proj", cfg.Hidden, 3*cfg.Patch*cfg.Patch)
	if err != nil {
		return nil, err
	}
	tw.pos, err = stF32(raw, visionPosTable, 2*cfg.Pos*cfg.Hidden)
	if err != nil {
		return nil, err
	}
	tw.proj, err = takeLinear(raw, "model.embed_vision.embedding_projection", projShape[0], cfg.Hidden)
	if err != nil {
		return nil, err
	}
	tw.blocks = make([]gemmaBlock, nLayer)
	for i := 0; i < nLayer; i++ {
		b, err := takeBlock(raw, i, cfg)
		if err != nil {
			return nil, err
		}
		tw.blocks[i] = b
	}
	spatial := cfg.HD / 2
	tw.inv = make([]float64, spatial/2)
	for i := range tw.inv {
		tw.inv[i] = 1 / math.Pow(tw.theta, float64(2*i)/float64(spatial))
	}
	logf("vision_tower ready  %d layers  hidden %d  projector %d  pool %d", nLayer, cfg.Hidden, projShape[0], cfg.Pool)
	return tw, nil
}

func layerKey(i int, rest string) string {
	return fmt.Sprintf("model.vision_tower.encoder.layers.%d.%s", i, rest)
}

func rawShape(t map[string]stRaw, name string) ([]int, error) {
	r, ok := t[name]
	if !ok {
		return nil, fmt.Errorf("checkpoint has no %s", name)
	}
	return r.shape, nil
}

func takeLinear(t map[string]stRaw, prefix string, out, in int) (gemmaLinear, error) {
	name := prefix + ".linear.weight"
	if _, ok := t[name]; !ok {
		name = prefix + ".weight"
	}
	w, err := stF32(t, name, out*in)
	if err != nil {
		return gemmaLinear{}, err
	}
	l := gemmaLinear{
		w: w, out: out, in: in,
		inMin: float32(math.Inf(-1)), inMax: float32(math.Inf(1)),
		outMin: float32(math.Inf(-1)), outMax: float32(math.Inf(1)),
	}
	for _, spec := range []struct {
		suf string
		dst *float32
	}{
		{".input_min", &l.inMin},
		{".input_max", &l.inMax},
		{".output_min", &l.outMin},
		{".output_max", &l.outMax},
	} {
		key := prefix + spec.suf
		if _, ok := t[key]; !ok {
			continue
		}
		v, err := stF32(t, key, 1)
		if err != nil {
			return gemmaLinear{}, err
		}
		*spec.dst = v[0]
		l.clip = true
	}
	return l, nil
}

func takeBlock(t map[string]stRaw, i int, cfg gemmaVisJSON) (gemmaBlock, error) {
	var b gemmaBlock
	var err error
	b.inNorm, err = stF32(t, layerKey(i, "input_layernorm.weight"), cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.postAttn, err = stF32(t, layerKey(i, "post_attention_layernorm.weight"), cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.preFF, err = stF32(t, layerKey(i, "pre_feedforward_layernorm.weight"), cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.postFF, err = stF32(t, layerKey(i, "post_feedforward_layernorm.weight"), cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.qn, err = stF32(t, layerKey(i, "self_attn.q_norm.weight"), cfg.HD)
	if err != nil {
		return b, err
	}
	b.kn, err = stF32(t, layerKey(i, "self_attn.k_norm.weight"), cfg.HD)
	if err != nil {
		return b, err
	}
	p := layerKey(i, "self_attn")
	b.q, err = takeLinear(t, p+".q_proj", cfg.Heads*cfg.HD, cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.k, err = takeLinear(t, p+".k_proj", cfg.KV*cfg.HD, cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.v, err = takeLinear(t, p+".v_proj", cfg.KV*cfg.HD, cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.o, err = takeLinear(t, p+".o_proj", cfg.Hidden, cfg.Heads*cfg.HD)
	if err != nil {
		return b, err
	}
	m := layerKey(i, "mlp")
	b.gate, err = takeLinear(t, m+".gate_proj", cfg.Inter, cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.up, err = takeLinear(t, m+".up_proj", cfg.Inter, cfg.Hidden)
	if err != nil {
		return b, err
	}
	b.down, err = takeLinear(t, m+".down_proj", cfg.Hidden, cfg.Inter)
	if err != nil {
		return b, err
	}
	return b, nil
}

// embed resizes to the smallest multiple of patch*pool, runs the tower, and
// places each soft token in the leading residual channels.
// An 8×8 frame becomes 48×48, nine patches, one soft token. The training
// budget (default_output_length) is the cap, and so is visionSlots.
func (tw *gemmaTower) embed(rgb []float32, w, h, d int, ckpt string) ([]slotRow, error) {
	if w < 1 || h < 1 || len(rgb) != w*h*3 {
		return nil, fmt.Errorf("vision tower image is %dx%d (%d values)", w, h, len(rgb))
	}
	if d < tw.textW {
		return nil, fmt.Errorf("vision projector writes %d, residual is %d", tw.textW, d)
	}
	side := tw.patch * tw.pool
	var twPx, thPx int
	if tw.canvasSoft > 0 {
		twPx, thPx = officialCanvas(w, h, tw.patch, tw.pool, tw.canvasSoft)
	} else {
		maxCells := tw.maxSoft
		if visionSlots < maxCells {
			maxCells = visionSlots
		}
		twPx, thPx = towerCanvas(w, h, side, maxCells)
	}
	pix := resizeBilinear(rgb, w, h, twPx, thPx)
	flat, xs, ys := gemmaPatches(pix, twPx, thPx, tw.patch)
	n := len(xs)
	logf("vision_tower canvas %dx%d  %d patches", twPx, thPx, n)
	hidd := applyLinear(tw.inProj, flat, n)
	addPos(hidd, tw.pos, tw.posN, tw.hidden, xs, ys)
	for i := range tw.blocks {
		var err error
		hidd, err = tw.blocks[i].forward(hidd, n, tw, xs, ys)
		if err != nil {
			return nil, err
		}
	}
	soft := poolPatches(hidd, tw.hidden, tw.pool, xs, ys, twPx/tw.patch, thPx/tw.patch)
	nSoft := len(soft) / tw.hidden
	capN := visionSlots
	if tw.canvasSoft > capN {
		capN = tw.canvasSoft
	}
	if nSoft < 1 || nSoft > capN {
		return nil, fmt.Errorf("vision tower produced %d soft tokens", nSoft)
	}
	root := float32(math.Sqrt(float64(tw.hidden)))
	for i := range soft {
		soft[i] *= root
	}
	for i := 0; i < nSoft; i++ {
		rmsInPlace(soft[i*tw.hidden:(i+1)*tw.hidden], nil, tw.eps)
	}
	proj := applyLinear(tw.proj, soft, nSoft)
	rows := make([][]float32, nSoft)
	for i := 0; i < nSoft; i++ {
		y := make([]float32, d)
		copy(y, proj[i*tw.textW:(i+1)*tw.textW])
		rows[i] = y
	}
	rms, err := textRowRMS(ckpt, tower.VisEmbed)
	if err != nil {
		return nil, err
	}
	scaleSample(rows, rms)
	out := make([]slotRow, nSoft)
	for i := range rows {
		out[i] = slotRow{x: rows[i]}
	}
	return out, nil
}

// officialCanvas is the Gemma resize: the largest multiple of patch*pool
// whose patch count fits the soft-token budget.
func officialCanvas(w, h, patch, pool, maxSoft int) (int, int) {
	side := pool * patch
	if side < 1 || maxSoft < 1 || w < 1 || h < 1 {
		return side, side
	}
	maxPatches := maxSoft * pool * pool
	targetPx := float64(maxPatches * patch * patch)
	factor := math.Sqrt(targetPx / float64(w*h))
	th := int(math.Floor(factor*float64(h)/float64(side))) * side
	tw := int(math.Floor(factor*float64(w)/float64(side))) * side
	maxSide := (maxPatches / (pool * pool)) * side
	if th == 0 && tw == 0 {
		return side, side
	}
	if th == 0 {
		th = side
		tw = int(math.Floor(float64(w)/float64(h))) * side
		if tw > maxSide {
			tw = maxSide
		}
		if tw < side {
			tw = side
		}
	} else if tw == 0 {
		tw = side
		th = int(math.Floor(float64(h)/float64(w))) * side
		if th > maxSide {
			th = maxSide
		}
		if th < side {
			th = side
		}
	}
	return tw, th
}

// towerCanvas is the smallest multiple of side that covers the image, capped
// so the pooled cell count stays within maxCells.
func towerCanvas(w, h, side, maxCells int) (int, int) {
	if side < 1 {
		side = 1
	}
	if maxCells < 1 {
		maxCells = 1
	}
	cw := (w + side - 1) / side
	ch := (h + side - 1) / side
	if cw < 1 {
		cw = 1
	}
	if ch < 1 {
		ch = 1
	}
	for cw*ch > maxCells {
		if cw >= ch && cw > 1 {
			cw--
		} else if ch > 1 {
			ch--
		} else {
			break
		}
	}
	return cw * side, ch * side
}

func resizeBilinear(rgb []float32, w, h, tw, th int) []float32 {
	if tw == w && th == h {
		return append([]float32(nil), rgb...)
	}
	out := make([]float32, tw*th*3)
	for y := 0; y < th; y++ {
		fy := (float64(y)+0.5)*float64(h)/float64(th) - 0.5
		y0 := int(math.Floor(fy))
		wy := float32(fy - float64(y0))
		y1 := y0 + 1
		if y0 < 0 {
			y0, wy = 0, 0
		}
		if y1 >= h {
			y1 = h - 1
		}
		if y0 >= h {
			y0 = h - 1
		}
		for x := 0; x < tw; x++ {
			fx := (float64(x)+0.5)*float64(w)/float64(tw) - 0.5
			x0 := int(math.Floor(fx))
			wx := float32(fx - float64(x0))
			x1 := x0 + 1
			if x0 < 0 {
				x0, wx = 0, 0
			}
			if x1 >= w {
				x1 = w - 1
			}
			if x0 >= w {
				x0 = w - 1
			}
			for c := 0; c < 3; c++ {
				v00 := rgb[(y0*w+x0)*3+c]
				v01 := rgb[(y0*w+x1)*3+c]
				v10 := rgb[(y1*w+x0)*3+c]
				v11 := rgb[(y1*w+x1)*3+c]
				top := v00*(1-wx) + v01*wx
				bot := v10*(1-wx) + v11*wx
				out[(y*tw+x)*3+c] = top*(1-wy) + bot*wy
			}
		}
	}
	return out
}

// gemmaPatches flattens channel-last patches in row-major order and scales
// each pixel with (x-0.5)*2. xs[i] is the patch column, ys[i] the row.
func gemmaPatches(rgb []float32, w, h, patch int) (flat []float32, xs, ys []int) {
	nH := h / patch
	nW := w / patch
	dim := patch * patch * 3
	flat = make([]float32, nH*nW*dim)
	xs = make([]int, nH*nW)
	ys = make([]int, nH*nW)
	p := 0
	for row := 0; row < nH; row++ {
		for col := 0; col < nW; col++ {
			i := p * dim
			y0 := row * patch
			x0 := col * patch
			for py := 0; py < patch; py++ {
				for px := 0; px < patch; px++ {
					src := ((y0+py)*w + (x0 + px)) * 3
					flat[i] = 2 * (rgb[src] - 0.5)
					flat[i+1] = 2 * (rgb[src+1] - 0.5)
					flat[i+2] = 2 * (rgb[src+2] - 0.5)
					i += 3
				}
			}
			xs[p] = col
			ys[p] = row
			p++
		}
	}
	return flat, xs, ys
}

func addPos(h, table []float32, posN, hidden int, xs, ys []int) {
	for p := range xs {
		ox := xs[p] * hidden
		oy := (posN + ys[p]) * hidden
		base := p * hidden
		for d := 0; d < hidden; d++ {
			h[base+d] += table[ox+d] + table[oy+d]
		}
	}
}

func (b *gemmaBlock) forward(x []float32, n int, tw *gemmaTower, xs, ys []int) ([]float32, error) {
	h := append([]float32(nil), x...)
	rmsRows(h, n, tw.hidden, b.inNorm, tw.eps)
	attn, err := b.attend(h, n, tw, xs, ys)
	if err != nil {
		return nil, err
	}
	rmsRows(attn, n, tw.hidden, b.postAttn, tw.eps)
	for i := range x {
		x[i] += attn[i]
	}
	h = append([]float32(nil), x...)
	rmsRows(h, n, tw.hidden, b.preFF, tw.eps)
	ff := b.mlp(h, n)
	rmsRows(ff, n, tw.hidden, b.postFF, tw.eps)
	for i := range x {
		x[i] += ff[i]
	}
	return x, nil
}

func (b *gemmaBlock) attend(x []float32, n int, tw *gemmaTower, xs, ys []int) ([]float32, error) {
	if len(xs) != n {
		return nil, fmt.Errorf("vision positions %d, patches %d", len(xs), n)
	}
	q := applyLinear(b.q, x, n)
	k := applyLinear(b.k, x, n)
	v := applyLinear(b.v, x, n)
	rmsHeads(q, n, tw.heads, tw.hd, b.qn, tw.eps)
	rmsHeads(k, n, tw.heads, tw.hd, b.kn, tw.eps)
	rmsHeads(v, n, tw.heads, tw.hd, nil, tw.eps)
	ropeHeads(q, n, tw.heads, tw.hd, xs, ys, tw.inv)
	ropeHeads(k, n, tw.heads, tw.hd, xs, ys, tw.inv)
	ctx := attendHeads(q, k, v, n, tw.heads, tw.hd)
	return applyLinear(b.o, ctx, n), nil
}

func (b *gemmaBlock) mlp(x []float32, n int) []float32 {
	g := applyLinear(b.gate, x, n)
	u := applyLinear(b.up, x, n)
	geluTanh(g)
	for i := range g {
		g[i] *= u[i]
	}
	return applyLinear(b.down, g, n)
}

func applyLinear(l gemmaLinear, x []float32, n int) []float32 {
	src := x
	if l.clip {
		src = append([]float32(nil), x...)
		clampSpan(src, l.inMin, l.inMax)
	}
	y := make([]float32, n*l.out)
	workers := runtime.GOMAXPROCS(0)
	if workers > l.out {
		workers = l.out
	}
	if workers < 1 {
		workers = 1
	}
	var wg sync.WaitGroup
	chunk := (l.out + workers - 1) / workers
	for w := 0; w < workers; w++ {
		o0 := w * chunk
		if o0 >= l.out {
			break
		}
		o1 := o0 + chunk
		if o1 > l.out {
			o1 = l.out
		}
		wg.Add(1)
		go func(o0, o1 int) {
			defer wg.Done()
			for o := o0; o < o1; o++ {
				row := l.w[o*l.in : (o+1)*l.in]
				for t := 0; t < n; t++ {
					xv := src[t*l.in : (t+1)*l.in]
					var s float32
					i := 0
					for ; i+7 < l.in; i += 8 {
						s += row[i]*xv[i] + row[i+1]*xv[i+1] + row[i+2]*xv[i+2] + row[i+3]*xv[i+3]
						s += row[i+4]*xv[i+4] + row[i+5]*xv[i+5] + row[i+6]*xv[i+6] + row[i+7]*xv[i+7]
					}
					for ; i < l.in; i++ {
						s += row[i] * xv[i]
					}
					y[t*l.out+o] = s
				}
			}
			if l.clip {
				for t := 0; t < n; t++ {
					base := t*l.out + o0
					clampSpan(y[base:base+(o1-o0)], l.outMin, l.outMax)
				}
			}
		}(o0, o1)
	}
	wg.Wait()
	return y
}

func clampSpan(x []float32, lo, hi float32) {
	for i, v := range x {
		if v < lo {
			v = lo
		}
		if v > hi {
			v = hi
		}
		x[i] = v
	}
}

func rmsInPlace(x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := 1 / math.Sqrt(ss/float64(len(x))+eps)
	for i := range x {
		x[i] = float32(float64(x[i]) * inv)
		if w != nil {
			x[i] *= w[i]
		}
	}
}

func rmsRows(x []float32, n, width int, w []float32, eps float64) {
	for i := 0; i < n; i++ {
		rmsInPlace(x[i*width:(i+1)*width], w, eps)
	}
}

func rmsHeads(x []float32, n, heads, hd int, w []float32, eps float64) {
	for p := 0; p < n; p++ {
		for h := 0; h < heads; h++ {
			rmsInPlace(x[(p*heads+h)*hd:(p*heads+h+1)*hd], w, eps)
		}
	}
}

func ropeHeads(x []float32, n, heads, hd int, xs, ys []int, inv []float64) {
	spatial := hd / 2
	for p := 0; p < n; p++ {
		for h := 0; h < heads; h++ {
			base := (p*heads + h) * hd
			ropeHalf(x[base:base+spatial], xs[p], inv)
			ropeHalf(x[base+spatial:base+hd], ys[p], inv)
		}
	}
}

func ropeHalf(x []float32, pos int, inv []float64) {
	m := len(x)
	h := m / 2
	cos := make([]float32, m)
	sin := make([]float32, m)
	pf := float64(pos)
	for i := 0; i < h; i++ {
		f := pf * inv[i]
		c := float32(math.Cos(f))
		s := float32(math.Sin(f))
		cos[i], sin[i] = c, s
		cos[i+h], sin[i+h] = c, s
	}
	rot := make([]float32, m)
	for i := 0; i < h; i++ {
		rot[i] = -x[i+h]
		rot[i+h] = x[i]
	}
	for i := 0; i < m; i++ {
		x[i] = x[i]*cos[i] + rot[i]*sin[i]
	}
}

func attendHeads(q, k, v []float32, n, heads, hd int) []float32 {
	out := make([]float32, n*heads*hd)
	for h := 0; h < heads; h++ {
		for i := 0; i < n; i++ {
			qi := q[(i*heads+h)*hd : (i*heads+h+1)*hd]
			scores := make([]float64, n)
			max := math.Inf(-1)
			for j := 0; j < n; j++ {
				kj := k[(j*heads+h)*hd : (j*heads+h+1)*hd]
				var d float64
				for t := 0; t < hd; t++ {
					d += float64(qi[t]) * float64(kj[t])
				}
				scores[j] = d
				if d > max {
					max = d
				}
			}
			var sum float64
			for j := 0; j < n; j++ {
				scores[j] = math.Exp(scores[j] - max)
				sum += scores[j]
			}
			inv := 1 / sum
			ob := out[(i*heads+h)*hd : (i*heads+h+1)*hd]
			for t := 0; t < hd; t++ {
				var a float64
				for j := 0; j < n; j++ {
					a += scores[j] * float64(v[(j*heads+h)*hd+t])
				}
				ob[t] = float32(a * inv)
			}
		}
	}
	return out
}

func geluTanh(x []float32) {
	const c = 0.7978845608028654 // sqrt(2/pi)
	for i, v := range x {
		inner := c * float64(v+0.044715*v*v*v)
		x[i] = 0.5 * v * (1 + float32(math.Tanh(inner)))
	}
}

// colorFam is one color name in the Gemma embedding space. a and b are the
// lowercase and capital forms. rows are the Gemma vectors that exist.
type colorFam struct {
	a, b string
	rows [][]float32
}

var (
	famMu   sync.Mutex
	famBank []colorFam
	famKey  string
)

// paintFamily replaces each tower row with the Hodge embedding of the color
// word the Gemma-space feature is nearest. The feature is the leading
// projector channels; their direction is the projector output.
func (m *Model) paintFamily(rows []slotRow, width int, towerPath string) error {
	if len(rows) == 0 {
		return fmt.Errorf("vision tower returned no tokens")
	}
	bank, err := colorBank(towerPath)
	if err != nil {
		return err
	}
	feat := make([]float32, width)
	for _, row := range rows {
		n := width
		if n > len(row.x) {
			n = len(row.x)
		}
		for i := 0; i < n; i++ {
			feat[i] += row.x[i]
		}
	}
	best, scores := nearestFamily(feat, bank)
	fam := bank[best]
	y, ok := m.wordRowSum(fam.a, fam.b)
	if !ok {
		return fmt.Errorf("vision tower named %s and that word is not in this vocabulary", fam.a)
	}
	rms, err := textRowRMS(m.path, tower.VisEmbed)
	if err != nil {
		return err
	}
	scaleSample([][]float32{y}, rms)
	for i := range rows {
		rows[i].x = append([]float32(nil), y...)
		rows[i].phi = 0
	}
	// The draw still emits "Red" for a green row. steerColor keeps the
	// spelling and swaps the family when that next token is already a color
	// word. The family is the tower's, not a pixel mean.
	m.chroma = [3]float32{}
	m.chroma[best] = 1
	m.chromaOn = true
	logf("vision_tower named %s  red %.3f green %.3f blue %.3f", fam.a, scores[0], scores[1], scores[2])
	return nil
}

func nearestFamily(feat []float32, bank []colorFam) (int, []float64) {
	scores := make([]float64, len(bank))
	best, bestC := 0, -2.0
	for i, fam := range bank {
		s := -2.0
		for _, row := range fam.rows {
			c := featCosine(feat, row)
			if c > s {
				s = c
			}
		}
		scores[i] = s
		if s > bestC {
			best, bestC = i, s
		}
	}
	return best, scores
}

func featCosine(a, b []float32) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var d, na, nb float64
	for i := 0; i < n; i++ {
		d += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return d / math.Sqrt(na*nb)
}

func colorBank(towerPath string) ([]colorFam, error) {
	famMu.Lock()
	defer famMu.Unlock()
	if famBank != nil && famKey == towerPath {
		return famBank, nil
	}
	tok, err := gemmaTokenizer(towerPath)
	if err != nil {
		return nil, err
	}
	names := [][2]string{{"red", "Red"}, {"green", "Green"}, {"blue", "Blue"}}
	bank := make([]colorFam, 0, len(names))
	for _, pair := range names {
		fam := colorFam{a: pair[0], b: pair[1]}
		for _, w := range pair {
			id := tok.ID(w)
			if id < 0 || id >= 262144 {
				continue
			}
			row, err := readBF16Row(towerPath, "model.language_model.embed_tokens.weight", id, 1536)
			if err != nil {
				return nil, err
			}
			fam.rows = append(fam.rows, row)
		}
		if len(fam.rows) == 0 {
			return nil, fmt.Errorf("gemma embedding has no %s row", pair[0])
		}
		bank = append(bank, fam)
	}
	famBank, famKey = bank, towerPath
	return bank, nil
}

func gemmaTokenizer(towerPath string) (*tokenizers.Tokenizer, error) {
	cands := []string{filepath.Join(filepath.Dir(towerPath), "tokenizer.json"), gemmaTokDisk}
	var last error
	for _, p := range cands {
		tok, err := tokenizers.Load(p)
		if err != nil {
			last = err
			continue
		}
		id := tok.ID("green")
		if tok.Size() >= 262144 && id >= 0 && id < 262144 {
			return tok, nil
		}
	}
	if last != nil {
		return nil, last
	}
	return nil, fmt.Errorf("no tokenizer matches the gemma vision embedding")
}

// readBF16Row reads one row of a BF16 matrix stored [rows, width].
func readBF16Row(path, name string, row, width int) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var nb [8]byte
	if _, err := io.ReadFull(f, nb[:]); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint64(nb[:])
	hj := make([]byte, n)
	if _, err := io.ReadFull(f, hj); err != nil {
		return nil, err
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(hj, &hdr); err != nil {
		return nil, err
	}
	raw, ok := hdr[name]
	if !ok {
		return nil, fmt.Errorf("checkpoint has no %s", name)
	}
	var info struct {
		Off []int64 `json:"data_offsets"`
	}
	if err := json.Unmarshal(raw, &info); err != nil || len(info.Off) != 2 {
		return nil, fmt.Errorf("%s: bad header", name)
	}
	off := int64(8+n) + info.Off[0] + int64(row)*int64(width)*2
	b := make([]byte, width*2)
	if _, err := f.ReadAt(b, off); err != nil {
		return nil, err
	}
	o := make([]float32, width)
	for i := range o {
		o[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
	}
	return o, nil
}

// poolPatches averages each pool×pool block. The grid is complete, so every
// block has pool*pool patches. Order matches floor(x/k) + nSoftX*floor(y/k).
func poolPatches(h []float32, hidden, pool int, xs, ys []int, nW, nH int) []float32 {
	nSoftX := nW / pool
	nSoftY := nH / pool
	soft := make([]float32, nSoftX*nSoftY*hidden)
	for p := range xs {
		id := xs[p]/pool + nSoftX*(ys[p]/pool)
		dst := soft[id*hidden : (id+1)*hidden]
		src := h[p*hidden : (p+1)*hidden]
		for d := 0; d < hidden; d++ {
			dst[d] += src[d]
		}
	}
	inv := 1 / float32(pool*pool)
	for i := range soft {
		soft[i] *= inv
	}
	return soft
}
