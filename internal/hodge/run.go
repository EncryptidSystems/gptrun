package hodge

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"gptrun/internal/agent"
	"gptrun/internal/catalog"
	"gptrun/internal/chatfmt"
	"gptrun/internal/mark"
	"gptrun/internal/rag"
	"gptrun/internal/tokenizers"
)

// Turn is one chat message.
// Ask is the person's question when Content has notes or a recalled basin
// in front of it. Empty means Content is the question.
// Think opens the analysis channel. It is set from /think.
type Turn struct {
	Role    string
	Content string
	Ask     string
	Think   bool
}

// Opt is the sampler. ConfigSample fills any of Temp and TopP the caller left unset
// from the checkpoint's generation_config. Temp 0 is greedy. TempSet and TopSet
// mark a value the caller chose, including a temperature of 0.
type Opt struct {
	N            int
	Temp         float64
	TopP         float64
	ConfigSample bool
	TempSet      bool
	TopSet       bool
	// Halt ends the turn when it reports true for the text so far. The stop
	// token is not fed, so the same dialog can generate the next token.
	Halt func(string) bool
	// Image is an image file for the last user turn. Its vision tokens go at
	// the start of that turn's text (the checkpoint needs bnzmix.embed_vision).
	Image string
	// Audio is a wav for the last user turn. Its tokens follow the image
	// range (the checkpoint needs bnzmix.embed_audio).
	Audio string
	// Thought hears the analysis channel of a reasoning checkpoint, as it is
	// written. The answer still goes to the emit callback.
	Thought func(string)
	// Think opens the analysis channel for this turn. It is set from /think.
	// A turn without it is the answer.
	Think bool
	// Memory is a file of passages ("---" between them) written into the
	// holonomy–eikonal field; what the field returns for the last user turn
	// goes in front of it (memfile.go).
	Memory string
}

type Model struct {
	name       string
	sys        string
	D, F, L    int
	H, KV, HD  int
	Vocab      int
	eps, theta float64
	act        string
	gemma      bool
	embedScale bool
	queryScale float64
	attnCap    float64
	finalCap   float64
	ropeScale  int
	ropeFactor float64
	ropeLow    float64
	ropeHigh   float64
	ropeOrig   float64
	temp, topP float64
	embed      []byte
	final      []float32
	layers     []layer
	freq       []float64
	gpu        *gpuRT
	host       *hostRT
	tok        *tokenizers.Tokenizer
	tokPath    string
	tokCfg     string
	cfgPath    string // checkpoint config; the vision tower reads vision_config
	bos        []int
	stop       map[int]bool
	kind       chatfmt.Kind
	reason     bool            // the tokenizer has the analysis channel
	think      bool            // this turn was /think
	direct     bool            // this turn opens the answer channel
	moe        bool            // every layer's feed-forward is the expert pack
	mixed      bool            // some layers are the dense block, some are the expert pack
	path       string          // the checkpoint file
	vis        *visionTab      // vision embedding layer, read when the first image comes
	aud        *visionTab      // audio embedding layer, read when the first clip comes
	slots      map[int]slotRow // installed image and audio tokens, ids from Vocab up
	imgID      int             // <|image|> when a Gemma frame holds rows, else -1
	imgRows    []slotRow       // one cochain row per occurrence of imgID
	chroma     [3]float32      // mean r,g,b of the image cochain
	chromaOn   bool            // this turn may correct a color word from chroma
	imageFrame bool            // this turn is the Gemma image frame
	turnStop   bool            // this turn added <|turn|> to the stops
	mixOn      bool            // this reply may draw from the calibrated mixture
	reply      *replyHold      // owner passage for that draw; nil leaves every logit alone
}

// dialog is one conversation's place in the cache: ids[i] is the token at
// position i, and pos is len(ids). The device has one cache; gpuRT.kv says
// whose tokens it holds, and step replays a dialog's tokens another one wrote over.
type dialog struct {
	ids    []int
	pos    int
	lg     []float32
	hold   bool // a halt paused the turn; the stop token was not fed
	full   bool // the reply filled the window; transcriptHES slides it on
	stopID int  // the stop token that ended the last generate, else 0
}

func systemText(name string) string {
	// Measured on hodge-5.2, the tokenizer's role template, notes off.
	// Greedy and sampled hello: "Hello! How can I assist you today?"
	// Greedy "What is two plus two?": "Two plus two equals four."
	// The Llama assistant header answered hello with the system line or "You're welcome".
	// A long device manual was recited. An empty system turned hello into a command example.
	_ = name
	return "You are a helpful assistant."
}

// ErrInterrupted is a turn stopped by Ctrl+C.
var ErrInterrupted = errors.New("interrupted")

var interrupted atomic.Bool

// Interrupt stops the token loop and the sandbox call.
func Interrupt() { interrupted.Store(true) }

// ClearInterrupt arms a new turn.
func ClearInterrupt() { interrupted.Store(false) }

// Interrupted reports a Ctrl+C since the last clear.
func Interrupted() bool { return interrupted.Load() }

// ropeOf reads rope_scaling the way rope.wgsl names it: 0 none, 1 linear, 2 llama3.
func ropeOf(raw json.RawMessage) (scale int, factor, low, high, orig float64) {
	factor, low, high, orig = 1, 1, 4, 8192
	if len(raw) == 0 || string(raw) == "null" {
		return 0, factor, low, high, orig
	}
	var o struct {
		Type   string  `json:"rope_type"`
		Factor float64 `json:"factor"`
		Low    float64 `json:"low_freq_factor"`
		High   float64 `json:"high_freq_factor"`
		Orig   float64 `json:"original_max_position_embeddings"`
	}
	if json.Unmarshal(raw, &o) != nil {
		return 0, factor, low, high, orig
	}
	switch o.Type {
	case "linear":
		scale = 1
	case "llama3":
		scale = 2
	}
	if o.Factor > 0 {
		factor = o.Factor
	}
	if o.Low > 0 {
		low = o.Low
	}
	if o.High > 0 {
		high = o.High
	}
	if o.Orig > 0 {
		orig = o.Orig
	}
	return scale, factor, low, high, orig
}

func open(meta catalog.Model) (*Model, error) {
	if meta.Config == "" || meta.Tokenizer == "" || meta.TokenizerConfig == "" {
		return nil, fmt.Errorf("%s: config, tokenizer, and tokenizer_config are set in the config file", meta.Name)
	}
	cfgb, err := os.ReadFile(meta.Config)
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Hidden     int             `json:"hidden_size"`
		Inter      int             `json:"intermediate_size"`
		Layers     int             `json:"num_hidden_layers"`
		Heads      int             `json:"num_attention_heads"`
		KV         int             `json:"num_key_value_heads"`
		HD         int             `json:"head_dim"`
		Vocab      int             `json:"vocab_size"`
		Eps        float64         `json:"rms_norm_eps"`
		Theta      float64         `json:"rope_theta"`
		Act        string          `json:"hidden_act"`
		Act2       string          `json:"hidden_activation"`
		Tie        *bool           `json:"tie_word_embeddings"`
		RMS        string          `json:"rms_norm"`
		QueryScale float64         `json:"query_pre_attn_scalar"`
		AttnCap    float64         `json:"attn_logit_softcapping"`
		FinalCap   float64         `json:"final_logit_softcapping"`
		BOS        *int            `json:"bos_token_id"`
		Rope       json.RawMessage `json:"rope_scaling"`
		Experts    int             `json:"num_local_experts"`
		Experts2   int             `json:"num_experts"`
		TopK       int             `json:"num_experts_per_tok"`
		TopK2      int             `json:"experts_per_token"`
		SwA        float64         `json:"swiglu_alpha"`
		SwL        float64         `json:"swiglu_limit"`
	}
	if err := json.Unmarshal(cfgb, &cfg); err != nil {
		return nil, err
	}
	if cfg.Tie != nil && !*cfg.Tie {
		return nil, fmt.Errorf("%s: Hodge ties the head to the embedding", meta.Name)
	}
	if cfg.KV == 0 {
		cfg.KV = cfg.Heads
	}
	if cfg.HD == 0 && cfg.Heads > 0 {
		cfg.HD = cfg.Hidden / cfg.Heads
	}
	if cfg.Hidden < 4 || cfg.Inter < 4 || cfg.Layers < 1 || cfg.Heads < 1 || cfg.Vocab < 1 || cfg.HD < 2 {
		return nil, fmt.Errorf("%s: config does not describe a hodge checkpoint", meta.Name)
	}
	if cfg.Heads%cfg.KV != 0 || cfg.Hidden%4 != 0 || cfg.Inter%4 != 0 || cfg.HD%2 != 0 {
		return nil, fmt.Errorf("%s: head or width is not a multiple the kernels accept", meta.Name)
	}
	act := cfg.Act
	if cfg.Act2 != "" {
		act = cfg.Act2
	}
	if act == "" {
		act = "relu2"
	}
	if gateFn(act) == nil {
		return nil, fmt.Errorf("%s: hidden activation %q is not in the runtime", meta.Name, act)
	}
	eps := cfg.Eps
	if eps == 0 {
		eps = 1e-5
	}
	theta := cfg.Theta
	if theta == 0 {
		theta = 500000
	}
	name := meta.Detail
	if name == "" {
		name = meta.Name
	}
	sys, err := resolveSystem(name)
	if err != nil {
		return nil, err
	}
	m := &Model{
		name: name, sys: sys, path: meta.Path, cfgPath: meta.Config,
		D: cfg.Hidden, F: cfg.Inter, L: cfg.Layers,
		H: cfg.Heads, KV: cfg.KV, HD: cfg.HD, Vocab: cfg.Vocab,
		eps: eps, theta: theta, act: act,
		gemma:      cfg.Act2 != "" || cfg.RMS == "gemma",
		queryScale: cfg.QueryScale, attnCap: cfg.AttnCap, finalCap: cfg.FinalCap,
		temp: 0.6, topP: 0.9, stop: map[int]bool{},
		tokPath: meta.Tokenizer, tokCfg: meta.TokenizerConfig,
		imgID: -1,
	}
	m.ropeScale, m.ropeFactor, m.ropeLow, m.ropeHigh, m.ropeOrig = ropeOf(cfg.Rope)
	if cfg.BOS != nil && *cfg.BOS >= 0 {
		m.bos = []int{*cfg.BOS}
	}
	m.embedScale = m.gemma
	if meta.GenerationConfig != "" {
		b, err := os.ReadFile(meta.GenerationConfig)
		if err != nil {
			return nil, err
		}
		var g struct {
			EOS  json.RawMessage `json:"eos_token_id"`
			Temp float64         `json:"temperature"`
			TopP float64         `json:"top_p"`
		}
		if json.Unmarshal(b, &g) == nil {
			if g.Temp > 0 {
				m.temp = g.Temp
			}
			if g.TopP > 0 {
				m.topP = g.TopP
			}
			m.addEOS(g.EOS)
		}
	}
	logf("loading %s (%s)", meta.Name, name)
	raw, err := decodeAll(meta.Path)
	if err != nil {
		return nil, err
	}
	if layerCount(raw) != m.L {
		return nil, fmt.Errorf("%s: config says %d layers, the checkpoint has %d", meta.Name, m.L, layerCount(raw))
	}
	m.embed, err = assembleEmbed(raw, m.Vocab, m.D)
	if err != nil {
		return nil, err
	}
	if m.final, err = vec(raw, "model.norm.weight", m.D, false); err != nil {
		return nil, err
	}
	A := m.H * m.HD
	topK := cfg.TopK
	if topK == 0 {
		topK = cfg.TopK2
	}
	if topK == 0 {
		topK = gptTopK
	}
	alpha, limit := float32(gptAlpha), float32(gptLimit)
	if cfg.SwA > 0 {
		alpha = float32(cfg.SwA)
	}
	if cfg.SwL > 0 {
		limit = float32(cfg.SwL)
	}
	wantE := cfg.Experts
	if wantE == 0 {
		wantE = cfg.Experts2
	}
	var lifts *liftSet
	expertLayers := 0
	m.layers = make([]layer, m.L)
	for i := 0; i < m.L; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		L := &m.layers[i]
		if i == 0 {
			if g, ok := raw[p+"self_attn.sinks"]; ok {
				logf("attention sinks %v; this step uses %d heads", g.shape, m.H)
			}
		}
		if L.attnN, err = vec(raw, p+"input_layernorm.weight", m.D, false); err != nil {
			return nil, err
		}
		if L.ffnN, err = vec(raw, ffnNormName(raw, p), m.D, false); err != nil {
			return nil, err
		}
		if L.attnS, err = vec(raw, p+"self_attn.attn_sub_norm.weight", A, true); err != nil {
			return nil, err
		}
		if L.ffnS, err = vec(raw, p+"mlp.ffn_sub_norm.weight", m.F, true); err != nil {
			return nil, err
		}
		// An all-ones q_norm is still a per-head RMS. vec's unit skip is the sub-norm.
		if L.qn, err = vecAny(raw, p+"self_attn.q_norm.weight", m.HD); err != nil {
			return nil, err
		}
		if L.kn, err = vecAny(raw, p+"self_attn.k_norm.weight", m.HD); err != nil {
			return nil, err
		}
		if L.q, err = buildLin(raw, p+"self_attn.q_proj", A, m.D); err != nil {
			return nil, err
		}
		if L.k, err = buildLin(raw, p+"self_attn.k_proj", m.KV*m.HD, m.D); err != nil {
			return nil, err
		}
		if L.v, err = buildLin(raw, p+"self_attn.v_proj", m.KV*m.HD, m.D); err != nil {
			return nil, err
		}
		if L.o, err = buildLin(raw, p+"self_attn.o_proj", m.D, A); err != nil {
			return nil, err
		}
		if runExperts(raw, p) {
			L.moe, lifts, err = loadMoE(raw, p, m.D, m.F, topK, alpha, limit, lifts, wantE)
			if err != nil {
				return nil, err
			}
			L.moe.sub = L.ffnS
			L.moe.eps = m.eps
			L.moe.gemma = m.gemma
			if expertLayers == 0 {
				logf("experts %d top %d  gate-up grid %d×%d  down grid %d×%d",
					L.moe.experts, L.moe.topK, L.moe.gu.rows, L.moe.gu.cols, L.moe.down.rows, L.moe.down.cols)
			}
			expertLayers++
		}
		// The dense gate is the relu2 block and stays loaded when it is
		// present. A layer with only the chart has no gate_proj.
		if _, ok := raw[p+"mlp.gate_proj.weight"]; ok || L.moe == nil {
			if L.gate, err = buildLin(raw, p+"mlp.gate_proj", m.F, m.D); err != nil {
				return nil, err
			}
			if L.up, err = buildLin(raw, p+"mlp.up_proj", m.F, m.D); err != nil {
				return nil, err
			}
			if L.down, err = buildLin(raw, p+"mlp.down_proj", m.D, m.F); err != nil {
				return nil, err
			}
		}
		switch {
		case L.moe != nil && (L.gate.w != nil || L.gate.f != nil):
			logf("layer %d  q %s  moe+dense", i, linKind(L.q))
		case L.moe != nil:
			logf("layer %d  q %s  moe", i, linKind(L.q))
		default:
			logf("layer %d  q %s  down %s", i, linKind(L.q), linKind(L.down))
		}
	}
	// Every layer in the checkpoint stays. A bare query scale of hundreds
	// (the 768 marker on hodge-5.2 layers 36–41) is brought back to the
	// body logit product. A layer that carries q_norm is left alone: the
	// token step applies that gain after the projection.
	settleQueryScale(m.layers)
	var nq, nk int
	for i := range m.layers {
		if m.layers[i].qn != nil {
			nq++
		}
		if m.layers[i].kn != nil {
			nk++
		}
	}
	if nq > 0 || nk > 0 {
		logf("q_norm on %d layers, k_norm on %d", nq, nk)
	}
	// Flags follow the layers that remain after the tail cut. A chart on every
	// layer is the mixture. A chart on only some of them is the mixed step.
	m.moe, m.mixed = moeFlags(m.layers)
	m.freq = make([]float64, m.HD/2)
	for d := range m.freq {
		m.freq[d] = math.Pow(m.theta, -2*float64(d)/float64(m.HD))
	}
	tok, err := tokenizers.Load(meta.Tokenizer)
	if err != nil {
		return nil, err
	}
	m.tok = tok
	if err := m.learnFormat(meta.TokenizerConfig); err != nil {
		return nil, err
	}
	if err := m.applySpecial(meta.SpecialTokens); err != nil {
		return nil, err
	}
	if err := m.bootHost(); err != nil {
		return nil, err
	}
	logf("ready %s  %d layers  hidden %d", meta.Name, m.L, m.D)
	return m, nil
}

// stopIDs is the end tokens, in id order.
func (m *Model) stopIDs() []int {
	ids := make([]int, 0, len(m.stop))
	for id, on := range m.stop {
		if on {
			ids = append(ids, id)
		}
	}
	sort.Ints(ids)
	return ids
}

// applySpecial reads special_tokens_map.json. bos_token and eos_token are
// the Llama 3.2 pieces, as a string or as {"content": "..."}.
func (m *Model) applySpecial(path string) error {
	if path == "" || m.tok == nil {
		return nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	bos, eos, err := specialTexts(b)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if bos != "" {
		id := m.tok.ID(bos)
		if id < 0 {
			return fmt.Errorf("%s: bos %s is not in the tokenizer", path, bos)
		}
		m.bos = []int{id}
	}
	if eos != "" {
		id := m.tok.ID(eos)
		if id < 0 {
			return fmt.Errorf("%s: eos %s is not in the tokenizer", path, eos)
		}
		m.stop[id] = true
	}
	if bos != "" || eos != "" {
		logf("special bos %s  eos %s", bos, eos)
	}
	return nil
}

func specialTexts(b []byte) (bos, eos string, err error) {
	var doc map[string]json.RawMessage
	if err = json.Unmarshal(b, &doc); err != nil {
		return "", "", err
	}
	return tokenContent(doc["bos_token"]), tokenContent(doc["eos_token"]), nil
}

func tokenContent(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return strings.TrimSpace(s)
	}
	var o struct {
		Content string `json:"content"`
	}
	if json.Unmarshal(raw, &o) == nil {
		return strings.TrimSpace(o.Content)
	}
	return ""
}

func (m *Model) addEOS(raw json.RawMessage) {
	if len(raw) == 0 {
		return
	}
	var n float64
	if json.Unmarshal(raw, &n) == nil {
		m.stop[int(n)] = true
		return
	}
	var arr []float64
	if json.Unmarshal(raw, &arr) == nil {
		for _, v := range arr {
			m.stop[int(v)] = true
		}
	}
}

func chatTemplates(path string) (string, []chatfmt.Listed) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", nil
	}
	var v any
	if json.Unmarshal(raw, &v) != nil {
		return "", nil
	}
	root, _ := v.(map[string]any)
	return chatfmt.ReadTemplates(root["chat_template"])
}

// llamaFamily is a checkpoint cut from Hodge-5.2. Later mixes keep the Gemma 4
// vision block or a depth past the 36-layer 5o and 5.1 bodies.
func llamaFamily(cfg []byte) bool {
	if bytes.Contains(cfg, []byte(`"gemma4_vision"`)) {
		return true
	}
	var v struct {
		Layers int `json:"num_hidden_layers"`
	}
	if json.Unmarshal(cfg, &v) != nil {
		return false
	}
	return v.Layers >= 42
}

// learnFormat is the site's chat choice. The tokenizer's chat template wins.
// -chat overrides that. Hodge-5.2's file is the role template. Forcing the
// Llama assistant header made hello come back as the system line or as
// "You're welcome".
func (m *Model) learnFormat(tokenizerConfig string) error {
	primary, listed := chatTemplates(tokenizerConfig)
	has := func(piece string) bool { return m.tok.ID(piece) >= 0 }
	have := chatfmt.Available(has, primary, listed, "")
	m.kind = chatfmt.Plain
	if len(have) > 0 {
		m.kind = have[0]
	}
	picked, err := pickFormat(have)
	if err != nil {
		return err
	}
	if picked != "" {
		m.kind = picked
	}
	// The channel pieces are the reasoning turn. A file without them stays a
	// single answer. This is not a per-model switch.
	m.reason = has("<|channel|>") && has("<|message|>") && has("<|end|>")
	for _, piece := range chatfmt.Stops(m.kind) {
		if id := m.tok.ID(piece); id >= 0 {
			m.stop[id] = true
		}
	}
	if m.reason {
		for _, piece := range []string{"<|end|>", "<|return|>", "<|call|>"} {
			if id := m.tok.ID(piece); id >= 0 {
				m.stop[id] = true
			}
		}
	}
	if m.reason {
		logf("chat %s  reasoning", chatfmt.Name(m.kind))
	} else {
		logf("chat %s", chatfmt.Name(m.kind))
	}
	return nil
}

func (m *Model) pieces(s string) []int {
	if s == "" {
		return nil
	}
	return m.tok.Encode(s, true)
}

func (m *Model) show(ids []int) string {
	if len(m.slots) == 0 {
		return m.tok.Decode(ids, true)
	}
	// Image tokens have no text; each run of them shows as one <image>.
	var b strings.Builder
	var run []int
	inImage := false
	for _, id := range ids {
		if m.isSlot(id) {
			if len(run) > 0 {
				b.WriteString(m.tok.Decode(run, true))
				run = run[:0]
			}
			if !inImage {
				if id >= m.Vocab+visionSlots {
					b.WriteString("<audio>")
				} else {
					b.WriteString("<image>")
				}
			}
			inImage = true
			continue
		}
		inImage = false
		run = append(run, id)
	}
	if len(run) > 0 {
		b.WriteString(m.tok.Decode(run, true))
	}
	return b.String()
}

// withImage puts the image's tokens where the last user turn's text starts:
// the prompt rendered with that text empty shares everything before it.
// A Gemma image vocabulary replaces that user turn with the image frame.
func (m *Model) withImage(sys string, turns []Turn, ids []int, path string) ([]int, error) {
	if m.gemmaImage() {
		return m.withGemmaImage(sys, turns, ids, path)
	}
	slots, err := m.imageSlots(path)
	if err != nil {
		return nil, err
	}
	last := -1
	for i, t := range turns {
		if strings.EqualFold(t.Role, "user") {
			last = i
		}
	}
	if last < 0 {
		return nil, fmt.Errorf("an image needs a user turn")
	}
	empty := append([]Turn(nil), turns...)
	empty[last].Content = ""
	bare, err := m.render(sys, empty)
	if err != nil {
		return nil, err
	}
	// The kept turns may be a suffix of the history; align on the tail.
	at := commonPrefix(ids, bare)
	if at == 0 || at > len(ids) {
		return nil, fmt.Errorf("could not find where the user text starts")
	}
	out := make([]int, 0, len(ids)+len(slots))
	out = append(out, ids[:at]...)
	out = append(out, slots...)
	out = append(out, ids[at:]...)
	return out, nil
}

// withGemmaImage replaces the last user turn with the measured Gemma frame.
func (m *Model) withGemmaImage(sys string, turns []Turn, ids []int, path string) ([]int, error) {
	n, err := m.installImageFrame(path)
	if err != nil {
		return nil, err
	}
	last := -1
	user := ""
	for i, t := range turns {
		if strings.EqualFold(t.Role, "user") {
			last = i
			user = t.Content
		}
	}
	if last < 0 {
		return nil, fmt.Errorf("an image needs a user turn")
	}
	out, err := m.placeImageFrame(ids, sys, user, n)
	if err != nil {
		return nil, err
	}
	m.armImageTurn()
	return out, nil
}

// withAudio puts the clip's tokens where the last user turn's text starts,
// after any image tokens already spliced there.
func (m *Model) withAudio(sys string, turns []Turn, ids []int, path string) ([]int, error) {
	slots, err := m.audioSlots(path)
	if err != nil {
		return nil, err
	}
	if m.imageFrame {
		return m.insertAfterImage(ids, slots)
	}
	last := -1
	for i, t := range turns {
		if strings.EqualFold(t.Role, "user") {
			last = i
		}
	}
	if last < 0 {
		return nil, fmt.Errorf("audio needs a user turn")
	}
	empty := append([]Turn(nil), turns...)
	empty[last].Content = ""
	bare, err := m.render(sys, empty)
	if err != nil {
		return nil, err
	}
	at := commonPrefix(ids, bare)
	if at == 0 || at > len(ids) {
		return nil, fmt.Errorf("could not find where the user text starts")
	}
	// An image spliced at this point sits between the bare prefix and the text.
	for at < len(ids) && ids[at] >= m.Vocab && ids[at] < m.Vocab+visionSlots {
		at++
	}
	out := make([]int, 0, len(ids)+len(slots))
	out = append(out, ids[:at]...)
	out = append(out, slots...)
	out = append(out, ids[at:]...)
	return out, nil
}

// spliceImage inserts path's vision tokens at the start of this turn's user
// text. ids is that turn alone. first carries the system prompt. user is the
// text of that turn. A chat that already holds an image stays as it is: the
// slot ids would be reused.
func (m *Model) spliceImage(ids []int, first bool, path, user string) ([]int, error) {
	if m.gemmaImage() {
		if _, _, _, img, _, ok := m.gemmaPieces(); ok && m.historyHasID(img) {
			return nil, fmt.Errorf("this chat already has an image")
		}
		n, err := m.installImageFrame(path)
		if err != nil {
			return nil, err
		}
		sys := ""
		if first {
			sys = systemFor(m)
		}
		out, err := m.placeImageFrame(ids, sys, user, n)
		if err != nil {
			return nil, err
		}
		m.armImageTurn()
		return out, nil
	}
	if m.historyHasRange(m.Vocab, m.Vocab+visionSlots) {
		return nil, fmt.Errorf("this chat already has an image")
	}
	slots, err := m.imageSlots(path)
	if err != nil {
		return nil, err
	}
	sys := ""
	var bos []int
	if first {
		sys = systemFor(m)
		bos = m.bos
	}
	bare := m.userIDs(bos, sys, "", first)
	at := commonPrefix(ids, bare)
	if at == 0 || at > len(ids) {
		return nil, fmt.Errorf("could not find where the user text starts")
	}
	out := make([]int, 0, len(ids)+len(slots))
	out = append(out, ids[:at]...)
	out = append(out, slots...)
	out = append(out, ids[at:]...)
	return out, nil
}

// spliceAudio inserts the clip after any image tokens on this turn.
func (m *Model) spliceAudio(ids []int, first bool, path string) ([]int, error) {
	if m.historyHasRange(m.Vocab+visionSlots, -1) {
		return nil, fmt.Errorf("this chat already has audio")
	}
	slots, err := m.audioSlots(path)
	if err != nil {
		return nil, err
	}
	if m.imageFrame {
		return m.insertAfterImage(ids, slots)
	}
	sys := ""
	var bos []int
	if first {
		sys = systemFor(m)
		bos = m.bos
	}
	bare := m.userIDs(bos, sys, "", first)
	at := commonPrefix(ids, bare)
	if at == 0 || at > len(ids) {
		return nil, fmt.Errorf("could not find where the user text starts")
	}
	for at < len(ids) && ids[at] >= m.Vocab && ids[at] < m.Vocab+visionSlots {
		at++
	}
	out := make([]int, 0, len(ids)+len(slots))
	out = append(out, ids[:at]...)
	out = append(out, slots...)
	out = append(out, ids[at:]...)
	return out, nil
}

func (m *Model) historyHasRange(lo, hi int) bool {
	if chat == nil {
		return false
	}
	for _, id := range chat.ids[:chat.pos] {
		if id >= lo && (hi < 0 || id < hi) {
			return true
		}
	}
	return false
}

func (m *Model) historyHasID(id int) bool {
	if chat == nil || id < 0 {
		return false
	}
	for _, x := range chat.ids[:chat.pos] {
		if x == id {
			return true
		}
	}
	return false
}

// armImageTurn marks this turn as the Gemma image frame and stops on <turn|>.
func (m *Model) armImageTurn() {
	m.imageFrame = true
	if m.tok == nil {
		return
	}
	id := m.tok.ID("<turn|>")
	if id < 0 {
		return
	}
	if m.stop == nil {
		m.stop = map[int]bool{}
	}
	if !m.stop[id] {
		m.turnStop = true
	}
	m.stop[id] = true
}

// clearImageTurn drops the image-turn flag. A <|turn|> stop added for that
// turn is removed so a later text reply is not cut on it.
func (m *Model) clearImageTurn() {
	m.imageFrame = false
	m.chromaOn = false
	if !m.turnStop || m.tok == nil {
		m.turnStop = false
		return
	}
	if id := m.tok.ID("<turn|>"); id >= 0 {
		delete(m.stop, id)
	}
	m.turnStop = false
}

// turnIDs is one user turn the way hkruntime renders it. first carries BOS and the system text.
func turnIDs(tok *tokenizers.Tokenizer, kind chatfmt.Kind, bos []int, system, user string, first bool) []int {
	return turnText(tok, kind, bos, system, user, first, false)
}

func turnText(tok *tokenizers.Tokenizer, kind chatfmt.Kind, bos []int, system, user string, first, reason bool) []int {
	var ids []int
	if first {
		ids = append(ids, bos...)
	}
	body := chatfmt.Render(kind, system, user, first)
	if reason {
		body = chatfmt.RenderReason(kind, system, user, first)
	}
	return append(ids, tok.Encode(body, true)...)
}

// userIDs is one user turn on the answer channel. /think is the turn that
// opens analysis, through idsFor. The words of the question do not.
func (m *Model) userIDs(bos []int, system, user string, first bool) []int {
	return m.idsFor(bos, system, user, first, m.reason)
}

// idsFor is one user turn. direct opens the final channel, which is the
// reply. /think opens analysis. The bare Llama assistant header is not
// this checkpoint's answer: a greeting continued there comes back as the
// system line or as "You're welcome". user may already hold notes or a
// recalled basin.
func (m *Model) idsFor(bos []int, system, user string, first, direct bool) []int {
	if m.reason && direct {
		var ids []int
		if first {
			ids = append(ids, bos...)
		}
		body := chatfmt.RenderDirect(m.kind, system, user, first)
		return append(ids, m.tok.Encode(body, true)...)
	}
	if m.reason && !direct {
		return turnText(m.tok, m.kind, bos, system, user, first, true)
	}
	return turnText(m.tok, m.kind, bos, system, user, first, false)
}

// opensAnswer reports that this user turn skips analysis.
// /think is the turn that writes analysis. A greeting does not.
func (m *Model) opensAnswer(t Turn) bool {
	return m.reason && !t.Think
}

func (m *Model) stopPiece() string {
	for _, piece := range chatfmt.Stops(m.kind) {
		if m.tok.ID(piece) >= 0 {
			return piece
		}
	}
	return ""
}

// quant is the absmax int8 quant: q = clamp(round(v*s), -128, 127) with
// s = 127/max|v|, round half away from zero. The clamp is written as compares
// (math.Max and math.Min are calls); every input, NaN included, gives the
// same code as max(-128, min(127, round(v*s))).
func quant(y []float32) ([]int8, float32) {
	mx := absMax(y, 1e-5)
	s := 127 / mx
	q := make([]int8, len(y))
	quantInto(y, s, q)
	return q, 1 / s
}

// absMax is max(mx, |v|) over y, NaNs skipped.
func absMax(y []float32, mx float32) float32 {
	n8 := 0
	if useAVX2 {
		n8 = len(y) &^ 7
		if n8 > 0 {
			mx = absMaxAVX2(&y[0], n8, mx)
		}
	}
	for _, v := range y[n8:] {
		if a := math.Float32frombits(math.Float32bits(v) &^ (1 << 31)); a > mx {
			mx = a
		}
	}
	return mx
}

// quantInto writes q = clamp(round(y*s), -128, 127). Every |v| <= 127/s, so
// |v*s| <= 127(1+2^-23) or v*s is NaN: the vector lanes never need the clamp.
func quantInto(y []float32, s float32, q []int8) {
	n8 := 0
	if useAVX2 {
		n8 = len(y) &^ 7
		if n8 > 0 {
			quantAVX2(&y[0], n8, s, &q[0])
		}
	}
	// f is a float32 product, so f±0.5 is exact in float64 whenever it can
	// matter (a part below 2^-23 rounds away and truncates to 0, as Round
	// does), and truncating it is round half away from zero.
	for i := n8; i < len(y); i++ {
		f := float64(y[i] * s)
		var c int32
		switch {
		case f >= 127:
			c = 127
		case f <= -128:
			c = -128
		default:
			// ±0.5 with f's sign, without a branch on the sign.
			h := math.Float64frombits(0x3fe0000000000000 | math.Float64bits(f)&(1<<63))
			c = int32(f + h)
		}
		q[i] = int8(c)
	}
}

func rms(x, w []float32, eps float64, gemma bool) []float32 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+eps))
	o := make([]float32, len(x))
	for i := range x {
		g := w[i]
		if gemma {
			g = 1 + g
		}
		o[i] = x[i] * inv * g
	}
	return o
}

func headNorm(x, w []float32, hd int, eps float64, gemma bool) {
	for h := 0; h+hd <= len(x); h += hd {
		copy(x[h:h+hd], rms(x[h:h+hd], w, eps, gemma))
	}
}

// qScales is each layer's limb-0 query scale.
func qScales(ls []layer) []float32 {
	s := make([]float32, len(ls))
	for i := range ls {
		s[i] = ls[i].q.s
	}
	return s
}

// tailCut is the first layer whose query scale left the body. open does not
// drop that layer. settleQueryScale rewrites a bare scale so the layer runs.
func tailCut(scales []float32) int {
	if len(scales) < 2 || scales[0] == 0 {
		return len(scales)
	}
	lim := float32(math.Abs(float64(scales[0]))) * 8
	for i, s := range scales {
		if float32(math.Abs(float64(s))) > lim {
			return i
		}
	}
	return len(scales)
}

// settleQueryScale keeps every layer. A query scale more than 8× layer 0
// with no q_norm is the 768 marker: it saturates softmax. The stored key
// scale stays. The query scale is set so q·k matches the median body product.
// A layer with q_norm keeps its scale. The token step applies that gain.
func settleQueryScale(ls []layer) {
	if len(ls) < 2 || ls[0].q.s == 0 {
		return
	}
	lim := float32(math.Abs(float64(ls[0].q.s))) * 8
	var prod []float64
	for i := range ls {
		qs := float32(math.Abs(float64(ls[i].q.s)))
		if qs == 0 || qs > lim {
			continue
		}
		ks := math.Abs(float64(ls[i].k.s))
		if ks == 0 {
			ks = 1
		}
		prod = append(prod, float64(qs)*ks)
	}
	if len(prod) == 0 {
		return
	}
	sort.Float64s(prod)
	med := prod[len(prod)/2]
	for i := range ls {
		qs := float32(math.Abs(float64(ls[i].q.s)))
		if qs <= lim || ls[i].qn != nil {
			continue
		}
		ks := math.Abs(float64(ls[i].k.s))
		if ks == 0 {
			ks = 1
		}
		sign := float32(1)
		if ls[i].q.s < 0 {
			sign = -1
		}
		old := ls[i].q.s
		ls[i].q.s = sign * float32(med/ks)
		logf("layer %d kept: query scale %.4g -> %.4g", i, old, ls[i].q.s)
	}
}

// runExperts reports that this layer's FFN is the quaternary chart alone.
// A layer that also has gate_proj is the packed trit plane plus its quat limb.
// That product is the int8 digit dot. The expert grid beside it is the same
// kind of pack, and it is not expanded into a float matmul.
func runExperts(t map[string]got, prefix string) bool {
	if _, dense := t[prefix+"mlp.gate_proj.weight"]; dense {
		return false
	}
	_, ok := t[prefix+"mlp.experts.gate_up_proj"]
	return ok
}

// moeFlags is the step taken by the layers that are actually resident.
func moeFlags(layers []layer) (moe, mixed bool) {
	n := 0
	for i := range layers {
		if layers[i].moe != nil {
			n++
		}
	}
	return n == len(layers) && n > 0, n > 0 && n < len(layers)
}

// ffnNormName is the FFN pre-norm. Llama and Qwen store it as post_attention_layernorm.
// VaultGemma stores that same pre-norm as pre_feedforward_layernorm.
func ffnNormName(t map[string]got, prefix string) string {
	post := prefix + "post_attention_layernorm.weight"
	if _, ok := t[post]; ok {
		return post
	}
	pre := prefix + "pre_feedforward_layernorm.weight"
	if _, ok := t[pre]; ok {
		return pre
	}
	return post
}

func linKind(l lin) string {
	if l.f != nil {
		if len(l.bias) > 0 {
			return "float+bias"
		}
		return "float"
	}
	return fmt.Sprintf("limbs %d", len(l.limbs))
}

// actID is norm.wgsl's ACT override. 0 relu^2, 1 silu, 2 gelu tanh.
func actID(act string) (int, error) {
	switch act {
	case "relu2":
		return 0, nil
	case "silu", "swish":
		return 1, nil
	case "gelu_pytorch_tanh", "gelu_new":
		return 2, nil
	default:
		return 0, fmt.Errorf("hidden activation %q is not in norm.wgsl", act)
	}
}

func gateFn(act string) func(float32) float32 {
	switch act {
	case "relu2":
		return func(g float32) float32 {
			if g < 0 {
				g = 0
			}
			return g * g
		}
	case "silu", "swish":
		return func(g float32) float32 { return g / (1 + float32(math.Exp(float64(-g)))) }
	case "gelu_pytorch_tanh", "gelu_new":
		return func(g float32) float32 {
			x := float64(g)
			return float32(0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x))))
		}
	default:
		return nil
	}
}

func (m *Model) row(id int) []float32 {
	off := id * m.D * 2
	o := make([]float32, m.D)
	for j := 0; j < m.D; j++ {
		o[j] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(m.embed[off+2*j:])) << 16)
	}
	if m.embedScale {
		sc := float32(math.Sqrt(float64(m.D)))
		for j := range o {
			o[j] *= sc
		}
	}
	return o
}

func (m *Model) rope(x []float32, pos int) {
	hd := m.HD
	half := hd / 2
	for h := 0; h+hd <= len(x); h += hd {
		for d := 0; d < half; d++ {
			ang := float64(pos) * m.freq[d]
			c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
			a, b := x[h+d], x[h+d+half]
			x[h+d] = a*c - b*s
			x[h+d+half] = a*s + b*c
		}
	}
}

func (m *Model) attend(q []float32, kc, vc [][]float32) []float32 {
	H, KV, HD := m.H, m.KV, m.HD
	ao := make([]float32, H*HD)
	T := len(kc)
	den := math.Sqrt(float64(HD))
	if m.queryScale > 0 {
		den = math.Sqrt(m.queryScale)
	}
	for h := 0; h < H; h++ {
		g := h / (H / KV)
		sc := make([]float64, T)
		mx := -1e30
		for t := 0; t < T; t++ {
			var a float64
			for d := 0; d < HD; d++ {
				a += float64(q[h*HD+d] * kc[t][g*HD+d])
			}
			a /= den
			if m.attnCap > 0 {
				a = math.Tanh(a/m.attnCap) * m.attnCap
			}
			sc[t] = a
			if a > mx {
				mx = a
			}
		}
		var z float64
		for t := range sc {
			sc[t] = math.Exp(sc[t] - mx)
			z += sc[t]
		}
		for t := range sc {
			w := float32(sc[t] / z)
			for d := 0; d < HD; d++ {
				ao[h*HD+d] += w * vc[t][g*HD+d]
			}
		}
	}
	return ao
}

func (m *Model) logits(x []float32) []float32 {
	y := rms(x, m.final, m.eps, m.gemma)
	out := make([]float32, m.Vocab)
	emb := m.embed
	D := m.D
	workers := 8
	var wg sync.WaitGroup
	for p := 0; p < workers; p++ {
		wg.Add(1)
		go func(p int) {
			defer wg.Done()
			for r := p; r < len(out); r += workers {
				var a float32
				off := r * D * 2
				for j := 0; j < D; j++ {
					a += y[j] * math.Float32frombits(uint32(binary.LittleEndian.Uint16(emb[off+2*j:]))<<16)
				}
				out[r] = a
			}
		}(p)
	}
	wg.Wait()
	return out
}

// feed runs one token. With req it also leaves the next logits in d.lg.
func (m *Model) feed(d *dialog, id int, req *headReq) error {
	if id < 0 || id >= m.Vocab {
		return fmt.Errorf("token %d is outside the embedding", id)
	}
	return m.step(d, []int{id}, req)
}

func (m *Model) prefill(d *dialog, ids []int) error {
	if len(ids) == 0 {
		return fmt.Errorf("empty prompt")
	}
	tail := ids
	if len(tail) > 24 {
		tail = tail[len(tail)-24:]
	}
	logf("prompt %d  tail %q", len(ids), m.show(tail))
	// Tokens whose cache rows the device already holds, for this same
	// sequence, are not run again. The last token always runs: the head reads
	// its hidden state.
	if kv := m.cached(); kv != nil || m.host != nil {
		full := append(append([]int(nil), d.ids[:d.pos]...), ids...)
		// Rows this dialog would write over go to the shelf, and its own rows
		// come back from it. The host cache replays what it does not still hold.
		if err := m.fit(full); err != nil {
			return err
		}
		c := min(commonPrefix(m.cached(), full), len(full)-1)
		if c > d.pos {
			logf("reusing %d cached tokens", c-d.pos)
			d.ids = append(d.ids[:d.pos], full[d.pos:c]...)
			d.pos = c
			ids = full[c:]
		}
	}
	logf("prefill %d tokens", len(ids))
	t0 := time.Now()
	// The logits come with the first draw (generate), which knows the sampler.
	if err := m.step(d, ids, nil); err != nil {
		return err
	}
	// The submits above do not wait. Waiting here costs one round trip and keeps
	// the prefill's time out of the decode rate.
	if err := m.sync(); err != nil {
		return err
	}
	logf("prefill %d/%d  %s", len(ids), len(ids), time.Since(t0).Round(time.Millisecond))
	return nil
}

func commonPrefix(a, b []int) int {
	n := min(len(a), len(b))
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func emitText(pending *[]byte, piece string, emit func(string)) {
	if emit == nil {
		return
	}
	*pending = append(*pending, piece...)
	i := 0
	for i < len(*pending) {
		r, size := utf8.DecodeRune((*pending)[i:])
		if r == utf8.RuneError && size == 1 {
			break
		}
		i += size
	}
	if i > 0 {
		emit(string((*pending)[:i]))
		*pending = (*pending)[i:]
	}
}

// Tests set these: a fixed sampling seed, and the full head on every token.
var (
	testSeed  int64
	testExact bool
)

func (m *Model) generate(d *dialog, opt Opt, emit func(string)) (string, error) {
	// N <= 0 runs until an end token or the context window. A positive N is a cap.
	n := opt.N
	if n <= 0 {
		n = 1 << 30
	}
	temp, top := opt.Temp, opt.TopP
	if opt.ConfigSample {
		if !opt.TempSet {
			temp = m.temp
		}
		if !opt.TopSet {
			top = m.topP
		}
	}
	var rng *rand.Rand
	if temp > 0 {
		seed := time.Now().UnixNano()
		if testSeed != 0 {
			seed = testSeed
		}
		rng = rand.New(rand.NewSource(seed))
	}
	var pending []byte
	var all []byte
	var recent []int
	var said []int
	var wrote []int
	startPos := d.pos
	ended := false
	d.hold = false
	d.full = false
	d.stopID = 0
	emitted := 0
	t0 := time.Now()
	defer func() { noteSpeed(emitted, time.Since(t0).Seconds()) }()
	keepID := func(id int) bool {
		return m.stop[id] || (m.tok != nil && m.tok.IsSpecial(id))
	}
	ends := m.stopIDs()
	span, inner := newJSONSpan(), jsonTemp()
	req := &headReq{temp: temp, keep: keepID, exact: testExact}
	if rng == nil {
		req.temp = 0
	}
	for j := 0; j < n; j++ {
		if interrupted.Load() {
			return string(all), ErrInterrupted
		}
		if d.pos >= m.ctxLen() {
			d.full = true
			break
		}
		if d.lg == nil {
			req.recent = recent
			if err := m.head(d, req); err != nil {
				return "", err
			}
		}
		lg := d.lg
		if m.mixOn && m.reply != nil {
			lg = mixNext(d.lg, m.reply.passage, m.reply.said, m.reply.omega)
		}
		m.steerColor(lg)
		id := draw(lg, recent, tempAt(temp, span, inner), top, keepID, ends, rng)
		if m.mixOn && m.reply != nil {
			m.reply.follow(id)
		}
		if m.stop[id] {
			ended = true
			d.stopID = id
			if err := m.feed(d, id, nil); err != nil {
				return "", err
			}
			break
		}
		emitted++
		piece := string(m.tok.Bytes(id))
		all = append(all, piece...)
		said = append(said, id)
		wrote = append(wrote, len(all))
		if cut := repeatedCut(said); cut > 0 && cut < len(said) {
			all = all[:wrote[cut-1]]
			d.rewind(startPos + cut)
			break
		}
		span.feed(piece)
		recent = remember(recent, id, repeatLast)
		emitText(&pending, piece, emit)
		// The next logits come in the same submit as this token, unless this
		// is the last token the cap allows or the turn is pausing here.
		halt := opt.Halt != nil && opt.Halt(string(all))
		var next *headReq
		if !halt && j+1 < n {
			req.recent = recent
			next = req
		}
		if err := m.feed(d, id, next); err != nil {
			return "", err
		}
		if halt {
			d.hold = true
			break
		}
	}
	if len(pending) > 0 && emit != nil {
		emit(string(pending))
	}
	if !ended && !d.hold && !d.full {
		if end := m.stopPiece(); end != "" {
			ids := m.pieces(end)
			if err := m.step(d, ids, nil); err != nil {
				return "", err
			}
		}
	}
	secs := time.Since(t0).Seconds()
	if secs > 0 {
		logf("generated in %s", time.Since(t0).Round(time.Millisecond))
	}
	return string(all), nil
}

// answerGen is one reply. A reasoning checkpoint writes the analysis channel
// first. <|end|> closes that channel and the final channel is opened here.
// <|return|> or <|call|> keeps the analysis text as the reply, so a tool call
// written there still runs.
func (m *Model) answerGen(d *dialog, opt Opt, emit func(string)) (string, error) {
	// The Gemma image frame already ends on <|turn>model. The harmony bridge
	// would open another channel after that turn.
	// A direct turn was opened on the answer channel. Analysis is not written.
	if !m.reason || m.imageFrame || m.direct {
		return m.generate(d, opt, emit)
	}
	thought, err := m.generate(d, opt, opt.Thought)
	if err != nil {
		return thought, err
	}
	if m.thoughtStands(d, thought) {
		if opt.Thought == nil && emit != nil && thought != "" {
			emit(thought)
		}
		return thought, nil
	}
	logf("reasoning  analysis %q", thought)
	logf("reasoning  final")
	// Harmony's analysis turn is closed by a new assistant header. Llama already
	// opened the assistant with <|start|>assistant, so the final channel
	// continues after <|end|>. The newline after <|message|> is the form that
	// continued into an answer.
	if m.kind == chatfmt.Harmony {
		if err := m.step(d, m.pieces("<|start|>assistant"+chatfmt.Channel("final")), nil); err != nil {
			return "", err
		}
	} else {
		if !m.stoppedOn(d, "<|end|>") {
			if err := m.step(d, m.pieces("<|end|>"), nil); err != nil {
				return "", err
			}
		}
		if err := m.step(d, m.pieces(chatfmt.Channel("final")+"\n"), nil); err != nil {
			return "", err
		}
	}
	return m.generate(d, opt, emit)
}

// thoughtStands reports that the analysis text is the reply: a tool call, or
// the thought closed with <|call|> or <|return|>. The example gather in the
// device prompt is not a call. An analysis that repeats that prompt still
// opens the final channel.
func (m *Model) thoughtStands(d *dialog, thought string) bool {
	if m.stoppedOn(d, "<|return|>") {
		return true
	}
	if call := agent.CallIn(thought); call != nil && !call.Placeholder("") {
		return true
	}
	return m.stoppedOn(d, "<|call|>") && agent.CallIn(thought) == nil
}

func (m *Model) stoppedOn(d *dialog, piece string) bool {
	if d == nil || d.stopID == 0 || m.tok == nil {
		return false
	}
	return string(m.tok.Bytes(d.stopID)) == piece
}

// openFinal reports that the analysis channel closed and the text is not a tool call.
func (m *Model) openFinal(d *dialog, thought string) bool {
	if d == nil || d.stopID == 0 || m.tok == nil {
		return false
	}
	if string(m.tok.Bytes(d.stopID)) != "<|end|>" {
		return false
	}
	return agent.CallIn(thought) == nil
}

func (m *Model) refuse(texts ...string) error {
	c, err := mark.Cached(m.tokPath, m.tokCfg)
	if err != nil || c == nil {
		return err
	}
	for _, text := range texts {
		if err := c.Refuse(text); err != nil {
			return err
		}
	}
	return nil
}

func (m *Model) begin(turns []Turn, opt Opt) (*dialog, error) {
	m.clearImageTurn()
	m.think = opt.Think
	if i := lastUser(turns); i >= 0 && turns[i].Think {
		m.think = true
	}
	if m.think {
		if i := lastUser(turns); i >= 0 {
			turns[i].Think = true
		}
	}
	m.direct = m.reason && !m.think
	var texts []string
	for _, t := range turns {
		if strings.EqualFold(t.Role, "system") {
			continue
		}
		texts = append(texts, t.Content)
	}
	if err := m.refuse(texts...); err != nil {
		return nil, err
	}
	sys := systemFor(m)
	for _, t := range turns {
		if strings.EqualFold(t.Role, "system") && strings.TrimSpace(t.Content) != "" {
			sys = t.Content
		}
	}
	// A history longer than the window loses its oldest turns, as Ollama
	// does with num_ctx. Those turns are written into a field first, and one
	// basin is read back when the leftover tokens can hold it.
	ids, kept, dropped, err := m.fitTurns(sys, turns, m.ctxLen(), room(opt))
	if errors.Is(err, ErrTooLong) && opt.Image == "" && opt.Audio == "" {
		// The last user turn alone is longer than the window: its head goes
		// into the holonomy–eikonal field and comes back as recalled basins.
		long, oerr := m.overflowTurn(sys, turns, m.ctxLen()-max(room(opt), min(opt.N, m.ctxLen()/2)))
		if oerr != nil {
			return nil, err
		}
		turns = long
		ids, kept, dropped, err = m.fitTurns(sys, turns, m.ctxLen(), room(opt))
	}
	if err != nil {
		return nil, err
	}
	if dropped > 0 {
		logf("history trimmed  %d old turns dropped", dropped)
		ids, kept = m.withDroppedHES(sys, turns, kept, m.ctxLen()-room(opt))
	}
	if opt.Memory != "" {
		// The recalled basins may use the window up to the whole reply the run
		// asked for (-n), not just the default reply room.
		window := m.ctxLen() - max(room(opt), opt.N)
		if opt.Image != "" {
			window -= visionSlots
		}
		if ids, kept, err = m.withMemoryHES(sys, kept, ids, opt.Memory, window); err != nil {
			return nil, err
		}
	}
	if hesFile != "" {
		window := m.ctxLen() - max(room(opt), opt.N)
		if opt.Image != "" {
			window -= visionSlots
		}
		ids, kept = m.withChatHES(sys, kept, ids, window)
	}
	lastRun.sys, lastRun.kept, lastRun.h = sys, append([]Turn(nil), kept...), nil
	if opt.Image != "" {
		if dropped > 0 {
			return nil, fmt.Errorf("an image needs the whole conversation in the window")
		}
		if ids, err = m.withImage(sys, kept, ids, opt.Image); err != nil {
			return nil, err
		}
		if len(ids)+room(opt) > m.ctxLen() {
			return nil, fmt.Errorf("%w (%d tokens with the image; the window holds %d with room for the reply)", ErrTooLong, len(ids), m.ctxLen()-room(opt))
		}
	}
	if opt.Audio != "" {
		if dropped > 0 {
			return nil, fmt.Errorf("audio needs the whole conversation in the window")
		}
		if ids, err = m.withAudio(sys, kept, ids, opt.Audio); err != nil {
			return nil, err
		}
		if len(ids)+room(opt) > m.ctxLen() {
			return nil, fmt.Errorf("%w (%d tokens with the audio; the window holds %d with room for the reply)", ErrTooLong, len(ids), m.ctxLen()-room(opt))
		}
	}
	d := &dialog{}
	if err := m.prefill(d, ids); err != nil {
		return nil, err
	}
	return d, nil
}

func (m *Model) transcript(turns []Turn, opt Opt, emit func(string)) (string, error) {
	m.mixOn = true
	m.reply = nil
	defer func() {
		m.mixOn = false
		m.reply = nil
	}()
	d, err := m.begin(turns, opt)
	if err != nil {
		return "", err
	}
	text, err := m.transcriptHES(d, opt, emit)
	if err == nil && hesFile != "" {
		if li := lastUser(turns); li >= 0 {
			m.noteHES(turns[li].Content, text)
		}
	}
	return text, err
}

// transcriptContinue generates with first, and when that pass pauses and
// goOn accepts the text, generates with second on the same dialog. The
// pause does not feed the stop token, so the second pass is the next token.
func (m *Model) transcriptContinue(turns []Turn, first, second Opt, goOn func(string) bool, bridge string, emit1, emit2 func(string)) (string, string, bool, error) {
	d, err := m.begin(turns, first)
	if err != nil {
		return "", "", false, err
	}
	thought, err := m.generate(d, first, emit1)
	if err != nil || !d.hold || goOn == nil || !goOn(thought) {
		return thought, "", false, err
	}
	// The cue is a few tokens on the thought cache. It is not a second prefill
	// of the thought, and it is not shown. The answer sampler then runs.
	if bridge != "" {
		if err := m.step(d, m.pieces(bridge), nil); err != nil {
			return thought, "", false, err
		}
	}
	d.lg = nil
	answer, err := m.generate(d, second, emit2)
	return thought, answer, true, err
}

func (m *Model) raw(prompt string, opt Opt, emit func(string)) (string, error) {
	if err := m.refuse(prompt); err != nil {
		return "", err
	}
	d := &dialog{}
	ids := append(append([]int{}, m.bos...), m.tok.Encode(prompt, true)...)
	if err := m.prefill(d, ids); err != nil {
		return "", err
	}
	return m.generate(d, opt, emit)
}

var (
	liveMu   sync.Mutex
	live     *Model
	liveName string
	chat     *dialog
	chatName string
)

func get(name string) (*Model, error) {
	if live != nil {
		if liveName == name {
			return live, nil
		}
		return nil, fmt.Errorf("%s is loaded; quit and run the other model", liveName)
	}
	meta, err := catalog.Load(name)
	if err != nil {
		return nil, err
	}
	if meta.Family != catalog.FamilyHodge {
		return nil, fmt.Errorf("no hodge model %q", name)
	}
	m, err := open(meta)
	if err != nil {
		return nil, err
	}
	live, liveName = m, name
	dropChat()
	return m, nil
}

// Prepare loads the checkpoint and keeps the weights on the host.
func Prepare(name string) error {
	liveMu.Lock()
	defer liveMu.Unlock()
	_, err := get(name)
	return err
}

// Warm reads system prompts into the cache before the first turn, so it does
// not wait on them: each of side (a stateless pass such as the route pass),
// then the chat's own. Their rows stay on the shelf and in the cache, and a
// turn takes them from there instead of reading them again.
func Warm(name string, side ...string) error {
	liveMu.Lock()
	defer liveMu.Unlock()
	return do(name, func(m *Model) error {
		return m.warm(append(side, systemFor(m)))
	}, nil)
}

// warm prefills, for each system in order, the tokens every first turn under
// it begins with. The last one stays in the cache; the one before it is on the
// shelf.
func (m *Model) warm(systems []string) error {
	if m.host == nil && m.gpu == nil {
		return nil
	}
	t0 := time.Now()
	n := 0
	for _, sys := range systems {
		// What a first turn under sys starts with, whatever the person says.
		a := turnIDs(m.tok, m.kind, m.bos, sys, "a", true)
		b := turnIDs(m.tok, m.kind, m.bos, sys, "Why is the sky blue?", true)
		p := commonPrefix(a, b)
		if p < 2 {
			continue
		}
		if err := m.prefill(&dialog{}, a[:p]); err != nil {
			return err
		}
		n += p
	}
	logf("warm  %d tokens  %s", n, time.Since(t0).Round(time.Millisecond))
	return nil
}

var skillBody string

// UseSkill arms one skill for the next chat. An empty body turns it off.
// The chat cache is dropped so the next turn sees the skill. The weights stay.
func UseSkill(body string) {
	liveMu.Lock()
	skillBody = strings.TrimSpace(body)
	dropChat()
	liveMu.Unlock()
}

func systemFor(m *Model) string {
	if skillBody == "" {
		return m.sys
	}
	return m.sys + "\n\n" + skillBody
}

// Reset drops the chat cache. The checkpoint stays loaded.
func Reset(name string) {
	liveMu.Lock()
	defer liveMu.Unlock()
	if name == "" || name == chatName {
		dropChat()
	}
}

// TranscriptContinue is one stateless chat that may keep generating on the
// same cache after Halt pauses the first pass.
func TranscriptContinue(name string, turns []Turn, first, second Opt, goOn func(string) bool, bridge string, emit1, emit2 func(string)) (thought, answer string, continued bool, err error) {
	liveMu.Lock()
	defer liveMu.Unlock()
	emit1, quiet1 := watchEmit(emit1)
	emit2, quiet2 := watchEmit(emit2)
	err = do(name, func(m *Model) error {
		var e error
		thought, answer, continued, e = m.transcriptContinue(turns, first, second, goOn, bridge, emit1, emit2)
		return e
	}, func() bool { return quiet1() && quiet2() })
	return thought, answer, continued, err
}

// Transcript is one stateless chat. turns keeps the client's history.
func Transcript(name string, turns []Turn, opt Opt, emit func(string)) (string, error) {
	liveMu.Lock()
	defer liveMu.Unlock()
	emit, quiet := watchEmit(emit)
	var text string
	err := do(name, func(m *Model) (err error) {
		text, err = m.transcript(turns, opt, emit)
		return err
	}, quiet)
	return text, err
}

// Raw is a completion of prompt, without the chat template.
func Raw(name, prompt string, opt Opt, emit func(string)) (string, error) {
	liveMu.Lock()
	defer liveMu.Unlock()
	emit, quiet := watchEmit(emit)
	var text string
	err := do(name, func(m *Model) (err error) {
		text, err = m.raw(prompt, opt, emit)
		return err
	}, quiet)
	return text, err
}

// Absorb writes one finished exchange into the chat cache. A looked-up answer
// is the page's own sentences, so it is stored here and the model is not asked
// to rewrite it.
func Absorb(name, user, assistant string) error {
	liveMu.Lock()
	defer liveMu.Unlock()
	return do(name, func(m *Model) error {
		if err := m.refuse(user, assistant); err != nil {
			return err
		}
		if chat == nil || chatName != name {
			dropChat()
			chat, chatName = &dialog{}, name
		}
		reply := m.pieces(assistant)
		if end := m.stopPiece(); end != "" {
			reply = append(reply, m.pieces(end)...)
		}
		ids, err := m.nextTurnAt(user, len(reply), false)
		if err != nil {
			return err
		}
		if err := m.prefill(chat, append(ids, reply...)); err != nil {
			return err
		}
		chatLog = append(chatLog, Turn{Role: "user", Content: user}, Turn{Role: "assistant", Content: assistant})
		m.noteHES(user, assistant)
		return nil
	}, nil)
}

// Continue is the TUI conversation. The first call for a model starts a new chat.
func Continue(name, user string, opt Opt, emit func(string)) (string, error) {
	// Addressed facts are written into the key and value projections for this
	// turn. Plain passages preface this question only. The chat log keeps the
	// question, so the next turn does not still hold these passages.
	// Notes that are off arm nothing and leave the question as it was sent.
	prompt, fact := rag.Apply(user)
	ArmKnowledge(fact)
	prefix := ""
	if user != "" && strings.HasSuffix(prompt, user) && len(prompt) > len(user) {
		prefix = prompt[:len(prompt)-len(user)]
	}
	liveMu.Lock()
	defer liveMu.Unlock()
	emit, quiet := watchEmit(emit)
	var text string
	err := do(name, func(m *Model) error {
		m.mixOn = true
		m.reply = nil
		defer func() {
			m.mixOn = false
			m.reply = nil
		}()
		if chat == nil || chatName != name {
			dropChat()
			chat, chatName = &dialog{}, name
		}
		m.clearImageTurn()
		m.think = opt.Think
		if err := m.refuse(user); err != nil {
			return err
		}
		reserve := room(opt)
		ids, err := m.nextTurn(user, reserve)
		if err != nil {
			return err
		}
		said := user
		if promptedUser != "" {
			said = promptedUser
		}
		use := ids
		shown := said
		withNotes := false
		if model := noteTurn(prefix, said, user); model != said {
			alt := m.turnRouted(model, m.direct)
			if chat.pos+len(alt)+reserve <= m.ctxLen() {
				use = alt
				shown = model
				withNotes = true
			}
		}
		mark := chat.pos
		if opt.Image != "" {
			spliced, serr := m.spliceImage(use, mark == 0, opt.Image, shown)
			if serr != nil {
				return serr
			}
			if mark+len(spliced) > m.ctxLen() {
				return fmt.Errorf("%w (%d tokens with the image; the window holds %d)", ErrTooLong, mark+len(spliced), m.ctxLen())
			}
			use = spliced
			ids = use
		}
		if opt.Audio != "" {
			spliced, serr := m.spliceAudio(use, mark == 0, opt.Audio)
			if serr != nil {
				return serr
			}
			if mark+len(spliced) > m.ctxLen() {
				return fmt.Errorf("%w (%d tokens with the audio; the window holds %d)", ErrTooLong, mark+len(spliced), m.ctxLen())
			}
			use = spliced
			ids = use
		}
		if err := m.prefill(chat, use); err != nil {
			chat.rewind(mark)
			return err
		}
		t, err := m.answerGen(chat, opt, emit)
		text = t
		if withNotes && err != nil && !errors.Is(err, ErrInterrupted) {
			chat.rewind(mark)
			return err
		}
		if withNotes && (err == nil || errors.Is(err, ErrInterrupted)) {
			// Drop the passages out of the cache. The reply was already
			// generated with them. The stored turn is the question alone.
			from := mark + len(use)
			if from > len(chat.ids) {
				from = len(chat.ids)
			}
			asst := append([]int(nil), chat.ids[from:chat.pos]...)
			chat.rewind(mark)
			joined := make([]int, 0, len(ids)+len(asst))
			joined = append(joined, ids...)
			joined = append(joined, asst...)
			if err2 := m.prefill(chat, joined); err2 != nil {
				chat.rewind(mark)
				return err2
			}
		}
		if err == nil || errors.Is(err, ErrInterrupted) {
			// An interrupted reply stays in the cache, so it stays in the log.
			// Ask keeps the channel on the question when said has a recalled basin in front.
			logged := Turn{Role: "user", Content: said, Think: m.think}
			if said != user {
				logged.Ask = user
			}
			chatLog = append(chatLog, logged, Turn{Role: "assistant", Content: text})
			m.noteHES(user, text)
		}
		return err
	}, quiet)
	return text, err
}

// Loaded is the checkpoint held in this process, if any.
func Loaded() (string, bool) {
	liveMu.Lock()
	defer liveMu.Unlock()
	if live == nil {
		return "", false
	}
	return liveName, true
}
