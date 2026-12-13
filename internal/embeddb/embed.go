package embeddb

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Weight is one checkpoint's token embedding, read row by row.
// Hodge-5 stores it as model.embed_tokens.weight BF16 [vocab, hidden]
// in the ternary safetensors next to the BNZ4 file.
type Weight struct {
	Path string
	Tok  *Tokenizer
	rows int
	dim  int
	base int64
	kind string
	f    *os.File
}

// Dim is the embedding width.
func (w *Weight) Dim() int {
	if w == nil {
		return 0
	}
	return w.dim
}

// Rows is the vocabulary the matrix covers.
func (w *Weight) Rows() int { return w.rows }

// Close releases the checkpoint file. The tokenizer stays in memory.
func (w *Weight) Close() error {
	if w == nil || w.f == nil {
		return nil
	}
	err := w.f.Close()
	w.f = nil
	return err
}

// Resolve finds tokenizer.json and the safetensors file that holds
// model.embed_tokens.weight. path may be that file or its directory.
func Resolve(path string) (weightPath, tokPath string, err error) {
	st, err := os.Stat(path)
	if err != nil {
		return "", "", err
	}
	dir := path
	if !st.IsDir() {
		dir = filepath.Dir(path)
		if strings.HasSuffix(strings.ToLower(path), ".safetensors") {
			if ok, _ := hasEmbed(path); ok {
				tok := filepath.Join(dir, "tokenizer.json")
				if _, err := os.Stat(tok); err != nil {
					return "", "", fmt.Errorf("%s: no tokenizer.json", dir)
				}
				return path, tok, nil
			}
		}
	}
	tok := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(tok); err != nil {
		return "", "", fmt.Errorf("%s: no tokenizer.json", dir)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", "", err
	}
	var cands []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		low := strings.ToLower(e.Name())
		if !strings.HasSuffix(low, ".safetensors") {
			continue
		}
		if low == "vocab.float.safetensors" || low == "volume.safetensors" || strings.Contains(low, "cochain") {
			continue
		}
		cands = append(cands, filepath.Join(dir, e.Name()))
	}
	sort.Strings(cands)
	for _, c := range cands {
		ok, err := hasEmbed(c)
		if err != nil {
			return "", "", err
		}
		if ok {
			return c, tok, nil
		}
	}
	return "", "", fmt.Errorf("%s: no model.embed_tokens.weight", dir)
}

type tensorInfo struct {
	Dtype string  `json:"dtype"`
	Shape []int   `json:"shape"`
	Off   []int64 `json:"data_offsets"`
}

func hasEmbed(path string) (bool, error) {
	_, _, _, _, err := embedSpan(path)
	if err != nil {
		if os.IsNotExist(err) {
			return false, err
		}
		return false, nil
	}
	return true, nil
}

func embedSpan(path string) (base int64, rows, dim int, dtype string, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, 0, "", err
	}
	defer f.Close()
	var nb [8]byte
	if _, err := f.Read(nb[:]); err != nil {
		return 0, 0, 0, "", err
	}
	n := int64(binary.LittleEndian.Uint64(nb[:]))
	st, err := f.Stat()
	if err != nil {
		return 0, 0, 0, "", err
	}
	if n <= 0 || n > st.Size()-8 || n > 64<<20 {
		return 0, 0, 0, "", fmt.Errorf("%s: not safetensors", path)
	}
	hb := make([]byte, n)
	if _, err := f.Read(hb); err != nil {
		return 0, 0, 0, "", err
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(hb, &hdr); err != nil {
		return 0, 0, 0, "", fmt.Errorf("%s: not safetensors", path)
	}
	raw, ok := hdr["model.embed_tokens.weight"]
	if !ok {
		return 0, 0, 0, "", fmt.Errorf("%s: no model.embed_tokens.weight", path)
	}
	var info tensorInfo
	if err := json.Unmarshal(raw, &info); err != nil {
		return 0, 0, 0, "", err
	}
	if len(info.Shape) != 2 || len(info.Off) != 2 || info.Shape[0] <= 0 || info.Shape[1] <= 0 {
		return 0, 0, 0, "", fmt.Errorf("%s: embed shape %v", path, info.Shape)
	}
	width := elemSize(info.Dtype)
	if width == 0 {
		return 0, 0, 0, "", fmt.Errorf("%s: embed dtype %s", path, info.Dtype)
	}
	want := int64(info.Shape[0]) * int64(info.Shape[1]) * int64(width)
	if info.Off[1]-info.Off[0] != want {
		return 0, 0, 0, "", fmt.Errorf("%s: embed is %d bytes, want %d", path, info.Off[1]-info.Off[0], want)
	}
	return 8 + n + info.Off[0], info.Shape[0], info.Shape[1], info.Dtype, nil
}

func elemSize(dt string) int {
	switch dt {
	case "F32":
		return 4
	case "F16", "BF16":
		return 2
	default:
		return 0
	}
}

// OpenWeight loads the tokenizer and opens the embedding matrix.
func OpenWeight(path string) (*Weight, error) {
	weight, tokPath, err := Resolve(path)
	if err != nil {
		return nil, err
	}
	base, rows, dim, dtype, err := embedSpan(weight)
	if err != nil {
		return nil, err
	}
	tok, err := Load(tokPath)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(weight)
	if err != nil {
		return nil, err
	}
	return &Weight{
		Path: weight,
		Tok:  tok,
		rows: rows,
		dim:  dim,
		base: base,
		kind: dtype,
		f:    f,
	}, nil
}

func (w *Weight) readRow(id int, buf []byte, dst []float32) error {
	width := elemSize(w.kind)
	need := w.dim * width
	if len(buf) < need || len(dst) < w.dim {
		return fmt.Errorf("row buffer")
	}
	off := w.base + int64(id)*int64(need)
	if _, err := w.f.ReadAt(buf[:need], off); err != nil {
		return fmt.Errorf("row %d: %w", id, err)
	}
	switch w.kind {
	case "BF16":
		for j := 0; j < w.dim; j++ {
			dst[j] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(buf[2*j:])) << 16)
		}
	case "F16":
		for j := 0; j < w.dim; j++ {
			dst[j] = f16(binary.LittleEndian.Uint16(buf[2*j:]))
		}
	default:
		for j := 0; j < w.dim; j++ {
			dst[j] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*j:]))
		}
	}
	return nil
}

func f16(h uint16) float32 {
	sign := uint32(h>>15) << 31
	e := int(h>>10) & 31
	m := uint32(h & 1023)
	switch {
	case e == 0:
		return math.Float32frombits(sign) + float32(m)*float32(math.Ldexp(1, -24))*sgn(sign)
	case e == 31:
		return math.Float32frombits(sign | 0x7f800000 | m<<13)
	}
	return math.Float32frombits(sign | uint32(e+112)<<23 | m<<13)
}

func sgn(sign uint32) float32 {
	if sign != 0 {
		return -1
	}
	return 1
}

// Embed is the L2-normalized mean of the token rows. Specials are left out.
// Stored vectors use this mean. A library rerank uses tokenAttention instead,
// because the mean of ordinary English sits near 0.9 for every passage.
func (w *Weight) Embed(text string) ([]float32, error) {
	if w == nil || w.f == nil {
		return nil, fmt.Errorf("embedding is closed")
	}
	ids := w.Tok.Encode(text, false)
	acc := make([]float32, w.dim)
	row := make([]float32, w.dim)
	buf := make([]byte, w.dim*elemSize(w.kind))
	n := 0
	for _, id := range ids {
		if id < 0 || id >= w.rows || w.Tok.IsSpecial(id) {
			continue
		}
		if err := w.readRow(id, buf, row); err != nil {
			return nil, err
		}
		for i := range acc {
			acc[i] += row[i]
		}
		n++
	}
	if n == 0 {
		return nil, fmt.Errorf("no tokens in %q", text)
	}
	inv := float32(1) / float32(n)
	var ss float64
	for i := range acc {
		acc[i] *= inv
		ss += float64(acc[i]) * float64(acc[i])
	}
	if ss == 0 {
		return acc, nil
	}
	scale := float32(1 / math.Sqrt(ss))
	for i := range acc {
		acc[i] *= scale
	}
	return acc, nil
}

// tokenRows are the L2-normalized rows of the content tokens in text.
// Stopwords and pieces shorter than three letters are left out, so function
// words do not vote. The caller scores each query row against the passage.
func (w *Weight) tokenRows(text string) ([][]float32, error) {
	if w == nil || w.f == nil {
		return nil, fmt.Errorf("embedding is closed")
	}
	ids := w.Tok.Encode(text, false)
	row := make([]float32, w.dim)
	buf := make([]byte, w.dim*elemSize(w.kind))
	var out [][]float32
	for _, id := range ids {
		if id < 0 || id >= w.rows || w.Tok.IsSpecial(id) || !contentPiece(w.Tok, id) {
			continue
		}
		if err := w.readRow(id, buf, row); err != nil {
			return nil, err
		}
		var ss float64
		for _, x := range row {
			ss += float64(x) * float64(x)
		}
		if ss == 0 {
			continue
		}
		scale := float32(1 / math.Sqrt(ss))
		v := make([]float32, w.dim)
		for i, x := range row {
			v[i] = x * scale
		}
		out = append(out, v)
	}
	return out, nil
}

func contentPiece(t *Tokenizer, id int) bool {
	p := strings.ToLower(strings.TrimSpace(string(t.Bytes(id))))
	if len(p) < 3 || stopword(p) {
		return false
	}
	return true
}

// tokenAttention is the mean, over query tokens, of the best cosine in the passage.
func tokenAttention(q, d [][]float32) float64 {
	if len(q) == 0 || len(d) == 0 {
		return 0
	}
	var sum float64
	for _, qv := range q {
		best := -1.0
		for _, dv := range d {
			var dot float64
			for i := range qv {
				dot += float64(qv[i]) * float64(dv[i])
			}
			if dot > best {
				best = dot
			}
		}
		sum += best
	}
	return sum / float64(len(q))
}
