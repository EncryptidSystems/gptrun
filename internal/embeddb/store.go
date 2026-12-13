package embeddb

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"sync"
)

const storeMagic = "EDB1"

// Chunk is one retrieved passage. Fact is a namk adapter blob, empty for a
// plain passage. The bytes are the neuron addresses, not more prompt text.
type Chunk struct {
	ID     uint64
	Source string
	Text   string
	Vec    []float32
	Fact   []byte `json:"-"`
}

// Hit is a chunk plus the hybrid score.
type Hit struct {
	Chunk
	Score float64
	Cos   float64
	BM25  float64
}

// Store is the on-disk library. The file is an ultimate_db database.
// An older EDB1 file is read once and rewritten in that database.
// Vectors are Hodge-5's embedding space. Terms use the same tokenizer
// and BM25 formula as ultimate_db, scored in memory with the vectors.
type Store struct {
	mu     sync.Mutex
	path   string
	Model  string
	Dim    int
	chunks []Chunk
	df     map[string]int
	tf     []map[string]int
	lens   []int
	avg    float64
	scorer *BM25Scorer
}

// openLegacy reads an EDB1 file. Open rewrites it as ultimate_db.
func openLegacy(path string) (*Store, error) {
	s := &Store{path: path, scorer: NewBM25Scorer(), df: map[string]int{}}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != storeMagic {
		return nil, fmt.Errorf("%s: not an embeddb store", path)
	}
	var ver, dim, mlen, count uint32
	if err := binary.Read(f, binary.LittleEndian, &ver); err != nil {
		return nil, err
	}
	if ver != 1 && ver != 2 {
		return nil, fmt.Errorf("%s: version %d", path, ver)
	}
	if err := binary.Read(f, binary.LittleEndian, &dim); err != nil {
		return nil, err
	}
	if err := binary.Read(f, binary.LittleEndian, &mlen); err != nil {
		return nil, err
	}
	mb := make([]byte, mlen)
	if _, err := io.ReadFull(f, mb); err != nil {
		return nil, err
	}
	s.Model = string(mb)
	s.Dim = int(dim)
	if err := binary.Read(f, binary.LittleEndian, &count); err != nil {
		return nil, err
	}
	s.chunks = make([]Chunk, 0, count)
	for i := uint32(0); i < count; i++ {
		var id uint64
		var slen, tlen uint32
		if err := binary.Read(f, binary.LittleEndian, &id); err != nil {
			return nil, err
		}
		if err := binary.Read(f, binary.LittleEndian, &slen); err != nil {
			return nil, err
		}
		sb := make([]byte, slen)
		if _, err := io.ReadFull(f, sb); err != nil {
			return nil, err
		}
		if err := binary.Read(f, binary.LittleEndian, &tlen); err != nil {
			return nil, err
		}
		tb := make([]byte, tlen)
		if _, err := io.ReadFull(f, tb); err != nil {
			return nil, err
		}
		vec := make([]float32, dim)
		if err := binary.Read(f, binary.LittleEndian, vec); err != nil {
			return nil, err
		}
		var fact []byte
		if ver == 2 {
			var flen uint32
			if err := binary.Read(f, binary.LittleEndian, &flen); err != nil {
				return nil, err
			}
			fact = make([]byte, flen)
			if _, err := io.ReadFull(f, fact); err != nil {
				return nil, err
			}
		}
		s.chunks = append(s.chunks, Chunk{ID: id, Source: string(sb), Text: string(tb), Vec: vec, Fact: fact})
	}
	s.reindex()
	return s, nil
}

// Path is the file Open or Save uses.
func (s *Store) Path() string {
	if s == nil {
		return ""
	}
	return s.path
}

// Len is the number of chunks.
func (s *Store) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.chunks)
}

// Note is one named passage. Several chunks with one source collapse to it.
type Note struct {
	Source string
	Text   string
}

// Notes lists passages in the order they were stored. Chunks that share a
// source are one note, joined in store order.
func (s *Store) Notes() []Note {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []Note
	at := map[string]int{}
	for _, c := range s.chunks {
		i, ok := at[c.Source]
		if !ok {
			at[c.Source] = len(out)
			out = append(out, Note{Source: c.Source, Text: c.Text})
			continue
		}
		out[i].Text = strings.TrimSpace(out[i].Text + "\n" + c.Text)
	}
	return out
}

// DropSource removes every chunk with that source. The count is how many left.
func (s *Store) DropSource(source string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	kept := make([]Chunk, 0, len(s.chunks))
	n := 0
	for _, c := range s.chunks {
		if c.Source == source {
			n++
			continue
		}
		kept = append(kept, c)
	}
	if n == 0 {
		return 0
	}
	s.chunks = kept
	s.reindex()
	return n
}

// PutNote stores text under source, replacing any earlier note of that name.
// The vector is the first token window. The stored text is the whole note,
// so a later question can match the tail by terms.
func (s *Store) PutNote(w *Weight, source, text string) error {
	source = strings.TrimSpace(source)
	text = strings.TrimSpace(text)
	if source == "" || text == "" {
		return fmt.Errorf("empty note")
	}
	if w == nil {
		return fmt.Errorf("no embedding")
	}
	window := text
	if parts := Chunks(w.Tok, text); len(parts) > 0 {
		window = parts[0]
	}
	vec, err := w.Embed(window)
	if err != nil {
		return err
	}
	s.DropSource(source)
	if s.Model == "" {
		s.Model = w.Path
	}
	return s.Put(source, text, vec)
}

// Put stores one passage. vec is copied and L2-normalized.
func (s *Store) Put(source, text string, vec []float32) error {
	return s.PutFact(source, text, vec, nil)
}

// PutFact stores one passage and its neuron adapter. fact may be nil.
func (s *Store) PutFact(source, text string, vec []float32, fact []byte) error {
	text = strings.TrimSpace(text)
	if text == "" {
		return fmt.Errorf("empty chunk")
	}
	unit, err := normalize(vec)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.Dim == 0 {
		s.Dim = len(unit)
	}
	if len(unit) != s.Dim {
		return fmt.Errorf("vector is %d, store is %d", len(unit), s.Dim)
	}
	for _, c := range s.chunks {
		if c.Source == source && c.Text == text {
			return nil
		}
	}
	id := uint64(1)
	if n := len(s.chunks); n > 0 {
		id = s.chunks[n-1].ID + 1
	}
	var blob []byte
	if len(fact) > 0 {
		blob = append([]byte(nil), fact...)
	}
	s.chunks = append(s.chunks, Chunk{ID: id, Source: source, Text: text, Vec: unit, Fact: blob})
	s.reindex()
	return nil
}

func normalize(vec []float32) ([]float32, error) {
	if len(vec) == 0 {
		return nil, fmt.Errorf("empty vector")
	}
	var ss float64
	for _, v := range vec {
		ss += float64(v) * float64(v)
	}
	if ss == 0 {
		return nil, fmt.Errorf("zero vector")
	}
	out := make([]float32, len(vec))
	scale := float32(1 / math.Sqrt(ss))
	for i, v := range vec {
		out[i] = v * scale
	}
	return out, nil
}

func (s *Store) reindex() {
	s.df = map[string]int{}
	s.tf = make([]map[string]int, len(s.chunks))
	s.lens = make([]int, len(s.chunks))
	var sum int
	for i, c := range s.chunks {
		terms := Tokenize(c.Text)
		s.lens[i] = len(terms)
		sum += len(terms)
		tf := map[string]int{}
		seen := map[string]bool{}
		for _, t := range terms {
			tf[t]++
			if !seen[t] {
				s.df[t]++
				seen[t] = true
			}
		}
		s.tf[i] = tf
	}
	if len(s.chunks) > 0 {
		s.avg = float64(sum) / float64(len(s.chunks))
	}
}

// IndexText embeds text with w and stores the chunks.
func (s *Store) IndexText(w *Weight, source, text string) (int, error) {
	if w == nil {
		return 0, fmt.Errorf("no embedding")
	}
	if s.Model == "" {
		s.Model = w.Path
	}
	n := 0
	for _, piece := range Chunks(w.Tok, text) {
		vec, err := w.Embed(piece)
		if err != nil {
			return n, err
		}
		if err := s.Put(source, piece, vec); err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

// Save writes the store as an ultimate_db file and renames it into place.
func (s *Store) Save() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.saveUDB()
}

// Search mixes cosine similarity in the embedding space with BM25.
// k is the maximum number of hits. A weak match is left out.
func (s *Store) Search(q []float32, text string, k int) []Hit {
	s.mu.Lock()
	defer s.mu.Unlock()
	if k <= 0 || len(s.chunks) == 0 || len(q) != s.Dim {
		return nil
	}
	qv, err := normalize(q)
	if err != nil {
		return nil
	}
	qterms := once(Tokenize(text))
	type row struct {
		i   int
		cos float64
		bm  float64
	}
	rows := make([]row, len(s.chunks))
	var maxBM float64
	for i := range s.chunks {
		var dot float64
		for d, v := range s.chunks[i].Vec {
			dot += float64(v) * float64(qv[d])
		}
		bm := s.bm25(i, qterms)
		if bm > maxBM {
			maxBM = bm
		}
		rows[i] = row{i: i, cos: dot, bm: bm}
	}
	best := make([]Hit, 0, k)
	for _, r := range rows {
		bmN := 0.0
		if maxBM > 0 {
			bmN = r.bm / maxBM
		}
		score := 0.6*r.cos + 0.4*bmN
		keep := r.cos >= 0.35 || r.bm > 0
		if !keep || score <= 0 {
			continue
		}
		h := Hit{Chunk: s.chunks[r.i], Score: score, Cos: r.cos, BM25: r.bm}
		h.Vec = nil
		insertHit(&best, h, k)
	}
	return best
}

func insertHit(best *[]Hit, h Hit, k int) {
	b := *best
	i := 0
	for i < len(b) && b[i].Score >= h.Score {
		i++
	}
	if i == k {
		return
	}
	b = append(b, Hit{})
	copy(b[i+1:], b[i:])
	b[i] = h
	if len(b) > k {
		b = b[:k]
	}
	*best = b
}

func (s *Store) bm25(i int, terms []string) float64 {
	if len(terms) == 0 || s.scorer == nil {
		return 0
	}
	var score float64
	tf := s.tf[i]
	for _, t := range terms {
		n := tf[t]
		if n == 0 {
			continue
		}
		score += s.scorer.Score(float64(n), float64(s.lens[i]), s.avg, len(s.chunks), s.df[t])
	}
	return score
}
