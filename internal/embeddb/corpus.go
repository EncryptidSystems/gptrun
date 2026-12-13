package embeddb

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Corpus is a disk library scored with the ultimate_db BM25 formula.
// Hodge-5 reranks the shortlist at query time. The passages themselves stay on disk.
type Corpus struct {
	dir    string
	docs   *os.File
	offs   []int64
	lens   []int
	post   map[string][]posting
	scorer *BM25Scorer
	avg    float64
}

type posting struct {
	doc uint32
	tf  uint16
}

// DefaultCorpus is the cyber-security library on D:.
// index-corpus still writes here unless -out is set, so a second library cannot replace it.
func DefaultCorpus() string {
	if v := os.Getenv("EMBEDDB_CORPUS"); v != "" {
		return v
	}
	return `D:\datasets\Vyber07-cyber-security\corpus`
}

// Corpora is every disk library searched at query time.
// EMBEDDB_CORPUS overrides the list. On Windows, separate paths with ';'.
// OpenCodeInstruct stays on disk and is not opened unless that variable names it.
func Corpora() []string {
	if v := strings.TrimSpace(os.Getenv("EMBEDDB_CORPUS")); v != "" {
		var out []string
		for _, p := range strings.Split(v, string(os.PathListSeparator)) {
			p = strings.TrimSpace(p)
			if p != "" {
				out = append(out, p)
			}
		}
		return out
	}
	return []string{
		`D:\datasets\Vyber07-cyber-security\corpus`,
	}
}

// OpenCorpora opens the libraries that exist and hold passages.
func OpenCorpora(dirs []string) []*Corpus {
	return OpenCorporaProgress(dirs, nil)
}

// CorpusBytes is the on-disk size of the index a library reads at open.
// The passage file stays on disk and is not included. A missing library is 0.
func CorpusBytes(dir string) int64 {
	var n int64
	for _, name := range []string{"offs.bin", "postings.bin"} {
		st, err := os.Stat(filepath.Join(dir, name))
		if err != nil || st.IsDir() {
			return 0
		}
		n += st.Size()
	}
	if st, err := os.Stat(filepath.Join(dir, "docs.dat")); err != nil || st.IsDir() {
		return 0
	}
	return n
}

// OpenCorporaProgress opens dirs. prog receives bytes read and the sum of the
// index files, and may be nil. The callback runs on the open goroutine.
func OpenCorporaProgress(dirs []string, prog func(read, total int64)) []*Corpus {
	var total int64
	var use []string
	for _, dir := range dirs {
		n := CorpusBytes(dir)
		if n == 0 {
			continue
		}
		use = append(use, dir)
		total += n
	}
	m := &meter{total: total, fn: prog}
	if total > 0 {
		m.step = total / 100
		if m.step < 1 {
			m.step = 1
		}
	}
	var out []*Corpus
	for _, dir := range use {
		c, err := openCorpus(dir, m)
		if err != nil || c.Len() == 0 {
			if c != nil {
				_ = c.Close()
			}
			continue
		}
		out = append(out, c)
	}
	if prog != nil && total > 0 && len(out) > 0 {
		prog(total, total)
	}
	return out
}

// OpenCorpus reads a built library. A missing directory is an error.
func OpenCorpus(dir string) (*Corpus, error) {
	return openCorpus(dir, nil)
}

func openCorpus(dir string, m *meter) (*Corpus, error) {
	docs, err := os.Open(filepath.Join(dir, "docs.dat"))
	if err != nil {
		return nil, err
	}
	offs, err := readOffs(filepath.Join(dir, "offs.bin"), m)
	if err != nil {
		docs.Close()
		return nil, err
	}
	post, lens, avg, err := readPosts(filepath.Join(dir, "postings.bin"), m)
	if err != nil {
		docs.Close()
		return nil, err
	}
	return &Corpus{
		dir:    dir,
		docs:   docs,
		offs:   offs,
		lens:   lens,
		post:   post,
		scorer: NewBM25Scorer(),
		avg:    avg,
	}, nil
}

// meter counts bytes read from the index files. fn is called as the read crosses
// each step, and when the planned total is reached.
type meter struct {
	n, next, step, total int64
	fn                   func(read, total int64)
}

func (m *meter) add(n int) {
	if m == nil || m.fn == nil || m.total <= 0 || n <= 0 {
		return
	}
	m.n += int64(n)
	if m.n < m.next && m.n < m.total {
		return
	}
	got := m.n
	if got > m.total {
		got = m.total
	}
	m.fn(got, m.total)
	if m.step < 1 {
		m.step = 1
	}
	m.next = m.n + m.step
}

type metered struct {
	r io.Reader
	m *meter
}

func (r metered) Read(p []byte) (int, error) {
	n, err := r.r.Read(p)
	r.m.add(n)
	return n, err
}

// Close releases the passage file.
func (c *Corpus) Close() error {
	if c == nil || c.docs == nil {
		return nil
	}
	err := c.docs.Close()
	c.docs = nil
	return err
}

// Len is the number of passages.
func (c *Corpus) Len() int {
	if c == nil {
		return 0
	}
	return len(c.lens)
}

// BuildCorpus reads dataset files under src and writes a library to dir.
func BuildCorpus(src, dir string) (int, error) {
	return BuildCorpusRoots([]string{src}, dir)
}

// BuildCorpusRoots writes one library from several source trees.
// A later call replaces the library. It does not append.
func BuildCorpusRoots(srcs []string, dir string) (int, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return 0, err
	}
	docs, err := os.Create(filepath.Join(dir, "docs.dat"))
	if err != nil {
		return 0, err
	}
	defer docs.Close()
	bw := bufio.NewWriterSize(docs, 1<<20)
	var offs []int64
	var lens []int
	post := map[string][]posting{}
	seen := map[uint64]struct{}{}
	var pos int64
	var sum int
	var walkErr error
	for _, src := range srcs {
		if strings.TrimSpace(src) == "" {
			continue
		}
		walkErr = filepath.WalkDir(src, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				if path == dir {
					return filepath.SkipDir
				}
				return nil
			}
			base := strings.ToLower(filepath.Base(path))
			if base == "manifest.json" || base == "fetch.log" || strings.HasSuffix(base, ".part") {
				return nil
			}
			low := strings.ToLower(path)
			switch {
			case strings.HasSuffix(low, ".json"), strings.HasSuffix(low, ".jsonl"),
				strings.HasSuffix(low, ".md"), strings.HasSuffix(low, ".txt"), strings.HasSuffix(low, ".csv"),
				strings.HasSuffix(low, ".bib"), strings.HasSuffix(low, ".htm"), strings.HasSuffix(low, ".html"):
			default:
				return nil
			}
			recs, err := Records(path)
			if err != nil {
				return fmt.Errorf("%s: %w", path, err)
			}
			for _, text := range recs {
				text = strings.TrimSpace(text)
				if len(text) < 40 {
					continue
				}
				h := fnv.New64a()
				_, _ = h.Write([]byte(text))
				sum64 := h.Sum64()
				if _, ok := seen[sum64]; ok {
					continue
				}
				seen[sum64] = struct{}{}
				terms := Tokenize(text)
				if len(terms) == 0 {
					continue
				}
				offs = append(offs, pos)
				n, err := writeDoc(bw, path, text)
				if err != nil {
					return err
				}
				pos += int64(n)
				if len(terms) > 65535 {
					terms = terms[:65535]
				}
				lens = append(lens, len(terms))
				sum += len(terms)
				tf := map[string]uint16{}
				for _, t := range terms {
					if tf[t] < 65535 {
						tf[t]++
					}
				}
				id := uint32(len(lens) - 1)
				for t, n := range tf {
					post[t] = append(post[t], posting{doc: id, tf: n})
				}
				if len(lens)%20000 == 0 {
					fmt.Fprintf(os.Stderr, "passages %d\n", len(lens))
				}
			}
			return nil
		})
		if walkErr != nil {
			break
		}
	}
	if walkErr != nil {
		return 0, walkErr
	}
	if err := bw.Flush(); err != nil {
		return 0, err
	}
	offs = append(offs, pos)
	if err := writeOffs(filepath.Join(dir, "offs.bin"), offs); err != nil {
		return 0, err
	}
	avg := 1.0
	if len(lens) > 0 {
		avg = float64(sum) / float64(len(lens))
	}
	if err := writePosts(filepath.Join(dir, "postings.bin"), post, lens, avg); err != nil {
		return 0, err
	}
	return len(lens), nil
}

func writeDoc(w io.Writer, source, text string) (int, error) {
	sb, tb := []byte(source), []byte(text)
	var hdr [8]byte
	binary.LittleEndian.PutUint32(hdr[0:4], uint32(len(sb)))
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(len(tb)))
	n, err := w.Write(hdr[:])
	if err != nil {
		return n, err
	}
	m, err := w.Write(sb)
	n += m
	if err != nil {
		return n, err
	}
	m, err = w.Write(tb)
	return n + m, err
}

func writeOffs(path string, offs []int64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, uint32(len(offs))); err != nil {
		return err
	}
	return binary.Write(f, binary.LittleEndian, offs)
}

func readOffs(path string, m *meter) ([]int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(metered{r: f, m: m}, 1<<20)
	var n uint32
	if err := binary.Read(br, binary.LittleEndian, &n); err != nil {
		return nil, err
	}
	offs := make([]int64, n)
	if err := binary.Read(br, binary.LittleEndian, offs); err != nil {
		return nil, err
	}
	return offs, nil
}

func writePosts(path string, post map[string][]posting, lens []int, avg float64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	bw := bufio.NewWriterSize(f, 1<<20)
	if err := binary.Write(bw, binary.LittleEndian, uint32(len(lens))); err != nil {
		return err
	}
	if err := binary.Write(bw, binary.LittleEndian, avg); err != nil {
		return err
	}
	for _, n := range lens {
		u := uint16(n)
		if n > 65535 {
			u = 65535
		}
		if err := binary.Write(bw, binary.LittleEndian, u); err != nil {
			return err
		}
	}
	terms := make([]string, 0, len(post))
	for t := range post {
		if len(t) == 0 || len(t) > 65535 {
			continue
		}
		terms = append(terms, t)
	}
	sort.Strings(terms)
	if err := binary.Write(bw, binary.LittleEndian, uint32(len(terms))); err != nil {
		return err
	}
	for _, t := range terms {
		tb := []byte(t)
		if len(tb) > 65535 {
			continue
		}
		posts := post[t]
		if err := binary.Write(bw, binary.LittleEndian, uint16(len(tb))); err != nil {
			return err
		}
		if _, err := bw.Write(tb); err != nil {
			return err
		}
		if err := binary.Write(bw, binary.LittleEndian, uint32(len(posts))); err != nil {
			return err
		}
		for _, p := range posts {
			if err := binary.Write(bw, binary.LittleEndian, p.doc); err != nil {
				return err
			}
			if err := binary.Write(bw, binary.LittleEndian, p.tf); err != nil {
				return err
			}
		}
	}
	return bw.Flush()
}

func readPosts(path string, m *meter) (map[string][]posting, []int, float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(metered{r: f, m: m}, 1<<20)
	var nDocs, nTerms uint32
	var avg float64
	if err := binary.Read(br, binary.LittleEndian, &nDocs); err != nil {
		return nil, nil, 0, err
	}
	if err := binary.Read(br, binary.LittleEndian, &avg); err != nil {
		return nil, nil, 0, err
	}
	lens := make([]int, nDocs)
	for i := range lens {
		var u uint16
		if err := binary.Read(br, binary.LittleEndian, &u); err != nil {
			return nil, nil, 0, err
		}
		lens[i] = int(u)
	}
	if err := binary.Read(br, binary.LittleEndian, &nTerms); err != nil {
		return nil, nil, 0, err
	}
	post := make(map[string][]posting, nTerms)
	for i := uint32(0); i < nTerms; i++ {
		var ln uint16
		if err := binary.Read(br, binary.LittleEndian, &ln); err != nil {
			return nil, nil, 0, err
		}
		tb := make([]byte, ln)
		if _, err := io.ReadFull(br, tb); err != nil {
			return nil, nil, 0, err
		}
		var np uint32
		if err := binary.Read(br, binary.LittleEndian, &np); err != nil {
			return nil, nil, 0, err
		}
		posts := make([]posting, np)
		for j := range posts {
			if err := binary.Read(br, binary.LittleEndian, &posts[j].doc); err != nil {
				return nil, nil, 0, err
			}
			if err := binary.Read(br, binary.LittleEndian, &posts[j].tf); err != nil {
				return nil, nil, 0, err
			}
		}
		post[string(tb)] = posts
	}
	return post, lens, avg, nil
}

type scored struct {
	doc uint32
	bm  float64
}

// SearchBM25 returns the best lexical matches. k is the maximum.
func (c *Corpus) SearchBM25(text string, k int) ([]Hit, error) {
	if c == nil || k <= 0 || c.Len() == 0 {
		return nil, nil
	}
	terms := once(Tokenize(text))
	if len(terms) == 0 {
		return nil, nil
	}
	score := map[uint32]float64{}
	for _, t := range terms {
		posts := c.post[t]
		df := len(posts)
		if df == 0 {
			continue
		}
		for _, p := range posts {
			if int(p.doc) >= len(c.lens) {
				continue
			}
			score[p.doc] += c.scorer.Score(float64(p.tf), float64(c.lens[p.doc]), c.avg, len(c.lens), df)
		}
	}
	if len(score) == 0 {
		return nil, nil
	}
	rows := make([]scored, 0, len(score))
	for doc, bm := range score {
		rows = append(rows, scored{doc: doc, bm: bm})
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].bm == rows[j].bm {
			return rows[i].doc < rows[j].doc
		}
		return rows[i].bm > rows[j].bm
	})
	if len(rows) > k {
		rows = rows[:k]
	}
	hits := make([]Hit, 0, len(rows))
	for _, row := range rows {
		src, text, err := c.doc(row.doc)
		if err != nil {
			return nil, err
		}
		hits = append(hits, Hit{
			Chunk: Chunk{ID: uint64(row.doc), Source: src, Text: text},
			Score: row.bm,
			BM25:  row.bm,
		})
	}
	return hits, nil
}

// Rerank scores each hit by token attention mixed with its BM25.
// Cos is that attention: each content token of the question takes its best
// match in the passage. A mean of the whole passage is not used.
func Rerank(weight *Weight, question string, hits []Hit) ([]Hit, error) {
	if weight == nil || len(hits) == 0 {
		return hits, nil
	}
	qv, err := weight.tokenRows(question)
	if err != nil {
		return hits, err
	}
	var maxBM float64
	for _, h := range hits {
		if h.BM25 > maxBM {
			maxBM = h.BM25
		}
	}
	for i := range hits {
		dv, err := weight.tokenRows(clip(hits[i].Text))
		if err != nil {
			continue
		}
		attn := tokenAttention(qv, dv)
		hits[i].Cos = attn
		bmN := 0.0
		if maxBM > 0 {
			bmN = hits[i].BM25 / maxBM
		}
		hits[i].Score = 0.55*attn + 0.45*bmN
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	return hits, nil
}

// SearchLibraries takes a BM25 shortlist from each corpus, reranks each shortlist,
// and keeps the global top k. The rerank is token attention with the same
// embedding rows Hodge-5, Hodge-5.1, and Hodge-5o share. BM25 is normalized
// inside each shortlist.
func SearchLibraries(corpora []*Corpus, weight *Weight, question string, shortlist, k int) ([]Hit, error) {
	if shortlist <= 0 {
		shortlist = 12
	}
	var hits []Hit
	for _, c := range corpora {
		found, err := c.SearchBM25(question, shortlist)
		if err != nil {
			return nil, err
		}
		if len(found) == 0 {
			continue
		}
		if weight != nil {
			found, err = Rerank(weight, question, found)
			if err != nil {
				return nil, err
			}
		}
		hits = append(hits, found...)
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score == hits[j].Score {
			return hits[i].Source < hits[j].Source
		}
		return hits[i].Score > hits[j].Score
	})
	if k > 0 && len(hits) > k {
		hits = hits[:k]
	}
	return hits, nil
}

// Relevant drops passages that do not share the question's words.
// Mean-pooled Hodge-5 rows score unrelated English as a near match, so cosine
// alone will attach a README or an AWS manual page to a PHP question.
func Relevant(question string, hits []Hit) []Hit {
	terms := contentTerms(question)
	if len(terms) == 0 || len(hits) == 0 {
		return nil
	}
	need := 1
	if len(terms) >= 4 {
		need = 2
	}
	var out []Hit
	for _, h := range hits {
		blob := strings.ToLower(h.Text)
		n := 0
		for _, t := range terms {
			if strings.Contains(blob, t) {
				n++
			}
		}
		if n >= need {
			out = append(out, h)
		}
	}
	return out
}

// Diverse keeps up to k passages. A passage whose opening lines use the
// question's own words comes first, ahead of a higher lexical score that
// only mentions those words later. Later slots skip a passage that repeats
// a slot already taken, so three notes are not three copies of one page.
func Diverse(question string, hits []Hit, k int) []Hit {
	if k <= 0 || len(hits) == 0 {
		return nil
	}
	hits = preferLead(question, hits)
	if len(hits) == 1 || k == 1 {
		return hits[:1]
	}
	bags := make([]map[string]struct{}, len(hits))
	for i, h := range hits {
		bags[i] = map[string]struct{}{}
		for _, t := range contentTerms(h.Text) {
			bags[i][t] = struct{}{}
		}
	}
	var chosen []int
	used := map[int]bool{}
	take := func(max float64) {
		for i := range hits {
			if used[i] || len(chosen) >= k {
				continue
			}
			skip := false
			for _, c := range chosen {
				if jaccard(bags[i], bags[c]) > max {
					skip = true
					break
				}
			}
			if skip {
				continue
			}
			used[i] = true
			chosen = append(chosen, i)
		}
	}
	take(0.45)
	out := make([]Hit, len(chosen))
	for i, id := range chosen {
		out[i] = hits[id]
	}
	return out
}

// preferLead moves passages whose opening uses the question's words ahead of
// the others. Ties keep the incoming order, which is the search rank.
func preferLead(question string, hits []Hit) []Hit {
	q := contentTerms(question)
	if len(q) == 0 || len(hits) < 2 {
		return hits
	}
	type row struct {
		h    Hit
		lead int
		i    int
	}
	rows := make([]row, len(hits))
	for i, h := range hits {
		rows[i] = row{h: h, lead: leadHit(q, h.Text), i: i}
	}
	sort.SliceStable(rows, func(a, b int) bool {
		if rows[a].lead != rows[b].lead {
			return rows[a].lead > rows[b].lead
		}
		return rows[a].i < rows[b].i
	})
	out := make([]Hit, len(hits))
	for i := range rows {
		out[i] = rows[i].h
	}
	return out
}

func leadHit(terms []string, text string) int {
	head := text
	if len(head) > 400 {
		head = head[:400]
	}
	head = strings.ToLower(head)
	n := 0
	for _, t := range terms {
		if strings.Contains(head, t) {
			n++
		}
	}
	return n
}

func jaccard(a, b map[string]struct{}) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	inter := 0
	for t := range a {
		if _, ok := b[t]; ok {
			inter++
		}
	}
	union := len(a) + len(b) - inter
	if union == 0 {
		return 0
	}
	return float64(inter) / float64(union)
}

func contentTerms(text string) []string {
	seen := map[string]struct{}{}
	var out []string
	for _, t := range Tokenize(text) {
		if len(t) < 3 || stopword(t) {
			continue
		}
		allDigit := true
		for _, r := range t {
			if r < '0' || r > '9' {
				allDigit = false
				break
			}
		}
		if allDigit {
			continue
		}
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		out = append(out, t)
	}
	return out
}

func stopword(t string) bool {
	switch t {
	case "the", "and", "for", "how", "does", "what", "why", "when", "where",
		"with", "from", "that", "this", "are", "was", "you", "your", "can",
		"would", "should", "about", "into", "not", "our", "have", "has",
		"but", "its", "it's", "they", "them", "then", "than", "also", "just",
		"using", "used", "use", "via", "per", "any", "all", "some", "such":
		return true
	default:
		return false
	}
}

func (c *Corpus) doc(id uint32) (string, string, error) {
	if int(id)+1 >= len(c.offs) {
		return "", "", fmt.Errorf("doc %d", id)
	}
	start, end := c.offs[id], c.offs[id+1]
	buf := make([]byte, end-start)
	if _, err := c.docs.ReadAt(buf, start); err != nil {
		return "", "", err
	}
	if len(buf) < 8 {
		return "", "", fmt.Errorf("short doc %d", id)
	}
	sl := binary.LittleEndian.Uint32(buf[0:4])
	tl := binary.LittleEndian.Uint32(buf[4:8])
	if 8+int(sl)+int(tl) > len(buf) {
		return "", "", fmt.Errorf("bad doc %d", id)
	}
	src := string(buf[8 : 8+sl])
	text := string(buf[8+sl : 8+sl+tl])
	return src, text, nil
}
