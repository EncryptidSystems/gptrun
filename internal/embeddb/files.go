package embeddb

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"gptrun/internal/namk"
)

// IndexPath reads one file or walks a directory and stores its text.
func (s *Store) IndexPath(w *Weight, path string) (int, error) {
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	if st.IsDir() {
		n := 0
		err := filepath.WalkDir(path, func(p string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				name := d.Name()
				if name == ".git" || name == "store" {
					return filepath.SkipDir
				}
				return nil
			}
			if !wantFile(p) {
				return nil
			}
			c, err := s.indexOne(w, p)
			n += c
			return err
		})
		return n, err
	}
	if !wantFile(path) {
		return 0, fmt.Errorf("%s: unsupported file", path)
	}
	return s.indexOne(w, path)
}

func wantFile(path string) bool {
	base := strings.ToLower(filepath.Base(path))
	switch base {
	case "tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json", "special_tokens_map.json":
		return false
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".md", ".txt", ".go", ".yaml", ".yml", ".json", ".jsonl", ".docx":
		return true
	default:
		return false
	}
}

func (s *Store) indexOne(w *Weight, path string) (int, error) {
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	if st.Size() > 4<<20 {
		return 0, nil
	}
	low := strings.ToLower(path)
	if strings.HasSuffix(low, ".docx") {
		return s.indexNote(w, path)
	}
	if strings.HasSuffix(low, ".namk.jsonl") || strings.EqualFold(filepath.Ext(path), ".jsonl") {
		return s.indexJSONL(w, path)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	if strings.IndexByte(string(b), 0) >= 0 {
		return 0, nil
	}
	return s.IndexText(w, path, string(b))
}

func (s *Store) indexJSONL(w *Weight, path string) (int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	n := 0
	line := 0
	for sc.Scan() {
		line++
		raw := strings.TrimSpace(sc.Text())
		if raw == "" {
			continue
		}
		if fact, ok := namk.ParseLine(raw); ok {
			c, err := s.IndexFacts(w, fmt.Sprintf("%s:%d", path, line), []namk.Fact{fact})
			if err != nil {
				return n, err
			}
			n += c
			continue
		}
		text := jsonlText(raw)
		if text == "" {
			continue
		}
		c, err := s.IndexText(w, fmt.Sprintf("%s:%d", path, line), text)
		if err != nil {
			return n, err
		}
		n += c
	}
	if err := sc.Err(); err != nil && err != io.EOF {
		return n, err
	}
	return n, nil
}

// indexNote addresses each heading of a .docx note and stores the adapter
// with the passage. The passage is what retrieval matches. The adapter is
// what inference writes.
func (s *Store) indexNote(w *Weight, path string) (int, error) {
	text, err := namk.DocxText(path)
	if err != nil {
		return 0, err
	}
	return s.IndexFacts(w, path, namk.FromNote(text))
}

// IndexFacts embeds each fact once and stores its neuron adapter beside it.
func (s *Store) IndexFacts(w *Weight, source string, facts []namk.Fact) (int, error) {
	if w == nil {
		return 0, fmt.Errorf("no embedding")
	}
	if s.Model == "" {
		s.Model = w.Path
	}
	n := 0
	for _, f := range facts {
		text := strings.TrimSpace(f.Text)
		if text == "" {
			continue
		}
		if f.ID == "" {
			f.ID = fmt.Sprintf("%d", n+1)
		}
		blob, err := f.Blob()
		if err != nil {
			return n, err
		}
		vec, err := w.Embed(text)
		if err != nil {
			return n, err
		}
		if err := s.PutFact(source+"#"+f.ID, text, vec, blob); err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

func jsonlText(raw string) string {
	var m map[string]any
	if json.Unmarshal([]byte(raw), &m) != nil {
		return raw
	}
	for _, k := range []string{"text", "body", "content", "question", "answer"} {
		if s, ok := m[k].(string); ok && strings.TrimSpace(s) != "" {
			return s
		}
	}
	return raw
}
