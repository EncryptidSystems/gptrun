package rag

import (
	"fmt"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"gptrun/internal/embeddb"
)

const (
	memoryNameMax = 80
	memoryTextMax = 512 << 10
)

// Memory is one named note a later question can retrieve.
type Memory struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

// Memories lists the notes in the user memory store.
func Memories() ([]Memory, error) {
	mu.Lock()
	defer mu.Unlock()
	s, err := openMemory()
	if err != nil {
		return nil, err
	}
	notes := s.Notes()
	out := make([]Memory, len(notes))
	for i, n := range notes {
		out[i] = Memory{Name: n.Source, Text: n.Text}
	}
	return out, nil
}

// Remember stores text under name, replacing an earlier note of that name.
// The next question retrieves it through the same lookup as the other bases.
func Remember(name, text string) error {
	name, text, err := cleanMemory(name, text)
	if err != nil {
		return err
	}
	mu.Lock()
	defer mu.Unlock()
	s, err := openMemory()
	if err != nil {
		return err
	}
	w, closeW, err := memoryWeight(s)
	if err != nil {
		return err
	}
	if closeW {
		defer w.Close()
	}
	if err := s.PutNote(w, name, text); err != nil {
		return err
	}
	if err := s.Save(); err != nil {
		return err
	}
	stick(s)
	return nil
}

// Forget removes the note. A missing name is an error.
func Forget(name string) error {
	name = strings.TrimSpace(name)
	if name == "" || strings.ContainsAny(name, "/\\") || utf8.RuneCountInString(name) > memoryNameMax {
		return fmt.Errorf("memory name %q", name)
	}
	mu.Lock()
	defer mu.Unlock()
	s, err := openMemory()
	if err != nil {
		return err
	}
	if s.DropSource(name) == 0 {
		return fmt.Errorf("no memory %q", name)
	}
	if err := s.Save(); err != nil {
		return err
	}
	stick(s)
	return nil
}

func cleanMemory(name, text string) (string, string, error) {
	name = strings.TrimSpace(name)
	text = strings.TrimSpace(text)
	if name == "" || strings.ContainsAny(name, "/\\") || strings.ContainsAny(name, "\r\n") || utf8.RuneCountInString(name) > memoryNameMax {
		return "", "", fmt.Errorf("memory name %q", name)
	}
	if text == "" {
		return "", "", fmt.Errorf("empty memory")
	}
	if len(text) > memoryTextMax {
		return "", "", fmt.Errorf("memory is %d bytes, the limit is %d", len(text), memoryTextMax)
	}
	return name, text, nil
}

// openMemory returns the live store, or opens the file.
// Open yields an empty store when the file is absent. The caller holds mu.
func openMemory() (*embeddb.Store, error) {
	path := embeddb.MemoryStore()
	if s := liveStore(path); s != nil {
		return s, nil
	}
	return embeddb.Open(path)
}

func liveStore(path string) *embeddb.Store {
	path = filepath.Clean(path)
	for _, b := range opened.bases {
		if b.store != nil && strings.EqualFold(filepath.Clean(b.store.Path()), path) {
			return b.store
		}
	}
	return nil
}

// memoryWeight is the embedding the memory base is searched with.
// close is true when the caller opened it and must close it.
func memoryWeight(s *embeddb.Store) (w *embeddb.Weight, close bool, err error) {
	model := memoryModel(s)
	if w = opened.weights[model]; w != nil {
		return w, false, nil
	}
	w, err = embeddb.OpenWeight(model)
	return w, true, err
}

func memoryModel(s *embeddb.Store) string {
	path := ""
	if s != nil {
		path = s.Path()
	}
	for _, b := range opened.bases {
		if b.store != nil && strings.EqualFold(filepath.Clean(b.store.Path()), filepath.Clean(path)) && b.model != "" {
			return b.model
		}
	}
	file, _, _ := readConfig()
	cfg, _ := resolve(file)
	for _, b := range cfg.Bases {
		if path != "" && strings.EqualFold(filepath.Clean(b.Store), filepath.Clean(path)) && b.Model != "" {
			return b.Model
		}
	}
	if len(cfg.Bases) > 0 && cfg.Bases[0].Model != "" {
		return cfg.Bases[0].Model
	}
	return embeddb.DefaultModel()
}

// stick keeps a store that was written outside the open runtime visible
// on the next question. A store already in the runtime stays as it is.
func stick(s *embeddb.Store) {
	if s == nil || liveStore(s.Path()) != nil {
		return
	}
	opened.close()
}
