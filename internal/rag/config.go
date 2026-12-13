package rag

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"gptrun/internal/catalog"
	"gptrun/internal/embeddb"

	"gopkg.in/yaml.v3"
)

func init() {
	catalog.OnKnowledge(applyKnowledgeNode)
}

// Base is one addressed store. Paths in a file may be relative to that file.
type Base struct {
	Name  string `yaml:"name"`
	Store string `yaml:"store"`
	Model string `yaml:"model"`
}

// Config is a knowledge-base file. Omit Enabled and the bases stay on.
// Corpora lists plain libraries. An empty list does not open the default corpus.
type Config struct {
	Enabled *bool    `yaml:"enabled"`
	Bases   []Base   `yaml:"bases"`
	Corpora []string `yaml:"corpora"`
}

func (c Config) on() bool {
	if c.Enabled == nil {
		return true
	}
	return *c.Enabled
}

// Parse reads a knowledge file. dir resolves relative store, model, and corpus paths.
func Parse(b []byte, dir string) (Config, error) {
	dec := yaml.NewDecoder(bytes.NewReader(b))
	dec.KnownFields(true)
	var c Config
	if err := dec.Decode(&c); err != nil {
		if err == io.EOF {
			return Config{}, nil
		}
		return Config{}, err
	}
	c.absPaths(dir)
	return c, nil
}

// ConfigFromNode reads a knowledge: block from a checkpoint file.
func ConfigFromNode(node *yaml.Node, dir string) (Config, error) {
	var intermediate any
	if err := node.Decode(&intermediate); err != nil {
		return Config{}, err
	}
	b, err := yaml.Marshal(intermediate)
	if err != nil {
		return Config{}, err
	}
	return Parse(b, dir)
}

func applyKnowledgeNode(dir string, node *yaml.Node) error {
	cfg, err := ConfigFromNode(node, dir)
	if err != nil {
		return err
	}
	Use(cfg)
	return nil
}

// Use pins cfg for this process. It replaces ~/EmbedDB/knowledge.yaml.
// EMBEDDB_NOTES, EMBEDDB_STORE, EMBEDDB_MODEL, and EMBEDDB_CORPUS still override it.
func Use(cfg Config) {
	mu.Lock()
	c := clone(cfg)
	pinned = &c
	opened.close()
	mu.Unlock()
}

func (c *Config) absPaths(dir string) {
	for i := range c.Bases {
		c.Bases[i].Store = absJoin(dir, c.Bases[i].Store)
		c.Bases[i].Model = absJoin(dir, c.Bases[i].Model)
	}
	for i := range c.Corpora {
		c.Corpora[i] = absJoin(dir, c.Corpora[i])
	}
}

func absJoin(dir, p string) string {
	p = strings.TrimSpace(p)
	if p == "" || filepath.IsAbs(p) || dir == "" {
		return p
	}
	return filepath.Clean(filepath.Join(dir, p))
}

func clone(c Config) Config {
	out := c
	if c.Enabled != nil {
		v := *c.Enabled
		out.Enabled = &v
	}
	out.Bases = append([]Base(nil), c.Bases...)
	out.Corpora = append([]string(nil), c.Corpora...)
	return out
}

// noteSwitch reports an explicit EMBEDDB_NOTES value.
// off is true when the variable forces the bases closed.
func noteSwitch() (off, ok bool) {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("EMBEDDB_NOTES"))) {
	case "0", "false", "off", "no":
		return true, true
	case "1", "true", "on", "yes":
		return false, true
	default:
		return false, false
	}
}

// resolve applies the file and the environment.
// A zero Config is the default: bases on, one store, no plain corpus.
func resolve(file Config) (Config, bool) {
	c := clone(file)
	if off, ok := noteSwitch(); ok {
		if off {
			return c, false
		}
	} else if !c.on() {
		return c, false
	}
	if p := strings.TrimSpace(os.Getenv("EMBEDDB_STORE")); p != "" {
		model := ""
		if len(c.Bases) > 0 {
			model = c.Bases[0].Model
		}
		if m := strings.TrimSpace(os.Getenv("EMBEDDB_MODEL")); m != "" {
			model = m
		}
		if model == "" {
			model = embeddb.DefaultModel()
		}
		name := "store"
		if len(c.Bases) > 0 && c.Bases[0].Name != "" {
			name = c.Bases[0].Name
		}
		c.Bases = []Base{{Name: name, Store: p, Model: model}}
	} else if len(c.Bases) == 0 {
		c.Bases = []Base{{
			Name:  "default",
			Store: embeddb.DefaultStore(),
			Model: embeddb.DefaultModel(),
		}}
	} else if m := strings.TrimSpace(os.Getenv("EMBEDDB_MODEL")); m != "" {
		for i := range c.Bases {
			c.Bases[i].Model = m
		}
	}
	for i := range c.Bases {
		if strings.TrimSpace(c.Bases[i].Model) == "" {
			c.Bases[i].Model = embeddb.DefaultModel()
		}
		if strings.TrimSpace(c.Bases[i].Store) == "" {
			c.Bases[i].Store = embeddb.DefaultStore()
		}
	}
	mem := embeddb.MemoryStore()
	if mem != "" && !storeListed(c.Bases, mem) {
		if st, err := os.Stat(mem); err == nil && !st.IsDir() && st.Size() > 0 {
			model := embeddb.DefaultModel()
			if len(c.Bases) > 0 && strings.TrimSpace(c.Bases[0].Model) != "" {
				model = c.Bases[0].Model
			}
			c.Bases = append(c.Bases, Base{Name: "memory", Store: mem, Model: model})
		}
	}
	if v := strings.TrimSpace(os.Getenv("EMBEDDB_CORPUS")); v != "" {
		var out []string
		for _, p := range strings.Split(v, string(os.PathListSeparator)) {
			p = strings.TrimSpace(p)
			if p != "" {
				out = append(out, p)
			}
		}
		c.Corpora = out
	}
	return c, true
}

func readConfig() (Config, bool, error) {
	if pinned != nil {
		return *pinned, true, nil
	}
	path := embeddb.DefaultKnowledge()
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return Config{}, false, nil
		}
		return Config{}, false, err
	}
	cfg, err := Parse(b, filepath.Dir(path))
	if err != nil {
		return Config{}, true, fmt.Errorf("%s: %v", path, err)
	}
	return cfg, true, nil
}

type openBase struct {
	name  string
	store *embeddb.Store
	model string
}

type runtime struct {
	key     string
	live    bool
	bases   []openBase
	weights map[string]*embeddb.Weight
	corpora []*embeddb.Corpus
	corpus  string
}

func (rt *runtime) close() {
	if rt == nil {
		return
	}
	for _, c := range rt.corpora {
		_ = c.Close()
	}
	for _, w := range rt.weights {
		_ = w.Close()
	}
	*rt = runtime{}
}

func cacheKey(c Config, on bool) string {
	if !on {
		return "off"
	}
	var b strings.Builder
	for _, base := range c.Bases {
		b.WriteString(base.Store)
		b.WriteByte('\n')
		b.WriteString(base.Model)
		b.WriteByte('\n')
	}
	b.WriteString("--\n")
	for _, p := range c.Corpora {
		b.WriteString(p)
		b.WriteByte('\n')
	}
	return b.String()
}

func activate() {
	if off, ok := noteSwitch(); ok && off {
		if opened.key != "off" {
			opened.close()
			opened.key = "off"
		}
		return
	}
	file, _, err := readConfig()
	if err != nil {
		k := "err:" + err.Error()
		if opened.key != k {
			fmt.Fprintf(os.Stderr, "knowledge: %v\n", err)
			opened.close()
			opened.key = k
		}
		return
	}
	cfg, on := resolve(file)
	key := cacheKey(cfg, on)
	if opened.key == key {
		return
	}
	opened.close()
	if !on {
		opened.key = key
		return
	}
	openInto(cfg, key)
}

func libraryBytes(cfg Config) (stores, corpora int64) {
	for _, b := range cfg.Bases {
		if st, err := os.Stat(b.Store); err == nil && !st.IsDir() {
			stores += st.Size()
		}
	}
	for _, dir := range cfg.Corpora {
		corpora += embeddb.CorpusBytes(dir)
	}
	return stores, corpora
}

func openInto(cfg Config, key string) {
	rt := runtime{key: key, weights: map[string]*embeddb.Weight{}}
	storeN, corpusN := libraryBytes(cfg)
	total := storeN + corpusN
	var done int64
	if total > 0 {
		report(0, total)
	}
	bump := func(n int64) {
		done += n
		if total > 0 {
			report(done, total)
		}
	}
	get := func(model string) (*embeddb.Weight, error) {
		if w, ok := rt.weights[model]; ok {
			return w, nil
		}
		w, err := embeddb.OpenWeight(model)
		if err != nil {
			return nil, err
		}
		rt.weights[model] = w
		return w, nil
	}
	for _, b := range cfg.Bases {
		s, err := embeddb.Open(b.Store)
		if err != nil {
			fmt.Fprintf(os.Stderr, "knowledge: %s: %v\n", b.Store, err)
			continue
		}
		if s.Len() == 0 {
			continue
		}
		model := b.Model
		if model == "" {
			model = s.Model
		}
		if model == "" {
			model = embeddb.DefaultModel()
		}
		if _, err := get(model); err != nil {
			fmt.Fprintf(os.Stderr, "knowledge: %s: %v\n", model, err)
			continue
		}
		rt.bases = append(rt.bases, openBase{name: b.Name, store: s, model: model})
		rt.live = true
		if n := fileSize(b.Store); n > 0 {
			bump(n)
		}
	}
	if len(cfg.Corpora) > 0 {
		base := done
		rt.corpora = embeddb.OpenCorporaProgress(cfg.Corpora, func(read, _ int64) {
			if total > 0 {
				report(base+read, total)
			}
		})
		if len(rt.corpora) > 0 {
			rt.live = true
			model := embeddb.DefaultModel()
			if len(cfg.Bases) > 0 && cfg.Bases[0].Model != "" {
				model = cfg.Bases[0].Model
			}
			if _, err := get(model); err != nil {
				fmt.Fprintf(os.Stderr, "knowledge: %s: %v\n", model, err)
			} else {
				rt.corpus = model
			}
		}
		if corpusN > 0 && len(rt.corpora) > 0 {
			report(total, total)
		}
	}
	opened = rt
}

func storeListed(bases []Base, path string) bool {
	path = filepath.Clean(path)
	for _, b := range bases {
		if strings.EqualFold(filepath.Clean(b.Store), path) {
			return true
		}
	}
	return false
}

func fileSize(path string) int64 {
	st, err := os.Stat(path)
	if err != nil || st.IsDir() {
		return 0
	}
	return st.Size()
}

// reset clears a pinned file and any open stores. Tests call it.
func reset() {
	mu.Lock()
	pinned = nil
	opened.close()
	mu.Unlock()
}
