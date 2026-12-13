package catalog

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Speakers lists Hodge checkpoints one directory under GPTRUN_MODELS, or
// ~/models/dev when that variable is empty. Each file is root/*/*.bnz.yaml.
// A file Load cannot read is skipped. The short name is the yaml stem.
// Two stems that match use parent/stem. List stays the Dawn kernel catalog.
func Speakers() ([]Model, error) {
	root := modelsRoot()
	matches, err := filepath.Glob(filepath.Join(root, "*", "*.bnz.yaml"))
	if err != nil {
		return nil, err
	}
	var out []Model
	seen := map[string]int{}
	for _, path := range matches {
		m, err := Load(path)
		if err != nil || m.Family != FamilyHodge {
			continue
		}
		m.Harness = path
		m.Name = shortStem(path)
		seen[m.Name]++
		out = append(out, m)
	}
	for i := range out {
		if seen[out[i].Name] > 1 {
			parent := filepath.Base(filepath.Dir(out[i].Harness))
			out[i].Name = parent + "/" + out[i].Name
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// Speaker finds a checkpoint by its short name or its yaml path.
// A Dawn kernel name is not a speaker.
func Speaker(name string) (Model, bool, error) {
	all, err := Speakers()
	if err != nil {
		return Model{}, false, err
	}
	for _, m := range all {
		if m.Name == name || sameFile(m.Harness, name) {
			return m, true, nil
		}
	}
	st, err := os.Stat(name)
	if err != nil || st.IsDir() {
		return Model{}, false, nil
	}
	m, err := Load(name)
	if err != nil || m.Family != FamilyHodge {
		return Model{}, false, nil
	}
	m.Harness = name
	m.Name = shortStem(name)
	return m, true, nil
}

func modelsRoot() string {
	if v := strings.TrimSpace(os.Getenv("GPTRUN_MODELS")); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, "models", "dev")
}

func shortStem(path string) string {
	base := filepath.Base(path)
	const suffix = ".bnz.yaml"
	if strings.HasSuffix(strings.ToLower(base), suffix) {
		return base[:len(base)-len(suffix)]
	}
	return strings.TrimSuffix(base, filepath.Ext(base))
}

func sameFile(a, b string) bool {
	aa, err1 := filepath.Abs(a)
	bb, err2 := filepath.Abs(b)
	if err1 != nil || err2 != nil {
		return strings.EqualFold(filepath.Clean(a), filepath.Clean(b))
	}
	return strings.EqualFold(aa, bb)
}
