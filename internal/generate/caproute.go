package generate

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"gptrun/internal/agent"
	"gptrun/internal/catalog"
	"gptrun/internal/embeddb"

	"github.com/EncryptidSystems/ocscompress/cap"
)

// RouteCapabilities scores the question when the checkpoint file names
// capabilities models. ok is false when it names none. Each file is scored
// on the embedding it owns. embed.go opens that file. The choice with the
// larger margin is kept. The speaker checkpoint is not read here.
func RouteCapabilities(name, question string) (agent.Route, string, bool, error) {
	meta, err := metaOf(name)
	if err != nil || len(meta.Capabilities) == 0 {
		return "", "", false, nil
	}
	var held cap.Choice
	var have bool
	for _, path := range meta.Capabilities {
		next, err := scoreCap(path, question)
		if err != nil {
			return "", "", true, err
		}
		held, have = cap.Prefer(held, have, next)
	}
	switch held.Name {
	case cap.Fact:
		return agent.Fact, "", true, nil
	case cap.Command:
		return agent.Command, "", true, nil
	case cap.Talk:
		return agent.Talk, "", true, nil
	default:
		if held.Prompt == "" {
			return agent.Talk, "", true, nil
		}
		return agent.Talk, held.Prompt, true, nil
	}
}

type loadedCap struct {
	m *cap.Model
	w *embeddb.Weight
}

var (
	capMu sync.Mutex
	caps  = map[string]*loadedCap{}
)

func scoreCap(path, question string) (cap.Choice, error) {
	capMu.Lock()
	hit := caps[path]
	capMu.Unlock()
	if hit == nil {
		m, err := cap.LoadFile(path)
		if err != nil {
			return cap.Choice{}, err
		}
		// The file may name an absolute path from the machine that fit it.
		// The embedding ships beside the capabilities file. That stored path is not opened.
		embed, err := embedBeside(path, m.Embed)
		if err != nil {
			return cap.Choice{}, err
		}
		w, err := embeddb.OpenWeight(embed)
		if err != nil {
			return cap.Choice{}, err
		}
		if w.Dim() != m.Dim || w.Rows() != m.Rows {
			w.Close()
			return cap.Choice{}, fmt.Errorf("capabilities file says %d×%d, %s is %d×%d", m.Rows, m.Dim, w.Path, w.Rows(), w.Dim())
		}
		hit = &loadedCap{m: m, w: w}
		capMu.Lock()
		if prev := caps[path]; prev != nil {
			w.Close()
			hit = prev
		} else {
			caps[path] = hit
		}
		capMu.Unlock()
	}
	vec, err := hit.w.Embed(question)
	if err != nil {
		return cap.Choice{}, err
	}
	return hit.m.Choice(vec)
}

// embedBeside is the embedding named by a capabilities file.
// A relative name is resolved from the capabilities file.
// An absolute name is a machine path and is not opened. The file of that
// name is used when it sits beside the capabilities file or in embed/ there.
func embedBeside(capFile, stored string) (string, error) {
	dir := filepath.Dir(capFile)
	stored = strings.TrimSpace(stored)
	var cands []string
	add := func(p string) {
		if p == "" {
			return
		}
		for _, have := range cands {
			if strings.EqualFold(have, p) {
				return
			}
		}
		cands = append(cands, p)
	}
	if stored != "" && !filepath.IsAbs(stored) {
		add(filepath.Join(dir, stored))
	}
	base := filepath.Base(stored)
	if base != "" && base != "." && base != string(filepath.Separator) {
		add(filepath.Join(dir, base))
		add(filepath.Join(dir, "embed", base))
	}
	for _, p := range cands {
		st, err := os.Stat(p)
		if err == nil && !st.IsDir() {
			return p, nil
		}
	}
	name := stored
	if filepath.IsAbs(stored) {
		name = base
	}
	return "", fmt.Errorf("capabilities embedding %s not found beside %s", name, dir)
}

func metaOf(name string) (catalog.Model, error) {
	if m, err := catalog.Load(name); err == nil {
		return m, nil
	}
	return lookup(name)
}
