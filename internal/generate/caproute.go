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
		// The stored name is relative to the capabilities file.
		// An absolute path from the machine that fit the head is not opened.
		embed, err := embedFile(path, m.Embed)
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

// embedFile is the embedding named by a capabilities file.
// A relative name is resolved from that file's directory.
// An absolute name is a machine path and is not opened. Only the file name
// in that same directory is used.
func embedFile(capFile, stored string) (string, error) {
	dir := filepath.Dir(capFile)
	stored = strings.TrimSpace(stored)
	name := stored
	if name == "" {
		return "", fmt.Errorf("capabilities file %s names no embedding", capFile)
	}
	if filepath.IsAbs(name) {
		name = filepath.Base(name)
	}
	p := filepath.Join(dir, filepath.FromSlash(name))
	st, err := os.Stat(p)
	if err != nil || st.IsDir() {
		return "", fmt.Errorf("capabilities embedding %s is not in %s", name, dir)
	}
	return p, nil
}

func metaOf(name string) (catalog.Model, error) {
	if m, err := catalog.Load(name); err == nil {
		return m, nil
	}
	return lookup(name)
}
