package generate

import (
	"fmt"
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
		w, err := embeddb.OpenWeight(m.Embed)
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

func metaOf(name string) (catalog.Model, error) {
	if m, err := catalog.Load(name); err == nil {
		return m, nil
	}
	return lookup(name)
}
