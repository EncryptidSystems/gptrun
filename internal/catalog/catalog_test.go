package catalog

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestListHasNoDawn(t *testing.T) {
	all, err := List()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range all {
		if m.Family == FamilyClock || m.Family == FamilyLUT || strings.HasPrefix(m.Name, "dawn/") || strings.HasPrefix(m.Name, "apollo/") {
			t.Fatalf("dawn still listed: %+v", m)
		}
	}
}

func TestLoadReadsTheConfigFile(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"model.bnz", "config.json", "tokenizer.json", "tokenizer_config.json"} {
		body := []byte("x")
		if name == "config.json" {
			body = []byte(`{"hidden_size":8,"num_hidden_layers":2,"vocab_size":32}`)
		}
		if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfg := filepath.Join(dir, "run.yaml")
	text := "models:\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\n"
	if err := os.WriteFile(cfg, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Load(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if m.Path != filepath.Join(dir, "model.bnz") || m.Config != filepath.Join(dir, "config.json") || m.Hidden != 8 || m.Layers != 2 {
		t.Fatalf("%+v", m)
	}
}

func TestLoadCapabilitiesBesideHodge(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"model.bnz", "config.json", "tokenizer.json", "tokenizer_config.json", "cap.gob"} {
		body := []byte("x")
		if name == "config.json" {
			body = []byte(`{"hidden_size":8,"num_hidden_layers":2,"vocab_size":32}`)
		}
		if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfg := filepath.Join(dir, "run.yaml")
	text := "capabilities: cap.gob\nmodels:\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\n"
	if err := os.WriteFile(cfg, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Load(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if m.Family != FamilyHodge || len(m.Capabilities) != 1 || m.Capabilities[0] != filepath.Join(dir, "cap.gob") || m.Hidden != 8 {
		t.Fatalf("%+v", m)
	}
}

func TestLoadSeveralCapabilities(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"model.bnz", "config.json", "tokenizer.json", "tokenizer_config.json", "cap.gob", "reason.gob"} {
		body := []byte("x")
		if name == "config.json" {
			body = []byte(`{"hidden_size":8,"num_hidden_layers":2,"vocab_size":32}`)
		}
		if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfg := filepath.Join(dir, "run.yaml")
	text := "capabilities:\n  - cap.gob\n  - reason.gob\nmodels:\n  - family: cap\n    model: cap.gob\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\n"
	if err := os.WriteFile(cfg, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Load(cfg)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{filepath.Join(dir, "cap.gob"), filepath.Join(dir, "reason.gob")}
	if m.Family != FamilyHodge || len(m.Capabilities) != 2 || m.Capabilities[0] != want[0] || m.Capabilities[1] != want[1] {
		t.Fatalf("%+v", m)
	}
}

func TestSpeakersUsesTheStemAndSkipsABrokenFile(t *testing.T) {
	root := t.TempDir()
	t.Setenv("GPTRUN_MODELS", root)
	writeSpeaker(t, root, "hodge-5.2", "hodge-5.2")
	writeSpeaker(t, root, "hodge-5", "hodge-5.1")
	writeSpeaker(t, root, "hodge-5.1", "hodge-5.1")
	if err := os.MkdirAll(filepath.Join(root, "broken"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "broken", "nope.bnz.yaml"), []byte(":\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	all, err := Speakers()
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]string{}
	for _, m := range all {
		if m.Family != FamilyHodge || m.Harness == "" {
			t.Fatalf("%+v", m)
		}
		got[m.Name] = m.Harness
	}
	for _, name := range []string{"hodge-5.2", "hodge-5/hodge-5.1", "hodge-5.1/hodge-5.1"} {
		if _, ok := got[name]; !ok {
			t.Fatalf("missing %s in %v", name, got)
		}
	}
	if len(got) != 3 {
		t.Fatalf("%v", got)
	}
	m, ok, err := Speaker("hodge-5.2")
	if err != nil || !ok || filepath.Base(m.Harness) != "hodge-5.2.bnz.yaml" {
		t.Fatalf("%v %+v", ok, m)
	}
	listed, err := List()
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range listed {
		if row.Family == FamilyHodge {
			t.Fatalf("list invented a checkpoint: %+v", row)
		}
	}
}

func writeSpeaker(t *testing.T, root, parent, stem string) {
	t.Helper()
	dir := filepath.Join(root, parent)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"model.bnz", "tokenizer.json", "tokenizer_config.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	body := []byte(`{"hidden_size":8,"num_hidden_layers":2,"vocab_size":32}`)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), body, 0o644); err != nil {
		t.Fatal(err)
	}
	text := "models:\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\n"
	if err := os.WriteFile(filepath.Join(dir, stem+".bnz.yaml"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestBesideUsesTheFileNextToTheConfig(t *testing.T) {
	dir := t.TempDir()
	name := "model.bnz"
	if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(filepath.VolumeName(dir)+string(filepath.Separator), "no", "such", "machine", name)
	got := beside(dir, missing)
	if got != filepath.Join(dir, name) {
		t.Fatalf("%s", got)
	}
	kept := beside(dir, filepath.Join(dir, name))
	if kept != filepath.Join(dir, name) {
		t.Fatalf("present file %s", kept)
	}
}

func TestLoadLiveCheckpoint(t *testing.T) {
	path := os.Getenv("GPTRUN_CHECKPOINT")
	if path == "" {
		t.Skip("GPTRUN_CHECKPOINT is not set")
	}
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers == 0 || m.Tokenizer == "" {
		t.Fatalf("%+v", m)
	}
}
