package generate

import (
	"os"
	"path/filepath"
	"testing"
)

func TestEmbedBesideIgnoresAnAbsolutePath(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "embed"), 0o755); err != nil {
		t.Fatal(err)
	}
	name := "cyber.safetensors"
	gotPath := filepath.Join(dir, "embed", name)
	if err := os.WriteFile(gotPath, []byte("st"), 0o644); err != nil {
		t.Fatal(err)
	}
	capFile := filepath.Join(dir, "cap.gob")
	stored := filepath.Join(string(filepath.Separator)+"Users", "someone", "OcsCompress", "runs", "full", "embed", name)
	got, err := embedBeside(capFile, stored)
	if err != nil {
		t.Fatal(err)
	}
	if got != gotPath {
		t.Fatalf("%s", got)
	}
}

func TestEmbedBesideUsesARelativeName(t *testing.T) {
	dir := t.TempDir()
	name := "cyber.safetensors"
	want := filepath.Join(dir, name)
	if err := os.WriteFile(want, []byte("st"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := embedBeside(filepath.Join(dir, "cap.gob"), name)
	if err != nil || got != want {
		t.Fatalf("%s %v", got, err)
	}
}
