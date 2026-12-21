package generate

import (
	"os"
	"path/filepath"
	"testing"
)

func TestEmbedFileIgnoresAnAbsolutePath(t *testing.T) {
	dir := t.TempDir()
	name := "cyber.safetensors"
	want := filepath.Join(dir, name)
	if err := os.WriteFile(want, []byte("st"), 0o644); err != nil {
		t.Fatal(err)
	}
	stored := filepath.Join(filepath.VolumeName(dir)+string(filepath.Separator), "Users", "someone", "runs", "full", name)
	got, err := embedFile(filepath.Join(dir, "cap.gob"), stored)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("%s", got)
	}
}

func TestEmbedFileUsesARelativeName(t *testing.T) {
	dir := t.TempDir()
	name := "cyber.safetensors"
	want := filepath.Join(dir, name)
	if err := os.WriteFile(want, []byte("st"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := embedFile(filepath.Join(dir, "cap.gob"), name)
	if err != nil || got != want {
		t.Fatalf("%s %v", got, err)
	}
}
