package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gptrun/internal/hodge"
)

func TestSystemFlagReadsMarkdown(t *testing.T) {
	t.Cleanup(func() { _ = hodge.SetSystem("") })
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "system.md"), []byte("# Device\n\nAnswer in short sentences.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	_, _, cfg, _, err := parseRun([]string{"-system", "system.md", "--config", "model.yaml"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg != "model.yaml" {
		t.Fatal(cfg)
	}
	if hodge.System() != "# Device\n\nAnswer in short sentences." {
		t.Fatalf("%q", hodge.System())
	}
	err = run([]string{"-system", filepath.Join(dir, "missing.md")})
	if err == nil || !strings.Contains(err.Error(), "no system file") {
		t.Fatal(err)
	}
}
