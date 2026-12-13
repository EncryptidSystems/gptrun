package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSkillsList(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("MODELRUN_SKILLS", dir)
	if err := os.WriteFile(filepath.Join(dir, "recipe.md"), []byte("# Recipe\n\nWrite the ingredients and the method.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := SkillsText()
	if !strings.Contains(got, "recipe — Write the ingredients and the method.") {
		t.Fatalf("%q", got)
	}
	s, err := Load("recipe")
	if err != nil || !strings.Contains(s.Body, "ingredients") {
		t.Fatalf("%v %#v", err, s)
	}
	if _, err := Load("missing"); err == nil {
		t.Fatal("missing")
	}
}

func TestSkillDirectory(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("MODELRUN_SKILLS", dir)
	skill := filepath.Join(dir, "cook")
	if err := os.Mkdir(skill, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(skill, "SKILL.md"), []byte("# Cook\n\nGive the method.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("skip"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := SkillsText()
	if got != "cook — Give the method." {
		t.Fatalf("%q", got)
	}
	s, err := Load("cook")
	if err != nil || s.Name != "cook" || !strings.Contains(s.Body, "method") {
		t.Fatalf("%v %#v", err, s)
	}
}

func TestSkillsDirUsesWorkingDirectory(t *testing.T) {
	t.Setenv("MODELRUN_SKILLS", "")
	dir := t.TempDir()
	skills := filepath.Join(dir, "skills")
	if err := os.Mkdir(skills, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	got := SkillsDir()
	if exe, err := os.Executable(); err == nil && dirExists(filepath.Join(filepath.Dir(exe), "skills")) {
		return
	}
	if got != skills {
		t.Fatalf("skills dir %s", got)
	}
}
