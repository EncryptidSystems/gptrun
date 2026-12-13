package agent

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Skill is one instruction file.
type Skill struct {
	Name string
	Line string
	Body string
}

// SkillsDir is the directory /skills reads. MODELRUN_SKILLS wins. Otherwise
// the first skills directory that exists: beside gptrun.exe, the working
// directory, then ~/ModelRun/skills.
func SkillsDir() string {
	if v := strings.TrimSpace(os.Getenv("MODELRUN_SKILLS")); v != "" {
		return v
	}
	for _, dir := range skillsCandidates() {
		if dirExists(dir) {
			return dir
		}
	}
	return defaultSkillsDir()
}

func skillsCandidates() []string {
	var out []string
	if exe, err := os.Executable(); err == nil {
		out = append(out, filepath.Join(filepath.Dir(exe), "skills"))
	}
	if wd, err := os.Getwd(); err == nil {
		out = append(out, filepath.Join(wd, "skills"))
	}
	return out
}

func defaultSkillsDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return filepath.Join("ModelRun", "skills")
	}
	return filepath.Join(home, "ModelRun", "skills")
}

func dirExists(path string) bool {
	fi, err := os.Stat(path)
	return err == nil && fi.IsDir()
}

// Skills lists the skills in SkillsDir. A skill is a .md file, or a directory
// that holds SKILL.md. The directory name is the skill name.
func Skills() ([]Skill, error) {
	root := SkillsDir()
	entries, err := os.ReadDir(root)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []Skill
	seen := map[string]bool{}
	for _, e := range entries {
		path, name, ok := skillPath(root, e)
		if !ok || seen[strings.ToLower(name)] {
			continue
		}
		s, err := readSkill(path)
		if err != nil {
			return nil, err
		}
		s.Name = name
		seen[strings.ToLower(name)] = true
		out = append(out, s)
	}
	sort.Slice(out, func(i, j int) bool {
		return strings.ToLower(out[i].Name) < strings.ToLower(out[j].Name)
	})
	return out, nil
}

// skillPath is the instruction file for one directory entry.
func skillPath(root string, e os.DirEntry) (path, name string, ok bool) {
	name = e.Name()
	if e.IsDir() {
		p := skillFile(filepath.Join(root, name))
		if p == "" {
			return "", "", false
		}
		return p, name, true
	}
	if !strings.EqualFold(filepath.Ext(name), ".md") {
		return "", "", false
	}
	return filepath.Join(root, name), strings.TrimSuffix(name, filepath.Ext(name)), true
}

// skillFile is SKILL.md inside a skill directory.
func skillFile(dir string) string {
	for _, name := range []string{"SKILL.md", "skill.md"} {
		p := filepath.Join(dir, name)
		fi, err := os.Stat(p)
		if err == nil && !fi.IsDir() {
			return p
		}
	}
	return ""
}

// Load reads one skill by name, without the .md.
func Load(name string) (Skill, error) {
	name = strings.TrimSpace(name)
	name = strings.TrimSuffix(name, filepath.Ext(name))
	if name == "" || strings.ContainsAny(name, `/\:`) {
		return Skill{}, fmt.Errorf("no skill %q", name)
	}
	root := SkillsDir()
	flat := filepath.Join(root, name+".md")
	if fi, err := os.Stat(flat); err == nil && !fi.IsDir() {
		return readSkill(flat)
	}
	if p := skillFile(filepath.Join(root, name)); p != "" {
		s, err := readSkill(p)
		if err != nil {
			return Skill{}, err
		}
		s.Name = name
		return s, nil
	}
	return Skill{}, fmt.Errorf("no skill %q", name)
}

// SkillsText is the /skills reply.
func SkillsText() string {
	all, err := Skills()
	if err != nil {
		return err.Error()
	}
	if len(all) == 0 {
		return "No skills. Add a .md file or a skill directory in " + SkillsDir() + ", then /skill <name>."
	}
	var lines []string
	for _, s := range all {
		if s.Line == "" {
			lines = append(lines, s.Name)
			continue
		}
		lines = append(lines, s.Name+" — "+s.Line)
	}
	return strings.Join(lines, "\n")
}

func readSkill(path string) (Skill, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Skill{}, err
	}
	body := strings.ReplaceAll(string(b), "\r\n", "\n")
	body = strings.TrimSpace(body)
	name := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	if rest, ok := strings.CutPrefix(body, "#"); ok {
		_, after, _ := strings.Cut(rest, "\n")
		body = strings.TrimSpace(after)
	}
	line := ""
	for _, ln := range strings.Split(body, "\n") {
		ln = strings.TrimSpace(ln)
		if ln != "" {
			line = ln
			break
		}
	}
	return Skill{Name: name, Line: line, Body: body}, nil
}
