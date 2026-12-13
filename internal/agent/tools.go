package agent

import (
	"os"
	"strings"
)

// SlashItem is one row of the menu that opens when a line starts with /.
type SlashItem struct {
	Name     string
	Hint     string
	TakesArg bool
}

// SlashMenu is the menu, in the order it is shown.
func SlashMenu() []SlashItem {
	return []SlashItem{
		{Name: "tools", Hint: "List the tools"},
		{Name: "skills", Hint: "List skill files"},
		{Name: "skill", Hint: "Turn a skill on", TakesArg: true},
		{Name: "system", Hint: "Show or set the system prompt", TakesArg: true},
		{Name: "image", Hint: "Attach an image to the next question", TakesArg: true},
		{Name: "audio", Hint: "Attach a wav to the next question", TakesArg: true},
		{Name: "think", Hint: "Think, then answer", TakesArg: true},
		{Name: "run", Hint: "Run a command in the guest", TakesArg: true},
		{Name: "exec", Hint: "Run a command in the guest", TakesArg: true},
	}
}

// FilterSlash keeps the rows whose name starts with the text after /.
// q is the whole line, slash included.
func FilterSlash(q string) []SlashItem {
	q = strings.ToLower(strings.TrimPrefix(strings.TrimSpace(q), "/"))
	var out []SlashItem
	for _, it := range SlashMenu() {
		if q == "" || strings.HasPrefix(it.Name, q) {
			out = append(out, it)
		}
	}
	return out
}

// Verb is /tools, /skills, /skill, /system, or /image. /run and /exec stay on Slash.
func Verb(text string) (name, arg string, ok bool) {
	for _, v := range []string{"/tools", "/skills", "/skill", "/system", "/image", "/audio"} {
		rest, hit := slashRest(strings.TrimSpace(text), v)
		if !hit {
			continue
		}
		return strings.TrimPrefix(v, "/"), rest, true
	}
	return "", "", false
}

// ToolsText is the tool list. Each one runs.
func ToolsText() string {
	lines := []string{
		"exec — a command in the TunnelTug guest. /run, /exec, or {\"type\":\"tool_call\",\"tool\":\"exec\",\"args\":{\"cmd\":\"ls\"}}",
	}
	if SearchOn() {
		lines = append(lines, "search — a lookup. {\"type\":\"tool_call\",\"tool\":\"search\",\"args\":{\"q\":\"the question\"}}")
	}
	lines = append(lines, "gather — one public page. {\"type\":\"tool_call\",\"tool\":\"gather\",\"args\":{\"url\":\"https://example.com\"}}")
	return strings.Join(lines, "\n")
}

// SearchOn reports whether the search tool and the RHFL lookup run. They are
// off unless MODELRUN_SEARCH_TOOL is on (1, on, true, yes). gather and exec
// are not affected. MODELRUN_SEARCH still names the desk gather reads.
func SearchOn() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("MODELRUN_SEARCH_TOOL"))) {
	case "1", "on", "true", "yes":
		return true
	default:
		return false
	}
}

// SearchOff is what a search call gets back while search is off: the model
// answers from what it knows instead.
const SearchOff = "Search is off on this device. Answer the person in plain words from what you already know. If you are not sure, say so. Do not use JSON."
