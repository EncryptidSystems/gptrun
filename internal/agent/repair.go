package agent

import (
	"net/url"
	"sort"
	"strconv"
	"strings"
)

// The checkpoint often writes a tool call that strict JSON refuses: bare keys
// (tool: "exec"), = for :, a doubled opening brace, the call wrapped in a
// "tool_call" object, a missing closing brace at the end of the reply, or a
// tool named after what it does (bash, ls, fetch, google). repair reads those
// and resolves them onto exec, gather, or search. An object is only a call
// when it says so: "type":"tool_call", a tool_call key, or a tool key with
// arguments beside it. A JSON object the person asked for stays an answer.

// None is a call to a tool that does not exist here. Asked names it.
const None = "none"

// NoTool is what a call to a missing tool gets back.
func NoTool(name string) string {
	tools := "gather and exec"
	if SearchOn() {
		tools = "search, gather, and exec"
	}
	if name == "" {
		name = "that"
	}
	return "There is no " + name + " tool here. The tools are " + tools + ". Answer the person in plain words, or use one of those tools. Do not use JSON unless it is one of those tools."
}

// PlaceholderText is what a call to the instructions' example address gets back.
const PlaceholderText = "https://example.com is the example address from the instructions, not a page the person asked for. Use exec for a command in the guest, gather for a page the person named, or answer the person in plain words."

// Placeholder reports a gather of the instructions' example address that the
// person did not ask for.
func (c Call) Placeholder(question string) bool {
	if !strings.EqualFold(c.Tool, "gather") {
		return false
	}
	u, err := url.Parse(c.URL())
	if err != nil {
		return false
	}
	host := strings.TrimPrefix(strings.ToLower(u.Hostname()), "www.")
	if host != "example.com" {
		return false
	}
	return !strings.Contains(strings.ToLower(question), "example.com")
}

var (
	execNames = set("exec", "bash", "sh", "shell", "zsh", "powershell", "run", "terminal", "cmd", "command",
		"execute", "run_command", "runcommand", "shell_exec", "system", "sandbox", "guest", "console")
	gatherNames = set("gather", "fetch", "browse", "browser", "open", "open_url", "openurl", "read", "read_url",
		"readurl", "get", "web", "url", "scrape", "visit", "page", "http", "wget")
	searchNames = set("search", "google", "lookup", "look_up", "web_search", "websearch", "bing", "duckduckgo",
		"wiki", "wikipedia", "query", "find", "search_web", "internet_search")
	// shellWords are commands the checkpoint writes as the tool name itself,
	// with no arguments. Only commands that finish on their own without
	// arguments or stdin: not top, ping, cat, or an interpreter.
	shellWords = set("ls", "pwd", "whoami", "uname", "df", "du", "free", "uptime", "ps", "date",
		"hostname", "env", "id", "lsblk", "ip", "ifconfig", "netstat", "nproc", "lscpu", "dmesg")
	argKeys  = []string{"args", "arguments", "parameters", "params", "input", "inputs"}
	nameKeys = []string{"tool", "name", "function", "tool_name", "action", "command"}
)

func set(words ...string) map[string]bool {
	m := make(map[string]bool, len(words))
	for _, w := range words {
		m[w] = true
	}
	return m
}

// findCall is the first tool call in text and its byte span. A strict call
// with a known tool comes first at each position; then the tolerant reading.
func findCall(text string) (*Call, int, int) {
	for i := 0; i < len(text); i++ {
		if text[i] != '{' {
			continue
		}
		if obj := takeObject(text[i:]); obj != "" {
			// A strict call with no args may carry them at the top level
			// ({"tool":"search","query":"..."}); the tolerant reading keeps those.
			if c := parseObject(obj); c != nil && knownTool(c.Tool) && len(c.Args) > 0 {
				return c, i, i + len(obj)
			}
		}
		m, n, ok := loose(text[i:])
		if !ok {
			continue
		}
		if c := resolveNested(m, 3); c != nil {
			return c, i, i + n
		}
		// An object that is not a call: skip it whole, so a call is not
		// read out of the middle of a JSON answer.
		i += n - 1
	}
	return nil, 0, 0
}

// resolveNested is resolve on m, then on the objects inside it, depth levels
// down: {"action": {"tool": {"type": "exec", "args": {...}}, "result": "..."}}
// carries its call one level in. Each inner object still has to say it is a
// call, so a JSON answer with nested objects stays an answer.
func resolveNested(m map[string]any, depth int) *Call {
	if c := resolve(m); c != nil {
		return c
	}
	if depth == 0 {
		return nil
	}
	for _, k := range sortedKeys(m) {
		if inner, ok := m[k].(map[string]any); ok {
			if c := resolveNested(inner, depth-1); c != nil {
				return c
			}
		}
	}
	return nil
}

// resolve turns a loosely read object into a call, or nil when it does not say
// it is one.
func resolve(m map[string]any) *Call {
	typ, _ := m["type"].(string)
	typ = strings.ToLower(strings.TrimSpace(typ))
	marked := typ == "tool_call" || typ == "function_call" || typ == "tool_use"
	// {"type":"exec","args":{...}}: the type is the tool. {"type":"command_call",
	// tool="exec"}: a call, when the tool it names is one of ours. Any other
	// type ("object", "array_call") is a JSON answer.
	typeIsTool := execNames[typ] || gatherNames[typ] || searchNames[typ]
	callish := strings.HasSuffix(typ, "_call") || strings.HasSuffix(typ, "call")
	if typ != "" && !marked && !typeIsTool && !callish {
		return nil
	}
	if inner, ok := m["tool_call"]; ok {
		marked = true
		switch v := inner.(type) {
		case map[string]any:
			for k, x := range v {
				if _, have := m[k]; !have || k == "args" || k == "tool" {
					m[k] = x
				}
			}
		case string:
			if _, have := m["tool"]; !have {
				m["tool"] = v
			}
		}
	}
	name, nameKey := "", ""
	for _, k := range nameKeys {
		if s, ok := m[k].(string); ok && strings.TrimSpace(s) != "" {
			name, nameKey = strings.ToLower(strings.TrimSpace(s)), k
			break
		}
	}
	args, hasArgs := map[string]any{}, false
	for _, k := range argKeys {
		if a, ok := m[k].(map[string]any); ok {
			args, hasArgs = a, true
			break
		}
	}
	if !hasArgs {
		for k, v := range m {
			switch k {
			case "type", "tool_call", nameKey:
				continue
			}
			args[k] = v
		}
	}
	if name == "" && typeIsTool {
		name, marked = typ, true
	}
	alias := execNames[name] || gatherNames[name] || searchNames[name]
	if callish && !marked {
		if !alias {
			return nil
		}
		marked = true
	}
	if nameKey == "command" && !alias {
		// {"command": "ls -la"} is the command itself, not a tool name.
		if !marked {
			return nil
		}
		args["cmd"] = m["command"]
		name = "exec"
	}
	if !marked && (name == "" || (!alias && !hasArgs)) {
		return nil
	}
	c := &Call{Tool: toolFor(name, args), Args: args}
	switch c.Tool {
	case "exec":
		if c.Cmd() == "" {
			if s := firstString(args, "script", "code", "shell", "line"); s != "" {
				args["cmd"] = s
			} else if shellWords[name] && len(args) == 0 {
				args["cmd"] = name
			}
		}
	case "gather":
		if c.URL() == "" {
			if u := firstHTTP(args); u != "" {
				args["url"] = u
			}
		}
	case "search":
		if c.Query() == "" {
			if s := firstString(args, "question", "text", "search", "term", "keywords", "topic"); s != "" {
				args["q"] = s
			} else if s := joinArgs(args); s != "" {
				args["q"] = s
			}
		}
	case None:
		args["asked"] = name
	}
	return c
}

func toolFor(name string, args map[string]any) string {
	switch {
	case execNames[name]:
		return "exec"
	case gatherNames[name]:
		return "gather"
	case searchNames[name]:
		return "search"
	}
	if firstString(args, "cmd", "command", "script", "shell") != "" {
		return "exec"
	}
	if firstHTTP(args) != "" {
		return "gather"
	}
	if shellWords[name] && len(args) == 0 {
		return "exec"
	}
	if name == "" && firstString(args, "q", "query") != "" {
		return "search"
	}
	return None
}

// Asked is the tool name a None call asked for.
func (c Call) Asked() string { return c.arg("asked") }

func firstString(args map[string]any, keys ...string) string {
	for _, k := range keys {
		if s, ok := args[k].(string); ok && strings.TrimSpace(s) != "" {
			return strings.TrimSpace(s)
		}
	}
	return ""
}

func firstHTTP(args map[string]any) string {
	for _, k := range sortedKeys(args) {
		if s, ok := args[k].(string); ok {
			s = strings.TrimSpace(s)
			if strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://") {
				return s
			}
		}
	}
	return ""
}

func joinArgs(args map[string]any) string {
	var parts []string
	for _, k := range sortedKeys(args) {
		switch v := args[k].(type) {
		case string:
			if s := strings.TrimSpace(v); s != "" {
				parts = append(parts, s)
			}
		case float64:
			parts = append(parts, strconv.FormatFloat(v, 'f', -1, 64))
		}
	}
	return strings.Join(parts, " ")
}

func sortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// loose reads one object at the start of s, tolerantly. n is the bytes it
// used, including a doubled brace before it and stray closing braces after it.
// An object cut off by the end of s is closed there.
func loose(s string) (map[string]any, int, bool) {
	p := &lp{s: s}
	if !p.eat('{') {
		return nil, 0, false
	}
	p.ws()
	for p.peek() == '{' { // {{"type": ...}}
		p.i++
		p.ws()
	}
	m, ok := p.members()
	if !ok || len(m) == 0 {
		return nil, 0, false
	}
	// stray closers after the object: }}}
	for {
		j := p.i
		p.ws()
		if !p.eat('}') {
			p.i = j
			break
		}
	}
	return m, p.i, true
}

type lp struct {
	s string
	i int
}

func (p *lp) peek() byte {
	if p.i < len(p.s) {
		return p.s[p.i]
	}
	return 0
}

func (p *lp) eat(c byte) bool {
	if p.peek() == c {
		p.i++
		return true
	}
	return false
}

func (p *lp) ws() {
	for p.i < len(p.s) {
		switch p.s[p.i] {
		case ' ', '\t', '\n', '\r':
			p.i++
		default:
			return
		}
	}
}

// members reads key/value pairs up to the closing brace, which it consumes,
// or to the end of the text.
func (p *lp) members() (map[string]any, bool) {
	m := map[string]any{}
	for {
		p.ws()
		switch p.peek() {
		case 0:
			return m, true
		case '}':
			p.i++
			return m, true
		case ',':
			p.i++
			continue
		}
		key, ok := p.key()
		if !ok {
			return nil, false
		}
		p.ws()
		switch p.peek() {
		case ':', '=':
			p.i++
		case ',', '}', 0:
			// a bare member: {"tool_call", "tool": "exec"}
			m[key] = true
			continue
		default:
			return nil, false
		}
		p.ws()
		v, ok := p.value()
		if !ok {
			return nil, false
		}
		m[key] = v
		// "cmd":"unleash": "bash": a value chained into another; the first
		// value stands and the rest of the chain is dropped.
		for {
			p.ws()
			if p.peek() != ':' && p.peek() != '=' {
				break
			}
			p.i++
			p.ws()
			if _, ok := p.value(); !ok {
				return nil, false
			}
		}
	}
}

func (p *lp) key() (string, bool) {
	switch c := p.peek(); {
	case c == '"' || c == '\'':
		return p.str()
	case isWord(c):
		return p.word(), true
	}
	return "", false
}

func (p *lp) value() (any, bool) {
	switch c := p.peek(); {
	case c == '{':
		p.i++
		return p.members()
	case c == '[':
		return p.array()
	case c == '"' || c == '\'':
		return p.str()
	case c == '-' || (c >= '0' && c <= '9'):
		start := p.i
		p.i++
		for p.i < len(p.s) && strings.IndexByte("0123456789.eE+-", p.s[p.i]) >= 0 {
			p.i++
		}
		f, err := strconv.ParseFloat(p.s[start:p.i], 64)
		if err != nil {
			return p.s[start:p.i], true
		}
		return f, true
	case isWord(c):
		w := p.word()
		switch w {
		case "true":
			return true, true
		case "false":
			return false, true
		case "null":
			return nil, true
		}
		return w, true
	}
	return nil, false
}

func (p *lp) array() (any, bool) {
	p.i++ // [
	var out []any
	for {
		p.ws()
		switch p.peek() {
		case 0:
			return out, true
		case ']':
			p.i++
			return out, true
		case ',':
			p.i++
			continue
		}
		v, ok := p.value()
		if !ok {
			return nil, false
		}
		out = append(out, v)
	}
}

// str reads a quoted string with JSON escapes. A string cut off by the end of
// the text ends there.
func (p *lp) str() (string, bool) {
	q := p.s[p.i]
	p.i++
	var b strings.Builder
	for p.i < len(p.s) {
		c := p.s[p.i]
		p.i++
		switch {
		case c == q:
			return b.String(), true
		case c == '\\' && p.i < len(p.s):
			e := p.s[p.i]
			p.i++
			switch e {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			case 'r':
				b.WriteByte('\r')
			case 'u':
				if p.i+4 <= len(p.s) {
					if r, err := strconv.ParseUint(p.s[p.i:p.i+4], 16, 32); err == nil {
						b.WriteRune(rune(r))
						p.i += 4
						continue
					}
				}
				b.WriteByte('u')
			default:
				b.WriteByte(e)
			}
		default:
			b.WriteByte(c)
		}
	}
	return b.String(), true
}

func isWord(c byte) bool {
	return c == '_' || c == '-' || c == '.' || c == '/' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

func (p *lp) word() string {
	start := p.i
	for p.i < len(p.s) && isWord(p.s[p.i]) {
		p.i++
	}
	return p.s[start:p.i]
}

// Refusal is what goes back to the model instead of running the call: search
// while it is off, a tool that does not exist, or the instructions' example
// address. ok is false for a call that runs.
func (c Call) Refusal(question string) (string, bool) {
	switch {
	case c.Tool == None:
		return NoTool(c.Asked()), true
	case strings.EqualFold(c.Tool, "search") && !SearchOn():
		return SearchOff, true
	case c.Placeholder(question):
		return PlaceholderText, true
	case strings.EqualFold(c.Tool, "exec") && c.Cmd() == "":
		return NoCommand, true
	case strings.EqualFold(c.Tool, "gather") && c.URL() == "":
		return NoAddress, true
	}
	return "", false
}

// NoCommand is what an exec call without a command gets back.
const NoCommand = `exec needs the command to run in the guest, written like this: {"type":"tool_call","tool":"exec","args":{"cmd":"whoami"}}. Reply with that call for the person's request, or answer in plain words.`

// NoAddress is what a gather call without an address gets back.
const NoAddress = `gather needs the address of the page, written like this: {"type":"tool_call","tool":"gather","args":{"url":"https://example.org/page"}}. Use the address the person gave, or answer in plain words.`

// Unfinished is shown when the model's last word is still a tool call.
const Unfinished = "The model asked for a tool again instead of answering. Try rephrasing, or run the command yourself with /run."

// Final is the reply to show after the tool rounds: the call, if one is
// still there, is removed, and Unfinished stands in when nothing is left.
func Final(text string) string {
	if CallIn(text) == nil {
		return strings.TrimSpace(text)
	}
	if s := WithoutCall(text); s != "" {
		return s
	}
	return Unfinished
}
