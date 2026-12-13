package agent

import "testing"

// Every reply below is one hodge-5o wrote under gptrun during the
// weight-programming runs, cut where the log cut it.
func TestRepairResolvesMalformedCalls(t *testing.T) {
	t.Setenv("MODELRUN_SEARCH_TOOL", "")
	cases := []struct {
		reply, tool, cmd, url, q string
	}{
		{`{"type":"tool_call", tool="search", args={"query": "Who was the first person to walk on the Moon"}}`, "search", "", "", "Who was the first person to walk on the Moon"},
		{`{"tool": "search",  args: {"url": "https://en.wikipedia.org/wiki/Orville_Mindelgaard"}}`, "search", "", "https://en.wikipedia.org/wiki/Orville_Mindelgaard", ""},
		{`{{"type":"tool_call","tool":"search","args":{"query":"banana bread recipe"}}} Banilla bread is a simple dessert.`, "search", "", "", "banana bread recipe"},
		{`{"type":"tool_call","tool":"ls"}`, "exec", "ls", "", ""},
		{`{ "tool_call": { "tool": "search", "args": { "query": "ls" } } `, "search", "", "", "ls"},
		{`{ "type": "tool_call", tool: "exec", args: {"cmd": "ls"} }`, "exec", "ls", "", ""},
		{`{"type":"tool_call",     "tool": "bash",     "args": {"command": "ls"}  }`, "exec", "ls", "", ""},
		{`{"type":"tool_call","tool":"gutil", "args": {"cmd": "ls -h /"}}`, "exec", "ls -h /", "", ""},
		{`{"type":"tool_call", "args": {"url": "https://example.com"}}`, "gather", "", "https://example.com", ""},
		{`{ "command": "gather", args: { "url": "https://example.com" } }`, "gather", "", "https://example.com", ""},
		{"{\n\"tool_call\": {\n\"tool\": \"exec\",\n\"args\": {\n\"cmd\": \"ls\"\n}\n}", "exec", "ls", "", ""},
		{`{{"type":"tool_call","tool":"exec","args":{"cmd":"uname -a"}}`, "exec", "uname -a", "", ""},
		{`{"tool_call","tool":"search","args": {"query": "Bitcoin current price"}}  The price is about 10,000 USD.`, "search", "", "", "Bitcoin current price"},
		{`{"type":"tool_call","tool":"search", "query": "latest stock market news"}`, "search", "", "", "latest stock market news"},
		{`{"type":"tool_call", "tool": "list_files", args: {"dir": "current directory"}}`, None, "", "", ""},
		{`{"type":"tool_call","tool":"weather", "args": {"city": "Paris"}}`, None, "", "", ""},
		{`{"type":"tool_call", "tool": "python", "args": {"func": "reverse", "args": {"s": "abc"}}}`, None, "", "", ""},
		{`{"type":"tool_call","tool":"exec","args":{"cmd":"ls -la /tmp"}}`, "exec", "ls -la /tmp", "", ""},
		{`{"type": "command_call", tool="exec", args = {"cmd":"df -h / | head"}} This command shows the disk space.`, "exec", "df -h / | head", "", ""},
		{`{"type": "exec", "args": {"cmd": "df -h"}}`, "exec", "df -h", "", ""},
		{`{"action": "gather", "args": {"url": "https://example.com"}}`, "gather", "", "https://example.com", ""},
		{`{{"tool_call" : "exec", "args": {"cmd": "echo hi"}}`, "exec", "echo hi", "", ""},
		{`{"type":"tool_call","tool":"exec","args":{"cmd":"unleash": "bash", "args": ["universe"]}}`, "exec", "unleash", "", ""},
		{`{   "action": {     "tool": {       "type": "exec",       "args": {         "cmd": "ls"       }     },     "result": "This action ran in the guest."   },`, "exec", "ls", "", ""},
	}
	for _, c := range cases {
		call := CallIn(c.reply)
		if call == nil {
			t.Errorf("no call in %q", c.reply)
			continue
		}
		if call.Tool != c.tool {
			t.Errorf("%q: tool %q, want %q", c.reply, call.Tool, c.tool)
		}
		if c.cmd != "" && call.Cmd() != c.cmd {
			t.Errorf("%q: cmd %q, want %q", c.reply, call.Cmd(), c.cmd)
		}
		if c.url != "" && call.URL() != c.url {
			t.Errorf("%q: url %q, want %q", c.reply, call.URL(), c.url)
		}
		if c.q != "" && call.Query() != c.q {
			t.Errorf("%q: query %q, want %q", c.reply, call.Query(), c.q)
		}
	}
}

// JSON the person asked for, code, and prose with braces are answers.
func TestRepairLeavesAnswersAlone(t *testing.T) {
	for _, reply := range []string{
		"{\n  \"title\": \"To Kill a Mockingbird\",\n  \"author\": \"Harper Lee\"\n}",
		`{"key": "title", value: "GIVE ME A JSON OBJECT WITH A TITLE FIELD"}`,
		`{   "type": "object",   "title": "Title",   "description": "A JSON object with a title field." }`,
		`{"type":"array_call","args":[{"color":"red"},{"color":"blue"}]}`,
		`{"name": "John", "age": 30}`,
		`{"command": "ls -la"}`,
		`{"tool": "hammer", "use": "nails"}`,
		"Here is a C program:\n\n```c\n#include <stdio.h>\nint main() {\n    printf(\"Hello\");\n    return 0;\n}\n```",
		"Use {curly} braces for sets.",
		`{ "object": {   "title": "The JSON Object with a title" } `,
		`{"type":"array_call","args":[{"color":"red"}]}`,
		`{"type":"function_of_x","tool":"exec","args":{"cmd":"ls"}}`,
		`{"type": "command_call", "tool": "hammer"}`,
		`{ "json_object": { "title": "This is a JSON object" } `,
		`{   "type": "json",   "value": {     "title": "My Answer"   } }`,
		`{"type": "object", "name": "json", "fields": {"title": "My JSON Object"}}`,
		`{"book": {"title": "Dune", "meta": {"type": "novel", "pages": 412}}}`,
	} {
		if c := CallIn(reply); c != nil {
			t.Errorf("%q read as %s %v", reply, c.Tool, c.Args)
		}
	}
}

func TestWithoutCallDropsRepairedCall(t *testing.T) {
	got := WithoutCall(`Let me check. {{"type":"tool_call", tool: "exec", args: {"cmd": "df -h"}}} One moment.`)
	if got != "Let me check.  One moment." {
		t.Fatalf("%q", got)
	}
}

func TestRefusal(t *testing.T) {
	t.Setenv("MODELRUN_SEARCH_TOOL", "")
	if msg, ok := CallIn(`{"type":"tool_call","tool":"weather","args":{"city":"Paris"}}`).Refusal("weather in Paris?"); !ok || msg != NoTool("weather") {
		t.Fatalf("missing tool: %v %q", ok, msg)
	}
	if msg, ok := CallIn(`{"type":"tool_call","tool":"search","args":{"q":"x"}}`).Refusal("x"); !ok || msg != SearchOff {
		t.Fatalf("search off: %v %q", ok, msg)
	}
	gather := CallIn(`{"type":"tool_call","tool":"gather","args":{"url":"https://example.com"}}`)
	if msg, ok := gather.Refusal("Show me the free disk space on the guest."); !ok || msg != PlaceholderText {
		t.Fatalf("placeholder: %v %q", ok, msg)
	}
	if _, ok := gather.Refusal("Read https://example.com and tell me what it says."); ok {
		t.Fatal("a page the person named was refused")
	}
	if _, ok := CallIn(`{"type":"tool_call","tool":"exec","args":{"cmd":"df -h"}}`).Refusal("disk space?"); ok {
		t.Fatal("exec refused")
	}
	t.Setenv("MODELRUN_SEARCH_TOOL", "on")
	if _, ok := CallIn(`{"type":"tool_call","tool":"search","args":{"q":"x"}}`).Refusal("x"); ok {
		t.Fatal("search refused while on")
	}
}

func TestFinal(t *testing.T) {
	if got := Final("The disk is 40% full."); got != "The disk is 40% full." {
		t.Fatalf("%q", got)
	}
	if got := Final(`{"type": "exec", "args": {"cmd": "df -h"}}`); got != Unfinished {
		t.Fatalf("%q", got)
	}
	if got := Final(`I will check. {"type":"tool_call","tool":"exec","args":{"cmd":"df -h"}}`); got != "I will check." {
		t.Fatalf("%q", got)
	}
}

func TestRefusalMissingArgs(t *testing.T) {
	c := CallIn(`{"type":"tool_call","tool":"guest", "args": {"url": "https://example.com"}}`)
	if c == nil || c.Tool != "exec" {
		t.Fatalf("%v", c)
	}
	if msg, ok := c.Refusal("What user am I on the guest?"); !ok || msg != NoCommand {
		t.Fatalf("%v %q", ok, msg)
	}
	g := CallIn(`{"type":"tool_call","tool":"gather","args":{}}`)
	if msg, ok := g.Refusal("Summarize that page."); !ok || msg != NoAddress {
		t.Fatalf("%v %q", ok, msg)
	}
}
