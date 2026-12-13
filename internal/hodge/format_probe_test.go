package hodge

import (
	"os"
	"strings"
	"testing"

	"gptrun/internal/catalog"
)

// TestFormatProbe scores one greedy reply for each way this checkpoint can
// open a turn. HODGE_FMT=1. One load. The question is two plus two.
func TestFormatProbe(t *testing.T) {
	if os.Getenv("HODGE_FMT") == "" {
		t.Skip("HODGE_FMT is not set")
	}
	meta, err := catalog.Load(`C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.yaml`)
	if err != nil {
		t.Fatal(err)
	}
	m, err := open(meta)
	if err != nil {
		t.Fatal(err)
	}
	for _, piece := range []string{
		"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
		"<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>",
		"<|endofprompt|>", "<|eom_id|>", "<|end_of_text|>", "<|startoftext|>", "<|constrain|>",
		"<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>",
	} {
		ids := m.tok.Encode(piece, true)
		t.Logf("piece %s ids %v %q", piece, ids, m.tok.Decode(ids, true))
	}
	sys := "You are a helpful assistant."
	q := "What is two plus two?"
	llamaUser := "<|start_header_id|>system<|end_header_id|>\n\n" + sys + "<|eot_id|>" +
		"<|start_header_id|>user<|end_header_id|>\n\n" + q + "<|eot_id|>"
	harmOpen := "<|start|>assistant<|channel|>analysis<|message|>\n"
	finalNL := "<|channel|>final<|message|>\n"
	prompts := []struct{ name, body, bridge string }{
		{"nested-assistant", llamaUser + "<|start|><|start_header_id|>assistant<|end_header_id|><|channel|>analysis<|message|>\n", ""},
		{"asst-word-then-harmony", llamaUser + "Assistant:" + harmOpen, ""},
		{"asst-word-channel", llamaUser + "Assistant:<|channel|>analysis<|message|>\n", ""},
		{"endofprompt", llamaUser + "<|endofprompt|>" + harmOpen, ""},
		{"channel-thought", llamaUser + "<|start|>assistant<|channel|>thought<|message|>\n", ""},
		{"final-without-end", llamaUser + harmOpen, finalNL},
	}
	for _, p := range prompts {
		thought, answer, stop, finalStop, err := m.probeChannels(p.body, 24, p.bridge)
		if err != nil {
			t.Fatalf("%s: %v", p.name, err)
		}
		flat := func(s string) string { return strings.ReplaceAll(s, "\n", "\\n") }
		t.Logf("%s stop %q finalstop %q analysis %s final %s", p.name, stop, finalStop, flat(thought), flat(answer))
	}
}

// probeChannels prefills one opener and reads the analysis channel. A final
// channel is opened only when the analysis already states four, so a "user"
// collapse does not spend a second generation.
func (m *Model) probeChannels(prompt string, n int, bridge string) (thought, answer, stop, finalStop string, err error) {
	if err = m.refuse(prompt); err != nil {
		return
	}
	d := &dialog{}
	ids := append(append([]int{}, m.bos...), m.tok.Encode(prompt, true)...)
	if err = m.prefill(d, ids); err != nil {
		return
	}
	opt := Opt{N: n, Temp: 0, TempSet: true}
	thought, err = m.generate(d, opt, nil)
	if err != nil {
		return
	}
	if d.stopID != 0 {
		stop = string(m.tok.Bytes(d.stopID))
	}
	low := strings.ToLower(thought)
	if !strings.Contains(low, "4") && !strings.Contains(low, "four") {
		return
	}
	if bridge == "" {
		bridge = "<|channel|>final<|message|>\n"
		if stop != "<|end|>" {
			bridge = "<|end|>" + bridge
		}
	}
	if err = m.step(d, m.pieces(bridge), nil); err != nil {
		return
	}
	d.lg = nil
	answer, err = m.generate(d, opt, nil)
	if d.stopID != 0 {
		finalStop = string(m.tok.Bytes(d.stopID))
	}
	return
}
