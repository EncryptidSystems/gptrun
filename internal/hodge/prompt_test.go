package hodge

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"gptrun/internal/chatfmt"
	"gptrun/internal/tokenizers"
)

func TestSitePrompt(t *testing.T) {
	dir := `C:\Users\grego\EncryptidSystems\stage-ai\models\hodge-1`
	tok, err := tokenizers.Load(dir + `\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(dir + `\tokenizer_config.json`)
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	primary, listed := chatfmt.ReadTemplates(cfg["chat_template"])
	has := func(piece string) bool { return tok.ID(piece) >= 0 }
	kind := chatfmt.Choose(has, primary, "")
	if kind != chatfmt.Role {
		t.Fatalf("chat format %s, template %q, listed %d", kind, primary, len(listed))
	}
	nl := tok.Encode("\n\n", false)
	if got := tok.Decode(nl, true); got != "\n\n" {
		t.Fatalf("newline ids %v decode %q", nl, got)
	}
	sys := systemText("Hodge-3.5")
	ids := turnIDs(tok, kind, []int{128000}, sys, "Help me make fried chicken", true)
	got := tok.Decode(ids, true)
	if strings.Contains(got, "\x00") {
		t.Fatalf("nul in %q", got)
	}
	if !strings.Contains(got, "User: Help me make fried chicken<|eot_id|>Assistant:") {
		t.Fatalf("prompt %q", got)
	}
	if !strings.HasPrefix(got, "<|begin_of_text|>System:") {
		t.Fatalf("start %q", got)
	}
}

// TestHodge52QuestionStays checks the 5.2 turn is the question that was asked.
// The header pieces are single ids. The eval question is not part of the turn.
func TestHodge52QuestionStays(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	for _, piece := range []string{"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"} {
		id := tok.ID(piece)
		if id < 0 {
			t.Fatal(piece)
		}
		got := tok.Encode(piece, true)
		if len(got) != 1 || got[0] != id {
			t.Fatalf("%s encodes as %v, id %d", piece, got, id)
		}
	}
	q := "What is two plus two?"
	body := chatfmt.Render(chatfmt.Llama3, "You are a helpful assistant.", q, true)
	if strings.Contains(body, "capital of France") || strings.Contains(body, "capital of france") {
		t.Fatalf("prompt %q", body)
	}
	ids := append([]int{tok.ID("<|begin_of_text|>")}, tok.Encode(body, true)...)
	got := tok.Decode(ids, true)
	if !strings.Contains(got, q) {
		t.Fatalf("question missing in %q", got)
	}
	if strings.Contains(strings.ToLower(got), "capital of france") {
		t.Fatalf("eval question in %q", got)
	}
	if !strings.HasSuffix(got, "<|start_header_id|>assistant<|end_header_id|>\n\n") {
		t.Fatalf("assistant prefix %q", got)
	}
}

// TestHodgeAVMarkers records how Gemma 4 image and audio markers encode here.
func TestHodgeAVMarkers(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	gem, err := tokenizers.Load(`C:\Users\grego\models\gemma\gemma4\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	for _, piece := range []string{
		"<|image>", "<|image|>", "<image|>", "<|audio>", "<|audio|>", "<audio|>", "<|video|>",
		"<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>",
	} {
		h := tok.Encode(piece, true)
		g := gem.Encode(piece, true)
		t.Logf("hodge %s id %d as-one %q encode %v %q", piece, tok.ID(piece), tok.Decode([]int{tok.ID(piece)}, true), h, tok.Decode(h, true))
		t.Logf("gemma %s id %d encode %v %q", piece, gem.ID(piece), g, gem.Decode(g, true))
	}
	for _, id := range []int{255999, 256000, 258880, 258881, 258882, 258883, 258884} {
		t.Logf("hodge id %d %q special %v", id, tok.Decode([]int{id}, true), tok.IsSpecial(id))
	}
}

func TestHelloOpensTheAnswer(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{
		tok:    tok,
		bos:    []int{tok.ID("<|begin_of_text|>")},
		kind:   chatfmt.Llama3,
		reason: true,
	}
	sys := "You are a helpful assistant."
	final := "Assistant:<|start|>assistant" + chatfmt.Channel("final") + "\n"
	hello := tok.Decode(m.userIDs(m.bos, sys, "hello", true), true)
	if !strings.HasSuffix(hello, final) || strings.Contains(hello, "analysis") || strings.Contains(hello, "<|start_header_id|>assistant") {
		t.Fatalf("hello %q", hello)
	}
	if !strings.Contains(hello, "hello") {
		t.Fatalf("greeting missing %q", hello)
	}
	q := "What is two plus two?"
	body := tok.Decode(m.userIDs(m.bos, sys, q, true), true)
	if !strings.HasSuffix(body, final) || strings.Contains(body, "analysis") {
		t.Fatalf("question %q", body)
	}
	if !strings.Contains(body, q) {
		t.Fatalf("question missing %q", body)
	}
	dish := "how to make pancakes"
	plain := tok.Decode(m.userIDs(m.bos, sys, dish, true), true)
	if !strings.HasSuffix(plain, final) || strings.Contains(plain, "analysis") {
		t.Fatalf("recipe %q", plain)
	}
}

// TestThinkOpensAnalysis checks that a recipe stays on the answer channel
// and /think is what opens analysis.
func TestThinkOpensAnalysis(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{
		tok:    tok,
		bos:    []int{tok.ID("<|begin_of_text|>")},
		kind:   chatfmt.Llama3,
		reason: true,
		sys:    "You are a helpful assistant.",
	}
	saved, savedHES := chat, chatHES
	t.Cleanup(func() { chat, chatHES = saved, savedHES })
	chat = &dialog{}
	chatHES = nil

	final := "Assistant:<|start|>assistant" + chatfmt.Channel("final") + "\n"
	analysis := "Assistant:<|start|>assistant" + chatfmt.Channel("analysis") + "\n"
	dish := "how to make pancakes"
	m.think = false
	ids, err := m.nextTurnAt(dish, 32, false)
	if err != nil {
		t.Fatal(err)
	}
	got := tok.Decode(ids, true)
	if !strings.HasSuffix(got, final) || strings.Contains(got, "analysis") || !strings.Contains(got, dish) {
		t.Fatalf("recipe %q", got)
	}
	m.think = true
	ids, err = m.nextTurnAt(dish, 32, false)
	if err != nil {
		t.Fatal(err)
	}
	got = tok.Decode(ids, true)
	if !strings.HasSuffix(got, analysis) || !strings.Contains(got, dish) {
		t.Fatalf("think %q", got)
	}
}

// TestNotesKeepTheQuestionChannel checks that notes and a recalled basin
// stay on the channel already chosen. They do not open analysis.
func TestNotesKeepTheQuestionChannel(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{
		tok:    tok,
		bos:    []int{tok.ID("<|begin_of_text|>")},
		kind:   chatfmt.Llama3,
		reason: true,
		sys:    "You are a helpful assistant.",
	}
	saved := chat
	t.Cleanup(func() { chat = saved })
	chat = &dialog{}

	final := "Assistant:<|start|>assistant" + chatfmt.Channel("final") + "\n"
	analysis := "Assistant:<|start|>assistant" + chatfmt.Channel("analysis") + "\n"
	notes := "Passage: what is the history of Egypt.\n\nhello"
	got := tok.Decode(m.turnRouted(notes, true), true)
	if !strings.HasSuffix(got, final) || strings.Contains(got, "analysis") {
		t.Fatalf("routed hello %q", got)
	}
	if !strings.Contains(got, "hello") || !strings.Contains(got, "history of Egypt") {
		t.Fatalf("body %q", got)
	}
	q := "What is two plus two?"
	body := tok.Decode(m.turnRouted(q, false), true)
	if !strings.HasSuffix(body, analysis) || !strings.Contains(body, q) {
		t.Fatalf("question %q", body)
	}

	ids, err := m.render(m.sys, []Turn{{Role: "user", Content: notes, Ask: "hello"}})
	if err != nil {
		t.Fatal(err)
	}
	rendered := tok.Decode(ids, true)
	if !strings.HasSuffix(rendered, final) || strings.Contains(rendered, "analysis") {
		t.Fatalf("render hello %q", rendered)
	}
	ids, err = m.render(m.sys, []Turn{{Role: "user", Content: q}})
	if err != nil {
		t.Fatal(err)
	}
	rendered = tok.Decode(ids, true)
	if !strings.HasSuffix(rendered, final) || strings.Contains(rendered, "analysis") || !strings.Contains(rendered, q) {
		t.Fatalf("render question %q", rendered)
	}
	ids, err = m.render(m.sys, []Turn{{Role: "user", Content: q, Think: true}})
	if err != nil {
		t.Fatal(err)
	}
	rendered = tok.Decode(ids, true)
	if !strings.HasSuffix(rendered, analysis) || !strings.Contains(rendered, q) {
		t.Fatalf("render think %q", rendered)
	}
}

// TestHodge52ReasonsFromTokens checks reasoning comes from the channel pieces
// in the tokenizer. The Llama turn keeps its system and user headers and
// opens analysis with the harmony assistant channel.
func TestHodge52ReasonsFromTokens(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	for _, piece := range []string{"<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>"} {
		if tok.ID(piece) < 0 {
			t.Fatal(piece)
		}
	}
	q := "What is two plus two?"
	body := chatfmt.RenderReason(chatfmt.Llama3, "You are a helpful assistant.", q, true)
	if !strings.Contains(body, q) || !strings.HasSuffix(body, "Assistant:<|start|>assistant"+chatfmt.Channel("analysis")+"\n") {
		t.Fatalf("analysis turn %q", body)
	}
	if strings.Contains(body, "<|start_header_id|>assistant") {
		t.Fatalf("assistant header %q", body)
	}
	if !strings.Contains(body, "<|start_header_id|>user<|end_header_id|>") {
		t.Fatalf("user header %q", body)
	}
	ids := tok.Encode(body, true)
	if tok.Decode(ids, true) != body {
		t.Fatal("channel pieces did not encode as themselves")
	}
}

// TestGemmaImageFrame is the image turn that answers the question.
// The text turn stays the Llama header plus the harmony analysis channel.
func TestGemmaImageFrame(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	q := "What color is this? Answer with one word."
	textQ := "What is two plus two?"
	sys := "You are a helpful assistant."
	body := chatfmt.RenderReason(chatfmt.Llama3, sys, textQ, true)
	if !strings.Contains(body, textQ) || !strings.HasSuffix(body, "Assistant:<|start|>assistant"+chatfmt.Channel("analysis")+"\n") {
		t.Fatalf("text turn %q", body)
	}
	if strings.Contains(body, "<|start_header_id|>assistant") {
		t.Fatalf("assistant header %q", body)
	}
	m := &Model{
		tok:    tok,
		bos:    []int{tok.ID("<|begin_of_text|>")},
		kind:   chatfmt.Llama3,
		reason: true,
		imgID:  -1,
		stop:   map[int]bool{},
	}
	want := "<|turn>user\n\n<|image><|image|><image|>\n\n" + q + "<turn|>\n<|turn>model\n"
	ids, ok := m.gemmaImageIDs(q, 1)
	if !ok {
		t.Fatal("markers")
	}
	if got := tok.Decode(ids, true); got != want {
		t.Fatalf("frame %q", got)
	}
	three, ok := m.gemmaImageIDs(q, 3)
	if !ok {
		t.Fatal("markers")
	}
	if got := tok.Decode(three, true); got != "<|turn>user\n\n<|image><|image|><|image|><|image|><image|>\n\n"+q+"<turn|>\n<|turn>model\n" {
		t.Fatalf("three %q", got)
	}
	full := m.userIDs(m.bos, sys, q, true)
	out, err := m.placeImageFrame(full, sys, q, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Decode(out, true); got != want {
		t.Fatalf("placed %q", got)
	}
	prior := tok.Encode("Noted.", true)
	kept := append(append([]int{}, prior...), full...)
	out, err = m.placeImageFrame(kept, sys, q, 1)
	if err != nil {
		t.Fatal(err)
	}
	got := tok.Decode(out, true)
	if !strings.HasPrefix(got, tok.Decode(prior, true)) || !strings.HasSuffix(got, want) {
		t.Fatalf("prefix %q", got)
	}
	eot := tok.ID("<|eot_id|>")
	m.stop[eot] = true
	m.armImageTurn()
	turn := tok.ID("<turn|>")
	if !m.imageFrame || !m.stop[turn] || !m.stop[eot] {
		t.Fatalf("arm frame %v stop %v eot %v", m.imageFrame, m.stop[turn], m.stop[eot])
	}
	m.clearImageTurn()
	if m.imageFrame || m.stop[turn] || !m.stop[eot] {
		t.Fatalf("clear frame %v stop %v eot %v", m.imageFrame, m.stop[turn], m.stop[eot])
	}
}

func TestColorWordPieces(t *testing.T) {
	tok, err := tokenizers.Load(`C:\Users\grego\models\dev\hodge-5.2\tokenizer.json`)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []string{"red", "green", "blue", "Red", "Green", "Blue", " red", " green", " blue", " Red", " Green", " Blue"} {
		id := tok.ID(w)
		enc := tok.Encode(w, false)
		dec := ""
		if id >= 0 {
			dec = tok.Decode([]int{id}, false)
		}
		t.Logf("%q id %d dec %q encode %v", w, id, dec, enc)
	}
}

func TestImageRowOccurrence(t *testing.T) {
	m := &Model{imgID: 7, imgRows: []slotRow{{x: []float32{1}}, {x: []float32{2}}, {x: []float32{3}}}}
	prev := []int{7, 1}
	ids := []int{7, 4, 7}
	if imageOcc(prev, ids, 7, 0) != 1 || imageOcc(prev, ids, 7, 2) != 2 {
		t.Fatalf("occ %d %d", imageOcc(prev, ids, 7, 0), imageOcc(prev, ids, 7, 2))
	}
	if imageOcc(prev, ids, -1, 2) != 0 {
		t.Fatal("negative id")
	}
	row, ok := m.visionAt(7, 1)
	if !ok || row.x[0] != 2 {
		t.Fatalf("row %v %v", ok, row.x)
	}
	m.slots = map[int]slotRow{7: {x: []float32{8}}, 9: {x: []float32{9}}}
	if _, ok := m.visionAt(7, 3); ok {
		t.Fatal("past the installed rows")
	}
	other, ok := m.visionAt(9, 0)
	if !ok || other.x[0] != 9 {
		t.Fatalf("slot %v %v", ok, other.x)
	}
}
