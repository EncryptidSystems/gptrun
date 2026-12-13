package rag

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gptrun/internal/catalog"
	"gptrun/internal/embeddb"
	"gptrun/internal/namk"
)

func TestResolveAddsAMemoryStore(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "memory.edb")
	s, err := embeddb.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Model = "hodge-5"
	if err := s.Put("plants", "the fern needs shade", []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := s.Save(); err != nil {
		t.Fatal(err)
	}
	t.Setenv("EMBEDDB_MEMORY", path)
	t.Setenv("EMBEDDB_STORE", filepath.Join(dir, "missing.edb"))
	t.Setenv("EMBEDDB_MODEL", filepath.Join(dir, "model"))
	cfg, on := resolve(Config{})
	if !on {
		t.Fatal("off")
	}
	var found bool
	for _, b := range cfg.Bases {
		if b.Name == "memory" && b.Store == path {
			found = true
		}
	}
	if !found {
		t.Fatalf("%+v", cfg.Bases)
	}
}

func TestMemoriesRoundTripWithoutAnEmbedding(t *testing.T) {
	reset()
	t.Cleanup(reset)
	dir := t.TempDir()
	path := filepath.Join(dir, "memory.edb")
	s, err := embeddb.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	s.Model = "hodge-5"
	if err := s.Put("plants", "the fern needs shade", []float32{1, 0}); err != nil {
		t.Fatal(err)
	}
	if err := s.Save(); err != nil {
		t.Fatal(err)
	}
	t.Setenv("EMBEDDB_MEMORY", path)
	got, err := Memories()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Name != "plants" || got[0].Text != "the fern needs shade" {
		t.Fatalf("%+v", got)
	}
	if err := Forget("plants"); err != nil {
		t.Fatal(err)
	}
	got, err = Memories()
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("%+v", got)
	}
	if err := Remember(" ", "text"); err == nil {
		t.Fatal("blank name accepted")
	}
	over := strings.Repeat("a", memoryTextMax+1)
	if err := Remember("notes.txt", over); err == nil {
		t.Fatal("oversized note accepted")
	}
}

func TestAugmentWithoutStore(t *testing.T) {
	reset()
	t.Cleanup(reset)
	dir := t.TempDir()
	store := dir + `\missing.edb`
	t.Setenv("EMBEDDB_NOTES", "")
	t.Setenv("EMBEDDB_CORPUS", dir+`\missing-corpus`)
	t.Setenv("EMBEDDB_STORE", store)
	t.Setenv("EMBEDDB_MEMORY", dir+`\missing-memory.edb`)
	t.Setenv("EMBEDDB_KNOWLEDGE", dir+`\knowledge.yaml`)
	body := "enabled: true\nbases:\n  - name: neuron\n    store: 'C:/Users/grego/EmbedDB/store/rag.edb'\n    model: 'C:/Users/grego/models/dev/hodge-5'\n"
	if err := os.WriteFile(filepath.Join(dir, "knowledge.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := Augment("what is hodge-5"); got != "what is hodge-5" {
		t.Fatalf("%q", got)
	}
	if got := Augment("/run echo hi"); got != "/run echo hi" {
		t.Fatalf("%q", got)
	}
	if opened.live {
		t.Fatal("missing store was opened")
	}
	if len(opened.bases) != 0 || len(opened.corpora) != 0 {
		t.Fatalf("bases %d corpora %d", len(opened.bases), len(opened.corpora))
	}
	if !strings.Contains(opened.key, store) || strings.HasPrefix(opened.key, "err:") {
		t.Fatalf("key %q", opened.key)
	}
}

func TestAugmentNotesOff(t *testing.T) {
	reset()
	t.Cleanup(reset)
	t.Setenv("EMBEDDB_NOTES", "0")
	if got := Augment("suspicious php on the web server"); got != "suspicious php on the web server" {
		t.Fatalf("%q", got)
	}
	if opened.live || opened.key != "off" {
		t.Fatalf("key %q live %v", opened.key, opened.live)
	}
}

func TestFoldKeepsAddressedFactsOutOfThePrompt(t *testing.T) {
	blob, err := (namk.Fact{
		ID:    "pole",
		Bound: 63,
		Sites: []namk.Site{{Layer: 1, Neuron: 0, Proj: "k", Trit: 1}},
	}).Blob()
	if err != nil {
		t.Fatal(err)
	}
	hits := []embeddb.Hit{
		{Chunk: embeddb.Chunk{Source: "note.docx#pole", Text: "Rails land on the south pole.", Fact: blob}},
		{Chunk: embeddb.Chunk{Source: "readme.md", Text: "A pole aligned bound is built with go build."}},
	}
	got, fact := fold("what is a pole aligned bound", hits)
	if fact.ID != "pole" || len(fact.Sites) != 1 {
		t.Fatalf("%+v", fact)
	}
	if strings.Contains(got, "south pole") {
		t.Fatalf("addressed fact was pasted:\n%s", got)
	}
	if !strings.Contains(got, "built with go build") || !strings.Contains(got, "what is a pole aligned bound") {
		t.Fatalf("%s", got)
	}
	only, fact := fold("what is a pole aligned bound", hits[:1])
	if only != "what is a pole aligned bound" || len(fact.Sites) != 1 {
		t.Fatalf("%q %+v", only, fact)
	}
}

func TestFoldSkipsAGreeting(t *testing.T) {
	hits := []embeddb.Hit{
		{Chunk: embeddb.Chunk{Source: "notes.md", Text: "Say hello. Thanks, and good morning. The scale is a broadcast gain, in effect a neuromodulator."}},
	}
	for _, q := range []string{"hello", "hi there", "how are you", "thanks", "good morning"} {
		got, fact := fold(q, hits)
		if got != q || len(fact.Sites) != 0 {
			t.Fatalf("%q → %q %+v", q, got, fact)
		}
	}
}

func TestQuoteDropsTheDialogue(t *testing.T) {
	raw := "human: What is Kerberos?\ngpt: Kerberos issues a ticket.\nhuman: And then?\ngpt: The client answers the challenge."
	got := quote(raw)
	if strings.Contains(strings.ToLower(got), "human:") || strings.Contains(strings.ToLower(got), "gpt:") {
		t.Fatalf("dialogue labels stayed:\n%s", got)
	}
	if !strings.Contains(got, "Kerberos issues a ticket.") {
		t.Fatalf("%s", got)
	}
	if strings.Contains(got, "And then") {
		t.Fatalf("the next question stayed:\n%s", got)
	}
	guide := "Instruction: Explain the OWASP Top 10\nOutput: A01 Broken Access Control. A02 Cryptographic Failures."
	got = quote(guide)
	if strings.Contains(strings.ToLower(got), "instruction:") || !strings.HasPrefix(got, "A01") {
		t.Fatalf("%s", got)
	}
}

func TestFoldSkipsANoteThatDoesNotAnswer(t *testing.T) {
	hits := []embeddb.Hit{
		{Chunk: embeddb.Chunk{Source: "xss.jsonl", Text: "human: What is XSS?\ngpt: A script runs in the browser."}},
		{Chunk: embeddb.Chunk{Source: "kerb.jsonl", Text: "human: How does Kerberos work?\ngpt: The KDC issues a ticket-granting ticket."}},
	}
	got, _ := fold("How does Kerberos authentication work in a domain?", hits)
	if strings.Contains(got, "script runs") {
		t.Fatalf("unrelated note pasted:\n%s", got)
	}
	if !strings.Contains(got, "ticket-granting ticket") {
		t.Fatalf("kerberos answer missing:\n%s", got)
	}
	if strings.Contains(strings.ToLower(got), "human:") || strings.Contains(strings.ToLower(got), "gpt:") {
		t.Fatalf("labels pasted:\n%s", got)
	}
}

func TestMergeKeepsFactsWhenPlainSlotsAreFull(t *testing.T) {
	blob, err := (namk.Fact{
		ID:    "carry",
		Bound: 63,
		Sites: []namk.Site{{Layer: 2, Neuron: 0, Proj: "v", Trit: -1}},
	}).Blob()
	if err != nil {
		t.Fatal(err)
	}
	corpus := []embeddb.Hit{
		{Chunk: embeddb.Chunk{Source: "a", Text: "one"}},
		{Chunk: embeddb.Chunk{Source: "b", Text: "two"}},
		{Chunk: embeddb.Chunk{Source: "c", Text: "three"}},
	}
	store := []embeddb.Hit{
		{Chunk: embeddb.Chunk{Source: "readme", Text: "do not paste"}},
		{Chunk: embeddb.Chunk{Source: "note#carry", Text: "carry rule", Fact: blob}},
	}
	got := merge("carry the digit", corpus, store)
	if len(got) != 4 || got[3].Source != "note#carry" {
		t.Fatalf("%d %+v", len(got), got)
	}
	for _, h := range got {
		if h.Source == "readme" {
			t.Fatal("plain note took a full slot")
		}
	}
}

func TestParseRelativePathsAndRejectsUnknownFields(t *testing.T) {
	dir := `C:\Users\grego\EmbedDB`
	cfg, err := Parse([]byte("enabled: true\nbases:\n  - name: neuron\n    store: store/rag.edb\n    model: 'C:\\Users\\grego\\models\\dev\\hodge-5'\n"), dir)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.on() || len(cfg.Bases) != 1 {
		t.Fatalf("%+v", cfg)
	}
	if cfg.Bases[0].Store != filepath.Join(dir, "store", "rag.edb") {
		t.Fatalf("%s", cfg.Bases[0].Store)
	}
	if cfg.Bases[0].Name != "neuron" {
		t.Fatalf("%+v", cfg.Bases[0])
	}
	if _, err := Parse([]byte("enabled: true\nextra: 1\n"), dir); err == nil {
		t.Fatal("unknown field was accepted")
	}
}

func TestResolveDefaultsOnWithoutACorpus(t *testing.T) {
	reset()
	t.Cleanup(reset)
	dir := t.TempDir()
	store := filepath.Join(dir, "missing.edb")
	t.Setenv("EMBEDDB_NOTES", "")
	t.Setenv("EMBEDDB_STORE", store)
	t.Setenv("EMBEDDB_MEMORY", filepath.Join(dir, "missing-memory.edb"))
	t.Setenv("EMBEDDB_CORPUS", "")
	t.Setenv("EMBEDDB_MODEL", "")
	cfg, on := resolve(Config{})
	if !on {
		t.Fatal("default is off")
	}
	if len(cfg.Corpora) != 0 {
		t.Fatalf("corpus %v", cfg.Corpora)
	}
	if len(cfg.Bases) != 1 || cfg.Bases[0].Store != store {
		t.Fatalf("%+v", cfg.Bases)
	}
	if cfg.Bases[0].Model != embeddb.DefaultModel() {
		t.Fatalf("%s", cfg.Bases[0].Model)
	}
	off := false
	cfg, on = resolve(Config{Enabled: &off, Bases: []Base{{Name: "neuron", Store: store}}})
	if on {
		t.Fatal("enabled false stayed on")
	}
	t.Setenv("EMBEDDB_NOTES", "off")
	onTrue := true
	cfg, on = resolve(Config{Enabled: &onTrue, Bases: []Base{{Name: "neuron", Store: store}}})
	if on {
		t.Fatal("EMBEDDB_NOTES=off left the bases on")
	}
	t.Setenv("EMBEDDB_NOTES", "yes")
	cfg, on = resolve(Config{Enabled: &off, Bases: []Base{{Name: "neuron", Store: store, Model: "m"}}})
	if !on || cfg.Bases[0].Store != store || cfg.Bases[0].Model != "m" {
		t.Fatalf("on %v %+v", on, cfg.Bases)
	}
}

func TestEnabledFalseDoesNotOpen(t *testing.T) {
	reset()
	t.Cleanup(reset)
	dir := t.TempDir()
	path := filepath.Join(dir, "knowledge.yaml")
	body := "enabled: false\nbases:\n  - name: neuron\n    store: 'C:/Users/grego/EmbedDB/store/rag.edb'\n    model: 'C:/Users/grego/models/dev/hodge-5'\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("EMBEDDB_KNOWLEDGE", path)
	t.Setenv("EMBEDDB_NOTES", "")
	t.Setenv("EMBEDDB_STORE", "")
	t.Setenv("EMBEDDB_CORPUS", "")
	if got := Augment("balanced ternary carry into the key and value"); got != "balanced ternary carry into the key and value" {
		t.Fatalf("%q", got)
	}
	if opened.live || len(opened.bases) != 0 {
		t.Fatalf("opened %+v", opened.bases)
	}
}

func TestCheckpointYAMLPinsKnowledge(t *testing.T) {
	reset()
	t.Cleanup(reset)
	t.Setenv("EMBEDDB_NOTES", "")
	t.Setenv("EMBEDDB_STORE", "")
	t.Setenv("EMBEDDB_CORPUS", "")
	dir := t.TempDir()
	for _, name := range []string{"model.bnz", "config.json", "tokenizer.json", "tokenizer_config.json"} {
		body := []byte("x")
		if name == "config.json" {
			body = []byte(`{"hidden_size":8,"num_hidden_layers":2,"vocab_size":32}`)
		}
		if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cfgPath := filepath.Join(dir, "run.yaml")
	text := "models:\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\nknowledge:\n  enabled: false\n  bases:\n    - name: neuron\n      store: store/rag.edb\n      model: hodge-5\n"
	if err := os.WriteFile(cfgPath, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := catalog.Load(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if m.Hidden != 8 {
		t.Fatalf("%+v", m)
	}
	if pinned == nil || pinned.on() {
		t.Fatal("knowledge block was not applied")
	}
	want := filepath.Join(dir, "store", "rag.edb")
	if len(pinned.Bases) != 1 || pinned.Bases[0].Name != "neuron" || pinned.Bases[0].Store != want {
		t.Fatalf("%+v", pinned)
	}
	if got := Augment("balanced ternary carry into the key and value"); got != "balanced ternary carry into the key and value" {
		t.Fatalf("%q", got)
	}
	if opened.live {
		t.Fatal("disabled checkpoint knowledge opened a store")
	}

	bad := filepath.Join(dir, "bad.yaml")
	badText := "models:\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\nknowledge:\n  nope: true\n"
	if err := os.WriteFile(bad, []byte(badText), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := catalog.Load(bad); err == nil {
		t.Fatal("unknown knowledge field was accepted")
	}
}

func TestPreloadReportsLibraryBytes(t *testing.T) {
	reset()
	root := t.TempDir()
	t.Cleanup(func() {
		OnProgress(nil)
		reset()
	})
	src := filepath.Join(root, "src")
	if err := os.Mkdir(src, 0o755); err != nil {
		t.Fatal(err)
	}
	line := "{\"input\":\"How does a SOC detect SQL injection in web logs\",\"output\":\"Look for union select and quote characters in the query string.\"}\n"
	if err := os.WriteFile(filepath.Join(src, "a.jsonl"), []byte(line), 0o644); err != nil {
		t.Fatal(err)
	}
	lib := filepath.Join(root, "corpus")
	if _, err := embeddb.BuildCorpus(src, lib); err != nil {
		t.Fatal(err)
	}
	know := filepath.Join(root, "knowledge.yaml")
	body := "enabled: true\nbases:\n  - name: n\n    store: " + filepath.ToSlash(filepath.Join(root, "missing.edb")) + "\ncorpora:\n  - " + filepath.ToSlash(lib) + "\n"
	if err := os.WriteFile(know, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("EMBEDDB_KNOWLEDGE", know)
	t.Setenv("EMBEDDB_NOTES", "")
	t.Setenv("EMBEDDB_STORE", "")
	t.Setenv("EMBEDDB_MEMORY", filepath.Join(root, "missing-memory.edb"))
	t.Setenv("EMBEDDB_CORPUS", "")
	t.Setenv("EMBEDDB_MODEL", filepath.Join(root, "missing-model"))
	var last int64
	var total int64
	var n int
	OnProgress(func(read, tot int64) {
		if read < last {
			t.Fatalf("rewound %d to %d", last, read)
		}
		last, total = read, tot
		n++
	})
	Preload()
	want := embeddb.CorpusBytes(lib)
	if n < 2 || last != want || total != want {
		t.Fatalf("n %d last %d total %d want %d", n, last, total, want)
	}
	reset()
}

func TestDefaultKnowledgeFile(t *testing.T) {
	path := filepath.Join(embeddb.Root(), "knowledge.yaml")
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skip(err)
	}
	cfg, err := Parse(b, filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.on() || len(cfg.Bases) == 0 {
		t.Fatalf("%+v", cfg)
	}
	if len(cfg.Corpora) != 0 {
		t.Fatalf("corpora %v", cfg.Corpora)
	}
	if _, err := os.Stat(cfg.Bases[0].Store); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(cfg.Bases[0].Model); err != nil {
		t.Fatal(err)
	}
}

func TestKnowledgeYAMLRetrievesTheNote(t *testing.T) {
	reset()
	t.Cleanup(reset)
	store := embeddb.DefaultStore()
	model := embeddb.DefaultModel()
	if _, err := os.Stat(store); err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(model); err != nil {
		t.Skip(err)
	}
	t.Setenv("EMBEDDB_NOTES", "")
	t.Setenv("EMBEDDB_STORE", "")
	t.Setenv("EMBEDDB_MODEL", "")
	t.Setenv("EMBEDDB_MEMORY", filepath.Join(t.TempDir(), "missing-memory.edb"))
	t.Setenv("EMBEDDB_CORPUS", "")
	t.Setenv("EMBEDDB_KNOWLEDGE", "")
	q := "How does the balanced ternary carry inject into the key and value projection?"
	prompt, fact := Apply(q)
	if prompt != q {
		t.Fatalf("passage was pasted:\n%s", prompt)
	}
	if len(fact.Sites) == 0 {
		t.Fatal("no sites")
	}
	if fact.Bound != 63 {
		t.Fatalf("bound %d id %s", fact.Bound, fact.ID)
	}
	t.Logf("id=%s bound=%d sites=%d", fact.ID, fact.Bound, len(fact.Sites))
}
