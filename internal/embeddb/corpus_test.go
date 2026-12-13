package embeddb

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCorpusJSONL(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "in")
	if err := os.Mkdir(src, 0o755); err != nil {
		t.Fatal(err)
	}
	body := `{"conversations":[{"from":"human","value":"How is SQL injection detected in a web log?"},{"from":"gpt","value":"Look for quote characters and union select in the query string."}]}
{"Instruction":"Explain certificate revocation","Input":"TLS","Output":"A certificate revocation list names certificates the issuer no longer trusts."}
{"Instruction":"Explain certificate revocation","Input":"TLS","Output":"A certificate revocation list names certificates the issuer no longer trusts."}
`
	if err := os.WriteFile(filepath.Join(src, "a.jsonl"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "corpus")
	n, err := BuildCorpus(src, out)
	if err != nil {
		t.Fatal(err)
	}
	if n != 2 {
		t.Fatalf("passages %d", n)
	}
	c, err := OpenCorpus(out)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	hits, err := c.SearchBM25("certificate revocation list", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) == 0 || !strings.Contains(hits[0].Text, "revocation") {
		t.Fatalf("%+v", hits)
	}
	sql, err := c.SearchBM25("SQL injection web log", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(sql) == 0 || strings.Contains(sql[0].Text, "system:") {
		t.Fatalf("%+v", sql)
	}
}

func TestOpenCorpusReportsBytes(t *testing.T) {
	root := t.TempDir()
	dir := oneCorpus(t, root, "sec", `{"input":"How does a SOC detect SQL injection in web logs","output":"Look for union select and quote characters in the query string."}`)
	var reads []int64
	var total int64
	libs := OpenCorporaProgress([]string{dir}, func(read, tot int64) {
		if len(reads) > 0 && read < reads[len(reads)-1] {
			t.Fatalf("rewound %d to %d", reads[len(reads)-1], read)
		}
		reads = append(reads, read)
		total = tot
	})
	if len(libs) != 1 {
		t.Fatalf("open %d", len(libs))
	}
	libs[0].Close()
	want := CorpusBytes(dir)
	if total != want || len(reads) == 0 || reads[len(reads)-1] != want {
		t.Fatalf("reads %v total %d want %d", reads, total, want)
	}
}

func TestCorporaEnv(t *testing.T) {
	t.Setenv("EMBEDDB_CORPUS", `D:\a;D:\b`)
	got := Corpora()
	if len(got) != 2 || got[0] != `D:\a` || got[1] != `D:\b` {
		t.Fatalf("%q", got)
	}
}

func TestSearchLibraries(t *testing.T) {
	root := t.TempDir()
	code := oneCorpus(t, root, "code", `{"input":"Write a binary search over a sorted slice of integers","output":"Use a midpoint and shrink the half that cannot hold the target."}`)
	sec := oneCorpus(t, root, "sec", `{"input":"How does a SOC detect SQL injection in web logs","output":"Look for union select and quote characters in the query string."}`)
	libs := OpenCorpora([]string{code, sec, filepath.Join(root, "missing")})
	if len(libs) != 2 {
		t.Fatalf("open %d", len(libs))
	}
	defer func() {
		for _, c := range libs {
			c.Close()
		}
	}()
	codeHits, err := SearchLibraries(libs, nil, "binary search sorted integers", 5, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(codeHits) == 0 || !strings.Contains(codeHits[0].Text, "midpoint") {
		t.Fatalf("%+v", codeHits)
	}
	secHits, err := SearchLibraries(libs, nil, "SQL injection web logs", 5, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(secHits) == 0 || !strings.Contains(secHits[0].Text, "union select") {
		t.Fatalf("%+v", secHits)
	}
}

func TestDiverseKeepsThePassageThatAddsCategories(t *testing.T) {
	sql := "sql injection xss csrf malicious script forged request query string attacker website"
	again := "sql injection xss csrf malicious script forged request query string attacker scanner"
	third := "sql injection xss csrf malicious script forged request query string attacker findings"
	rest := "Explain the OWASP Top 10. Broken access control, cryptographic failures, insecure design, security misconfiguration, vulnerable components, authentication failures, integrity failures, logging failures, and server side request forgery."
	hits := []Hit{
		{Chunk: Chunk{Source: "a", Text: "Notes on a scanner. " + sql}},
		{Chunk: Chunk{Source: "b", Text: again}},
		{Chunk: Chunk{Source: "c", Text: third}},
		{Chunk: Chunk{Source: "d", Text: rest}},
	}
	got := Diverse("Explain the OWASP Top 10", hits, 3)
	if len(got) == 0 || got[0].Source != "d" {
		t.Fatalf("opening match lost the first slot: %v", sources(got))
	}
	copies := 0
	for _, h := range got[1:] {
		if h.Source == "a" || h.Source == "b" || h.Source == "c" {
			copies++
		}
	}
	if copies != 1 {
		t.Fatalf("copies %d in %v", copies, sources(got))
	}
}

func sources(hits []Hit) []string {
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.Source
	}
	return out
}

func TestRelevantDropsUnrelated(t *testing.T) {
	hits := []Hit{
		{Chunk: Chunk{Source: "aws.txt", Text: "Resource Explorer replicates the local index to the aggregator index."}},
		{Chunk: Chunk{Source: "readme.md", Text: "dawn.exe runs when MODELRUN_DAWN is empty. Skills load from a file."}},
		{Chunk: Chunk{Source: "php.txt", Text: "The PHP file reads $_POST and can be used for cross-site scripting on the web server."}},
	}
	got := Relevant("suspicious PHP code on the web server", hits)
	if len(got) != 1 || got[0].Source != "php.txt" {
		t.Fatalf("%+v", got)
	}
	hodge := Relevant("what is hodge-5", []Hit{
		hits[0],
		{Chunk: Chunk{Source: "decisions.md", Text: "Hodge-5 ties the embedding to the head."}},
	})
	if len(hodge) != 1 || hodge[0].Source != "decisions.md" {
		t.Fatalf("%+v", hodge)
	}
}

func oneCorpus(t *testing.T, root, name, line string) string {
	t.Helper()
	src := filepath.Join(root, name)
	if err := os.Mkdir(src, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, name+".jsonl"), []byte(line+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(root, name+"-corpus")
	if _, err := BuildCorpus(src, out); err != nil {
		t.Fatal(err)
	}
	return out
}
