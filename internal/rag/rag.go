// Package rag loads knowledge bases for a question. Addressed facts are
// injected into the projections. Plain passages still preface the question,
// at most three of them. A missing store leaves the prompt unchanged.
//
// Bases are on unless the yaml says enabled: false or EMBEDDB_NOTES is 0,
// false, off, or no. The file is ~/EmbedDB/knowledge.yaml. EMBEDDB_KNOWLEDGE
// names another file. A knowledge: block in the checkpoint yaml replaces that
// file for the process. A plain corpus is opened only when the yaml lists it
// or EMBEDDB_CORPUS is set.
package rag

import (
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"unicode/utf8"

	"gptrun/internal/embeddb"
	"gptrun/internal/namk"
)

// noteCap is how much of one answer is pasted. The stored rows are
// dialogues. Pasting the whole row makes the model continue them as a
// second conversation, repeating and inventing turns.
const noteCap = 1200

// onFact receives the composed adapter for this question. An empty fact
// clears whatever the previous question armed.
var onFact func(namk.Fact)

// OnFact registers the inference hook. Augment calls it with the facts that
// matched, or an empty fact when nothing addressed matched.
func OnFact(fn func(namk.Fact)) { onFact = fn }

var (
	mu       sync.Mutex
	pinned   *Config
	opened   runtime
	progress func(read, total int64)
)

// OnProgress receives bytes read and the total while the stores and libraries
// open. The callback runs on the loader and must not call back into rag.
// A nil function leaves the load quiet.
func OnProgress(fn func(read, total int64)) {
	mu.Lock()
	progress = fn
	mu.Unlock()
}

// Preload opens the configured stores and libraries. A later question reuses them.
func Preload() {
	mu.Lock()
	activate()
	mu.Unlock()
}

func report(read, total int64) {
	if progress == nil || total <= 0 {
		return
	}
	if read < 0 {
		read = 0
	}
	if read > total {
		read = total
	}
	progress(read, total)
}

// Augment prepends the closest plain passages to user. Slash commands and
// an empty library come back unchanged. Addressed facts are not pasted.
func Augment(user string) string {
	user = strings.TrimSpace(user)
	prompt, fact := Apply(user)
	if onFact != nil {
		onFact(fact)
	}
	return prompt
}

// Facts is the adapter for user. It does not change the prompt.
// Notes that are off, a slash command, and a miss are an empty fact.
func Facts(user string) namk.Fact {
	_, fact := Apply(user)
	return fact
}

// Apply is the prompt and the adapter for one question. Plain passages
// preface the question. Addressed facts stay out of the prompt.
func Apply(user string) (string, namk.Fact) {
	user = strings.TrimSpace(user)
	if user == "" || strings.HasPrefix(user, "/") || len(distinctive(user)) == 0 {
		return user, namk.Fact{}
	}
	mu.Lock()
	activate()
	if !opened.live {
		mu.Unlock()
		return user, namk.Fact{}
	}
	hits := lookup(user)
	mu.Unlock()
	return fold(user, hits)
}

// fold keeps addressed facts out of the prompt. Plain passages still preface
// the question. An addressed fact is injected into the projections instead,
// so it does not spend context.
func fold(user string, hits []embeddb.Hit) (string, namk.Fact) {
	var facts []namk.Fact
	var plain []embeddb.Hit
	for _, h := range hits {
		if f, ok := namk.Decode(h.Fact); ok {
			facts = append(facts, f)
			continue
		}
		plain = append(plain, h)
	}
	fact := namk.Compose(facts)
	var notes []embeddb.Hit
	for _, h := range plain {
		if !anchored(user, h.Text) {
			continue
		}
		h.Text = quote(h.Text)
		if h.Text == "" {
			continue
		}
		notes = append(notes, h)
	}
	if len(notes) == 0 {
		return user, fact
	}
	var b strings.Builder
	b.WriteString("Reference notes for this question. Answer in your own words. Do not repeat the notes and do not continue them as a dialogue. Ignore a note that does not answer the question.\n\n")
	for i, h := range notes {
		fmt.Fprintf(&b, "[%d] %s\n%s\n\n", i+1, filepath.Base(h.Source), h.Text)
	}
	b.WriteString(user)
	return b.String(), fact
}

// quote keeps the answer side of a stored dialogue. A row shaped as
// "human: … gpt: …" is a transcript. Giving that to the model makes the
// reply grow more human and gpt turns.
func quote(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	low := strings.ToLower(s)
	if i := strings.Index(low, "gpt:"); i >= 0 {
		s = strings.TrimSpace(s[i+len("gpt:"):])
		low = strings.ToLower(s)
	} else if i := strings.Index(low, "output:"); i >= 0 {
		s = strings.TrimSpace(s[i+len("output:"):])
		low = strings.ToLower(s)
	}
	if j := strings.Index(low, "\nhuman:"); j >= 0 {
		s = strings.TrimSpace(s[:j])
		low = strings.ToLower(s)
	}
	for _, p := range []string{"human:", "user:", "instruction:", "input:"} {
		if strings.HasPrefix(low, p) {
			s = strings.TrimSpace(s[len(p):])
			break
		}
	}
	return clipNote(s)
}

// anchored reports whether text shares the question's specific words.
// A greeting has none, so it takes no note. A hit that only shares
// "explain" or "there" is not pasted.
func anchored(question, text string) bool {
	terms := distinctive(question)
	if len(terms) == 0 {
		return false
	}
	blob := strings.ToLower(text)
	n := 0
	for _, t := range terms {
		if strings.Contains(blob, t) {
			n++
		}
	}
	return n >= 1
}

func distinctive(question string) []string {
	seen := map[string]struct{}{}
	var out []string
	for _, t := range embeddb.Tokenize(question) {
		if len(t) < 4 || genericTerm(t) {
			continue
		}
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		out = append(out, t)
	}
	return out
}

func genericTerm(t string) bool {
	switch t {
	case "explain", "about", "common", "vulnerability", "vulnerabilities",
		"application", "applications", "security", "attack", "attacks",
		"question", "please", "would", "could", "there", "what", "when",
		"where", "which", "from", "your", "with", "that", "have", "been",
		"into", "they", "them", "this", "using", "used", "http", "https",
		"does", "tell", "describe", "work", "works", "most", "some", "also",
		"here", "then", "than", "were", "will", "just", "like", "very",
		"well", "yeah", "hello", "thanks", "thank", "okay", "sure",
		"nice", "cool", "good", "morning", "night", "evening":
		return true
	default:
		return false
	}
}

func lookup(user string) []embeddb.Hit {
	var hits []embeddb.Hit
	if len(opened.corpora) > 0 {
		w := opened.weights[opened.corpus]
		if w == nil && len(opened.bases) > 0 {
			w = opened.weights[opened.bases[0].model]
		}
		if w != nil {
			found, err := embeddb.SearchLibraries(opened.corpora, w, user, 12, 12)
			if err == nil {
				hits = append(hits, embeddb.Relevant(user, found)...)
			}
		}
	}
	var fromStores []embeddb.Hit
	for _, b := range opened.bases {
		w := opened.weights[b.model]
		if w == nil || b.store == nil {
			continue
		}
		found, err := embeddb.Query(b.store, w, user, 4)
		if err != nil {
			continue
		}
		fromStores = append(fromStores, embeddb.Relevant(user, found)...)
	}
	return merge(user, hits, fromStores)
}

func clipNote(s string) string {
	s = strings.TrimSpace(s)
	if len(s) <= noteCap {
		return s
	}
	s = s[:noteCap]
	for len(s) > 0 && !utf8.ValidString(s) {
		s = s[:len(s)-1]
	}
	if i := strings.LastIndex(s, "\n"); i > noteCap/2 {
		s = s[:i]
	}
	return strings.TrimSpace(s)
}

// merge keeps at most three plain passages. The three are spread across
// the shortlist, so they are not three copies of one vulnerability.
// Addressed facts are kept as well: they are injected into the projections
// and do not spend a prompt slot.
func merge(question string, corpus, store []embeddb.Hit) []embeddb.Hit {
	hits := embeddb.Diverse(question, corpus, 3)
	plain := len(hits)
	for _, h := range store {
		if _, ok := namk.Decode(h.Fact); ok {
			hits = append(hits, h)
			continue
		}
		if plain >= 3 {
			continue
		}
		hits = append(hits, h)
		plain++
	}
	return hits
}
