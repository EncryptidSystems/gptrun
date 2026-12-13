package main

import (
	"fmt"
	"os"
	"strings"

	"gptrun/internal/embeddb"
	"gptrun/internal/namk"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 || args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
		fmt.Print(usage)
		return nil
	}
	switch args[0] {
	case "index":
		return cmdIndex(args[1:])
	case "index-corpus":
		return cmdCorpus(args[1:])
	case "query":
		return cmdQuery(args[1:])
	case "serve":
		return cmdServe(args[1:])
	default:
		return fmt.Errorf("unknown %q\n%s", args[0], usage)
	}
}

const usage = `embeddb is the RAG library for ModelRun. Passages are embedded with Hodge-5
(model.embed_tokens.weight) and scored with ultimate_db BM25.

A .docx note or a .namk.jsonl file is indexed as neuron-addressable facts.
Retrieval still matches the passage. Inference writes the fact's trits into
the key or value projection. The passage is not pasted into the prompt.
Knowledge bases are on by default. ~/EmbedDB/knowledge.yaml names the stores.
EMBEDDB_KNOWLEDGE replaces that file. EMBEDDB_NOTES=0 turns them off.
A knowledge: block in the gptrun --config file replaces the default file.

  embeddb index [-store FILE] [-model DIR] PATH...
  embeddb index-corpus [-src DIR] [-out DIR]
  embeddb query [-store FILE] [-model DIR] [-k N] TEXT
  embeddb serve [-store FILE] [-model DIR] [-addr 127.0.0.1:8931]

-store defaults to ~/EmbedDB/store/rag.edb
-model defaults to ~/models/dev/hodge-5
`

func flag(args []string, name, def string) (string, []string) {
	out := make([]string, 0, len(args))
	val := def
	for i := 0; i < len(args); i++ {
		if args[i] == name && i+1 < len(args) {
			val = args[i+1]
			i++
			continue
		}
		out = append(out, args[i])
	}
	return val, out
}

func cmdIndex(args []string) error {
	storePath, args := flag(args, "-store", embeddb.DefaultStore())
	model, args := flag(args, "-model", embeddb.DefaultModel())
	if len(args) == 0 {
		return fmt.Errorf("embeddb index: name a file or directory")
	}
	w, err := embeddb.OpenWeight(model)
	if err != nil {
		return err
	}
	defer w.Close()
	s, err := embeddb.Open(storePath)
	if err != nil {
		return err
	}
	if s.Model == "" {
		s.Model = w.Path
	}
	n := 0
	for _, p := range args {
		c, err := s.IndexPath(w, p)
		if err != nil {
			return err
		}
		n += c
		fmt.Fprintf(os.Stderr, "%s  %d\n", p, c)
	}
	if err := s.Save(); err != nil {
		return err
	}
	fmt.Printf("indexed %d new chunks, %d in %s\n", n, s.Len(), storePath)
	fmt.Printf("embedding %s  dim %d\n", w.Path, w.Dim())
	return nil
}

func cmdCorpus(args []string) error {
	src, args := flag(args, "-src", `D:\datasets\Vyber07-cyber-security`)
	out, args := flag(args, "-out", embeddb.DefaultCorpus())
	if len(args) != 0 {
		return fmt.Errorf("embeddb index-corpus: unexpected %s", strings.Join(args, " "))
	}
	var srcs []string
	for _, p := range strings.Split(src, ";") {
		p = strings.TrimSpace(p)
		if p != "" {
			srcs = append(srcs, p)
		}
	}
	n, err := embeddb.BuildCorpusRoots(srcs, out)
	if err != nil {
		return err
	}
	fmt.Printf("corpus %d passages in %s\n", n, out)
	return nil
}

func cmdQuery(args []string) error {
	storePath, args := flag(args, "-store", embeddb.DefaultStore())
	model, args := flag(args, "-model", embeddb.DefaultModel())
	ks, args := flag(args, "-k", "4")
	k := 4
	fmt.Sscanf(ks, "%d", &k)
	q := strings.TrimSpace(strings.Join(args, " "))
	if q == "" {
		return fmt.Errorf("embeddb query: text missing")
	}
	var hits []embeddb.Hit
	var weight *embeddb.Weight
	if w, err := embeddb.OpenWeight(model); err == nil {
		weight = w
		defer w.Close()
	}
	libs := embeddb.OpenCorpora(embeddb.Corpora())
	for _, c := range libs {
		defer c.Close()
	}
	if len(libs) > 0 {
		found, err := embeddb.SearchLibraries(libs, weight, q, 12, 12)
		if err != nil {
			return err
		}
		hits = append(hits, embeddb.Relevant(q, found)...)
	}
	if len(hits) > k {
		hits = hits[:k]
	}
	if len(hits) < k {
		if s, err := embeddb.Open(storePath); err == nil && s.Len() > 0 {
			use := s.Model
			if use == "" {
				use = model
			}
			w, err := embeddb.OpenWeight(use)
			if err != nil {
				return err
			}
			defer w.Close()
			found, err := embeddb.Query(s, w, q, k)
			if err != nil {
				return err
			}
			for _, h := range embeddb.Relevant(q, found) {
				hits = append(hits, h)
				if len(hits) == k {
					break
				}
			}
		}
	}
	if len(hits) == 0 {
		fmt.Println("(no match)")
		return nil
	}
	for i, h := range hits {
		text := h.Text
		if len(text) > 500 {
			text = text[:500]
		}
		fmt.Printf("[%d] %.3f  cos %.3f  bm25 %.3f  %s\n%s\n", i+1, h.Score, h.Cos, h.BM25, h.Source, text)
		if f, ok := namk.Decode(h.Fact); ok {
			fmt.Printf("  namk %s  bound %d  %d sites\n", f.ID, f.Bound, len(f.Sites))
		}
		fmt.Println()
	}
	return nil
}

func cmdServe(args []string) error {
	storePath, args := flag(args, "-store", embeddb.DefaultStore())
	model, args := flag(args, "-model", embeddb.DefaultModel())
	addr, args := flag(args, "-addr", "127.0.0.1:8931")
	if len(args) != 0 {
		return fmt.Errorf("embeddb serve: unexpected %s", strings.Join(args, " "))
	}
	s, err := embeddb.Open(storePath)
	if err != nil {
		return err
	}
	use := s.Model
	if use == "" {
		use = model
	}
	w, err := embeddb.OpenWeight(use)
	if err != nil {
		return err
	}
	defer w.Close()
	fmt.Printf("embeddb serve %s  chunks %d  %s\n", addr, s.Len(), w.Path)
	return embeddb.Serve(addr, s, w)
}
