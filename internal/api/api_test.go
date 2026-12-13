package api

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gptrun/internal/catalog"
)

func TestTags(t *testing.T) {
	root := t.TempDir()
	t.Setenv("GPTRUN_MODELS", root)
	dir := filepath.Join(root, "hodge-5.2")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"model.bnz", "tokenizer.json", "tokenizer_config.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"hidden_size":8,"num_hidden_layers":2,"vocab_size":32}`), 0o644); err != nil {
		t.Fatal(err)
	}
	text := "models:\n  - model: model.bnz\n    tokenizer: tokenizer.json\n    tokenizer_config: tokenizer_config.json\n    config: config.json\n"
	if err := os.WriteFile(filepath.Join(dir, "hodge-5.2.bnz.yaml"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(Handler())
	defer srv.Close()
	res, err := http.Get(srv.URL + "/api/tags")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		t.Fatal(res.Status)
	}
	var body struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.NewDecoder(res.Body).Decode(&body); err != nil {
		t.Fatal(err)
	}
	if len(body.Models) != 1 || body.Models[0].Name != "hodge-5.2" {
		t.Fatalf("%+v", body.Models)
	}
	res, err = http.Post(srv.URL+"/api/show", "application/json", strings.NewReader(`{"name":"hodge-5.2"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		t.Fatal(res.Status)
	}
	var shown struct {
		Details catalog.Model `json:"details"`
	}
	if err := json.NewDecoder(res.Body).Decode(&shown); err != nil {
		t.Fatal(err)
	}
	if shown.Details.Family != catalog.FamilyHodge || shown.Details.Name != "hodge-5.2" || shown.Details.Harness == "" {
		t.Fatalf("%+v", shown.Details)
	}
}

func TestMemoryRejectsABlankName(t *testing.T) {
	srv := httptest.NewServer(Handler())
	defer srv.Close()
	res, err := http.Post(srv.URL+"/api/memory", "application/json", strings.NewReader(`{"name":"","text":"a note"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusBadRequest {
		t.Fatal(res.Status)
	}
}

func TestShowMissing(t *testing.T) {
	srv := httptest.NewServer(Handler())
	defer srv.Close()
	res, err := http.Post(srv.URL+"/api/show", "application/json", strings.NewReader(`{"name":"nope"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusNotFound {
		t.Fatal(res.Status)
	}
}
