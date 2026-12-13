package embeddb

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Serve answers retrieval queries on addr.
func Serve(addr string, s *Store, w *Weight) error {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(rw http.ResponseWriter, _ *http.Request) {
		writeJSON(rw, map[string]any{"ok": true, "chunks": s.Len(), "dim": s.Dim, "model": s.Model})
	})
	mux.HandleFunc("POST /query", func(rw http.ResponseWriter, r *http.Request) {
		var req struct {
			Q string `json:"q"`
			K int    `json:"k"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
		if req.K <= 0 {
			req.K = 4
		}
		hits, err := Query(s, w, req.Q, req.K)
		if err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
		writeJSON(rw, map[string]any{"hits": hits})
	})
	return http.ListenAndServe(addr, mux)
}

// Query embeds q with w and searches s.
func Query(s *Store, w *Weight, q string, k int) ([]Hit, error) {
	q = strings.TrimSpace(q)
	if q == "" {
		return nil, fmt.Errorf("empty query")
	}
	vec, err := w.Embed(q)
	if err != nil {
		return nil, err
	}
	return s.Search(vec, q, k), nil
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}
