package api

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"

	"gptrun/internal/rag"
)

func memory(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		list, err := rag.Memories()
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		if list == nil {
			list = []rag.Memory{}
		}
		writeJSON(w, map[string]any{"memories": list})
	case http.MethodPost:
		var req struct {
			Name string `json:"name"`
			Text string `json:"text"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 2<<20)).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if err := rag.Remember(strings.TrimSpace(req.Name), req.Text); err != nil {
			writeMemErr(w, err)
			return
		}
		writeJSON(w, map[string]string{"name": strings.TrimSpace(req.Name)})
	case http.MethodDelete:
		name := r.URL.Query().Get("name")
		if name == "" {
			var req struct {
				Name string `json:"name"`
			}
			_ = json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&req)
			name = req.Name
		}
		if err := rag.Forget(name); err != nil {
			writeMemErr(w, err)
			return
		}
		writeJSON(w, map[string]string{"name": strings.TrimSpace(name)})
	default:
		http.Error(w, "method", http.StatusMethodNotAllowed)
	}
}

func writeMemErr(w http.ResponseWriter, err error) {
	msg := err.Error()
	code := http.StatusBadGateway
	if strings.HasPrefix(msg, "memory name") || strings.HasPrefix(msg, "empty memory") || strings.HasPrefix(msg, "memory is") || strings.HasPrefix(msg, "no memory") {
		code = http.StatusBadRequest
	}
	if errors.Is(err, io.EOF) {
		code = http.StatusBadRequest
	}
	http.Error(w, msg, code)
}
