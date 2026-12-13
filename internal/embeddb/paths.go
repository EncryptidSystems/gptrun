package embeddb

import (
	"os"
	"path/filepath"
	"strings"
)

// Root is the EmbedDB tree. EMBEDDB replaces it.
func Root() string {
	if v := os.Getenv("EMBEDDB"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, "EmbedDB")
}

// DefaultStore is the RAG file ModelRun opens.
func DefaultStore() string {
	if v := os.Getenv("EMBEDDB_STORE"); v != "" {
		return v
	}
	return filepath.Join(Root(), "store", "rag.edb")
}

// MemoryStore is the user-memory file. EMBEDDB_MEMORY replaces it.
// Each source name is one note. RAG searches it with the other bases.
func MemoryStore() string {
	if v := strings.TrimSpace(os.Getenv("EMBEDDB_MEMORY")); v != "" {
		return v
	}
	return filepath.Join(Root(), "store", "memory.edb")
}

// DefaultModel is the Hodge-5 checkpoint directory. EMBEDDB_MODEL replaces it.
func DefaultModel() string {
	if v := os.Getenv("EMBEDDB_MODEL"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, "models", "dev", "hodge-5")
}

// DefaultKnowledge is the knowledge-base file. EMBEDDB_KNOWLEDGE replaces it.
// A missing file still means the default store, with bases on.
func DefaultKnowledge() string {
	if v := strings.TrimSpace(os.Getenv("EMBEDDB_KNOWLEDGE")); v != "" {
		return v
	}
	return filepath.Join(Root(), "knowledge.yaml")
}
