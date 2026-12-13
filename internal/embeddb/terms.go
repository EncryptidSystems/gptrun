package embeddb

import "strings"

// Tokenize is ultimate_db's term splitter: letters and digits, lowercased.
// BM25 postings use these terms. The embedding uses the model tokenizer.
func Tokenize(text string) []string {
	clean := func(c rune) bool {
		return !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
	}
	return strings.FieldsFunc(strings.ToLower(text), clean)
}
