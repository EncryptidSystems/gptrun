package embeddb

import "strings"

const (
	chunkTokens = 256
	chunkOver   = 32
)

// Chunks cuts text into windows of the checkpoint's own tokens.
func Chunks(tok *Tokenizer, text string) []string {
	text = strings.TrimSpace(text)
	if text == "" || tok == nil {
		return nil
	}
	ids := tok.Encode(text, false)
	if len(ids) == 0 {
		return nil
	}
	step := chunkTokens - chunkOver
	if step < 1 {
		step = chunkTokens
	}
	var out []string
	for i := 0; i < len(ids); {
		j := i + chunkTokens
		if j > len(ids) {
			j = len(ids)
		}
		piece := strings.TrimSpace(tok.Decode(ids[i:j], false))
		if piece != "" {
			out = append(out, piece)
		}
		if j == len(ids) {
			break
		}
		i += step
	}
	return out
}
