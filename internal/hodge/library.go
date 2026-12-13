package hodge

import "strings"

// noteTurn is the text the model reads for this question. prefix is the
// library block, without the question. said is the question, and it may
// already carry earlier basins in front of user. The block sits immediately
// in front of the question. The chat log keeps said, so the next turn does
// not still hold these passages.
func noteTurn(prefix, said, user string) string {
	if prefix == "" {
		return said
	}
	if user != "" && strings.HasSuffix(said, user) {
		return said[:len(said)-len(user)] + prefix + user
	}
	return prefix + said
}
