package hodge

import (
	"os"
	"strconv"
	"strings"
)

// A reply that opens a JSON object (a tool call, or JSON the person asked
// for) is decoded inside that object at jsonTemp, by default greedily. At a
// chat temperature the checkpoint writes the object's keys and the tool name
// loosely (tool="exec", "tool":"ls", a URL copied from the instructions);
// greedy, it writes the call the instructions show. The { that opens the
// object is still drawn at the chat temperature, so whether to call a tool
// stays the model's choice, and the words around the object keep it too.

// jsonSpan follows the reply text: an object starts at a { that opens the
// reply or a line, and ends when its braces close. Braces inside strings do
// not count.
type jsonSpan struct {
	depth     int
	inStr     bool
	esc       bool
	lineStart bool // only spaces since the reply or the line began
}

func newJSONSpan() *jsonSpan { return &jsonSpan{lineStart: true} }

// inside reports that the next token is inside an object.
func (s *jsonSpan) inside() bool { return s.depth > 0 }

func (s *jsonSpan) feed(piece string) {
	for i := 0; i < len(piece); i++ {
		c := piece[i]
		if s.depth == 0 {
			switch {
			case c == '{' && s.lineStart:
				s.depth = 1
				s.lineStart = false
			case c == '\n':
				s.lineStart = true
			case c == ' ' || c == '\t' || c == '\r':
			default:
				s.lineStart = false
			}
			continue
		}
		if s.inStr {
			switch {
			case s.esc:
				s.esc = false
			case c == '\\':
				s.esc = true
			case c == '"':
				s.inStr = false
			}
			continue
		}
		switch c {
		case '"':
			s.inStr = true
		case '{':
			s.depth++
		case '}':
			s.depth--
			if s.depth == 0 {
				s.lineStart = false
			}
		}
	}
}

// jsonTemp is the temperature inside an object: MODELRUN_JSON_TEMP, 0
// (greedy) when unset. "same" keeps the chat temperature; it returns -1.
func jsonTemp() float64 {
	v := strings.TrimSpace(os.Getenv("MODELRUN_JSON_TEMP"))
	if v == "" {
		return 0
	}
	if strings.EqualFold(v, "same") {
		return -1
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || f < 0 {
		return 0
	}
	return f
}

// tempAt is the temperature for the next token.
func tempAt(chat float64, s *jsonSpan, inner float64) float64 {
	if inner >= 0 && s.inside() && inner < chat {
		return inner
	}
	return chat
}
