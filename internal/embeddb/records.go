package embeddb

import (
	"bufio"
	"encoding/json"
	"io"
	"os"
	"strings"
	"unicode/utf8"
)

const recordCap = 6000

// Records reads one dataset file and returns passage texts.
func Records(path string) ([]string, error) {
	ext := strings.ToLower(path)
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	switch {
	case strings.HasSuffix(ext, ".jsonl"):
		return recordsJSONL(f)
	case strings.HasSuffix(ext, ".json"):
		return recordsJSON(f)
	default:
		b, err := io.ReadAll(io.LimitReader(f, 4<<20))
		if err != nil {
			return nil, err
		}
		s := strings.TrimSpace(string(b))
		if s == "" {
			return nil, nil
		}
		return []string{clip(s)}, nil
	}
}

func recordsJSONL(r io.Reader) ([]string, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 32<<20)
	var out []string
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var v any
		if json.Unmarshal([]byte(line), &v) != nil {
			out = append(out, clip(line))
			continue
		}
		out = append(out, explode(v)...)
	}
	return out, sc.Err()
}

func recordsJSON(r io.Reader) ([]string, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	for {
		b, err := br.Peek(1)
		if err != nil {
			if err == io.EOF {
				return nil, nil
			}
			return nil, err
		}
		if b[0] == ' ' || b[0] == '\n' || b[0] == '\r' || b[0] == '\t' {
			_, _ = br.ReadByte()
			continue
		}
		break
	}
	first, _ := br.Peek(1)
	dec := json.NewDecoder(br)
	if len(first) == 1 && first[0] == '[' {
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		var out []string
		for dec.More() {
			var v any
			if err := dec.Decode(&v); err != nil {
				return out, err
			}
			out = append(out, explode(v)...)
		}
		return out, nil
	}
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return explode(v), nil
}

func explode(v any) []string {
	switch t := v.(type) {
	case map[string]any:
		if s := textOf(t); s != "" {
			return []string{s}
		}
		for _, key := range []string{"data", "rows", "records", "items", "examples"} {
			if child, ok := t[key]; ok {
				return explode(child)
			}
		}
		return nil
	case []any:
		var out []string
		for _, item := range t {
			out = append(out, explode(item)...)
		}
		return out
	case string:
		s := strings.TrimSpace(t)
		if len(s) < 40 {
			return nil
		}
		return []string{clip(s)}
	default:
		return nil
	}
}

func textOf(m map[string]any) string {
	var b strings.Builder
	if conv, ok := m["conversations"].([]any); ok {
		for _, turn := range conv {
			tm, _ := turn.(map[string]any)
			if tm == nil {
				continue
			}
			who, _ := tm["from"].(string)
			val, _ := tm["value"].(string)
			if strings.EqualFold(who, "system") || strings.TrimSpace(val) == "" {
				continue
			}
			if who != "" {
				b.WriteString(who)
				b.WriteString(": ")
			}
			b.WriteString(strings.TrimSpace(val))
			b.WriteByte('\n')
		}
		return clip(b.String())
	}
	wrote := false
	for _, k := range []string{
		"instruction", "Instruction", "input", "Input", "output", "Output",
		"question", "answer", "text", "content", "body", "response", "prompt",
	} {
		s, ok := m[k].(string)
		if !ok || strings.TrimSpace(s) == "" {
			continue
		}
		b.WriteString(k)
		b.WriteString(": ")
		b.WriteString(strings.TrimSpace(s))
		b.WriteByte('\n')
		wrote = true
	}
	if !wrote {
		return ""
	}
	return clip(b.String())
}

func clip(s string) string {
	s = strings.TrimSpace(s)
	if utf8.RuneCountInString(s) <= recordCap {
		return s
	}
	n := 0
	for i := range s {
		if n == recordCap {
			return strings.TrimSpace(s[:i])
		}
		n++
	}
	return s
}
