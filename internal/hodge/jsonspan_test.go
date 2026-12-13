package hodge

import "testing"

func TestJSONSpanFollowsTheObject(t *testing.T) {
	s := newJSONSpan()
	steps := []struct {
		piece  string
		inside bool
	}{
		{"{\"", true},
		{"type\":\"tool_call\",\"tool\":\"", true},
		{"exec\",\"args\":{\"cmd\":\"echo }{\"", true}, // braces in a string do not count
		{"}", true},
		{"}", false},
		{" Done.", false},
		{" Use {braces} in prose.", false}, // not at a line start
		{"\n  {", true},
		{"\"x\": 1}", false},
	}
	for i, st := range steps {
		s.feed(st.piece)
		if s.inside() != st.inside {
			t.Fatalf("step %d %q: inside %v", i, st.piece, s.inside())
		}
	}
}

func TestTempAt(t *testing.T) {
	s := newJSONSpan()
	if got := tempAt(1, s, 0); got != 1 {
		t.Fatalf("outside %v", got)
	}
	s.feed("{")
	if got := tempAt(1, s, 0); got != 0 {
		t.Fatalf("inside %v", got)
	}
	if got := tempAt(1, s, -1); got != 1 {
		t.Fatalf("same %v", got)
	}
	if got := tempAt(0.1, s, 0.3); got != 0.1 {
		t.Fatalf("lower chat temp %v", got)
	}
}

func TestJSONTempEnv(t *testing.T) {
	for v, want := range map[string]float64{"": 0, "same": -1, "SAME": -1, "0.3": 0.3, "x": 0, "-2": 0} {
		t.Setenv("MODELRUN_JSON_TEMP", v)
		if got := jsonTemp(); got != want {
			t.Fatalf("%q: %v want %v", v, got, want)
		}
	}
}
