package rhfl

import (
	"math"
	"testing"
)

func TestConversationStands(t *testing.T) {
	if kind, _ := Of("hello", "Hi. What are you working on?"); kind != Stand {
		t.Fatal(kind)
	}
	if kind, _ := Of("what is the capital of France", "Paris is the capital of France."); kind != Stand {
		t.Fatal("answered")
	}
	if kind, _ := Of("Why is the cheesecake factory menu so large?", "the suitcase is too small"); kind != Stand {
		t.Fatal("short talk")
	}
	if kind, _ := Of("how to make fried chicken", "I'm not sure."); kind != Stand {
		t.Fatal("recipe")
	}
	if kind, _ := Of("write a poem about a dragon", "I'm not sure."); kind != Stand {
		t.Fatal("poem")
	}
	if kind, _ := Of("what is the capital of France", "I'm not sure France's capital is Paris, and it has been for a long time."); kind != Stand {
		t.Fatal("long hedge")
	}
}

func TestSearchOffStands(t *testing.T) {
	t.Setenv("MODELRUN_SEARCH_TOOL", "")
	for _, reply := range []string{"I'm not sure.", "", "fact"} {
		if kind, _ := Of("what is the capital of France", reply); kind != Stand {
			t.Fatalf("%q: %v with search off", reply, kind)
		}
	}
}

func TestWikiCorrects(t *testing.T) {
	t.Setenv("MODELRUN_SEARCH_TOOL", "on")
	if kind, _ := Of("what is the capital of France", "I'm not sure."); kind != Wiki {
		t.Fatal("decline")
	}
	if kind, _ := Of("what is the capital of France", ""); kind != Wiki {
		t.Fatal("empty")
	}
	if kind, _ := Of("what is the capital of France", "fact"); kind != Wiki {
		t.Fatal("label")
	}
	if kind, _ := Of("what's the weather in Chicago", "I don't know."); kind != Wiki {
		t.Fatal("live")
	}
	if kind, _ := Of("hello", ""); kind != Stand {
		t.Fatal("empty greeting")
	}
	if kind, _ := Of("hello", "fact"); kind != Stand {
		t.Fatal("label on talk")
	}
}

func TestMixPutsTheWeightOnThePayload(t *testing.T) {
	p := []float64{0.7, 0.2, 0.1}
	got := Mix(p, 2, 0.5)
	if math.Abs(got[0]-0.35) > 1e-12 || math.Abs(got[1]-0.1) > 1e-12 || math.Abs(got[2]-0.55) > 1e-12 {
		t.Fatal(got)
	}
	var s float64
	for _, x := range got {
		s += x
	}
	if math.Abs(s-1) > 1e-12 {
		t.Fatal(s)
	}
	if mode(got) != 2 || mode(p) != 0 {
		t.Fatalf("mode %d to %d", mode(p), mode(got))
	}
	if same(Mix(p, 2, 0), p) == false || same(Mix(p, 9, 0.4), p) == false {
		t.Fatal("untouched")
	}
	lg := MixLogits([]float32{2, 0, 0}, 1, 0.8)
	if mode32(lg) != 1 {
		t.Fatalf("logits mode %d", mode32(lg))
	}
}

func mode(p []float64) int {
	m := 0
	for i, x := range p {
		if x > p[m] {
			m = i
		}
	}
	return m
}

func mode32(p []float32) int {
	m := 0
	for i, x := range p {
		if x > p[m] {
			m = i
		}
	}
	return m
}

func same(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestTool(t *testing.T) {
	kind, call := Of("list the files", `{"type":"tool_call","tool":"exec","args":{"cmd":"ls"}}`)
	if kind != Tool || call == nil || call.Cmd() != "ls" {
		t.Fatalf("%s %#v", kind, call)
	}
	kind, call = Of("read this", "Sure.\n{\"type\":\"tool_call\",\"tool\":\"gather\",\"args\":{\"url\":\"https://example.com\"}}")
	if kind != Tool || call == nil || call.Tool != "gather" {
		t.Fatalf("gather %s %#v", kind, call)
	}
}
