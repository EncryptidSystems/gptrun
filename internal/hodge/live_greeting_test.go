package hodge

import (
	"os"
	"strings"
	"testing"
)

// TestLiveGreeting is the reply the chat shows. MODELRUN_LIVE=1 loads
// hodge-5.2 once and asks hello, two plus two, and a recipe.
func TestLiveGreeting(t *testing.T) {
	if os.Getenv("MODELRUN_LIVE") == "" {
		t.Skip("MODELRUN_LIVE is not set")
	}
	t.Setenv("EMBEDDB_NOTES", "0")
	cfg := `C:\Users\grego\models\dev\hodge-5.2\hodge-5.2.bnz.yaml`
	SetLog(func(s string) { t.Log(s) })
	defer SetLog(nil)

	greedy := Opt{N: 32, Temp: 0, TempSet: true}
	hello, err := Transcript(cfg, []Turn{{Role: "user", Content: "hello"}}, greedy, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("greedy hello: %q", hello)
	if recited(hello) {
		t.Fatalf("greedy hello: %q", hello)
	}

	math, err := Transcript(cfg, []Turn{{Role: "user", Content: "What is two plus two?"}}, greedy, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("greedy math: %q", math)
	if !strings.Contains(strings.ToLower(math), "four") {
		t.Fatalf("math: %q", math)
	}

	dish, err := Transcript(cfg, []Turn{{Role: "user", Content: "how to make pancakes"}}, greedy, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("greedy pancakes: %q", dish)
	if recited(dish) || strings.EqualFold(strings.TrimSpace(dish), "how to make pancakes") {
		t.Fatalf("pancakes: %q", dish)
	}

	sampled := Opt{N: 40, ConfigSample: true}
	again, err := Transcript(cfg, []Turn{{Role: "user", Content: "hello"}}, sampled, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("sampled hello: %q", again)
	if recited(again) {
		t.Fatalf("sampled hello: %q", again)
	}
}

func recited(s string) bool {
	t := strings.TrimSpace(s)
	if len(t) < 2 {
		return true
	}
	low := strings.ToLower(t)
	for _, p := range []string{
		"in this response",
		"for recipes",
		"page or a command",
		"here's how you can use",
		"here is how you can use",
		"i'll use plain words",
		"i will use plain words",
		"you are hodge",
		"runs on this device",
		"weather",
	} {
		if strings.Contains(low, p) {
			return true
		}
	}
	return false
}
