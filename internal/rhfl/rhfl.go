// Package rhfl routes a finished reply for correction.
//
// The model speaks first. Wikipedia and the guest tools stay in the runtime,
// and they run only when the reply is a residual: a tool call and no other
// words, a bare fact label, an empty checkable answer, or a short decline of
// a live or checkable fact. A conversational
// reply stands, including one that does not repeat the question's words.
//
// Mix is the other correction: a calibrated eikonal read returns one memory
// token and the probability that its owner is the item the query refers to.
// That probability, times one minus the slip rate, is the weight on the memory
// token. The model keeps the rest.
package rhfl

import (
	"math"
	"regexp"
	"strings"

	"gptrun/internal/agent"
	"gptrun/internal/search"
)

// Kind is the correction, if any.
type Kind string

const (
	// Stand is a reply the person should read as said.
	Stand Kind = ""
	// Wiki is a short lookup that replaces the reply.
	Wiki Kind = "wiki"
	// Tool is one tool call and no other words.
	Tool Kind = "tool"
)

// Mix is the Bayes mixture of a memory payload and the model's distribution.
// pM sums to one over the token vocabulary. payload is the owner's token.
// omega is the calibrated weight, in [0,1]. The payload keeps weight omega
// and the model keeps the rest. A payload outside the vocabulary, or a
// non-positive weight, leaves the model unchanged.
func Mix(pM []float64, payload int, omega float64) []float64 {
	out := make([]float64, len(pM))
	copy(out, pM)
	if len(pM) == 0 || payload < 0 || payload >= len(pM) || omega <= 0 {
		return out
	}
	if omega > 1 {
		omega = 1
	}
	for i := range out {
		out[i] *= 1 - omega
	}
	out[payload] += omega
	return out
}

// MixLogits applies Mix to a model's logits and returns logits of the mixture.
// The sampler then draws the corrected distribution.
func MixLogits(lg []float32, payload int, omega float64) []float32 {
	if len(lg) == 0 || omega <= 0 || payload < 0 || payload >= len(lg) {
		return lg
	}
	if omega > 1 {
		omega = 1
	}
	max := math.Inf(-1)
	for _, v := range lg {
		if x := float64(v); x > max {
			max = x
		}
	}
	if math.IsInf(max, -1) {
		return lg
	}
	p := make([]float64, len(lg))
	var z float64
	for i, v := range lg {
		p[i] = math.Exp(float64(v) - max)
		z += p[i]
	}
	if z == 0 {
		return lg
	}
	for i := range p {
		p[i] /= z
	}
	mixed := Mix(p, payload, omega)
	out := make([]float32, len(lg))
	for i, x := range mixed {
		if x <= 0 {
			out[i] = float32(math.Inf(-1))
			continue
		}
		out[i] = float32(math.Log(x))
	}
	return out
}

// Of reads a finished reply. call is set only for Tool.
func Of(question, reply string) (Kind, *agent.Call) {
	if call := agent.CallIn(reply); call != nil {
		return Tool, call
	}
	if wiki(question, reply) {
		return Wiki, nil
	}
	return Stand, nil
}

func wiki(question, reply string) bool {
	if !agent.SearchOn() || !checkable(question) {
		return false
	}
	reply = strings.TrimSpace(reply)
	if reply == "" {
		return true
	}
	if agent.RouteOnly(reply) && agent.RouteOf(reply) == agent.Fact {
		return true
	}
	if !declined(reply) {
		return false
	}
	if agent.Live(question) {
		return true
	}
	return !search.CarriesName(question, reply)
}

// checkable is a fact a short lookup can settle.
func checkable(question string) bool {
	return agent.Live(question) || agent.NeedsFacts(question)
}

var decline = regexp.MustCompile(`(?i)^(?:i(?:'m| am) not sure|i do not know|i don't know|i cannot say|i can't say|i(?:'m| am) unsure|not sure)\b`)

func declined(reply string) bool {
	s := strings.TrimSpace(reply)
	if s == "" || len(strings.Fields(s)) > 16 {
		return false
	}
	return decline.MatchString(s)
}
