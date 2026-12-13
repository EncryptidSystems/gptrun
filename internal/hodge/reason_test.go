package hodge

import "testing"

func TestLlamaFamily(t *testing.T) {
	if !llamaFamily([]byte(`{"vision_config":{"model_type":"gemma4_vision"},"num_hidden_layers":42}`)) {
		t.Fatal("5.2")
	}
	if !llamaFamily([]byte(`{"num_hidden_layers":48}`)) {
		t.Fatal("deeper cut")
	}
	if llamaFamily([]byte(`{"model_type":"hodge","num_hidden_layers":36}`)) {
		t.Fatal("5o")
	}
}

func TestSpecialTexts(t *testing.T) {
	bos, eos, err := specialTexts([]byte(`{"bos_token":"<|begin_of_text|>","eos_token":{"content":"<|end_of_text|>"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if bos != "<|begin_of_text|>" || eos != "<|end_of_text|>" {
		t.Fatalf("bos %q eos %q", bos, eos)
	}
}

func TestOpenFinal(t *testing.T) {
	m := &Model{}
	d := &dialog{}
	if m.openFinal(d, "thought") {
		t.Fatal("no stop")
	}
	m.tok = nil
	d.stopID = 1
	if m.openFinal(d, "thought") {
		t.Fatal("no tokenizer")
	}
}
