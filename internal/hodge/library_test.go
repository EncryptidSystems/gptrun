package hodge

import "testing"

func TestNoteTurnSitsInFrontOfTheQuestion(t *testing.T) {
	user := "What else is on the list?"
	prefix := "Library notes. Use them when they answer the question.\n\n[1] owasp\nA01 through A10.\n\n"
	if got := noteTurn(prefix, user, user); got != prefix+user {
		t.Fatalf("%q", got)
	}
	said := "Earlier:\nKerberos.\n\n" + user
	got := noteTurn(prefix, said, user)
	if got != "Earlier:\nKerberos.\n\n"+prefix+user {
		t.Fatalf("%q", got)
	}
	if noteTurn("", said, user) != said {
		t.Fatal("empty prefix changed the question")
	}
}
