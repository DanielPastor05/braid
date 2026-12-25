package backend

import (
	"strings"
	"testing"
	"time"
)

// TestNewWorkerWaitsUntilTheModelIsLoaded is what "the worker started" has to
// mean.
//
// It used to mean that the operating system had started a process. A worker whose
// checkpoint was missing, or built for another context, started perfectly well
// and died a moment later, so the server announced that it was listening and then
// failed every request it was sent. Now a worker says hello once it could answer
// a step, and until it has, there is no worker.
func TestNewWorkerWaitsUntilTheModelIsLoaded(t *testing.T) {
	cases := []struct {
		mode string
		why  string
		says string
	}{
		{"stillborn", "died while loading", "before it was ready"},
		{"mute", "never came up", "was not ready within"},
		{"old", "speaks the previous protocol", "another version"},
		{"narrow", "was built for another context", "256"},
	}
	for _, c := range cases {
		t.Run(c.mode, func(t *testing.T) {
			exe, prefix := startFake(t, c.mode)
			started := time.Now()
			w, err := NewWorker(exe, prefix, WorkerOptions{StartTimeout: 500 * time.Millisecond}, quiet())
			if err == nil {
				_ = w.Close()
				t.Fatalf("a worker that %s was reported as started", c.why)
			}
			if !strings.Contains(err.Error(), c.says) {
				t.Errorf("the error does not say what was wrong, wanted %q in: %v", c.says, err)
			}
			if waited := time.Since(started); waited > 5*time.Second {
				t.Errorf("took %v to give up on a 500ms limit", waited)
			}
		})
	}
}

// TestAWorkerWithAnotherAlphabetIsRefused: the .vocab file is read by both sides,
// and a server that read a different one would turn every id into the wrong
// character without a single error.
func TestAWorkerWithAnotherAlphabetIsRefused(t *testing.T) {
	exe, prefix := startFake(t, "normal")
	writeAlphabet(t, prefix, fakeVocab-1)

	w, err := NewWorker(exe, prefix, WorkerOptions{}, quiet())
	if err == nil {
		_ = w.Close()
		t.Fatal("a worker with 120 symbols was accepted beside a 119-symbol alphabet")
	}
	if !strings.Contains(err.Error(), "120") || !strings.Contains(err.Error(), "119") {
		t.Errorf("the error does not name both sizes: %v", err)
	}
}
