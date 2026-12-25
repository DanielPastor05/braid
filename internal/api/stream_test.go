package api

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/DanielPastor05/braid/internal/backend"
	"github.com/DanielPastor05/braid/internal/sched"
)

// scripted is a model that says exactly these bytes, one a step.
type scripted struct {
	*backend.Mock
	says string
	at   int
}

func (s *scripted) Step(_ context.Context, windows [][]int32, _ []int32, _ []backend.Slot,
	_ []float32, _ []uint64) ([]int32, error) {
	id := int32(s.says[s.at])
	s.at++
	return []int32{id}, nil
}

type received struct {
	ID   *int32  `json:"id"`
	Text *string `json:"t"`
}

func streamOf(t *testing.T, says string) []received {
	t.Helper()
	mock := backend.NewMock()
	be := &scripted{Mock: mock, says: says}
	s, err := sched.New(be, sched.Config{MaxBatch: 1, QueueDepth: 1, MaxTokensLimit: 64})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	srv := httptest.NewServer(New(s, be, slog.New(slog.NewTextHandler(io.Discard, nil))).Routes())
	t.Cleanup(srv.Close)

	body, _ := json.Marshal(map[string]any{"prompt": "x", "max_tokens": len(says)})
	resp := post(t, srv, string(body))
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}

	var out []received
	for _, event := range strings.Split(string(raw), "\n\n") {
		payload, ok := strings.CutPrefix(event, "event: token\ndata: ")
		if !ok {
			continue
		}
		var tok received
		if err := json.Unmarshal([]byte(payload), &tok); err != nil {
			t.Fatalf("%q: %v", payload, err)
		}
		out = append(out, tok)
	}
	return out
}

// TestCharactersSurviveTheStream: the model's alphabet is bytes, so a character
// outside ASCII is several tokens, and each used to be sent as text on its own.
// A lone byte of one is not text. The JSON encoder replaced every one of them, and
// what was an ñ on the way in was two U+FFFD on the way out.
func TestCharactersSurviveTheStream(t *testing.T) {
	const says = "año — ok 🙂"
	events := streamOf(t, says)

	if len(events) != len(says) {
		t.Errorf("%d tokens arrived as %d events", len(says), len(events))
	}
	var got strings.Builder
	for i, e := range events {
		if e.ID == nil || *e.ID != int32(says[i]) {
			t.Fatalf("event %d does not carry its token's id: %+v", i, e)
		}
		got.WriteString(*e.Text)
	}
	if got.String() != says {
		t.Errorf("the model said %q and the client read %q", says, got.String())
	}
}

// TestBytesThatAreNotACharacterAreMarkedOnce: a model is free to say nonsense, and
// to be cut off in the middle of a character by max_tokens. Both have to reach the
// client as something, and neither may hold back what comes after it.
func TestBytesThatAreNotACharacterAreMarkedOnce(t *testing.T) {
	for _, c := range []struct{ name, says, want string }{
		{"a stray byte", "a\xffb", "a\uFFFDb"},
		{"a character that is never finished", "a\xe2z", "a\uFFFDz"},
		{"cut off at the end", "a\xf0\x9f\x99", "a\uFFFD"},
	} {
		var got strings.Builder
		for _, e := range streamOf(t, c.says) {
			got.WriteString(*e.Text)
		}
		if got.String() != c.want {
			t.Errorf("%s: read %q, want %q", c.name, got.String(), c.want)
		}
	}
}

// sometimesDown is a backend that can be without a worker.
type sometimesDown struct {
	*backend.Mock
	ready atomic.Bool
}

func (s *sometimesDown) Ready() bool { return s.ready.Load() }

// TestReadinessIsNotLiveness: the process being up and the model being there are
// different facts with different remedies. Restarting a server because its worker
// is reloading only makes it reload twice; sending it traffic meanwhile only makes
// the traffic wait.
func TestReadinessIsNotLiveness(t *testing.T) {
	be := &sometimesDown{Mock: backend.NewMock()}
	s, err := sched.New(be, sched.Config{MaxBatch: 1, QueueDepth: 1, MaxTokensLimit: 8})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })

	// Through the guard and with no token, because that is how a probe asks.
	h := New(s, be, slog.New(slog.NewTextHandler(io.Discard, nil))).Handler(NewGuard("s3cret", 1, 1))
	ask := func(path string) int {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		return w.Code
	}

	if live, ready := ask("/healthz"), ask("/readyz"); live != http.StatusOK || ready != http.StatusServiceUnavailable {
		t.Errorf("with no worker: /healthz %d and /readyz %d, want 200 and 503", live, ready)
	}
	be.ready.Store(true)
	if live, ready := ask("/healthz"), ask("/readyz"); live != http.StatusOK || ready != http.StatusOK {
		t.Errorf("with a worker: /healthz %d and /readyz %d, want 200 and 200", live, ready)
	}
}

// TestABackendThatCannotSayIsReady: the mock has no worker to lose.
func TestABackendThatCannotSayIsReady(t *testing.T) {
	srv := serve(t, sched.Config{MaxBatch: 1, QueueDepth: 1, MaxTokensLimit: 8}, nil)
	get(t, srv, "/readyz")
}
