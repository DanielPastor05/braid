package sched

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/DanielPastor05/braid/internal/backend"
)

// occupied is a scheduler whose only row is taken by a generation that will not
// end while the test is looking, so that whatever is submitted next stays in the
// queue. The channel is that generation's Result.
func occupied(t *testing.T, depth int) (*Scheduler, <-chan Result) {
	t.Helper()
	m := backend.NewMock()
	m.Base, m.PerSeq = 2*time.Millisecond, 0

	s, err := New(m, Config{MaxBatch: 1, QueueDepth: depth, MaxTokensLimit: 100_000})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })

	tokens, done, err := s.Submit(context.Background(), Request{Prompt: "x", MaxTokens: 100_000, Temperature: 1})
	if err != nil {
		t.Fatal(err)
	}
	<-tokens // it has the row, and the queue is empty
	return s, done
}

// TestAWaitingRequestIsNotForgotten: a deadline and a cancellation used to be
// looked at only when a request reached the front of the queue, so a caller who
// said "within a tenth of a second" was told no whenever the generation in front
// of it happened to end.
func TestAWaitingRequestIsNotForgotten(t *testing.T) {
	for _, c := range []struct {
		name    string
		maxWait time.Duration
		hangsUp bool
		want    error
	}{
		{"past its deadline", 10 * time.Millisecond, false, ErrDeadlineExceeded},
		{"cancelled", 0, true, context.Canceled},
	} {
		s, running := occupied(t, 8)
		ctx, hangUp := context.WithCancel(context.Background())
		defer hangUp()
		_, done, err := s.Submit(ctx, Request{Prompt: "y", MaxTokens: 1, Temperature: 1, MaxWait: c.maxWait})
		if err != nil {
			t.Fatal(err)
		}
		if c.hangsUp {
			hangUp()
		}

		select {
		case res := <-done:
			if !errors.Is(res.Err, c.want) {
				t.Errorf("%s: answered %v, want %v", c.name, res.Err, c.want)
			}
		case <-running:
			t.Errorf("%s: the generation in front of it had to end first", c.name)
		case <-time.After(5 * time.Second):
			t.Errorf("%s: never answered", c.name)
		}
	}
}

// TestARequestThatLeavesTheQueueLeavesRoom: the places held by callers who had
// gone away were refused to callers who had not.
func TestARequestThatLeavesTheQueueLeavesRoom(t *testing.T) {
	const depth = 4
	s, _ := occupied(t, depth)

	ask := func(ctx context.Context) (<-chan Result, error) {
		_, done, err := s.Submit(ctx, Request{Prompt: "y", MaxTokens: 1, Temperature: 1})
		return done, err
	}

	ctx, leave := context.WithCancel(context.Background())
	defer leave()
	var waiting []<-chan Result
	for i := range depth {
		done, err := ask(ctx)
		if err != nil {
			t.Fatalf("request %d of a queue of %d: %v", i, depth, err)
		}
		waiting = append(waiting, done)
	}
	if n := s.Stats().Waiting; n != depth {
		t.Errorf("%d requests are waiting and the gauge says %d", depth, n)
	}
	if _, err := ask(context.Background()); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("a full queue answered %v", err)
	}

	leave()
	for i, done := range waiting {
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatalf("request %d went away and still holds its place", i)
		}
	}
	if _, err := ask(context.Background()); err != nil {
		t.Errorf("an empty queue answered %v", err)
	}
	if n := s.Stats().Waiting; n != 1 {
		t.Errorf("one request is waiting and the gauge says %d", n)
	}
}

// TestTheQueueIsServedInOrder: it is a list now and not a channel, and a list can
// be read from either end.
func TestTheQueueIsServedInOrder(t *testing.T) {
	m := backend.NewMock()
	m.Base, m.PerSeq = time.Millisecond, 0
	s, err := New(m, Config{MaxBatch: 1, QueueDepth: 16, MaxTokensLimit: 64})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })

	var dones []<-chan Result
	for range 8 {
		_, done, err := s.Submit(context.Background(), Request{Prompt: "x", MaxTokens: 3, Temperature: 1})
		if err != nil {
			t.Fatal(err)
		}
		dones = append(dones, done)
	}
	var last time.Duration
	for i, done := range dones {
		res := <-done
		if res.Err != nil {
			t.Fatal(res.Err)
		}
		if res.Queued < last {
			t.Errorf("request %d waited %v, less than the one before it, which waited %v", i, res.Queued, last)
		}
		last = res.Queued
	}
}
