package sched

import (
	"context"
	"io"
	"log/slog"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/DanielPastor05/braid/internal/backend"
)

// cachingMock is the mock with the worker's cache in front of it.
//
// It judges a row the way engine/worker.cpp does: what it holds is current when
// it belongs to the sequence asking and is exactly one position short of what is
// being asked about. When it is, the answer comes from what it holds and the
// window is ignored, which is what makes a wrong judgement visible: a mock that
// always read the window would be right however the slots were handed out.
type cachingMock struct {
	*backend.Mock
	rows    map[int32]cachedRow
	refills int
}

type cachedRow struct {
	owner uint64
	ids   []int32
}

func (c *cachingMock) Step(ctx context.Context, windows [][]int32, lengths []int32, slots []backend.Slot,
	temperatures []float32, seeds []uint64) ([]int32, error) {
	read := make([][]int32, len(windows))
	for i, window := range windows {
		read[i] = make([]int32, len(window))
		copy(read[i], window[:lengths[i]])

		slot, have := slots[i], int(lengths[i])-1
		if slot.Row < 0 {
			continue
		}
		if held := c.rows[slot.Row]; held.owner == slot.Owner && len(held.ids) == have {
			copy(read[i], held.ids)
		} else {
			c.refills++
		}
		c.rows[slot.Row] = cachedRow{slot.Owner, slices.Clone(read[i][:lengths[i]])}
	}
	return c.Mock.Step(ctx, read, lengths, slots, temperatures, seeds)
}

// recycle runs one sequence in a cache row another sequence has just given up,
// arranged so that the newcomer's prompt is exactly as long as what the old one
// left behind, and returns what it said there and what it says on its own.
//
// Both runs are at a batch of two, with a neighbour that outlives them, because
// a worker only caches above a batch of one.
func recycle(t *testing.T, start func() backend.Backend) (alone, recycled string) {
	t.Helper()

	const prompt, generated = "the engine ", 9
	// The last step the old sequence takes reads a window of everything but its
	// final token, so that is how many positions its row is left holding. The
	// newcomer needs all but its own last id, hence one more.
	newcomer := Request{
		Prompt:      strings.Repeat("z", len(prompt)+generated),
		MaxTokens:   12,
		Temperature: 0.7,
		Seed:        5,
	}

	serve := func(before ...Request) string {
		s, err := New(start(), Config{MaxBatch: 2, QueueDepth: 8, MaxTokensLimit: 256, CacheSlots: 2})
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		neighbour, _, err := s.Submit(ctx, Request{Prompt: "a neighbour", MaxTokens: 256, Temperature: 0.7, Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		<-neighbour // in the batch, so everything below shares its steps

		for _, req := range append(before, newcomer) {
			text, res := run(t, s, req)
			if res.Err != nil {
				t.Fatalf("the sequence failed: %v", res.Err)
			}
			if req == newcomer {
				return text
			}
		}
		panic("unreachable: the newcomer is always last")
	}

	alone = serve()
	recycled = serve(Request{Prompt: prompt, MaxTokens: generated, Temperature: 0.7, Seed: 3})
	return alone, recycled
}

// TestARecycledSlotDoesNotAnswerForItsLastSequence is the bug a length cannot
// see.
//
// The worker used to call a row current whenever it was filled to one position
// short of the row asking. A sequence that arrives in a freshly vacated slot with
// a prompt as long as what the last one had reached passes that test, skips the
// refill, and generates from the other sequence's keys and values. Nothing
// fails: the text is fluent, and it is an answer to somebody else's prompt.
func TestARecycledSlotDoesNotAnswerForItsLastSequence(t *testing.T) {
	alone, recycled := recycle(t, func() backend.Backend {
		mock := fastMock()
		mock.Base = time.Millisecond // so the neighbour is still there at the end
		return &cachingMock{Mock: mock, rows: map[int32]cachedRow{}}
	})
	if recycled != alone {
		t.Errorf("in a recycled slot the same request said something else.\n   alone: %q\nrecycled: %q",
			alone, recycled)
	}
}

// TestARecycledSlotOnTheRealModel is the same thing against the engine, where
// the comparison that was wrong actually lives.
func TestARecycledSlotOnTheRealModel(t *testing.T) {
	exe, model := os.Getenv("BRAID_WORKER"), os.Getenv("BRAID_MODEL")
	if exe == "" || model == "" {
		t.Skip("set BRAID_WORKER and BRAID_MODEL to run this against the engine")
	}
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))

	alone, recycled := recycle(t, func() backend.Backend {
		w, err := backend.NewWorker(exe, model, backend.WorkerOptions{
			Cache: true, CacheSlots: 2, MaxBatch: 2,
		}, quiet)
		if err != nil {
			t.Fatalf("starting the worker: %v", err)
		}
		return w
	})
	if recycled != alone {
		t.Errorf("in a recycled slot the same request said something else.\n   alone: %q\nrecycled: %q",
			alone, recycled)
	}
}
