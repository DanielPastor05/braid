package backend

import (
	"context"
	"errors"
	"math"
	"os"
	"strings"
	"testing"
)

// The tests in this file are about the real worker's cache, and a CPU is enough
// for all of them. CI runs them against an untrained checkpoint: what they compare
// is one way of computing the model with another, and the weights only have to be
// the same on both sides.

func realWorker(t *testing.T, opts WorkerOptions) *Worker {
	t.Helper()
	exe, model := os.Getenv("BRAID_WORKER"), os.Getenv("BRAID_MODEL")
	if exe == "" || model == "" {
		t.Skip("set BRAID_WORKER and BRAID_MODEL to run this against the engine")
	}
	w, err := NewWorker(exe, model, opts, quiet())
	if err != nil {
		t.Fatalf("starting the worker: %v", err)
	}
	t.Cleanup(func() { _ = w.Close() })
	return w
}

// row is one sequence in a step: what it has said, and where its cache is.
type row struct {
	ids  []int32
	slot Slot
}

// logitsOf runs one step and returns each row's logits, and how many rows the
// worker had to refill.
func logitsOf(t *testing.T, w *Worker, rows ...row) ([][]float32, int64) {
	t.Helper()
	n := len(rows)
	windows, lengths := make([][]int32, n), make([]int32, n)
	slots, temps, seeds := make([]Slot, n), make([]float32, n), make([]uint64, n)
	for i, r := range rows {
		windows[i], lengths[i] = oneWindow(r.ids...), int32(len(r.ids))
		slots[i], temps[i], seeds[i] = r.slot, 1, uint64(i)
	}
	before := w.Timings().Refills
	if _, err := w.Step(context.Background(), windows, lengths, slots, temps, seeds); err != nil {
		t.Fatalf("a step of %d rows: %v", n, err)
	}
	vocab := w.VocabSize()
	out := make([][]float32, n)
	for i := range out {
		out[i] = append([]float32(nil), w.LastLogits()[i*vocab:(i+1)*vocab]...)
	}
	return out, w.Timings().Refills - before
}

// cacheTolerance is how far a cached logit may sit from a recomputed one, relative
// to its size. The two run different shapes of the same products, so the last few
// bits differ; a wrong key or a wrong position is out by whole units.
const cacheTolerance = 1e-3

func sameLogits(t *testing.T, what string, got, want []float32) {
	t.Helper()
	var worst float64
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		worst = max(worst, diff/max(1, math.Abs(float64(want[i]))))
	}
	if worst > cacheTolerance {
		t.Errorf("%s: logits differ by %.2e relative, above %.0e", what, worst, cacheTolerance)
	}
}

func ramp(from, n int32) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = (from + int32(i)*7) % 90
	}
	return out
}

// TestTheCacheAgreesWithRecomputing walks a batch through everything continuous
// batching does to a cache -- rows at different lengths, one that arrives late,
// one that takes over a row at exactly the length the last sequence left it --
// and holds every step to what the same rows give with no cache at all.
func TestTheCacheAgreesWithRecomputing(t *testing.T) {
	w := realWorker(t, WorkerOptions{Cache: true, CacheSlots: 3, MaxBatch: 3, EmitLogits: true})

	check := func(what string, wantRefills int64, rows ...row) {
		t.Helper()
		cached, refills := logitsOf(t, w, rows...)
		if refills != wantRefills {
			t.Errorf("%s: %d rows were refilled, want %d", what, refills, wantRefills)
		}
		for i := range rows {
			rows[i].slot = NoSlot
		}
		plain, _ := logitsOf(t, w, rows...)
		for i := range rows {
			sameLogits(t, what, cached[i], plain[i])
		}
	}

	a, b := ramp(1, 11), ramp(40, 5)
	check("two arrivals", 2, row{a, Slot{0, 1}}, row{b, Slot{1, 2}})

	a, b = append(a, 3), append(b, 4)
	check("one step on", 0, row{a, Slot{0, 1}}, row{b, Slot{1, 2}})

	a, b = append(a, 5), append(b, 6)
	c := ramp(70, 20)
	check("a third arrives", 1, row{a, Slot{0, 1}}, row{b, Slot{1, 2}}, row{c, Slot{2, 3}})

	// Sequence 1 has ended with its slot written to len(a) positions. The next
	// one there needs len(d)-1 of them, and they are the same number.
	b, c = append(b, 7), append(c, 8)
	d := ramp(25, int32(len(a))+1)
	check("a slot changes hands", 1, row{d, Slot{0, 4}}, row{b, Slot{1, 2}}, row{c, Slot{2, 3}})
}

// TestTheCacheAgreesAtTheEndOfTheContext: past the last position the window
// slides, so every id in it moves down one and nothing cached is where it was.
func TestTheCacheAgreesAtTheEndOfTheContext(t *testing.T) {
	w := realWorker(t, WorkerOptions{Cache: true, CacheSlots: 2, MaxBatch: 2, EmitLogits: true})

	long, short := ramp(2, SeqLen), ramp(50, 4)
	logitsOf(t, w, row{long, Slot{0, 1}}, row{short, Slot{1, 2}})

	long, short = append(long[1:], 9), append(short, 9)
	cached, _ := logitsOf(t, w, row{long, Slot{0, 1}}, row{short, Slot{1, 2}})
	plain, _ := logitsOf(t, w, row{long, NoSlot}, row{short, NoSlot})
	sameLogits(t, "the row that slid", cached[0], plain[0])
	sameLogits(t, "its neighbour", cached[1], plain[1])
}

// TestARowWithoutASlotDoesNotCostTheOthersTheirs: a memory budget smaller than the
// batch is meant to slow down the sequences that miss out. It used to turn the
// cache off for every row of any step one of them was in, which under load is
// every step.
func TestARowWithoutASlotDoesNotCostTheOthersTheirs(t *testing.T) {
	w := realWorker(t, WorkerOptions{Cache: true, CacheSlots: 2, MaxBatch: 3, EmitLogits: true})

	a, b, c := ramp(1, 9), ramp(30, 14), ramp(60, 6)
	mixed, refills := logitsOf(t, w, row{a, Slot{0, 1}}, row{c, NoSlot}, row{b, Slot{1, 2}})
	if refills != 2 {
		t.Errorf("%d rows were put in the cache beside one that has no slot, want 2", refills)
	}
	plain, _ := logitsOf(t, w, row{a, NoSlot}, row{c, NoSlot}, row{b, NoSlot})
	for i := range plain {
		sameLogits(t, "a mixed step", mixed[i], plain[i])
	}

	a, b, c = append(a, 2), append(b, 2), append(c, 2)
	if _, refills = logitsOf(t, w, row{a, Slot{0, 1}}, row{c, NoSlot}, row{b, Slot{1, 2}}); refills != 0 {
		t.Errorf("%d rows were rebuilt a step later, want none", refills)
	}
}

// TestALongSequenceAloneUsesTheCache: with nobody to share a step with, a short row
// is quicker to recompute than to look up, and a long one is not. The rule used to be
// that a row alone was always recomputed, and one caller asking for nine hundred
// tokens got them at a third of the speed that each of four callers did.
func TestALongSequenceAloneUsesTheCache(t *testing.T) {
	w := realWorker(t, WorkerOptions{Cache: true, CacheSlots: 2, MaxBatch: 2, EmitLogits: true})

	step := func(what string, ids []int32, owner uint64, wantRefills int64) {
		t.Helper()
		got, refills := logitsOf(t, w, row{ids, Slot{0, owner}})
		if refills != wantRefills {
			t.Errorf("%s: %d rows were put in the cache, want %d", what, refills, wantRefills)
		}
		plain, _ := logitsOf(t, w, row{ids, NoSlot})
		sameLogits(t, what, got[0], plain[0])
	}

	short := ramp(1, 10)
	step("a short row", short, 1, 0)

	long := ramp(3, 200)
	step("a long one arriving", long, 2, 1)
	step("and one step on", append(long, 4), 2, 0)

	// The window slides from here, and a cache would have to be rebuilt every step.
	step("one that fills the context", ramp(5, SeqLen), 3, 0)
}

// TestTheWorkerOutlivesARefusal: a frame that arrived whole leaves the two sides
// in step, so there is no reason for the process to go -- and every reason not
// to, since the next worker would be asked the same thing and would go too.
func TestTheWorkerOutlivesARefusal(t *testing.T) {
	w := realWorker(t, WorkerOptions{Cache: true, CacheSlots: 2, MaxBatch: 4, EmitLogits: true})

	cases := []struct {
		name string
		says string
		rows []row
	}{
		{"a slot it does not have", "slot 7", []row{{ramp(1, 3), Slot{0, 1}}, {ramp(2, 3), Slot{7, 2}}}},
		{"one slot for two rows", "slot 1", []row{{ramp(1, 3), Slot{1, 1}}, {ramp(2, 3), Slot{1, 2}}}},
		{"an id outside the alphabet", "id 9999", []row{{[]int32{1, 9999}, NoSlot}, {ramp(2, 3), NoSlot}}},
	}
	for _, c := range cases {
		windows := [][]int32{oneWindow(c.rows[0].ids...), oneWindow(c.rows[1].ids...)}
		lengths := []int32{int32(len(c.rows[0].ids)), int32(len(c.rows[1].ids))}
		_, err := w.Step(context.Background(), windows, lengths,
			[]Slot{c.rows[0].slot, c.rows[1].slot}, []float32{1, 1}, []uint64{1, 2})
		if !errors.Is(err, ErrRefused) {
			t.Fatalf("%s came back as: %v", c.name, err)
		}
		if !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: the refusal does not name %q: %v", c.name, c.says, err)
		}
	}
	logitsOf(t, w, row{ramp(1, 3), Slot{0, 1}}, row{ramp(2, 3), Slot{1, 2}})
}
