package backend

import (
	"context"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"
)

// What the divergence and the drift tests share: one sequence's next token, taken
// by itself and then as a row of a batch. The two differ only in what they compare.
//
// Each is run both ways the server can run. With the cache off the row is
// recomputed from its window, which is what these measured for as long as they were
// the only tests -- while the server was running with the cache on. With it on, the
// row in company is one position decoded against keys an earlier step wrote, and
// the row by itself is still recomputed, so the comparison holds the default path
// to the simple one.

// invarianceModes is the server without its cache and with it.
var invarianceModes = []struct {
	name   string
	cached bool
}{{"recomputed", false}, {"cached", true}}

const largestBatch = 32

func invarianceOptions(cached, logits bool) WorkerOptions {
	opts := WorkerOptions{MinMatmulFlops: 1 << 20, MinLayerNormElements: 2048, EmitLogits: logits}
	if cached {
		opts.Cache, opts.CacheSlots, opts.MaxBatch = true, largestBatch, largestBatch
	}
	return opts
}

// trial takes the same step alone and in company.
type trial struct {
	w      *Worker
	rng    *rand.Rand
	cached bool
	// longest is the longest row it draws. The full context by default;
	// BRAID_TRIAL_LENGTH makes it shorter, for a machine without a card, where a
	// batch of thirty-two at the full context takes most of a minute.
	longest int
	owner   uint64
}

type outcome struct {
	id     int32
	logits []float32 // nil unless the worker was asked for them
}

func newTrial(t *testing.T, cached, logits bool) *trial {
	t.Helper()
	tr := &trial{cached: cached, w: realWorker(t, invarianceOptions(cached, logits))}
	tr.longest = countFromEnv(t, "BRAID_TRIAL_LENGTH", tr.w.SeqLen())
	return tr
}

func countFromEnv(t *testing.T, name string, otherwise int) int {
	t.Helper()
	raw := os.Getenv(name)
	if raw == "" {
		return otherwise
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 1 {
		t.Fatalf("%s=%q is not a positive number", name, raw)
	}
	return n
}

// reseed starts a batch size. One generator per size, seeded from it, so a rerun of
// the same size draws the same windows and the numbers are comparable.
func (tr *trial) reseed(n int, salt uint64) { tr.rng = rand.New(rand.NewPCG(uint64(n), salt)) }

// row is random ids, right-padded past its length the way the scheduler pads. The
// length is drawn too: rows of different lengths in one batch sample at different
// positions, which is the arrangement that did not exist before the padding moved.
func (tr *trial) row() ([]int32, int32) {
	length := 1 + tr.rng.IntN(tr.longest)
	window := make([]int32, tr.w.SeqLen())
	for i := range length {
		window[i] = int32(tr.rng.IntN(tr.w.VocabSize()))
	}
	return window, int32(length)
}

func (tr *trial) step(t *testing.T, windows [][]int32, lengths []int32, slots []Slot,
	temps []float32, seeds []uint64) []int32 {
	t.Helper()
	ids, err := tr.w.Step(context.Background(), windows, lengths, slots, temps, seeds)
	if err != nil {
		t.Fatalf("a batch of %d: %v", len(windows), err)
	}
	return ids
}

// take draws a row and runs its next step twice. The second time it is at a
// position that moves, among neighbours that are different every time: a fixed
// position or fixed filler would test one arrangement of the batch rather than the
// batch.
func (tr *trial) take(t *testing.T, n int) (alone, together outcome) {
	t.Helper()
	draw := func() (float32, uint64) { return float32(0.5 + tr.rng.Float64()), tr.rng.Uint64() }

	window, length := tr.row()
	temp, seed := draw()
	at := tr.rng.IntN(n)

	windows, lengths := make([][]int32, n), make([]int32, n)
	temps, seeds := make([]float32, n), make([]uint64, n)
	slots := make([]Slot, n)
	for i := range windows {
		slots[i] = NoSlot
		if tr.cached {
			tr.owner++
			slots[i] = Slot{Row: int32(i), Owner: tr.owner}
		}
		if i == at {
			windows[i], lengths[i], temps[i], seeds[i] = window, length, temp, seed
			continue
		}
		windows[i], lengths[i] = tr.row()
		temps[i], seeds[i] = draw()
	}

	vocab := tr.w.VocabSize()
	logits := func(row int) []float32 {
		if all := tr.w.LastLogits(); all != nil {
			return append([]float32(nil), all[row*vocab:(row+1)*vocab]...)
		}
		return nil
	}

	alone.id = tr.step(t, [][]int32{window}, []int32{length}, []Slot{NoSlot}, []float32{temp}, []uint64{seed})[0]
	alone.logits = logits(0)

	if tr.cached {
		// The step before, which is what leaves the keys the next one reads.
		before := make([]int32, n)
		for i, l := range lengths {
			before[i] = max(l-1, 1)
		}
		tr.step(t, windows, before, slots, temps, seeds)
	}
	refills := tr.w.Timings().Refills
	together.id = tr.step(t, windows, lengths, slots, temps, seeds)[at]
	together.logits = logits(at)

	// Rows of one id have no step before them, and are the only ones that may be
	// filled here. Anything else means the cache was not what answered.
	single := int64(0)
	for _, l := range lengths {
		if l == 1 {
			single++
		}
	}
	if filled := tr.w.Timings().Refills - refills; tr.cached && filled > single {
		t.Fatalf("%d rows were refilled in the step under test, and only %d had to be", filled, single)
	}
	return alone, together
}
