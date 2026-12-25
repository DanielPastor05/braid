// Package backend is the seam between the scheduler and whatever actually runs
// the model.
//
// The whole contract is one blocking call that advances a batch of sequences by
// exactly one token. Everything the scheduler does interesting -- merging
// independent requests into a shared batch, admitting and evicting sequences
// between steps, backpressure, cancellation -- sits on top of this and needs no
// GPU to be exercised. That is deliberate: the batching logic is the part worth
// getting right, and it is testable to the last branch against Mock.
package backend

import "context"

// Slot is the row of the worker's key/value cache a sequence holds, and whose
// history is supposed to be in it.
//
// The row alone is not enough. A row is handed to another sequence the moment
// its last one ends, and the only other thing the worker could compare is how
// many positions are filled -- which a new sequence can match by accident, just
// by arriving with a prompt as long as what the old one had reached. It would
// then go on from somebody else's keys, and answer fluently.
type Slot struct {
	// Row is the cache row, or -1 for a sequence that has none and is
	// recomputed.
	Row int32

	// Owner identifies the sequence. The caller gives every sequence its own and
	// never reuses one; zero is nobody, and a row owned by nobody is refilled.
	Owner uint64
}

// NoSlot is what a sequence without a cache row carries.
var NoSlot = Slot{Row: -1}

// checkBatch is what every implementation asks of a batch before doing anything
// with it. A failure here is the caller's mistake and says nothing about the
// backend.
func checkBatch(seqLen int, windows [][]int32, lengths []int32, slots []Slot,
	temperatures []float32, seeds []uint64) error {
	n := len(windows)
	if n == 0 {
		return errNoSequences
	}
	if len(temperatures) != n || len(seeds) != n || len(lengths) != n || (slots != nil && len(slots) != n) {
		return errRagged
	}
	for i, window := range windows {
		if len(window) != seqLen {
			return errWindowWidth
		}
		if lengths[i] < 1 || int(lengths[i]) > seqLen {
			return errWindowLength
		}
	}
	return nil
}

// Backend advances sequences by one token each.
//
// Implementations are not required to be safe for concurrent use. The scheduler
// owns a backend and calls it from a single goroutine.
type Backend interface {
	// Step takes one window of token ids per sequence and returns the next
	// token id for each, in the same order. Every window is exactly SeqLen
	// ids long, padded with id 0 on the right when the sequence is shorter.
	//
	// lengths says how many ids of each window are real. The rest is padding on
	// the right, which the causal mask makes unreachable from the position being
	// sampled -- and which is why the caller has to say where that position is
	// rather than the backend assuming the last one.
	//
	// slots names each row's place in the cache. A nil slice means no row has
	// one, and so does a Row of -1; either way that row is recomputed from its
	// window, which is why the windows are always sent whole.
	//
	// The context bounds how long the caller will wait. It matters because the
	// interesting failure is not a backend that dies -- a dead process closes
	// its pipe and the read fails at once -- but one that is alive and silent:
	// a GPU hang, a driver reset that leaves the process up. Without a deadline
	// that stops the scheduler for good, with every request behind it, while
	// the health check goes on saying the server is fine.
	//
	// A batch of n sequences must produce the same n results as n batches of
	// one -- the sequences share a tensor, not a computation. The scheduler's
	// tests hold implementations to that.
	Step(ctx context.Context, windows [][]int32, lengths []int32, slots []Slot,
		temperatures []float32, seeds []uint64) ([]int32, error)

	// SeqLen is the fixed context width the model was built with. The engine's
	// character model uses 1024.
	SeqLen() int

	// VocabSize is the number of distinct token ids.
	VocabSize() int

	// Encode turns text into token ids, dropping anything outside the vocabulary.
	Encode(text string) []int32

	// Decode turns token ids back into text.
	Decode(ids []int32) string

	// Close releases whatever the implementation is holding.
	Close() error
}
