package backend

import (
	"errors"
	"fmt"
)

var (
	// ErrRefused is a worker that read a whole frame and would not serve it: a
	// slot it does not have, a length outside the window. The worker is fine and
	// the batch is not, so nobody should be retired over it and nobody else
	// should be asked.
	ErrRefused = errors.New("backend: the worker refused the step")

	// errNoWorker is a pool with nobody left to ask and no replacement in time.
	errNoWorker = errors.New("backend: the pool has no live worker")

	errNoSequences = errors.New("backend: a step with no sequences in it")
	errClosed      = errors.New("backend: closed")

	// errRagged is returned when the per-sequence slices handed to Step
	// disagree in length, which means the scheduler built the batch wrong.
	errRagged = errors.New("backend: the per-sequence slices differ in length")

	// errWindowWidth is returned when a window is not exactly SeqLen ids. The
	// model has a fixed context and cannot be handed a short row.
	errWindowWidth = errors.New("backend: window is not SeqLen ids wide")

	// errWindowLength is returned when a row claims more real ids than its
	// window holds, or none at all. Both would sample a position that is not
	// the end of the sequence, which reads as a working server producing
	// nonsense rather than as a failure.
	errWindowLength = errors.New("backend: window length is outside 1..SeqLen")
)

// brokenError wraps what went wrong when it leaves the worker unusable: it died,
// it hung and was killed, or it said something that is not the protocol, after
// which nothing it sends can be trusted to be the answer to the question asked.
//
// Everything Step returns without this wrapper is about the batch and not the
// worker, and the pool tells the two apart by it.
type brokenError struct{ err error }

func (e *brokenError) Error() string { return e.err.Error() }
func (e *brokenError) Unwrap() error { return e.err }

func broken(format string, args ...any) error {
	return &brokenError{fmt.Errorf(format, args...)}
}
