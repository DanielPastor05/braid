package sched

import (
	"context"
	"time"

	"github.com/DanielPastor05/braid/internal/backend"
)

// loop is the whole scheduler. It runs in one goroutine, owns every sequence in
// flight, and is the only thing that touches the backend.
func (s *Scheduler) loop() {
	defer close(s.stopped)

	active := make([]*sequence, 0, s.cfg.MaxBatch)
	// The queue. Whoever came first is at the front.
	waiting := make([]*sequence, 0, s.cfg.QueueDepth)

	// Cancelled when the scheduler is closed, so a shutdown does not wait on a
	// backend that may never answer. The per-step deadline is the backend's
	// own: it knows what its steps cost and this loop does not.
	stepCtx, cancelSteps := context.WithCancel(context.Background())
	defer cancelSteps()
	go func() {
		<-s.stop
		cancelSteps()
	}()

	// One backing array for the batch, reused across steps. The rows handed to
	// the backend are windows into it, so a step of n sequences allocates
	// nothing beyond the slice headers.
	flat := make([]int32, s.cfg.MaxBatch*s.seqLen)
	windows := make([][]int32, 0, s.cfg.MaxBatch)
	lengths := make([]int32, 0, s.cfg.MaxBatch)
	slots := make([]backend.Slot, 0, s.cfg.MaxBatch)
	temps := make([]float32, 0, s.cfg.MaxBatch)
	seeds := make([]uint64, 0, s.cfg.MaxBatch)

	for {
		waiting = s.collect(waiting)
		active, waiting = s.admit(active, waiting)

		if len(active) == 0 {
			// Nothing to do, and so nothing waiting either: wait for work rather
			// than spinning on an empty batch. This is the only place the loop
			// blocks.
			select {
			case seq := <-s.incoming:
				waiting = append(waiting, seq)
			case <-s.stop:
				return
			}
			continue
		}

		select {
		case <-s.stop:
			s.failAll(active, ErrClosed)
			s.stats.waiting.Add(-int64(len(waiting)))
			s.failAll(waiting, ErrClosed)
			return
		default:
		}

		windows = windows[:0]
		lengths = lengths[:0]
		slots = slots[:0]
		temps = temps[:0]
		seeds = seeds[:0]
		for i, seq := range active {
			w := flat[i*s.seqLen : (i+1)*s.seqLen]
			lengths = append(lengths, int32(seq.window(w)))
			windows = append(windows, w)
			slots = append(slots, seq.slot)
			temps = append(temps, seq.req.Temperature)
			// The seed advances with the sequence, so a sequence is
			// reproducible on its own and two sequences sharing a seed do not
			// walk in lockstep once they diverge.
			seeds = append(seeds, seq.req.Seed+uint64(seq.generated))
		}

		startedStep := time.Now()
		ids, err := s.backend.Step(stepCtx, windows, lengths, slots, temps, seeds)
		s.stats.stepNanos.Add(int64(time.Since(startedStep)))
		if err != nil {
			s.stats.stepErrors.Add(1)
			s.failAll(active, err)
			active = active[:0]
			continue
		}

		s.stats.steps.Add(1)
		s.stats.advanced.Add(int64(len(active)))

		// What this step cost in positions, and whether a position-keyed cache
		// could have served it. Counted here rather than in the worker because
		// the scheduler already knows both, and asking the worker would mean a
		// protocol field for a measurement.
		width, aligned := int32(0), true
		for _, length := range lengths {
			if length > width {
				width = length
			}
			if length != lengths[0] {
				aligned = false
			}
		}
		s.stats.widthSum.Add(int64(width))
		if aligned {
			s.stats.alignedSteps.Add(1)
		}

		now := time.Now()
		kept := active[:0]
		for i, seq := range active {
			if done := s.deliver(seq, ids[i], now); !done {
				kept = append(kept, seq)
			}
		}
		active = kept
	}
}

// deliver appends one token to a sequence and reports whether it is finished.
func (s *Scheduler) deliver(seq *sequence, id int32, now time.Time) bool {
	if err := seq.ctx.Err(); err != nil {
		s.finish(seq, err)
		return true
	}

	seq.history = append(seq.history, id)
	seq.generated++
	if seq.generated == 1 {
		seq.first = now
		s.waits.FirstToken.observe(now.Sub(seq.submitted))
	} else {
		s.waits.BetweenTokens.observe(now.Sub(seq.last))
	}
	seq.last = now

	// This send cannot block: the channel was made with room for MaxTokens
	// tokens and this is the generated-th of at most MaxTokens. The loop
	// therefore never waits on a caller, which is the whole point of sizing the
	// buffer that way rather than policing whoever reads slowly.
	seq.out <- Token{ID: id, Text: s.backend.Decode([]int32{id})}

	s.stats.tokens.Add(1)
	if seq.generated >= seq.req.MaxTokens {
		s.finish(seq, nil)
		return true
	}
	return false
}

// collect takes in whatever has arrived since the last pass, without blocking. The
// loop must never stall on an empty channel while it has sequences to advance.
func (s *Scheduler) collect(waiting []*sequence) []*sequence {
	for {
		select {
		case seq := <-s.incoming:
			waiting = append(waiting, seq)
		default:
			return waiting
		}
	}
}

// admit starts as many of the waiting requests as the batch has room for, in the
// order they came, and answers the ones that should not start at all. It returns
// the batch and what is left of the queue.
//
// All of the queue is looked at and not only its front. A caller who set a
// deadline or hung up is answered at the next step and gives the place back,
// rather than when everybody ahead has had their turn.
func (s *Scheduler) admit(active, waiting []*sequence) (batch, queue []*sequence) {
	if len(waiting) == 0 {
		return active, waiting
	}
	now := time.Now()
	left := waiting[:0]
	for _, seq := range waiting {
		if err := s.overdue(seq, now); err != nil {
			s.stats.waiting.Add(-1)
			s.waits.Queue.observe(now.Sub(seq.submitted))
			s.finish(seq, err)
			continue
		}
		if len(active) == s.cfg.MaxBatch {
			left = append(left, seq)
			continue
		}
		s.stats.waiting.Add(-1)
		s.begin(seq, now)
		active = append(active, seq)
	}
	// So that the list does not keep alive what has left it.
	clear(waiting[len(left):])
	return active, left
}

// overdue is why a request that has not started should not, if there is a reason.
// It is asked before any GPU time is spent and not after.
func (s *Scheduler) overdue(seq *sequence, now time.Time) error {
	if err := seq.ctx.Err(); err != nil {
		return err
	}
	if seq.req.MaxWait > 0 && now.Sub(seq.submitted) > seq.req.MaxWait {
		s.stats.expired.Add(1)
		return ErrDeadlineExceeded
	}
	return nil
}

// begin gives a request its place in the batch.
func (s *Scheduler) begin(seq *sequence, now time.Time) {
	seq.admitted = now
	s.stats.running.Add(1)
	s.waits.Queue.observe(now.Sub(seq.submitted))
	seq.slot = s.takeSlot()
	if seq.slot.Row < 0 {
		s.stats.uncached.Add(1)
	} else {
		s.stats.cached.Add(1)
	}
}

func (s *Scheduler) failAll(seqs []*sequence, err error) {
	for _, seq := range seqs {
		s.finish(seq, err)
	}
}

// finish closes a sequence's stream and reports it exactly once.
func (s *Scheduler) finish(seq *sequence, err error) {
	s.releaseSlot(seq)
	close(seq.out)

	end := time.Now()
	res := Result{Err: err, Generated: seq.generated, Total: end.Sub(seq.submitted)}
	if !seq.admitted.IsZero() {
		res.Queued = seq.admitted.Sub(seq.submitted)
		s.stats.running.Add(-1)
	}
	if !seq.first.IsZero() {
		res.FirstTok = seq.first.Sub(seq.submitted)
	}

	if err != nil {
		s.stats.failed.Add(1)
	} else {
		s.stats.completed.Add(1)
		s.waits.Request.observe(res.Total)
	}
	s.latency.record(res)
	seq.done <- res
	close(seq.done)
}

// Cache slots.
//
// A slot is a row of the worker's key/value cache, and there are MaxBatch of
// them because that is the most sequences that can share a step. A sequence
// takes one when it is admitted and gives it back when it ends, so one sequence
// at a time holds any row -- but the row is not emptied in between. What tells
// the worker "this cache is current" from "refill it" is the owner that goes
// with the row and the length it has reached, together. The length alone was the
// test once, and a sequence whose prompt happened to be as long as what the last
// one had written generated from the last one's keys.
//
// Handing them out in reverse order is not a preference, it is what makes the
// free list a stack: pop from the end, push to the end. Which slot a sequence
// gets does not matter, only that no two hold the same one at once.
//
// NoSlot means the worker recomputes that row. It happens when -kv-budget-mb
// buys fewer slots than the batch has rows, and it is a slower answer rather than
// a wrong one.
func (s *Scheduler) takeSlot() backend.Slot {
	if len(s.freeSlots) == 0 {
		return backend.NoSlot
	}
	row := s.freeSlots[len(s.freeSlots)-1]
	s.freeSlots = s.freeSlots[:len(s.freeSlots)-1]
	s.stats.freeSlots.Store(int64(len(s.freeSlots)))
	s.lastOwner++
	return backend.Slot{Row: row, Owner: s.lastOwner}
}

func (s *Scheduler) releaseSlot(seq *sequence) {
	if seq.slot.Row < 0 {
		return
	}
	s.freeSlots = append(s.freeSlots, seq.slot.Row)
	s.stats.freeSlots.Store(int64(len(s.freeSlots)))
	// Cleared so that a double release -- which would hand the same slot to two
	// sequences and quietly give one of them the other's history -- is a bug
	// that cannot happen rather than one that is unlikely.
	seq.slot = backend.NoSlot
}
