package backend

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// Pool is a Backend over one or more worker processes, any of which may die.
//
// It needs no cooperation from the scheduler, and that is not luck. A sequence's
// history lives in the scheduler and every step sends the whole window, so
// nothing a worker holds is the only copy of anything. What it does hold is a
// cache, and a cache is allowed to be lost: a step that fails on one worker is
// asked of another with the same bytes, that one refills the rows it has never
// seen, and the caller cannot tell the difference except by the clock.
//
// One worker is in use at a time and the rest are standing by. More than one is
// redundancy and not capacity, because the scheduler advances its batch one step
// at a time; and taking turns, which this used to do, gave every sequence a
// worker that had last seen it several steps ago, so with a cache in the worker
// every step rebuilt every row.
//
// Every worker is supervised, including when there is only one. A death is
// noticed when the process goes rather than when a step trips over it, and the
// replacement is started at once -- or after a wait, if the last one did not live
// long enough to suggest the next will.
type Pool struct {
	exePath string
	prefix  string
	opts    WorkerOptions
	log     *slog.Logger

	alphabet []byte
	index    [256]int32
	seqLen   int

	// Cancelled by Close. Everything that waits -- for a model to load, for a
	// backoff to pass -- waits on this too.
	ctx    context.Context
	cancel context.CancelFunc
	// Everything the pool has running in the background, so that Close returns
	// with nothing left behind.
	background sync.WaitGroup

	mu      sync.Mutex
	members []member
	active  int           // the member in use
	joined  chan struct{} // closed, and replaced, when a worker joins
	retired Timings       // what the replaced workers did before they went
	closed  bool

	failovers atomic.Int64
	restarts  atomic.Int64
	deaths    atomic.Int64
}

// member is one place in the pool and whoever holds it.
type member struct {
	worker *Worker // nil between a death and the replacement
	since  time.Time
	flaps  int // deaths in a row that came soon after joining
}

const (
	// stepAttempts is how many workers one step may use up. One death may be the
	// worker's fault; two in a row over the same bytes are the batch's, and
	// carrying on would take down every worker there is and every other request
	// with them.
	stepAttempts = 2

	// stableAfter is how long a worker has to last for its death to be treated as
	// news rather than as the same fault again.
	stableAfter = 10 * time.Second
)

// restartDelay is how long to leave a member empty after that many deaths, or
// failures to start, in quick succession.
func restartDelay(flaps int) time.Duration {
	const first, longest = 100 * time.Millisecond, 5 * time.Second
	if flaps == 0 {
		return 0
	}
	delay := first
	for range flaps - 1 {
		if delay *= 2; delay >= longest {
			return longest
		}
	}
	return delay
}

// NewPool starts n workers and returns when they are ready to serve. It fails if
// none of them start; a pool that comes up short but not empty logs the shortfall
// and serves on what it has, because a server that refuses to start over one bad
// worker is less available than the thing it was protecting against.
//
// One after another rather than all at once: putting the cache on the card needs
// twice its size for a moment, and three of those moments together do not fit
// where three of the caches do.
func NewPool(exePath, prefix string, n int, opts WorkerOptions, log *slog.Logger) (*Pool, error) {
	if n < 1 {
		return nil, fmt.Errorf("backend: a pool needs at least one worker, got %d", n)
	}

	alphabet, err := os.ReadFile(prefix + ".vocab")
	if err != nil {
		return nil, fmt.Errorf("reading the alphabet: %w", err)
	}
	if len(alphabet) == 0 {
		return nil, fmt.Errorf("the alphabet in %s.vocab is empty", prefix)
	}

	p := &Pool{
		exePath:  exePath,
		prefix:   prefix,
		opts:     opts,
		log:      log,
		alphabet: alphabet,
		seqLen:   workerSeqLen,
		members:  make([]member, n),
		joined:   make(chan struct{}),
	}
	p.ctx, p.cancel = context.WithCancel(context.Background())
	for i := range p.index {
		p.index[i] = -1
	}
	for id, symbol := range alphabet {
		p.index[symbol] = int32(id)
	}

	var started int
	var first error
	for i := range p.members {
		w, err := startWorker(p.ctx, exePath, prefix, opts, log)
		if err != nil {
			log.Error("a worker would not start", "member", i, "error", err)
			if first == nil {
				first = err
			}
			continue
		}
		p.join(i, w, 0)
		started++
	}
	if started == 0 {
		p.cancel()
		return nil, fmt.Errorf("backend: no worker in the pool would start: %w", first)
	}
	if started < n {
		log.Warn("the pool came up short", "wanted", n, "started", started)
	}
	return p, nil
}

func (p *Pool) SeqLen() int    { return p.seqLen }
func (p *Pool) VocabSize() int { return len(p.alphabet) }

func (p *Pool) Encode(text string) []int32 {
	ids := make([]int32, 0, len(text))
	for _, b := range []byte(text) {
		if id := p.index[b]; id >= 0 {
			ids = append(ids, id)
		}
	}
	return ids
}

func (p *Pool) Decode(ids []int32) string {
	out := make([]byte, 0, len(ids))
	for _, id := range ids {
		if id >= 0 && int(id) < len(p.alphabet) {
			out = append(out, p.alphabet[id])
		}
	}
	return string(out)
}

// Step asks the active worker, and if that one breaks, one more.
//
// Each worker enforces its own step timeout, so a hung one costs that timeout and
// then becomes a death like any other: killed, failed over, restarted. With
// nobody standing by it waits for the replacement, because failing instead would
// turn the second it takes to load a model into an error for every request in
// flight and every request in the queue.
//
// What does not cost a worker is a batch the worker declined. See ErrRefused.
func (p *Pool) Step(ctx context.Context, windows [][]int32, lengths []int32, slots []Slot,
	temperatures []float32, seeds []uint64) ([]int32, error) {
	var first error
	for range stepAttempts {
		w, at, err := p.pick(ctx)
		if err != nil {
			if first != nil {
				return nil, fmt.Errorf("%w, after losing a worker to this step: %w", err, first)
			}
			return nil, err
		}

		out, err := w.Step(ctx, windows, lengths, slots, temperatures, seeds)
		var death *brokenError
		if !errors.As(err, &death) {
			return out, err // served, or declined by a worker that is none the worse
		}

		// The batch that failed is unchanged and goes to the next worker as it
		// stands, lengths and all. Nothing about it was consumed by the attempt,
		// which is the property that makes failover a retry.
		p.retire(at, w, err)
		if first == nil {
			first = err
		}
		if ctx.Err() != nil {
			return nil, first // the caller has gone, and the worker went with it
		}
	}
	return nil, fmt.Errorf("backend: gave up on a step after it cost %d workers, the first with: %w",
		stepAttempts, first)
}

// pick returns the active worker and its place, moving on to the next live one if
// there is a gap and waiting for a replacement if there is nobody at all.
func (p *Pool) pick(ctx context.Context) (*Worker, int, error) {
	limit := p.opts.StepTimeout
	if limit <= 0 {
		limit = defaultStepTimeout
	}
	patience := time.NewTimer(limit)
	defer patience.Stop()

	for {
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return nil, -1, errClosed
		}
		for i := range p.members {
			at := (p.active + i) % len(p.members)
			if w := p.members[at].worker; w != nil {
				p.active = at
				p.mu.Unlock()
				return w, at, nil
			}
		}
		joined := p.joined
		p.mu.Unlock()

		select {
		case <-joined:
		case <-patience.C:
			return nil, -1, errNoWorker
		case <-ctx.Done():
			return nil, -1, ctx.Err()
		}
	}
}

// join puts a worker in its place and starts watching it. It reports false if the
// pool closed in the meantime, and then the worker is the caller's to stop.
func (p *Pool) join(at int, w *Worker, flaps int) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return false
	}
	p.members[at] = member{worker: w, since: time.Now(), flaps: flaps}
	close(p.joined)
	p.joined = make(chan struct{})

	p.background.Go(func() {
		<-w.Exited()
		p.retire(at, w, errors.New("the process exited"))
	})
	return true
}

// retire empties a member and starts filling it again, without waiting. The step
// that discovered the death is already on its way to another worker, and starting
// a process is time it should not be holding.
//
// Both the step and the watcher call this for the same death, and whichever is
// second finds the place already empty or already somebody else's.
func (p *Pool) retire(at int, w *Worker, cause error) {
	p.mu.Lock()
	m := &p.members[at]
	if p.closed || m.worker != w {
		p.mu.Unlock()
		return
	}
	flaps := 0
	if time.Since(m.since) < stableAfter {
		flaps = m.flaps + 1
	}
	m.worker = nil
	if at == p.active {
		p.failovers.Add(1)
	}
	// Its counters go into the pool's running total before the object does, so a
	// restart does not silently reset the timing history.
	p.retired.add(w.Timings())
	p.background.Go(func() {
		// Closed before it is replaced: the replacement wants the memory.
		_ = w.Close()
		p.refill(at, flaps)
	})
	p.mu.Unlock()

	p.deaths.Add(1)
	p.log.Warn("a worker died and was taken out of the pool", "member", at, "error", cause)
}

// refill keeps trying to put a worker back, waiting longer after every one that
// did not start or did not last, so that a broken binary or a bad checkpoint does
// not become a spawn loop.
func (p *Pool) refill(at, flaps int) {
	for {
		select {
		case <-time.After(restartDelay(flaps)):
		case <-p.ctx.Done():
			return
		}

		w, err := startWorker(p.ctx, p.exePath, p.prefix, p.opts, p.log)
		if err != nil {
			if p.ctx.Err() != nil {
				return
			}
			flaps++
			p.log.Error("could not restart a worker", "member", at, "error", err,
				"next_attempt_in", restartDelay(flaps))
			continue
		}
		p.restarts.Add(1)
		if !p.join(at, w, flaps) {
			_ = w.Close()
			return
		}
		p.log.Info("a worker rejoined the pool", "member", at)
		return
	}
}

// Ready reports whether a step asked now would find a worker to run on.
func (p *Pool) Ready() bool { return p.PoolStats().Live > 0 }

// PoolStats is what the pool did, as opposed to what the model did.
type PoolStats struct {
	Workers int `json:"workers"`
	Live    int `json:"live"`

	// Deaths counts every worker lost, and Failovers only those that were the one
	// in use: the difference is the ones that died standing by.
	Deaths    int64 `json:"deaths"`
	Restarts  int64 `json:"restarts"`
	Failovers int64 `json:"failovers"`
}

func (p *Pool) PoolStats() PoolStats {
	return PoolStats{
		Workers:   len(p.members), // fixed at the start
		Live:      len(p.live()),
		Deaths:    p.deaths.Load(),
		Restarts:  p.restarts.Load(),
		Failovers: p.failovers.Load(),
	}
}

func (p *Pool) live() []*Worker {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]*Worker, 0, len(p.members))
	for _, m := range p.members {
		if m.worker != nil {
			out = append(out, m.worker)
		}
	}
	return out
}

// Timings sums the live workers and everything the replaced ones did.
func (p *Pool) Timings() Timings {
	p.mu.Lock()
	defer p.mu.Unlock()

	total := p.retired
	for _, m := range p.members {
		if m.worker != nil {
			total.add(m.worker.Timings())
		}
	}
	return total.averaged()
}

// Pids reports the live workers' process ids, so that something outside can go
// and kill one. That is what the chaos test does, and it is the only honest way
// to test a death: signalling a worker to stop politely would exercise the
// shutdown path, which is not the path in question.
func (p *Pool) Pids() []int {
	out := make([]int, 0, len(p.members))
	for _, w := range p.live() {
		if pid := w.Pid(); pid > 0 {
			out = append(out, pid)
		}
	}
	return out
}

// Close stops every worker and everything that was going to put more back, and
// returns when all of it has.
func (p *Pool) Close() error {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
	p.cancel()

	var first error
	for _, w := range p.live() {
		if err := w.Close(); err != nil && first == nil {
			first = err
		}
	}
	p.background.Wait()
	return first
}
