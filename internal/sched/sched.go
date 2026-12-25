// Package sched merges independent requests into shared batches.
//
// The engine behind this server generates one token per sequence per forward pass.
// Serving one request at a time means one forward pass per token per client, and a
// GPU that spends most of its time waiting for the next
// HTTP request rather than computing. Serving them in a static batch means
// everybody waits for the slowest member to finish before anybody new can start.
//
// This is the third option. There is one loop, it holds a set of sequences, and
// on every pass it hands all their windows to the backend at once and advances
// every one of them by exactly one token. A request that arrives mid-flight
// joins at the next step; a request that finishes leaves at the next step; the
// others do not notice either event. That last clause is the correctness
// property, and TestBatchingDoesNotChangeOutput holds the implementation to it.
package sched

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/DanielPastor05/braid/internal/backend"
)

var (
	// ErrQueueFull is returned at admission when the queue is at its depth.
	// It is a rejection, not a delay: a server that queues without bound
	// converts a throughput problem into a latency problem and reports neither.
	ErrQueueFull = errors.New("sched: queue is full")

	// ErrDeadlineExceeded is returned when a request could not start before the
	// deadline its caller set. Rejecting at admission costs nothing; noticing
	// after the GPU has already worked on it wastes the work.
	ErrDeadlineExceeded = errors.New("sched: deadline passed before the request could start")

	// ErrClosed is returned once the scheduler has been shut down.
	ErrClosed = errors.New("sched: closed")
)

// Request is one generation.
type Request struct {
	Prompt      string
	MaxTokens   int
	Temperature float32
	Seed        uint64

	// MaxWait bounds the time this request will sit in the queue before it is
	// rejected. Zero means it waits as long as it takes.
	MaxWait time.Duration
}

// Token is one generated token, delivered as it is produced.
type Token struct {
	ID   int32
	Text string
}

// Result is delivered once, after the token channel closes.
type Result struct {
	// Err is non-nil if generation stopped early: a backend failure, or the
	// caller's context being cancelled.
	Err error

	Queued    time.Duration // admission wait
	FirstTok  time.Duration // from submission to the first token
	Total     time.Duration // from submission to the last token
	Generated int
}

// Config tunes the loop. The zero value is not usable; see Default.
type Config struct {
	// CacheSlots is how many sequences may hold a key/value cache slot at once.
	//
	// Zero means MaxBatch, which is the arrangement where nobody ever goes
	// without. Set it lower and cache memory becomes a budget rather than a
	// consequence of the batch size: the worker's pool is slots x context, so
	// halving this halves the gigabyte it reserves, and the sequences that miss
	// out are served by recomputing rather than refused.
	//
	// That degradation is the point. It is the only way to make memory pressure
	// exist at this model's size -- one sequence at the full context costs 18 MB
	// and the card runs out of compute at a batch of sixty, so nothing about
	// ordinary load creates it.
	CacheSlots int

	// MaxBatch is the most sequences that may share one forward pass. Above the
	// point where the GPU is saturated this buys nothing and costs latency for
	// everyone in the batch, which is why it is a number and not "as many as
	// arrive".
	MaxBatch int

	// QueueDepth is how many accepted-but-not-started requests may wait. This
	// is the backpressure valve: past it, callers are told no.
	QueueDepth int

	// MaxTokensLimit is the longest generation a caller may ask for. It bounds
	// two things at once: how long one sequence can hold a slot in the batch,
	// and how much memory its stream can buffer, since the two are the same
	// number. See the note on the output channel in Submit.
	MaxTokensLimit int
}

// Default was a starting point and is now a measurement, at least for MaxBatch.
//
// It was 32 because 32 is a round number. Swept against the real backend at 32,
// 64 and 128, throughput saturates at about 2 750 tokens/s from a batch of
// roughly sixty and does not rise after: 64 buys 8% over 32 and 128 buys nothing
// over 64. What the limit actually controls past that point is whether clients
// queue. At 64 concurrent clients, raising it from 32 to 64 left the throughput
// where it was and took the median time to first token from 382 ms to 47 ms,
// because a client that does not fit in the batch is a client waiting for a slot
// rather than a client being served slowly.
//
// So it is a latency knob above the saturation point, not a throughput one, and
// 64 is where it costs nothing at low concurrency and removes the cliff at high.
// Going further is not free: a batch of 128 makes a step 41 ms where 64 makes it
// 21, and everybody in that batch waits the whole step.
//
// QueueDepth and MaxTokensLimit are still round numbers, and this comment is
// still the place that will say so when they stop being.
func Default() Config {
	return Config{MaxBatch: 64, QueueDepth: 256, MaxTokensLimit: 1024}
}

// A sequence is one in-flight request inside the loop.
type sequence struct {
	req     Request
	ctx     context.Context
	history []int32 // prompt followed by everything generated
	out     chan Token
	done    chan Result

	submitted time.Time
	admitted  time.Time
	first     time.Time
	last      time.Time // the latest token
	generated int

	// Which key/value cache slot in the worker this sequence holds, if any, and
	// the number that says it is this sequence holding it. Held for the
	// sequence's whole life and returned on the way out.
	//
	// The row is reused and the owner never is. A row that comes back is handed
	// to the next arrival still full of what the last sequence said, and the
	// owner is how the worker knows not to believe it.
	//
	// A slot is not authority over anything: the scheduler still sends the whole
	// window every step, so a worker without the cache -- a replacement after a
	// failover -- recomputes and is right.
	slot backend.Slot
}

// window writes the model's fixed-width view of the sequence into dst -- the
// last SeqLen ids, at the *front*, padded to width with zeros -- and returns how
// many of them are real.
//
// The padding is on the right because the causal mask only hides the future,
// not the padding. Left-padded, the position being sampled attends to every pad
// id before it; right-padded, position take-1 attends to 0..take-1 and the pad
// beyond it can never be reached. The difference is not academic: id 0 in this
// alphabet is a tab, so an eleven-character prompt used to arrive at the model
// as two hundred and forty-five tabs followed by the prompt, and the model
// answered the tabs.
func (s *sequence) window(dst []int32) int {
	for i := range dst {
		dst[i] = 0
	}
	take := len(s.history)
	if take > len(dst) {
		take = len(dst)
	}
	copy(dst, s.history[len(s.history)-take:])
	if take == 0 {
		// An empty prompt, or one made entirely of bytes the model was never
		// trained on. There is no such thing as a forward pass over nothing and
		// no such thing as sampling position -1, so the sequence starts from a
		// single pad id and generates what follows it, which is a real answer to
		// a real request.
		return 1
	}
	return take
}

// Scheduler owns a backend and the single goroutine that drives it.
type Scheduler struct {
	cfg     Config
	backend backend.Backend
	seqLen  int

	// incoming is how a request gets to the loop, and it is not the queue: the
	// loop empties it on every pass into a list of its own, where it can look at
	// all of them and not only at the first. It has room for a whole queue, so a
	// Submit that has been counted in never waits to send.
	incoming chan *sequence
	stop     chan struct{}
	stopped  chan struct{}
	closeOne sync.Once

	stats   Stats
	latency *latencies
	waits   Latencies

	// Free key/value cache slots in the worker, one per row of MaxBatch. Only
	// the loop goroutine touches it, which is why it needs no lock -- the same
	// reason nothing else in the scheduler's hot path has one. Its length is
	// mirrored into an atomic so that /metrics can watch it without racing;
	// see stats.freeSlots for why watching it matters.
	freeSlots []int32

	// lastOwner numbers the sequences that have held a slot, so that no two ever
	// share a number. Zero is nobody's, which is what a worker's untouched rows
	// belong to. Only the loop goroutine touches it.
	lastOwner uint64

	// cacheSlots is how many exist, so that a reader of the gauge can tell a
	// budget deliberately below MaxBatch from a free list that has grown past
	// the number of rows there are.
	cacheSlots int

	// submitMu closes the window between Submit's check of stop and its send.
	// Without it a request can be accepted after Close has already drained the
	// queue, and nothing would ever answer it. Held for reading on the submit
	// path and for writing by Close, so it is not contended in the steady state
	// and never touches the loop goroutine at all.
	submitMu sync.RWMutex
}

// New starts the loop. Close stops it.
func New(b backend.Backend, cfg Config) (*Scheduler, error) {
	if cfg.MaxBatch < 1 {
		return nil, fmt.Errorf("sched: MaxBatch must be at least 1, got %d", cfg.MaxBatch)
	}
	if cfg.QueueDepth < 1 {
		return nil, fmt.Errorf("sched: QueueDepth must be at least 1, got %d", cfg.QueueDepth)
	}
	if cfg.MaxTokensLimit < 1 {
		return nil, fmt.Errorf("sched: MaxTokensLimit must be at least 1, got %d", cfg.MaxTokensLimit)
	}

	slots := cfg.CacheSlots
	if slots <= 0 || slots > cfg.MaxBatch {
		slots = cfg.MaxBatch
	}
	// Handed out from the end, so the first sequence gets slot 0 and the
	// numbering a worker sees starts where a person would expect it to.
	free := make([]int32, slots)
	for i := range free {
		free[i] = int32(slots - 1 - i)
	}

	s := &Scheduler{
		cfg:        cfg,
		backend:    b,
		seqLen:     b.SeqLen(),
		freeSlots:  free,
		cacheSlots: slots,
		incoming:   make(chan *sequence, cfg.QueueDepth),
		stop:       make(chan struct{}),
		stopped:    make(chan struct{}),
		latency:    newLatencies(),
	}
	s.stats.freeSlots.Store(int64(slots))
	go s.loop()
	return s, nil
}

// Submit hands a request to the loop and returns the stream it will be written
// to. The token channel is closed when generation ends, and exactly one Result
// follows on the second channel.
//
// It returns an error only for rejections that happen before any work is done:
// a full queue, a deadline already passed, a closed scheduler.
func (s *Scheduler) Submit(ctx context.Context, req Request) (<-chan Token, <-chan Result, error) {
	if req.MaxTokens < 1 || req.MaxTokens > s.cfg.MaxTokensLimit {
		return nil, nil, fmt.Errorf("sched: MaxTokens must be between 1 and %d, got %d",
			s.cfg.MaxTokensLimit, req.MaxTokens)
	}
	if req.Temperature <= 0 {
		return nil, nil, fmt.Errorf("sched: Temperature must be above zero, got %v", req.Temperature)
	}
	// Zero means no deadline, and begin() only looks at a positive one, so a
	// negative value would otherwise quietly turn into waiting for ever.
	if req.MaxWait < 0 {
		return nil, nil, fmt.Errorf("sched: MaxWait must not be negative, got %v", req.MaxWait)
	}

	// Only the last SeqLen ids of a prompt can ever be read -- window() takes
	// the tail and the model has no other context -- so keeping the rest is a
	// caller-controlled allocation with no purpose. At a 1 MiB body limit and a
	// queue of 256 that was up to a gigabyte of ids nothing would ever look at.
	//
	// Copied rather than resliced: history[len-n:] keeps the whole backing array
	// alive, which would have fixed the arithmetic and none of the memory.
	history := s.backend.Encode(req.Prompt)
	if len(history) > s.seqLen {
		history = append([]int32(nil), history[len(history)-s.seqLen:]...)
	}

	seq := &sequence{
		req:     req,
		ctx:     ctx,
		history: history,
		// The buffer holds every token this request could possibly produce, so
		// the loop's send can never block and never has to decide what to do
		// about a caller that has stopped reading. A stalled caller pays for
		// itself in memory -- MaxTokens tokens, bounded by MaxTokensLimit --
		// and costs the sequences sharing its batch nothing at all. That trade
		// is why the loop has no slow-consumer policy: it does not need one.
		out:       make(chan Token, req.MaxTokens),
		done:      make(chan Result, 1),
		submitted: time.Now(),
		// Not the zero value, because zero is a slot.
		//
		// Nothing takes a slot until begin(), and a request can end before that: a
		// cancelled context, a missed MaxWait. finish() releases the slot, releaseSlot() ignores a
		// negative one, and the zero value is not negative: every request that
		// died in the queue pushed slot 0 onto the free list without ever having
		// held it. A client that disconnects while queued is enough, and
		// api.go passes r.Context(), so under load it happened constantly.
		//
		// The free list then held duplicates and handed the same row to several
		// live sequences. The worker of the time judged a slot current by its
		// length alone and had no notion of *whose* it was, so two rows at the
		// same length both skipped the refill and read each other's keys.
		slot: backend.NoSlot,
	}

	// Held across both selects, and that is the whole point of it.
	//
	// Checking stop and then sending are two steps, and Close can run between
	// them: the check passes, the loop exits, Close drains a queue this request
	// is not in yet, and then the send succeeds into a channel nobody will ever
	// read again. The caller waits on that stream for ever.
	//
	// Read-held, so concurrent submissions do not serialise on each other, and
	// never touched by the loop goroutine -- the hot path still has no lock.
	s.submitMu.RLock()
	defer s.submitMu.RUnlock()

	select {
	case <-s.stop:
		return nil, nil, ErrClosed
	default:
	}

	// Counted in before it is sent. The place is given back by the loop, when the
	// request starts or gives up, so the count covers it wherever it is: in the
	// channel or in the list.
	if s.stats.waiting.Add(1) > int64(s.cfg.QueueDepth) {
		s.stats.waiting.Add(-1)
		s.stats.rejected.Add(1)
		return nil, nil, ErrQueueFull
	}
	s.stats.queued.Add(1)
	s.incoming <- seq
	return seq.out, seq.done, nil
}

// Close stops the loop and fails everything still in flight. It returns once
// the loop has exited.
//
// "Everything" used to mean everything the loop was holding, which left out the
// requests it had not received yet: the loop returns on stop without draining, so
// their streams were never closed and no Result ever arrived. A caller ranging
// over the token channel waited for ever. It did not bite the server -- main
// shuts the listener down first, so the queue drains while handlers do, and the
// process exits straight after -- but the promise in the line above was false
// for anyone else, and a hang is a poor way to find that out.
func (s *Scheduler) Close() error {
	s.closeOne.Do(func() { close(s.stop) })
	<-s.stopped

	// The loop is gone, so nothing will read the queue again and this is the
	// only place left that can answer what is in it. Taking the lock for writing
	// waits out any Submit that has already passed its check of stop, and after
	// that every later one sees a closed channel and is told so -- which is what
	// makes this drain the last word rather than a race with the next arrival.
	s.submitMu.Lock()
	defer s.submitMu.Unlock()
	for {
		select {
		case seq := <-s.incoming:
			s.stats.waiting.Add(-1)
			s.finish(seq, ErrClosed)
		default:
			return s.backend.Close()
		}
	}
}
