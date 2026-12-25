package backend

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"os/exec"
	"sync"
	"time"
)

// Worker is a Backend backed by a braid_worker process holding the model.
//
// The process boundary is not isolation for its own sake. nvcc on Windows
// compiles only through MSVC and cgo links only through a GCC-compatible
// toolchain, so the engine cannot be linked into this binary at all; a pipe is
// the one interface both toolchains agree on. Everything that follows from that
// -- a worker that can die without taking the server with it, and later more
// than one of them -- is a consequence worth having.
type Worker struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Reader
	pipe   io.Closer // what stdout reads from

	exited chan struct{}    // closed when the process is gone
	state  *os.ProcessState // how it went, once exited is closed

	alphabet []byte
	index    [256]int32 // byte to id, -1 where the alphabet has no such byte
	seqLen   int

	// One request buffer, reused. Step is called from the scheduler's single
	// goroutine, so the mutex guards only against a Close racing a Step.
	mu     sync.Mutex
	frame  []byte
	result []byte
	closed bool

	stepTimeout time.Duration

	timingMu sync.Mutex
	timing   Timings

	// A diagnostic, off unless asked for. See EmitLogits.
	emitLogits bool
	lastLogits []float32
}

// Timings is where a step's wall time went, summed over every step so far.
//
// Inside is what the worker measured of itself; Wall is what this side measured
// around the whole call. Everything between the two is the pipe: two writes,
// two reads, and the serialising at each end. Reporting it as a subtraction
// rather than as its own measurement is deliberate -- it means nothing can hide
// in the gap, because the gap is the answer.
type Timings struct {
	Steps     int64         `json:"steps"`
	Sequences int64         `json:"sequences"`
	Wall      time.Duration `json:"-"`
	Build     time.Duration `json:"-"`
	Forward   time.Duration `json:"-"`
	Copy      time.Duration `json:"-"`
	Sample    time.Duration `json:"-"`
	Kernels   int64         `json:"-"`
	ToDevice  int64         `json:"-"`
	ToHost    int64         `json:"-"`

	// Refills is how many times a row's cache had to be rebuilt from its window.
	// Once per sequence is what admission costs; more than that is a cache that is
	// being thrown away, by a failover or by a bug.
	Refills int64 `json:"cache_refills"`

	WallMS    float64 `json:"wall_ms_per_step"`
	BuildMS   float64 `json:"build_ms_per_step"`
	ForwardMS float64 `json:"forward_ms_per_step"`

	// CopyMS is the device-to-host transfer of the logits, separated from the
	// model's own time because the worker pulls back every position of the
	// window when the sampling reads only the last one of each sequence.
	CopyMS    float64 `json:"copy_ms_per_step"`
	SampleMS  float64 `json:"sample_ms_per_step"`
	PipeMS    float64 `json:"pipe_ms_per_step"`
	PipeShare float64 `json:"pipe_share"`

	// KernelsPerStep is how many CUDA kernels a forward launched, on average.
	// Zero means the work fell below the engine's size threshold and ran on the
	// CPU -- which the engine does silently and on purpose, and which is
	// otherwise invisible in a timing that only got slower.
	KernelsPerStep float64 `json:"kernels_per_step"`

	// PCIe crossings per step. An operation the engine keeps on the host still
	// has to get its inputs there and its result back, so these rise as the
	// kernel count falls -- which is how a drop in kernels is told apart from a
	// change in how the same work is launched.
	ToDevicePerStep float64 `json:"to_device_per_step"`
	ToHostPerStep   float64 `json:"to_host_per_step"`
}

const (
	frameMagic uint32 = 0x38445242 // 'BRD8'

	statusOK      uint32 = 0
	statusError   uint32 = 1 // and the worker is on its way out
	statusRefused uint32 = 2 // and the worker is ready for the next frame

	// SeqLen must match braid::kSeqLen in engine/charmodel.hpp. A constant in
	// two files that have to agree used to show up as garbled text when they did
	// not; now the worker states its own in the hello and a worker built for
	// another context does not start. See readHello.
	SeqLen = 1024

	// workerSeqLen is the unexported spelling the rest of this package grew up
	// with. Kept as an alias so the exported name is the one callers see.
	workerSeqLen = SeqLen

	// defaultStepTimeout is four orders of magnitude above a real step, so it
	// fires only for a process that has stopped answering rather than one
	// having a bad day.
	defaultStepTimeout = 30 * time.Second

	// defaultStartTimeout bounds loading the model and laying out its cache. That
	// is seconds here, and minutes would be a cold disk or a card somebody else
	// is using, so the line is drawn well past anything that recovers.
	defaultStartTimeout = 2 * time.Minute

	// maxErrorMessage caps the error text a worker may announce before the
	// server allocates room for it. The worker writes the length and the server
	// believes it, so without a bound the number is a request to allocate --
	// four bytes read at the wrong offset ask for four gigabytes.
	maxErrorMessage = 64 << 10

	// reapGrace bounds every wait on a process that is supposed to be dying.
	// The first version of the timeout fix waited on the reaper without one,
	// which fixed the hang for the case where the kill lands and reproduced it
	// exactly for the case where it does not.
	reapGrace = 5 * time.Second
)

// WorkerOptions tunes the engine inside the worker.
//
// Both thresholds are the engine's own: below them an operation stays on the
// CPU, because for a training step the transfer costs more than the arithmetic
// saves. Serving is not a training step -- at this model's size a batch of one
// falls under the line and never touches the card at all -- so they are exposed
// here rather than left at whatever the engine was tuned for. Zero means leave
// the engine's default alone.
type WorkerOptions struct {
	MinMatmulFlops uint64
	MinElements    uint64

	// StepTimeout is how long one step may take before the worker is presumed
	// hung and killed. Zero means defaultStepTimeout. A step is milliseconds;
	// this is not a latency budget, it is the line between slow and gone.
	StepTimeout time.Duration

	// StartTimeout is how long a worker may take to load its model and say so.
	// Zero means defaultStartTimeout.
	StartTimeout time.Duration

	// EmitLogits asks the worker to append the logits of every sampled row to
	// each response.
	//
	// It is off by default and serving does not want it: n * vocab floats a step
	// that nobody reads, when the sampled id is the whole answer. What wants it
	// is the batch-invariance measurement. That test compares the *token* two
	// runs produced, so it can only see a difference in the arithmetic when the
	// difference happens to cross a boundary of the sampler's inverse CDF --
	// which measures the probability that the noise mattered rather than the
	// noise. With the logits it measures the noise.
	EmitLogits bool

	// Cache asks the worker to keep a key/value cache indexed by the slot each
	// row carries.
	//
	// Off here and on in cmd/braid, whose -cache flag says what it buys and what
	// it costs. A test or a tool that wants the plain forward gets it by saying
	// nothing.
	Cache bool

	// CacheSlots is how many rows the worker's cache holds, and should be the
	// scheduler's MaxBatch: a slot per row that can be in a step at once.
	// Zero leaves the worker to allocate on its first frame, which works and
	// makes the first request pay for a gigabyte.
	CacheSlots int

	// MaxBatch is the most rows a frame will ever carry, and it is sent so that
	// the worker can refuse one that carries more.
	//
	// The worker reads the row count off the wire as a uint32 and sizes its
	// buffers from it -- n times the context, times five arrays. Nothing else on
	// this machine writes to that pipe, so this is not an attack surface; it is
	// that a scheduler bug arrives as a multi-gigabyte allocation with no
	// message rather than as a refusal that names the number. The same class was
	// found by fuzzing on the *reply* side of this pipe and capped there; this
	// is the request side of it.
	//
	// Zero means the worker cannot check, which is what a worker run by hand
	// gets.
	MaxBatch int

	// MinLayerNormElements is the third of the engine's thresholds, and the one
	// that decided whether a small forward chained across the card or came home
	// at every normalisation.
	//
	// It mattered enormously to the 172 728-parameter model, whose LayerNorm saw
	// n*6144 elements and so did not clear the engine's 2^15 floor until a batch
	// of six. At 384 wide over a 256-id context that is n*98304, which clears it
	// at a batch of one -- so the knob is inert here and kept only because a
	// smaller model would want it again. What docs/step-cost.md says about it is
	// history, and labelled as such.
	MinLayerNormElements uint64
}

// NewWorker starts the worker process and loads the alphabet the model was
// trained on. The checkpoint prefix names two files: prefix.bin and
// prefix.vocab, both written by braid_train.
//
// It returns once the worker has said hello, which it does with the model loaded
// and the cache allocated. A process that merely started is not a worker: one
// with no checkpoint starts too.
func NewWorker(exePath, prefix string, opts WorkerOptions, log *slog.Logger) (*Worker, error) {
	return startWorker(context.Background(), exePath, prefix, opts, log)
}

// startWorker is NewWorker with a way to stop waiting, which the pool needs so
// that closing it does not wait for a model to finish loading.
func startWorker(ctx context.Context, exePath, prefix string, opts WorkerOptions, log *slog.Logger) (*Worker, error) {
	alphabet, err := os.ReadFile(prefix + ".vocab")
	if err != nil {
		return nil, fmt.Errorf("reading the alphabet: %w", err)
	}
	if len(alphabet) == 0 {
		return nil, fmt.Errorf("the alphabet in %s.vocab is empty", prefix)
	}

	timeout := opts.StepTimeout
	if timeout <= 0 {
		timeout = defaultStepTimeout
	}
	w := &Worker{
		alphabet:    alphabet,
		seqLen:      workerSeqLen,
		stepTimeout: timeout,
		emitLogits:  opts.EmitLogits,
		exited:      make(chan struct{}),
	}
	for i := range w.index {
		w.index[i] = -1
	}
	for id, symbol := range alphabet {
		w.index[symbol] = int32(id)
	}

	w.cmd = exec.Command(exePath, prefix)

	// The engine reads these once, when its threshold globals are initialised,
	// so they have to be in the environment before the process starts. Passing
	// them this way rather than adding a flag to the worker keeps one mechanism
	// instead of two: the engine already documents these names.
	w.cmd.Env = os.Environ()
	if opts.MinMatmulFlops > 0 {
		w.cmd.Env = append(w.cmd.Env,
			fmt.Sprintf("ENGINE_CUDA_MIN_FLOPS=%d", opts.MinMatmulFlops))
	}
	if opts.MinElements > 0 {
		w.cmd.Env = append(w.cmd.Env,
			fmt.Sprintf("ENGINE_CUDA_MIN_ELEMENTS=%d", opts.MinElements))
	}
	if opts.MinLayerNormElements > 0 {
		w.cmd.Env = append(w.cmd.Env,
			fmt.Sprintf("ENGINE_CUDA_MIN_LAYERNORM=%d", opts.MinLayerNormElements))
	}
	if opts.EmitLogits {
		w.cmd.Env = append(w.cmd.Env, "BRAID_EMIT_LOGITS=1")
	}
	// Sent whether or not the cache is on: it bounds the frame, not the pool.
	if opts.MaxBatch > 0 {
		w.cmd.Env = append(w.cmd.Env, fmt.Sprintf("BRAID_MAX_BATCH=%d", opts.MaxBatch))
	}
	if opts.Cache {
		w.cmd.Env = append(w.cmd.Env, "BRAID_CACHE=1")
		// How many slots to allocate at start. The pool is over a gigabyte at
		// sixty-four, and allocating it lazily charges the whole thing to
		// whichever request arrives first -- a cold start that reads as a
		// latency regression.
		if opts.CacheSlots > 0 {
			w.cmd.Env = append(w.cmd.Env,
				fmt.Sprintf("BRAID_CACHE_SLOTS=%d", opts.CacheSlots))
		}
	}

	stdin, err := w.cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("worker stdin: %w", err)
	}
	stdout, err := w.cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("worker stdout: %w", err)
	}
	stderr, err := w.cmd.StderrPipe()
	if err != nil {
		return nil, fmt.Errorf("worker stderr: %w", err)
	}

	if err := w.cmd.Start(); err != nil {
		return nil, fmt.Errorf("starting %s: %w", exePath, err)
	}
	w.stdin = stdin
	w.pipe = stdout
	w.stdout = bufio.NewReaderSize(stdout, 1<<16)

	// Waits on the process and not on the command: Cmd.Wait closes the pipes as
	// soon as the process is gone, and the last thing a dying worker does is write
	// down why.
	go func() {
		defer close(w.exited)
		if state, err := w.cmd.Process.Wait(); err == nil {
			w.state = state
		}
	}()

	// The worker announces its device on stderr and reports kernel counts when
	// it stops. Forwarding it means a fallback to the CPU path is visible in
	// the server's log rather than only in the numbers.
	go func() {
		defer stderr.Close()
		scanner := bufio.NewScanner(stderr)
		// A line longer than the scanner's default 64 KiB stops it with
		// ErrTooLong, and the loop below then exits and never forwards another
		// line for the rest of the worker's life. Nothing says so: the log
		// simply goes quiet, which is the worst way for an observability path
		// to fail. Raised to a megabyte, and the reason it stopped is reported
		// either way -- a silent scanner is why this needed finding rather than
		// noticing.
		scanner.Buffer(make([]byte, 0, 64*1024), 1<<20)
		for scanner.Scan() {
			log.Info("worker", "line", scanner.Text())
		}
		// io.EOF is not reported by Err; a nil here means the worker's stderr
		// closed, which is what happens when it exits.
		if err := scanner.Err(); err != nil {
			log.Warn("stopped forwarding the worker's log", "error", err)
		}
	}()

	if err := w.awaitHello(ctx, opts); err != nil {
		w.kill()
		_ = w.Close()
		return nil, err
	}
	return w, nil
}

// awaitHello waits for the worker to say it is ready, for as long as it is
// allowed.
func (w *Worker) awaitHello(ctx context.Context, opts WorkerOptions) error {
	limit := opts.StartTimeout
	if limit <= 0 {
		limit = defaultStartTimeout
	}
	timer := time.NewTimer(limit)
	defer timer.Stop()

	said := make(chan error, 1)
	go func() { said <- w.readHello(opts) }()

	select {
	case err := <-said:
		return err
	case <-timer.C:
		return fmt.Errorf("backend: the worker was not ready within %v", limit)
	case <-ctx.Done():
		return ctx.Err()
	}
}

// readHello reads the frame a worker sends once, before anything else, and checks
// that the process at the other end is the one this server was built for:
//
//	u32 magic, u32 context, u32 vocab, u32 cache slots, u32 has a card
//
// Each of these used to be an assumption. A different context or alphabet does
// not fail: it answers, in text that is subtly or completely wrong.
func (w *Worker) readHello(opts WorkerOptions) error {
	var hello struct{ Magic, Context, Vocab, Slots, Card uint32 }
	if err := binary.Read(w.stdout, binary.LittleEndian, &hello); err != nil {
		if w.waitExit(reapGrace) {
			return fmt.Errorf("backend: the worker exited before it was ready (%v); its log says why", w.state)
		}
		return fmt.Errorf("backend: reading the worker's hello: %w", err)
	}

	switch {
	case hello.Magic != frameMagic:
		return fmt.Errorf("backend: the worker speaks another version of the protocol "+
			"(%#x, and this server %#x): build both from the same commit", hello.Magic, frameMagic)
	case int(hello.Context) != w.seqLen:
		return fmt.Errorf("backend: the worker was built for a context of %d ids, and this server for %d",
			hello.Context, w.seqLen)
	case int(hello.Vocab) != len(w.alphabet):
		return fmt.Errorf("backend: the worker loaded %d symbols, and this server %d",
			hello.Vocab, len(w.alphabet))
	case opts.Cache && opts.CacheSlots > 0 && int(hello.Slots) != opts.CacheSlots:
		return fmt.Errorf("backend: the worker allocated %d cache slots where %d were asked for",
			hello.Slots, opts.CacheSlots)
	}
	return nil
}

// Exited is closed once the process is gone, for whatever reason. It is how a
// death is noticed by somebody who is not in the middle of a step.
func (w *Worker) Exited() <-chan struct{} { return w.exited }

// waitExit gives the process a while to go, and says whether it did.
func (w *Worker) waitExit(limit time.Duration) bool {
	select {
	case <-w.exited:
		return true
	case <-time.After(limit):
		return false
	}
}

// Pid is the worker process's id, or 0 once it has gone. The pool hands these out
// so that a test can kill one the way the operating system would.
func (w *Worker) Pid() int {
	select {
	case <-w.exited:
		return 0
	default:
		return w.cmd.Process.Pid
	}
}

func (w *Worker) SeqLen() int    { return w.seqLen }
func (w *Worker) VocabSize() int { return len(w.alphabet) }

func (w *Worker) Encode(text string) []int32 {
	ids := make([]int32, 0, len(text))
	for _, b := range []byte(text) {
		// Characters the model was never trained on are dropped rather than
		// mapped to a substitute, which is what the engine's CharVocab does.
		// A prompt of nothing but unknown bytes encodes to nothing, and the
		// model generates from an empty context, which is a real answer.
		if id := w.index[b]; id >= 0 {
			ids = append(ids, id)
		}
	}
	return ids
}

func (w *Worker) Decode(ids []int32) string {
	out := make([]byte, 0, len(ids))
	for _, id := range ids {
		if id >= 0 && int(id) < len(w.alphabet) {
			out = append(out, w.alphabet[id])
		}
	}
	return string(out)
}

// Step runs one batch. `slots` names each row's key/value cache slot in the
// worker, or -1 for a row that should not be cached; a nil slice means none of
// them are, which is what every caller wanted before the cache existed.
//
// The windows are sent whole even when slots are given. The cache is an
// optimisation a worker may or may not have -- a replacement started after a
// failover has none -- so the frame carries enough for it to recompute, and
// failover stays a retry of the same bytes somewhere else.
func (w *Worker) Step(ctx context.Context, windows [][]int32, lengths []int32, slots []Slot,
	temperatures []float32, seeds []uint64) ([]int32, error) {
	// Checked here rather than in the worker, where a mistake of this side's would
	// be a round trip to hear about.
	if err := checkBatch(w.seqLen, windows, lengths, slots, temperatures, seeds); err != nil {
		return nil, err
	}

	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil, broken("backend: the worker is closed")
	}

	// The worker's own ceiling, applied whether or not the caller brought one.
	// A step is milliseconds; anything approaching this is a process that has
	// stopped answering rather than one that is being slow.
	ctx, cancel := context.WithTimeout(ctx, w.stepTimeout)
	defer cancel()

	// Started here rather than at the top of the function: what the scheduler
	// pays for a step is the serialising, the pipe and the parsing, and the
	// argument checks above are not part of that.
	started := time.Now()

	n := len(windows)
	size := 4 + 4 + n*w.seqLen*4 + n*4 + n*4 + n*8 + n*4 + n*8
	if cap(w.frame) < size {
		w.frame = make([]byte, size)
	}
	frame := w.frame[:size]

	binary.LittleEndian.PutUint32(frame[0:], frameMagic)
	binary.LittleEndian.PutUint32(frame[4:], uint32(n))
	at := 8
	for _, window := range windows {
		for _, id := range window {
			binary.LittleEndian.PutUint32(frame[at:], uint32(id))
			at += 4
		}
	}
	for _, length := range lengths {
		binary.LittleEndian.PutUint32(frame[at:], uint32(length))
		at += 4
	}
	slotOf := func(i int) Slot {
		if slots == nil {
			return NoSlot
		}
		return slots[i]
	}
	for i := range n {
		binary.LittleEndian.PutUint32(frame[at:], uint32(slotOf(i).Row))
		at += 4
	}
	for i := range n {
		binary.LittleEndian.PutUint64(frame[at:], slotOf(i).Owner)
		at += 8
	}
	for _, t := range temperatures {
		binary.LittleEndian.PutUint32(frame[at:], math.Float32bits(t))
		at += 4
	}
	for _, seed := range seeds {
		binary.LittleEndian.PutUint64(frame[at:], seed)
		at += 8
	}

	// The exchange runs on another goroutine so that the deadline can be
	// enforced at all: a pipe read has no timeout of its own, and the process
	// at the other end may be alive and simply not answering.
	type answer struct {
		ids     []int32
		timings [8]uint64
		err     error
	}
	done := make(chan answer, 1)
	go func() {
		ids, timings, err := w.exchange(frame, n)
		done <- answer{ids, timings, err}
	}()

	select {
	case got := <-done:
		if got.err != nil {
			return nil, got.err
		}
		w.record(Timings{
			Steps:     1,
			Sequences: int64(n),
			Wall:      time.Since(started),
			Build:     time.Duration(got.timings[0]),
			Forward:   time.Duration(got.timings[1]),
			Copy:      time.Duration(got.timings[2]),
			Sample:    time.Duration(got.timings[3]),
			Kernels:   int64(got.timings[4]),
			ToDevice:  int64(got.timings[5]),
			ToHost:    int64(got.timings[6]),
			Refills:   int64(got.timings[7]),
		})
		return got.ids, nil

	case <-ctx.Done():
		// Killing it is not a choice. The read is blocked in the kernel with no
		// message that means "never mind", and a worker that answered late
		// would answer the *next* step with this step's ids -- the protocol has
		// no request identifier and no way to notice. So the process goes, the
		// goroutine unblocks on the broken pipe, and a pool treats it as the
		// death it now is.
		w.kill()

		// Bounded, because the reap is the same unbounded wait this whole
		// change exists to remove -- one layer down. If the kill somehow does
		// not land, leaking a goroutine is the cheaper failure: it holds this
		// worker's buffers, and this worker is about to be retired and never
		// stepped again, while blocking here would hold the scheduler.
		select {
		case <-done:
		case <-time.After(reapGrace):
		}
		return nil, broken("backend: the worker did not answer within %v: %w",
			w.stepTimeout, ctx.Err())
	}
}

// exchange writes one frame and reads its answer, blocking for as long as the
// worker takes. Bounding that is Step's business, not this function's.
func (w *Worker) exchange(frame []byte, n int) ([]int32, [8]uint64, error) {
	var timings [8]uint64

	if _, err := w.stdin.Write(frame); err != nil {
		return nil, timings, broken("backend: writing a step to the worker: %w", err)
	}

	var status uint32
	if err := binary.Read(w.stdout, binary.LittleEndian, &status); err != nil {
		return nil, timings, broken("backend: reading the worker's status: %w", err)
	}
	if status == statusError || status == statusRefused {
		var length uint32
		if err := binary.Read(w.stdout, binary.LittleEndian, &length); err != nil {
			return nil, timings, broken("backend: reading the worker's error length: %w", err)
		}
		// Bounded before it is allocated. The length arrives from the worker,
		// and a worker that is confused rather than malicious is enough: four
		// bytes read at the wrong offset are a four-gigabyte allocation, and the
		// server dies of a message it was trying to log. Nothing the worker has
		// to say needs more than this.
		if length > maxErrorMessage {
			return nil, timings, broken(
				"backend: the worker announced a %d-byte error message, which is not a message",
				length)
		}
		message := make([]byte, length)
		if _, err := io.ReadFull(w.stdout, message); err != nil {
			return nil, timings, broken("backend: reading the worker's error: %w", err)
		}
		if status == statusRefused {
			return nil, timings, fmt.Errorf("%w: %s", ErrRefused, message)
		}
		return nil, timings, broken("backend: the worker refused the step: %s", message)
	}
	if status != statusOK {
		return nil, timings, broken(
			"backend: the worker sent status %d, which is not a status", status)
	}

	// n ids, what the worker measured of itself, and -- only when it was asked for
	// -- the logits of every sampled row.
	const timingBytes = len(timings) * 8
	need := n*4 + timingBytes
	logitCount := 0
	if w.emitLogits {
		logitCount = n * len(w.alphabet)
		need += logitCount * 4
	}
	if cap(w.result) < need {
		w.result = make([]byte, need)
	}
	result := w.result[:need]
	if _, err := io.ReadFull(w.stdout, result); err != nil {
		return nil, timings, broken("backend: reading %d ids from the worker: %w", n, err)
	}

	out := make([]int32, n)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(result[i*4:]))
	}
	for i := range timings {
		timings[i] = binary.LittleEndian.Uint64(result[n*4+i*8:])
	}
	if logitCount > 0 {
		at := n*4 + timingBytes
		w.lastLogits = make([]float32, logitCount)
		for i := range w.lastLogits {
			w.lastLogits[i] = math.Float32frombits(binary.LittleEndian.Uint32(result[at+i*4:]))
		}
	}
	return out, timings, nil
}

// LastLogits is the logits of every sampled row of the most recent step, laid
// out row-major as n * VocabSize, or nil unless the worker was started with
// EmitLogits.
//
// It is deliberately the *last* step rather than a return from Step: threading a
// diagnostic through the Backend interface would put it in front of every
// implementation and every caller, to be ignored by all of them.
func (w *Worker) LastLogits() []float32 {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.lastLogits
}

// kill ends the process. Close is still what reaps it.
func (w *Worker) kill() { _ = w.cmd.Process.Kill() }

// record adds one step to the totals, under a lock of their own rather than the
// one a step holds. Reading them must not wait for a step: what reads them is
// /metrics, and the moment it matters most is when a step is not coming back.
func (w *Worker) record(step Timings) {
	w.timingMu.Lock()
	defer w.timingMu.Unlock()
	w.timing.add(step)
}

// Timings reports where the steps taken so far spent their time.
func (w *Worker) Timings() Timings {
	w.timingMu.Lock()
	defer w.timingMu.Unlock()
	return w.timing.averaged()
}

func (t *Timings) add(u Timings) {
	t.Steps += u.Steps
	t.Sequences += u.Sequences
	t.Wall += u.Wall
	t.Build += u.Build
	t.Forward += u.Forward
	t.Copy += u.Copy
	t.Sample += u.Sample
	t.Kernels += u.Kernels
	t.ToDevice += u.ToDevice
	t.ToHost += u.ToHost
	t.Refills += u.Refills
}

// averaged fills in the per-step figures from the totals.
func (t Timings) averaged() Timings {
	if t.Steps == 0 {
		return t
	}

	per := func(d time.Duration) float64 {
		return float64(d.Microseconds()) / 1000 / float64(t.Steps)
	}
	t.WallMS = per(t.Wall)
	t.BuildMS = per(t.Build)
	t.ForwardMS = per(t.Forward)
	t.CopyMS = per(t.Copy)
	t.SampleMS = per(t.Sample)
	t.KernelsPerStep = float64(t.Kernels) / float64(t.Steps)
	t.ToDevicePerStep = float64(t.ToDevice) / float64(t.Steps)
	t.ToHostPerStep = float64(t.ToHost) / float64(t.Steps)

	// What is left when the worker's own accounting is taken off the wall
	// clock. It can come out slightly negative on a machine whose two clocks
	// disagree at the microsecond, and it is reported as measured rather than
	// clamped, because a negative here means the measurement is wrong and that
	// is worth seeing.
	t.PipeMS = t.WallMS - t.BuildMS - t.ForwardMS - t.CopyMS - t.SampleMS
	if t.WallMS > 0 {
		t.PipeShare = t.PipeMS / t.WallMS
	}
	return t
}

// Close shuts the worker down by closing its stdin, which the protocol defines
// as a clean stop, and then waits for it to exit.
func (w *Worker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil
	}
	w.closed = true

	if err := w.stdin.Close(); err != nil {
		w.kill()
	}
	defer w.pipe.Close()

	// Closing stdin asks the worker to stop, and a worker wedged in a kernel
	// call is not reading its stdin to be asked, so an unbounded wait here would
	// be the hang the step timeout exists to prevent, by another route. Ask, then
	// insist, then give up and say so.
	if !w.waitExit(reapGrace) {
		w.kill()
		if !w.waitExit(reapGrace) {
			return fmt.Errorf("backend: the worker would not exit within %v of being killed", reapGrace)
		}
		return fmt.Errorf("backend: the worker had to be killed to stop: %v", w.state)
	}
	if w.state == nil || !w.state.Success() {
		return fmt.Errorf("backend: the worker exited badly: %v", w.state)
	}
	return nil
}
