// Command braidload measures a running braid server, and prints the table.
//
// It sweeps a list of concurrency levels, and at each one holds that many
// clients in flight until it has collected the requested number of completed
// generations. What it reports per level is the shape of the whole argument for
// batching: how many forward passes the server needed, how many tokens came out
// of them, and what the tail of the time-to-first-token looked like while that
// happened.
//
// The numbers it prints are about whatever backend the server is running. With
// the mock that is a synthetic cost curve and the output is a test of this
// harness, not a claim about a model; the header says which backend answered so
// that a table pasted somewhere else still says it too.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// sample is one request, timed from when it was due.
type sample struct {
	ttft  time.Duration
	total time.Duration
	gaps  []time.Duration // between one token and the next
	late  time.Duration   // how long after it was due the harness sent it
	toks  int
	err   error
}

// errRefused is a 429: the server saying not now, which is an answer.
var errRefused = errors.New("http 429")

// workload is what every request of a run asks for.
type workload struct {
	maxTokens int
	// spread varies the length of each generation by up to this share of
	// maxTokens either way. At zero every sequence of a batch ends together, which
	// is the kindest traffic there is.
	spread float64
	temp   float32
	// maxWaitMS is the deadline the caller is willing to wait before its first
	// token. Zero sends none, and the server queues instead.
	maxWaitMS int
}

// tokens is how long the generation with this seed should be. It depends on
// nothing else, so two runs ask for the same work.
func (w workload) tokens(seed uint64) int {
	if w.spread <= 0 {
		return w.maxTokens
	}
	at := rand.New(rand.NewPCG(seed, 0xD1B54A32D192ED03)).Float64()
	return max(1, int(math.Round(float64(w.maxTokens)*(1+w.spread*(2*at-1)))))
}

type stats struct {
	Scheduler struct {
		Steps     int64   `json:"steps"`
		Advanced  int64   `json:"sequences_advanced"`
		Tokens    int64   `json:"tokens"`
		Rejected  int64   `json:"rejected_queue_full"`
		Completed int64   `json:"completed"`
		Failed    int64   `json:"failed"`
		MeanBatch float64 `json:"mean_batch"`
	} `json:"scheduler"`

	// Step is absent when the backend cannot say where its time went, which is
	// the case for the mock. The columns that need it are then left blank
	// rather than filled with a zero that would read as a measurement.
	Step *struct {
		Steps     int64   `json:"steps"`
		WallMS    float64 `json:"wall_ms_per_step"`
		BuildMS   float64 `json:"build_ms_per_step"`
		ForwardMS float64 `json:"forward_ms_per_step"`
		CopyMS    float64 `json:"copy_ms_per_step"`
		SampleMS  float64 `json:"sample_ms_per_step"`
		PipeMS    float64 `json:"pipe_ms_per_step"`
		Kernels   float64 `json:"kernels_per_step"`

		// Cumulative totals, so a level's own figures come from the difference
		// between two snapshots rather than from the server's running mean.
		WallTotal    float64 `json:"-"`
		ForwardTotal float64 `json:"-"`
		PipeTotal    float64 `json:"-"`
	} `json:"step"`

	// Pool is present when the server is running workers at all.
	Pool *struct {
		Workers int `json:"workers"`
		Live    int `json:"live"`
	} `json:"pool"`
}

// backend names what answered, from what the server is able to report about
// itself: only a real worker can break a step down. Printed above the table so
// that a table pasted somewhere else still says what produced it.
func (s *stats) backend() string {
	switch {
	case s.Pool != nil && s.Pool.Workers > 1:
		return fmt.Sprintf("pool of %d workers", s.Pool.Workers)
	case s.Step != nil:
		return "one worker"
	default:
		return "the MOCK backend: these numbers are about the scheduler, not a model"
	}
}

// totals turns the per-step means the server reports back into sums, so two
// snapshots can be subtracted to get one level in isolation.
func (s *stats) totals() (wall, forward, copyBack, sample, kernels float64, steps int64) {
	if s.Step == nil {
		return 0, 0, 0, 0, 0, 0
	}
	n := float64(s.Step.Steps)
	return s.Step.WallMS * n, s.Step.ForwardMS * n, s.Step.CopyMS * n, s.Step.SampleMS * n,
		s.Step.Kernels * n, s.Step.Steps
}

func main() {
	var (
		addr        = flag.String("addr", "http://127.0.0.1:8080", "server to measure")
		levels      = flag.String("concurrency", "1,2,4,8,16,32,64", "concurrency levels to sweep")
		perLevel    = flag.Int("requests", 64, "completed generations to collect at each level")
		maxTokens   = flag.Int("max-tokens", 100, "tokens per generation")
		temperature = flag.Float64("temperature", 0.8, "sampling temperature")
		svgDir      = flag.String("svg", "", "directory to write the README's charts into")
		// Open loop. The default sweep is closed -- n clients, each starting a new
		// request when its last one finishes -- and a closed loop cannot overload
		// anything, because the arrival rate is throttled by the completion rate.
		// Every tail this harness has ever printed is the tail of a system that
		// was never pushed. These two make it possible to push.
		arrivals = flag.String("arrivals", "",
			"open loop: comma-separated requests per second to offer, instead of -concurrency")
		forEach  = flag.Duration("for", 20*time.Second, "how long to hold each arrival rate")
		waitFlag = flag.Int("max-wait-ms", 0,
			"deadline to send with each request; 0 sends none and the server queues instead")
		sloFlag = flag.Float64("slo-ms", 100,
			"time to first token a request must beat to count towards goodput")
		repeat = flag.Int("repeat", 1,
			"how many times to measure each level; above one the table reports a median and a range")
		authToken = flag.String("auth-token", "", "bearer token; BRAID_AUTH_TOKEN works too")
		spread    = flag.Float64("spread", 0,
			"vary each generation's length by up to this share of -max-tokens, from 0 to 1")
		warmup = flag.Int("warmup", 4, "generations to run and throw away before measuring")
		// A table that nobody can trace is a claim. With these the run is a file
		// with its flags in it, and the table in the README is printed from the
		// file; a test holds the one to the other.
		jsonPath = flag.String("json", "", "file to record the run in")
		note     = flag.String("note", "", "what the file cannot find out for itself: the card, what else was running")
		render   = flag.String("render", "", "print the table of a run recorded with -json, and exit")
		// For the image's HEALTHCHECK, which has no shell and no curl to do this
		// with. It used to run this harness with -requests 0, and -requests below
		// the first concurrency level is an error, so the check could never pass.
		health = flag.Bool("health", false, "ask /readyz once and exit 0 if the server can take a request")
	)
	flag.Parse()

	if *render != "" {
		run, err := readRecord(*render)
		if err != nil {
			fatal("reading the run: %v", err)
		}
		fmt.Print(run.table())
		return
	}
	if *spread < 0 || *spread > 1 {
		fatal("-spread is a share, from 0 to 1, and not %g", *spread)
	}
	load := workload{
		maxTokens: *maxTokens, spread: *spread, temp: float32(*temperature), maxWaitMS: *waitFlag,
	}

	if *health {
		if err := checkHealth(&http.Client{Timeout: 2 * time.Second}, *addr); err != nil {
			fmt.Fprintf(os.Stderr, "unhealthy: %v\n", err)
			os.Exit(1)
		}
		return
	}

	if *authToken == "" {
		*authToken = os.Getenv("BRAID_AUTH_TOKEN")
	}
	client := newClient(*authToken)

	// Asked once, before anything is measured: a table is worth less to whoever
	// reads it later if it does not say what produced it.
	first, err := readStats(client, *addr)
	if err != nil {
		fatal("reading stats from %s: %v", *addr, err)
	}
	fmt.Printf("Answered by %s.\n\n", first.backend())

	for i := range *warmup {
		if s := generate(client, *addr, load, uint64(i), time.Now()); s.err != nil {
			fatal("warming up: %v", s.err)
		}
	}

	run := newRecord(first.backend(), *note, *sloFlag)
	var charted []level

	// Open loop, if asked for: arrivals at a fixed rate rather than a fixed
	// number of clients. It has its own table because the columns mean different
	// things -- the offered rate is the input and the completions are the output,
	// which is the reverse of the closed loop.
	if *arrivals != "" {
		run.Open = true
		runOpenLoop(client, *addr, *arrivals, *forEach, load, &run)
		run.save(*jsonPath)
		return
	}

	// The last columns decompose one step: forward is the model's kernels, copy
	// is pulling the result off the device, sample is the softmax and the draw,
	// and pipe is what is left of the wall clock once those are taken off --
	// two writes, two reads and the serialising at each end.
	fmt.Print(run.header())

	for _, field := range strings.Split(*levels, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(field))
		if err != nil || n < 1 {
			fatal("not a concurrency level: %q", field)
		}
		// With fewer requests than clients, the extra clients never get one and
		// the level silently measures a smaller number than the one it prints.
		// A row labelled 64 that was really 48 is worse than no row at all.
		if *perLevel < n {
			fatal("concurrency %d needs at least that many requests to reach it; -requests is %d",
				n, *perLevel)
		}

		// Repetitions, because one reading of a timing has no error bar and this
		// machine is demonstrably noisy: the same sweep run in the other
		// direction moves the busiest row by a quarter. A median with the range
		// beside it says what a single number cannot.
		reps := make([]level, 0, *repeat)
		for range *repeat {
			before, err := readStats(client, *addr)
			if err != nil {
				fatal("reading stats: %v", err)
			}

			start := time.Now()
			samples := sweep(client, *addr, n, *perLevel, load)
			elapsed := time.Since(start)

			after, err := readStats(client, *addr)
			if err != nil {
				fatal("reading stats: %v", err)
			}
			l := summarise(samples, before, after, elapsed, *sloFlag)
			l.Clients = n
			reps = append(reps, l)
		}
		run.Rows = append(run.Rows, reps)
		fmt.Print(run.row(reps))
		complain(reps)

		// The median repetition, for the charts. Picking the median rather than
		// averaging keeps every point on a curve from a run that actually
		// happened, so a knee cannot be an artefact of two runs blended.
		if *svgDir != "" {
			charted = append(charted, medianRep(reps))
		}
	}

	run.save(*jsonPath)
	if *svgDir != "" {
		if err := writeCharts(*svgDir, charted, *sloFlag); err != nil {
			fatal("writing charts: %v", err)
		}
		fmt.Printf("\ncharts written to %s\n", *svgDir)
	}
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

// medianRep is the repetition whose throughput is the median of the set.
func medianRep(reps []level) level {
	if len(reps) == 1 {
		return reps[0]
	}
	order := append([]level(nil), reps...)
	sort.Slice(order, func(i, j int) bool { return order[i].Rate < order[j].Rate })
	return order[len(order)/2]
}

// level is one measurement of one concurrency level, or of one arrival rate: the
// scalars a row is made of, kept per repetition so the table can show a median and
// a spread rather than whichever run happened to be last.
type level struct {
	// One of these is the question, depending on the loop. At overload the arrival
	// rate is the independent variable and the completed count is what depends on
	// it, which is the opposite of the closed loop's arrangement.
	Clients int     `json:"clients,omitempty"`
	Offered float64 `json:"offered_per_s,omitempty"`

	Sent      int `json:"sent"`
	Completed int `json:"completed"`
	// Refused is the 429s and Failed is everything else that did not complete. The
	// first is a server behaving under overload.
	Refused int `json:"refused"`
	Failed  int `json:"failed"`
	// Errors is what the failures said, and how many said it.
	Errors map[string]int `json:"errors,omitempty"`

	Steps     int64   `json:"steps"`
	MeanBatch float64 `json:"mean_batch"`
	Rate      float64 `json:"tokens_per_s"`
	// p99 and goodput: a p95 hides the shape of an overloaded server, and a
	// throughput figure that counts tokens nobody waited for is not the throughput
	// anybody is buying.
	Goodput float64 `json:"goodput_per_s"`
	TTFT50  float64 `json:"ttft_p50_ms"`
	TTFT95  float64 `json:"ttft_p95_ms"`
	TTFT99  float64 `json:"ttft_p99_ms"`
	// Gap95 is between one token of a sequence and its next, which is what a
	// reader sees as the speed of the text.
	Gap95 float64 `json:"token_gap_p95_ms"`
	// Late99 is how far behind its own schedule the harness ran. It is in the
	// latencies above already, since those start when a request was due; it is here
	// because past a few milliseconds the run is about this machine and not about
	// the server.
	Late99 float64 `json:"late_p99_ms"`

	// HasStep is whether the server could break a step down at all.
	HasStep bool    `json:"has_step"`
	Wall    float64 `json:"wall_ms,omitempty"`
	Forward float64 `json:"forward_ms,omitempty"`
	Copy    float64 `json:"copy_ms,omitempty"`
	Sample  float64 `json:"sample_ms,omitempty"`
	Pipe    float64 `json:"pipe_ms,omitempty"`
	Kernels float64 `json:"kernels,omitempty"`

	// The raw times behind the percentiles, for the charts: the distribution is
	// the thing a percentile is a summary of.
	ttfts []time.Duration
}

// sweep keeps n requests in flight until count of them have finished.
func sweep(client *http.Client, addr string, n, count int, load workload) []sample {
	work := make(chan int, count)
	for i := range count {
		work <- i
	}
	close(work)

	out := make([]sample, 0, count)
	var mu sync.Mutex
	var wg sync.WaitGroup

	for range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for seed := range work {
				s := generate(client, addr, load, uint64(seed), time.Now())
				mu.Lock()
				out = append(out, s)
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	return out
}

// newClient is the client every request goes through. The default transport keeps
// two idle connections to a host and closes the rest, so above two clients most
// requests began with a handshake and it was counted as the server's.
func newClient(token string) *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxIdleConns = 0 // no limit
	transport.MaxIdleConnsPerHost = 4096
	var next http.RoundTripper = transport
	if token != "" {
		next = bearer{token: token, next: next}
	}
	return &http.Client{Timeout: 10 * time.Minute, Transport: next}
}

// generate runs one request and times it, reading the stream token by token so
// that the first-token measurement is the client's, not the server's. The clock
// starts when the request was due, which for a closed loop is now.
func generate(client *http.Client, addr string, load workload, seed uint64, due time.Time) sample {
	late := time.Since(due)
	fields := map[string]any{
		"prompt":      "the engine ",
		"max_tokens":  load.tokens(seed),
		"temperature": load.temp,
		"seed":        seed,
	}
	if load.maxWaitMS > 0 {
		fields["max_wait_ms"] = load.maxWaitMS
	}
	body, _ := json.Marshal(fields)

	resp, err := client.Post(addr+"/v1/generate", "application/json", bytes.NewReader(body))
	if err != nil {
		return sample{late: late, err: err}
	}
	defer resp.Body.Close()
	// To the end whatever the answer was: a connection with something left in it
	// cannot be used again.
	defer io.Copy(io.Discard, resp.Body)

	switch resp.StatusCode {
	case http.StatusOK:
	case http.StatusTooManyRequests:
		return sample{late: late, err: errRefused}
	default:
		return sample{late: late, err: fmt.Errorf("http %d", resp.StatusCode)}
	}

	s := sample{late: late}
	var last time.Time
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var payload struct {
			ID    *int32 `json:"id"`
			Error string `json:"error"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &payload); err != nil {
			continue
		}
		if payload.Error != "" {
			s.err = fmt.Errorf("%s", payload.Error)
			break
		}
		// By its id and not by its text: a token that is part of a character has
		// none to show yet, and the done event is not one.
		if payload.ID == nil {
			continue
		}
		now := time.Now()
		if s.toks == 0 {
			s.ttft = now.Sub(due)
		} else {
			s.gaps = append(s.gaps, now.Sub(last))
		}
		last = now
		s.toks++
	}
	if err := scanner.Err(); err != nil && s.err == nil {
		s.err = err
	}
	s.total = time.Since(due)
	return s
}

func summarise(samples []sample, before, after stats, elapsed time.Duration, sloMS float64) level {
	ttfts := make([]time.Duration, 0, len(samples))
	late := make([]time.Duration, 0, len(samples))
	var gaps []time.Duration
	out := level{Sent: len(samples)}
	var tokens int
	for _, s := range samples {
		late = append(late, s.late)
		switch {
		case errors.Is(s.err, errRefused):
			out.Refused++
			continue
		case s.err != nil || s.toks == 0:
			out.Failed++
			if out.Errors == nil {
				out.Errors = map[string]int{}
			}
			out.Errors[reason(s.err)]++
			continue
		}
		out.Completed++
		tokens += s.toks
		ttfts = append(ttfts, s.ttft)
		gaps = append(gaps, s.gaps...)
	}

	out.Steps = after.Scheduler.Steps - before.Scheduler.Steps
	if out.Steps > 0 {
		out.MeanBatch = float64(after.Scheduler.Advanced-before.Scheduler.Advanced) /
			float64(out.Steps)
	}
	out.Rate = float64(tokens) / elapsed.Seconds()
	out.TTFT50 = pctMS(ttfts, 50)
	out.TTFT95 = pctMS(ttfts, 95)
	out.TTFT99 = pctMS(ttfts, 99)
	out.Gap95 = pctMS(gaps, 95)
	out.Late99 = pctMS(late, 99)

	// Goodput: the tokens that arrived inside the deadline, over the whole
	// wall clock. A server past its knee keeps producing tokens at a fine rate
	// while serving nobody in time, and the plain figure cannot tell the two
	// apart.
	var inTime int
	for _, s := range samples {
		if s.err != nil || s.toks == 0 {
			continue
		}
		if float64(s.ttft.Microseconds())/1000 <= sloMS {
			inTime += s.toks
		}
	}
	out.Goodput = float64(inTime) / elapsed.Seconds()
	out.ttfts = ttfts

	wallA, fwdA, copyA, sampA, kernA, stepsA := after.totals()
	wallB, fwdB, copyB, sampB, kernB, stepsB := before.totals()
	if n := stepsA - stepsB; n > 0 {
		d := float64(n)
		out.HasStep = true
		out.Wall = (wallA - wallB) / d
		out.Forward = (fwdA - fwdB) / d
		out.Copy = (copyA - copyB) / d
		out.Sample = (sampA - sampB) / d
		out.Pipe = ((wallA - fwdA - copyA - sampA) - (wallB - fwdB - copyB - sampB)) / d
		out.Kernels = (kernA - kernB) / d
	}
	return out
}

// reason is the bottom of an error, without the addresses that the layers above it
// add and that make every one of them different.
func reason(err error) string {
	if err == nil {
		return "the stream ended without a token"
	}
	for {
		inner := errors.Unwrap(err)
		if inner == nil {
			return err.Error()
		}
		err = inner
	}
}

// pctMS is the nearest-rank percentile in milliseconds: the smallest
// observation at or above the given share of the sorted sample. No
// interpolation, because interpolating between two measurements invents a third
// that nobody observed.
func pctMS(ds []time.Duration, p int) float64 {
	if len(ds) == 0 {
		return 0
	}
	sorted := append([]time.Duration(nil), ds...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })

	rank := (p*len(sorted) + 99) / 100 // ceil(p/100 * n)
	if rank < 1 {
		rank = 1
	}
	return float64(sorted[rank-1].Microseconds()) / 1000
}

func readStats(client *http.Client, addr string) (stats, error) {
	resp, err := client.Get(addr + "/stats")
	if err != nil {
		return stats{}, err
	}
	defer resp.Body.Close()

	// Before decoding. An error body is valid JSON that fills in nothing, so a 401
	// used to read as a server with all its counters at zero.
	if resp.StatusCode != http.StatusOK {
		if resp.StatusCode == http.StatusUnauthorized {
			return stats{}, fmt.Errorf("http %d from /stats: set BRAID_AUTH_TOKEN", resp.StatusCode)
		}
		return stats{}, fmt.Errorf("http %d from /stats", resp.StatusCode)
	}

	var s stats
	err = json.NewDecoder(resp.Body).Decode(&s)
	return s, err
}

// checkHealth asks once whether a request sent now would be served. Docker has one
// health and not two, and what waits on it -- a compose file's depends_on, a load
// balancer -- wants this one: the process that answers /healthz is up from the
// first second, model or no model.
func checkHealth(client *http.Client, addr string) error {
	resp, err := client.Get(addr + "/readyz")
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("http %d from /readyz", resp.StatusCode)
	}
	return nil
}

// bearer adds the token to every request the harness makes, so that the sweep,
// the open loop and the stats reads cannot disagree about whether they have one.
type bearer struct {
	token string
	next  http.RoundTripper
}

func (b bearer) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("Authorization", "Bearer "+b.token)
	return b.next.RoundTrip(r)
}
