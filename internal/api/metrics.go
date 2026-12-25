package api

import (
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/DanielPastor05/braid/internal/backend"
	"github.com/DanielPastor05/braid/internal/sched"
)

// The Prometheus text format, written by hand.
//
// The client library would be one dependency, and go.mod has none -- which is a
// decision this project has kept through an HTTP server, streaming, percentiles
// and a process pool, and is not worth spending on a format that is four lines
// of specification: a HELP line, a TYPE line, and `name{labels} value` per
// sample. Nothing here needs a registry, because there is exactly one scheduler
// and it already keeps the counters.
//
// What is deliberately *not* exported: the percentiles from /stats. Prometheus
// cannot aggregate a pre-computed quantile -- averaging two p99s gives a number
// that is not a percentile of anything -- so exporting them would produce
// dashboards that are wrong in a way nobody notices. The histograms below are the
// form that does aggregate, and /stats keeps the exact percentiles for a human
// reading one server.
func (s *Server) metrics(w http.ResponseWriter, _ *http.Request) {
	var b strings.Builder
	snap := s.sched.Stats()

	counter := func(name, help string, value int64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s counter\n%s %d\n", name, help, name, name, value)
	}
	gauge := func(name, help string, value float64) {
		fmt.Fprintf(&b, "# HELP %s %s\n# TYPE %s gauge\n%s %g\n", name, help, name, name, value)
	}

	counter("braid_requests_accepted_total", "Requests admitted to the queue.", snap.Queued)
	counter("braid_requests_completed_total", "Requests that generated every token asked for.", snap.Completed)
	counter("braid_requests_failed_total", "Requests that ended early, including cancellations.", snap.Failed)
	counter("braid_requests_rejected_total", "Requests refused because the queue was full.", snap.Rejected)
	counter("braid_requests_expired_total", "Requests whose deadline passed before they started.", snap.Expired)
	counter("braid_steps_total", "Forward passes.", snap.Steps)
	counter("braid_step_errors_total", "Forward passes the backend refused.", snap.StepErrors)
	counter("braid_sequences_advanced_total", "Sequences advanced, summed over steps.", snap.Advanced)
	counter("braid_tokens_total", "Tokens generated.", snap.Tokens)

	// How much work there is, as opposed to how much there has been. The first is
	// the one to scale on.
	gauge("braid_requests_waiting", "Requests accepted and not started.", float64(snap.Waiting))
	gauge("braid_requests_running", "Requests in the batch.", float64(snap.Running))

	waits := s.sched.Latencies()
	writeHistogram(&b, "braid_queue_seconds",
		"Time in the queue, of every request that left it, to start or not.", &waits.Queue)
	writeHistogram(&b, "braid_first_token_seconds",
		"Time from being accepted to the first token.", &waits.FirstToken)
	writeHistogram(&b, "braid_between_tokens_seconds",
		"Time between one token of a request and the next.", &waits.BetweenTokens)
	writeHistogram(&b, "braid_request_seconds",
		"Time from being accepted to the last token, of requests that got it.", &waits.Request)

	// The one number that says whether any of this worked. At 1.0 the server is
	// doing what serving one request at a time does, with more code.
	gauge("braid_mean_batch", "Sequences advanced per forward pass.", snap.MeanBatch)
	gauge("braid_mean_width", "Positions a step ran over: the longest sequence in it.", snap.MeanWidth)
	// Not a performance metric. It is the fraction of steps a position-keyed
	// key/value cache could serve at all, and it is why the cache this server
	// does have is indexed by slot instead.
	gauge("braid_aligned_step_share", "Steps whose sequences were all the same length.", snap.AlignedShare)

	// The ratio of these two is what -kv-budget-mb buys or gives up. With a slot
	// per row of the batch the second stays at zero and the free list can never
	// empty; with a smaller budget it rises, and those sequences are served by
	// recomputing rather than refused -- slower, and identical, because the whole
	// window goes to the worker every step either way.
	//
	// So alert on the ratio when the budget is deliberately small, and on any
	// movement at all when it is not: at a slot per row, non-zero means the free
	// list is leaking and sequences are quietly recomputing what they could have
	// had.
	//
	// That is only half the failure, and it is the harmless half. These two
	// notice a free list that *shrinks*. A list that *grows* is invisible to
	// them -- everybody still gets a slot, uncached stays at zero -- and it
	// means the same row was handed to several live sequences at once, which is
	// not slower output but wrong output. That bug shipped here. The gauge below
	// is the one that would have shown it.
	counter("braid_sequences_cached_total", "Sequences admitted with a cache slot.", snap.Cached)
	counter("braid_sequences_uncached_total",
		"Sequences admitted without a cache slot, and served by recomputing.", snap.Uncached)

	// Free plus live equals the number of slots that exist, always. So the alert
	// is an equality rather than a threshold -- `braid_free_cache_slots >
	// braid_cache_slots` is not a busy server, it is a bug -- and the total is
	// exported beside it so the condition can be written without knowing how
	// this server was configured.
	gauge("braid_free_cache_slots", "Cache slots not held by any sequence right now.",
		float64(snap.FreeSlots))
	gauge("braid_cache_slots", "Cache slots that exist.", float64(snap.CacheSlots))

	if t, ok := s.backend.(timed); ok {
		writeStepTimings(&b, t.Timings())
	}
	if p, ok := s.backend.(pooled); ok {
		stats := p.PoolStats()
		gauge("braid_workers_live", "Worker processes answering.", float64(stats.Live))
		gauge("braid_workers_configured", "Worker processes the pool was asked for.", float64(stats.Workers))
		counter("braid_worker_deaths_total", "Workers that stopped answering.", stats.Deaths)
		counter("braid_worker_failovers_total", "Steps retried on another worker.", stats.Failovers)
		counter("braid_worker_restarts_total", "Workers replaced after dying.", stats.Restarts)
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(b.String()))
}

// writeStepTimings exports where the steps' time went, as totals: a rate of one
// over a rate of another is the mean over whatever window was asked about, and it
// can be summed over servers first. /stats has the means since start.
func writeStepTimings(b *strings.Builder, t backend.Timings) {
	counter := func(name, help string, value float64) {
		fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s counter\n%s %g\n", name, help, name, name, value)
	}
	counter("braid_worker_steps_total", "Steps a worker answered, which the totals below are over.",
		float64(t.Steps))
	// The phases are the worker's own account and this is the wall clock around the
	// call, so what is missing from their sum is the process boundary: two writes,
	// two reads and the serialising at each end.
	counter("braid_step_wall_seconds_total", "Wall time of those steps, seen from the server.",
		t.Wall.Seconds())

	const phases = "braid_step_phase_seconds_total"
	fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s counter\n", phases,
		"Time in each phase of those steps, seen from the worker.", phases)
	for _, p := range []struct {
		name  string
		spent time.Duration
	}{
		{"build", t.Build}, {"forward", t.Forward}, {"copy", t.Copy}, {"sample", t.Sample},
	} {
		fmt.Fprintf(b, "%s{phase=%q} %g\n", phases, p.name, p.spent.Seconds())
	}

	counter("braid_kernels_total", "CUDA kernels launched.", float64(t.Kernels))
	counter("braid_copies_to_device_total", "Host-to-device copies.", float64(t.ToDevice))
	counter("braid_copies_to_host_total", "Device-to-host copies.", float64(t.ToHost))
	// One per sequence is what admission costs. More than that is a cache being
	// thrown away.
	counter("braid_cache_refills_total", "Rows whose cache was rebuilt from their window.", float64(t.Refills))
}

func writeHistogram(b *strings.Builder, name, help string, h *sched.Histogram) {
	snap := h.Snapshot()
	fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
	for i, bound := range snap.Bounds {
		fmt.Fprintf(b, "%s_bucket{le=\"%g\"} %d\n", name, bound, snap.Cumulative[i])
	}
	fmt.Fprintf(b, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %g\n%s_count %d\n",
		name, snap.Count, name, snap.Sum, name, snap.Count)
}
