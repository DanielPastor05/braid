package sched

import (
	"sync/atomic"
	"time"
)

// histogramBounds are the upper edges of the buckets, in seconds, and every
// histogram here shares them. They run from half a millisecond, because a gap
// between tokens is a few, to a minute, because a queue has no natural end. The
// steps are roughly twice the last, so a quantile read off them is right to within
// that; the exact percentiles of one server are in /stats.
var histogramBounds = [...]float64{
	0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60,
}

// Histogram counts durations by size.
//
// It is here beside the percentiles in latency.go because the two answer different
// people. A percentile cannot be aggregated -- the mean of two servers' p99s is
// not a p99 of anything -- and a histogram can: the buckets of any number of
// servers, over any stretch of time, simply add.
//
// Observing is two atomic adds and no allocation, since the loop does it for every
// token.
type Histogram struct {
	buckets [len(histogramBounds) + 1]atomic.Int64
	nanos   atomic.Int64
}

func (h *Histogram) observe(d time.Duration) {
	i, seconds := 0, d.Seconds()
	for i < len(histogramBounds) && seconds > histogramBounds[i] {
		i++
	}
	h.buckets[i].Add(1)
	h.nanos.Add(int64(d))
}

// HistogramSnapshot is a Histogram at one instant. Cumulative[i] is how many
// observations were at or below Bounds[i], and Count is all of them.
type HistogramSnapshot struct {
	Bounds     []float64
	Cumulative []int64
	Count      int64
	Sum        float64 // seconds
}

// Snapshot reads the buckets one after another, like Stats. Count is their total
// rather than a counter of its own, so the two cannot disagree.
func (h *Histogram) Snapshot() HistogramSnapshot {
	snap := HistogramSnapshot{
		Bounds:     histogramBounds[:],
		Cumulative: make([]int64, len(histogramBounds)),
		Sum:        time.Duration(h.nanos.Load()).Seconds(),
	}
	for i := range h.buckets {
		snap.Count += h.buckets[i].Load()
		if i < len(snap.Cumulative) {
			snap.Cumulative[i] = snap.Count
		}
	}
	return snap
}

// Latencies are the four waits a caller can be made to sit through.
type Latencies struct {
	// Queue is from being accepted to leaving the queue, whichever way: the ones
	// who gave up waited too, and leaving them out would make a server look better
	// the worse it got.
	Queue Histogram
	// FirstToken is from being accepted to the first token.
	FirstToken Histogram
	// BetweenTokens is each gap after that. It is what a reader feels as the speed
	// of the text, and a long prompt arriving in the batch shows up here and
	// nowhere else.
	BetweenTokens Histogram
	// Request is from being accepted to the last token, for the ones that got it.
	Request Histogram
}

// Latencies are totals since start, for an exporter.
func (s *Scheduler) Latencies() *Latencies { return &s.waits }
