package sched

import (
	"testing"
	"time"
)

// TestAnObservationLandsInItsBucket: a bound belongs to the bucket it closes, and
// what is above the last one is counted and not lost.
func TestAnObservationLandsInItsBucket(t *testing.T) {
	var h Histogram
	for _, d := range []time.Duration{0, time.Millisecond, time.Millisecond + 1, 3 * time.Millisecond, time.Hour} {
		h.observe(d)
	}
	snap := h.Snapshot()

	at := func(bound float64) int64 {
		for i, b := range snap.Bounds {
			if b == bound {
				return snap.Cumulative[i]
			}
		}
		t.Fatalf("there is no bucket at %g", bound)
		return 0
	}
	if n := at(0.001); n != 2 {
		t.Errorf("%d observations at or below a millisecond, want 2", n)
	}
	if n := at(0.0025); n != 3 {
		t.Errorf("%d observations at or below 2.5 ms, want 3", n)
	}
	if last := snap.Cumulative[len(snap.Cumulative)-1]; last != 4 {
		t.Errorf("%d observations under the last bound, want all but the hour", last)
	}
	if snap.Count != 5 {
		t.Errorf("%d observations in all, want 5", snap.Count)
	}
	if want := 3600.005; snap.Sum < want-1e-6 || snap.Sum > want+1e-6 {
		t.Errorf("the sum is %g s, want %g", snap.Sum, want)
	}
}
