package backend

import (
	"fmt"
	"testing"
)

// TestBatchInvarianceDivergenceRate measures the thing the other invariance
// tests assert.
//
// Those run one request alone, run it again in company, and compare the text.
// One comparison, one seed, one batch size: a single sample of a property that
// is stochastic by nature, and a pass says only that it did not happen that
// time. This asks how often it happens instead.
//
// The mechanism it is looking for is not a scheduler bug -- the scheduler
// cannot mix rows, and TestBatchingDoesNotChangeOutput holds it to that on a
// backend where the answer is a hash. It is arithmetic. A batch of n is a
// different matrix product from a batch of one, the engine picks its matmul
// kernel from `rows = n * 64` with a cut at 128, and the sampler walks an
// inverse CDF: a last-bit difference near a boundary flips the token, and from
// there two identical requests part.
//
// So: the same window and the same seed, sampled alone and then as one row of a
// batch of n, many times, counting disagreements. The number that comes out is
// what docs/isolation.md is entitled to claim.
//
// BRAID_DIVERGENCE_TRIALS sets the trials per batch size. The default keeps the test
// to a few minutes, is the smallest that forgives one flipped token under the ceiling
// below, and is far too small to quote. The figure in the docs was taken at a much
// larger one, which the log line records.
func TestBatchInvarianceDivergenceRate(t *testing.T) {
	trials := countFromEnv(t, "BRAID_DIVERGENCE_TRIALS", 100)
	for _, mode := range invarianceModes {
		t.Run(mode.name, func(t *testing.T) {
			tr := newTrial(t, mode.cached, false)
			t.Logf("%d trials per batch size, %d-symbol alphabet, rows of up to %d",
				trials, tr.w.VocabSize(), tr.longest)
			t.Logf("%6s | %10s | %s", "batch", "diverged", "rate")

			var worst float64
			for _, n := range []int{2, 4, 8, 16, largestBatch} {
				tr.reseed(n, 0x9E3779B97F4A7C15)
				diverged := 0
				for range trials {
					if alone, together := tr.take(t, n); together.id != alone.id {
						diverged++
					}
				}
				rate := float64(diverged) / float64(trials)
				worst = max(worst, rate)
				t.Logf("%6d | %10s | %.4f%%", n, fmt.Sprintf("%d/%d", diverged, trials), rate*100)
			}

			// The assertion is a ceiling, not a claim of zero. Zero is what has been
			// observed and it is not what is guaranteed -- nothing in the engine
			// promises the same reduction order at two batch sizes, and a test that
			// demanded it would be asserting a property the code does not have. A
			// rate that climbs past a percent means something changed that is worth
			// looking at, and that is what this is for.
			if worst > 0.01 {
				t.Errorf("worst divergence rate %.4f%% across batch sizes: sequences are being "+
					"measurably changed by their neighbours", worst*100)
			}
		})
	}
}
