package backend

import (
	"math"
	"testing"
)

// How far apart are the logits, rather than how often does the token change?
//
// TestBatchInvarianceDivergenceRate compares the sampled *token*, and that has a
// blind spot worth naming: the sampler walks an inverse CDF, so a difference in
// the last bits only changes the answer when it happens to fall across a
// boundary. Counting flipped tokens therefore measures the probability that the
// noise mattered, which depends on the shape of the distribution, and not the
// noise. A model with a confident peak would report zero divergences while
// carrying any amount of arithmetic drift underneath.
//
// This measures the drift. Same window, same seed, alone and then as one row of
// a batch of n, comparing every logit of the sampled row.
//
// Both numbers are worth having and they answer different questions. The token
// rate is what a caller experiences. This is what the arithmetic is doing, and
// it is the one that would move first if a change to the engine's dispatch or
// this server's batching started costing precision.
func TestBatchInvarianceLogitDrift(t *testing.T) {
	trials := countFromEnv(t, "BRAID_DRIFT_TRIALS", 40)
	for _, mode := range invarianceModes {
		t.Run(mode.name, func(t *testing.T) {
			tr := newTrial(t, mode.cached, true)
			t.Logf("%d trials per batch size, %d-symbol alphabet, rows of up to %d",
				trials, tr.w.VocabSize(), tr.longest)
			t.Logf("%6s | %12s | %12s | %s", "batch", "max abs", "max rel", "tokens differing")

			var worst float64
			for _, n := range []int{2, 4, 8, 16, largestBatch} {
				tr.reseed(n, 0x5DEECE66D)
				var maxAbs, maxRel float64
				differing := 0
				for range trials {
					alone, together := tr.take(t, n)
					if len(alone.logits) == 0 || len(alone.logits) != len(together.logits) {
						t.Fatalf("%d logits alone and %d together: EmitLogits did not reach the worker",
							len(alone.logits), len(together.logits))
					}
					if together.id != alone.id {
						differing++
					}
					for i, want := range alone.logits {
						diff := math.Abs(float64(want - together.logits[i]))
						maxAbs = max(maxAbs, diff)
						// Relative to the magnitude, floored at one, so a logit near
						// zero does not turn a tiny absolute difference into a huge
						// ratio and dominate the number.
						maxRel = max(maxRel, diff/max(1, math.Abs(float64(want))))
					}
				}
				worst = max(worst, maxRel)
				t.Logf("%6d | %12.3e | %12.3e | %d/%d", n, maxAbs, maxRel, differing, trials)
			}

			// A ceiling, not an equality. float32 carries about 1e-7 of relative
			// precision, and two different matmul shapes accumulate differently
			// across six blocks, so some drift is arithmetic and not a bug. What this
			// catches is drift large enough to be a bug: a wrong reduction, a stale
			// buffer, a changed dispatch that quietly rounds worse.
			const ceiling = 1e-3
			if worst > ceiling {
				t.Errorf("logits drift by %.3e relative between a sequence alone and in a batch, "+
					"ceiling %.0e -- that is too far to be rounding", worst, ceiling)
			}
		})
	}
}
