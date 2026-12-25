# What one request may do to another

## The property that makes it correct, and how far it goes

Two claims live here and they are not equally strong. Keeping them apart is the
point of this section.

**The scheduler guarantees isolation.** Each sequence carries its own history,
its own temperature and its own seed, and the sampler is a fresh
`mt19937_64(seed)` per row. The one thing rows share is the worker's
[cache](kv-cache.md#how-it-works-now), where a slot is used again once the sequence that
filled it has gone, and a row is served from a slot only when the slot carries that
sequence's number. This paragraph used to say that no row could read another's state.
Until the slots had numbers on them,
[one could](postmortems.md#and-the-same-slot-one-owner-later).

**The arithmetic does not guarantee bit-identical logits.** A batch of *n* is a
different matrix product from a batch of one, the engine picks its matmul kernel
from the row count, and the sampler walks an inverse CDF — so a one-ULP
difference near a boundary flips a token and from there the sequences part.

So: **isolation is guaranteed, identity is measured.**

`TestBatchInvarianceDivergenceRate` measures it. The same window and the same
seed, sampled alone and then as one row of a batch of *n*, with the row's
position, its neighbours **and every row's length** redrawn every trial — so
what is measured is the batch rather than one arrangement of it, and rows that
sample at different positions are part of the arrangement.

That test got harder to pass than it looks, after the step
[narrowed to its longest row](step-cost.md#the-two-hundred-and-fifteen-positions-nobody-read).
A row used to be 256 positions wide whoever it sat next to. Now its width is the
batch's maximum, so **the shape of the tensor a sequence is computed in depends
on its neighbours' lengths** — the row runs at its own width alone and at
somebody else's in company, which is a different matmul and can be a different
kernel. The rate below was re-measured after that change, and it did not move.

| batch | trials | diverged |
|---|---|---|
| 2 | 5 000 | 0 |
| 4 | 5 000 | 0 |
| 8 | 5 000 | 0 |
| 16 | 5 000 | 0 |
| 32 | 5 000 | 0 |

**That was measured with the cache off**, which is not how the server runs. The test now
does every size both ways, and on an RTX 5070 Ti Laptop, through the cache, with rows of
up to 128 positions:

| batch | trials | diverged |
|---|---|---|
| 2 | 1 000 | 0 |
| 4 | 1 000 | 0 |
| 8 | 1 000 | 0 |
| 16 | 1 000 | 0 |
| 32 | 1 000 | 0 |

The default run, a hundred trials a size with rows of up to the whole context, found none
either way.

Zero observations is not a rate of zero. By the rule of three, 0 in 5 000 leaves room for
one token in seventeen hundred through the cache, and 0 in 25 000 without it puts
the 95% upper bound at **1.2 × 10⁻⁴** — about one flipped token in eight
thousand at worst, and possibly none at all. Raise `BRAID_DIVERGENCE_TRIALS` and
the bound tightens; the run of 25 000 took sixteen minutes.

The test asserts a **ceiling of 1%**, not zero, deliberately. Nothing in the
engine promises the same reduction order at two batch sizes, so a test demanding
identity would assert a property the code does not have and would eventually
fail for being right. What it catches is the rate climbing.

### A zero that was hiding its own denominator

Counting flipped tokens has a blind spot, and it took a while to see it. The
sampler walks an inverse CDF, so a difference in the last bits only changes the
answer when it happens to fall across a boundary. **Counting flipped tokens
therefore measures the probability that the noise mattered — which depends on the
shape of the distribution — and not the noise.** A model with a confident peak
would report zero divergences while carrying any amount of drift underneath.

So the logits get compared too. Same window, same seed, alone and then as one row
of a batch of *n*, every logit of the sampled row:

| batch | max absolute | max relative | tokens differing |
|---|---|---|---|
| 2 | 1.907e-05 | 1.517e-05 | 0/40 |
| 4 | 1.717e-05 | 1.281e-05 | 0/40 |
| 8 | 2.766e-05 | 2.110e-05 | 0/40 |
| 16 | 1.481e-05 | 1.481e-05 | 0/40 |
| 32 | 1.955e-05 | 1.943e-05 | 0/40 |

Also with the cache off. Through it, on the 5070 Ti, 200 trials a size with rows
of up to 128 positions:

| batch | max absolute | max relative | tokens differing |
|---|---|---|---|
| 2 | 2.575e-05 | 2.345e-05 | 0/200 |
| 4 | 2.003e-05 | 1.630e-05 | 0/200 |
| 8 | 1.335e-05 | 8.166e-06 | 0/200 |
| 16 | 1.383e-05 | 1.043e-05 | 0/200 |
| 32 | 1.335e-05 | 8.315e-06 | 0/200 |

On a CPU the two agree to the last bit in both, which says that the bookkeeping is right
and nothing about the kernels.

**About 2 × 10⁻⁵ relative, and it does not grow with the batch.** That is a
better statement about invariance than a count of zero, and it explains the zero:
float32 carries about 1e-7 of relative precision, six blocks of differently
shaped matmuls accumulate it, and the result is a gap far narrower than the
distance between the top two logits — so the CDF boundary is rarely anywhere
near.

Getting the logits out is a diagnostic and not a protocol change:
`BRAID_EMIT_LOGITS` makes the worker append the sampled rows after the timings.
Serving does not want them — *n* × vocab floats a step that nobody reads — so it
costs the hot path nothing and stays off.

`TestBatchingDoesNotChangeOutput` is isolation against the mock, whose
next token is a hash of the sequence's real ids and its length: bit-exact by
construction, and it catches every scheduler bug — a crossed row, a window built
from the wrong end, the wrong sequence advanced. It deliberately does *not* hash
the padding, for the same reason the model cannot see it: a mock that hashed the
whole row would go on passing if the length were ever threaded through wrong.

Both tests also assert the sequences really did share steps. An earlier version
of the second passed while batching nothing at all: the backend was fast enough
that each request finished before the next arrived, mean batch 1.00, invariant
trivially satisfied, nothing proved.
