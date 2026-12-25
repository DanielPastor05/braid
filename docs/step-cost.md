# What a step costs, and what it was spending it on

Unless a table says otherwise, the figures here were measured on one desk: an RTX
3060 Ti, CUDA 13.3, the 10 759 058-parameter model. They predate protocol BRD8, which
changed how the worker uses its cache, and have not been taken again since. Each section is the state of things when it was written, and
[batching.md](batching.md) has the latest sweep.

## The two hundred and fifteen positions nobody read

[The sweep](batching.md#what-batching-buys-and-where-it-stops-paying) used to end at 354 tokens/s.
Most of the difference is one change, and it is not a clever one.

The model's context was 256 ids then, so the scheduler handed the worker a 256-id window
per sequence. A sequence is almost never 256 ids long: the load harness sends an
eleven-character prompt and asks for thirty tokens, so a row grows from 11 to 41
and the server's `mean_width` over a whole sweep is **29**. **The worker computed
all 256 positions anyway** — for every row, on every step — and then read one row
of the result per sequence.

Now a step runs at the width of its longest row. The rest was padding, and its
logits went nowhere.

| clients | before | after | |
|---|---|---|---|
| 1 | 146 | 183 | 1.25x |
| 2 | 211 | 268 | 1.27x |
| 4 | 293 | 657 | 2.24x |
| 8 | 340 | 1 119 | 3.29x |
| 16 | 346 | 1 736 | 5.02x |
| 32 | 373 | 2 194 | **5.88x** |

Same configuration both ways, 96 generations of 30 tokens, median of three. The
forward at a batch of thirty-two goes from 78.95 ms to 12.61 ms in that pair, and
to 12.15 in the wider sweep of the time.

**A shorter row is still correct at the batch's width.** Its own padding sits
between its length and the width, and the causal mask at the position being
sampled — `length-1` — reaches only `0..length-1`, which is all real ids. So the
width can be the maximum rather than something every row has to agree on, which
is what makes this usable at all under continuous batching.

**It was only possible because the padding moved.** With the padding at the front
the real ids were at the *end* of the row and there was no prefix to narrow to;
[the fix that put them at the front](postmortems.md#the-bug-no-number-could-have-shown-me) was
a correctness fix, and this fell out of it a day later.

One more thing came back with it. At one and two clients a step now launches
**140 kernels where a 256-wide step launched 176**: a narrow step is small work,
and the engine keeps small work on the CPU on purpose. That is the same dispatch
threshold this project [moved three times upstream](#what-the-small-model-was-hiding)
and then declared inert, arriving from the other direction — not because the
model is small, but because the step got small.

## The thresholds came back to life, on the wrong side

The engine keeps small work on the CPU on purpose. Three size floors decide:
`ENGINE_CUDA_MIN_FLOPS` for matmuls, `ENGINE_CUDA_MIN_ELEMENTS` for elementwise
operations, `ENGINE_CUDA_MIN_LAYERNORM` for normalisations. This project
[moved the first and made the third settable](#what-the-small-model-was-hiding),
three merged pull requests, and then a bigger model made all of them inert and
the section about it said so.

Not computing the padding undid that. A step at a batch of one over the
twenty-nine positions this actually serves is 11 136 elements, which is under
both remaining floors — so **every residual add and every normalisation went back
to the host, one PCIe round trip at a time.** The kernel count in the table above
said it out loud: 140 at one client where a wide step launched 176.

Three interleaved passes over the decode benchmark, then the server asked
directly:

| clients | as it shipped | both floors lowered | |
|---|---|---|---|
| 1 | 207 tok/s | **343** | 1.66x |
| 2 | 300 | **627** | 2.09x |
| 4 | 704 | 774 | 1.10x |
| 8 | 1 246 | 1 222 | — |
| 16 | 1 928 | 1 898 | — |
| 32 | 2 462 | 2 522 | — |
| 64 | 2 519 | 2 600 | — |

**1.66x at one client, 2.09x at two, and a wash from four upward** — the rows
where it does nothing are the rows where the batch was already big enough to
clear the floors on its own. The kernel count went flat at 177 everywhere, and stayed
there until [the cache](kv-cache.md) gave some steps a prefill to do as well.

Both defaults are now 1. There is one case it costs: below about four rows in the
batch — a one-token prompt served alone — it is roughly 40% worse, because
pushing 384 floats to the card is not worth the trip. That case does not occur in
serving, and it is why these are flags rather than constants.

**Note what this reverses.** An earlier sweep, on the 172 728-parameter model,
found that lowering these to 1 was *slightly worse*, and this page said so. It
was, then. The regime has changed twice since — a bigger model, then a narrower
step — and the floors have been right, then irrelevant, then wrong, without
anybody touching them. A threshold is a claim about the size of the work, and the
work here has changed size three times.

## What the small model was hiding

This repository spent most of its life serving a model of **172 728**
parameters over a 64-id context, and almost everything it concluded from that
was about the harness rather than about serving.

Every figure in the right-hand column was taken at the full 256-position width,
because that is what a step was when this was written. Most have moved again since, for
reasons that have nothing to do with the model: [the padding](#the-two-hundred-and-fifteen-positions-nobody-read)
and [the cache](kv-cache.md). [batching.md](batching.md) has where they are now.

| | 172 728 params, 64 ctx | 10 758 289 params, 256 ctx |
|---|---|---|
| what batching buys | **7.5x** | **2.5x** |
| where throughput saturates | 32 clients | **16 clients** |
| forward, batch 1 -> 12 | 0.77 -> ~1.0 ms | **6.81 -> 30.36 ms** |
| kernels per step | 0 to 60, discontinuous | **176, flat** |
| PCIe crossings per step | 5 each way below batch 6 | **1 each way, always** |
| the pipe, batch 32 | 0.68 ms, 12% of a step | **below the noise floor** |
| engine CUDA thresholds | two of them had to be moved | **both inert**, until [they were not](#the-thresholds-came-back-to-life-on-the-wrong-side) |

Read the third row first. The old forward went from 0.77 ms at a batch of one
to about 1.0 ms at twelve: **nearly flat**, because there was not enough
arithmetic in a 172 728-parameter model for the batch size to matter. Every
millisecond was launch overhead, transfer and dispatch. The new one goes from
6.81 to 30.36 over the same range - about 4.5 ms of fixed cost and 2.15 ms per
additional sequence - which is a GPU doing work.

Everything else in the table follows from that one fact:

**The 7.5x was mostly an artifact.** Batching amortises fixed cost. When almost
all of a step *is* fixed cost, batching looks spectacular. Give the GPU real
work and the honest number was 2.5x - and it took a second look at what a step
was actually computing to find the rest.

**Both engine thresholds became inert**, and that took three merged pull
requests to discover was necessary and one bigger model to discover was
temporary. `ENGINE_CUDA_MIN_FLOPS` kept a batch of one entirely on the CPU:
zero kernels, at a threshold of 4.2 MFLOP against a feed-forward of 2.4. At 384
wide over 256 positions that same matmul is 302 MFLOP, which clears it seventy
times over. `ENGINE_CUDA_MIN_LAYERNORM` refused every LayerNorm below a batch of
six, forcing five PCIe crossings a step. Its input went from n x 6 144 elements
to n x 98 304, which clears the floor at a batch of one.

The measurement above was taken **with the engine's own defaults**, no flags:
176 kernels and one crossing each way at every batch size from one to twelve. No
discontinuity anywhere.

**None of that work was wrong** - the thresholds really were miscalibrated for
serving, the pull requests are still merged and still help a small model. What
was wrong was believing the numbers described inference rather than describing a
model too small to be inferred from. The fix was not a better measurement. It
was a bigger model.

And the thresholds did not stay inert: a step narrowed to its longest row is
small work again, so at one and two clients the engine kept part of it on the
CPU and the count dropped to 140. The three pull requests went from necessary to
moot to load-bearing, without anybody touching them.

### And the pipe went under the noise, and came back

The process boundary cost 0.68 ms at a batch of thirty-two on the small model,
12% of a step. The subtraction that measures it is the wall clock minus what the
worker reports of itself, so it has no resolution of its own: on the big model it
went **negative** at small batches, -0.03 ms at one and -0.21 ms at eight, which
is two clocks disagreeing by a fraction of a millisecond over a step that took
eighty.

That was not a bug and it was not zero. It was the method running out of
resolution, and the code said so before it happened: the comment on `PipeMS`
promises the value is reported as measured rather than clamped, "because a
negative here means the measurement is wrong and that is worth seeing."

Once a step was 12.6 ms rather than 86, the subtraction had something to
subtract from again: **0.17 ms at thirty-two clients, 1.4% of a step**, and 0.01
at one. The frame was the same 32 KB it had always been. What changed is that the
number it is being compared against stopped being enormous.
