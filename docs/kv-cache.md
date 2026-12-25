# The key/value cache

Unless a table says otherwise, the figures here were measured on one desk: an RTX
3060 Ti, CUDA 13.3, the 10 759 058-parameter model. They predate protocol BRD8, which
changed how the worker uses its cache. The tables that name an RTX 5070 Ti Laptop have
been taken since, each from a recorded run in `bench/results/`.

## How it works now

A forward pass recomputes every position of every row to sample one token from each.
The cache keeps the keys and values of the positions already done, so that a step
runs one new position per row. It is on by default, and `-cache=false` turns it off.

- **The worker holds a pool of slots**, each the size of the model's whole context.
  It is allocated and put on the card before the worker says it is ready.
- **The scheduler hands the slots out**, from a free list, to sequences as they are
  admitted, and takes them back when they end. `-kv-budget-mb` sets how many there
  are; by default there is one for every row of `-max-batch`.
- **Every row of a step names its slot and its owner**, a number the scheduler gives
  one sequence and never gives another. The worker believes a slot when it belongs to
  that owner *and* holds exactly the positions before the new one. Otherwise it
  refills the slot from the window, all such rows in one forward pass, and counts it
  in `braid_cache_refills_total`.
- **The window is sent whole every time**, so nothing in the cache is ever the only
  copy. A worker that has just started refills what it is asked about, and a failover
  is a retry of the same bytes.
- **A row without a slot is recomputed, on its own**, at its own width, while the
  rest of the batch goes on using the cache.
- **A row alone in its step** is recomputed up to 64 positions and goes through the cache
  past them. [Where that number comes from](#nine-hundred-tokens-again-with-the-cache).

[Being handed a slot was once enough to have it believed](postmortems.md#and-the-same-slot-one-owner-later),
and for as long as it was, one request could be answered out of another's text.

## How it got here

The plan was to add a key/value cache and then measure it. Measuring first said
the win was a third of what the arithmetic promised. Building the obvious one, keyed by
position, said that this server could not use it. The one that is running is what came
after, and what follows is in the order it was found out.

### First: what it could win

The model recomputes every position it is given, and the sampler reads one row of
the result. A cache would keep the keys and values already computed and run the
projections and the feed-forward over the single new position — on paper a 256x
cut, since attention is about a tenth of the FLOPs at this geometry and the rest
is per-position.

`braid_bench_decode` runs the same weights over a window of *S* positions instead
of 256, with every operation forced onto the card so the sweep compares window
sizes rather than execution paths:

| batch | 256 positions | window ≤ 64 | ceiling |
|---|---|---|---|
| 1 | 6.41 ms | 2.33 ms | 2.7x |
| 8 | 21.26 ms | 2.30 ms | 9.3x |
| 32 | 83.83 ms | 2.52 ms | 33.3x |

**The floor is the same ~2.4 ms at every batch size.** That much survived a
profiler. The explanation this file gave for it did not.

It said the floor was 177 kernel launches at 13 µs each. Nsight Systems on that
exact point — batch 32, window 1 — puts **2.13 ms of the step inside the
kernels**, and the median gap between one kernel finishing and the next starting
at **1.95 µs**, the same at window 1 as at window 464. At 165 launches a step
that is 0.32 ms of gap: **13% of the floor, not all of it.** The GPU is busy,
not waiting to be asked.

The 13 µs is in the trace, and it is the wrong quantity. It is the mean duration
of the `cudaLaunchKernel` *call* — the CPU blocked behind a queue it cannot get
ahead of — and it equals step-time-over-launches precisely *because* the GPU is
the bottleneck. Dividing the floor by the launch count recovers it as an
identity, which is why the arithmetic looked like a confirmation of the thing it
cannot distinguish.

What costs 2.13 ms is 49 matmuls at ~38 µs each. They are not badly dispatched:
a decode step's rows are batch × window, `Auto` resolves `rows < 128` to the
tiled kernel, and forcing either alternative at that shape is **twice as slow**
— 4.6 ms register-tiled and 4.1 ms vectorized against 2.4 ms tiled. The floor is
165 kernels too small to fill the card, not the cost of asking for them.

The conclusion is unchanged: a cache makes the kernels smaller, not fewer, so
the win is 33x to a full batch, 2.7x to a single client, and 256x to nobody.
What changes is the remedy. Launch-bound would point at CUDA graphs, which can
recover 0.32 ms and no more; kernel-bound at small shapes points at fusing them.

Nsight counts 165 `cudaLaunchKernel` calls a step where the engine's own counter
reported 177. The twelve were LayerNorms: the model has two in each of its six blocks, and
the engine counted each one twice.
[That is fixed](https://github.com/DanielPastor05/cpp-ai-engine/pull/14) and the counter
says 165 now. The tables in these pages were recorded before, so theirs is still the old
number.

**Reproducing it.** The benchmark takes an optional batch and window so it runs
one point instead of the sweep — a profiler attributes kernels to a process, and
a trace of forty-four configurations cannot say what one step costs. A fifth
argument forces the matmul kernel, which is what makes "the tiled kernel is the
right choice here" a measurement rather than a reading of the dispatch rule.

```bash
nsys profile --trace=cuda -o floor ./build/braid_bench_decode models/charlm 100 32 1
```

```bash
nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum floor.nsys-rep
```

```bash
./build/braid_bench_decode models/charlm 100 32 1 vectorized
```

Set `ENGINE_CUDA_MIN_FLOPS`, `ENGINE_CUDA_MIN_ELEMENTS` and
`ENGINE_CUDA_MIN_LAYERNORM` to 1 first, or a window of one falls below the
dispatch floors and the profile measures the CPU path instead.

### Then: that ceiling was measured against a baseline that no longer exists

Those rows compare a 256-position step to a 1-position step. **This server does
not run 256-position steps any more** — it runs at the width of the longest
sequence in the batch, and `/stats` puts the mean of that at **29** under the
load harness (re-measured at 29.9 after the context went to 1024 — the model got
four times wider and the served width did not move, which is the whole point of
the next section). The honest remaining win is 29 → 1, not 256 → 1: interpolating
the same table between its 16- and 32-position rows, roughly 4x at a batch of
thirty-two rather than 33x.

**That 29 is a fact about the harness, not about the server.** It asks for thirty
tokens; a client that asks for nine hundred gets a mean width of 453 and a very
different machine.

It grows with the generation, and that is the strongest argument on this page.

### Ask for nine hundred tokens and the server falls over

The load harness asks for thirty tokens, so a row *ends* about forty positions
wide — mean 29.9 over the whole generation — however large the context is.
Asking for **nine hundred** is the regime the 1024 context was raised for, and it
is a different machine:

| clients | tokens/s | forward ms | mean batch | | at 30 tokens |
|---|---|---|---|---|---|
| 1 | **100** | 9.77 | 1.00 | | 322 |
| 4 | 143 | 27.20 | 3.99 | | 743 |
| 16 | **159** | 98.65 | 15.98 | | 1 876 |

Mean width 453 rather than 41. Two things happen at once, and the second is the
one that matters:

**Throughput drops 11.8x** at sixteen clients — 1 876 tokens/s to 159 — because
every step is recomputing four hundred and fifty positions to produce one token.

**And batching stops paying.** Sixteen clients buy **1.59x** the throughput of
one (100 → 159), against 5.8x at short generations. The forward goes 9.77 → 27.20
→ 98.65 ms: **ten times the work for sixteen times the batch**, which is what
saturation looks like. There is no fixed cost left to amortise, because the cost
is no longer fixed — it is quadratic in a window that keeps growing.

This is the measurement the whole memory phase needed. The 33x ceiling earlier on
this page was divided by a synthetic 256-position step that serving never ran;
this one divides a step the server **actually performs**, at a width it actually
reaches. Against `braid_bench_decode`'s ~2.4 ms floor plus roughly 0.35 ms of
attention over a 453-position cache at this batch, a cached step would be about
2.8 ms against the 98.65 ms measured — a **~36x ceiling**, and this time the
denominator is a serving number rather than waste.

It was a ceiling and not a win, since there was no per-row cache yet. What changed is
that the reason to build one was no longer arithmetic about a hypothetical workload. It
was a workload this server took eleven times longer to serve. [With the cache on](#nine-hundred-tokens-again-with-the-cache)
it is a different table.

One honest wart in that table: `pipe ms` reads −0.09 and −0.18, which is the
component timers summing a fraction of a percent above the wall clock at a step
this long. It is timer granularity, not a negative duration, and it is left in
rather than clamped because a clamped zero would hide the same noise everywhere
else.

That is the fourth number this page has had to take back, and the cause is the
same each time: **a ratio is only as honest as its denominator.** The benchmark
was correct and the conclusion drawn from it was not, because the baseline it
divided by was itself waste.

### And then: a position-keyed cache can serve 2% of steps

A cache is indexed by position, and one write offset is shared by the whole
batch — every row appends its new key at the same slot. That works only if every
row is at the same position.

Continuous batching is the practice of making sure they are not. Requests arrive
when they arrive, so at any moment the batch holds a sequence on its third token
next to one on its two-hundredth.

The scheduler counts it, because it already knows every row's length:

| load | 4 clients | 16 clients | 32 clients |
|---|---|---|---|
| every request identical | 14.3% | 2.7% | 2.3% |
| prompt length and token count varied | 0.4% | 2.1% | 2.1% |

**Around two percent of steps have every row at the same position** — and the
first row of that table is the flattering one, because it is the load harness
sending every client the same prompt and the same token count, which is not a
property of serving but of the harness.

So that cache was built, correct and tested, and it would have applied to one
step in fifty. It went upstream anyway —
[`Tensor::copy_into`](https://github.com/DanielPastor05/cpp-ai-engine/pull/5) and
[`nn::KVCache`](https://github.com/DanielPastor05/cpp-ai-engine/pull/6), both
merged, with a parity test that decoding one position at a time equals one
forward over all of them — because the engine is a library and a library's users
are not all continuously batched servers.

**What a server like this one actually needs is a per-row write offset**: each
sequence's cache growing at its own rate. That is what it has now, with a whole context
set aside for every row. Setting it aside in blocks, with a table saying where each
row's blocks live, is PagedAttention, and it is still to do.

### What the context is for, and what it costs

The 256-id context was raised to **1024** for exactly one reason: at 256 a cache
is 300 MB and the machine does not care. `internal/kvmem` does that arithmetic
rather than asserting it -- 6 blocks x 6 heads x 64 head-dim x 4 B x 2 for K and
V is 18 KB a position, so:

| | at 1024 positions |
|---|---|
| one sequence | **18.0 MB** |
| sixty-four sequences | **1.12 GB** |
| what a 4 GB budget buys | 14 563 blocks of 16 -- **227 sequences** at full context |

On an 8 GB card holding 43 MB of weights, 1.12 GB is the difference between a
detail and the thing that decides who gets admitted. At 256 it was not.

The two tables that follow come from
[`design/paged-attention`](https://github.com/DanielPastor05/braid/tree/design/paged-attention),
a branch: a block allocator and its eviction policies, which nothing in the server uses.

**Blocks, and what they waste.** A fixed block size means the last block of every
sequence is partly empty, and that waste is the price of not fragmenting the
pool. Measured over a realistic spread of lengths:

| block size | wasted | blocks held |
|---|---|---|
| 4 | 0.9% | 232 |
| 16 | **5.7%** | 61 |
| 32 | 10.2% | 32 |
| 64 | 15.4% | 17 |

Sixteen is the default: under six percent lost, and a quarter of the block table
that four would need to describe the same sequences.

**Eviction, and the trade nobody states.** When the pool is full something has to
give, and the three obvious policies are not ordered -- they trade victims against
recomputation, which is the cost of bringing an evicted sequence back:

| policy | victims | positions to recompute |
|---|---|---|
| longest | 2 | 240 |
| newest | 2 | 240 |
| **shortest** | **4** | **160** |

Taking the shortest evicts twice as many sequences and recomputes a third less.
Which one is right depends on whether the server is optimising for how many
clients are disturbed or for how much work is thrown away, and the point of
measuring it is that the answer is not obvious from the names.

Two properties are tested rather than assumed, because both are the difference
between eviction and collapse: **the sequence that triggered the eviction is
never its victim** (a policy that can choose the requester will, under pressure,
spend its whole time evicting whoever just arrived), and **a request that cannot
be satisfied by evicting everything is refused rather than emptying the pool**
first and failing anyway.

### The memory that is already there, and the diagnosis that was wrong

Before there was any cache, the 1024-id context put a limit on this card that
nothing in the admission path could see.

`braid_bench_decode` out to the full context, with every operation forced onto
the device:

| batch | window 1 | 256 | 512 | 1024 | vs full |
|---|---|---|---|---|---|
| 1 | 6.53 ms | 16.25 | 24.52 | **50.67** | 7.8x |
| 8 | 6.65 | 57.74 | 128.63 | **348.12** | 52.3x |
| 16 | 6.15 | 111.05 | 258.72 | **680.16** | 110.6x |
| 32 | 7.09 | 215.12 | 506.16 | **2 763.36** | 389.9x |

Doubling the window from 512 to 1024 costs between 2.1x and 2.7x on every row —
except the last, which costs **5.5x**. That is not arithmetic, it is the card: at a batch of thirty-two and a
full window the process sits at 7 854 MiB of 8 192.

Watched over a long run of decodes at *varying* widths — the arrangement
continuous batching actually produces — one worker climbs from 1.6 GB after
warmup to a peak of **6 825 MiB**, alone on the card. Nothing is leaked; that is
what the activations of a batch of thirty-two at a thousand positions cost.

**And here is a diagnosis this page got wrong, kept because the wrong turn is the
useful part.** The engine sets the CUDA memory pool's release threshold to
`UINT64_MAX` — never give memory back — with a comment claiming *"the pool still
bounds itself: it reuses rather than grows"*. That claim was measured on MNIST
training, where every iteration asks for the same buffer. Varying widths reuse
badly, so the retained pool looked like the obvious culprit.

It was tested rather than assumed: the threshold was made finite at 1 GiB and the
same run re-measured. **The sampled peak went from 6 825 MiB to 7 530 — it did
not fall, it rose.** Bounding what the pool retains changed nothing worth having,
which means almost none of that memory was retained: it is *live* activation, and
the engine's comment was right where the hypothesis was wrong.

(Both figures are the largest of a sampled series rather than a true peak, so the
rise is as likely to be sampling as effect. What is not in doubt is the direction
the change was supposed to move it, and it did not.)

The change was reverted rather than kept for looking like progress. The only
thing that bounds live activation is admitting fewer or narrower rows — which is
what `internal/kvmem` is for and what the scheduler still cannot do.

The immediate casualty is the test suite: `go test ./internal/...` runs packages
in parallel, three of them start real workers, and two processes wanting 6.8 GB
do not fit on 8. Hence [`-p 1`](building.md#building-it), and a symptom that reads like a
hang rather than an out-of-memory.

### The cache is built, and what it costs is the room you gave it

`CharModel::forward_cached` exists now: the engine's per-row fill, per-row mask
and per-row write offsets assembled into this model, with the positional
encoding gathered per row instead of sliced. `braid_test_cached` checks the only
property a cache has -- that decoding through it gives what recomputing gives --
in three arrangements, the last of which is five rows at five different
positions prefilled to five different depths. All three agree to **0.000e+00**.
Not within tolerance: the same floats.

Then it was measured against the step it replaces, and the answer was not the
one the arithmetic promised. I expected something like 26x. What the sweep says
is that **a cache is worth what its capacity lets it be worth**, and that a
carelessly sized one is not slow, it is *slower than not having it*.

The same history, the same batch, only the room allocated changing:

| batch | history | capacity 48-64 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| 1 | 29 | 0.9x | 0.8x | 0.7x | 0.8x |
| 8 | 29 | **1.8x** | 1.4x | 0.9x | **0.6x** |
| 16 | 29 | **2.4x** | 1.3x | 0.8x | **0.5x** |
| 32 | 29 | **4.1x** | 1.8x | 1.0x | **0.6x** |

A cached forward attends over its whole capacity rather than over the part
filled so far, because slicing the cache down every step would copy it -- which
is the cost the cache exists to avoid. So a step costs what was *allocated*, not
what is *held*, and allocating the context to hold twenty-nine positions makes
the cache **half the speed of recomputing**. The penalty gets worse as the batch
grows, because every row pays it.

With the capacity tracking the history instead, the picture inverts:

| batch | history 29 | history 128 | history 453 |
|---|---|---|---|
| 1 | 0.9x | 2.0x | 2.1x |
| 8 | 1.8x | 2.5x | 6.8x |
| 16 | 2.4x | 3.4x | 7.9x |
| 32 | 4.1x | 4.5x | **9.6x** |

Two things fall out of that, and both are design decisions rather than
observations:

**The capacity has to be rounded to a block, not to the context.** That is what
the block allocator on `design/paged-attention` is for. Sixteen-position blocks put a 29-position row in 48 and a 453-position
row in 464.

**At a batch of one the server should not use the cache at all.** That is what this page
concluded, from the first column of the table and not from the other two, and
[it was wrong past 64 positions](#nine-hundred-tokens-again-with-the-cache). At 29, 0.9x is not
noise, it is the [~2.4 ms floor](#first-what-it-could-win): a step that short is
already spending 2.13 ms inside kernels too small to fill the card, and a cache
makes those kernels smaller rather than fewer while adding a gather.
The cache is an optimisation for loaded servers, which is the opposite of how it
is usually introduced.

### And the other one, found the same way

Putting the answer back is the gather's inverse: each row's new key and value
return to a different slot, at a different position. `select_rows` takes indices
and no offset; `copy_into_rows` takes an offset per row and no indices. Neither
does both, so the write-back was one call per row per block -- 192 launches at a
batch of sixteen, none of them carrying more than 384 floats.

| batch | one call per row | one `scatter_rows` | |
|---|---|---|---|
| 8 | 0.94 ms | 0.12 | 7.7x |
| 16 | 1.63 | **0.11** | **14.4x** |
| 32 | 3.62 | **0.11** | **33.6x** |

Nine microseconds a write, which is a kernel launch and not a copy. The bytes
were never the problem, and 1.6 ms of launches sat against a cached step of three
to four.
[Sent upstream as #12](https://github.com/DanielPastor05/cpp-ai-engine/pull/12),
where two rows naming the same slot are refused rather than ordered -- on the
device they would race, and which won would be whichever block finished last.

**Both of these were found by needing the operation, not by reading the source**
— as was [the third](https://github.com/DanielPastor05/cpp-ai-engine/pull/13),
which fused the two halves the other two had just made fast. That is the
difference between the eleven engine pull requests this server has now sent and
the three it sent before it had a workload to be wrong about.

The gather is the cheap part, which is the one thing that did go as predicted:
0.62 ms at batch 16 and capacity 512, against a 9.47 ms cached step. The plan
guessed "about a quarter of the step, and then the fused attention kernel has a
baseline to beat"; measured it is a tenth, and the baseline to beat is the
attention over capacity rather than the movement.

### It is wired in, and it is worth 1.98x

Same harness, same weights, one worker:

| clients | tokens/s off | on | | TTFT p50 off | on |
|---|---|---|---|---|---|
| 1 | 312 | 326 | 1.04x | 6 ms | 5 ms |
| 4 | 715 | **1 084** | **1.52x** | 11 ms | 12 ms |
| 16 | 1 890 | **3 078** | **1.63x** | 18 ms | 22 ms |
| 32 | 2 475 | **4 394** | **1.78x** | 27 ms | 35 ms |
| 64 | 2 654 | **5 252** | **1.98x** | 50 ms | 57 ms |

**What it costs is a few milliseconds before the first token**, 27 to 35 at thirty-two
clients and 50 to 57 at sixty-four, and at one client it buys next to nothing.

On an RTX 5070 Ti Laptop it is worth less, 1.31x at sixty-four clients and 1.23x at eight.
This is that card without the cache, to set beside
[the table with it](batching.md#the-same-table-on-a-second-card):

<!-- braidload:bench/results/rtx5070ti-30-tokens-uncached.json -->

| clients | completed | steps | mean batch | tokens/s | TTFT p50 | TTFT p95 | gap p95 | wall ms | forward ms | copy ms | sample ms | pipe ms | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 192 | 5760 | 1.00 | 358 (295-366) | 7 ms | 10 ms | 4.7 ms | 2.55 | 2.44 | 0.06 | 0.00 | 0.05 | 177.00 |
| 8 | 192 | 788 | 7.31 | 1427 (1425-1429) | 13 ms | 18 ms | 5.9 ms | 4.89 | 4.80 | 0.11 | 0.02 | -0.02 | 177.00 |
| 64 | 192 | 120 | 48.00 | 3306 (3304-3363) | 71 ms | 125 ms | 28.0 ms | 13.97 | 12.14 | 0.88 | 0.17 | 0.64 | 177.00 |

<!-- /braidload -->

An earlier version of this section published a much worse trade -- 1.29x the throughput
for a TTFT p95 of 194 ms against 24 -- and argued the flag should stay off because
which half mattered was the operator's call. That was honest and it was also a bug
wearing the costume of a trade-off. Two more fixes removed nearly all of it and doubled
the throughput win.

### Nine hundred tokens again, with the cache

The regime [the server fell over in](#ask-for-nine-hundred-tokens-and-the-server-falls-over),
on an RTX 5070 Ti Laptop. Without the cache it falls over there too:

<!-- braidload:bench/results/rtx5070ti-900-tokens-uncached.json -->

| clients | completed | steps | mean batch | tokens/s | TTFT p50 | TTFT p95 | gap p95 | wall ms | forward ms | copy ms | sample ms | pipe ms | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 14400 | 1.00 | 113 | 10 ms | 12 ms | 16.9 ms | 8.40 | 8.53 | 0.17 | 0.00 | -0.31 | 177.00 |
| 4 | 16 | 3613 | 3.99 | 189 | 13 ms | 76 ms | 43.4 ms | 19.88 | 20.18 | 0.68 | 0.01 | -0.99 | 177.00 |
| 16 | 16 | 911 | 15.81 | 209 | 34 ms | 76 ms | 164.5 ms | 74.13 | 72.63 | 2.59 | 0.04 | -1.13 | 177.00 |

<!-- /braidload -->

With it:

<!-- braidload:bench/results/rtx5070ti-900-tokens.json -->

| clients | completed | steps | mean batch | tokens/s | TTFT p50 | TTFT p95 | gap p95 | wall ms | forward ms | copy ms | sample ms | pipe ms | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 14400 | 1.00 | 312 (311-317) | 7 ms | 11 ms | 5.9 ms | 3.18 | 3.07 | 0.05 | 0.00 | 0.05 | 211.06 |
| 4 | 16 | 3609 | 3.99 | 1059 (1054-1062) | 15 ms | 21 ms | 5.3 ms | 3.71 | 3.59 | 0.06 | 0.01 | 0.06 | 213.22 |
| 16 | 16 | 901 | 15.98 | 2230 (2228-2248) | 29 ms | 29 ms | 9.5 ms | 6.76 | 6.73 | 0.08 | 0.04 | -0.06 | 213.18 |

<!-- /braidload -->

**Ten times the throughput at sixteen clients, 5.6 at four and 2.8 at one.** Sixteen
clients are worth seven times one again, where without the cache they were worth less than
two, and the p95 of the wait between two tokens goes from 165 ms to ten.

The first run of this had one client at **113 tokens a second**, the same as with no cache.
The worker recomputed any row that was alone in its step, a rule measured at 29 positions
and applied at 900. This is one row's step, in milliseconds, by how long the row is:

| positions | 16 | 32 | 48 | 64 | 96 | 128 | 256 | 512 | 1 000 |
|---|---|---|---|---|---|---|---|---|---|
| recomputed | 2.60 | 2.94 | 2.77 | 3.14 | 3.73 | 4.94 | 5.68 | 9.15 | 17.74 |
| through the cache | 2.92 | 2.76 | 2.56 | 2.95 | 2.60 | 3.29 | 2.85 | 2.88 | 3.01 |

Below 64 the two are within what separates one run from the next, so that is where the
worker changes over. A step through the cache costs the same wherever the row has got to,
which is what a cache is for.

The same runs found that prompts were being put into the cache with a mask for each row and
each head, when all of them start at position zero and need the same one. For thirty-two
prompts a thousand long that is 786 MB, filled in on the host and sent to the card. Sharing
one took sixteen such prompts arriving together from 690 ms to 438.

### Four bugs, and the two that a component benchmark could never find

Getting from *fifteen times slower than no cache* to 1.98x faster took six
fixes. The order matters more than the total:

| | tokens/s at 16 clients |
|---|---|
| gather and narrow in the wrong order | 125 |
| the prefill allocating at the full context | 889 |
| gather and narrow as two operations | 1 239 |
| **the pool never reached the device** | 2 327 |
| the pool allocated lazily, not at startup | 2 416 |
| **prefills batched into one forward** | **3 078** |

The first three are ordinary. Picking one gather order and writing a comment
calling it generally cheaper, which
[this repository's own benchmark](#and-the-other-one-found-the-same-way) had
already contradicted. Allocating a prefill at the full context to write forty
positions, which is
[the capacity finding](#the-cache-is-built-and-what-it-costs-is-the-room-you-gave-it)
committed in the one place that finding was not looking. Wanting a primitive
that did not exist, now
[#13](https://github.com/DanielPastor05/cpp-ai-engine/pull/13).

**The fourth and the sixth are the ones worth the section.**

Every device path in this engine is admitted on *residency*. `select_rows_window`
needs the pool on the card to read it, `scatter_rows` needs it there to write it,
and both fall back to the host **silently** when it is not. A pool built by
`make_caches` has only ever existed on the host — so nothing ever put it on the
card, and the cache spent its whole life on the wrong side of PCIe: gather on the
host, upload, step, download, scatter on the host. The fix is adding zeros to
zeros once, which looks like a no-op and is the opposite of one. That trap has
now produced four wrong results in one day. **If a number here is within an order
of magnitude of PCIe, check residency before believing it.**

And the prefills. A sequence arriving has to get its prompt into the cache, and
the worker was doing one forward pass per arriving row, inside the step, with
every other row in the batch waiting behind it. Padding them to the longest and
doing all of them in **one** pass took a step from 598 kernels to 232. The
padding is safe for the same reason the window's is: each row's `filled` is set
to its own real length afterwards, and every later mask reaches only that far, so
what the padding computed is unreachable.

That one change is worth remembering as a shape rather than a number: **the two
things a cache adds to a step are a per-row gather and a per-arrival prefill, and
both of them are only expensive if you do them one row at a time.**

### What the cache is not allowed to cost

A worker with the cache on holds state — the keys and values of every sequence in
its slots — and the claim the protocol makes is that this state is **never
authoritative**: the whole window is sent every step, so a replacement worker
refills a slot it has never seen and carries on.

`TestAKilledWorkerLosesItsCacheAndNotItsAnswer` is that claim as a test rather
than a paragraph. Six clients, a hundred and twenty tokens each, temperature low
enough that the sampler lands on the argmax, generated twice: once undisturbed
and once with a worker killed a second and a half in, when every slot is warm.
**The two runs agree character for character.** Not "it did not crash" and not
"the text is plausible" — the same characters, because a cache that came back
subtly wrong would produce fluent text that differs, and that is the failure
worth catching.

**What the server uses, and what it does not.** `-kv-budget-mb` sizes the number
of cache slots from this arithmetic rather than from the batch size: the worker's
pool is slots x context, so the budget decides how many sequences can hold a
cache at once. Below `-max-batch` the free list runs out, and the sequences that
miss a slot are **served by recomputing** -- more slowly, and identically, because
the whole window is sent every step regardless. `/metrics` counts both. One such row
used to make the whole batch recompute, which made a budget a little too small as bad as
no cache at all. It now runs beside the others at its own width.

That degradation is the only way memory pressure exists at this size, and the
package says so itself: one sequence costs 18 MB, sixty-four cost 1.12 GB, and
the card runs out of *compute* at a batch of sixty. So the pressure has to be
created -- a smaller budget, or a longer context -- rather than found. The same
arithmetic at a real model's width and a 32k context binds hard and needs no
help.

**The block allocator and the three eviction policies have moved to a branch.**
For a while this section said they were here, tested and called by nothing, and
that saying so was better than deleting them. It was better than hiding them and
it was not a resolution: the worker's cache is slots × full context, so nothing
is ever allocated per block and nothing is ever evicted. Using them means paged
attention, which is a kernel this project does not have.

They live on
[`design/paged-attention`](https://github.com/DanielPastor05/braid/tree/design/paged-attention),
with their tests, and [the tables of blocks and policies](#what-the-context-is-for-and-what-it-costs)
are what those tests measure. On `main`
the package is the budget arithmetic and nothing else, which is the part with a
caller.

```bash
git checkout design/paged-attention && go test ./internal/kvmem/ -v
```

```bash
cmake --build build --target braid_bench_decode
```

```bash
ENGINE_CUDA_MIN_FLOPS=1 ENGINE_CUDA_MIN_ELEMENTS=1 ENGINE_CUDA_MIN_LAYERNORM=1 ./build/braid_bench_decode models/charlm 100
```

One more caveat on [the first table](#first-what-it-could-win), in the direction that costs it: a cached
decode is not exactly a forward at *S*=1, because its attention still reads the
whole cache. That is about 0.4 ms at a batch of thirty-two against a 2.5 ms
floor. The table is a ceiling, and a close one.
