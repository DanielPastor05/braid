# Batching: what it buys, and what happens past the knee

Unless a table says otherwise, the figures here were measured on one desk: an RTX
3060 Ti, CUDA 13.3, the 10 759 058-parameter model. They predate protocol BRD8, which
changed how the worker uses its cache. The tables that name an RTX 5070 Ti Laptop have
been taken since, each from a recorded run in `bench/results/`.

## What batching buys, and where it stops paying

192 generations of 30 tokens at each concurrency level. Every row is the median
of three sweeps, with the throughput range beside it.

| clients | forward passes | mean batch | tokens/s | TTFT p50 | TTFT p95 | wall ms | forward ms | kernels |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 760 | 1.00 | 328 (306-329) | 6 ms | 8 ms | 2.86 | 2.76 | 177 |
| 2 | 3 119 | 1.85 | 531 (522-537) | 12 ms | 16 ms | 3.40 | 3.32 | 218 |
| 4 | 1 534 | 3.75 | 1 084 (1081-1084) | 12 ms | 19 ms | 3.38 | 3.30 | 223 |
| 8 | 762 | 7.56 | 1 894 (1876-1943) | 16 ms | 22 ms | 3.90 | 3.75 | 224 |
| 16 | 376 | 15.32 | 3 211 (3187-3257) | 21 ms | 29 ms | 4.63 | 4.33 | 224 |
| 32 | 189 | 30.48 | 4 367 (4240-4487) | 36 ms | 45 ms | 6.82 | 5.57 | 225 |
| 64 | 95 | 60.63 | **5 394** (5276-5423) | 56 ms | 70 ms | 10.89 | 8.01 | 227 |
| 128 | 92 | 62.61 | 5 271 (5149-5491) | **374 ms** | 439 ms | 11.42 | 8.05 | 232 |

Measured with the key/value cache on, which is the default since it stopped
costing anything — [it is worth 1.98x at sixty-four clients](kv-cache.md#it-is-wired-in-and-it-is-worth-198x)
and [the bugs on the way there](kv-cache.md#four-bugs-and-the-two-that-a-component-benchmark-could-never-find)
are the most useful thing in these pages. The kernel count is no longer flat at 177 because a step now sometimes carries a
prefill as well.

Measured at a **1024-id context**. Raising it there from 256 changed these
numbers by nothing at all -- 322 against 321 at one client, 2 686 against 2 698
at sixty-four, before the cache existed -- and **that was the correct result**: a
step runs at the width of its longest row, the harness asks for thirty tokens,
and forty-one positions is forty-one positions whatever the model could hold.

What the wider context changed was what a key/value cache would have to hold,
and [that argument](kv-cache.md#what-the-context-is-for-and-what-it-costs) is the one that
eventually doubled the table above.

![Throughput against the p99 time to first token, labelled by concurrency: the curve climbs steeply to about 5 400 tokens per second and then turns over, with the 128-client point far to the right at several hundred milliseconds.](img/throughput-vs-tail.svg)

**The turn is the whole picture.** Every point up to sixty-four clients buys
throughput for tens of milliseconds of tail. The last one buys nothing and costs a
third of a second: the batch is as full as `MaxBatch` allows — 60.6 against a
limit of 64 — so the extra clients are not being served slowly, they are queuing.

**Batching is worth 16.4x here**, and that multiplier has moved every time the server
got faster: 7.5x on the small model, 2.5x on the big one, 12.3x once the padding
stopped being computed, 8.7x once the dispatch floors were lowered, 16.4x once the
cache made the step itself cheap. It measures how much fixed cost is left to amortise,
not how good the batching is. Optimising for it would have steered away from most of
the improvements here.

**One client needs 5 760 forward passes for 5 760 tokens, sixty-four need 95.**
Sixty times fewer trips through the model for sixteen times the throughput.

### The same table on a second card

An RTX 5070 Ti Laptop, with the protocol and the worker as they are now:

<!-- braidload:bench/results/rtx5070ti-30-tokens.json -->

| clients | completed | steps | mean batch | tokens/s | TTFT p50 | TTFT p95 | gap p95 | wall ms | forward ms | copy ms | sample ms | pipe ms | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 192 | 5760 | 1.00 | 348 (348-361) | 7 ms | 12 ms | 4.8 ms | 2.61 | 2.50 | 0.06 | 0.00 | 0.05 | 177.00 |
| 2 | 192 | 3221 | 1.79 | 554 (544-557) | 13 ms | 19 ms | 5.6 ms | 3.18 | 3.06 | 0.05 | 0.00 | 0.06 | 214.95 |
| 4 | 192 | 1578 | 3.65 | 1054 (1031-1067) | 14 ms | 21 ms | 5.5 ms | 3.40 | 3.28 | 0.05 | 0.01 | 0.06 | 223.27 |
| 8 | 192 | 783 | 7.36 | 1762 (1684-1783) | 20 ms | 27 ms | 5.4 ms | 3.98 | 3.85 | 0.06 | 0.02 | 0.04 | 223.61 |
| 16 | 192 | 384 | 15.00 | 2469 (2434-2504) | 33 ms | 43 ms | 7.6 ms | 5.47 | 5.24 | 0.08 | 0.04 | 0.11 | 224.55 |
| 32 | 192 | 203 | 28.37 | 3937 (2832-3942) | 46 ms | 66 ms | 17.6 ms | 6.36 | 5.72 | 0.10 | 0.09 | 0.45 | 234.06 |
| 64 | 192 | 103 | 55.92 | 4330 (3617-4346) | 103 ms | 130 ms | 33.4 ms | 11.15 | 9.49 | 0.15 | 0.21 | 1.30 | 236.37 |
| 128 | 192 | 93 | 61.94 | 4854 (4729-4877) | 391 ms | 547 ms | 38.4 ms | 11.68 | 9.77 | 0.16 | 0.24 | 1.69 | 238.16 |

<!-- /braidload -->

The shape is the same and so are most of the figures. At one client the step is still
about 2.5 ms of small kernels, which a faster card does not shorten, and the turn is still
where the batch fills up. What is worse is the tail at 64 and 128, with a scheduler and a
load generator that share a laptop's processor with the worker.

### The part of it anybody is waiting for

Throughput counts every token the server produced. It does not ask whether
anybody was still waiting for it, and past the knee that difference is the whole
story:

![Throughput and goodput against concurrent clients. The two curves are identical up to sixty-four clients; at a hundred and twenty-eight the total dips by two per cent while the part served within a hundred milliseconds falls from 5 394 tokens per second to 1 290.](img/goodput.svg)

**Goodput** is the same tokens counted only when the request that asked for them
saw its first token inside 100 ms. The two lines are the same line until the
queue starts, and then they part: at a hundred and twenty-eight clients the server
produces 5 271 tokens a second and **serves 1 290 of them inside the deadline**. A
throughput figure alone would have called that row as good as the one above it.

The threshold is a flag (`-slo-ms`) rather than a constant, because the right one
belongs to whoever is being served and not to the server.

### What a percentile is a summary of

![Cumulative distribution of the time to first token at 1, 4, 16 and 128 clients. The first three curves rise steeply within tens of milliseconds; the 128-client curve has a quarter of its requests by about 100 ms and most of the rest between 370 and 450.](img/latency-cdf.svg)

A p95 is one number off one of these curves. The shape is what says whether the
tail is a few unlucky requests or the whole population moved — and at a hundred
and twenty-eight clients it is plainly the second. A quarter found room in the batch.
The others waited for somebody to finish, all of them about the same long time, which
is what a queue looks like from the inside.

Reproduce it:

```bash
go run ./cmd/braid -addr 127.0.0.1:8080 -worker ./build/braid_worker.exe -model models/charlm
```

```bash
go run ./cmd/braidload -requests 192 -max-tokens 30 -repeat 3 -concurrency 1,2,4,8,16,32,64,128 -svg docs/img
```

The charts above come out of that command, from the same sweep that printed the table.
`-json` records the sweep in a file as well, and `-render` prints its table again.

### And where the ceiling actually is

The limit was 32 because 32 is a round number, so it was swept. 256 generations
of 30 tokens, median of three, before there was a cache:

| | 64 clients | 128 clients | 192 clients |
|---|---|---|---|
| `-max-batch 64` | **3 000 tok/s, 45 ms** | 2 837, 680 ms | 2 940, 783 ms |
| `-max-batch 128` | 2 955, 47 ms | 2 756, 90 ms | 2 721, 145 ms |
| `-max-batch 192` | 2 983, 48 ms | 2 798, 83 ms | 2 725, 137 ms |

**A batch of sixty is a peak and not a plateau.** Raising the limit past 64 makes
the throughput *worse*: at a mean batch of 113 the server does 2 756 tok/s where
at 60 it does 3 000, because doubling the batch more than doubles the step —
19.3 ms becomes 40.5. Everybody in that batch waits the whole of it.

So `MaxBatch` is two knobs at once. Below the peak it buys throughput; at the
peak it stops; above it, it costs. **The default is now 64**, measured rather
than round, and that is where all three rows agree the card is happiest.

This section has called the card's ceiling twice and been wrong twice. Before
the dispatch floors were lowered it put the peak at 2 750 tok/s; that was the
card *plus* a step going home to the host for its normalisations, and there was
another 9% in it. Then it said 2 750 again with the floors down, and that was the
card *plus* recomputing every position of every sequence on every step -- the
key/value cache found another 96%. **The peak is now 5 394**, and the honest
version of this paragraph is that a measured ceiling is a statement about the
current code and not about the hardware.

## The harness could not overload anything, and said so by never trying

Every latency figure above comes from a **closed loop**: *n* clients, each
starting a new request when its last one finishes. A closed loop cannot overload
a server. The arrival rate is throttled by the completion rate, so as the server
slows down the load politely slows down with it, and the tail it shows is the tail of
a system that was never pushed.

Real traffic does not wait. `-arrivals` offers requests at a fixed rate with
exponential gaps — a Poisson process — and does not care whether the last one
came back. Against the mock backend, so this is about the scheduler and not the
model, and it needs no card to repeat:

<!-- braidload:bench/results/mock-open-loop.json -->

| offered /s | sent | completed | refused | failed | tokens/s | goodput/s | TTFT p50 | TTFT p95 | TTFT p99 | gap p95 | late p99 | mean batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 839 | 839 | 0 | 0 | 2035 | 2035 | 31 ms | 41 ms | 51 ms | 18.5 ms | 1.1 ms | 29.08 |
| 133 | 1048 | 1048 | 0 | 0 | 2523 | 2523 | 42 ms | 61 ms | 71 ms | 24.5 ms | 1.5 ms | 43.40 |
| 150 | 1151 | 1151 | 0 | 0 | 2755 | 2348 | 63 ms | 131 ms | 158 ms | 30.5 ms | 3.4 ms | 53.04 |
| 300 | 2366 | 1473 | 893 | 0 | 2918 | 127 | 1772 ms | 1812 ms | 1829 ms | 41.7 ms | 4.4 ms | 61.38 |
| 600 | 4875 | 1497 | 3378 | 0 | 2913 | 117 | 2033 ms | 2252 ms | 2286 ms | 140.5 ms | 8.1 ms | 61.86 |

<!-- /braidload -->

**Throughput goes up across the cliff.** 2 523 tokens a second at 133 offered,
2 918 at 300 — and in between, the goodput falls from 2 523 to 127 and the
median time to first token goes from 42 ms to 1.8 seconds. The server is
producing *more* tokens and serving almost nobody, and the number that has always
been quoted is the one that improved.

The completions flatten at about 1 500 in the window and stay there however much
is offered, which is the queue doing its job: past capacity the extra arrivals
are refused in single-digit milliseconds rather than admitted into a queue that
would answer them in a minute. **Refusals are a result here and not an error** —
a run that counted a 429 as a failure would report the well-behaved server as the
broken one.

`late p99` is how far behind its own schedule the generator ran. It is there because the
first version of this did not know. It slept the gap to the next arrival *after* sending
one, so every send and every late wake-up pushed the rest back: what it called 150 a
second was 133, and what it called 1 200 was 5 052 requests in eight seconds and not
9 600. It also started each clock when the request went out and not when it was due,
which leaves out exactly the wait a slow server causes. Arrivals are now fixed before
the run starts, and a request is timed from the moment it was supposed to leave.

The table stops at 600 because at 1 200 a second the desktop it was taken on fails
to open connections, and the row would be about that.

```bash
go run ./cmd/braid -addr 127.0.0.1:8080
```

```bash
go run ./cmd/braidload -arrivals 100,133,150,300,600 -for 8s -max-tokens 20 -repeat 3
```

Every repetition is in
[`bench/results/mock-open-loop.json`](../bench/results/mock-open-loop.json), and a test
fails if this table stops matching it.

### And the same cliff against the real model

The table above is the scheduler against a mock. Here is the server itself, with
the key/value cache on, a real worker and a real card. **This one was taken with the
first version of the generator**, one run a row, so the second column says what it
really sent: completed plus refused, over the fifteen seconds. Its latencies are
timed from the send, and are lower than a caller's would have been.

| label | sent/s | completed | refused | tokens/s | goodput/s | TTFT p99 | mean batch |
|---|---|---|---|---|---|---|---|
| 20 | 19 | 286 | 0 | 569 | 569 | 21 ms | 2.3 |
| 50 | 47 | 699 | 0 | 1 389 | 1 389 | 23 ms | 5.9 |
| 100 | 94 | 1 405 | 0 | 2 787 | 2 787 | 34 ms | 18.9 |
| 150 | 129 | 1 933 | 0 | 3 833 | **3 706** | 130 ms | 38.6 |
| 200 | 161 | 2 412 | 0 | 4 401 | **571** | 1 311 ms | 62.0 |
| 250 | 181 | 2 540 | 178 | 4 536 | **196** | 1 738 ms | 62.0 |

**The cliff is between 129 and 161 requests a second.** Across it the
server produces 15% *more* tokens and delivers **six times less** useful work,
which is the same shape as the mock and worth seeing twice: throughput past
saturation is not a performance number, it is the sound of a queue filling.

One thing this run says that the mock's does not. **Nothing is refused until
181.** At 161 the queue is deep enough to swallow the whole overload, so every
request is admitted and every request is late — a p99 of 1.3 seconds with a
100 ms SLO, and not one 429 to tell anybody. `QueueDepth` is 256 by default and
that is a decision to make everyone slow rather than tell anyone no.

### So I built admission on predicted wait, and it made things worse

Queue depth answers *is there room*. A caller with a deadline asked *will I be
served in time*, and past the cliff those are different questions -- so `Submit`
grew an estimate: at capacity the batch is full, one sequence finishes every
`tokens / MaxBatch` steps, and the nth in the queue waits about n of those.
Refuse when that exceeds the caller's `max_wait_ms`. One multiplication over
counters the scheduler already had.

Measured against simply queueing, at the same offered rates, scoring goodput
against the same 100 ms:

| offered/s | queueing | admitting on predicted wait |
|---|---|---|
| 150 | 3 709 | 3 866 |
| 200 | **3 348** | **836** |
| 250 | 204 | **0** |

**Less useful work at 200, and nothing at all served at 250.** A 2x margin on the
deadline was tried and changed nothing that mattered.

**The ratio at 200 is not worth quoting, and this page used to quote it.** Queueing
scores 3 348 there and 571 in the table before: the same server and the same label, one
run each, almost six times apart. That rate is on the edge of the cliff, where a small
difference in how fast the requests went out decides which side a run lands on. What
the pair supports is that the predictor did not help. Why it could not have is the
better argument, and it does not depend on either run.

The mechanism is worth more than the feature would have been. **In that run, simply
queueing met the deadline for most requests at 200** -- goodput 3 348 of 4 168 tokens --
and the predictor said they would all miss. It models a queued request
as waiting for slots to free one at a time, when `admit` refills the batch to
`MaxBatch` in a single pass: thirty queued requests can enter on one step, not
over thirty steps. Systematically pessimistic, so it sheds work the server has
the capacity for, and shedding makes the queue shorter, which makes the estimate
look justified.

So it was reverted. What survives is the step timing it needed --
`mean_step_ms` is in `/stats` now, and `braidload` can send a deadline with
`-max-wait-ms` -- and the knowledge that **the honest fix here is not a better
estimator.** Load shedding is worth having when the server genuinely cannot serve
the work; just short of the cliff this one can, and the queue was already the right
answer. Past it is where shedding would pay, and admission that only fires there needs
to measure the tail it is protecting rather than predict it.

```bash
go run ./cmd/braidload -arrivals 20,50,100,150,200,250 -for 15s -max-tokens 30
```
