# braid

[![CI](https://github.com/DanielPastor05/braid/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielPastor05/braid/actions/workflows/ci.yml)
![Go 1.27](https://img.shields.io/badge/Go-1.27-00ADD8)
![CUDA 13.3](https://img.shields.io/badge/CUDA-13.3-76B900)
![license](https://img.shields.io/badge/license-MIT-blue)

A continuously batched inference server for a Transformer, in Go, on top of a C++/CUDA
engine written from scratch, [cpp-ai-engine](https://github.com/DanielPastor05/cpp-ai-engine).

Requests arrive whenever they arrive and share one forward pass. One that shows up
halfway joins the batch at the next step, one that finishes leaves at the next step, and
the others do not notice either.

```mermaid
flowchart LR
  C["clients"] -- "HTTP, server-sent events" --> A["API<br/>auth, limits, metrics"]
  A --> Q["queue<br/>bounded, with deadlines"]
  Q --> L["scheduler<br/>one loop, one token<br/>per sequence per step"]
  L --> P["pool<br/>one works, the rest stand by"]
  P -- "binary frames over a pipe" --> W["worker process, C++<br/>model and key/value cache"]
  W --> E["cpp-ai-engine<br/>CUDA or CPU"]
```

## Try it

This needs Go and nothing else. With no worker the server runs a mock model, and says so:

```bash
go run ./cmd/braid -addr 127.0.0.1:8080
```

```bash
curl -N http://127.0.0.1:8080/v1/generate -d '{"prompt":"the engine ","max_tokens":40}'
```

```bash
go run ./cmd/braidload -concurrency 1,8,64
```

[docs/building.md](docs/building.md) builds the real worker, for a GPU or for a CPU, and
[docs/operating.md](docs/operating.md) has the API, the flags, the metrics and the image.

## What it does on a GPU

An RTX 3060 Ti serving a 10 759 058-parameter character model: 6 blocks, 384 wide,
1 024 positions of context. 192 generations of 30 tokens a row, median of three sweeps:

| clients | mean batch | tokens/s | first token, p50 | p95 |
|---|---|---|---|---|
| 1 | 1.00 | 328 | 6 ms | 8 ms |
| 8 | 7.56 | 1 894 | 16 ms | 22 ms |
| 64 | 60.63 | **5 394** | 56 ms | 70 ms |
| 128 | 62.61 | 5 271 | 374 ms | 439 ms |

![Throughput against the p99 time to first token, labelled by concurrency: the curve climbs steeply to about 5 400 tokens per second and then turns over, with the 128-client point far to the right at several hundred milliseconds.](docs/img/throughput-vs-tail.svg)

- **Batching is worth 16.4x**, up to the 64 sequences a step holds. Past that, clients
  queue, and [throughput does not show it](docs/batching.md#the-part-of-it-anybody-is-waiting-for).
- **The key/value cache is worth 1.98x** at 64 clients asking for 30 tokens, and
  [more the longer they ask for](docs/kv-cache.md#nine-hundred-tokens-again-with-the-cache):
  at 900, on an RTX 5070 Ti Laptop, 16 clients get 2 230 tokens a second instead of 209.
- **PyTorch is 1.57x faster** with the same weights on the same card, at the width this
  serves at. On very small steps [braid's engine is 2 to 3x faster](docs/pytorch.md#then-speed).
- **A worker can be killed under load** and nobody's request fails. With its cache warm,
  the text comes out [the same character for character](docs/kv-cache.md#what-the-cache-is-not-allowed-to-cost).
- **Sharing a batch does not change the answer**: no token differed in
  [25 000 draws](docs/isolation.md) with the cache off or in 5 000 with it on. That is
  measured and not guaranteed.

## What it is not

- **Not a language model worth talking to.** It learned characters from the source of two
  repositories. It is here for the arithmetic it takes to run.
- **Not more than one GPU.** One worker computes at a time. More of them are
  [redundancy and not capacity](docs/failover.md#what-a-pool-is-not).
- **Not measured by anybody else.** The table above is from before the last change of
  protocol. [The same one has been taken since](docs/batching.md#the-same-table-on-a-second-card),
  on a second card, and no push to this repository ever runs a CUDA kernel:
  [docs/building.md](docs/building.md#testing-it) says what runs where.
- **Not kind to everybody else when a long prompt arrives.** A prompt goes through in one
  step, however long it is, and the whole batch waits for it. Sixteen of a thousand
  characters arriving together take 0.4 s.
- **Not something to put on the internet by itself.** There is a bearer token and a rate
  limit, no TLS, and it refuses to listen beyond loopback without the token.

## How it is put together

**One goroutine owns the batch.** Admission, cancellation, deadlines and sampling happen
in one loop, so there is no lock to get wrong in the hot path. The loop knows a
`Backend`, an interface small enough that all of it is tested with no model present.

**The scheduler has the only copy of what a sequence has said.** Every step sends whole
windows and the worker's cache is a shortcut it may or may not have, which is what makes
a failover a retry of the same bytes.

**The model is another process.** cgo cannot link what nvcc builds on Windows, and a pipe
has no ABI to disagree about. It cost
[1.4% of a step](docs/step-cost.md#and-the-pipe-went-under-the-noise-and-came-back) at 32
clients, before the cache made steps shorter, and it makes a worker something that can be
killed.

**The queue says no.** Past its depth the answer is a 429, and a request that could not
start in time is turned away before it has cost anything.

| | |
|---|---|
| [docs/batching.md](docs/batching.md) | what batching buys, and what overload does to it |
| [docs/step-cost.md](docs/step-cost.md) | where a step's time went, and a 5.9x that was padding |
| [docs/kv-cache.md](docs/kv-cache.md) | the cache: how it works, and the ways it was slower than not having one |
| [docs/isolation.md](docs/isolation.md) | what a batch may change about an answer |
| [docs/failover.md](docs/failover.md) | workers that die, and workers that hang |
| [docs/postmortems.md](docs/postmortems.md) | the bugs that every instrument said were not there |
| [docs/pytorch.md](docs/pytorch.md) | the same weights in PyTorch |

```
cmd/braid/          the server
cmd/braidload/      the load generator that prints and records the tables
internal/sched/     the loop: admission, batching, cancellation, stats
internal/backend/   what the loop runs on: the mock, the worker process, the pool
internal/api/       HTTP, server-sent events, metrics
internal/kvmem/     what the cache costs in memory
engine/             the C++ side: the model, the trainer, the worker, its tests
bench/              the PyTorch reference, and recorded runs
third_party/        cpp-ai-engine, pinned as a submodule
```

## Next

1. **Every table again, on a card, recorded**: with the current protocol, and with
   generations of 900 tokens, which is what the cache was for.
2. **A cache allocated in blocks.** A slot is a whole context whether the row has
   twenty-nine positions or nine hundred, and
   [that room is what a cached step costs](docs/kv-cache.md#the-cache-is-built-and-what-it-costs-is-the-room-you-gave-it).
   The allocator is [on a branch](https://github.com/DanielPastor05/braid/tree/design/paged-attention),
   waiting for a kernel that attends over a table of blocks.
3. **Admission by memory** and not by number of requests, once there are blocks to count.
4. **Server against server**: the same weights behind a small PyTorch server that batches
   too.
5. **The load generator on another machine**, since it shares a CPU with what it measures.

## How this was built

With heavy AI assistance, the same as
[cpp-ai-engine](https://github.com/DanielPastor05/cpp-ai-engine#how-this-was-built),
and it is said here for the same reason: a reader who works it out for themselves
has been told something the author would rather they had not noticed.

The design decisions are mine and they are the part worth reading — a worker
that holds nothing only it has so failover is a retry, one goroutine so the batch has no locking to get
wrong, a `Backend` seam narrow enough to test the scheduler with no model
present. So is the discipline the measurements are held to: every number in
these pages was produced by running the thing, several of them contradicted what I
expected, and the ones that turned out wrong were corrected in place rather than
quietly replaced.

Four of those corrections are still in [the docs](docs/) on purpose. A speedup credited
to the wrong change and fixed upstream in a second pull request. A 2.6× that was
forward-time only and smaller end to end. A 64× over-copy that reads like a
catastrophe in the source and measured at 8%. And the largest: a headline
speedup of 7.5× that turned out to be mostly a fact about a model too small to
serve. Leaving them visible is the only way the rest of the numbers mean
anything.
