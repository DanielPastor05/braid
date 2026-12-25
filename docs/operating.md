# Running it

```bash
go run ./cmd/braid -worker ./build/braid_worker -model models/charlm -addr 127.0.0.1:8080
```

Without `-worker` the server runs a mock backend and says so on every startup, because
a server that quietly served plausible nonsense at good latencies is a server whose
numbers end up pasted somewhere. [building.md](building.md) is how to get a worker and
a model.

The server refuses to listen beyond loopback without a bearer token. Give it one in
`BRAID_AUTH_TOKEN` or in a file named by `-auth-token-file`. There is `-auth-token` too,
and an argument is in the process list for anybody on the machine to read. TLS is not
here on purpose: terminate it in front.

`go run ./cmd/braid -help` has every flag and why its default is what it is. The ones
most likely to matter:

| flag | default | |
|---|---|---|
| `-max-batch` | 64 | [measured](batching.md#and-where-the-ceiling-actually-is), and more is slower |
| `-queue` | 256 | requests that may wait before new ones get a 429 |
| `-max-tokens` | 1024 | the longest generation a caller may ask for |
| `-kv-budget-mb` | 0 | memory for the [cache](kv-cache.md), 0 being enough for `-max-batch` |
| `-workers` | 1 | processes behind the scheduler: [redundancy, not capacity](failover.md#what-a-pool-is-not) |
| `-start-timeout` | 2m | how long one may take to load the model |
| `-rate`, `-burst` | off, 16 | requests a second for each client address |

The rate limit goes by the address of the connection, and does not believe
`X-Forwarded-For`, which a client can write. Behind a proxy every client is therefore
one client, and the limit belongs in the proxy.

## Asking it for text

```bash
curl -N http://127.0.0.1:8080/v1/generate -d '{"prompt":"the engine ","max_tokens":40}'
```

| field | default | |
|---|---|---|
| `prompt` | | at least one character, and only the last 1 024 are read |
| `max_tokens` | 200 | |
| `temperature` | 0.8 | |
| `seed` | 0 | the same request with the same seed gives the same answer |
| `max_wait_ms` | none | give up if it has not started by then |

The answer is a stream of server-sent events:

```
event: token
data: {"id":81,"t":"i"}

event: done
data: {"generated":40,"queued_ms":0.1,"first_token_ms":6.2,"total_ms":131.0}
```

There is one `token` event for each token, and joining every `t` gives the text. The
model works in bytes, so a character outside ASCII takes several tokens: `t` is empty
until the last of them, which carries the whole character. If a generation stops in the
middle of one, a last event with no `id` closes it with U+FFFD. A failure after the
first byte arrives as `event: error`, since the status line has gone by then.

Before the stream starts, the answers are 429 with a `Retry-After` when the queue is
full, 401 for a bad token, 400 for a request that makes no sense, and 503 while the
server is shutting down.

## Asking it how it is

| | token | |
|---|---|---|
| `/healthz` | no | 200 while the process is up. A no here means restart it |
| `/readyz` | no | 200 when a step would find a worker, 503 when not. A no here means send work elsewhere |
| `/metrics` | yes | Prometheus text format |
| `/stats` | yes | the same as JSON, with percentiles over recent requests |

The metrics that answer a question on their own:

| | |
|---|---|
| `braid_first_token_seconds`, `braid_between_tokens_seconds` | what a caller feels. Histograms, so quantiles add up across servers |
| `braid_queue_seconds`, `braid_requests_waiting` | whether that is the queue or the model |
| `braid_requests_rejected_total`, `braid_requests_expired_total` | who was told no, and who gave up waiting |
| `braid_step_phase_seconds_total` / `braid_worker_steps_total` | where a step goes, by phase |
| `braid_workers_live`, `braid_worker_deaths_total` | the pool |
| `braid_free_cache_slots > braid_cache_slots` | never true. If it is, [slots are being given back twice](postmortems.md#the-slot-nobody-had-taken-given-back) |

## Three decisions worth the words

**The queue rejects rather than grows.** Past `-queue` the answer is HTTP 429
with a `Retry-After`. An unbounded queue does not make a server faster; it
converts a throughput problem into a latency problem and reports neither.

**Deadlines are about starting, not finishing.** A caller that sets `max_wait_ms` and
waits longer is turned away before its first forward pass, which costs nothing, where
finding out afterwards would have wasted the work. Every step looks through the whole
queue for it, and for callers who have hung up. It used to look only at whoever was next
in line, so with the batch full a deadline of fifty milliseconds could be answered after
five seconds.

**A stream's buffer is exactly `max_tokens` long, so the loop's send can never
block.** The first version capped it at 32 tokens and killed whoever fell
behind, which punished a caller for being briefly behind — HTTP clients are
bursty. Sizing the buffer to the most a request could ever produce removes the
question: a caller that reads nothing at all still completes, buffered, paying
for itself in memory and costing its batch neighbours nothing.

And one that is only visible in what a prompt costs: **only the last 1 024 ids of
a prompt are kept**, the model's context, because `window()` takes the tail and the model has no other
context. Keeping the rest was a caller-controlled allocation with no purpose — at
a 1 MiB body limit and a queue of 256, up to a gigabyte of ids nothing would ever
read. Copied rather than resliced, since `history[len-n:]` would have fixed the
arithmetic and none of the memory.

## What the server says about itself

`/stats` reports the scheduler's counters, the step breakdown when the backend
can produce one, the pool when there is one, and **its own latency** as
percentiles over the last 1 024 completions.

Two of the counters are there for an argument rather than for operations.
`mean_width` is the positions a step actually ran over — the longest row, not the
model's context — and `aligned_step_share` is the fraction of steps whose rows
were all at the same position. The second is what a position-keyed key/value
cache could serve, and
[measuring it is what settled that this server needed another kind](kv-cache.md#and-then-a-position-keyed-cache-can-serve-2-of-steps).

That last part was missing for longer than it should have been. A comment in
`stats.go` said *"a server that computes its own averages is a server that hides
its tail"* — and the file it was written in exposed counters and a mean batch
size. The percentiles lived only in the load harness, which meant this server
could describe its own tail only while somebody was benchmarking it, which is
exactly when a tail matters least.

A window rather than a lifetime, because a p99 over every request since boot is
a number an hour of good service cannot move and an incident an hour ago never
leaves. Rejections are kept out of it: they have no time to first token, and
counting them as zero would drag every percentile down precisely when the server
is overloaded.

## In a container

```bash
docker build -t braid .
```

```bash
docker run --gpus all -v "$PWD/models:/models:ro" -p 8080:8080 -e BRAID_AUTH_TOKEN braid
```

Two stages and two toolchains, because the two halves cannot be built by the same
compiler — which is [the same reason they are two
processes](failover.md#why-the-model-runs-in-another-process). The runtime layer is CUDA's
*runtime* image rather than *devel*: the toolkit is a build dependency and
carrying it would add gigabytes nothing runs.

The model is not baked in. `braid_train` writes a 43 MB checkpoint that is
reproducible from a seed, so an image carrying one would be shipping a build
artifact with a copy of two repositories' source inside it. Mount it.

Without `--gpus` the worker starts, logs `cuda no`, and serves from the CPU at a
speed not worth measuring — a real fallback rather than a crash, and the log line
says which one you got. Without a token the server refuses to listen on
`0.0.0.0` at all, which in a container is the useful default: an image that
listens on every interface unauthenticated because it was convenient is how this
goes wrong.

**That command used to run the mock.** Anything after the image name replaces
`CMD`, and `-worker` lived in `CMD`, so passing `-auth-token` dropped it: the
server started on its mock backend and answered with invented text at excellent
latencies, with one warning in the log. The flags are in `ENTRYPOINT` now and
arguments add to them. The `HEALTHCHECK` had a bug of its own, running the load
harness with `-requests 0`, which exits 1 before asking anything, so every
container reported `unhealthy`. It runs `braidload -health` now, which asks `/readyz`.
That and `/healthz` are the two routes outside the guard, because a probe holds no
token, and all they give away is whether the server is up.

A wrong token also costs something now. The rate limit used to sit behind the token
check and is off by default, so guesses were free; there is a separate budget of
ten failed attempts per address, refilling one every five seconds, that exists
whenever there is a token. `braidload` takes the same `BRAID_AUTH_TOKEN` to measure a
server that has one.

CI builds the Go stage on every push. The whole image pulls a five-gigabyte base and
compiles kernels for four architectures, so the `image` job builds it weekly and on
demand, on a hosted runner: that has Docker and no card, which is what building an image
takes. The job then starts it without one, waits for its health check, and has the worker
write a few tokens on the CPU. Nothing in CI has served from that image on a card.

A `.dockerignore` came out of looking: the context was **136 MB**, of which 116
was build output and a 42 MB checkpoint — the exact file the header explains the
image does not carry, copied to the daemon on every build. It is 20 MB now.
