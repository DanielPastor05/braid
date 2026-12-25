# When a worker dies, or stops answering

## Why the model runs in another process

`nvcc` on Windows compiles only through MSVC. cgo links only through a
GCC-compatible toolchain. A C++ static library from one is not linkable by the
other, so the engine cannot be linked into the Go binary at all.

A pipe has no ABI to disagree about. `braid_worker` is a C++ process that owns
the model and answers step requests over stdin and stdout in a fixed binary
frame; the Go side writes `n` windows and reads `n` ids back, plus the timings
and counters it needs to say where the step went.

It cost about 12% of a step on the small model and
[1.4% now](step-cost.md#and-the-pipe-went-under-the-noise-and-came-back), having spent a
while under the noise floor in between. What falls out of the boundary is the
shape the pool needs: a worker is a thing that can be killed.

## Killing a worker under load

`-workers N` puts a pool behind the scheduler. The scheduler does not know: a
`Pool` is a `Backend` like any other, and nothing in `internal/sched` changed to
support this.

That is not luck. **A worker holds nothing between steps that only it has.** The
sequence's history lives in the scheduler and every step sends the whole window, so a
step that fails on one worker is asked of the next, with the same bytes, and the caller
cannot tell. What a worker does hold is [the cache](kv-cache.md#what-the-cache-is-not-allowed-to-cost),
and the next one fills its own from the window it was sent.

512 generations of 60 tokens at sixteen clients, twice, against the same server, before
there was a cache:

| | requests | tokens/s | TTFT p50 | TTFT p95 | failed |
|---|---|---|---|---|---|
| nothing dies | 512 | 1 466 | 21 ms | 26 ms | 0 |
| one worker killed mid-run | 512 | 1 500 | 18 ms | 25 ms | **0** |

`Stop-Process -Force`, not a signal: a signal would exercise the shutdown path,
which is not the path in question. One death, one failover, one restart, and the
tail did not move. The killed run came out marginally *faster*, which is the
noise band saying the difference is not measurable.

The load is 512 requests rather than the 128 this used to run, and that is worth
a sentence. The first attempt after the step got faster reported a beautifully
clean result and the harness refused it: **`THIS RUN PROVES NOTHING: the pool
never saw a death`**. The whole run now finishes in four and a half seconds, so a
kill fired at the four-second mark landed after the last step the victim would
ever be asked for. The check exists because an earlier version of this harness
killed a stray worker from a previous run and reported a clean result, and it
caught its second distinct way of proving nothing.

**The blast radius of a worker dying is exactly one step**, because the
scheduler advances the batch one step at a time and that worker was holding
exactly one. This is a consequence of the design rather than a recovery
mechanism that had to be engineered: there was nothing to lose, so nothing was
lost. It is also the property a cache could have spent, and
[a test holds it to not doing so](kv-cache.md#what-the-cache-is-not-allowed-to-cost).

### What a pool is not

**It is not capacity.** The scheduler steps serially, so at any instant one
worker is computing and the rest are idle — three workers reach the same
throughput as one, which the table above shows by matching the single-worker
figure to within noise. The pool buys redundancy and nothing else on one card.

### What the pool does about a death

There is always a pool, also with `-workers 1`, because a server with one worker needs
its replacement more than any other.

- **One worker computes and the rest stand by**, with the model already loaded. It is
  the same one from step to step, since its cache is the one that is warm.
- **A death is noticed when it happens** and not at the next step. Each worker has
  somebody waiting on its process.
- **The replacement starts in the background**, after 100 ms, and then after twice as
  long each time one does not start or does not last, up to five seconds. A bad
  checkpoint is a line in the log every five seconds and not a spawn loop.
- **A step is tried on two workers at most.** One death may be the machine's doing. If
  the same batch kills a second, it is the batch, and the requests in it get the error
  instead of taking every worker there is down with them.
- **A step the worker refuses is not tried again**, and does not cost the worker its
  life. Refusing means the frame asked for something impossible, and another worker
  would say the same.
- **With nobody left, the step waits for the replacement** and `/readyz` answers 503
  meanwhile, so whatever is in front can send new work elsewhere.

A worker is live when it has said so: it speaks first, once the weights are loaded,
naming its protocol, its context and its alphabet. One that says something else is
turned away with the two versions in the log, and one that says nothing within
`-start-timeout` is given up on.

## The failure that a dead process cannot stand in for

A worker that dies closes its pipe and the next read fails at once. That is the
easy failure, it is what the chaos tests kill, and it was the only one this
server survived.

A worker that is **alive and silent** — a wedged kernel, a driver reset that
leaves the process up — holds the pipe open, and a pipe read has no timeout of
its own. `Backend.Step` had no context and no deadline, so that read blocked the
scheduler's single goroutine forever: every request behind it stalled, every new
one queued, and `/healthz` went on answering that the server was fine. It was
the worst bug in this repository and nothing in it could have found it, because
every test killed processes rather than freezing them.

`Step` now takes a context and each worker enforces its own ceiling. On expiry
the process is killed rather than abandoned, and that is not tidiness: the
protocol carries no request identifier, so a worker that answered late would
answer the *next* step with this step's ids and nothing could notice. Killing it
turns a hang into a death, which the pool already knows how to handle.

Reviewing that fix found the same bug twice more, one layer down. The reap after
the kill waited on its goroutine without a bound — correct exactly when the kill
lands, and the original hang again when it does not. And `Close` waited on
`cmd.Wait` without a bound, which mattered because `retire()` closed from the
scheduler's own goroutine, and a worker wedged in a kernel call is not reading
its stdin to be asked to stop. Both are bounded now, and the closing is done elsewhere.

Three tests hold it, all in CI, none needing a GPU. The fake worker grew a
`hang` mode: read the frame, answer never, stay alive. Writing it took two
attempts — the first parked in `select{}`, which the Go runtime calls a deadlock
and answers by killing the process, producing the immediate EOF the mode existed
to avoid. The assertion caught it. A weaker one would have passed.
