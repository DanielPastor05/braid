# Building it

The Go server needs nothing but Go. The worker needs a C++17 compiler, CMake, CUDA and
the submodule. On Windows the compiler has to be MSVC, because that is the one nvcc
takes:

```bash
git clone --recurse-submodules https://github.com/DanielPastor05/braid
```

```bash
cmake -B build -S engine -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

```bash
./build/braid_train . models/charlm 6000
```

The engine compiles its kernels for `86`, a 30-series card. For another one, add its own
number, such as `-DCMAKE_CUDA_ARCHITECTURES=120` for a 50-series.

**Without a card**, `-DBRAID_CUDA=OFF` builds the same worker on the engine's CPU backend.
It is far too slow to measure and right in every other respect. Training is out of the
question there, and zero steps writes a checkpoint that has learned nothing, which is
all most of the tests need:

```bash
cmake -B build -S engine -DCMAKE_BUILD_TYPE=Release -DBRAID_CUDA=OFF && cmake --build build
```

```bash
./build/braid_train . models/charlm 0
```

## Testing it

`go test ./...` needs neither a worker nor a model, and skips what does.

The rest take the worker and the checkpoint from the environment, and on a GPU they
want the card to themselves:

```bash
BRAID_WORKER="$PWD/build/braid_worker.exe" BRAID_MODEL="$PWD/models/charlm" go test -p 1 ./internal/... -count=1
```

**`-p 1` is not decoration.** Go runs separate packages in parallel by default,
`internal/backend` and `internal/sched` both start real workers, and
`internal/sched`'s failover tests start a *pool* of them. At a 256-id context
they fitted on one card together. At 1024 they do not, and the symptom is not an
out-of-memory message but a worker that stops answering and a test that reports
`did not answer within 30s` — which reads like a hang and is a queue for memory.

**CI runs some of these and not all of them.** On every push it types the README's first
command, runs the mock-backed suite with the race detector, holds the hot loop to its
allocations, fuzzes the response parser for a minute, and then builds the worker for a
CPU and runs the tests about the protocol, the cache's bookkeeping and a worker killed
halfway. What no push covers is every CUDA kernel, the divergence measurements and the
chaos harness at full size. No runner GitHub gives away has a card, so those run on
one desk.

The `gpu` job in `.github/workflows/ci.yml` is how, and it runs: a
self-hosted runner labelled `gpu` is registered, and the whole suite passes
against the card from CI — api, backend, kvmem, sched, plus cached-decode
parity. Three failures on the way there were findable no other way, and one of
them was that the job had been picking its shell by luck rather than naming it.

**It is still `workflow_dispatch` only, and there is no `schedule:`.** Both are
deliberate. A `push` trigger with no matching runner queues forever and reports
as pending, which looks like coverage and is worse than nothing — and the same
argument applies to a cron on a runner that is somebody's desktop: with the
machine off, a scheduled run waits up to twenty-four hours and then fails.
Nobody has to *start* the runner any more (a logon task does that), but somebody
still has to press the button, so a regression in a kernel can sit on `main`
until they do. That is the honest version of the badge.

Not a Windows service, which is the obvious way to start a runner and the wrong
one here: a service runs in session 0, and CUDA on a WDDM consumer card is not
available there. It would start cleanly and run the GPU job without a GPU.

## Training the model

Training is about 35 minutes on a 3060 Ti and lands at **1.51 bits/char** — worse
than the 0.97 the same model reached at a 256-id context, and worth saying
plainly rather than swapping the number and moving on.

The cause is in `engine/train.cpp`: attention keeps `(batch, heads, S, S)` scores
alive for the backward pass, so at 1024 that is 100 MB a block against 25 MB at
256, and `kBatch` had to come down from 16 to 4 to fit on an 8 GB card. Four
sequences of 1024 is the same 4 096 tokens a step that sixteen of 256 was — but
it is a quarter as many *independent draws* from the corpus, and over the same
6 000 steps that is 24 000 windows seen rather than 96 000. On a corpus this
small the loss is largely measuring how much of it the model has memorised, and
it saw a quarter as many places to memorise.

That is the arithmetic; the attribution is inference from it, not a controlled
result — testing it properly means a second 35-minute run at 6 000 steps and
`kBatch` 4 against one at 24 000, and the serving measurements this checkpoint
exists for do not depend on the answer.

The corpus is both repositories' own sources and documentation — a megabyte,
which is far too little for ten million parameters either way: the model
memorises it rather than learns from it, and what it writes is worth reading as
evidence that the machinery runs and nothing more. **What the checkpoint is for
is arithmetic, not prose** — the serving measurements do not care what it
learned, only how much work it takes to run, and 1.51 bits/char costs exactly the
same number of FLOPs as 0.97 would.

The checkpoint is 43 MB and is not committed, because `braid_train` is seeded and
reproduces it from the same checkout. Another checkout is another corpus, down to the
number of symbols in the alphabet.
