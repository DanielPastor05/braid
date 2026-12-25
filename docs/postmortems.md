# Bugs worth writing down

Ones where the output was wrong or somebody waited for ever, and every instrument there
was said the server was fine. A hung worker has [its own place](failover.md#the-failure-that-a-dead-process-cannot-stand-in-for),
and the ones that only cost time are in [kv-cache.md](kv-cache.md#four-bugs-and-the-two-that-a-component-benchmark-could-never-find).

## The bug no number could have shown me

Every measurement this project had published was taken while the model was being fed
garbage, and every measurement was correct.

The scheduler handed the backend a fixed 256-id window per sequence. A sequence
shorter than that had to be padded, and until 2026-08-26 the padding went at the
**front**: real ids at the end of the row, zeros before them. That is the
conventional choice, and with a causal mask it is wrong.

A causal mask hides the *future*. Position `i` may attend to `0..i` and nothing
beyond. It says nothing about padding, because padding is not a concept the mask
has — so the row being sampled, the last one, attended to every pad id in front
of it as though it were context. And id 0 in this alphabet is a **tab**.

A five-character prompt therefore reached the model as 251 tabs followed by
`func `, and the model did the only reasonable thing with that. Both samples
below are a single line, wrapped here to fit, with newlines and tabs shown as
escapes:

```
prompt: "func "
int64\n\t\t\t\t}\n\t\t\t\t\t\t\t\t\t\t\t\t}()\n\t\t\t\t\t\t})\n\t\t\t\t\t}()\n\t\t\t\t\tin =
append(io.channex, want)\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t
```

Same model, same weights, same seed, with the padding moved to the back and the
sampling told where the sequence actually ends:

```
prompt: "func "
index not of the output");\n    check_throws([&] { (void)A.slice(0, 0, 0); },
"positional_enconding throws");\n\n    // The one-thread engine` no is a decision
that is already the asserts a hang the\n
```

Still a 10 M-parameter character model trained for 24 minutes — it is not
*right*, it was never going to be right. But it is now answering the prompt.

The load harness sends `"the engine "`, eleven characters. **Every throughput
number this page used to quote was measured with the model reading 245 tabs.**
Those numbers were not wrong for what they measured — the tensor is the same
shape either way, the same 176 kernels ran, and a pad id costs exactly what a
real id costs. They were simply never about generating anything.

They did not survive long. Once the padding was at the *back* it was obvious that
nobody read its logits either, and
[not computing it at all](step-cost.md#the-two-hundred-and-fifteen-positions-nobody-read) was
worth 5.9x — so the fix that made the output mean something also made the numbers
that described it obsolete within a day.

**What makes this worth writing down is that nothing in the repository could
have caught it.** Twenty-eight tests at the time, a measured divergence rate, percentiles, a
kernel counter, a chaos harness that kills processes under load — and a model
conditioned on 245 tabs satisfies every one of them. It is deterministic. It is
invariant to batch size. It fails over cleanly. Re-running the sweep of the time after
the fix gave the same counts to the digit — 2 880 forward passes at one client,
187 at sixteen, 176 kernels a step at every size — because the tensor is the same
shape either way and the padding costs exactly what text would have cost. The bug
lived in the one place none of the instruments pointed: whether the output
*meant* anything.

I found it by reading generated text for an unrelated reason.

The fix is the padding on the right, plus a per-row length in the frame so the
worker samples at position `length-1` instead of at the end of the window:

```
request   u32 magic 'B','R','D','6'      was BRD5
          u32 n
          i32 ids[n * kSeqLen]           right-padded now
          i32 length[n]                  new: real ids in each row
          f32 temperature[n]
          u64 seed[n]
```

The length cannot be inferred from the window — id 0 is a legal id — so it is a
field, and adding a field is what the version in the magic is for. Both sides
reject a length outside `1..kSeqLen` rather than clamping it: a length that
disagrees between the two ends means the frame is being misread, and sampling
some other position would answer the wrong question convincingly.

`TestWindowIsRightPadded` holds the scheduler to the new shape, including the
case that only exists now — the loop reuses one backing array across steps, so
with the padding at the back a short sequence lands on top of a longer one's ids
and the stale tail sits exactly where a backend that ignored `length` would read
it as context.

One consequence beyond correctness: a token's position no longer changes as the
sequence grows, up to the full context. That is the precondition for
[a key/value cache](kv-cache.md), which is worthless if every step renumbers every
token.

## The slot nobody had taken, given back

Found by reading rather than by measuring, and it had been there since cache slots were
added.

**A request cancelled while it was still in the queue gave back a cache slot it
had never taken.** `sequence.slot` began at the zero value, and zero is a slot.
Nothing takes one until `begin()`, and `begin()` calls `finish()` *before*
`takeSlot()` on both of its rejection paths — a cancelled context and a missed
`MaxWait`. `finish()` releases, `releaseSlot()` only ignores a negative, and the
zero value is not negative.

The API layer passes `r.Context()`, which Go cancels when a client disconnects.
So an ordinary abandoned request was enough, and the free list only ever grew.
Five of them:

```
free slots: 4 before, 9 after
free list now holds: [3 2 1 0 0 0 0 0 0]
```

`takeSlot` pops from the end, so the next six sequences admitted all got slot 0.

**Sharing a slot is not a slowdown, it is wrong output.** The worker decided a
slot was current by comparing `filled[slot]` against `length-1`, and it had no
notion of *whose* row it was. Two sequences at the same length both skipped the
refill and read each other's keys. At different lengths they merely thrashed,
refilling the same row over and over — which is the same bug presenting as a
performance problem instead of a correctness one, and is why it could have lived
here indefinitely.

It breaks [the property all of this is built on](isolation.md), and the comment on `releaseSlot` says a double release "is a bug that
cannot happen rather than one that is unlikely". The defence was written
correctly and the initialiser walked around it.

The fix is `slot: -1` at construction. The regression test asserts the invariant
that actually matters — **no slot appears in the free list twice** — rather than
the count, because a list of nine distinct slots would pass a length check and
still be wrong. It covers both rejection paths, and it was confirmed to fail
before the fix rather than only to pass after it.

```bash
go test -run TestTheFreeListNeverHoldsASlotTwice -count=2 ./internal/sched/
```

Worth stating plainly: **no existing test caught this.** The invariance test
never cancels a queued request, and the slot-accounting test checks that slots
come back, not that they are not invented. Both were right about what they
measured.

**Neither did the metric, and that was the more useful discovery.** `/metrics`
had exactly one signal aimed at this subsystem — `braid_sequences_uncached_total`
— and the comment beside it said that at a slot per row, any movement means "the
free list is leaking". It watches the list *shrinking*. This bug made it *grow*,
so everybody still got a slot, uncached stayed at zero, and the server reported
perfect health while handing the same row to six sequences.

So there is now a gauge for the thing itself, and the alert on it is an equality
rather than a threshold: free plus live equals the number of slots that exist,
always, so `braid_free_cache_slots > braid_cache_slots` is not a busy server, it
is a bug. The total is exported beside it so the condition can be written without
knowing how the server was configured.

## And the same slot, one owner later

The fix above kept two live sequences off one slot. It did nothing about two that had
the slot one after the other, and that gave the same wrong output by a shorter road.

A slot is not emptied when its sequence ends. The worker called it current when
`filled[slot] == length - 1`, so a newcomer whose prompt came out one id longer than
what the last sequence had left there skipped its refill, and generated the whole
answer from somebody else's keys and values. It takes no cancellation and no race. One
request after another is enough, if their lengths line up.

**What made it bad is that it looks like nothing.** The text is fluent, no counter
moves, and the length matches because matching is what triggers it. The invariance
tests ran with the cache off, and the failover test compares a run with itself.

Every row now carries whose it is next to where it is: a number the scheduler gives
one sequence and never gives another. The worker believes a slot when both agree and
refills it otherwise. Two tests arrange the collision on purpose, and both fail
against a worker that looks only at the length:

```bash
go test -run 'TestTheCacheAgreesWithRecomputing|TestARecycledSlotOnTheRealModel' ./internal/backend/ ./internal/sched/
```

They need a worker, and not a card: CI builds one for the CPU and runs them on every
push. `braid_cache_refills_total` is the signal that was missing. A sequence that takes
a slot has to refill it once, so refills that stay behind the sequences being cached
mean slots are being believed that should not be.

## Close said it failed everything in flight, and left the queue out

Found in the same pass, fixed in the same commit, and it never reached the
server. `Close` stops the loop and fails what the loop is holding — but the loop
returns on stop *without draining the queue*, so a request that had been accepted
and not yet admitted never had its stream closed and never received a `Result`.
A caller ranging over the token channel waited for ever. Measured: four of six.

`cmd/braid` does not hit it, and the reason is worth keeping because it was an
accident of ordering that happened to be right: `main` stops the listener first
with a ten-second grace, so the queue drains while the handlers do, and the
process exits straight after. The promise in `Close`'s own documentation was
still false for anyone else.

Draining is most of the fix and not all of it. `Submit` checks `stop` and then
sends, which are two steps, and `Close` can run between them — the check passes,
the loop exits, the drain finds an empty queue, and *then* the send lands in a
channel nobody will ever read. So `Submit` now holds a read lock across both
steps and `Close` takes it for writing before draining, which makes the drain the
last word rather than a race with the next arrival. Read-held, so submissions do
not serialise on each other, and the loop goroutine never touches it: the hot
path still has no lock.

```bash
go test -run 'TestCloseAnswersRequestsStillInTheQueue|TestSubmitAcceptedAfterCloseIsAnswered' -count=1 ./internal/sched/
```

One note on the test for the gauge in [the slot story](#the-slot-nobody-had-taken-given-back),
which came out of the same pass. The first version of it passed with the counter deliberately broken:
every request in it was cancelled before admission, so the code path that *takes*
a slot never ran. The token channel is buffered to `MaxTokens`, so a fast backend
finishes a sequence whether or not anyone is reading it, and holding the reader
holds nothing. It needed a slow backend to hold a slot at all. A test that passes
without reaching the code it names is worse than no test, because it also reports
that the area is covered.

## The request side of the pipe gets the cap the reply side got

The worker read the row count off the wire as a `uint32` and sized five arrays
from it — `n` times the context — and read slot indices the same way and
subscripted the pool with them. Neither had a bound, and the pool grew to
fit whatever arrived.

**This is not a vulnerability and it is worth fixing anyway.** Nothing but this
server writes to that pipe; the worker is its child process and there is no
network in between. What the bound buys is that a scheduler getting its
bookkeeping wrong arrives as a refusal naming the number instead of as a
multi-gigabyte allocation with no message — and the free-list bug above is
exactly what a scheduler getting its slot bookkeeping wrong looks like.

The asymmetry is the interesting part: **the same class was found by fuzzing on
the *reply* side of this same pipe** and capped at 64 KiB there, with a comment
saying that a length read at the wrong offset is a request to allocate. The
lesson was not carried across to the request side.

The server now sends `BRAID_MAX_BATCH` beside `BRAID_CACHE_SLOTS`, and the worker
refuses a frame above either. Refusing rather than clamping is the choice worth
defending: a row index the server should never have sent is a bug in the server,
and quietly serving it is how the free-list bug survived.

One detail that only showed up in the test. A frame refused on its *header* is
refused while the server is still writing the rest of it, so the server's write
fails with a broken pipe and never reads the reply — the caller sees
`the pipe has been ended` and the reason is lost. So the refusal goes to stderr
as well, which the server forwards to its log, and the test asserts the number
reaches the log rather than that the call failed somehow.

```bash
go test -run TestTheWorkerRefusesAFrameAboveItsBounds -count=1 ./internal/backend/
```

A refusal used to cost the worker its life as well, whatever it was about, and with it
the cache of every sequence in the batch. Now only a bad header does, because there the
worker cannot know where the frame ends. A row asking for something impossible in a frame
that arrived whole is answered, and the worker reads the next one.

Two smaller things from the same sweep. **A worker log line over 64 KiB used to
silence the log for the rest of that worker's life**: `bufio.Scanner` stops at
`ErrTooLong`, the forwarding loop exits, and nothing says so — an observability
path failing quietly, which is the worst way for one to fail. The buffer is a
megabyte now and the error is reported either way. And `.gitignore` did not cover
`build-*/`, which `.dockerignore` has covered since the image existed; the
engine's test builds land there and are gigabytes each.
