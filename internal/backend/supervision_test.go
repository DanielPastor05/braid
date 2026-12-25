package backend

import (
	"context"
	"errors"
	"os"
	"testing"
	"time"
)

// kill ends a worker the way the operating system would.
func kill(t *testing.T, pid int) {
	t.Helper()
	victim, err := os.FindProcess(pid)
	if err != nil {
		t.Fatalf("finding worker %d: %v", pid, err)
	}
	if err := victim.Kill(); err != nil {
		t.Fatalf("killing worker %d: %v", pid, err)
	}
}

// TestADeadWorkerIsNoticedWithoutAStep: a death used to be found by the next step
// that tripped over it, so an idle server whose only worker had been killed went
// on reporting one live worker for as long as nobody asked it for anything. That
// is exactly what a readiness probe exists to find out first.
func TestADeadWorkerIsNoticedWithoutAStep(t *testing.T) {
	exe, prefix := startFake(t, "normal")
	pool, err := NewPool(exe, prefix, 1, WorkerOptions{}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()
	if !pool.Ready() {
		t.Fatal("a pool with a live worker says it is not ready")
	}

	// The replacement cannot come up, so what follows is the death and not a
	// race with the recovery.
	t.Setenv(fakeWorkerEnv, "stillborn")
	kill(t, pool.Pids()[0])
	waitForLive(t, pool, 0)
	if pool.Ready() {
		t.Error("a pool with no live worker says it is ready")
	}

	// And once a worker can start again, nobody has to intervene.
	t.Setenv(fakeWorkerEnv, "normal")
	waitForLive(t, pool, 1)
	if !pool.Ready() {
		t.Error("the pool recovered and still says it is not ready")
	}
}

// TestAPoolOfOneWaitsForTheReplacement: with one worker there is nobody to fail
// over to, but there is about to be. Failing at once would drain the whole queue
// into errors in the second it takes to load a model.
func TestAPoolOfOneWaitsForTheReplacement(t *testing.T) {
	exe, prefix := startFake(t, "normal")
	pool, err := NewPool(exe, prefix, 1, WorkerOptions{}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	if err := step(t, pool, 1); err != nil {
		t.Fatalf("before the kill: %v", err)
	}
	kill(t, pool.Pids()[0])
	if err := step(t, pool, 2); err != nil {
		t.Errorf("the step was failed rather than given to the replacement: %v", err)
	}
	if stats := pool.PoolStats(); stats.Deaths != 1 || stats.Restarts != 1 {
		t.Errorf("one kill was recorded as %+v", stats)
	}
}

// TestThePoolKeepsToOneWorker is what makes failover and the cache compatible.
//
// The pool used to hand each step to the next worker round the ring. The cache
// lives in the worker, so with three of them every sequence met a worker that had
// last seen it three steps ago, and every step refilled every row from scratch:
// redundancy that quietly turned the cache off.
func TestThePoolKeepsToOneWorker(t *testing.T) {
	exe, prefix := startFake(t, "normal")
	pool, err := NewPool(exe, prefix, 3, WorkerOptions{Cache: true, CacheSlots: 2}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	ids := []int32{1, 2, 3}
	for range 12 {
		_, err := pool.Step(context.Background(), [][]int32{oneWindow(ids...)}, []int32{int32(len(ids))},
			[]Slot{{Row: 0, Owner: 1}}, []float32{0.7}, []uint64{1})
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, 9)
	}
	if got := pool.Timings().Refills; got != 1 {
		t.Errorf("one sequence was refilled %d times over twelve steps, want once", got)
	}
}

// TestARefusedBatchCostsNoWorker: a worker that has read the whole frame and says
// no is a healthy worker. Retiring it, and then its neighbours in turn as each
// gives the same answer, turned one bad batch into an outage.
func TestARefusedBatchCostsNoWorker(t *testing.T) {
	exe, prefix := startFake(t, "refuse:1")
	pool, err := NewPool(exe, prefix, 2, WorkerOptions{}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	if err := step(t, pool, 1); err != nil {
		t.Fatal(err)
	}
	if err := step(t, pool, 2); !errors.Is(err, ErrRefused) {
		t.Errorf("the refusal arrived as: %v", err)
	}
	if err := step(t, pool, 3); err != nil {
		t.Errorf("the worker was not usable after refusing: %v", err)
	}
	if stats := pool.PoolStats(); stats.Deaths != 0 || stats.Failovers != 0 {
		t.Errorf("a refusal was recorded as a failure of the worker: %+v", stats)
	}
}

// TestABatchTheServerBuiltWrongCostsNoWorker is the same, one step earlier: these
// never reach the pipe, so they cannot be any worker's fault.
func TestABatchTheServerBuiltWrongCostsNoWorker(t *testing.T) {
	exe, prefix := startFake(t, "normal")
	pool, err := NewPool(exe, prefix, 2, WorkerOptions{}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	_, err = pool.Step(context.Background(), [][]int32{oneWindow(1)}, []int32{0}, nil, []float32{1}, []uint64{1})
	if err == nil {
		t.Fatal("a row of no length was accepted")
	}
	if stats := pool.PoolStats(); stats.Deaths != 0 || stats.Live != 2 {
		t.Errorf("a mistake on this side of the pipe cost the pool a worker: %+v", stats)
	}
}

// TestABatchThatKillsWorkersIsNotTriedOnAllOfThem: one death may be the worker's
// fault. Two in a row over the same batch are the batch's, and trying it on
// whoever is left takes down everybody else's requests with it.
func TestABatchThatKillsWorkersIsNotTriedOnAllOfThem(t *testing.T) {
	exe, prefix := startFake(t, "poison:66")
	pool, err := NewPool(exe, prefix, 4, WorkerOptions{}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	if err := step(t, pool, 66); err == nil {
		t.Fatal("the poisoned batch was served")
	}
	if deaths := pool.PoolStats().Deaths; deaths != 2 {
		t.Errorf("one batch killed %d workers, want it given up on after 2", deaths)
	}
	if err := step(t, pool, 1); err != nil {
		t.Errorf("the next batch was not served: %v", err)
	}
}

// TestAWorkerThatKeepsDyingIsRestartedLessAndLess: a worker that comes up and
// falls straight over again used to be restarted as fast as it could die, which
// on a real one is a model load a second for as long as the fault lasts.
func TestAWorkerThatKeepsDyingIsRestartedLessAndLess(t *testing.T) {
	exe, prefix := startFake(t, "flash")
	pool, err := NewPool(exe, prefix, 1, WorkerOptions{}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	time.Sleep(1200 * time.Millisecond)
	// Waits of 100, 200, 400 and 800 ms: four restarts would take 1.5 s, before
	// counting the time to start a process.
	stats := pool.PoolStats()
	if stats.Restarts < 1 {
		t.Errorf("it was never restarted at all: %+v", stats)
	}
	if stats.Restarts > 4 {
		t.Errorf("restarted %d times in 1.2 s, with nothing slowing it down", stats.Restarts)
	}
}

// TestTimingsDoNotWaitForAStep: /metrics and /stats read these, and a step holds
// the pipe for as long as it takes. A scrape that waited for the step would go
// quiet exactly when a worker hangs, which is when somebody is looking.
func TestTimingsDoNotWaitForAStep(t *testing.T) {
	exe, prefix := startFake(t, "hang:0")
	pool, err := NewPool(exe, prefix, 1, WorkerOptions{StepTimeout: 2 * time.Second}, quiet())
	if err != nil {
		t.Fatalf("starting the pool: %v", err)
	}
	defer pool.Close()

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = pool.Step(ctx, [][]int32{oneWindow(1)}, []int32{1}, nil, []float32{1}, []uint64{1})
	}()
	time.Sleep(200 * time.Millisecond) // the step is on the wire and unanswered

	asked := time.Now()
	_, _, _ = pool.Timings(), pool.PoolStats(), pool.Pids()
	if waited := time.Since(asked); waited > 200*time.Millisecond {
		t.Errorf("reading the counters waited %v behind a hung step", waited)
	}
	cancel()
	<-done
}
