package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Open-loop arrivals, because the closed loop flatters the server and this page
// quotes its numbers.
//
// `sweep` holds n requests in flight and starts a new one whenever one finishes.
// That is a closed loop, and a closed loop cannot overload anything: the arrival
// rate is throttled by the completion rate, so as the server slows down the load
// politely slows down with it. Every tail latency measured that way is the tail
// of a system that was never pushed past what it could take.
//
// Real traffic does not wait. Requests arrive when they arrive, and the queue
// grows when they arrive faster than they leave -- which is the regime the
// interesting failures live in and the one the closed loop cannot reach.
//
// So: arrivals at a fixed mean rate with exponential gaps, which is a Poisson
// process. Exponential rather than a fixed interval because evenly spaced
// arrivals never coincide, and coincidence is what makes a queue.

// schedule is when each request is due, counted from the start of the run.
//
// All of it is drawn before the first request goes. The first version of this slept
// each gap after sending the request before it, so every oversleep pushed back all
// that followed: a run labelled 1200 a second sent 630, and the rows past the knee
// were about a load nobody had asked for. An instant that is already on paper does
// not move, and a request that misses its own is sent at once.
func schedule(rate float64, hold time.Duration, seed uint64) []time.Duration {
	rng := rand.New(rand.NewPCG(seed, 0x9E3779B97F4A7C15))
	due := make([]time.Duration, 0, int(rate*hold.Seconds())+16)
	for at := 0.0; ; {
		// Exponential with mean 1/rate, by the inverse CDF: the same method the
		// sampler in the worker uses on a different distribution.
		at += -math.Log(1-rng.Float64()) / rate
		if at >= hold.Seconds() {
			return due
		}
		due = append(due, time.Duration(at*float64(time.Second)))
	}
}

// arrive sends each request when it is due, without waiting for any of them, and
// returns every sample.
//
// The number in flight is not bounded here on purpose. Bounding it would be the
// closed loop again by another name, and what this is for is the case where more
// arrive than can be served. What bounds it in practice is the server: it
// refuses with a 429 once its queue is full, and those refusals are part of the
// measurement rather than an error in it.
//
// Each request's clock starts when it was due and not when it went. The difference
// is the harness being behind, and a harness that forgives itself for that leaves
// out the waiting it caused -- which happens in the busy stretches, the ones the
// run is about.
func arrive(client *http.Client, addr string, due []time.Duration, load workload, seed uint64) []sample {
	out := make([]sample, len(due))
	var wg sync.WaitGroup
	start := time.Now()
	for i, offset := range due {
		at := start.Add(offset)
		time.Sleep(time.Until(at))
		wg.Go(func() { out[i] = generate(client, addr, load, seed+uint64(i), at) })
	}

	// Everything already sent is still owed an answer. A run that stopped
	// measuring at the deadline would drop precisely the slowest requests, which
	// are the ones the open loop exists to see.
	wg.Wait()
	return out
}

// runOpenLoop sweeps offered arrival rates and prints what the server did with
// each, which is a different table from the closed loop's because the columns
// mean different things.
//
// The closed loop asks "with n clients, how fast?". This asks "offered r
// requests a second, how many arrived, how many were served, and what did the
// ones that were served wait?" -- and past capacity the answers stop tracking
// the question, which is the point.
func runOpenLoop(client *http.Client, addr, spec string, hold time.Duration, load workload, run *record) {
	fmt.Print(run.header())

	var seed uint64 = 20260831
	for _, field := range strings.Split(spec, ",") {
		rate, err := strconv.ParseFloat(strings.TrimSpace(field), 64)
		if err != nil || rate <= 0 {
			fatal("not an arrival rate: %q", field)
		}

		before, err := readStats(client, addr)
		if err != nil {
			fatal("reading stats: %v", err)
		}

		start := time.Now()
		samples := arrive(client, addr, schedule(rate, hold, seed), load, seed)
		elapsed := time.Since(start)
		seed += uint64(len(samples)) + 1

		after, err := readStats(client, addr)
		if err != nil {
			fatal("reading stats: %v", err)
		}

		l := summarise(samples, before, after, elapsed, run.SLOMS)
		l.Offered = rate
		run.Rows = append(run.Rows, []level{l})
		fmt.Print(run.row([]level{l}))
		complain([]level{l})
	}
}
