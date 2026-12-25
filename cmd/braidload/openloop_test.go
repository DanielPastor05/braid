package main

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

// TestTheScheduleIsTheRateThatWasAskedFor: the gaps used to be slept one after
// another, each on top of the time the last one overran by, and a run that said
// 1200 requests a second offered 630. The whole schedule is drawn before the first
// request goes, so nothing the machine does can stretch it.
func TestTheScheduleIsTheRateThatWasAskedFor(t *testing.T) {
	const hold = 20 * time.Second
	for _, rate := range []float64{5, 150, 1200} {
		due := schedule(rate, hold, 7)

		// Four standard deviations of a Poisson count.
		want := rate * hold.Seconds()
		if got := float64(len(due)); (got-want)*(got-want) > 16*want {
			t.Errorf("%g a second for %v is %g requests, and %d are due", rate, hold, want, len(due))
		}
		if !slices.IsSorted(due) || due[0] < 0 || due[len(due)-1] >= hold {
			t.Errorf("%g a second: the schedule runs from %v to %v and should stay inside %v",
				rate, due[0], due[len(due)-1], hold)
		}
		if !slices.Equal(due, schedule(rate, hold, 7)) {
			t.Errorf("%g a second: one seed gave two schedules", rate)
		}
	}
	if slices.Equal(schedule(50, hold, 1), schedule(50, hold, 2)) {
		t.Error("two seeds gave one schedule")
	}
}

func stream(w http.ResponseWriter, events ...string) {
	for _, e := range events {
		fmt.Fprintf(w, "%s\n\n", e)
	}
}

var oneOf = workload{maxTokens: 1, temp: 1}

const (
	oneToken = "event: token\ndata: {\"id\":7,\"t\":\"a\"}"
	theEnd   = "event: done\ndata: {\"generated\":1}"
)

// TestAWaitStartsWhenTheRequestWasDue: a harness that falls behind and starts its
// clock when it gets round to sending leaves out exactly the waiting that being
// behind caused.
func TestAWaitStartsWhenTheRequestWasDue(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		stream(w, oneToken, theEnd)
	}))
	defer srv.Close()

	const behind = 80 * time.Millisecond
	got := arrive(srv.Client(), srv.URL, []time.Duration{-behind}, oneOf, 1)
	if len(got) != 1 || got[0].err != nil {
		t.Fatalf("one request came back as %+v", got)
	}
	if got[0].ttft < behind || got[0].total < behind {
		t.Errorf("a request sent %v late reports a first token after %v and an end after %v",
			behind, got[0].ttft, got[0].total)
	}
	if got[0].late < behind {
		t.Errorf("and says it was sent %v late", got[0].late)
	}
}

// TestARefusalIsNotAFailure: a 429 is the server doing its job, and a 500 is not.
// They were one column.
func TestARefusalIsNotAFailure(t *testing.T) {
	var n atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		switch n.Add(1) {
		case 1, 2:
			w.WriteHeader(http.StatusTooManyRequests)
		case 3:
			w.WriteHeader(http.StatusInternalServerError)
		default:
			stream(w, oneToken, theEnd)
		}
	}))
	defer srv.Close()

	samples := arrive(srv.Client(), srv.URL, make([]time.Duration, 5), oneOf, 1)
	got := summarise(samples, stats{}, stats{}, time.Second, 100)
	if got.Completed != 2 || got.Refused != 2 || got.Failed != 1 {
		t.Errorf("%d completed, %d refused and %d failed; want 2, 2 and 1",
			got.Completed, got.Refused, got.Failed)
	}
}

// TestATokenWithoutTextIsAToken: the first byte of an ñ arrives with an id and
// nothing to show for it, and the mark that closes an unfinished character is text
// with no id and no token behind it.
func TestATokenWithoutTextIsAToken(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		stream(w,
			"event: token\ndata: {\"id\":195,\"t\":\"\"}",
			"event: token\ndata: {\"id\":177,\"t\":\"ñ\"}",
			"event: token\ndata: {\"id\":0,\"t\":\"\"}",
			"event: token\ndata: {\"t\":\"\uFFFD\"}",
			theEnd)
	}))
	defer srv.Close()

	if got := generate(srv.Client(), srv.URL, oneOf, 1, time.Now()); got.toks != 3 || got.err != nil {
		t.Errorf("three tokens were counted as %d (%v)", got.toks, got.err)
	}
}

// TestTheHarnessKeepsItsConnections: the default transport keeps two for a host, so
// at any concurrency above that most requests opened a new one, and the handshake
// was in the time to first token.
func TestTheHarnessKeepsItsConnections(t *testing.T) {
	const clients = 16
	var opened atomic.Int64
	arrived := make(chan struct{}, clients)
	release := make(chan struct{})
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		// Held until all of them are here, so that they need a connection each.
		arrived <- struct{}{}
		<-release
		stream(w, oneToken, theEnd)
	}))
	srv.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		if s == http.StateNew {
			opened.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()

	client := newClient("")
	for range 3 {
		go func() {
			for range clients {
				<-arrived
			}
			for range clients {
				release <- struct{}{}
			}
		}()
		for _, s := range arrive(client, srv.URL, make([]time.Duration, clients), oneOf, 1) {
			if s.err != nil {
				t.Fatal(s.err)
			}
		}
	}
	if n := opened.Load(); n > clients {
		t.Errorf("%d clients opened %d connections over three rounds", clients, n)
	}
}

// TestARefusalKeepsItsConnection: past the knee nearly every answer is a refusal,
// and a client that closes on each one opens a connection for each request. At 1200
// a second the operating system ran out of room for them first, and the run was
// about that.
func TestARefusalKeepsItsConnection(t *testing.T) {
	var opened atomic.Int64
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":"the queue is full"}`))
	}))
	srv.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		if s == http.StateNew {
			opened.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()

	client := newClient("")
	for range 10 {
		if s := generate(client, srv.URL, oneOf, 1, time.Now()); !errors.Is(s.err, errRefused) {
			t.Fatalf("a 429 came back as %v", s.err)
		}
	}
	if n := opened.Load(); n != 1 {
		t.Errorf("ten refusals, one after another, took %d connections", n)
	}
}
