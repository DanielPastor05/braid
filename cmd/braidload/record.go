package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strings"
	"time"
)

// record is a whole run: what was asked, of what, and what came back. The tables
// are printed from it whether it has just been measured or was read from a file,
// so a published table and its file cannot say different things.
type record struct {
	Taken   string `json:"taken"`
	Commit  string `json:"commit,omitempty"`
	Command string `json:"command"`
	Backend string `json:"backend"`
	Machine string `json:"machine"`
	Note    string `json:"note,omitempty"`

	Open  bool    `json:"open_loop"`
	SLOMS float64 `json:"slo_ms"`

	// Rows has every repetition of every level and not the median of them.
	Rows [][]level `json:"rows"`
}

func newRecord(backend, note string, sloMS float64) record {
	// The flags that were set, less the one that is a secret.
	command := []string{"braidload"}
	flag.Visit(func(f *flag.Flag) {
		if f.Name != "auth-token" && f.Name != "json" && f.Name != "note" {
			command = append(command, "-"+f.Name, f.Value.String())
		}
	})
	return record{
		Taken:   time.Now().UTC().Format(time.RFC3339),
		Commit:  commit(),
		Command: strings.Join(command, " "),
		Backend: backend,
		Machine: fmt.Sprintf("%s/%s, %d CPUs, %s", runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), runtime.Version()),
		Note:    note,
		SLOMS:   sloMS,
	}
}

// commit is the checkout the harness is running from, which is the server's too
// when both are on one machine, and nothing when there is no checkout.
func commit() string {
	out, err := exec.Command("git", "describe", "--always", "--dirty").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func (r record) save(path string) {
	if path == "" {
		return
	}
	body, err := json.MarshalIndent(r, "", "  ")
	if err == nil {
		err = os.WriteFile(path, append(body, '\n'), 0o644)
	}
	if err != nil {
		fatal("recording the run: %v", err)
	}
	fmt.Printf("\nrecorded in %s\n", path)
}

func readRecord(path string) (record, error) {
	var r record
	body, err := os.ReadFile(path)
	if err != nil {
		return r, err
	}
	return r, json.Unmarshal(body, &r)
}

func (r record) table() string {
	var b strings.Builder
	b.WriteString(r.header())
	for _, reps := range r.Rows {
		b.WriteString(r.row(reps))
	}
	return b.String()
}

// header is different for the two loops because their columns mean different
// things: the closed loop's input is a number of clients and the open loop's is a
// rate, and what the server refused is only a question under the second.
func (r record) header() string {
	columns := []string{
		"clients", "completed", "steps", "mean batch", "tokens/s", "TTFT p50", "TTFT p95", "gap p95",
		"wall ms", "forward ms", "copy ms", "sample ms", "pipe ms", "kernels",
	}
	if r.Open {
		columns = []string{
			"offered /s", "sent", "completed", "refused", "failed", "tokens/s", "goodput/s",
			"TTFT p50", "TTFT p95", "TTFT p99", "gap p95", "late p99", "mean batch",
		}
	}
	return "| " + strings.Join(columns, " | ") + " |\n|" + strings.Repeat("---|", len(columns)) + "\n"
}

// row is one row out of however many repetitions there were: the median of each
// column, and for throughput the range as well, because that is the column a
// machine with anything else to do is worst at holding still.
func (r record) row(reps []level) string {
	if len(reps) == 0 {
		return ""
	}
	med := func(pick func(level) float64) float64 {
		xs := make([]float64, len(reps))
		for i, rep := range reps {
			xs[i] = pick(rep)
		}
		sort.Float64s(xs)
		return xs[len(xs)/2]
	}

	rate := fmt.Sprintf("%.0f", med(func(l level) float64 { return l.Rate }))
	if len(reps) > 1 {
		lo, hi := reps[0].Rate, reps[0].Rate
		for _, rep := range reps[1:] {
			lo, hi = min(lo, rep.Rate), max(hi, rep.Rate)
		}
		rate += fmt.Sprintf(" (%.0f-%.0f)", lo, hi)
	}

	count := func(pick func(level) int) string {
		return fmt.Sprintf("%.0f", med(func(l level) float64 { return float64(pick(l)) }))
	}
	millis := func(pick func(level) float64) string { return fmt.Sprintf("%.0f ms", med(pick)) }
	// A backend that cannot break a step down leaves those columns empty rather
	// than filled with a zero somebody would read as a measurement.
	phase := func(pick func(level) float64) string {
		if !reps[0].HasStep {
			return "-"
		}
		return fmt.Sprintf("%.2f", med(pick))
	}

	completed := count(func(l level) int { return l.Completed })
	batch := fmt.Sprintf("%.2f", med(func(l level) float64 { return l.MeanBatch }))
	ttft50 := millis(func(l level) float64 { return l.TTFT50 })
	ttft95 := millis(func(l level) float64 { return l.TTFT95 })
	// With a decimal, because these are the size of one step.
	gap := fmt.Sprintf("%.1f ms", med(func(l level) float64 { return l.Gap95 }))

	cells := []string{
		fmt.Sprint(reps[0].Clients), completed, count(func(l level) int { return int(l.Steps) }), batch, rate,
		ttft50, ttft95, gap,
		phase(func(l level) float64 { return l.Wall }), phase(func(l level) float64 { return l.Forward }),
		phase(func(l level) float64 { return l.Copy }), phase(func(l level) float64 { return l.Sample }),
		phase(func(l level) float64 { return l.Pipe }), phase(func(l level) float64 { return l.Kernels }),
	}
	if r.Open {
		cells = []string{
			fmt.Sprintf("%g", reps[0].Offered), count(func(l level) int { return l.Sent }), completed,
			count(func(l level) int { return l.Refused }), count(func(l level) int { return l.Failed }), rate,
			fmt.Sprintf("%.0f", med(func(l level) float64 { return l.Goodput })),
			ttft50, ttft95, millis(func(l level) float64 { return l.TTFT99 }), gap,
			fmt.Sprintf("%.1f ms", med(func(l level) float64 { return l.Late99 })), batch,
		}
	}
	return "| " + strings.Join(cells, " | ") + " |\n"
}

// complain says what would make a row not worth quoting, beside the row and not in
// it.
func complain(reps []level) {
	var refused, failed int
	var late float64
	for _, l := range reps {
		refused, failed, late = refused+l.Refused, failed+l.Failed, max(late, l.Late99)
	}
	if reps[0].Clients > 0 && refused > 0 {
		fmt.Fprintf(os.Stderr, "  %d requests refused at %d clients: the queue filled\n", refused, reps[0].Clients)
	}
	if failed > 0 {
		fmt.Fprintf(os.Stderr, "  %d requests failed, and not because the queue was full\n", failed)
		for _, l := range reps {
			for what, n := range l.Errors {
				fmt.Fprintf(os.Stderr, "    %d: %s\n", n, what)
			}
		}
	}
	if late > 20 {
		fmt.Fprintf(os.Stderr, "  this machine sent 1%% of the requests %.0f ms late or more: "+
			"the row is partly about it\n", late)
	}
}
