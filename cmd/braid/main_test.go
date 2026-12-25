package main

import (
	"errors"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The test binary becomes the server when this is set, so that what a supervisor
// sees -- the exit code -- can be looked at.
const runMain = "BRAID_TEST_RUN_MAIN"

func TestMain(m *testing.M) {
	if os.Getenv(runMain) != "" {
		main()
		os.Exit(0) // main returned, which is what a clean stop looks like
	}
	os.Exit(m.Run())
}

// TestAServerThatCannotListenFails: it used to log the error, shut down cleanly
// and exit 0, which tells systemd, Docker and Kubernetes that it finished what it
// had to do.
func TestAServerThatCannotListenFails(t *testing.T) {
	taken, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer taken.Close()

	cmd := exec.Command(os.Args[0], "-addr", taken.Addr().String())
	cmd.Env = append(os.Environ(), runMain+"=1")
	done := make(chan error, 1)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go func() { done <- cmd.Wait() }()

	select {
	case err := <-done:
		var exit *exec.ExitError
		if !errors.As(err, &exit) {
			t.Errorf("a server that could not listen ended with: %v", err)
		}
	case <-time.After(20 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("a server that could not listen is still running")
	}
}

// TestTheTokenNeedNotBeOnTheCommandLine: an argument is in the process list, for
// every user of the machine to read.
func TestTheTokenNeedNotBeOnTheCommandLine(t *testing.T) {
	file := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(file, []byte("from-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	empty := filepath.Join(t.TempDir(), "empty")
	if err := os.WriteFile(empty, []byte("\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	for _, c := range []struct {
		name             string
		flag, file, env  string
		want, complaints string
	}{
		{"nothing at all", "", "", "", "", ""},
		{"the environment", "", "", "from-env", "from-env", ""},
		{"a file, without its newline", "", file, "", "from-file", ""},
		{"a file wins over the environment", "", file, "from-env", "from-file", ""},
		{"the flag wins over the environment", "from-flag", "", "from-env", "from-flag", ""},
		{"both flags", "from-flag", file, "", "", "both"},
		// Not "no token": somebody asked for one, and starting open instead is
		// the mistake this whole mechanism is against.
		{"an empty file", "", empty, "", "", "empty"},
		{"a file that is not there", "", file + ".not", "", "", "token"},
	} {
		got, err := authToken(c.flag, c.file, c.env)
		if got != c.want {
			t.Errorf("%s: got %q, want %q", c.name, got, c.want)
		}
		if (err != nil) != (c.complaints != "") || (err != nil && !strings.Contains(err.Error(), c.complaints)) {
			t.Errorf("%s: got error %v, want one that says %q", c.name, err, c.complaints)
		}
	}
}
