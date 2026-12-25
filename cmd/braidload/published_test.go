package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"unicode"
)

const root = "../.."

// published is every page this repository shows a reader, by its path from the
// root, with the line endings a Windows checkout adds taken off again.
func published(t *testing.T) map[string]string {
	t.Helper()
	docs, err := filepath.Glob(filepath.Join(root, "docs", "*.md"))
	if err != nil {
		t.Fatal(err)
	}
	pages := map[string]string{}
	for _, path := range append(docs, filepath.Join(root, "README.md")) {
		body, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		name, err := filepath.Rel(root, path)
		if err != nil {
			t.Fatal(err)
		}
		pages[filepath.ToSlash(name)] = strings.ReplaceAll(string(body), "\r\n", "\n")
	}
	return pages
}

var recorded = regexp.MustCompile(`(?s)<!-- braidload:(\S+) -->\n(.*?)<!-- /braidload -->`)

// A table that was typed in by hand, or left behind when the run was repeated,
// looks exactly like one that was measured. The ones that say which file they came
// from are held to it.
func TestThePublishedTablesAreTheRecordedOnes(t *testing.T) {
	found := map[string]bool{}
	for page, body := range published(t) {
		for _, block := range recorded.FindAllStringSubmatch(body, -1) {
			run, err := readRecord(filepath.Join(root, filepath.FromSlash(block[1])))
			if err != nil {
				t.Errorf("%s: %v", page, err)
				continue
			}
			found[block[1]] = true
			if want := "\n" + run.table() + "\n"; block[2] != want {
				t.Errorf("%s does not show what %s recorded.\nshown:%s\nrecorded:%s", page, block[1], block[2], want)
			}
		}
	}

	runs, err := filepath.Glob(filepath.Join(root, "bench", "results", "*.json"))
	if err != nil || len(runs) == 0 {
		t.Fatalf("no recorded runs to hold the pages to (%v)", err)
	}
	for _, path := range runs {
		if name := "bench/results/" + filepath.Base(path); !found[name] {
			t.Errorf("%s is recorded and no page shows it", name)
		}
	}
}

var (
	fences   = regexp.MustCompile("(?s)```.*?```")
	link     = regexp.MustCompile(`\]\(([^)\s]+)\)`)
	heading  = regexp.MustCompile(`(?m)^#{1,6} (.+)$`)
	linkText = regexp.MustCompile(`\[([^\]]*)\]\([^)]*\)`)
)

// anchor is the fragment GitHub gives a heading.
func anchor(title string) string {
	title = linkText.ReplaceAllString(title, "$1")
	return strings.Map(func(r rune) rune {
		switch {
		case r == ' ':
			return '-'
		case r == '-' || r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r):
			return unicode.ToLower(r)
		}
		return -1
	}, title)
}

// The pages lean on each other: most of what the README claims is a link to where
// it was measured, and a heading that gets reworded breaks one without a sound.
func TestTheLinksBetweenThePagesResolve(t *testing.T) {
	pages := published(t)
	anchors := map[string]map[string]bool{}
	for page, body := range pages {
		anchors[page] = map[string]bool{}
		for _, h := range heading.FindAllStringSubmatch(fences.ReplaceAllString(body, ""), -1) {
			anchors[page][anchor(h[1])] = true
		}
	}

	checked := 0
	for page, body := range pages {
		for _, l := range link.FindAllStringSubmatch(fences.ReplaceAllString(body, ""), -1) {
			if strings.Contains(l[1], "://") {
				continue
			}
			checked++
			file, fragment, _ := strings.Cut(l[1], "#")
			target := page
			if file != "" {
				target = filepath.ToSlash(filepath.Join(filepath.Dir(page), file))
			}
			if _, err := os.Stat(filepath.Join(root, target)); err != nil {
				t.Errorf("%s links to %s, which is not there", page, l[1])
			} else if fragment != "" && !anchors[target][fragment] {
				t.Errorf("%s links to %s, and %s has no such heading", page, l[1], target)
			}
		}
	}
	if checked < 20 {
		t.Errorf("only %d links were found, so this is not reading the pages", checked)
	}
}
