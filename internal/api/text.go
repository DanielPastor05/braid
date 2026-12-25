package api

import (
	"strings"
	"unicode/utf8"
)

// text turns a stream of token text into a stream of characters.
//
// A token is not a character. The model's alphabet is bytes, so an ñ is two tokens
// and an emoji is four, and neither half of an ñ is anything a client can be sent:
// JSON is UTF-8, and the encoder replaces what is not. So the bytes of an
// unfinished character are held until the token that finishes it, and that token
// carries the whole of it.
type text struct{ held []byte }

// add takes one token's text and returns whatever is complete. A byte that cannot
// begin or continue a character is one replacement mark, at once: it is what the
// model said, and nothing that comes later will make sense of it.
func (t *text) add(s string) string {
	t.held = append(t.held, s...)
	var out strings.Builder
	for len(t.held) > 0 && utf8.FullRune(t.held) {
		r, size := utf8.DecodeRune(t.held)
		out.WriteRune(r) // utf8.RuneError is the replacement mark
		t.held = t.held[size:]
	}
	return out.String()
}

// rest is what to send when no more is coming: one mark for a character that was
// cut off, and usually nothing.
func (t *text) rest() string {
	if len(t.held) == 0 {
		return ""
	}
	t.held = nil
	return string(utf8.RuneError)
}
