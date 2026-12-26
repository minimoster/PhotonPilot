package controlplane

import (
	"context"
	"net/http/httptest"
	"os"
	"testing"
	"time"
)

type streamProbe struct {
	*httptest.ResponseRecorder
	deadline        time.Time
	writes, flushes int
	onWrite         func()
	slow, failFlush bool
	missing         bool
}

func (p *streamProbe) SetWriteDeadline(d time.Time) error { p.deadline = d; return nil }
func (p *streamProbe) FlushError() error {
	p.flushes++
	if p.failFlush && p.flushes == 2 {
		return os.ErrDeadlineExceeded
	}
	p.missing = p.missing || p.deadline.IsZero()
	return nil
}
func (p *streamProbe) Write(b []byte) (int, error) {
	p.writes++
	p.missing = p.missing || p.deadline.IsZero()
	if p.onWrite != nil {
		p.onWrite()
	}
	if p.slow && !p.deadline.IsZero() {
		return 0, os.ErrDeadlineExceeded
	}
	return p.ResponseRecorder.Write(b)
}

func TestSSEReplayStops(t *testing.T) {
	for _, mode := range []string{"request", "api", "timeout", "flush", "recorder", "normal"} {
		t.Run(mode, func(t *testing.T) {
			f := newFixture(t, nil)
			if err := f.api.Store.Update(func(s *State) error {
				s.Runs["r"] = Run{ID: "r", Status: "completed"}
				for range 8 {
					addEvent(s, "r", "completed", "test", nil)
				}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			req := httptest.NewRequestWithContext(ctx, "GET", "/", nil)
			req.SetPathValue("id", "r")
			p := &streamProbe{ResponseRecorder: httptest.NewRecorder()}
			want := 1
			switch mode {
			case "request":
				p.onWrite = cancel
			case "api":
				p.onWrite = f.api.cancel
			case "recorder":
				rec := httptest.NewRecorder()
				f.api.streamEvents(rec, req)
				if !rec.Flushed || rec.Body.String() == "" {
					t.Fatal("recorder replay missing")
				}
				return
			case "flush":
				p.failFlush = true
			case "timeout":
				p.slow = true
			case "normal":
				want = 8
			}
			f.api.streamEvents(p, req)
			if p.writes != want {
				t.Fatalf("writes=%d want %d", p.writes, want)
			}
			if p.missing || p.flushes == 0 || !p.deadline.IsZero() {
				t.Fatal("missing write/flush deadline or deadline left active")
			}
		})
	}
}

func TestSSEIdleHeartbeat(t *testing.T) {
	f := newFixture(t, nil)
	if err := f.api.Store.Update(func(s *State) error { s.Runs["r"] = Run{ID: "r", Status: "running"}; return nil }); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	req := httptest.NewRequestWithContext(ctx, "GET", "/", nil)
	req.SetPathValue("id", "r")
	p := &streamProbe{ResponseRecorder: httptest.NewRecorder(), onWrite: cancel}
	f.api.streamEvents(p, req)
	if p.Body.String() != ": heartbeat\n\n" || p.missing || p.flushes != 2 || !p.deadline.IsZero() {
		t.Fatalf("unexpected heartbeat %q, flushes=%d", p.Body.String(), p.flushes)
	}
}
