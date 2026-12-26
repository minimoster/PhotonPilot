//go:build unix

package controlplane

import (
	"errors"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func TestOpenAssetFileRejectsFIFOWithoutBlocking(t *testing.T) {
	f := newFixture(t, nil)
	fifoPath := filepath.Join(f.api.Config.DataDir, "assets", "pipe")
	if err := syscall.Mkfifo(fifoPath, 0600); err != nil {
		t.Fatalf("mkfifo %s: %v", fifoPath, err)
	}
	if err := f.api.Store.Update(func(s *State) error {
		s.Assets["pipe"] = Asset{
			ID:        "pipe",
			ProjectID: f.project.ID,
			Name:      "pipe.txt",
			Kind:      "txt",
			CreatedAt: time.Now().UTC(),
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	done := make(chan error, 1)
	go func() {
		file, _, err := f.api.openAssetFile("pipe")
		if file != nil {
			_ = file.Close()
		}
		done <- err
	}()

	select {
	case err := <-done:
		if !errors.Is(err, errAssetPathInvalid) {
			t.Fatalf("openAssetFile(pipe) error = %v, want %v", err, errAssetPathInvalid)
		}
	case <-time.After(1 * time.Second):
		t.Fatal("openAssetFile blocked on FIFO named pipe")
	}

	httpDone := make(chan int, 1)
	go func() {
		code, _ := f.do("GET", "/api/assets/pipe/content", nil, testUserToken)
		httpDone <- code
	}()
	select {
	case code := <-httpDone:
		if code != 404 {
			t.Fatalf("GET /api/assets/pipe/content = %d, want 404", code)
		}
	case <-time.After(1 * time.Second):
		t.Fatal("HTTP download blocked on FIFO named pipe")
	}
}
