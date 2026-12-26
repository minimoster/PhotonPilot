package main

import (
	"context"
	"github.com/minimoster/photonpilot/services/control-plane/internal/controlplane"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestShutdownActiveSSE(t *testing.T) {
	cfg := controlplane.Config{Addr: "127.0.0.1:0", DataDir: t.TempDir(), HarnessURL: "http://127.0.0.1:1", WorkerToken: "worker-test-token-000000000000", APIToken: "user-test-token-000000000000"}
	api, err := controlplane.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer api.Close()
	if err := api.Store.Update(func(s *controlplane.State) error {
		s.Runs["active"] = controlplane.Run{ID: "active", Status: "running"}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(api.Handler())
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", srv.URL+"/api/runs/active/events", nil)
	req.Header.Set("Authorization", "Bearer "+cfg.APIToken)
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatal(resp.Status)
	}
	limit, stop := context.WithTimeout(ctx, time.Second)
	defer stop()
	if err := shutdownServer(limit, srv.Config, api); err != nil {
		t.Fatal(err)
	}
}
