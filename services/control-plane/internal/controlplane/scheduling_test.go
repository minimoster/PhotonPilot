package controlplane

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const testOpenSourceToken = "open-source-worker-token-00000000"

func newScopedFixture(t *testing.T, mutate func(*Spec, *string), heartbeatTTL time.Duration) *fixture {
	t.Helper()
	h := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/runtimes" {
			writeJSON(w, 200, []RuntimeStatus{{ID: "demo", Name: "Demo", Available: true, Detail: "fixture"}})
			return
		}
		var input struct {
			Runtime string `json:"runtime"`
		}
		_ = json.NewDecoder(r.Body).Decode(&input)
		spec := universalSpec()
		runtime := input.Runtime
		if mutate != nil {
			mutate(&spec, &runtime)
		}
		writeJSON(w, 200, map[string]any{"spec": spec, "summary": "v2 plan fixture", "runtime": runtime})
	}))
	cfg := Config{
		Addr:                  "127.0.0.1:0",
		DataDir:               t.TempDir(),
		HarnessURL:            h.URL,
		WorkerToken:           testWorkerToken,
		OpenSourceWorkerToken: testOpenSourceToken,
		APIToken:              testUserToken,
		LeaseDuration:         time.Minute,
		WorkerHeartbeatTTL:    heartbeatTTL,
	}
	api, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(api.Handler())
	f := &fixture{t: t, api: api, server: server, harness: h, leases: map[string]string{}}
	t.Cleanup(func() { server.Close(); api.Close(); h.Close() })
	code, b := f.do("POST", "/api/projects", map[string]any{"name": "P2b-2 tests", "description": "fixture"}, testUserToken)
	if code != 201 {
		t.Fatalf("project: %d %s", code, b)
	}
	_ = json.Unmarshal(b, &f.project)
	return f
}

func (f *fixture) createAndApproveV2(s Spec, budget Budget) Run {
	f.t.Helper()
	payload := map[string]any{
		"title":          "v2 capability run",
		"request":        "Evaluate strip waveguide",
		"workflow":       "design",
		"runtime":        "demo",
		"execution_mode": s.ExecutionMode,
		"spec_version":   "2.0",
		"require_review": true,
		"budget":         budget,
	}
	if s.SourceAssetID != "" {
		payload["source_asset_id"] = s.SourceAssetID
	}
	code, b := f.do("POST", "/api/projects/"+f.project.ID+"/runs", payload, testUserToken)
	if code != 202 {
		f.t.Fatalf("create v2 run: %d %s", code, b)
	}
	var run Run
	_ = json.Unmarshal(b, &run)
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		_, b = f.do("GET", "/api/runs/"+run.ID, nil, testUserToken)
		_ = json.Unmarshal(b, &run)
		if run.Status == "awaiting_review" {
			break
		}
		if run.Status == "failed" {
			f.t.Fatalf("v2 plan failed: %s", run.Error)
		}
		time.Sleep(5 * time.Millisecond)
	}
	if run.Status != "awaiting_review" {
		f.t.Fatalf("expected awaiting_review, got %s", run.Status)
	}
	if run.RequiredCapabilities != nil {
		f.t.Fatalf("required_capabilities must not be frozen before approval: %+v", run.RequiredCapabilities)
	}
	code, b = f.do("POST", "/api/runs/"+run.ID+"/approve", map[string]any{"spec": s}, testUserToken)
	if code != 200 {
		f.t.Fatalf("approve v2 run: %d %s", code, b)
	}
	_ = json.Unmarshal(b, &run)
	return run
}

func TestExactCapabilityMatchingPerDimension(t *testing.T) {
	s := universalSpec()
	s.FidelityTier = "L1_fast_physics"
	s.SolverBackend = "l1_scipy_fdms"
	s.MaxCostUnits = 10
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, 50*time.Millisecond)
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300, MaxCostUnits: 10})
	if run.RequiredCapabilities == nil ||
		run.RequiredCapabilities.BackendID != "l1_scipy_fdms" ||
		run.RequiredCapabilities.FidelityTier != "L1_fast_physics" ||
		run.RequiredCapabilities.Engine != "mode_fde" ||
		run.RequiredCapabilities.StackID != "soi_220nm" ||
		run.RequiredCapabilities.DevicePack != "strip_waveguide" ||
		run.RequiredCapabilities.ContractDigest != ContractDigest() {
		t.Fatalf("unexpected frozen capabilities: %+v", run.RequiredCapabilities)
	}

	mismatches := []struct {
		name   string
		mutate func(map[string]any)
	}{
		{"wrong_backend", func(c map[string]any) { c["backends"] = []string{"l0_analytic"} }},
		{"empty_backends_no_wildcard", func(c map[string]any) { c["backends"] = []string{} }},
		{"wrong_tier", func(c map[string]any) { c["tiers"] = []string{"L0_analytic"} }},
		{"wrong_stack", func(c map[string]any) { c["stacks"] = []string{"sin_400nm"} }},
		{"wrong_pack", func(c map[string]any) { c["packs"] = []string{"mmi_splitter"} }},
		{"wrong_engine", func(c map[string]any) { c["engines"] = []string{"heat"} }},
		{"empty_engines_no_wildcard", func(c map[string]any) { c["engines"] = []string{} }},
		{"wrong_contract_digest", func(c map[string]any) {
			c["contract_digest"] = strings.Repeat("a", 64)
		}},
		{"empty_contract_digest", func(c map[string]any) { c["contract_digest"] = "" }},
		{"old_worker_version", func(c map[string]any) { c["worker_version"] = "0.2.9" }},
		{"invalid_worker_version", func(c map[string]any) { c["worker_version"] = "not-semver" }},
		{"missing_target_dependency", func(c map[string]any) {
			c["missing_dependencies"] = map[string][]string{"l1_scipy_fdms": {"scipy"}}
		}},
		{"zero_max_concurrency", func(c map[string]any) { c["max_concurrency"] = 0 }},
		{"full_capacity", func(c map[string]any) { c["max_concurrency"] = 1; c["active_jobs"] = 1 }},
	}

	for _, tc := range mismatches {
		t.Run(tc.name, func(t *testing.T) {
			id := "w-" + tc.name
			cap := defaultWorkerCapabilities(id, "demo")
			tc.mutate(cap)
			code, body := f.do("POST", "/api/worker/register", cap, testWorkerToken)
			if code != 200 {
				t.Fatalf("register %s: %d %s", tc.name, code, body)
			}
			got, _ := f.claim(id, "demo")
			if got != nil {
				t.Fatalf("mismatched worker %s claimed run %s", tc.name, got.ID)
			}
		})
	}

	// Empty worker_version is rejected outright at registration.
	emptyVer := defaultWorkerCapabilities("w-empty-ver", "demo")
	emptyVer["worker_version"] = ""
	if code, _ := f.do("POST", "/api/worker/register", emptyVer, testWorkerToken); code != 400 {
		t.Fatalf("expected 400 for empty worker_version, got %d", code)
	}

	// Heartbeat expiry blocks claim until worker heartbeats again.
	cap := defaultWorkerCapabilities("w-matching", "demo")
	cap["missing_dependencies"] = map[string][]string{"l1_sax_jax": {"sax", "jax"}} // unrelated backend missing dep is fine
	code, body := f.do("POST", "/api/worker/register", cap, testWorkerToken)
	if code != 200 {
		t.Fatalf("register matching: %d %s", code, body)
	}
	time.Sleep(80 * time.Millisecond)
	if got, _ := f.claim("w-matching", "demo"); got != nil {
		t.Fatal("stale heartbeat worker claimed run")
	}
	// Refresh liveness via /worker/heartbeat, then claim must succeed.
	code, body = f.do("POST", "/api/worker/heartbeat", map[string]any{"worker_id": "w-matching", "active_jobs": 0}, testWorkerToken)
	if code != 200 {
		t.Fatalf("worker heartbeat: %d %s", code, body)
	}
	got, _ := f.claim("w-matching", "demo")
	if got == nil || got.ID != run.ID {
		t.Fatalf("refreshed matching worker failed to claim run: %+v", got)
	}
}

func TestFreezeOnApprovalAndCompletionIdentityVerification(t *testing.T) {
	s := universalSpec()
	s.FidelityTier = "L1_fast_physics"
	s.SolverBackend = "l1_scipy_fdms"
	s.MaxCostUnits = 10
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300, MaxCostUnits: 10})
	f.register("w-exact", "demo")
	code, body := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "w-exact", "mode": "demo"}, testWorkerToken)
	if code != 200 {
		t.Fatalf("claim: %d %s", code, body)
	}
	var claimed struct {
		Run            *Run      `json:"run"`
		LeaseID        string    `json:"lease_id"`
		LeaseToken     string    `json:"lease_token"`
		LeaseExpiresAt time.Time `json:"lease_expires_at"`
	}
	if err := json.Unmarshal(body, &claimed); err != nil || claimed.Run == nil || claimed.LeaseID == "" || claimed.LeaseToken == "" || claimed.LeaseExpiresAt.IsZero() {
		t.Fatalf("incomplete lease response: %s", body)
	}

	validRes := universalResult()
	validRes.BackendID = "l1_scipy_fdms"
	validRes.FidelityTier = "L1_fast_physics"
	validRes.Provenance = "open-numerical"
	validRes.ValidationStatus = "needs_review"
	validRes.EstimatedUnitCost = 10
	validRes.SolverAdapter = "mode_fde_l1_fdms"

	basePayload := func() map[string]any {
		return map[string]any{
			"worker_id":      "w-exact",
			"lease_id":       claimed.LeaseID,
			"lease_token":    claimed.LeaseToken,
			"execution_mode": "demo",
			"engine":         "mode_fde",
			"backend_id":     "l1_scipy_fdms",
			"fidelity_tier":  "L1_fast_physics",
			"result":         validRes,
		}
	}

	// Wrong or omitted lease_id rejected with 409 (M4).
	wrongLeaseID := basePayload()
	wrongLeaseID["lease_id"] = "lid_wrong"
	if code, _ := f.do("POST", "/api/worker/runs/"+run.ID+"/complete", wrongLeaseID, testWorkerToken); code != 409 {
		t.Fatalf("wrong lease_id got %d want 409", code)
	}
	missingLeaseID := basePayload()
	delete(missingLeaseID, "lease_id")
	if code, _ := f.do("POST", "/api/worker/runs/"+run.ID+"/complete", missingLeaseID, testWorkerToken); code != 409 {
		t.Fatalf("missing lease_id got %d want 409", code)
	}

	// Tampering any identity field (including solver_adapter per H1) must be rejected with 400 identity_mismatch.
	tamperCases := []struct {
		name   string
		mutate func(map[string]any)
	}{
		{"downgrade_backend_envelope", func(p map[string]any) { p["backend_id"] = "l0_analytic" }},
		{"downgrade_tier_envelope", func(p map[string]any) { p["fidelity_tier"] = "L0_analytic" }},
		{"wrong_mode_envelope", func(p map[string]any) { p["execution_mode"] = "lumerical" }},
		{"wrong_engine_envelope", func(p map[string]any) { p["engine"] = "fdtd" }},
		{"missing_backend_envelope", func(p map[string]any) { delete(p, "backend_id") }},
		{"downgrade_result_backend", func(p map[string]any) {
			r := validRes
			r.BackendID = "l0_analytic"
			p["result"] = r
		}},
		{"downgrade_result_tier", func(p map[string]any) {
			r := validRes
			r.FidelityTier = "L0_analytic"
			p["result"] = r
		}},
		{"empty_result_backend", func(p map[string]any) {
			r := validRes
			r.BackendID = ""
			p["result"] = r
		}},
		{"h1_adapter_heat_lumerical", func(p map[string]any) {
			r := validRes
			r.SolverAdapter = "heat_lumerical"
			p["result"] = r
		}},
		{"h1_adapter_analytic_demo", func(p map[string]any) {
			r := validRes
			r.SolverAdapter = "mode_fde_analytic_demo"
			p["result"] = r
		}},
		{"h1_adapter_empty", func(p map[string]any) {
			r := validRes
			r.SolverAdapter = ""
			p["result"] = r
		}},
	}
	for _, tc := range tamperCases {
		t.Run(tc.name, func(t *testing.T) {
			p := basePayload()
			tc.mutate(p)
			code, b := f.do("POST", "/api/worker/runs/"+run.ID+"/complete", p, testWorkerToken)
			if code != 400 || !bytes.Contains(b, []byte("identity_mismatch")) {
				t.Fatalf("%s: got %d %s, want 400 identity_mismatch", tc.name, code, b)
			}
			if st := f.api.Store.Snapshot().Runs[run.ID].Status; st != "running" {
				t.Fatalf("%s mutated run status to %s", tc.name, st)
			}
		})
	}

	// Exact matching identity succeeds.
	code, body = f.do("POST", "/api/worker/runs/"+run.ID+"/complete", basePayload(), testWorkerToken)
	if code != 200 {
		t.Fatalf("valid completion failed: %d %s", code, body)
	}
}

func TestRevokedExpiredLeaseFencesAllWorkerWrites(t *testing.T) {
	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)
	up := f.upload("temp.mat", "matrix-payload")
	s.UpstreamArtifacts = []Artifact{{Role: "temperature_map", AssetID: up.ID, SHA256: up.SHA256}}
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	f.register("w-stale", "demo")
	code, body := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "w-stale", "mode": "demo"}, testWorkerToken)
	if code != 200 {
		t.Fatalf("claim: %d %s", code, body)
	}
	var claimed struct {
		LeaseID    string `json:"lease_id"`
		LeaseToken string `json:"lease_token"`
	}
	_ = json.Unmarshal(body, &claimed)

	// Expire lease and wait for reaper to revoke it and mark run failed.
	if err := f.api.Store.Update(func(st *State) error {
		l := st.Leases[run.ID]
		l.ExpiresAt = time.Now().Add(-2 * time.Second)
		st.Leases[run.ID] = l
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		snap := f.api.Store.Snapshot()
		if snap.Runs[run.ID].Status == "failed" && snap.Leases[run.ID].Revoked {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	snapBefore := f.api.Store.Snapshot()
	if snapBefore.Runs[run.ID].Status != "failed" || !snapBefore.Leases[run.ID].Revoked {
		t.Fatalf("reaper did not revoke expired lease: run=%s revoked=%v", snapBefore.Runs[run.ID].Status, snapBefore.Leases[run.ID].Revoked)
	}
	assetsBefore := len(snapBefore.Assets)
	errBefore := snapBefore.Runs[run.ID].Error

	base := "/api/worker/runs/" + run.ID
	// 1. Stale heartbeat -> 409
	if code, b := f.do("POST", base+"/heartbeat", map[string]any{"worker_id": "w-stale", "lease_id": claimed.LeaseID, "lease_token": claimed.LeaseToken}, testWorkerToken); code != 409 {
		t.Fatalf("stale heartbeat got %d %s want 409", code, b)
	}
	// 2. Stale event -> 409
	if code, b := f.do("POST", base+"/events", map[string]any{"worker_id": "w-stale", "lease_id": claimed.LeaseID, "lease_token": claimed.LeaseToken, "type": "progress", "message": "late"}, testWorkerToken); code != 409 {
		t.Fatalf("stale event got %d %s want 409", code, b)
	}
	// 3. Stale artifact upload -> 409 and zero assets persisted
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	part, _ := mw.CreateFormFile("file", "late.sparam")
	_, _ = io.WriteString(part, "late-data")
	_ = mw.Close()
	req, _ := http.NewRequest("POST", f.server.URL+base+"/artifacts", &buf)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set("Authorization", "Bearer "+testWorkerToken)
	req.Header.Set("X-Worker-Id", "w-stale")
	req.Header.Set("X-Lease-Id", claimed.LeaseID)
	req.Header.Set("X-Lease-Token", claimed.LeaseToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 409 {
		t.Fatalf("stale artifact upload got %d want 409", resp.StatusCode)
	}
	// 4. Stale upstream download -> 409
	upReq, _ := http.NewRequest("GET", f.server.URL+base+"/upstream/"+up.ID, nil)
	upReq.Header.Set("Authorization", "Bearer "+testWorkerToken)
	upReq.Header.Set("X-Worker-Id", "w-stale")
	upReq.Header.Set("X-Lease-Id", claimed.LeaseID)
	upReq.Header.Set("X-Lease-Token", claimed.LeaseToken)
	upResp, err := http.DefaultClient.Do(upReq)
	if err != nil {
		t.Fatal(err)
	}
	upResp.Body.Close()
	if upResp.StatusCode != 409 {
		t.Fatalf("stale upstream download got %d want 409", upResp.StatusCode)
	}
	// 5. Stale complete -> 409
	r := universalResult()
	r.BackendID = "l0_analytic"
	r.FidelityTier = "L0_analytic"
	r.SolverAdapter = "mode_fde_analytic_demo"
	staleComp := f.completePayload("w-stale", claimed.LeaseToken, run, r)
	staleComp["lease_id"] = claimed.LeaseID
	if code, b := f.do("POST", base+"/complete", staleComp, testWorkerToken); code != 409 {
		t.Fatalf("stale complete got %d %s want 409", code, b)
	}
	// 6. Stale fail -> 409 (must not overwrite reaper error)
	if code, b := f.do("POST", base+"/fail", map[string]any{"worker_id": "w-stale", "lease_id": claimed.LeaseID, "lease_token": claimed.LeaseToken, "error": "late error overwrite"}, testWorkerToken); code != 409 {
		t.Fatalf("stale fail got %d %s want 409", code, b)
	}

	// Verify zero state/asset pollution.
	snapAfter := f.api.Store.Snapshot()
	if len(snapAfter.Assets) != assetsBefore || snapAfter.Runs[run.ID].Status != "failed" || snapAfter.Runs[run.ID].Result != nil || snapAfter.Runs[run.ID].Error != errBefore {
		t.Fatalf("stale lease polluted state: assets=%d/%d status=%s err=%q", len(snapAfter.Assets), assetsBefore, snapAfter.Runs[run.ID].Status, snapAfter.Runs[run.ID].Error)
	}
}

func TestConcurrentExactCapabilityClaimRace(t *testing.T) {
	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})

	// Register 4 mismatched workers and 4 matching workers.
	mismatchedIDs := []string{"mm-engine", "mm-stack", "mm-pack", "mm-dep"}
	for _, id := range mismatchedIDs {
		cap := defaultWorkerCapabilities(id, "demo")
		switch id {
		case "mm-engine":
			cap["engines"] = []string{"heat"}
		case "mm-stack":
			cap["stacks"] = []string{"sin_400nm"}
		case "mm-pack":
			cap["packs"] = []string{"mmi_splitter"}
		case "mm-dep":
			cap["missing_dependencies"] = map[string][]string{"l0_analytic": {"broken"}}
		}
		if code, b := f.do("POST", "/api/worker/register", cap, testWorkerToken); code != 200 {
			t.Fatalf("register %s: %d %s", id, code, b)
		}
	}
	matchingIDs := []string{"ok-1", "ok-2", "ok-3", "ok-4"}
	for _, id := range matchingIDs {
		f.register(id, "demo")
	}

	allIDs := append(mismatchedIDs, matchingIDs...)
	start := make(chan struct{})
	type outcome struct {
		workerID string
		runID    string
	}
	ch := make(chan outcome, len(allIDs))
	var wg sync.WaitGroup
	for _, id := range allIDs {
		wg.Add(1)
		go func(workerID string) {
			defer wg.Done()
			<-start
			got, _ := f.claim(workerID, "demo")
			if got != nil {
				ch <- outcome{workerID: workerID, runID: got.ID}
			}
		}(id)
	}
	close(start)
	wg.Wait()
	close(ch)

	winners := []outcome{}
	for o := range ch {
		winners = append(winners, o)
	}
	if len(winners) != 1 {
		t.Fatalf("expected exactly 1 winning worker, got %+v", winners)
	}
	if winners[0].runID != run.ID || !strings.HasPrefix(winners[0].workerID, "ok-") {
		t.Fatalf("unexpected winner: %+v", winners[0])
	}
}

func TestOpenSourceCredentialScopeAndHostPathIsolation(t *testing.T) {
	// Validate OpenSourceWorkerToken config constraints.
	badCfg := Config{Addr: "127.0.0.1:0", HarnessURL: "http://127.0.0.1:8090", WorkerToken: testWorkerToken, OpenSourceWorkerToken: "short"}
	if badCfg.Validate() == nil {
		t.Fatal("accepted short OPEN_SOURCE_WORKER_TOKEN")
	}
	dupCfg := Config{Addr: "127.0.0.1:0", HarnessURL: "http://127.0.0.1:8090", WorkerToken: testWorkerToken, OpenSourceWorkerToken: testWorkerToken}
	if dupCfg.Validate() == nil {
		t.Fatal("accepted duplicate OPEN_SOURCE_WORKER_TOKEN")
	}

	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)

	// Open-source token cannot access user APIs.
	if code, _ := f.do("GET", "/api/projects", nil, testOpenSourceToken); code != 403 {
		t.Fatalf("open-source token accessed user API: %d", code)
	}

	// Open-source token cannot register lumerical mode, commercial backend, or L2 tier.
	for name, mutate := range map[string]func(map[string]any){
		"lumerical_mode": func(c map[string]any) { c["mode"] = "lumerical"; c["backends"] = []string{"l0_analytic"}; c["tiers"] = []string{"L0_analytic"} },
		"l2_backend":     func(c map[string]any) { c["backends"] = []string{"l2_lumerical_native"} },
		"l2_tier":        func(c map[string]any) { c["tiers"] = []string{"L2_high_fidelity_lumerical"} },
	} {
		cap := defaultWorkerCapabilities("os-"+name, "demo")
		cap["runtime_kind"] = "wsl2-linux"
		cap["platform"] = "linux-wsl2"
		mutate(cap)
		if code, b := f.do("POST", "/api/worker/register", cap, testOpenSourceToken); code != 403 {
			t.Fatalf("%s: expected 403, got %d %s", name, code, b)
		}
	}

	// Open-source token cannot claim lumerical mode or hijack full-scope worker ID.
	if code, _ := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "os-any", "mode": "lumerical"}, testOpenSourceToken); code != 403 {
		t.Fatalf("open-source claim lumerical got %d want 403", code)
	}
	f.register("full-worker", "demo")
	if code, _ := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "full-worker", "mode": "demo"}, testOpenSourceToken); code != 403 {
		t.Fatalf("open-source hijacked full-scope worker got %d want 403", code)
	}

	// Remote/WSL2 worker payloads containing Windows drive paths, UNC paths, or license info are rejected.
	for name, badVal := range map[string]string{
		"win_drive_backslash": `C:\Users\ChengZi\secret.fsp`,
		"win_drive_slash":     `D:/Ansys/Lumerical/license`,
		"unc_path":            `\\server\share\project.lms`,
		"license_env":         `LM_LICENSE_FILE=1055@host`,
		"lumapi_ref":          `import lumapi`,
	} {
		cap := defaultWorkerCapabilities("wsl-bad-"+name, "demo")
		cap["runtime_kind"] = "wsl2-linux"
		cap["platform"] = "linux-wsl2"
		cap["name"] = "worker " + badVal
		if code, b := f.do("POST", "/api/worker/register", cap, testOpenSourceToken); code != 400 || !bytes.Contains(b, []byte("forbidden_host_path")) {
			t.Fatalf("%s: expected 400 forbidden_host_path, got %d %s", name, code, b)
		}
	}

	// Valid WSL2 open-source worker registers cleanly, receives only clean runs, and enforces asset SHA-256 integrity.
	wslCap := defaultWorkerCapabilities("wsl-open", "demo")
	wslCap["runtime_kind"] = "wsl2-linux"
	wslCap["platform"] = "linux-wsl2"
	if code, b := f.do("POST", "/api/worker/register", wslCap, testOpenSourceToken); code != 200 {
		t.Fatalf("register valid wsl worker: %d %s", code, b)
	}

	// Outbound run containing a Windows drive path in assumptions must NOT be dispatched to WSL2 worker.
	dirtySpec := universalSpec()
	dirtySpec.Assumptions = []string{`Source came from C:\Private\chip.fsp`}
	_ = f.createAndApproveV2(dirtySpec, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	code, b := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "wsl-open", "mode": "demo"}, testOpenSourceToken)
	if code != 200 || !bytes.Contains(b, []byte(`"run":null`)) {
		t.Fatalf("WSL2 worker received run with Windows drive path: %d %s", code, b)
	}

	// Clean run with upstream asset IS dispatched to WSL2 worker and enforces SHA-256 integrity.
	up := f.upload("clean.sparam", "sparam-content-bytes")
	cleanSpec := universalSpec()
	cleanSpec.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: up.ID, SHA256: up.SHA256}}
	cleanRun := f.createAndApproveV2(cleanSpec, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	code, b = f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "wsl-open", "mode": "demo"}, testOpenSourceToken)
	if code != 200 {
		t.Fatalf("wsl claim clean run: %d %s", code, b)
	}
	var claimed struct {
		Run        *Run   `json:"run"`
		LeaseID    string `json:"lease_id"`
		LeaseToken string `json:"lease_token"`
	}
	_ = json.Unmarshal(b, &claimed)
	if claimed.Run == nil || claimed.Run.ID != cleanRun.ID {
		t.Fatalf("expected clean run %s, got %s", cleanRun.ID, b)
	}

	// Mismatched expected SHA-256 query rejected with 409.
	reqWrongSHA, _ := http.NewRequest("GET", f.server.URL+"/api/worker/runs/"+cleanRun.ID+"/upstream/"+up.ID+"?sha256="+strings.Repeat("0", 64), nil)
	reqWrongSHA.Header.Set("Authorization", "Bearer "+testOpenSourceToken)
	reqWrongSHA.Header.Set("X-Worker-Id", "wsl-open")
	reqWrongSHA.Header.Set("X-Lease-Id", claimed.LeaseID)
	reqWrongSHA.Header.Set("X-Lease-Token", claimed.LeaseToken)
	resp, err := http.DefaultClient.Do(reqWrongSHA)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 409 {
		t.Fatalf("wrong expected sha256 got %d want 409", resp.StatusCode)
	}

	// Valid upstream download returns X-Asset-Id + X-Content-SHA256.
	reqOK, _ := http.NewRequest("GET", f.server.URL+"/api/worker/runs/"+cleanRun.ID+"/upstream/"+up.ID+"?sha256="+up.SHA256, nil)
	reqOK.Header.Set("Authorization", "Bearer "+testOpenSourceToken)
	reqOK.Header.Set("X-Worker-Id", "wsl-open")
	reqOK.Header.Set("X-Lease-Id", claimed.LeaseID)
	reqOK.Header.Set("X-Lease-Token", claimed.LeaseToken)
	resp, err = http.DefaultClient.Do(reqOK)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || resp.Header.Get("X-Asset-Id") != up.ID || resp.Header.Get("X-Content-SHA256") != up.SHA256 || string(data) != "sparam-content-bytes" {
		t.Fatalf("upstream verified download failed: %d headers=%v body=%q", resp.StatusCode, resp.Header, data)
	}

	// Artifact upload with tampered X-Content-SHA256 or Windows path filename rejected.
	uploadWithHeader := func(filename, content, headerSHA string) int {
		var buf bytes.Buffer
		mw := multipart.NewWriter(&buf)
		p, _ := mw.CreateFormFile("file", filename)
		_, _ = io.WriteString(p, content)
		_ = mw.Close()
		req, _ := http.NewRequest("POST", f.server.URL+"/api/worker/runs/"+cleanRun.ID+"/artifacts", &buf)
		req.Header.Set("Content-Type", mw.FormDataContentType())
		req.Header.Set("Authorization", "Bearer "+testOpenSourceToken)
		req.Header.Set("X-Worker-Id", "wsl-open")
		req.Header.Set("X-Lease-Id", claimed.LeaseID)
		req.Header.Set("X-Lease-Token", claimed.LeaseToken)
		if headerSHA != "" {
			req.Header.Set("X-Content-SHA256", headerSHA)
		}
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		return res.StatusCode
	}
	if code := uploadWithHeader(`C:\temp\out.sparam`, "abc", ""); code != 400 {
		t.Fatalf("Windows path upload filename got %d want 400", code)
	}
	// M2: omitting X-Content-SHA256 on worker artifact upload is rejected with 400.
	if code := uploadWithHeader("nohash.sparam", "abc", ""); code != 400 {
		t.Fatalf("missing X-Content-SHA256 upload got %d want 400", code)
	}
	if code := uploadWithHeader("out.sparam", "abc", strings.Repeat("f", 64)); code != 400 {
		t.Fatalf("tampered X-Content-SHA256 upload got %d want 400", code)
	}
	// H4: clean filename whose body contains D:/demo LM_LICENSE_FILE is rejected with 400 even with valid SHA-256.
	poisonBody := "header\nD:/demo LM_LICENSE_FILE=1055@host\n"
	poisonSum := sha256.Sum256([]byte(poisonBody))
	if code := uploadWithHeader("clean_name.sparam", poisonBody, hex.EncodeToString(poisonSum[:])); code != 400 {
		t.Fatalf("poisoned body upload got %d want 400", code)
	}
	// H4: non-whitelisted binary (.mat) upload by remote WSL2 worker is rejected with 400.
	matSum := sha256.Sum256([]byte("binary-mat-bytes"))
	if code := uploadWithHeader("thermal.mat", "binary-mat-bytes", hex.EncodeToString(matSum[:])); code != 400 {
		t.Fatalf("binary .mat upload by WSL2 worker got %d want 400", code)
	}
	goodSum := sha256.Sum256([]byte("abc"))
	if code := uploadWithHeader("out.sparam", "abc", hex.EncodeToString(goodSum[:])); code != 201 {
		t.Fatalf("valid X-Content-SHA256 upload got %d want 201", code)
	}

	// On-disk tampering of stored asset is detected before serving to worker.
	assetFile := filepath.Join(f.api.Config.DataDir, "assets", up.ID)
	if err := os.WriteFile(assetFile, []byte("corrupted-on-disk"), 0600); err != nil {
		t.Fatal(err)
	}
	resp, err = http.DefaultClient.Do(reqOK)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 409 {
		t.Fatalf("corrupted on-disk asset got %d want 409", resp.StatusCode)
	}
}

func TestExternalOccupancyPreservedAcrossLeaseRenewalH2(t *testing.T) {
	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)
	run1 := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	run2 := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	_ = f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})

	cap := defaultWorkerCapabilities("w-h2", "demo")
	cap["max_concurrency"] = 2
	cap["active_jobs"] = 1
	if code, b := f.do("POST", "/api/worker/register", cap, testWorkerToken); code != 200 {
		t.Fatalf("register w-h2: %d %s", code, b)
	}

	// Claim #1 succeeds -> active_jobs=2 (1 held + 1 external).
	got1, tok1 := f.claim("w-h2", "demo")
	if got1 == nil || got1.ID != run1.ID {
		t.Fatalf("expected run1 %s, got %+v", run1.ID, got1)
	}
	wSnap := f.api.Store.Snapshot().Workers["w-h2"]
	if wSnap.ActiveJobs != 2 || wSnap.ExternalActiveJobs != 1 {
		t.Fatalf("expected active=2 external=1 after claim #1, got %+v", wSnap)
	}

	// Renew lease on run1: MUST NOT drop external occupancy!
	code, b := f.do("POST", "/api/worker/runs/"+run1.ID+"/heartbeat", map[string]any{
		"worker_id":   "w-h2",
		"lease_id":    f.leaseID(tok1),
		"lease_token": tok1,
	}, testWorkerToken)
	if code != 200 {
		t.Fatalf("heartbeat run1: %d %s", code, b)
	}
	wSnap = f.api.Store.Snapshot().Workers["w-h2"]
	if wSnap.ActiveJobs != 2 || wSnap.ExternalActiveJobs != 1 {
		t.Fatalf("renewal dropped external occupancy: %+v", wSnap)
	}

	// High #3 (H2): contradictory heartbeat (active_jobs=2, external_active_jobs=0 while held=1)
	// MUST return 400 and MUST NOT drop occupancy, refresh LastSeen, or permit over-dispatch.
	beforeSeen := f.api.Store.Snapshot().Workers["w-h2"].LastSeen
	time.Sleep(25 * time.Millisecond)
	if code, b := f.do("POST", "/api/worker/heartbeat", map[string]any{
		"worker_id":            "w-h2",
		"active_jobs":          2,
		"external_active_jobs": 0,
	}, testWorkerToken); code != 400 {
		t.Fatalf("contradictory heartbeat got %d %s want 400", code, b)
	}
	wSnap = f.api.Store.Snapshot().Workers["w-h2"]
	if wSnap.ActiveJobs != 2 || wSnap.ExternalActiveJobs != 1 || !wSnap.LastSeen.Equal(beforeSeen) {
		t.Fatalf("contradictory heartbeat mutated worker state: %+v (beforeSeen=%v)", wSnap, beforeSeen)
	}
	// Contradictory registration (active_jobs=2, external_active_jobs=0 with 0 held leases) also returns 400.
	badReg := defaultWorkerCapabilities("w-h2-bad-reg", "demo")
	badReg["max_concurrency"] = 2
	badReg["active_jobs"] = 2
	badReg["external_active_jobs"] = 0
	if code, b := f.do("POST", "/api/worker/register", badReg, testWorkerToken); code != 400 {
		t.Fatalf("contradictory register got %d %s want 400", code, b)
	}

	// Claim #2 MUST be rejected (run: null) even under concurrent claims — zero over-dispatch!
	var wg sync.WaitGroup
	claimedCount := make(chan int, 4)
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, _ := f.claim("w-h2", "demo")
			if r != nil {
				claimedCount <- 1
			}
		}()
	}
	wg.Wait()
	close(claimedCount)
	if len(claimedCount) != 0 {
		t.Fatalf("over-dispatched %d runs while external+held == max_concurrency", len(claimedCount))
	}

	// Complete run1 -> active drops to 1 (external=1 preserved) -> claim run2 succeeds, run3 rejected.
	res := universalResult()
	res.BackendID = "l0_analytic"
	res.FidelityTier = "L0_analytic"
	res.SolverAdapter = "mode_fde_analytic_demo"
	if code, b := f.do("POST", "/api/worker/runs/"+run1.ID+"/complete", f.completePayload("w-h2", tok1, *got1, res), testWorkerToken); code != 200 {
		t.Fatalf("complete run1: %d %s", code, b)
	}
	got2, _ := f.claim("w-h2", "demo")
	if got2 == nil || got2.ID != run2.ID {
		t.Fatalf("expected run2 after run1 completed, got %+v", got2)
	}
	if got3, _ := f.claim("w-h2", "demo"); got3 != nil {
		t.Fatalf("expected run3 rejected at capacity, got %s", got3.ID)
	}
}

func TestRemoteAssetBodyIsolationOutboundAndDownloadH4(t *testing.T) {
	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)

	wslCap := defaultWorkerCapabilities("wsl-h4", "demo")
	wslCap["runtime_kind"] = "wsl2-linux"
	wslCap["platform"] = "linux-wsl2"
	if code, b := f.do("POST", "/api/worker/register", wslCap, testOpenSourceToken); code != 200 {
		t.Fatalf("register wsl-h4: %d %s", code, b)
	}

	// Clean filename, poisoned body containing Windows drive path + LM_LICENSE_FILE.
	poisoned := f.upload("clean_splitter.sparam", "('p1','TE',1,'p2',1,'transmission')\n# D:/demo LM_LICENSE_FILE=1055@host\n")
	sPoison := universalSpec()
	sPoison.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: poisoned.ID, SHA256: poisoned.SHA256}}
	poisonRun := f.createAndApproveV2(sPoison, Budget{MaxTrials: 1, TimeoutSeconds: 300})

	// Non-whitelisted binary (.mat) upstream must not be dispatched to WSL2 open-source worker.
	binMat := f.upload("thermal.mat", "MATLAB 5.0 MAT-file binary bytes")
	sBin := universalSpec()
	sBin.UpstreamArtifacts = []Artifact{{Role: "temperature_map", AssetID: binMat.ID, SHA256: binMat.SHA256}}
	_ = f.createAndApproveV2(sBin, Budget{MaxTrials: 1, TimeoutSeconds: 300})

	// Outbound claim must refuse both poisoned text asset and unverified binary asset.
	code, b := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "wsl-h4", "mode": "demo"}, testOpenSourceToken)
	if code != 200 || !bytes.Contains(b, []byte(`"run":null`)) {
		t.Fatalf("WSL2 worker claimed run with poisoned/binary upstream asset: %d %s", code, b)
	}

	// Even if a WSL2 worker somehow holds a lease on poisonRun, direct GET /upstream/{asset} must return 403.
	cleanAsset := f.upload("ok.sparam", "('p1','TE',1,'p2',1,'transmission')\n")
	sClean := universalSpec()
	sClean.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: cleanAsset.ID, SHA256: cleanAsset.SHA256}}
	cleanRun := f.createAndApproveV2(sClean, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	code, b = f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "wsl-h4", "mode": "demo"}, testOpenSourceToken)
	if code != 200 {
		t.Fatalf("claim clean: %d %s", code, b)
	}
	var claimed struct {
		Run        *Run   `json:"run"`
		LeaseID    string `json:"lease_id"`
		LeaseToken string `json:"lease_token"`
	}
	_ = json.Unmarshal(b, &claimed)
	if claimed.Run == nil || claimed.Run.ID != cleanRun.ID {
		t.Fatalf("expected cleanRun %s, got %s", cleanRun.ID, b)
	}
	// Inject poisonRun's asset reference into cleanRun in store to test download-time body defense directly.
	if err := f.api.Store.Update(func(st *State) error {
		r := st.Runs[cleanRun.ID]
		r.Spec.UpstreamArtifacts = append(r.Spec.UpstreamArtifacts, Artifact{Role: "sparam_compact_model", AssetID: poisoned.ID, SHA256: poisoned.SHA256})
		st.Runs[cleanRun.ID] = r
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	_ = poisonRun
	req, _ := http.NewRequest("GET", f.server.URL+"/api/worker/runs/"+cleanRun.ID+"/upstream/"+poisoned.ID+"?sha256="+poisoned.SHA256, nil)
	req.Header.Set("Authorization", "Bearer "+testOpenSourceToken)
	req.Header.Set("X-Worker-Id", "wsl-h4")
	req.Header.Set("X-Lease-Id", claimed.LeaseID)
	req.Header.Set("X-Lease-Token", claimed.LeaseToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 403 {
		t.Fatalf("direct download of poisoned body to WSL2 worker got %d want 403", resp.StatusCode)
	}
}

func TestLegacyQueuedSnapshotMigrationM1(t *testing.T) {
	f := newScopedFixture(t, nil, time.Minute)
	up := f.upload("legacy.sparam", "clean-sparam")
	validLegacySpec := universalSpec()
	validLegacySpec.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: up.ID}} // omitted sha256 to verify M1+M2 pinning

	badLegacySpec := universalSpec()
	badLegacySpec.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: "asset_missing_999"}}

	// Medium #6 (M1): legacy queued run with conflicting run.ExecutionMode ("lumerical") vs spec.ExecutionMode ("demo").
	conflictModeSpec := universalSpec()
	conflictModeSpec.ExecutionMode = "demo"

	now := time.Now().UTC()
	if err := f.api.Store.Update(func(st *State) error {
		st.Runs["run_legacy_ok"] = Run{
			ID: "run_legacy_ok", ProjectID: f.project.ID, Title: "Legacy valid", Request: "test",
			Workflow: "design", Runtime: "demo", ExecutionMode: "demo", Status: "queued",
			Budget: Budget{MaxTrials: 1, TimeoutSeconds: 300}, RequireReview: true,
			Spec: &validLegacySpec, RequiredCapabilities: nil, CreatedAt: now, UpdatedAt: now,
		}
		stale := st.Runs["run_legacy_ok"]
		stale.ID = "run_stale"
		frozen, err := resolveRequiredCapabilities(*stale.Spec)
		if err != nil {
			return err
		}
		frozen.ContractDigest = strings.Repeat("a", 64)
		stale.RequiredCapabilities = &frozen
		st.Runs[stale.ID] = stale
		st.Runs["run_legacy_bad"] = Run{
			ID: "run_legacy_bad", ProjectID: f.project.ID, Title: "Legacy broken", Request: "test",
			Workflow: "design", Runtime: "demo", ExecutionMode: "demo", Status: "queued",
			Budget: Budget{MaxTrials: 1, TimeoutSeconds: 300}, RequireReview: true,
			Spec: &badLegacySpec, RequiredCapabilities: nil, CreatedAt: now, UpdatedAt: now,
		}
		st.Runs["run_legacy_mode_conflict"] = Run{
			ID: "run_legacy_mode_conflict", ProjectID: f.project.ID, Title: "Legacy mode conflict", Request: "test",
			Workflow: "design", Runtime: "demo", ExecutionMode: "lumerical", Status: "queued",
			Budget: Budget{MaxTrials: 1, TimeoutSeconds: 300}, RequireReview: true,
			Spec: &conflictModeSpec, RequiredCapabilities: nil, CreatedAt: now, UpdatedAt: now,
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	cfg := f.api.Config
	f.server.Close()
	f.api.Close()
	restarted, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(restarted.Handler())
	t.Cleanup(func() { srv.Close(); restarted.Close() })
	f.api, f.server = restarted, srv

	snap := restarted.Store.Snapshot()
	stale := snap.Runs["run_stale"]
	if stale.Status != "failed" || stale.Diagnostic == nil || stale.RequiredCapabilities.ContractDigest != strings.Repeat("a", 64) || !strings.Contains(stale.Error, "contract_digest_changed") {
		t.Fatalf("stale approval silently reused or mutated: %+v", stale)
	}
	found := false
	for _, event := range snap.Events {
		if event.RunID == stale.ID && event.Type == "contract_digest_changed" {
			found = true
		}
	}
	if !found {
		t.Fatal("missing contract change event")
	}
	migrated := snap.Runs["run_legacy_ok"]
	if migrated.Status != "queued" || migrated.RequiredCapabilities == nil || migrated.RequiredCapabilities.BackendID != "l0_analytic" {
		t.Fatalf("valid legacy queued run not migrated: %+v", migrated)
	}
	if migrated.Spec.UpstreamArtifacts[0].SHA256 != up.SHA256 {
		t.Fatalf("legacy migration did not pin upstream sha256: %+v", migrated.Spec.UpstreamArtifacts)
	}
	for _, badID := range []string{"run_legacy_bad", "run_legacy_mode_conflict"} {
		rejected := snap.Runs[badID]
		if rejected.Status != "failed" || rejected.Diagnostic == nil || rejected.Diagnostic.Code != "GUARDRAIL_REJECTED" {
			t.Fatalf("unmigratable legacy queued run %s left stuck or missing diagnostic: %+v", badID, rejected)
		}
	}

	// Matching worker can now claim the migrated legacy run.
	f.register("w-legacy-ok", "demo")
	got, _ := f.claim("w-legacy-ok", "demo")
	if got == nil || got.ID != "run_legacy_ok" {
		t.Fatalf("migrated legacy run not claimable: %+v", got)
	}
}

func TestApprovalPinsOmittedUpstreamSHA256M2(t *testing.T) {
	// Medium #4 (M2 audit integrity): approving with {} OR resubmitting the unchanged spec
	// must keep before_spec unmutated (empty sha256), pin after_spec sha256, and record edited=false.
	for _, resubmitUnchanged := range []bool{false, true} {
		name := "empty_approve"
		if resubmitUnchanged {
			name = "unchanged_spec_approve"
		}
		t.Run(name, func(t *testing.T) {
			var planned Spec
			f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = planned }, time.Minute)
			up := f.upload("pinme.sparam", "pinned-bytes")
			planned = universalSpec()
			planned.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: up.ID}} // omitted sha256

			code, b := f.do("POST", "/api/projects/"+f.project.ID+"/runs", map[string]any{
				"title": "pin audit", "request": "test", "workflow": "design", "runtime": "demo",
				"execution_mode": "demo", "spec_version": "2.0", "require_review": true,
				"budget": Budget{MaxTrials: 1, TimeoutSeconds: 300},
			}, testUserToken)
			if code != 202 {
				t.Fatalf("create run: %d %s", code, b)
			}
			var run Run
			_ = json.Unmarshal(b, &run)
			deadline := time.Now().Add(3 * time.Second)
			for time.Now().Before(deadline) {
				_, b = f.do("GET", "/api/runs/"+run.ID, nil, testUserToken)
				_ = json.Unmarshal(b, &run)
				if run.Status == "awaiting_review" {
					break
				}
				time.Sleep(5 * time.Millisecond)
			}
			if run.Status != "awaiting_review" {
				t.Fatalf("expected awaiting_review, got %s", run.Status)
			}
			approveBody := map[string]any{}
			if resubmitUnchanged {
				approveBody["spec"] = run.Spec
			}
			code, b = f.do("POST", "/api/runs/"+run.ID+"/approve", approveBody, testUserToken)
			if code != 200 {
				t.Fatalf("approve: %d %s", code, b)
			}
			var approved Run
			_ = json.Unmarshal(b, &approved)
			if len(approved.Spec.UpstreamArtifacts) != 1 || approved.Spec.UpstreamArtifacts[0].SHA256 != up.SHA256 {
				t.Fatalf("approval did not pin upstream sha256: %+v", approved.Spec.UpstreamArtifacts)
			}
			events, _, _ := f.api.Store.eventsAfter(run.ID, 0)
			foundAudit := false
			for _, ev := range events {
				if ev.Type != "approved" {
					continue
				}
				foundAudit = true
				raw, _ := json.Marshal(ev.Data)
				var audit struct {
					Edited     bool `json:"edited"`
					BeforeSpec Spec `json:"before_spec"`
					AfterSpec  Spec `json:"after_spec"`
				}
				if err := json.Unmarshal(raw, &audit); err != nil {
					t.Fatal(err)
				}
				if audit.Edited {
					t.Fatalf("expected edited=false for %s, got true", name)
				}
				if len(audit.BeforeSpec.UpstreamArtifacts) != 1 || audit.BeforeSpec.UpstreamArtifacts[0].SHA256 != "" {
					t.Fatalf("before_spec sha256 was mutated: %+v", audit.BeforeSpec.UpstreamArtifacts)
				}
				if len(audit.AfterSpec.UpstreamArtifacts) != 1 || audit.AfterSpec.UpstreamArtifacts[0].SHA256 != up.SHA256 {
					t.Fatalf("after_spec sha256 not pinned: %+v", audit.AfterSpec.UpstreamArtifacts)
				}
			}
			if !foundAudit {
				t.Fatal("missing approved audit event")
			}
		})
	}
}

func TestSemVerPrereleaseAndHeartbeatExplicitEmptyM3(t *testing.T) {
	// SemVer 2.0 unit check: 0.3.0-rc.1 < 0.3.0 < 0.3.1-rc.1 < 0.3.2
	for _, bad := range []string{"0.2.9", "0.3.0-rc.1", "0.3.0-alpha.1", "0.3.0-01", "0.03.0", "bad", ""} {
		if validWorkerVersion(bad) {
			t.Fatalf("accepted invalid/prerelease version %q", bad)
		}
	}
	for _, good := range []string{"0.3.0", "0.3.0+build.1", "0.3.1-rc.1", "0.3.2", "v1.0.0"} {
		if !validWorkerVersion(good) {
			t.Fatalf("rejected valid version %q", good)
		}
	}

	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, 100*time.Millisecond)
	_ = f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})

	// Worker with 0.3.0-rc.1 cannot claim.
	rcCap := defaultWorkerCapabilities("w-rc", "demo")
	rcCap["worker_version"] = "0.3.0-rc.1"
	if code, b := f.do("POST", "/api/worker/register", rcCap, testWorkerToken); code != 200 {
		t.Fatalf("register rc worker: %d %s", code, b)
	}
	if got, _ := f.claim("w-rc", "demo"); got != nil {
		t.Fatalf("0.3.0-rc.1 worker claimed run %s", got.ID)
	}

	// Heartbeat with explicit empty or explicit JSON null fields returns 400 and MUST NOT refresh LastSeen (M3 / Medium #5).
	f.register("w-hb", "demo")
	beforeSeen := f.api.Store.Snapshot().Workers["w-hb"].LastSeen
	time.Sleep(130 * time.Millisecond) // let heartbeat expire (>100ms TTL)
	for _, body := range []map[string]any{
		{"worker_id": "w-hb", "worker_version": ""},
		{"worker_id": "w-hb", "worker_version": "0.3.0-rc.1"},
		{"worker_id": "w-hb", "contract_digest": ""},
		{"worker_id": "w-hb", "contract_digest": "not-a-digest"},
		{"worker_id": "w-hb", "worker_version": nil},
		{"worker_id": "w-hb", "contract_digest": nil},
		{"worker_id": "w-hb", "backends": nil},
	} {
		code, resp := f.do("POST", "/api/worker/heartbeat", body, testWorkerToken)
		if code != 400 {
			t.Fatalf("heartbeat %+v: got %d %s want 400", body, code, resp)
		}
		afterSeen := f.api.Store.Snapshot().Workers["w-hb"].LastSeen
		if !afterSeen.Equal(beforeSeen) {
			t.Fatalf("invalid heartbeat %+v mutated LastSeen from %v to %v", body, beforeSeen, afterSeen)
		}
	}
	// Expired worker still cannot claim because invalid/null heartbeats did not refresh LastSeen.
	if got, _ := f.claim("w-hb", "demo"); got != nil {
		t.Fatalf("expired worker claimed run %s after null/empty heartbeats", got.ID)
	}
}

func TestLeaseIDFencingExpiredCompletedAndCancelStopContractM4L1(t *testing.T) {
	s := universalSpec()
	f := newScopedFixture(t, func(sp *Spec, _ *string) { *sp = s }, time.Minute)
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	f.register("w-m4", "demo")
	got, tok := f.claim("w-m4", "demo")
	lid := f.leaseID(tok)
	base := "/api/worker/runs/" + run.ID

	// M4: omitting lease_id on active lease heartbeat/events/fail returns 409.
	if code, _ := f.do("POST", base+"/heartbeat", map[string]any{"worker_id": "w-m4", "lease_token": tok}, testWorkerToken); code != 409 {
		t.Fatalf("heartbeat missing lease_id got %d want 409", code)
	}
	if code, _ := f.do("POST", base+"/events", map[string]any{"worker_id": "w-m4", "lease_token": tok, "type": "progress", "message": "x"}, testWorkerToken); code != 409 {
		t.Fatalf("events missing lease_id got %d want 409", code)
	}
	if code, _ := f.do("POST", base+"/fail", map[string]any{"worker_id": "w-m4", "lease_token": tok, "error": "x"}, testWorkerToken); code != 409 {
		t.Fatalf("fail missing lease_id got %d want 409", code)
	}

	// Complete run normally with valid lease_id.
	res := universalResult()
	res.BackendID = "l0_analytic"
	res.FidelityTier = "L0_analytic"
	res.SolverAdapter = "mode_fde_analytic_demo"
	compPayload := f.completePayload("w-m4", tok, *got, res)
	if code, b := f.do("POST", base+"/complete", compPayload, testWorkerToken); code != 200 {
		t.Fatalf("complete: %d %s", code, b)
	}
	// While lease is still unexpired: repeat complete is idempotent 200, heartbeat returns 409.
	if code, _ := f.do("POST", base+"/complete", compPayload, testWorkerToken); code != 200 {
		t.Fatalf("unexpired repeat complete got %d want 200", code)
	}
	if code, _ := f.do("POST", base+"/heartbeat", map[string]any{"worker_id": "w-m4", "lease_id": lid, "lease_token": tok}, testWorkerToken); code != 409 {
		t.Fatalf("heartbeat on completed run got %d want 409", code)
	}

	// Expire lease on completed run -> BOTH heartbeat AND repeat complete MUST return 409!
	if err := f.api.Store.Update(func(st *State) error {
		l := st.Leases[run.ID]
		l.ExpiresAt = time.Now().Add(-time.Second)
		st.Leases[run.ID] = l
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if code, _ := f.do("POST", base+"/heartbeat", map[string]any{"worker_id": "w-m4", "lease_id": lid, "lease_token": tok}, testWorkerToken); code != 409 {
		t.Fatalf("expired completed heartbeat got %d want 409", code)
	}
	if code, _ := f.do("POST", base+"/complete", compPayload, testWorkerToken); code != 409 {
		t.Fatalf("expired completed repeat complete got %d want 409", code)
	}

	// L1: cancelled run heartbeat returns 200 cancelled=true, renewed=false without extending lease.
	runCancel := f.createAndApproveV2(s, Budget{MaxTrials: 1, TimeoutSeconds: 300})
	_, tokC := f.claim("w-m4", "demo")
	lidC := f.leaseID(tokC)
	expBefore := f.api.Store.Snapshot().Leases[runCancel.ID].ExpiresAt
	if code, _ := f.do("POST", "/api/runs/"+runCancel.ID+"/cancel", nil, testUserToken); code != 200 {
		t.Fatalf("cancel: %d", code)
	}
	time.Sleep(20 * time.Millisecond)
	code, b := f.do("POST", "/api/worker/runs/"+runCancel.ID+"/heartbeat", map[string]any{"worker_id": "w-m4", "lease_id": lidC, "lease_token": tokC}, testWorkerToken)
	if code != 200 || !bytes.Contains(b, []byte(`"cancelled":true`)) || !bytes.Contains(b, []byte(`"renewed":false`)) {
		t.Fatalf("cancelled heartbeat got %d %s", code, b)
	}
	expAfter := f.api.Store.Snapshot().Leases[runCancel.ID].ExpiresAt
	if !expAfter.Equal(expBefore) {
		t.Fatalf("cancelled heartbeat extended lease expiry from %v to %v", expBefore, expAfter)
	}
}

func TestContractDigestMatchesSingleSourceFile(t *testing.T) {
	raw, err := os.ReadFile("../../../../packages/contracts/pdk-guardrails.v1.json")
	if err != nil {
		t.Fatal(err)
	}
	normalized := bytes.ReplaceAll(raw, []byte("\r\n"), []byte("\n"))
	sum := sha256.Sum256(normalized)
	want := hex.EncodeToString(sum[:])
	if got := ContractDigest(); got != want || !digestPattern.MatchString(got) {
		t.Fatalf("ContractDigest mismatch: got %q want %q", got, want)
	}
}
