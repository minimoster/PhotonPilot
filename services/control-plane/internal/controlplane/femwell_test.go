package controlplane

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

func femwellPlan() Spec {
	s := universalSpec()
	s.SolverBackend, s.FidelityTier, s.MaxCostUnits = "l1_femwell", "L1_fast_physics", 10
	s.GoalsV2 = s.GoalsV2[1:]
	return s
}

func TestFemwellScope(t *testing.T) {
	b := Budget{MaxTrials: 1, MaxCostUnits: 10}
	if err := ValidateSpec(femwellPlan(), b); err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*Spec){
		"stack":    func(s *Spec) { s.ProjectSource.StackID = "sin_400nm" },
		"pack":     func(s *Spec) { s.DevicePack = "rib_waveguide" },
		"builder":  func(s *Spec) { s.ProjectSource.BuilderID = "rib" },
		"engine":   func(s *Spec) { s.Engine = "mode_eme" },
		"upstream": func(s *Spec) { s.UpstreamArtifacts = []Artifact{{AssetID: "model", Role: "temperature_map"}} },
		"goal":     func(s *Spec) { s.GoalsV2[0].Metric = "ng" },
		"boundary": func(s *Spec) { s.SolverSettings = &SolverSettings{BoundaryCondition: "PML"} },
		"mesh":     func(s *Spec) { x := .01; s.SolverSettings = &SolverSettings{MeshNM: &x} },
	} {
		s := femwellPlan()
		mutate(&s)
		if ValidateSpec(s, b) == nil {
			t.Errorf("accepted %s", name)
		}
	}
}

func femwellApprovalStatus(t *testing.T, s Spec) (int, Run) {
	t.Helper()
	f := newScopedFixture(t, func(got *Spec, _ *string) { *got = femwellPlan() }, time.Minute)
	budget := Budget{MaxTrials: 1, MaxCostUnits: 10, TimeoutSeconds: 120}
	code, body := f.do("POST", "/api/projects/"+f.project.ID+"/runs", map[string]any{
		"title": "default geometry gate", "request": "Solve the approved strip cross-section",
		"workflow": "design", "runtime": "demo", "execution_mode": "demo", "spec_version": "2.0",
		"require_review": true, "budget": budget,
	}, testUserToken)
	if code != 202 {
		t.Fatalf("create: %d %s", code, body)
	}
	var run Run
	if json.Unmarshal(body, &run) != nil {
		t.Fatal("invalid run body")
	}
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		_, body = f.do("GET", "/api/runs/"+run.ID, nil, testUserToken)
		if json.Unmarshal(body, &run) != nil {
			t.Fatal("invalid run snapshot")
		}
		if run.Status == "awaiting_review" {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if run.Status != "awaiting_review" {
		t.Fatalf("plan status: %s", run.Status)
	}
	code, body = f.do("POST", "/api/runs/"+run.ID+"/approve", map[string]any{"spec": s}, testUserToken)
	_, snapshot := f.do("GET", "/api/runs/"+run.ID, nil, testUserToken)
	if json.Unmarshal(snapshot, &run) != nil {
		t.Fatal("invalid approved run")
	}
	return code, run
}

func TestFemwellDefaultGeometryApproval(t *testing.T) {
	for _, tc := range []struct {
		name      string
		configure func(*Spec)
		want      int
	}{
		{"default PDK", func(*Spec) {}, 200},
		{"default width below PDK", func(s *Spec) {
			s.Parameters = []Parameter{{Name: "height", TargetObject: "core", Property: "z span", Unit: "nm", Bounds: []float64{100, 300}}}
			s.Candidates[0].Values = map[string]float64{"height": 220}
			s.ProjectSource.PDK = basePDKConfig()
			s.ProjectSource.PDK.MinWidthNM = ref(550.0)
		}, 400},
		{"default height below PDK", func(s *Spec) {
			s.ProjectSource.PDK = basePDKConfig()
			s.ProjectSource.PDK.MinFeatureNM = ref(230.0)
		}, 400},
		{"explicit width below PDK", func(s *Spec) {
			s.ProjectSource.PDK = basePDKConfig()
			s.ProjectSource.PDK.MinWidthNM = ref(550.0)
		}, 400},
		{"explicit width above PDK", func(s *Spec) {
			s.Candidates[0].Values["width"] = 560
			s.ProjectSource.PDK = basePDKConfig()
			s.ProjectSource.PDK.MinWidthNM = ref(550.0)
		}, 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := femwellPlan()
			tc.configure(&s)
			code, run := femwellApprovalStatus(t, s)
			if code != tc.want {
				t.Fatalf("approve: HTTP %d, status %s", code, run.Status)
			}
			if code == 400 && (run.Status != "awaiting_review" || run.RequiredCapabilities != nil || run.Result != nil) {
				t.Fatalf("rejected approval queued: %+v", run)
			}
			t.Logf("approve: HTTP %d, status %s", code, run.Status)
		})
	}
}

func TestFemwellTEFractionApproval(t *testing.T) {
	for _, tc := range []struct {
		name, comparator string
		threshold        float64
		want             int
	}{
		{"reachable gte", "gte", .9, 200},
		{"gte lower bound", "gte", 0, 200},
		{"gte upper bound", "gte", 1, 200},
		{"lte lower bound", "lte", 0, 200},
		{"lte upper bound", "lte", 1, 200},
		{"always true low gte", "gte", -.1, 200},
		{"always true high lte", "lte", 1.1, 200},
		{"unreachable gte", "gte", 1.1, 400},
		{"unreachable lte", "lte", -.1, 400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := femwellPlan()
			s.GoalsV2[0].Metric = "te_fraction"
			s.GoalsV2[0].Comparator = tc.comparator
			s.GoalsV2[0].Threshold = tc.threshold
			code, run := femwellApprovalStatus(t, s)
			if code != tc.want || code == 400 &&
				(run.Status != "awaiting_review" || run.RequiredCapabilities != nil || run.Result != nil) {
				t.Fatalf("approve: HTTP %d, status %s", code, run.Status)
			}
			t.Logf("%s %.1f: HTTP %d, status %s", tc.comparator, tc.threshold, code, run.Status)
		})
	}
}

func TestFemwellMaterialAndMeshParity(t *testing.T) {
	for _, tc := range []struct {
		wl, si, oxide float64
	}{
		{1500, 3.483137673660517, 1.4446176596495854},
		{1550, 3.478785824725381, 1.4440236217032607},
		{1600, 3.4748516196224672, 1.4434190019685604},
	} {
		si, oxide := femwellIndices(tc.wl)
		if !within(si, tc.si-1e-12, tc.si+1e-12) || !within(oxide, tc.oxide-1e-12, tc.oxide+1e-12) {
			t.Fatalf("material index mismatch at %g nm: %g, %g", tc.wl, si, oxide)
		}
	}
	for _, tc := range []struct {
		width, mesh, margin, count float64
	}{
		{500, 40, 2, 3096}, {500, 20, 2, 6174}, {500, 10, 2, 13720}, {500, 20, 3, 7590},
		{279.999, 20, 2, 5096}, {280, 20, 2, 5096}, {280.001, 20, 2, 5194},
		{559.999, 20, 2, 6468}, {560, 20, 2, 6468}, {560.001, 20, 2, 6566},
		{560, 10, 2, 14560},
	} {
		if got := femwellTriangles(tc.width, 220, tc.mesh, tc.margin); got != tc.count {
			t.Fatalf("mesh mismatch for %g nm / %g nm / %g um: %g", tc.width, tc.mesh, tc.margin, got)
		}
	}
}

func TestFemwellLeaseAndEvidence(t *testing.T) {
	f := newScopedFixture(t, nil, time.Minute)
	run := f.createAndApproveV2(femwellPlan(), Budget{MaxTrials: 1, MaxCostUnits: 10, TimeoutSeconds: 120})
	if run.RequiredCapabilities == nil || run.RequiredCapabilities.BackendID != "l1_femwell" {
		t.Fatal("backend not frozen")
	}
	for _, tc := range []struct{ id, kind, platform, token string }{
		{"wrong-scope", "linux", "linux", testWorkerToken},
		{"windows", "windows-native", "windows", testOpenSourceToken},
		{"mac", "macos", "darwin", testOpenSourceToken},
		{"missing", "linux", "linux", testOpenSourceToken},
		{"wsl", "wsl2-linux", "linux-wsl2", testOpenSourceToken},
	} {
		caps := defaultWorkerCapabilities(tc.id, "demo")
		caps["backends"], caps["runtime_kind"], caps["platform"] = []string{"l1_femwell"}, tc.kind, tc.platform
		if tc.id == "missing" {
			caps["missing_dependencies"] = map[string][]string{"l1_femwell": {"femwell"}}
		}
		if code, b := f.do("POST", "/api/worker/register", caps, tc.token); code != 200 {
			t.Fatal(string(b))
		}
		code, data := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": tc.id, "mode": "demo"}, tc.token)
		var got struct {
			Run     *Run   `json:"run"`
			LeaseID string `json:"lease_id"`
			Token   string `json:"lease_token"`
		}
		if code != 200 || json.Unmarshal(data, &got) != nil || (got.Run != nil) != (tc.id == "wsl") {
			t.Fatal(tc.id, "incorrect dispatch")
		}
		if got.Run == nil {
			continue
		}
		if got.Run.ID != run.ID {
			t.Fatal("wrong lease")
		}
		for _, kind := range []string{"empty", "reverse", "TM", "neff", "dimension", "adapter", "inflated-index", "fractional-triangles", "wrong-triangle-count", "fake-material", "shifted-wall", "missing-wall", "valid"} {
			r := universalResult()
			r.SolverAdapter, r.BackendID, r.FidelityTier = "mode_fde_femwell", "l1_femwell", "L1_fast_physics"
			r.Provenance, r.ValidationStatus = "open-numerical", "needs_review"
			r.SMatrix = nil
			r.ModeTable = []ModeRow{{1, 2.44, .98}, {2, 1.77, .05}}
			r.CandidateResults[0].GoalVerdicts = map[string]bool{"index": true}
			m := map[string]float64{"neff": 2.44, "te_fraction": .98, "width_nm": 500, "height_nm": 220, "mesh_nm": 20, "boundary_um": 2, "wavelength_nm": 1550, "n_clad": 1.4440236217032607, "n_core": 3.478785824725381, "triangles": 6174,
				"fde_x_min_um": -2.25, "fde_x_max_um": 2.25, "fde_z_min_um": -2.11, "fde_z_max_um": 2.11}
			r.CandidateResults[0].MetricsMap = m
			switch kind {
			case "empty":
				r.ModeTable = nil
			case "reverse":
				r.ModeTable[0], r.ModeTable[1] = r.ModeTable[1], r.ModeTable[0]
			case "TM":
				r.ModeTable[0].Overlap = .1
				m["te_fraction"] = .1
			case "neff":
				m["neff"] = 2.6
			case "dimension":
				m["width_nm"] = 600
			case "adapter":
				r.SolverAdapter = "mode_fde_l1_fdms"
			case "inflated-index":
				r.ModeTable[0].Neff, m["neff"], m["n_core"] = 3.90, 3.90, 3.99
			case "fractional-triangles":
				m["triangles"] = .25
			case "wrong-triangle-count":
				m["triangles"] = 6176
			case "fake-material":
				m["n_core"] = 3.99
			case "shifted-wall":
				m["fde_x_min_um"], m["fde_x_max_um"] = -2.15, 2.35
			case "missing-wall":
				delete(m, "fde_x_min_um")
			}
			body := f.completePayload(tc.id, got.Token, *got.Run, r)
			body["lease_id"] = got.LeaseID
			code, b := f.do("POST", "/api/worker/runs/"+run.ID+"/complete", body, tc.token)
			stored := f.api.Store.Snapshot().Runs[run.ID]
			if kind == "valid" {
				if code != 200 || stored.Status != "completed" || stored.Result == nil || stored.Result.Evidence == nil {
					t.Fatalf("valid: %d %s", code, b)
				}
			} else if code != 400 || stored.Status != "running" || stored.Result != nil {
				t.Fatalf("%s: %d", kind, code)
			}
			t.Logf("%s: HTTP %d, status %s, sealed %t", kind, code, stored.Status, stored.Result != nil)
		}
		cancelled := f.createAndApproveV2(femwellPlan(), Budget{MaxTrials: 1, MaxCostUnits: 10, TimeoutSeconds: 120})
		code, data = f.do("POST", "/api/worker/claim", map[string]any{"worker_id": tc.id, "mode": "demo"}, tc.token)
		if code != 200 || json.Unmarshal(data, &got) != nil || got.Run == nil || got.Run.ID != cancelled.ID {
			t.Fatal("second claim", code, string(data))
		}
		if code, data = f.do("POST", "/api/runs/"+cancelled.ID+"/cancel", nil, testUserToken); code != 200 {
			t.Fatal("cancel", code, string(data))
		}
		payload := f.completePayload(tc.id, got.Token, *got.Run, universalResult())
		payload["lease_id"] = got.LeaseID
		code, data = f.do("POST", "/api/worker/runs/"+cancelled.ID+"/complete", payload, tc.token)
		if state := f.api.Store.Snapshot().Runs[cancelled.ID]; code != 409 || state.Result != nil || state.Status != "cancelled" {
			t.Fatalf("late completion: %d %s", code, data)
		}
		t.Logf("cancelled late completion: HTTP %d", code)
	}
}

func TestFemwellLinuxWorker(t *testing.T) {
	python := os.Getenv("PHOTONPILOT_TEST_FEMWELL_PYTHON")
	if python == "" {
		t.Skip("set PHOTONPILOT_TEST_FEMWELL_PYTHON to the Linux extra interpreter")
	}
	f := newScopedFixture(t, nil, time.Minute)
	run := f.createAndApproveV2(femwellPlan(), Budget{MaxTrials: 1, MaxCostUnits: 10, TimeoutSeconds: 120})
	src, err := filepath.Abs("../../../../workers/lumerical/src")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, "-m", "photonpilot_worker.open_source_worker", "--once")
	cmd.Env = []string{"PATH=" + os.Getenv("PATH"), "HOME=" + t.TempDir(), "PYTHONPATH=" + src,
		"PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN=" + testOpenSourceToken, "PHOTONPILOT_CONTROL_PLANE_URL=" + f.server.URL,
		"PHOTONPILOT_WORK_DIR=" + t.TempDir(), "PYTHONDONTWRITEBYTECODE=1"}
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	x := f.api.Store.Snapshot().Runs[run.ID]
	if x.Status != "completed" || x.Result == nil || x.Result.Evidence == nil || x.Result.SolverAdapter != "mode_fde_femwell" ||
		x.Result.Provenance != "open-numerical" || x.Result.ValidationStatus != "needs_review" || !within(x.Result.ModeTable[0].Neff, 2.43, 2.46) {
		t.Fatalf("unexpected outcome: %s %+v", x.Status, x.Diagnostic)
	}
	t.Logf("completed: %s %s %+v", x.Result.SolverAdapter, x.Result.ValidationStatus, x.Result.ModeTable)
	wide := femwellPlan()
	wide.Candidates[0].Values["width"] = 560
	wideRun := f.createAndApproveV2(wide, Budget{MaxTrials: 1, MaxCostUnits: 10, TimeoutSeconds: 120})
	wideWorker := exec.CommandContext(ctx, python, "-m", "photonpilot_worker.open_source_worker", "--once")
	wideWorker.Env = cmd.Env
	if out, err := wideWorker.CombinedOutput(); err != nil {
		t.Fatalf("560 nm worker: %v: %s", err, out)
	}
	y := f.api.Store.Snapshot().Runs[wideRun.ID]
	if y.Status != "completed" || y.Result == nil || y.Result.ValidationStatus != "needs_review" ||
		y.Result.CandidateResults[0].MetricsMap["triangles"] != 6468 {
		t.Fatalf("560 nm result: %s %+v", y.Status, y.Diagnostic)
	}
	t.Logf("560 nm completed: neff %.9f, triangles %.0f", y.Result.ModeTable[0].Neff,
		y.Result.CandidateResults[0].MetricsMap["triangles"])
}
