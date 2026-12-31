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
		for _, kind := range []string{"empty", "reverse", "TM", "neff", "dimension", "adapter", "valid"} {
			r := universalResult()
			r.SolverAdapter, r.BackendID, r.FidelityTier = "mode_fde_femwell", "l1_femwell", "L1_fast_physics"
			r.Provenance, r.ValidationStatus = "open-numerical", "needs_review"
			r.SMatrix = nil
			r.ModeTable = []ModeRow{{1, 2.44, .98}, {2, 1.77, .05}}
			r.CandidateResults[0].GoalVerdicts = map[string]bool{"index": true}
			m := map[string]float64{"neff": 2.44, "te_fraction": .98, "width_nm": 500, "height_nm": 220, "mesh_nm": 20, "boundary_um": 2, "wavelength_nm": 1550, "n_clad": 1.44, "n_core": 3.48, "triangles": 6174}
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
		}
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
}
