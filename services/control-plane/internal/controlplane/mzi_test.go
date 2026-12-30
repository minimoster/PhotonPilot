package controlplane

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"
)

func TestOfflineMZICompletion(t *testing.T) {
	for _, n := range []int{3, 4} {
		for _, swap := range []bool{false, true} {
			cases := []string{"valid", "first", "middle", "all", "duplicate-header"}
			if n == 4 {
				cases = append(cases, "explicit-p4", "dark", "reordered", "invalid-set")
			}
			for _, bad := range cases {
				t.Run(fmt.Sprintf("%d/swap=%t/%s", n, swap, bad), func(t *testing.T) {
					checkOfflineMZI(t, n, swap, bad)
				})
			}
		}
	}
}

func checkOfflineMZI(t *testing.T, n int, swap bool, bad string) {
	f := newScopedFixture(t, nil, time.Minute)
	s, r := saxPlan(), universalResult()
	s.SolverBackend, s.FidelityTier, s.MaxCostUnits = "l0_analytic", "L0_analytic", 1
	s.WavelengthNM = Wavelength{1545, 1555, 5}
	s.GoalsV2 = []GoalV2{{ID: "loss", Metric: "insertion_loss_db", Comparator: "lte", Threshold: 4}}
	ports := []string{"p1", "p2", "p3", "p4"}[:n]
	for _, port := range ports {
		s.PortMappings = append(s.PortMappings, PortMapping{PortID: port, MonitorObject: port, ResultDataset: "S", ModeIndex: 1})
	}
	header := "# ports: " + strings.Join(ports, ",") + "\n"
	if bad == "duplicate-header" {
		header += header
	}
	if bad == "reordered" {
		header = "# ports: p1,p3,p2,p4\n"
	}
	if bad == "invalid-set" {
		header = "# ports: p1,p3,p3,p4\n"
	}
	asset := f.upload("splitter.sparam", header)
	s.UpstreamArtifacts[0].AssetID = asset.ID
	r.BackendID, r.FidelityTier, r.SolverAdapter = s.SolverBackend, s.FidelityTier, "interconnect_analytic_demo"
	r.CandidateResults[0].MetricsMap = map[string]float64{"insertion_loss_db": 0.371522, "IL_max_db": 0.371522}
	r.CandidateResults[0].GoalVerdicts = map[string]bool{"loss": true}
	r.SMatrix = nil
	for i := 0; i < 5; i++ {
		outputs := map[string][]float64{"p1": {.02, 0}, "p2": {math.Pow(10, -.371522/20), 0}}
		if n == 4 {
			outputs["p3"], outputs["p2"], outputs["p4"] = outputs["p2"], []float64{.002, 0}, []float64{.2, 0}
		}
		r.SMatrix = append(r.SMatrix, SMatrixSample{CandidateID: "a", CornerID: "nominal", WavelengthNM: 1545 + 2.5*float64(i), PortIn: "p1", Outputs: outputs})
	}
	if bad == "dark" {
		s.UpstreamArtifacts = nil
		for _, x := range r.SMatrix {
			x.Outputs["p3"] = []float64{0, 0}
		}
		r.CandidateResults[0].MetricsMap = map[string]float64{"insertion_loss_db": 120, "IL_max_db": 120}
		r.CandidateResults[0].GoalVerdicts["loss"] = false
		r.CandidateResults[0].NumericPasses = false
	}
	if bad == "explicit-p4" {
		s.GoalsV2[0].PortIn, s.GoalsV2[0].PortOut = "p1", "p4"
		r.CandidateResults[0].MetricsMap["insertion_loss_db"] = -20 * math.Log10(.2)
		r.CandidateResults[0].GoalVerdicts["loss"] = false
		r.CandidateResults[0].NumericPasses = false
	}
	if swap {
		s.PortMappings[1], s.PortMappings[2] = s.PortMappings[2], s.PortMappings[1]
	}
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, MaxCostUnits: 1, TimeoutSeconds: 120})
	f.register("cpu", "demo")
	got, lease := f.claim("cpu", "demo")
	if got == nil {
		t.Fatal("no lease")
	}
	original, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range r.SMatrix {
		if bad == "dark" {
			x.Outputs["p4"] = []float64{0, 0}
		}
		if !member(bad, "first", "middle", "all") || bad == "first" && i != 0 || bad == "middle" && i != len(r.SMatrix)/2 {
			continue
		}
		o := x.Outputs
		if n == 3 {
			o["p3"], o["p4"] = o["p2"], []float64{0, 0}
			if bad == "all" {
				delete(o, "p2")
			} else {
				o["p2"] = []float64{0, 0}
			}
		} else {
			o["p4"], o["p3"] = o["p3"], []float64{0, 0}
		}
	}
	code, b := f.do("POST", "/api/worker/runs/"+run.ID+"/complete", f.completePayload("cpu", lease, *got, r), testWorkerToken)
	stored := f.api.Store.Snapshot().Runs[run.ID]
	t.Logf("HTTP %d status=%s sealed=%t IL=%v", code, stored.Status, stored.Result != nil, r.CandidateResults[0].MetricsMap["insertion_loss_db"])
	if member(bad, "valid", "explicit-p4", "reordered") {
		if code != 200 || stored.Result == nil || stored.Status != "completed" {
			t.Fatalf("valid: %s", b)
		}
	} else if code != 400 || !strings.Contains(string(b), "invalid_result") || stored.Result != nil || stored.Status == "completed" {
		t.Fatalf("invalid rejection: %d %s", code, b)
	} else if !member(bad, "duplicate-header", "invalid-set") {
		var clean Result
		if err := json.Unmarshal(original, &clean); err != nil {
			t.Fatal(err)
		}
		if code, b := f.do("POST", "/api/worker/runs/"+run.ID+"/complete", f.completePayload("cpu", lease, *got, clean), testWorkerToken); code != 200 {
			t.Fatalf("same lease retry: %d %s", code, b)
		}
	}
}
