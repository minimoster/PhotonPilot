package controlplane

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"
)

func saxPlan() Spec {
	s := universalSpec()
	s.Engine, s.DevicePack, s.ProjectSource.BuilderID = "interconnect", "interconnect_circuit", "thermo_optic_mzi_switch"
	s.SolverBackend, s.FidelityTier, s.MaxCostUnits = "l1_sax_jax", "L1_fast_physics", 10
	s.Parameters = []Parameter{{"heater_power_mw", "heater", "power", "mW", nil}}
	s.Candidates[0].Values = map[string]float64{"heater_power_mw": 5}
	s.GoalsV2 = []GoalV2{{ID: "loss", Metric: "insertion_loss_db", Comparator: "lte", Threshold: 7, BandNM: []float64{1550, 1600}}}
	s.UpstreamArtifacts = []Artifact{{Role: "sparam_compact_model", AssetID: "splitter"}}
	return s
}

func TestSaxPlanGuardrails(t *testing.T) {
	b := Budget{MaxTrials: 2, MaxCostUnits: 20, TimeoutSeconds: 120}
	s := saxPlan()
	if err := ValidateSpec(s, b); err != nil {
		t.Fatal(err)
	}
	s.UpstreamArtifacts = nil
	if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Errorf("missing splitter: %v", err)
	}
	s = saxPlan()
	s.MaxTrials, s.MaxCostUnits = 2, 20
	s.Corners = append(s.Corners, Corner{"hot", map[string]float64{"heater_power_mw": 5}})
	if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Errorf("corner drive: %v", err)
	}
	s.Corners[1].Offsets["heater_power_mw"] = 0
	if err := ValidateSpec(s, b); err != nil {
		t.Fatal(err)
	}
}

func saxEvidence() Result {
	r := universalResult()
	r.BackendID, r.FidelityTier, r.SolverAdapter = "l1_sax_jax", "L1_fast_physics", "interconnect_sax_jax"
	r.Provenance, r.ValidationStatus = "open-numerical", "needs_review"
	r.CandidateResults[0].MetricsMap = map[string]float64{"insertion_loss_db": 6.020600, "IL_max_db": 12.041200}
	r.CandidateResults[0].GoalVerdicts = map[string]bool{"loss": true}
	r.SMatrix = nil
	for i, a := range []float64{.25, .5, .8} {
		r.SMatrix = append(r.SMatrix, SMatrixSample{CandidateID: "a", CornerID: "nominal", WavelengthNM: 1500 + 50*float64(i), PortIn: "p1", Outputs: map[string][]float64{"p2": {0, a}}, ModeIndices: map[string]int{"p1": 1, "p2": 1}})
	}
	return r
}

func TestSaxCompletionRequiresRawEvidence(t *testing.T) {
	f := newScopedFixture(t, nil, time.Minute)
	s := saxPlan()
	s.UpstreamArtifacts[0].AssetID = f.upload("splitter.sparam", "fixture").ID
	run := f.createAndApproveV2(s, Budget{MaxTrials: 1, MaxCostUnits: 10, TimeoutSeconds: 120})
	cap := defaultWorkerCapabilities("sax", "demo")
	cap["backends"] = []string{"l1_sax_jax"}
	if code, b := f.do("POST", "/api/worker/register", cap, testWorkerToken); code != 200 {
		t.Fatalf("register %s", b)
	}
	got, lease := f.claim("sax", "demo")
	if got == nil || got.ID != run.ID {
		t.Fatal("missing lease")
	}
	submit := func(r Result) (int, []byte) {
		return f.do("POST", "/api/worker/runs/"+run.ID+"/complete", f.completePayload("sax", lease, *got, r), testWorkerToken)
	}
	for name, mutate := range map[string]func(*Result){
		"empty": func(r *Result) { r.SMatrix = nil },
		"one":   func(r *Result) { r.SMatrix = r.SMatrix[:1] },
		"zero": func(r *Result) {
			for _, x := range r.SMatrix {
				x.Outputs["p2"][1] = 0
			}
		},
		"summary": func(r *Result) {
			r.CircuitSummary = &CircuitSummary{MetricsMap: map[string]float64{"insertion_loss_db": 0.1}}
		},
		"wrong grid":     func(r *Result) { r.SMatrix[1].WavelengthNM++ },
		"reversed":       func(r *Result) { r.SMatrix[1], r.SMatrix[2] = r.SMatrix[2], r.SMatrix[1] },
		"missing mode":   func(r *Result) { r.SMatrix[0].ModeIndices = nil },
		"wrong port":     func(r *Result) { r.SMatrix[0].PortIn = "p2" },
		"wrong band IL":  func(r *Result) { r.CandidateResults[0].MetricsMap["insertion_loss_db"] = 5 },
		"wrong worst IL": func(r *Result) { r.CandidateResults[0].MetricsMap["IL_max_db"] = 6 },
	} {
		r := saxEvidence()
		mutate(&r)
		if code, b := submit(r); code != 400 || !strings.Contains(string(b), "invalid_result") {
			t.Fatalf("%s got %d", name, code)
		}
		if stored := f.api.Store.Snapshot().Runs[run.ID]; stored.Status == "completed" || stored.Result != nil {
			t.Fatal("sealed rejected result")
		}
	}
	if code, b := submit(saxEvidence()); code != 200 {
		t.Fatalf("valid spectrum %d %s", code, b)
	}
}

func TestSaxReturnLossAndTrialCoverage(t *testing.T) {
	s, r := saxPlan(), saxEvidence()
	s.GoalsV2 = append(s.GoalsV2, GoalV2{ID: "rl", Metric: "return_loss_db", PortIn: "p1", PortOut: "p1", Comparator: "gte", Threshold: 10})
	row := &r.CandidateResults[0]
	row.GoalVerdicts["rl"] = true
	row.MetricsMap["return_loss_db"] = 20
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted RL without S11")
	}
	for _, x := range r.SMatrix {
		x.Outputs["p1"] = []float64{.1, 0}
	}
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
	s.GoalsV2[1].PortOut = "p2"
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted transmission as reflection")
	}
	s.GoalsV2[1].PortOut = "p1"
	s.MaxTrials = 2
	s.Corners = append(s.Corners, Corner{"wide", map[string]float64{}})
	other := *row
	other.CornerID = "wide"
	r.CandidateResults = append(r.CandidateResults, other)
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted missing corner spectrum")
	}
	for _, x := range r.SMatrix {
		x.CornerID = "wide"
		r.SMatrix = append(r.SMatrix, x)
	}
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
}

func TestRemoteSharedBodyCorpus(t *testing.T) {
	b, err := os.ReadFile("../../../../packages/contracts/remote-body-cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text   string
		Reject bool
	}
	if err = json.Unmarshal(b, &cases); err != nil || len(cases) == 0 {
		t.Fatal(err)
	}
	for _, c := range cases {
		if (validateRemoteAssetContent("sparam", []byte(c.Text)) != nil) != c.Reject {
			t.Errorf("wrong isolation verdict %q", c.Text)
		}
	}
}

func TestOfflineSplitterMappingOrder(t *testing.T) {
	s, r := saxPlan(), saxEvidence()
	s.SolverBackend = "l1_scipy_fdms"
	r.BackendID = s.SolverBackend
	r.SolverAdapter = "interconnect_l1_network"
	for _, order := range [][]string{{"p1", "p2", "p3"}, {"p1", "p3", "p2"}} {
		s.PortMappings = nil
		for _, port := range order {
			s.PortMappings = append(s.PortMappings, PortMapping{PortID: port, ModeIndex: 1})
		}
		if err := ValidateResultV2(r, s); err != nil {
			t.Errorf("%v: %v", order, err)
		}
	}
	for _, x := range r.SMatrix {
		x.Outputs["p3"] = x.Outputs["p2"]
		delete(x.Outputs, "p2")
	}
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted p3 instead of p2")
	}
}

func TestSaxDarkBand(t *testing.T) {
	s, r := saxPlan(), saxEvidence()
	row := r.CandidateResults[0]
	row.MetricsMap["insertion_loss_db"] = 120
	row.MetricsMap["IL_max_db"] = 120
	row.GoalVerdicts["loss"] = false
	r.CandidateResults[0].NumericPasses = false
	for _, x := range r.SMatrix[1:] {
		x.Outputs["p2"][1] = 0
	}
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
	row.MetricsMap["insertion_loss_db"] = 119
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted forged loss")
	}
	row.MetricsMap["insertion_loss_db"] = 120
	s.GoalsV2[0].BandNM = []float64{1551, 1552}
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted empty band")
	}
	s.GoalsV2[0].BandNM = []float64{1550, 1600}
	r.SMatrix[0].Outputs["p2"][1] = 0
	if ValidateResultV2(r, s) == nil {
		t.Fatal("accepted entirely dark spectrum")
	}
}

func TestThermalTrenchPresence(t *testing.T) {
	for _, raw := range []string{`{}`, `{"trench_width_um":0}`, `{"trench_width_um":0.5}`, `{"unknown":0}`} {
		var estimate ThermalEstimate
		dec := json.NewDecoder(strings.NewReader(raw))
		dec.DisallowUnknownFields()
		err := dec.Decode(&estimate)
		if strings.Contains(raw, "unknown") {
			if err == nil {
				t.Fatal("accepted unknown field")
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(estimate)
		if err != nil {
			t.Fatal(err)
		}
		var got, want map[string]float64
		json.Unmarshal(b, &got)
		json.Unmarshal([]byte(raw), &want)
		a, ok := got["trench_width_um"]
		v, present := want["trench_width_um"]
		if ok != present || a != v {
			t.Errorf("%s became %s", raw, b)
		}
	}
}
