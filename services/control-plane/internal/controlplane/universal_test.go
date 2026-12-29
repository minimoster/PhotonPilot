package controlplane

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"testing"
)

func universalSpec() Spec {
	return Spec{Version: "2.0", Template: "universal-lumerical-v2", Engine: "mode_fde", DevicePack: "strip_waveguide", ExecutionMode: "demo", MaxTrials: 1,
		ProjectSource: &ProjectSource{Mode: "parameterized_builder", BuilderID: "strip", StackID: "soi_220nm"},
		WavelengthNM:  Wavelength{1500, 1600, 3},
		Parameters:    []Parameter{{"width", "core", "x span", "nm", []float64{400, 600}}},
		Candidates:    []Candidate{{"a", map[string]float64{"width": 500}}},
		Corners:       []Corner{{"nominal", map[string]float64{}}},
		GoalsV2:       []GoalV2{{ID: "loss", Metric: "il_db", Comparator: "lte", Threshold: 1}, {ID: "index", Metric: "neff", Comparator: "gte", Threshold: 2}}}
}
func universalResult() Result {
	return Result{SchemaVersion: "2.0", Summary: "Synthetic fixture", Provenance: "analytic-demo", ValidationStatus: "demo_only",
		CandidateResults: []CandidateResult{{CandidateID: "a", CornerID: "nominal", MetricsMap: map[string]float64{"il_db": 1, "neff": 2.4}, GoalVerdicts: map[string]bool{"loss": true, "index": true}, NumericPasses: true}},
		SMatrix:          []SMatrixSample{{nil, nil, "a", "nominal", 1550, "in", map[string][]float64{"out": {0, .8}, "in": {.6, 0}}}}}
}
func TestNativeMMIEvidence(t *testing.T) {
	s, r := universalSpec(), universalResult()
	s.Engine, s.ExecutionMode, s.DevicePack, s.ProjectSource.BuilderID = "fdtd", "lumerical", "mmi_splitter", "mmi_2x2"
	s.WavelengthNM = Wavelength{1550, 1550, 1}
	r.Provenance, r.ValidationStatus = "lumerical", "needs_review"
	col := &r.SMatrix[0]
	col.PortIn = "p1"
	col.Outputs = map[string][]float64{"p1": {0, 0}, "p2": {0, 0}, "p3": {0.5, 0}, "p4": {0.4, 0}}
	col.ModeIndices = map[string]int{"p1": 1, "p2": 1, "p3": 1, "p4": 1}
	col.NativeT = map[string]float64{"p3": 0.5, "p4": 0.5}
	s.GoalsV2 = []GoalV2{{ID: "im", Metric: "modal_imbalance_max_db", Comparator: "lte", Threshold: 0.2}}
	row := &r.CandidateResults[0]
	row.MetricsMap = map[string]float64{"modal_imbalance_max_db": 1.9382, "modal_IL_max_db": 6.0206, "IL_max_db": 6.0206}
	row.GoalVerdicts = map[string]bool{"im": false}
	row.NumericPasses = false
	for _, k := range []string{"imbalance_max_db", "native_T_IM_max_db", "native_T_EL_max_db"} {
		r.CandidateResults[0].MetricsMap[k] = 0
	}
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
	row.GoalVerdicts["im"], row.NumericPasses = true, true
	if ValidateResultV2(r, s) == nil {
		t.Fatal("forged verdict accepted")
	}
	row.MetricsMap["modal_imbalance_max_db"] = 0
	if ValidateResultV2(r, s) == nil {
		t.Fatal("forged modal IM and passing verdicts accepted")
	}
	row.GoalVerdicts["im"], row.NumericPasses = false, false
	row.MetricsMap["modal_imbalance_max_db"] = 1.9382
	for _, key := range []string{"IL_max_db", "modal_IL_max_db"} {
		row.MetricsMap[key] = 0
		if ValidateResultV2(r, s) == nil {
			t.Fatal("forged IL accepted", key)
		}
		row.MetricsMap[key] = 6.0206
	}
	col.PortIn = "p2"
	if ValidateResultV2(r, s) == nil {
		t.Fatal("wrong column accepted")
	}
	col.PortIn = "p1"
	col.NativeT = nil
	if ValidateResultV2(r, s) == nil {
		t.Fatal("missing power accepted")
	}
	for _, key := range []string{"imbalance_max_db", "native_T_IM_max_db", "native_T_EL_max_db"} {
		delete(row.MetricsMap, key)
	}
	s.WavelengthNM = Wavelength{1550, 1560, 2}
	s.GoalsV2 = []GoalV2{{ID: "il", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 8, PortIn: "p2", PortOut: "p4", BandNM: []float64{1550, 1551}}}
	col.PortIn = "p2"
	col.ModeIndices["p4"] = 2
	s.PortMappings = []PortMapping{{PortID: "p4", ModeIndex: 2}, {PortID: "p2", ModeIndex: 1}, {PortID: "p3", ModeIndex: 1}, {PortID: "p1", ModeIndex: 1}}
	second := *col
	second.WavelengthNM = 1560
	second.Outputs = map[string][]float64{"p1": {0, 0}, "p2": {0, 0}, "p3": {0, .5}, "p4": {0, .25}}
	r.SMatrix = append(r.SMatrix, second)
	row.MetricsMap["modal_IL_max_db"] = 7.9588
	row.MetricsMap["modal_imbalance_max_db"] = 6.0206
	row.GoalVerdicts = map[string]bool{"il": true}
	row.NumericPasses = true
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
	row.MetricsMap["modal_IL_max_db"] = 6.0206
	if ValidateResultV2(r, s) == nil {
		t.Fatal("wrong output accepted")
	}
	// Multiple goals on same metric: later scoped goal without PortOut resets output to p3 and band to full.
	s.GoalsV2 = append(s.GoalsV2, GoalV2{ID: "il_full", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 8, PortIn: "p2"})
	row.GoalVerdicts["il_full"] = true
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
	// Empty band match must be rejected even if a later goal matches.
	s.GoalsV2[0].BandNM = []float64{1551, 1552}
	if ValidateResultV2(r, s) == nil {
		t.Fatal("empty band accepted")
	}
	// Incomplete port_mappings must be rejected.
	s.GoalsV2 = s.GoalsV2[1:]
	delete(row.GoalVerdicts, "il")
	s.PortMappings = s.PortMappings[:3]
	if ValidateResultV2(r, s) == nil {
		t.Fatal("incomplete port_mappings accepted")
	}
	// Unscoped alias inherits IL_max_db; tampering alias must fail.
	s.PortMappings = []PortMapping{{PortID: "p4", ModeIndex: 2}, {PortID: "p2", ModeIndex: 1}, {PortID: "p3", ModeIndex: 1}, {PortID: "p1", ModeIndex: 1}}
	s.GoalsV2 = append(s.GoalsV2, GoalV2{ID: "alias", Metric: "il_db", Comparator: "lte", Threshold: 8})
	row.MetricsMap["il_db"] = 6.0206
	row.GoalVerdicts["alias"] = true
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
	row.MetricsMap["il_db"] = 0
	if ValidateResultV2(r, s) == nil {
		t.Fatal("forged il_db alias accepted")
	}
}

func TestNativeMMIMultiGoalAndThresholdParity(t *testing.T) {
	makeC1 := func() (Spec, Result) {
		s, r := universalSpec(), universalResult()
		s.Engine, s.ExecutionMode, s.DevicePack, s.ProjectSource.BuilderID = "fdtd", "lumerical", "mmi_splitter", "mmi_2x2"
		s.WavelengthNM = Wavelength{1550, 1550, 1}
		r.Provenance, r.ValidationStatus = "lumerical", "needs_review"
		col := &r.SMatrix[0]
		col.PortIn = "p1"
		col.Outputs = map[string][]float64{
			"p1": {0.000291216129, 0.00276609453},
			"p2": {0.00115070493, 0.00003121219},
			"p3": {-0.03470233, -0.43564657},
			"p4": {0.41847313, -0.04289803},
		}
		col.ModeIndices = map[string]int{"p1": 1, "p2": 1, "p3": 1, "p4": 1}
		col.NativeT = map[string]float64{"p3": 0.51114088, "p4": 0.48878179}
		r.CandidateResults[0].MetricsMap = map[string]float64{
			"modal_imbalance_max_db": 0.331405,
			"modal_IL_max_db":        7.189844,
			"IL_max_db":              7.189844,
			"imbalance_max_db":       0.194256,
			"native_T_IM_max_db":     0.194256,
			"native_T_EL_max_db":     0.000336,
		}
		return s, r
	}

	// Same modal_IL_max_db on P4 (7.521249 fail) and P3 / default (7.189844 pass), in either order.
	p4 := GoalV2{ID: "il_p4", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 7.35, PortOut: "p4"}
	p3 := GoalV2{ID: "il_p3", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 7.35, PortOut: "p3"}
	def := GoalV2{ID: "il_def", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 7.35}
	for _, tc := range []struct {
		goals  []GoalV2
		passID string
	}{
		{[]GoalV2{p4, p3}, "il_p3"},
		{[]GoalV2{p3, p4}, "il_p3"},
		{[]GoalV2{p4, def}, "il_def"},
	} {
		s, r := makeC1()
		s.GoalsV2 = tc.goals
		row := &r.CandidateResults[0]
		row.GoalVerdicts = map[string]bool{"il_p4": false, tc.passID: true}
		row.NumericPasses = false
		if err := ValidateResultV2(r, s); err != nil {
			t.Fatal(err)
		}
		row.GoalVerdicts["il_p4"], row.NumericPasses = true, true
		if ValidateResultV2(r, s) == nil {
			t.Fatal("forged all-pass accepted")
		}
	}

	// Unscoped il_db alias must use default p3, never inherit a preceding p4 IL_max_db goal.
	for _, goals := range [][]GoalV2{
		{{ID: "il_p4", Metric: "IL_max_db", Comparator: "lte", Threshold: 7.35, PortOut: "p4"}, {ID: "alias", Metric: "il_db", Comparator: "lte", Threshold: 7.35}},
		{{ID: "alias", Metric: "il_db", Comparator: "lte", Threshold: 7.35}, {ID: "il_p4", Metric: "IL_max_db", Comparator: "lte", Threshold: 7.35, PortOut: "p4"}},
	} {
		s, r := makeC1()
		s.GoalsV2 = goals
		row := &r.CandidateResults[0]
		row.MetricsMap["IL_max_db"] = 7.521249
		row.MetricsMap["il_db"] = 7.189844
		row.GoalVerdicts = map[string]bool{"il_p4": false, "alias": true}
		row.NumericPasses = false
		if err := ValidateResultV2(r, s); err != nil {
			t.Fatal(err)
		}
		row.MetricsMap["il_db"] = 7.521249
		row.GoalVerdicts["alias"] = false
		if ValidateResultV2(r, s) == nil {
			t.Fatal("alias inheriting p4 accepted")
		}
	}

	// Distinct sub-bands on the same metric evaluate independently in either order.
	b1 := GoalV2{ID: "b1", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 7.0, BandNM: []float64{1550, 1551}}
	b2 := GoalV2{ID: "b2", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: 7.0, BandNM: []float64{1559, 1560}}
	for _, goals := range [][]GoalV2{{b1, b2}, {b2, b1}} {
		s, r := makeC1()
		s.WavelengthNM = Wavelength{1550, 1560, 2}
		s.GoalsV2 = goals
		r.SMatrix[0].Outputs = map[string][]float64{"p1": {0, 0}, "p2": {0, 0}, "p3": {0.5, 0}, "p4": {0.4, 0}}
		r.SMatrix[0].NativeT = nil
		second := r.SMatrix[0]
		second.WavelengthNM = 1560
		second.Outputs = map[string][]float64{"p1": {0, 0}, "p2": {0, 0}, "p3": {0.4, 0}, "p4": {0.5, 0}}
		r.SMatrix = append(r.SMatrix, second)
		row := &r.CandidateResults[0]
		row.MetricsMap = map[string]float64{"modal_imbalance_max_db": 1.9382, "modal_IL_max_db": 7.9588, "IL_max_db": 7.9588}
		row.GoalVerdicts = map[string]bool{"b1": true, "b2": false}
		row.NumericPasses = false
		if err := ValidateResultV2(r, s); err != nil {
			t.Fatal(err)
		}
		row.GoalVerdicts["b2"], row.NumericPasses = true, true
		if ValidateResultV2(r, s) == nil {
			t.Fatal("forged sub-band all-pass accepted")
		}
	}

	// Conflicting scopes on non-recomputed metrics must be explicitly rejected.
	sConf, rConf := makeC1()
	sConf.WavelengthNM = Wavelength{1550, 1560, 2}
	sConf.GoalsV2 = []GoalV2{
		{ID: "er1", Metric: "ER_min_db", Comparator: "gte", Threshold: 10, BandNM: []float64{1550, 1551}},
		{ID: "er2", Metric: "ER_min_db", Comparator: "gte", Threshold: 10, BandNM: []float64{1559, 1560}},
	}
	rConf.CandidateResults[0].MetricsMap["ER_min_db"] = 20
	rConf.CandidateResults[0].GoalVerdicts = map[string]bool{"er1": true, "er2": true}
	rConf.CandidateResults[0].NumericPasses = true
	if ValidateResultV2(rConf, sConf) == nil {
		t.Fatal("conflicting non-MMI metric scopes accepted")
	}

	// Threshold rounding boundaries (below, equal, above 7.189844) and native_T boundary.
	for _, tc := range []struct {
		thr       float64
		wantPass  bool
		forgedVal float64
	}{
		{7.18984395, false, 7.1898439},
		{7.189844, true, 7.1898441},
		{7.18984405, true, 7.1898441},
	} {
		s, r := makeC1()
		s.GoalsV2 = []GoalV2{{ID: "il", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: tc.thr}}
		row := &r.CandidateResults[0]
		row.GoalVerdicts = map[string]bool{"il": tc.wantPass}
		row.NumericPasses = tc.wantPass
		if err := ValidateResultV2(r, s); err != nil {
			t.Fatal(tc.thr, err)
		}
		row.MetricsMap["modal_IL_max_db"] = tc.forgedVal
		row.GoalVerdicts["il"], row.NumericPasses = !tc.wantPass, !tc.wantPass
		if ValidateResultV2(r, s) == nil {
			t.Fatal("forged threshold-crossing modal IL accepted", tc.thr)
		}
	}
	sT, rT := makeC1()
	sT.GoalsV2 = []GoalV2{{ID: "im", Metric: "native_T_IM_max_db", Comparator: "lte", Threshold: 0.19425595}}
	rT.CandidateResults[0].GoalVerdicts = map[string]bool{"im": false}
	rT.CandidateResults[0].NumericPasses = false
	if err := ValidateResultV2(rT, sT); err != nil {
		t.Fatal(err)
	}
	rT.CandidateResults[0].MetricsMap["native_T_IM_max_db"] = 0.1942559
	rT.CandidateResults[0].GoalVerdicts["im"], rT.CandidateResults[0].NumericPasses = true, true
	if ValidateResultV2(rT, sT) == nil {
		t.Fatal("forged threshold-crossing native T IM accepted")
	}

	// Halfway tie determinism: P3=P4=0.43702645259632383+0i -> exact IL 7.18984550000000047... -> 7.189846.
	// With threshold 7.189845, failing 7.189846 must be accepted and forged 7.189845 all-pass must be rejected.
	for _, tc := range []struct {
		amp      float64
		wantIL   float64
		thr      float64
		wantPass bool
		forgeIL  float64
	}{
		// Exact half1 counterexample (strictly above .xxxxxx5 -> rounds up to 7.189846)
		{0.43702645259632383, 7.189846, 7.189845, false, 7.189845},
		// Exact half0 (strictly above 7.1898445 -> rounds up to 7.189845)
		{0.4370265029108565, 7.189845, 7.189844, false, 7.189844},
		// Exact half4 (strictly below 7.1898485 -> rounds down to 7.189848)
		{0.4370263016527607, 7.189848, 7.189848, true, 7.189849},
		// Exact half11 (strictly below 7.1898555 -> rounds down to 7.189855)
		{0.437025949451316, 7.189855, 7.189855, true, 7.189856},
		// Neighbors on both sides of 7.1898455
		{0.4370264526466383, 7.189845, 7.189845, true, 7.189846},
		{0.43702645254600934, 7.189846, 7.189845, false, 7.189845},
	} {
		s, r := makeC1()
		r.SMatrix[0].Outputs = map[string][]float64{
			"p1": {0, 0}, "p2": {0, 0}, "p3": {tc.amp, 0}, "p4": {tc.amp, 0},
		}
		r.SMatrix[0].NativeT = nil
		s.GoalsV2 = []GoalV2{{ID: "il", Metric: "modal_IL_max_db", Comparator: "lte", Threshold: tc.thr}}
		row := &r.CandidateResults[0]
		row.MetricsMap = map[string]float64{
			"modal_imbalance_max_db": 0,
			"modal_IL_max_db":        tc.wantIL,
			"IL_max_db":              tc.wantIL,
		}
		row.GoalVerdicts = map[string]bool{"il": tc.wantPass}
		row.NumericPasses = tc.wantPass
		if err := ValidateResultV2(r, s); err != nil {
			t.Fatalf("amp=%v wantIL=%v rejected: %v", tc.amp, tc.wantIL, err)
		}
		row.MetricsMap["modal_IL_max_db"] = tc.forgeIL
		row.MetricsMap["IL_max_db"] = tc.forgeIL
		row.GoalVerdicts["il"], row.NumericPasses = !tc.wantPass, !tc.wantPass
		if ValidateResultV2(r, s) == nil {
			t.Fatalf("amp=%v forged IL=%v accepted", tc.amp, tc.forgeIL)
		}
	}

	// Verify exact odd/even half-to-even rounding of big.Float.Text directly on exact dyadic ties.
	if got := bigF(0.25).Text('f', 1); got != "0.2" {
		t.Fatalf("even half tie got %s want 0.2", got)
	}
	if got := bigF(0.75).Text('f', 1); got != "0.8" {
		t.Fatalf("odd half tie got %s want 0.8", got)
	}
}

func TestLegacyEvidenceParity(t *testing.T) {
	s := validSpec()
	r := validResult(s)
	if err := reviewPhysics(&r, s, ""); err != nil {
		t.Fatal(err)
	}
	// Computed independently from 1d42c18.
	if r.Evidence.SHA256 != "6f19d39add56f6727052577b54195a072ec545db8f4af167b1b485bd68d89c77" {
		t.Fatal(r.Evidence)
	}
}
func TestUniversalPlan(t *testing.T) {
	b := Budget{MaxTrials: 3}
	for _, engine := range engines {
		s := universalSpec()
		s.Engine = engine
		if engine == "heat" {
			s.WavelengthNM = Wavelength{}
		}
		if err := ValidateSpec(s, b); err != nil {
			t.Fatal(err)
		}
		wire, err := json.Marshal(s)
		if err != nil || bytes.Contains(wire, []byte("widths_um")) || engine == "heat" && bytes.Contains(wire, []byte("wavelength_nm")) {
			t.Fatal(string(wire), err)
		}
	}
	for name, mutate := range map[string]func(*Spec){
		"grid":              func(s *Spec) { s.WavelengthNM = Wavelength{} },
		"unknown parameter": func(s *Spec) { s.Candidates[0].Values = map[string]float64{"wrong": 2} },
		"nominal":           func(s *Spec) { s.Corners[0].Offsets["width"] = 1 },
		"bounds":            func(s *Spec) { s.Candidates[0].Values["width"] = 999 },
		"trial count":       func(s *Spec) { s.MaxTrials = 3 },
		"source":            func(s *Spec) { s.ProjectSource = &ProjectSource{Mode: "uploaded_asset", AssetID: "bad"} },
		"settings":          func(s *Spec) { n := 9; s.SolverSettings = &SolverSettings{MeshAccuracy: &n} },
		"goal":              func(s *Spec) { s.GoalsV2[0].Comparator = "lt" },
	} {
		t.Run(name, func(t *testing.T) {
			s := universalSpec()
			mutate(&s)
			if ValidateSpec(s, b) == nil {
				t.Fatal("accepted invalid spec")
			}
		})
	}
}
func TestUniversalPhysics(t *testing.T) {
	s := universalSpec()
	for name, mutate := range map[string]func(*Result){
		"passivity":  func(r *Result) { r.SMatrix[0].Outputs["in"][0] = .7 },
		"split":      func(r *Result) { r.SMatrix = append(r.SMatrix, r.SMatrix[0]) },
		"goal":       func(r *Result) { r.CandidateResults[0].GoalVerdicts["index"] = false },
		"numeric":    func(r *Result) { r.CandidateResults[0].NumericPasses = false },
		"corner":     func(r *Result) { r.CandidateResults[0].CornerID = "foreign" },
		"provenance": func(r *Result) { r.Provenance = "lumerical" },
	} {
		t.Run(name, func(t *testing.T) {
			r := universalResult()
			mutate(&r)
			if ValidateResult(r, s) == nil {
				t.Fatal("accepted invalid result")
			}
		})
	}
	r := universalResult()
	r.Telemetry = &PhysicsTelemetry{Residual: ref(.1)}
	r.ModeTable = []ModeRow{{1, 2, 1.1}}
	r.ThermalSummary = &ThermalSummary{400, 300, true}
	if err := reviewPhysics(&r, s, ""); err != nil || len(r.CandidateResults[0].FailedGates) != 3 || r.PhysicsStatus != "physically_invalid" {
		t.Fatal(err, r.Evidence)
	}
	if err := reviewPhysics(&r, s, ""); err != nil {
		t.Fatal(err)
	}
	r.Summary = "tampered"
	if reviewPhysics(&r, s, "") == nil {
		t.Fatal("accepted modified result")
	}
}
func TestUniversalHTTP(t *testing.T) {
	f := newFixture(t, func(s *Spec, _ *string) { *s = universalSpec() })
	run := f.reviewedRun("", "", "demo")
	up := f.upload("temperature.mat", "fixture")
	approve := func(id, hash string) int {
		s := universalSpec()
		s.UpstreamArtifacts = []Artifact{{"temperature_map", id, hash}}
		code, _ := f.do("POST", "/api/runs/"+run.ID+"/approve", map[string]any{"spec": s}, testUserToken)
		return code
	}
	if err := f.api.Store.Update(func(st *State) error {
		a := up
		a.ID = "foreign"
		a.ProjectID = "another"
		st.Assets[a.ID] = a
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if approve("foreign", "") != 400 || approve(up.ID, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") != 400 || approve(up.ID, up.SHA256) != 200 {
		t.Fatal("upstream authorization mismatch")
	}
	wrongCap := defaultWorkerCapabilities("wrong", "demo")
	wrongCap["engines"] = []string{"heat"}
	code, _ := f.do("POST", "/api/worker/register", wrongCap, testWorkerToken)
	if code != 200 {
		t.Fatal(code)
	}
	if got, _ := f.claim("wrong", "demo"); got != nil {
		t.Fatal("incompatible claim")
	}
	f.register("w", "demo")
	code, data := f.do("POST", "/api/worker/claim", map[string]any{"worker_id": "w", "mode": "demo", "engines": []string{"fdtd"}}, testWorkerToken)
	if code != 200 || !bytes.Contains(data, []byte(`"run":null`)) {
		t.Fatal(string(data))
	}
	got, token := f.claim("w", "demo")
	if got == nil || got.ID != run.ID {
		t.Fatal("missing claim")
	}
	base := "/api/worker/runs/" + run.ID
	upload := func(name, lease string, want int) Asset {
		var buf bytes.Buffer
		m := multipart.NewWriter(&buf)
		p, err := m.CreateFormFile("file", name)
		if err != nil {
			t.Fatal(err)
		}
		io.WriteString(p, "sample")
		m.Close()
		sum := sha256.Sum256([]byte("sample"))
		req, _ := http.NewRequest("POST", f.server.URL+base+"/artifacts", &buf)
		req.Header.Set("Content-Type", m.FormDataContentType())
		req.Header.Set("Authorization", "Bearer "+testWorkerToken)
		req.Header.Set("X-Worker-Id", "w")
		req.Header.Set("X-Lease-Id", f.leaseID(lease))
		req.Header.Set("X-Lease-Token", lease)
		req.Header.Set("X-Content-SHA256", hex.EncodeToString(sum[:]))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != want {
			b, _ := io.ReadAll(resp.Body)
			t.Fatalf("upload %d %s", resp.StatusCode, b)
		}
		var a Asset
		if want == 201 {
			if err := json.NewDecoder(resp.Body).Decode(&a); err != nil {
				t.Fatal(err)
			}
		}
		return a
	}
	for id, want := range map[string]int{up.ID: 200, "foreign": 404} {
		req, _ := http.NewRequest("GET", f.server.URL+base+"/artifacts/"+id, nil)
		req.Header.Set("Authorization", "Bearer "+testWorkerToken)
		req.Header.Set("X-Worker-Id", "w")
		req.Header.Set("X-Lease-Id", f.leaseID(token))
		req.Header.Set("X-Lease-Token", token)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Fatal(resp.StatusCode)
		}
	}
	other := f.upload("other.sparam", "not-authorized-for-run")
	for id, want := range map[string]int{up.ID: 200, other.ID: 403, "foreign": 403} {
		req, _ := http.NewRequest("GET", f.server.URL+base+"/upstream/"+id, nil)
		req.Header.Set("Authorization", "Bearer "+testWorkerToken)
		req.Header.Set("X-Worker-Id", "w")
		req.Header.Set("X-Lease-Id", f.leaseID(token))
		req.Header.Set("X-Lease-Token", token)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		gotHash := resp.Header.Get("X-Content-SHA256")
		bodyBytes, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Fatalf("upstream %s: got %d want %d (%s)", id, resp.StatusCode, want, bodyBytes)
		}
		if want == 200 && (gotHash != up.SHA256 || string(bodyBytes) != "fixture") {
			t.Fatalf("upstream content/hash mismatch: %q %q", gotHash, bodyBytes)
		}
	}
	// Stale lease on /upstream must be rejected with 403.
	staleReq, _ := http.NewRequest("GET", f.server.URL+base+"/upstream/"+up.ID, nil)
	staleReq.Header.Set("Authorization", "Bearer "+testWorkerToken)
	staleReq.Header.Set("X-Worker-Id", "w")
	staleReq.Header.Set("X-Lease-Token", "stale")
	staleResp, err := http.DefaultClient.Do(staleReq)
	if err != nil {
		t.Fatal(err)
	}
	staleResp.Body.Close()
	if staleResp.StatusCode != 403 {
		t.Fatalf("stale upstream lease got %d want 403", staleResp.StatusCode)
	}
	upload("model.sparam", "stale", 403)
	upload("script.lsf", token, 400)
	a := upload("model.sparam", token, 201)
	if a.RunID != run.ID || a.ProjectID != run.ProjectID || len(a.SHA256) != 64 {
		t.Fatal(a)
	}
	r := universalResult()
	r.BackendID = "l0_analytic"
	r.FidelityTier = "L0_analytic"
	r.SolverAdapter = "mode_fde_analytic_demo"
	complete := func(want int) {
		code, data := f.do("POST", base+"/complete", f.completePayload("w", token, *got, r), testWorkerToken)
		if code != want {
			t.Fatalf("completion %d %s", code, data)
		}
	}
	r.ProducedArtifacts = []Artifact{{"temperature_map", up.ID, up.SHA256}}
	complete(400)
	r.ProducedArtifacts = []Artifact{{"sparam_compact_model", a.ID, a.SHA256}}
	complete(200)
	upload("late.json", token, 409)
	stored := f.api.Store.Snapshot().Runs[run.ID]
	if stored.Result.Evidence == nil || reviewPhysics(stored.Result, *stored.Spec, "") != nil || len(snapshotParent(stored).CandidateResults) != 1 {
		t.Fatal("persisted evidence mismatch")
	}
}

func TestUniversalSourcePolicy(t *testing.T) {
	s := universalSpec()
	s.ExecutionMode = "lumerical"
	s.SourceAssetID = "src"
	s.ProjectSource = &ProjectSource{Mode: "uploaded_asset", AssetID: "src"}
	run := Run{ProjectID: "p", ExecutionMode: "lumerical", SourceAssetID: "src"}
	st := State{Assets: map[string]Asset{"src": {ID: "src", ProjectID: "p", Kind: "lms"}}}
	if err := ValidateSpec(s, Budget{MaxTrials: 1}); err != nil {
		t.Fatal(err)
	}
	if err := validateAssets(&st, run, s); err != nil {
		t.Fatal(err)
	}
	s.Engine = "heat"
	if validateAssets(&st, run, s) == nil {
		t.Fatal("accepted incompatible source")
	}
	if ValidateSpecV2(s, Budget{MaxTrials: 1, MaxCostUnits: 99}) == nil {
		t.Fatal("ignored cost budget")
	}
	if ConfigFromEnv().MaxAssetBytes <= 0 {
		t.Fatal("missing default limit")
	}
	t.Setenv("MAX_ASSET_BYTES", "123")
	if ConfigFromEnv().MaxAssetBytes != 123 {
		t.Fatal("ignored upload limit")
	}
}
func TestUniversalStrictNumbers(t *testing.T) {
	for _, data := range []string{`{"id":"a","values":{"x":null}}`, `{"id":"a","values":{"x":2},"script":"no"}`} {
		var c Candidate
		if json.Unmarshal([]byte(data), &c) == nil {
			t.Fatal("accepted malformed candidate")
		}
	}
	var goal GoalV2
	if json.Unmarshal([]byte(`{"id":"a","metric":"x","comparator":"lte"}`), &goal) == nil {
		t.Fatal("accepted missing threshold")
	}
}
