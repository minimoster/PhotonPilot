package controlplane

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/minimoster/photonpilot/packages/contracts"
)

func basePDKConfig() *PDKConfig {
	f := func(k string) *float64 { v := pdk.Limits[k]; return &v }
	return &PDKConfig{
		MinWavelengthNM:    f("min_wavelength_nm"),
		MaxWavelengthNM:    f("max_wavelength_nm"),
		MinWidthNM:         f("min_width_nm"),
		MinGapNM:           f("min_gap_nm"),
		MinRadiusNM:        f("min_radius_nm"),
		MinFeatureNM:       f("min_feature_nm"),
		MinPPW:             f("min_ppw"),
		MinPMLUM:           f("min_pml_um"),
		MinBoundaryUM:      f("min_boundary_um"),
		MaxMeshNM:          f("max_mesh_nm"),
		MinThermalMarginUM: f("min_thermal_margin_um"),
		MaxDeltaK:          f("max_delta_k"),
	}
}

func TestPDKClassC(t *testing.T) {
	raw, err := os.ReadFile("../../../../packages/contracts/pdk-guardrails.v1.json")
	if err != nil || !bytes.Equal(raw, contracts.Guardrails) {
		t.Fatal("catalog drift", err)
	}
	raw, err = os.ReadFile("../../../../benchmarks/photonbench_mini/class_c.json")
	var cases map[string]Spec
	if err != nil || json.Unmarshal(raw, &cases) != nil || len(cases) == 0 {
		t.Fatal("missing Class C cases", err)
	}
	b := Budget{MaxTrials: 3}
	for name, s := range cases {
		before, _ := json.Marshal(s)
		err := ValidateSpec(s, b)
		after, _ := json.Marshal(s)
		if err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") || !bytes.Equal(before, after) {
			t.Errorf("%s: %v", name, err)
		}
	}
	s := universalSpec()
	ext := basePDKConfig()
	s.ProjectSource.PDK = ext
	ext.MinWidthNM = ref(450.0)
	if err := ValidateSpec(s, b); err != nil {
		t.Fatal(err)
	}
	for _, width := range []float64{550, 10} {
		ext.MinWidthNM = ref(width)
		if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
			t.Fatal(err)
		}
	}
	ext.MinWidthNM = nil
	if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatal(err)
	}
}

func TestPDKUnitConversionCustomStackAndDrifts(t *testing.T) {
	b := Budget{MaxTrials: 3}

	// H2: Same-dimension unit conversion prevents pack-bound bypasses.
	strip := universalSpec()
	strip.DevicePack = "strip_waveguide"
	strip.ProjectSource.BuilderID = "strip"
	strip.Parameters = []Parameter{{Name: "width", TargetObject: "core", Property: "x span", Unit: "um"}}
	strip.Candidates = []Candidate{{ID: "a", Values: map[string]float64{"width": 50}}}
	if err := ValidateSpec(strip, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected GUARDRAIL_REJECTED for width=50 um, got %v", err)
	}
	strip.Candidates[0].Values["width"] = 0.5
	if err := ValidateSpec(strip, b); err != nil {
		t.Fatalf("expected valid 0.5 um width, got %v", err)
	}
	strip.Parameters[0].Unit = "W"
	if err := ValidateSpec(strip, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatalf("expected SCHEMA_ERROR for width in W, got %v", err)
	}

	mmi := universalSpec()
	mmi.DevicePack = "mmi_splitter"
	mmi.ProjectSource.BuilderID = "mmi_splitter"
	mmi.Parameters = []Parameter{{Name: "mmi_length", TargetObject: "mmi", Property: "x span", Unit: "µm"}}
	mmi.Candidates = []Candidate{{ID: "a", Values: map[string]float64{"mmi_length": 999999}}}
	if err := ValidateSpec(mmi, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected GUARDRAIL_REJECTED for mmi_length=999999 µm, got %v", err)
	}

	heat := universalSpec()
	heat.Engine = "heat"
	heat.DevicePack = "thermal_phase_shifter"
	heat.ProjectSource.BuilderID = "tin_top_heater"
	heat.Parameters = []Parameter{{Name: "heater_power_mw", TargetObject: "heater", Property: "power", Unit: "W"}}
	heat.Candidates = []Candidate{{ID: "a", Values: map[string]float64{"heater_power_mw": 1000}}}
	if err := ValidateSpec(heat, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected GUARDRAIL_REJECTED for heater_power_mw=1000 W, got %v", err)
	}
	heat.Candidates[0].Values["heater_power_mw"] = 0.05
	if err := ValidateSpec(heat, b); err != nil {
		t.Fatalf("expected valid 0.05 W heater power, got %v", err)
	}
	heat.Parameters[0].Unit = "nm"
	if err := ValidateSpec(heat, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatalf("expected SCHEMA_ERROR for heater_power_mw in nm, got %v", err)
	}

	// M1: Constrained custom PDK stack takes effect when stack_id == "custom".
	custom := universalSpec()
	custom.ProjectSource.StackID = "custom"
	ext := basePDKConfig()
	ext.Stack = &CustomStack{
		StackID: "lnoi_300nm", CoreMaterial: "LiNbO3", CladMaterial: "SiO2",
		CoreThicknessNM: 300, NCore1550: 2.21, NClad1550: 1.444, DNDT: 3.3e-5, EtchNM: ref(150.0),
	}
	custom.ProjectSource.PDK = ext
	custom.GoalsV2 = []GoalV2{{ID: "idx", Metric: "neff", Comparator: "gte", Threshold: 2.0}}
	if err := ValidateSpec(custom, b); err != nil {
		t.Fatalf("expected valid custom LNOI stack, got %v", err)
	}
	custom.GoalsV2[0].Threshold = 2.5
	if err := ValidateSpec(custom, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected custom n_core=2.21 to reject neff>=2.5, got %v", err)
	}
	custom.GoalsV2[0].Threshold = 2.0
	ext.Stack.NCore1550 = 1.4
	if err := ValidateSpec(custom, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected GUARDRAIL_REJECTED when n_core <= n_clad, got %v", err)
	}
	ext.Stack.NCore1550 = 2.21
	ext.Stack.EtchNM = ref(400.0)
	if err := ValidateSpec(custom, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected GUARDRAIL_REJECTED when etch_nm > core_thickness_nm, got %v", err)
	}
	ext.Stack.EtchNM = ref(150.0)
	custom.ProjectSource.StackID = "soi_220nm"
	if err := ValidateSpec(custom, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatalf("expected SCHEMA_ERROR for custom stack with built-in stack_id, got %v", err)
	}

	// M3(a) & M3(c): Guardrail priority over bounds & native MMI loss_db metrics.
	both := universalSpec()
	both.Parameters[0].Bounds = []float64{400, 600}
	both.Candidates[0].Values[both.Parameters[0].Name] = 700
	both.GoalsV2 = []GoalV2{{ID: "idx", Metric: "neff", Comparator: "gte", Threshold: 5}}
	if err := ValidateSpec(both, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatalf("expected GUARDRAIL_REJECTED priority over bounds, got %v", err)
	}
	for _, metric := range []string{"modal_IL_max_db", "native_T_EL_max_db"} {
		loss := universalSpec()
		loss.GoalsV2 = []GoalV2{{ID: "mmi", Metric: metric, Comparator: "lte", Threshold: -0.1}}
		if err := ValidateSpec(loss, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
			t.Fatalf("expected GUARDRAIL_REJECTED for negative %s, got %v", metric, err)
		}
	}

	// Devin audit H1: solver-recognized width aliases (w, wg_width) cannot bypass guardrails.
	for _, alias := range []string{"w", "wg_width"} {
		a := universalSpec()
		a.DevicePack = "strip_waveguide"
		a.ProjectSource.BuilderID = "strip"
		a.Parameters = []Parameter{{Name: alias, TargetObject: "core", Property: "x span", Unit: "nm"}}
		a.Candidates = []Candidate{{ID: "a", Values: map[string]float64{alias: 10}}}
		if err := ValidateSpec(a, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
			t.Fatalf("expected GUARDRAIL_REJECTED for %s=10 nm, got %v", alias, err)
		}
		a.Parameters[0].Unit = "W"
		if err := ValidateSpec(a, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
			t.Fatalf("expected SCHEMA_ERROR for %s=10 W, got %v", alias, err)
		}
	}

	// Devin audit H3: L1_fast_physics deterministically rejected on sin_400nm and custom stacks.
	bL1 := Budget{MaxTrials: 3, MaxCostUnits: 30}
	for _, stackID := range []string{"sin_400nm", "custom"} {
		l1 := universalSpec()
		l1.FidelityTier = "L1_fast_physics"
		l1.MaxCostUnits = 10
		l1.ProjectSource.StackID = stackID
		if err := ValidateSpec(l1, bL1); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
			t.Fatalf("expected GUARDRAIL_REJECTED for L1_fast_physics on %s, got %v", stackID, err)
		}
	}
	l1SOI := universalSpec()
	l1SOI.FidelityTier = "L1_fast_physics"
	l1SOI.MaxCostUnits = 10
	l1SOI.ProjectSource.StackID = "soi_220nm"
	if err := ValidateSpec(l1SOI, bL1); err != nil {
		t.Fatalf("expected soi_220nm L1_fast_physics to pass, got %v", err)
	}

	// Devin audit M1: core_thickness_nm=100 omitting etch/slab passes consistently; whitespace-only core_material fails SCHEMA_ERROR.
	thin := universalSpec()
	thin.ProjectSource.StackID = "custom"
	thinExt := basePDKConfig()
	thinExt.Stack = &CustomStack{
		CoreMaterial: "SiN-thin", CladMaterial: "SiO2",
		CoreThicknessNM: 100, NCore1550: 2.0, NClad1550: 1.444, DNDT: 2.45e-5,
	}
	thin.ProjectSource.PDK = thinExt
	if err := ValidateSpec(thin, b); err != nil {
		t.Fatalf("expected thin custom stack omitting etch/slab to pass, got %v", err)
	}
	thinExt.Stack.CoreMaterial = "   "
	if err := ValidateSpec(thin, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatalf("expected SCHEMA_ERROR for whitespace-only core_material, got %v", err)
	}

	// Uploaded native MODE FDE strip_waveguide with width=0.5 um passes Go preflight.
	uploaded := universalSpec()
	uploaded.Engine = "mode_fde"
	uploaded.DevicePack = "strip_waveguide"
	uploaded.ExecutionMode = "lumerical"
	uploaded.SourceAssetID = "asset_fde_1"
	uploaded.ProjectSource = &ProjectSource{Mode: "uploaded_asset", AssetID: "asset_fde_1", StackID: "soi_220nm"}
	uploaded.Parameters = []Parameter{{Name: "width", TargetObject: "core", Property: "x span", Unit: "um"}}
	uploaded.Candidates = []Candidate{{ID: "a", Values: map[string]float64{"width": 0.5}}}
	if err := ValidateSpec(uploaded, b); err != nil {
		t.Fatalf("expected uploaded native MODE FDE strip_waveguide with width=0.5 um to pass, got %v", err)
	}
}

func TestWorkerDiagnostics(t *testing.T) {
	for _, kind := range []string{"SCHEMA_ERROR", "GUARDRAIL_REJECTED", "PHYSICS_ANOMALY", "DRC_VIOLATION"} {
		t.Run(kind, func(t *testing.T) {
			f := newFixture(t, nil)
			run := f.run("", "demo")
			f.register("one", "demo")
			_, lease := f.claim("one", "demo")
			d := diagnostic(kind, "review")
			d.Layer = "worker"
			if kind == "DRC_VIOLATION" {
				if d.valid() {
					t.Fatal("missing rules")
				}
				d.Violations = []Violation{{"spacing", 1, "overlap"}}
			}
			path := "/api/worker/runs/" + run.ID + "/fail"
			payload := map[string]any{"worker_id": "one", "lease_id": f.leaseID(lease), "lease_token": lease, "error": "original", "diagnostic": d}
			code, body := f.do("POST", path, payload, testWorkerToken)
			var got Run
			if code != 200 || json.Unmarshal(body, &got) != nil || got.Error != "original" || got.Diagnostic == nil || got.Diagnostic.Code != kind {
				t.Fatalf("%d %s", code, body)
			}
			events, _, _ := f.api.Store.eventsAfter(run.ID, 0)
			data, _ := json.Marshal(events[len(events)-1].Data)
			if !bytes.Contains(data, []byte(kind)) {
				t.Fatal(string(data))
			}
			d.Attempt = 3
			if d.valid() {
				t.Fatal("terminal action required")
			}
			d.Action = "human_review"
			d.Retryable = false
			if !d.valid() {
				t.Fatal("missing approval")
			}
		})
	}
}

func TestBackendContract(t *testing.T) {
	s, r := universalSpec(), universalResult()
	b := Budget{MaxTrials: 1, MaxCostUnits: 100}
	for _, engine := range engines {
		for tier, id := range map[string]BackendID{"L0_analytic": "l0_analytic", "L1_fast_physics": "l1_scipy_fdms", "L2_high_fidelity_lumerical": "l2_lumerical_native"} {
			v := s
			v.Engine, v.FidelityTier = engine, tier
			if tier == "L2_high_fidelity_lumerical" {
				v.ExecutionMode = "lumerical"
			}
			if engine == "heat" && tier == "L1_fast_physics" {
				id = "l1_scipy_fvm"
			}
			if got, err := resolveBackend(v); err != nil || got != id {
				t.Fatal(engine, tier, got, err)
			}
		}
	}
	for _, raw := range []string{"null", "\"\"", "\"BAD\"", "0"} {
		var v Spec
		if json.Unmarshal([]byte(`{"solver_backend":`+raw+"}"), &v) == nil {
			t.Fatal(raw)
		}
	}
	s.FidelityTier, s.MaxCostUnits = "L1_fast_physics", 10
	for _, id := range []BackendID{"l1_femwell", "l1_scipy_fvm", "l2_lumerical_native", "unknown", "l0_analytic"} {
		s.SolverBackend = id
		if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
			t.Fatal(id, err)
		}
	}
	s.SolverBackend = "l1_scipy_fdms"
	if err := ValidateSpec(s, b); err != nil {
		t.Fatal(err)
	}
	r.Provenance, r.ValidationStatus, r.FidelityTier = "open-numerical", "needs_review", s.FidelityTier
	if ValidateResultV2(r, s) == nil {
		t.Fatal("missing backend")
	}
	r.BackendID = "l0_analytic"
	if ValidateResultV2(r, s) == nil {
		t.Fatal("wrong backend")
	}
	r.BackendID = s.SolverBackend
	if err := ValidateResultV2(r, s); err != nil {
		t.Fatal(err)
	}
}

func TestDispatchSchemaAndBudget(t *testing.T) {
	b := Budget{MaxTrials: 1, MaxCostUnits: 100}
	for _, field := range []string{"engine", "execution_mode", "fidelity_tier", "stack_id", "solver_backend"} {
		for _, value := range []any{nil, "", "BAD", "l0_analytic\n"} {
			encoded, _ := json.Marshal(universalSpec())
			var payload map[string]any
			if err := json.Unmarshal(encoded, &payload); err != nil {
				t.Fatal(err)
			}
			if field == "stack_id" {
				payload["project_source"].(map[string]any)[field] = value
			} else {
				payload[field] = value
			}
			raw, _ := json.Marshal(payload)
			var decoded Spec
			err := json.Unmarshal(raw, &decoded)
			if err == nil {
				err = ValidateSpecV2(decoded, b)
			}
			if err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
				t.Fatalf("%s=%q: %v", field, value, err)
			}
		}
	}
	s := universalSpec()
	s.ProjectSource.StackID = ""
	raw, _ := json.Marshal(s)
	var implicit Spec
	if err := json.Unmarshal(raw, &implicit); err != nil {
		t.Fatal(err)
	}
	if err := ValidateSpecV2(implicit, b); err != nil {
		t.Fatal(err)
	}
	s.SolverBackend, s.FidelityTier = "l1_scipy_fdms", "L1_fast_physics"
	if err := ValidateSpecV2(s, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatal(err)
	}
	s.MaxCostUnits = 9
	if err := ValidateSpecV2(s, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
		t.Fatal(err)
	}
	s.MaxCostUnits = 10
	if err := ValidateSpecV2(s, b); err != nil {
		t.Fatal(err)
	}
}

func TestSaxFrozenAndThermalPitch(t *testing.T) {
	s := Spec{Engine: "interconnect", ExecutionMode: "demo", FidelityTier: "L1_fast_physics", SolverBackend: "l1_sax_jax", DevicePack: "interconnect_circuit", ProjectSource: &ProjectSource{Mode: "parameterized_builder", StackID: "soi_220nm", BuilderID: "thermo_optic_mzi_switch"}}
	if id, err := resolveBackend(s); err != nil || id != s.SolverBackend {
		t.Fatal(id, err)
	}
	f := FrozenCapabilities{Engine: s.Engine, ExecutionMode: s.ExecutionMode, BackendID: s.SolverBackend, FidelityTier: s.FidelityTier, StackID: s.ProjectSource.StackID, DevicePack: s.DevicePack}
	if !validSolverAdapterForFrozen("2.0", f, Result{SolverAdapter: "interconnect_sax_jax"}) || validSolverAdapterForFrozen("2.0", f, Result{SolverAdapter: "interconnect_l1_network"}) {
		t.Fatal("wrong adapter binding")
	}
	s.ProjectSource.BuilderID = "wdm_ring_bank"
	if _, err := resolveBackend(s); err == nil {
		t.Fatal("accepted non-MZI")
	}
	s.ProjectSource.BuilderID = "thermo_optic_mzi_switch"
	s.ProjectSource.StackID = "sin_400nm"
	if _, err := resolveBackend(s); err == nil {
		t.Fatal("accepted SiN")
	}
	var result Result
	dec := json.NewDecoder(strings.NewReader(`{"thermal_estimates":[{"pitch_um":42}]}`))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&result); err != nil || result.ThermalEstimates[0].Pitch != 42 {
		t.Fatal(err)
	}
}
