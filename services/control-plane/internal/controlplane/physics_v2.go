package controlplane

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"reflect"
	"slices"
	"strings"
)

func validMetrics(m map[string]float64) bool {
	if len(m) > 128 {
		return false
	}
	for k, x := range m {
		if !validText(k) || !finite(x) {
			return false
		}
	}
	return true
}

// The worker stores one selected complex amplitude per logical port. Source
// and mode identities are checked before these columns enter the trial.
func validateMMIModal(samples []SMatrixSample, metrics map[string]float64, goals []GoalV2) error {
	type scope struct {
		output string
		band   []float64
	}
	scopes := map[string]scope{
		"modal_imbalance_max_db": {output: "p3"},
		"modal_IL_max_db":        {output: "p3"},
		"IL_max_db":              {output: "p3"},
	}
	for _, goal := range goals {
		if len(goal.BandNM) != 0 && len(goal.BandNM) != 2 {
			return fmt.Errorf("invalid MMI band")
		}
		if goal.PortOut != "" {
			if _, ok := samples[0].Outputs[goal.PortOut]; !ok {
				return fmt.Errorf("unknown MMI output")
			}
		}
		if len(goal.BandNM) == 2 {
			matched := false
			for _, sample := range samples {
				if sample.WavelengthNM >= goal.BandNM[0]-1e-9 && sample.WavelengthNM <= goal.BandNM[1]+1e-9 {
					matched = true
					break
				}
			}
			if !matched {
				return fmt.Errorf("empty MMI band")
			}
		}
		scoped := len(goal.BandNM) > 0 || goal.PortIn != "" || goal.PortOut != ""
		switch goal.Metric {
		case "modal_imbalance_max_db", "modal_IL_max_db", "IL_max_db", "il_db", "il_max_db":
			if scoped {
				out := goal.PortOut
				if out == "" {
					out = "p3"
				}
				scopes[goal.Metric] = scope{output: out, band: goal.BandNM}
			} else if goal.Metric == "il_db" || goal.Metric == "il_max_db" {
				if _, exists := scopes[goal.Metric]; !exists {
					scopes[goal.Metric] = scopes["IL_max_db"]
				}
			}
		}
	}
	for _, key := range []string{"modal_imbalance_max_db", "modal_IL_max_db", "IL_max_db", "il_db", "il_max_db"} {
		reported, present := metrics[key]
		sc, tracked := scopes[key]
		if !present && !tracked {
			continue
		}
		if !tracked {
			sc = scope{output: "p3"}
		}
		peak := math.Inf(-1)
		for _, sample := range samples {
			if len(sc.band) == 2 && (sample.WavelengthNM < sc.band[0]-1e-9 || sample.WavelengthNM > sc.band[1]+1e-9) {
				continue
			}
			power := func(port string) float64 {
				z := sample.Outputs[port]
				return math.Max(1e-12, z[0]*z[0]+z[1]*z[1])
			}
			var value float64
			if key == "modal_imbalance_max_db" {
				value = math.Abs(10 * math.Log10(power("p3")/power("p4")))
			} else {
				value = -10 * math.Log10(power(sc.output))
			}
			peak = math.Max(peak, value)
		}
		if !present || !finite(peak) || math.Abs(peak-reported) > 5.00001e-7 {
			return fmt.Errorf("inconsistent modal S metric %s", key)
		}
	}
	return nil
}

func ValidateResultV2(r Result, s Spec) error {
	if s.Version != "2.0" || r.SchemaVersion != "2.0" || len(r.CandidateResults) != s.MaxTrials || strings.TrimSpace(r.Summary) == "" || len(r.Summary) > 12000 || r.Metrics != nil || r.Spectra != nil || r.ModeData != nil || r.ThermalEstimates != nil || r.Native != nil || r.Heldout != nil || r.TE1Leakage != nil || r.Extrapolated {
		return fmt.Errorf("invalid universal result envelope")
	}
	tier := effectiveTier(s)
	provenance, status := "analytic-demo", "demo_only"
	if s.ExecutionMode == "lumerical" {
		provenance, status = "lumerical", "needs_review"
	} else if tier == "L1_fast_physics" {
		provenance, status = "open-numerical", "needs_review"
	}
	if r.Provenance != provenance || r.ValidationStatus != status || r.FidelityTier != "" && r.FidelityTier != tier || r.EstimatedUnitCost != 0 && r.EstimatedUnitCost != tierCost(tier) {
		return fmt.Errorf("invalid result provenance or cost")
	}
	type trial struct{ candidate, corner string }
	seen := map[trial]bool{}
	for _, c := range s.Candidates {
		for _, k := range s.Corners {
			seen[trial{c.ID, k.ID}] = false
		}
	}
	for _, row := range r.CandidateResults {
		key := trial{row.CandidateID, row.CornerID}
		if done, ok := seen[key]; !ok || done || !validMetrics(row.MetricsMap) || !validMetrics(row.LossBreakdown) || len(row.GoalVerdicts) != len(s.GoalsV2) {
			return fmt.Errorf("invalid or duplicate trial")
		}
		seen[key] = true
		passes := true
		for _, g := range s.GoalsV2 {
			v, ok := row.MetricsMap[g.Metric]
			got, reported := row.GoalVerdicts[g.ID]
			want := g.Comparator == "lte" && v <= g.Threshold || g.Comparator == "gte" && v >= g.Threshold
			if !ok || !reported || got != want {
				return fmt.Errorf("goal_verdict_consistency: %s", g.ID)
			}
			passes = passes && want
		}
		if passes != row.NumericPasses {
			return fmt.Errorf("goal_verdict_consistency: numeric_passes mismatch")
		}
	}
	if len(seen) != len(r.CandidateResults) {
		return fmt.Errorf("incomplete trial set")
	}
	type column struct {
		trial
		wave  float64
		input string
	}
	nativeMMI := s.ExecutionMode == "lumerical" && s.Engine == "fdtd" && s.DevicePack == "mmi_splitter" && s.ProjectSource != nil && s.ProjectSource.BuilderID == "mmi_2x2"
	modes := map[string]int{"p1": 1, "p2": 1, "p3": 1, "p4": 1}
	source := "p1"
	if nativeMMI {
		if len(s.PortMappings) > 0 && len(s.PortMappings) != len(modes) {
			return fmt.Errorf("incomplete MMI mappings")
		}
		mapped := map[string]bool{}
		for _, pm := range s.PortMappings {
			if mapped[pm.PortID] || modes[pm.PortID] == 0 || pm.ModeIndex < 1 {
				return fmt.Errorf("invalid MMI mapping")
			}
			mapped[pm.PortID] = true
			modes[pm.PortID] = pm.ModeIndex
		}
		for _, goal := range s.GoalsV2 {
			if goal.PortIn != "" {
				source = goal.PortIn
			}
		}
		for _, goal := range s.GoalsV2 {
			if (source != "p1" && source != "p2") || (goal.PortIn != "" && goal.PortIn != source) {
				return fmt.Errorf("invalid MMI source")
			}
		}
	}
	spectra := map[trial][]SMatrixSample{}
	columns := map[column]bool{}
	for _, sample := range r.SMatrix {
		key := column{trial{sample.CandidateID, sample.CornerID}, sample.WavelengthNM, sample.PortIn}
		if columns[key] || !seen[key.trial] || !within(key.wave, s.WavelengthNM.Start, s.WavelengthNM.Stop) || key.wave <= 0 || !validText(key.input) || len(sample.Outputs) == 0 {
			return fmt.Errorf("invalid or split S column")
		}
		columns[key] = true
		if nativeMMI {
			if previous := spectra[key.trial]; len(previous) > 0 && (previous[0].NativeT == nil) != (sample.NativeT == nil) {
				return fmt.Errorf("partial native MMI power")
			}
			if sample.PortIn != source || !maps.Equal(sample.ModeIndices, modes) || len(sample.Outputs) != 4 {
				return fmt.Errorf("invalid MMI mode or source")
			}
			for p := range modes {
				if _, ok := sample.Outputs[p]; !ok {
					return fmt.Errorf("missing MMI port")
				}
			}
			spectra[key.trial] = append(spectra[key.trial], sample)
		}
		for port, z := range sample.Outputs {
			if !validText(port) || len(z) != 2 || !finite(z[0]) || !finite(z[1]) {
				return fmt.Errorf("invalid complex amplitude")
			}
		}
	}
	if nativeMMI {
		for _, row := range r.CandidateResults {
			samples := spectra[trial{row.CandidateID, row.CornerID}]
			if len(samples) == 0 || len(samples) != s.WavelengthNM.Points {
				return fmt.Errorf("missing MMI spectrum")
			}
			if err := validateMMIModal(samples, row.MetricsMap, s.GoalsV2); err != nil {
				return err
			}
			for _, metric := range []string{"imbalance_max_db", "native_T_IM_max_db", "native_T_EL_max_db"} {
				value, ok := row.MetricsMap[metric]
				if !ok && samples[0].NativeT == nil {
					continue
				}
				var band []float64
				for _, goal := range s.GoalsV2 {
					if goal.Metric == metric && (len(goal.BandNM) > 0 || goal.PortIn != "" || goal.PortOut != "") {
						band = goal.BandNM
					}
				}
				peak := math.Inf(-1)
				for _, sample := range samples {
					a, b := sample.NativeT["p3"], sample.NativeT["p4"]
					if !ok || len(sample.NativeT) != 2 || !finite(a) || !finite(b) || a <= 0 || b <= 0 {
						return fmt.Errorf("missing native MMI power")
					}
					if len(band) == 2 && !within(sample.WavelengthNM, band[0], band[1]) {
						continue
					}
					v := math.Abs(10 * math.Log10(a/b))
					if metric == "native_T_EL_max_db" {
						v = -10 * math.Log10(a+b)
					}
					peak = math.Max(peak, v)
				}
				if math.Abs(peak-value) > 5.00001e-7 {
					return fmt.Errorf("inconsistent native MMI power")
				}
			}
		}
	}
	if peakPower(r.SMatrix) > 1.002 {
		return fmt.Errorf("passive_energy_passivity: column power exceeds 1.002")
	}
	for _, a := range r.ProducedArtifacts {
		if !validArtifact(a) || a.SHA256 == "" {
			return fmt.Errorf("invalid produced artifact")
		}
	}
	if r.CircuitSummary != nil && !validMetrics(r.CircuitSummary.MetricsMap) {
		return fmt.Errorf("invalid circuit summary")
	}
	return nil
}

// Stable summation order keeps evidence hashes reproducible across restarts.
func peakPower(samples []SMatrixSample) float64 {
	peak := 0.
	for _, sample := range samples {
		power := 0.
		for _, port := range slices.Sorted(maps.Keys(sample.Outputs)) {
			z := sample.Outputs[port]
			power += z[0]*z[0] + z[1]*z[1]
		}
		peak = max(peak, power)
	}
	return peak
}

func reviewPhysicsV2(r *Result, s Spec, sourceSHA string) error {
	if err := ValidateResultV2(*r, s); err != nil {
		return err
	}
	supplied := r.Evidence
	var gates []PhysicsGate
	var ids []string
	failed := []string{}
	add := func(id, status string, value, limit *float64, message string) {
		ids = append(ids, id)
		gates = append(gates, PhysicsGate{id, status, value, limit, message})
		if status == "fail" {
			failed = append(failed, id)
		}
	}
	convergence := "needs_review"
	var residual *float64
	if t := r.Telemetry; t != nil {
		residual = t.Residual
		if t.Status == "diverged" || t.Status == "failed" || t.Diverged != nil && *t.Diverged || residual != nil && !within(*residual, 0, 1e-3) {
			convergence = "fail"
		} else if t.Status == "converged" && t.Diverged != nil && residual != nil {
			convergence = "pass"
		}
	}
	add("solver_convergence", convergence, residual, ref(1e-3), "Normalized solver residual and divergence flag")
	if len(r.SMatrix) > 0 {
		add("passive_energy_passivity", "pass", ref(peakPower(r.SMatrix)), ref(1.002), "Maximum supplied power-normalized input column")
	} else {
		add("passive_energy_passivity", "skipped", nil, nil, "No S columns supplied")
	}
	mode := "needs_review"
	if len(r.ModeTable) > 0 {
		mode = "pass"
		for _, m := range r.ModeTable {
			if m.ModeIndex < 1 || !finite(m.Neff) || m.Neff <= 0 || !within(m.Overlap, 0, 1) {
				mode = "fail"
			}
		}
	}
	add("mode_or_boundary_integrity", mode, nil, nil, "Positive effective index and normalized overlap")
	thermal := "skipped"
	if s.Engine == "heat" {
		thermal = "needs_review"
	}
	if t := r.ThermalSummary; t != nil {
		thermal = "needs_review"
		if !t.DomainOK || !finite(t.MinK) || !finite(t.MaxK) || t.MinK <= 0 || t.MaxK < t.MinK || t.MaxK > 750 {
			thermal = "fail"
		}
	}
	add("thermal_safety_and_domain", thermal, nil, nil, "Kelvin extrema and domain integrity. Material limits require review.")
	add("goal_verdict_consistency", "pass", nil, nil, "All trial comparisons recomputed")
	verdict, status := "inconclusive", "needs_review"
	if len(failed) > 0 {
		verdict, status = "rejected", "physically_invalid"
	}
	if supplied != nil && r.PhysicsStatus != status {
		return fmt.Errorf("physics status mismatch")
	}
	r.PhysicsStatus = status
	for i := range r.CandidateResults {
		row := &r.CandidateResults[i]
		if supplied != nil && (row.PhysicsOK || !reflect.DeepEqual(row.FailedGates, failed)) {
			return fmt.Errorf("trial physics mismatch")
		}
		row.PhysicsOK = false
		row.FailedGates = failed
	}
	r.Evidence = nil
	payload, err := json.Marshal(struct {
		Spec      Spec    `json:"spec"`
		SourceSHA string  `json:"source_sha256,omitempty"`
		Result    *Result `json:"result"`
	}{s, sourceSHA, r})
	if err != nil {
		return err
	}
	r.Evidence = &PhysicsEvidence{"universal-gates-v2", []PhysicsClaim{{"universal_numeric_screen", ids}}, gates, fmt.Sprintf("%x", sha256.Sum256(payload)), verdict}
	if supplied != nil && !reflect.DeepEqual(supplied, r.Evidence) {
		return fmt.Errorf("evidence bundle or SHA-256 mismatch")
	}
	return nil
}
