package controlplane

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/minimoster/photonpilot/packages/contracts"
)

type catalog struct {
	Thermal map[string]float64
	Limits  map[string]float64
	Mesh    [2]int `json:"mesh_accuracy"`
	Stacks  map[string]*struct {
		Core float64 `json:"n_core_1550"`
		Clad float64 `json:"n_clad_1550"`
	}
	Geometry map[string][]string
	Packs    map[string]map[string]struct {
		Unit     string
		Min, Max float64
	}
	Ratios []string `json:"passive_ratios"`
	Loss   []string `json:"loss_db"`
}

var pdk = func() catalog {
	var data catalog
	if err := json.Unmarshal(contracts.Guardrails, &data); err != nil {
		panic(err)
	}
	return data
}()

func rejectPDK(rule string) error { return fmt.Errorf("GUARDRAIL_REJECTED: %s", rule) }

func validateGuardrails(s Spec) error {
	l := pdk.Limits
	if ext := s.ProjectSource.PDK; ext != nil {
		if len(ext) != len(l) {
			return fmt.Errorf("SCHEMA_ERROR: incomplete PDK")
		}
		for k := range l {
			x := ext[k]
			if !finite(x) || x <= 0 {
				return fmt.Errorf("SCHEMA_ERROR: invalid PDK field")
			}
		}
		for k, b := range l {
			x := ext[k]
			if strings.HasPrefix(k, "max_") && x > b || strings.HasPrefix(k, "min_") && x < b {
				return rejectPDK("PDK relaxation")
			}
		}
		l = ext
	}
	stack := pdk.Stacks[s.ProjectSource.StackID]
	if stack == nil {
		stack = pdk.Stacks["soi_220nm"]
	}
	n := stack.Core
	w := s.WavelengthNM
	if l["min_wavelength_nm"] > l["max_wavelength_nm"] || w.Points > 0 && (w.Start < l["min_wavelength_nm"] || w.Stop > l["max_wavelength_nm"]) {
		return rejectPDK("dispersion")
	}
	if k := s.SolverSettings; k != nil {
		if k.MeshAccuracy != nil && (*k.MeshAccuracy < pdk.Mesh[0] || *k.MeshAccuracy > pdk.Mesh[1]) {
			return rejectPDK("mesh_accuracy")
		}
		ppw := l["min_ppw"]
		if k.PPW != nil {
			ppw = *k.PPW
		}
		if !finite(ppw) || ppw < l["min_ppw"] || k.MeshNM != nil && (!finite(*k.MeshNM) || *k.MeshNM <= 0 || *k.MeshNM > l["max_mesh_nm"] || w.Points > 0 && *k.MeshNM*n*ppw > w.Start) {
			return rejectPDK("mesh resolution")
		}
		if k.PML != nil && *k.PML < l["min_pml_um"] || k.Boundary != nil && *k.Boundary < l["min_boundary_um"] {
			return rejectPDK("boundary")
		}
		if k.Thermal != nil && *k.Thermal < l["min_thermal_margin_um"] || k.DeltaK != nil && !within(*k.DeltaK, 0, l["max_delta_k"]) {
			return rejectPDK("thermal safety")
		}
	}
	for _, p := range s.Parameters {
		rule, known := pdk.Packs[s.DevicePack][p.Name]
		minimum := 0.0
		for key, names := range pdk.Geometry {
			if slices.Contains(names, p.Name) {
				minimum = max(l[key], l["min_feature_nm"])
			}
		}
		scale := map[string]float64{"nm": 1, "um": 1000, "µm": 1000, "m": 1e9}[p.Unit]
		if minimum > 0 && scale == 0 {
			return fmt.Errorf("SCHEMA_ERROR: geometry unit")
		}
		for _, row := range s.Candidates {
			for _, corner := range s.Corners {
				x := row.Values[p.Name] + corner.Offsets[p.Name]
				if minimum > 0 && x*scale < minimum || known && p.Unit == rule.Unit && !within(x, rule.Min, rule.Max) {
					return rejectPDK("device geometry or bounds")
				}
			}
		}
	}
	for _, g := range s.GoalsV2 {
		m, x, lower := strings.ToLower(g.Metric), g.Threshold, g.Comparator == "gte"
		if slices.Contains(pdk.Ratios, m) && (lower && x > 1 || !lower && x < 0) || slices.Contains(pdk.Loss, m) && !lower && x < 0 {
			return rejectPDK("passivity")
		}
		if (m == "neff" || m == "n_eff") && (lower && x > n || !lower && x < stack.Clad) {
			return rejectPDK("guided index")
		}
	}
	return nil
}

type Violation struct {
	Rule    string `json:"rule"`
	Count   int    `json:"count"`
	Summary string `json:"summary"`
}
type Diagnostic struct {
	Code       string      `json:"code"`
	Layer      string      `json:"layer"`
	Message    string      `json:"message"`
	Attempt    int         `json:"attempt"`
	KMax       int         `json:"k_max"`
	Retryable  bool        `json:"retryable"`
	Action     string      `json:"recommended_action"`
	Violations []Violation `json:"violations"`
}

func diagnostic(code, message string) *Diagnostic {
	action := map[string]string{"SCHEMA_ERROR": "correct_schema", "GUARDRAIL_REJECTED": "reject_and_replan", "PHYSICS_ANOMALY": "review_physics", "DRC_VIOLATION": "review_layout"}[code]
	return &Diagnostic{code, "control_plane", message, 1, 3, action == "correct_schema" || action == "review_physics", action, []Violation{}}
}

func (d *Diagnostic) valid() bool {
	if d == nil {
		return true
	}
	want := diagnostic(d.Code, "")
	if want.Action == "" || d.KMax != 3 || d.Attempt < 1 || d.Attempt > 3 || (d.Layer != "worker" && d.Layer != "harness") || len(d.Message) == 0 || len([]rune(d.Message)) > 300 || d.Violations == nil || len(d.Violations) > 32 || d.Code == "DRC_VIOLATION" && len(d.Violations) == 0 {
		return false
	}
	for _, v := range d.Violations {
		if v.Rule == "" || v.Count < 1 || v.Summary == "" || len([]rune(v.Rule)) > 300 || len([]rune(v.Summary)) > 300 {
			return false
		}
	}
	if d.Attempt == 3 {
		return !d.Retryable && d.Action == "human_review"
	}
	return d.Action == want.Action && d.Retryable == want.Retryable
}
func diagnosticData(d *Diagnostic) any {
	if d == nil {
		return nil
	}
	return map[string]any{"diagnostic": d}
}
