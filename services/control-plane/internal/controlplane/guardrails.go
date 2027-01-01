package controlplane

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/minimoster/photonpilot/packages/contracts"
)

type backendCapability struct {
	DevicePack       string   `json:"device_pack"`
	BuilderID        string   `json:"builder_id"`
	UploadedOnly     []string `json:"uploaded_only_stacks"`
	Tier, Provenance string
	Engines, Stacks  []string
	Enabled, Default bool
	Status           string `json:"validation_status"`
}

type catalog struct {
	Backends   map[BackendID]backendCapability `json:"solver_backends"`
	Thermal    map[string]float64
	Limits     map[string]float64
	Dispersion struct {
		Temperature float64       `json:"temperature_k"`
		Si          [5][6]float64 `json:"frey_2006_si"`
		Silica      [3][2]float64 `json:"malitson_1965_sio2"`
	} `json:"dispersion"`
	Mesh   [2]int `json:"mesh_accuracy"`
	Stacks map[string]*struct {
		Core        float64 `json:"n_core_1550"`
		Clad        float64 `json:"n_clad_1550"`
		DNDLambdaUM float64 `json:"dn_dlambda_um"`
	}
	ParamAliases map[string]string            `json:"param_aliases"`
	PackAliases  map[string]map[string]string `json:"pack_param_aliases"`
	Geometry     map[string][]string
	Packs        map[string]map[string]struct {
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

type unitDim struct {
	kind   string
	factor float64
}

var unitDims = map[string]unitDim{
	"nm":       {"length", 1},
	"um":       {"length", 1000},
	"µm":       {"length", 1000},
	"μm":       {"length", 1000},
	"m":        {"length", 1e9},
	"mW":       {"power", 1},
	"W":        {"power", 1000},
	"deg":      {"angle", 1},
	"rad":      {"angle", 180 / math.Pi},
	"1":        {"dimless", 1},
	"unitless": {"dimless", 1},
	"K":        {"temp", 1},
}

func convertUnit(value float64, fromUnit, toUnit string) (float64, bool) {
	if fromUnit == toUnit {
		return value, true
	}
	src, ok1 := unitDims[fromUnit]
	dst, ok2 := unitDims[toUnit]
	if !ok1 || !ok2 || src.kind != dst.kind {
		return 0, false
	}
	return value * (src.factor / dst.factor), true
}

func canonicalParam(devicePack, name string) string {
	pack := pdk.Packs[devicePack]
	if pack != nil {
		if _, ok := pack[name]; ok {
			return name
		}
	}
	mapped := name
	if alias, ok := pdk.ParamAliases[name]; ok {
		mapped = alias
	}
	if pack != nil {
		if _, ok := pack[mapped]; ok {
			return mapped
		}
	}
	if pa := pdk.PackAliases[devicePack]; pa != nil {
		if alias, ok := pa[mapped]; ok {
			return alias
		}
	}
	return mapped
}

func (c *PDKConfig) limitsMap() (map[string]float64, error) {
	fields := map[string]*float64{
		"min_wavelength_nm":     c.MinWavelengthNM,
		"max_wavelength_nm":     c.MaxWavelengthNM,
		"min_width_nm":          c.MinWidthNM,
		"min_gap_nm":            c.MinGapNM,
		"min_radius_nm":         c.MinRadiusNM,
		"min_feature_nm":        c.MinFeatureNM,
		"min_ppw":               c.MinPPW,
		"min_pml_um":            c.MinPMLUM,
		"min_boundary_um":       c.MinBoundaryUM,
		"max_mesh_nm":           c.MaxMeshNM,
		"min_thermal_margin_um": c.MinThermalMarginUM,
		"max_delta_k":           c.MaxDeltaK,
	}
	out := make(map[string]float64, len(fields))
	for k, ptr := range fields {
		if ptr == nil {
			return nil, fmt.Errorf("SCHEMA_ERROR: incomplete PDK")
		}
		if !finite(*ptr) || *ptr <= 0 {
			return nil, fmt.Errorf("SCHEMA_ERROR: invalid PDK field")
		}
		out[k] = *ptr
	}
	return out, nil
}

func validateCustomStack(baseDNDLambda float64, cs *CustomStack) error {
	if !validText(cs.CoreMaterial) || !validText(cs.CladMaterial) ||
		(cs.StackID != "" && !validText(cs.StackID)) || (cs.UpperMaterial != "" && !validText(cs.UpperMaterial)) {
		return fmt.Errorf("SCHEMA_ERROR: invalid custom stack text")
	}
	if !finite(cs.CoreThicknessNM) || cs.CoreThicknessNM <= 0 ||
		!finite(cs.NCore1550) || cs.NCore1550 <= 1 ||
		!finite(cs.NClad1550) || cs.NClad1550 <= 1 ||
		!finite(cs.DNDT) {
		return fmt.Errorf("SCHEMA_ERROR: invalid custom stack numbers")
	}
	if cs.SlabThicknessNM != nil && (!finite(*cs.SlabThicknessNM) || *cs.SlabThicknessNM < 0) ||
		cs.BoxThicknessNM != nil && (!finite(*cs.BoxThicknessNM) || *cs.BoxThicknessNM <= 0) ||
		cs.CladThicknessNM != nil && (!finite(*cs.CladThicknessNM) || *cs.CladThicknessNM <= 0) ||
		cs.DNDLambdaUM != nil && !finite(*cs.DNDLambdaUM) ||
		cs.BaseLossDBCM != nil && (!finite(*cs.BaseLossDBCM) || *cs.BaseLossDBCM < 0) ||
		cs.NominalWidthNM != nil && (!finite(*cs.NominalWidthNM) || *cs.NominalWidthNM <= 0) ||
		cs.NGCore1550 != nil && (!finite(*cs.NGCore1550) || *cs.NGCore1550 <= 1) ||
		cs.EtchNM != nil && (!finite(*cs.EtchNM) || *cs.EtchNM < 0) {
		return fmt.Errorf("SCHEMA_ERROR: invalid custom stack optional field")
	}
	h := cs.CoreThicknessNM
	var etch, slab float64
	switch {
	case cs.EtchNM == nil && cs.SlabThicknessNM == nil:
		slab, etch = 0, h
	case cs.EtchNM != nil && cs.SlabThicknessNM == nil:
		etch = *cs.EtchNM
		slab = h - etch
	case cs.EtchNM == nil && cs.SlabThicknessNM != nil:
		slab = *cs.SlabThicknessNM
		etch = h - slab
	default:
		etch = *cs.EtchNM
		slab = *cs.SlabThicknessNM
	}
	dnDLambda := baseDNDLambda
	if cs.DNDLambdaUM != nil {
		dnDLambda = *cs.DNDLambdaUM
	}
	ngCore := cs.NCore1550 - 1.55*dnDLambda
	if cs.NGCore1550 != nil {
		ngCore = *cs.NGCore1550
	}
	if cs.NCore1550 <= cs.NClad1550 {
		return rejectPDK("stack index contrast")
	}
	if etch < 0 || etch > h {
		return rejectPDK("stack etch depth")
	}
	if slab < 0 || slab >= h {
		return rejectPDK("stack slab thickness")
	}
	if etch+slab > h+1e-9 {
		return rejectPDK("stack thickness")
	}
	if ngCore <= 1 || ngCore < cs.NClad1550 {
		return rejectPDK("stack group index")
	}
	return nil
}

func rejectPDK(rule string) error { return fmt.Errorf("GUARDRAIL_REJECTED: %s", rule) }

func resolveBackend(s Spec) (BackendID, error) {
	if s.SolverBackend != "" && !backendPattern.MatchString(string(s.SolverBackend)) {
		return "", fmt.Errorf("SCHEMA_ERROR: invalid solver_backend")
	}
	stack := "soi_220nm"
	if s.ProjectSource != nil && s.ProjectSource.StackID != "" {
		stack = s.ProjectSource.StackID
	}
	if !member(s.Engine, engines...) || !member(s.ExecutionMode, "demo", "lumerical") ||
		(s.FidelityTier != "" && tierCost(s.FidelityTier) == 0) ||
		!member(stack, "soi_220nm", "sin_400nm", "custom") {
		return "", fmt.Errorf("SCHEMA_ERROR: invalid engine, execution_mode, fidelity_tier or stack_id")
	}
	tier := effectiveTier(s)
	var found BackendID
	for id, cap := range pdk.Backends {
		if (cap.DevicePack != "" && (s.DevicePack != cap.DevicePack || s.ProjectSource == nil ||
			s.ProjectSource.BuilderID != cap.BuilderID || s.ProjectSource.Mode != "parameterized_builder" || s.ProjectSource.StackID == "")) ||
			(slices.Contains(cap.UploadedOnly, stack) && (s.ProjectSource == nil || s.ProjectSource.Mode != "uploaded_asset")) ||
			!cap.Enabled || cap.Tier != tier || !slices.Contains(cap.Engines, s.Engine) || !slices.Contains(cap.Stacks, stack) ||
			(s.SolverBackend == "" && !cap.Default) || (s.SolverBackend != "" && s.SolverBackend != id) {
			continue
		}
		if found != "" {
			return "", rejectPDK("ambiguous default solver_backend")
		}
		found = id
	}
	if found == "" || (tier == "L2_high_fidelity_lumerical") != (s.ExecutionMode == "lumerical") {
		return "", rejectPDK("unsupported solver_backend, engine, tier, mode or stack")
	}
	return found, nil
}

func validateGuardrails(s Spec) error {
	l := pdk.Limits
	stackID := s.ProjectSource.StackID
	if stackID == "" {
		stackID = "soi_220nm"
	}
	stack := pdk.Stacks[stackID]
	if stack == nil {
		stack = pdk.Stacks["soi_220nm"]
	}
	nCore, nClad := stack.Core, stack.Clad
	if ext := s.ProjectSource.PDK; ext != nil {
		mapped, err := ext.limitsMap()
		if err != nil {
			return err
		}
		if ext.Stack != nil {
			if stackID != "custom" {
				return fmt.Errorf("SCHEMA_ERROR: custom stack requires stack_id custom")
			}
			if err := validateCustomStack(stack.DNDLambdaUM, ext.Stack); err != nil {
				return err
			}
			nCore, nClad = ext.Stack.NCore1550, ext.Stack.NClad1550
		}
		for k, b := range l {
			x := mapped[k]
			if strings.HasPrefix(k, "max_") && x > b || strings.HasPrefix(k, "min_") && x < b {
				return rejectPDK("PDK relaxation")
			}
		}
		l = mapped
	}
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
		if !finite(ppw) || ppw < l["min_ppw"] || k.MeshNM != nil && (!finite(*k.MeshNM) || *k.MeshNM <= 0 || *k.MeshNM > l["max_mesh_nm"] || w.Points > 0 && *k.MeshNM*nCore*ppw > w.Start) {
			return rejectPDK("mesh resolution")
		}
		if k.PML != nil && (!finite(*k.PML) || *k.PML < l["min_pml_um"]) || k.Boundary != nil && (!finite(*k.Boundary) || *k.Boundary < l["min_boundary_um"]) {
			return rejectPDK("boundary")
		}
		if k.Thermal != nil && (!finite(*k.Thermal) || *k.Thermal < l["min_thermal_margin_um"]) || k.DeltaK != nil && !within(*k.DeltaK, 0, l["max_delta_k"]) {
			return rejectPDK("thermal safety")
		}
	}
	seenCanonical := map[string]bool{}
	femwell := s.SolverBackend == "l1_femwell"
	if femwell {
		if s.MaxTrials != 1 || len(s.UpstreamArtifacts) != 0 || len(s.PortMappings) != 0 {
			return rejectPDK("Femwell requires one nominal cross-section without ports or assets")
		}
		mesh, margin := femwellGrid(s)
		if !within(mesh, 10, min(40, l["max_mesh_nm"])) || !within(margin, max(1, l["min_boundary_um"]), 3) ||
			mesh*nCore*l["min_ppw"] > w.Start {
			return rejectPDK("unsupported Femwell grid")
		}
		if k := s.SolverSettings; k != nil && (k.NumModes != nil && *k.NumModes != 2 ||
			!member(k.BoundaryCondition, "", "Metal") || k.PPW != nil || k.PML != nil || k.Thermal != nil ||
			k.DeltaK != nil || k.MeshAccuracy != nil || k.SimulationTimeFS != nil || k.AutoShutoffMin != nil) {
			return rejectPDK("unsupported Femwell settings")
		}
	}
	for _, p := range s.Parameters {
		canon := canonicalParam(s.DevicePack, p.Name)
		if femwell && !member(canon, "width", "height") {
			return rejectPDK("Femwell requires width or height")
		}
		if seenCanonical[canon] {
			return fmt.Errorf("SCHEMA_ERROR: duplicate canonical parameter %s", canon)
		}
		seenCanonical[canon] = true
		rule, known := pdk.Packs[s.DevicePack][canon]
		minimum := 0.0
		for key, names := range pdk.Geometry {
			if slices.Contains(names, p.Name) || slices.Contains(names, canon) {
				minimum = max(l[key], l["min_feature_nm"])
			}
		}
		for _, row := range s.Candidates {
			for _, corner := range s.Corners {
				x := row.Values[p.Name] + corner.Offsets[p.Name]
				if minimum > 0 {
					nm, ok := convertUnit(x, p.Unit, "nm")
					if !ok {
						return fmt.Errorf("SCHEMA_ERROR: geometry unit")
					}
					if nm < minimum {
						return rejectPDK("device geometry or bounds")
					}
				}
				if known {
					converted, ok := convertUnit(x, p.Unit, rule.Unit)
					if !ok {
						return fmt.Errorf("SCHEMA_ERROR: incompatible unit for %s", p.Name)
					}
					if femwell && (canon == "width" && converted > 1000 || canon == "height" && converted > 300) {
						return rejectPDK("Femwell cross-section exceeds supported domain")
					}
					if !within(converted, rule.Min, rule.Max) {
						return rejectPDK("device geometry or bounds")
					}
				}
			}
		}
	}
	if femwell && (!seenCanonical["width"] && 500 < max(l["min_width_nm"], l["min_feature_nm"]) ||
		!seenCanonical["height"] && 220 < l["min_feature_nm"]) {
		return rejectPDK("Femwell default cross-section violates PDK dimensions")
	}
	for _, g := range s.GoalsV2 {
		if femwell && (!member(g.Metric, "neff", "te_fraction") || len(g.BandNM) != 0 || g.PortIn != "" || g.PortOut != "") {
			return rejectPDK("Femwell only supports fundamental neff and TE fraction at the middle sample")
		}
		m, x, lower := strings.ToLower(g.Metric), g.Threshold, g.Comparator == "gte"
		if slices.Contains(pdk.Ratios, m) && (lower && x > 1 || !lower && x < 0) || slices.Contains(pdk.Loss, m) && !lower && x < 0 {
			return rejectPDK("passivity")
		}
		if (m == "neff" || m == "n_eff") && (lower && x > nCore || !lower && x < nClad) {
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
