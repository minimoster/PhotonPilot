package controlplane

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/big"
	"reflect"
	"slices"
	"strconv"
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

const mmiBigPrec = 256

var (
	bigOne   = bigF(1)
	bigFloor = bigRat(1, 1e12)
	// ln(2) = 2*atanh(1/3), ln(10) = 3*ln(2) + 2*atanh(1/9) since 5/4 = (1+1/9)/(1-1/9).
	bigLn2  = new(big.Float).SetPrec(mmiBigPrec).Mul(bigF(2), bigAtanh(bigRat(1, 3)))
	bigLn10 = new(big.Float).SetPrec(mmiBigPrec).Add(
		new(big.Float).SetPrec(mmiBigPrec).Mul(bigF(3), bigLn2),
		new(big.Float).SetPrec(mmiBigPrec).Mul(bigF(2), bigAtanh(bigRat(1, 9))),
	)
)

func bigF(v float64) *big.Float {
	return new(big.Float).SetPrec(mmiBigPrec).SetFloat64(v)
}

func bigRat(num, den int64) *big.Float {
	return new(big.Float).SetPrec(mmiBigPrec).Quo(
		new(big.Float).SetPrec(mmiBigPrec).SetInt64(num),
		new(big.Float).SetPrec(mmiBigPrec).SetInt64(den),
	)
}

func bigAtanh(t *big.Float) *big.Float {
	t2 := new(big.Float).SetPrec(mmiBigPrec).Mul(t, t)
	pow := new(big.Float).SetPrec(mmiBigPrec).Set(t)
	sum := new(big.Float).SetPrec(mmiBigPrec).Set(t)
	term := new(big.Float).SetPrec(mmiBigPrec)
	denom := new(big.Float).SetPrec(mmiBigPrec)
	next := new(big.Float).SetPrec(mmiBigPrec)
	for k := int64(3); ; k += 2 {
		pow.Mul(pow, t2)
		denom.SetInt64(k)
		term.Quo(pow, denom)
		next.Add(sum, term)
		if next.Cmp(sum) == 0 {
			return sum
		}
		sum.Set(next)
	}
}

func bigLn(x *big.Float) *big.Float {
	if x.Cmp(bigOne) == 0 {
		return bigF(0)
	}
	var m big.Float
	m.SetPrec(mmiBigPrec)
	exp := x.MantExp(&m)
	for range 3 {
		m.Sqrt(&m)
	}
	num := new(big.Float).SetPrec(mmiBigPrec).Sub(&m, bigOne)
	den := new(big.Float).SetPrec(mmiBigPrec).Add(&m, bigOne)
	t := new(big.Float).SetPrec(mmiBigPrec).Quo(num, den)
	res := bigAtanh(t)
	res.Mul(res, bigF(16))
	if exp != 0 {
		shift := new(big.Float).SetPrec(mmiBigPrec).Mul(new(big.Float).SetPrec(mmiBigPrec).SetInt64(int64(exp)), bigLn2)
		res.Add(res, shift)
	}
	return res
}

func bigRoundDB(x *big.Float, scale float64) float64 {
	if x.Cmp(bigOne) == 0 {
		return 0
	}
	v := bigLn(x)
	v.Quo(v, bigLn10)
	v.Mul(v, bigF(scale))
	out, err := strconv.ParseFloat(v.Text('f', 6), 64)
	if err != nil || out == 0 {
		return 0
	}
	return out
}

func bigPortPower(z []float64) *big.Float {
	re := bigF(z[0])
	im := bigF(z[1])
	re.Mul(re, re)
	im.Mul(im, im)
	re.Add(re, im)
	if re.Cmp(bigFloor) < 0 {
		return new(big.Float).SetPrec(mmiBigPrec).Set(bigFloor)
	}
	return re
}

func bigMaxRatio(a, b *big.Float) *big.Float {
	if a.Cmp(b) >= 0 {
		return new(big.Float).SetPrec(mmiBigPrec).Quo(a, b)
	}
	return new(big.Float).SetPrec(mmiBigPrec).Quo(b, a)
}

func isMMIModalMetric(metric string) bool {
	switch metric {
	case "modal_imbalance_max_db", "modal_IL_max_db", "IL_max_db", "il_db", "il_max_db":
		return true
	}
	return false
}

func isMMINativeTMetric(metric string) bool {
	switch metric {
	case "imbalance_max_db", "native_T_IM_max_db", "native_T_EL_max_db":
		return true
	}
	return false
}

func isNativeMMIMetric(metric string) bool {
	return isMMIModalMetric(metric) || isMMINativeTMetric(metric)
}

func goalPasses(v float64, g GoalV2) bool {
	return g.Comparator == "lte" && v <= g.Threshold || g.Comparator == "gte" && v >= g.Threshold
}

type mmiScope struct {
	output string
	hasB   bool
	b0, b1 float64
}

func mmiScopeOf(g GoalV2) mmiScope {
	sc := mmiScope{}
	if isMMIModalMetric(g.Metric) && g.Metric != "modal_imbalance_max_db" {
		sc.output = g.PortOut
		if sc.output == "" {
			sc.output = "p3"
		}
	}
	if len(g.BandNM) == 2 {
		sc.hasB, sc.b0, sc.b1 = true, g.BandNM[0], g.BandNM[1]
	}
	return sc
}

func computeMMIMetric(samples []SMatrixSample, metric string, sc mmiScope) (float64, error) {
	if isMMINativeTMetric(metric) {
		var minSum, maxRatio *big.Float
		for _, sample := range samples {
			a, b := sample.NativeT["p3"], sample.NativeT["p4"]
			if len(sample.NativeT) != 2 || !finite(a) || !finite(b) || a <= 0 || b <= 0 {
				return 0, fmt.Errorf("missing native MMI power")
			}
			if sc.hasB && !within(sample.WavelengthNM, sc.b0, sc.b1) {
				continue
			}
			da, db := bigF(a), bigF(b)
			if metric == "native_T_EL_max_db" {
				sum := new(big.Float).SetPrec(mmiBigPrec).Add(da, db)
				if minSum == nil || sum.Cmp(minSum) < 0 {
					minSum = sum
				}
			} else {
				ratio := bigMaxRatio(da, db)
				if maxRatio == nil || ratio.Cmp(maxRatio) > 0 {
					maxRatio = ratio
				}
			}
		}
		if metric == "native_T_EL_max_db" {
			if minSum == nil {
				return 0, fmt.Errorf("inconsistent native MMI power")
			}
			return bigRoundDB(minSum, -10), nil
		}
		if maxRatio == nil {
			return 0, fmt.Errorf("inconsistent native MMI power")
		}
		return bigRoundDB(maxRatio, 10), nil
	}
	output := sc.output
	if output == "" {
		output = "p3"
	}
	var minP, maxRatio *big.Float
	for _, sample := range samples {
		if sc.hasB && (sample.WavelengthNM < sc.b0-1e-9 || sample.WavelengthNM > sc.b1+1e-9) {
			continue
		}
		if _, ok := sample.Outputs[output]; !ok {
			return 0, fmt.Errorf("unknown MMI output")
		}
		if metric == "modal_imbalance_max_db" {
			ratio := bigMaxRatio(bigPortPower(sample.Outputs["p3"]), bigPortPower(sample.Outputs["p4"]))
			if maxRatio == nil || ratio.Cmp(maxRatio) > 0 {
				maxRatio = ratio
			}
		} else {
			p := bigPortPower(sample.Outputs[output])
			if minP == nil || p.Cmp(minP) < 0 {
				minP = p
			}
		}
	}
	if metric == "modal_imbalance_max_db" {
		if maxRatio == nil {
			return 0, fmt.Errorf("inconsistent modal S metric %s", metric)
		}
		return bigRoundDB(maxRatio, 10), nil
	}
	if minP == nil {
		return 0, fmt.Errorf("inconsistent modal S metric %s", metric)
	}
	return bigRoundDB(minP, -10), nil
}

// The worker stores one selected complex amplitude per logical port. Source
// and mode identities are checked before these columns enter the trial.
func validateNativeMMITrial(samples []SMatrixSample, row CandidateResult, goals []GoalV2) error {
	goalScopes := map[string]map[mmiScope]bool{}
	passes := true
	for _, g := range goals {
		if len(g.BandNM) != 0 && len(g.BandNM) != 2 {
			return fmt.Errorf("invalid MMI band")
		}
		if g.PortOut != "" {
			if _, ok := samples[0].Outputs[g.PortOut]; !ok {
				return fmt.Errorf("unknown MMI output")
			}
		}
		if len(g.BandNM) == 2 {
			matched := false
			for _, sample := range samples {
				if sample.WavelengthNM >= g.BandNM[0]-1e-9 && sample.WavelengthNM <= g.BandNM[1]+1e-9 {
					matched = true
					break
				}
			}
			if !matched {
				return fmt.Errorf("empty MMI band")
			}
		}
		var val float64
		if isNativeMMIMetric(g.Metric) {
			sc := mmiScopeOf(g)
			if goalScopes[g.Metric] == nil {
				goalScopes[g.Metric] = map[mmiScope]bool{}
			}
			goalScopes[g.Metric][sc] = true
			var err error
			val, err = computeMMIMetric(samples, g.Metric, sc)
			if err != nil {
				return err
			}
		} else {
			val = row.MetricsMap[g.Metric]
		}
		want := goalPasses(val, g)
		if got, ok := row.GoalVerdicts[g.ID]; !ok || got != want {
			return fmt.Errorf("goal_verdict_consistency: %s", g.ID)
		}
		passes = passes && want
	}
	if passes != row.NumericPasses {
		return fmt.Errorf("goal_verdict_consistency: numeric_passes mismatch")
	}
	for _, key := range []string{"modal_imbalance_max_db", "modal_IL_max_db", "IL_max_db", "il_db", "il_max_db", "imbalance_max_db", "native_T_IM_max_db", "native_T_EL_max_db"} {
		reported, present := row.MetricsMap[key]
		scopes := goalScopes[key]
		if isMMINativeTMetric(key) && !present && samples[0].NativeT == nil {
			continue
		}
		if (key == "il_db" || key == "il_max_db") && !present && len(scopes) == 0 {
			continue
		}
		sc := mmiScope{}
		if key != "modal_imbalance_max_db" && isMMIModalMetric(key) {
			sc.output = "p3"
		}
		if len(scopes) == 1 {
			for only := range scopes {
				sc = only
			}
		}
		want, err := computeMMIMetric(samples, key, sc)
		if err != nil {
			return err
		}
		if !present || reported != want {
			if isMMINativeTMetric(key) {
				return fmt.Errorf("inconsistent native MMI power")
			}
			return fmt.Errorf("inconsistent modal S metric %s", key)
		}
	}
	return nil
}

// Scopes are per metric. A band-limited insertion_loss_db must not change
// the unscoped IL_max_db reported alongside it.
func validateCircuitTrial(s Spec, samples []SMatrixSample, row CandidateResult) error {
	w := s.WavelengthNM
	sax := s.SolverBackend == "l1_sax_jax"
	if w.Points < 1 || len(samples) != w.Points || sax && w.Points < 2 {
		return fmt.Errorf("incomplete circuit spectrum")
	}
	mzi := s.ProjectSource != nil && s.ProjectSource.BuilderID == "thermo_optic_mzi_switch"
	offlineMZI := mzi && s.ExecutionMode == "demo" && !sax
	splitter := offlineMZI && !s.fourPortCoupler && slices.ContainsFunc(s.UpstreamArtifacts, func(a Artifact) bool { return a.Role == "sparam_compact_model" })
	input, output := "p1", "p2"
	if offlineMZI && !splitter {
		output = "p3"
	} else if !offlineMZI && !sax && len(s.PortMappings) >= 2 {
		input, output = s.PortMappings[0].PortID, s.PortMappings[1].PortID
	}
	hasTransmission := false
	for i, x := range samples {
		expected := w.Start + (w.Stop-w.Start)*float64(i)/float64(max(1, w.Points-1))
		if x.WavelengthNM != expected || i > 0 && samples[i-1].WavelengthNM >= x.WavelengthNM || x.PortIn != input {
			return fmt.Errorf("invalid circuit grid or input")
		}
		if offlineMZI {
			if x.NativeT != nil || x.Outputs["p2"] == nil {
				return fmt.Errorf("invalid offline MZI outputs")
			}
			if splitter {
				if len(x.Outputs) > 2 || len(x.Outputs) == 2 && x.Outputs["p1"] == nil {
					return fmt.Errorf("splitter MZI requires p2 with optional S11")
				}
			} else if x.Outputs["p3"] == nil || x.Outputs["p4"] == nil || len(x.Outputs) > 4 || len(x.Outputs) == 4 && x.Outputs["p1"] == nil {
				return fmt.Errorf("invalid four-port MZI outputs")
			} else {
				// p2 is a placeholder. A dark bar is legitimate if the cross port carries light.
				for _, port := range []string{"p3", "p4"} {
					z := x.Outputs[port]
					hasTransmission = hasTransmission || z[0]*z[0]+z[1]*z[1] > 0
				}
			}
		}
		if sax {
			if !maps.Equal(x.ModeIndices, map[string]int{"p1": 1, "p2": 1}) || x.Outputs["p2"] == nil ||
				len(x.Outputs) > 2 || len(x.Outputs) == 2 && x.Outputs["p1"] == nil || x.NativeT != nil {
				return fmt.Errorf("SAX requires TE0 p1 to p2 with optional S11")
			}
			z := x.Outputs["p2"]
			hasTransmission = hasTransmission || z[0]*z[0]+z[1]*z[1] > 0
		}
	}
	if offlineMZI && !splitter && !hasTransmission {
		return fmt.Errorf("zero MZI spectrum")
	}
	if sax && !hasTransmission {
		return fmt.Errorf("zero SAX spectrum")
	}
	// Ring peak estimates include off-grid resonances. Only scoped goals,
	// native ONA and MZI transmission losses are derived from sampled power.
	scopes := map[string]GoalV2{}
	for _, goal := range s.GoalsV2 {
		scopes[goal.Metric] = goal
	}
	hasIL := false
	for name, reported := range row.MetricsMap {
		il := member(name, "insertion_loss_db", "IL_max_db", "il_db", "il_max_db")
		rl := member(name, "return_loss_min_db", "return_loss_db", "rl_min_db")
		er := member(name, "extinction_ratio_db", "ER_min_db", "ER_db", "er_db", "er_min_db")
		if !il && !(sax && (rl || er)) {
			continue
		}
		hasIL = hasIL || il
		goal := scopes[name]
		if !sax && !mzi && s.ExecutionMode != "lumerical" && goal.PortOut == "" && len(goal.BandNM) == 0 {
			continue
		}
		if goal.PortIn != "" && goal.PortIn != input {
			return fmt.Errorf("invalid circuit excitation")
		}
		port := output
		if rl {
			port = "p1"
		}
		if goal.PortOut != "" {
			if (sax || splitter) && goal.PortOut != port || offlineMZI && !splitter && !member(goal.PortOut, "p3", "p4") {
				return fmt.Errorf("invalid MZI metric port")
			}
			port = goal.PortOut
		}
		lo, hi := math.Inf(1), 0.
		for _, x := range samples {
			if b := goal.BandNM; len(b) == 2 && (x.WavelengthNM < b[0]-1e-9 || x.WavelengthNM > b[1]+1e-9) {
				continue
			}
			z, ok := x.Outputs[port]
			if !ok {
				return fmt.Errorf("missing circuit output %s", port)
			}
			power := z[0]*z[0] + z[1]*z[1]
			lo, hi = min(lo, power), max(hi, power)
		}
		if !finite(lo) || !finite(hi) || !sax && !rl && hi == 0 && !(offlineMZI && !splitter) {
			return fmt.Errorf("empty or zero circuit transmission")
		}
		want := -10 * math.Log10(max(1e-12, lo))
		if rl {
			want = -10 * math.Log10(max(1e-12, hi))
		}
		if er {
			want = 10 * math.Log10(max(1e-12, hi)/max(1e-12, lo))
		}
		if math.Abs(reported-want) > 5.01e-7 {
			return fmt.Errorf("%s inconsistent with raw circuit spectrum", name)
		}
	}
	if sax && !hasIL {
		return fmt.Errorf("missing SAX insertion loss")
	}
	return nil
}

func femwellGrid(s Spec) (float64, float64) {
	mesh, margin := 20.0, 2.0
	if k := s.SolverSettings; k != nil {
		if k.MeshNM != nil {
			mesh = *k.MeshNM
		}
		if k.Boundary != nil {
			margin = *k.Boundary
		}
	}
	return mesh, margin
}

func femwellIndices(wavelengthNM float64) (float64, float64) {
	wl := wavelengthNM / 1000
	wl2 := wl * wl
	var c [6]float64
	power := 1.0
	for _, row := range pdk.Dispersion.Si {
		for i, v := range row {
			c[i] += power * v
		}
		power *= pdk.Dispersion.Temperature
	}
	si := 1.0
	for i := 0; i < 3; i++ {
		si += c[i] * wl2 / (wl2 - c[i+3]*c[i+3])
	}
	ox := 1.0
	for _, term := range pdk.Dispersion.Silica {
		ox += term[0] * wl2 / (wl2 - term[1]*term[1])
	}
	return math.Sqrt(si), math.Sqrt(ox)
}

func femwellTriangles(widthNM, heightNM, meshNM, marginUM float64) float64 {
	n := math.Ceil(math.Log1p(0.15*marginUM*1000/meshNM) / math.Log(1.15))
	x := math.Ceil(widthNM/meshNM) + 2*(n-1)
	z := math.Ceil(heightNM/meshNM) + 2*(n-1)
	return 2 * x * z
}

func validateFemwell(r Result, s Spec) error {
	if r.SolverAdapter != "mode_fde_femwell" || len(r.ModeTable) != 2 || len(r.SMatrix) != 0 ||
		len(r.ProducedArtifacts) != 0 || len(r.CandidateResults) != 1 || len(s.Candidates) != 1 {
		return fmt.Errorf("invalid Femwell mode evidence")
	}
	m := r.CandidateResults[0].MetricsMap
	a, b := r.ModeTable[0], r.ModeTable[1]
	if a.ModeIndex != 1 || b.ModeIndex != 2 || !within(a.Overlap, 0, 1) || a.Overlap <= .5 ||
		!within(b.Overlap, 0, 1) || !finite(a.Neff) || !finite(b.Neff) || b.Neff <= 0 || a.Neff-b.Neff <= 1e-6 ||
		!within(m["n_clad"], 1, 2) || !within(m["n_core"], 3, 4) {
		return fmt.Errorf("invalid Femwell TE0 mode table")
	}
	w := s.WavelengthNM
	mesh, margin := femwellGrid(s)
	expected := map[string]float64{"neff": a.Neff, "te_fraction": a.Overlap, "width_nm": 500, "height_nm": 220,
		"mesh_nm": mesh, "boundary_um": margin, "wavelength_nm": w.Start + (w.Stop-w.Start)*float64(w.Points/2)/float64(max(1, w.Points-1))}
	for _, p := range s.Parameters {
		nm, ok := convertUnit(s.Candidates[0].Values[p.Name], p.Unit, "nm")
		if !ok {
			return fmt.Errorf("invalid Femwell dimension")
		}
		expected[canonicalParam(s.DevicePack, p.Name)+"_nm"] = nm
	}
	si, oxide := femwellIndices(expected["wavelength_nm"])
	if !finite(si) || !finite(oxide) || a.Neff <= oxide || a.Neff >= si {
		return fmt.Errorf("invalid Femwell index at approved wavelength")
	}
	expected["n_core"], expected["n_clad"] = si, oxide
	widthUM, heightUM := expected["width_nm"]/1000, expected["height_nm"]/1000
	expected["fde_x_min_um"], expected["fde_x_max_um"] = -widthUM/2-margin, widthUM/2+margin
	expected["fde_z_min_um"], expected["fde_z_max_um"] = -heightUM/2-margin, heightUM/2+margin
	count := femwellTriangles(expected["width_nm"], expected["height_nm"], mesh, margin)
	if triangles, ok := m["triangles"]; !ok || triangles != count || math.Trunc(triangles) != triangles || count <= 0 {
		return fmt.Errorf("invalid Femwell mesh triangle count")
	}
	for name, want := range expected {
		if got, ok := m[name]; !ok || math.Abs(got-want) > 1e-9 {
			return fmt.Errorf("inconsistent Femwell %s", name)
		}
	}
	return nil
}

func ValidateResultV2(r Result, s Spec) error {
	if s.Version != "2.0" || r.SchemaVersion != "2.0" || len(r.CandidateResults) != s.MaxTrials || strings.TrimSpace(r.Summary) == "" || len(r.Summary) > 12000 || r.Metrics != nil || r.Spectra != nil || r.ModeData != nil || r.ThermalEstimates != nil || r.Native != nil || r.Heldout != nil || r.TE1Leakage != nil || r.Extrapolated {
		return fmt.Errorf("invalid universal result envelope")
	}
	tier := effectiveTier(s)
	id, err := resolveBackend(s)
	if err != nil {
		return err
	}
	cap := pdk.Backends[id]
	if (r.BackendID != "" || s.SolverBackend != "") && (r.BackendID != id || r.FidelityTier != tier) {
		return fmt.Errorf("invalid result backend or tier")
	}
	if r.Provenance != cap.Provenance || r.ValidationStatus != cap.Status || r.FidelityTier != "" && r.FidelityTier != tier || r.EstimatedUnitCost != 0 && r.EstimatedUnitCost != tierCost(tier) {
		return fmt.Errorf("invalid result provenance or cost")
	}
	type trial struct{ candidate, corner string }
	seen := map[trial]bool{}
	for _, c := range s.Candidates {
		for _, k := range s.Corners {
			seen[trial{c.ID, k.ID}] = false
		}
	}
	nativeMMI := s.ExecutionMode == "lumerical" && s.Engine == "fdtd" && s.DevicePack == "mmi_splitter" && s.ProjectSource != nil && s.ProjectSource.BuilderID == "mmi_2x2"
	type rawScope struct {
		portIn, portOut string
		hasB            bool
		b0, b1          float64
	}
	nonMMIScopes := map[string]rawScope{}
	for _, g := range s.GoalsV2 {
		if len(g.BandNM) != 0 && len(g.BandNM) != 2 {
			return fmt.Errorf("invalid goal band")
		}
		if nativeMMI && isNativeMMIMetric(g.Metric) {
			continue
		}
		sc := rawScope{portIn: g.PortIn, portOut: g.PortOut}
		if len(g.BandNM) == 2 {
			sc.hasB, sc.b0, sc.b1 = true, g.BandNM[0], g.BandNM[1]
		}
		if prev, exists := nonMMIScopes[g.Metric]; exists && prev != sc {
			return fmt.Errorf("conflicting goal scopes for metric %s", g.Metric)
		}
		nonMMIScopes[g.Metric] = sc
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
			if !ok || !reported {
				return fmt.Errorf("goal_verdict_consistency: %s", g.ID)
			}
			if nativeMMI && isNativeMMIMetric(g.Metric) {
				passes = passes && got
				continue
			}
			want := goalPasses(v, g)
			if got != want {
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
	modes := map[string]int{"p1": 1, "p2": 1, "p3": 1, "p4": 1}
	source := "p1"
	var grid map[float64]bool
	if nativeMMI {
		w := s.WavelengthNM
		if w.Points < 1 || w.Points > 10001 {
			return fmt.Errorf("invalid MMI grid size")
		}
		// Match Python wavelength_grid exactly, including operation order.
		// Even a one-ULP shift can change which samples enter a goal band.
		grid = make(map[float64]bool, w.Points)
		for i := 0; i < w.Points; i++ {
			wave := w.Start + (w.Stop-w.Start)*float64(i)/float64(max(1, w.Points-1))
			grid[wave] = true
		}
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
		validWave := within(key.wave, s.WavelengthNM.Start, s.WavelengthNM.Stop)
		if nativeMMI {
			// One source, unique columns and the per-trial count enforce full coverage.
			validWave = grid[key.wave] && finite(key.wave)
		}
		if columns[key] || !seen[key.trial] || !validWave || key.wave <= 0 || !validText(key.input) || len(sample.Outputs) == 0 {
			return fmt.Errorf("invalid or split S column")
		}
		columns[key] = true
		if s.Engine == "interconnect" {
			spectra[key.trial] = append(spectra[key.trial], sample)
		}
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
	if s.Engine == "interconnect" {
		for _, row := range r.CandidateResults {
			if err := validateCircuitTrial(s, spectra[trial{row.CandidateID, row.CornerID}], row); err != nil {
				return err
			}
			if id == "l1_sax_jax" && r.CircuitSummary != nil && row.CandidateID == s.Candidates[0].ID && row.CornerID == "nominal" {
				for name, value := range r.CircuitSummary.MetricsMap {
					if v, ok := row.MetricsMap[name]; !ok || v != value {
						return fmt.Errorf("SAX circuit summary inconsistent with nominal trial")
					}
				}
			}
		}
	}
	if nativeMMI {
		for _, row := range r.CandidateResults {
			samples := spectra[trial{row.CandidateID, row.CornerID}]
			if len(samples) == 0 || len(samples) != s.WavelengthNM.Points {
				return fmt.Errorf("missing MMI spectrum")
			}
			if err := validateNativeMMITrial(samples, row, s.GoalsV2); err != nil {
				return err
			}
		}
	}
	if id == "l1_femwell" {
		if err := validateFemwell(r, s); err != nil {
			return err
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
		if t.Status == "diverged" || t.Status == "failed" || t.Diverged != nil && *t.Diverged || residual != nil && !within(*residual, 0, pdk.Thermal["residual_limit"]) {
			convergence = "fail"
		} else if t.Status == "converged" && t.Diverged != nil && residual != nil {
			convergence = "pass"
		}
	}
	add("solver_convergence", convergence, residual, ref(pdk.Thermal["residual_limit"]), "Normalized solver residual and divergence flag")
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
	maxRise := pdk.Limits["max_delta_k"]
	if s.ProjectSource != nil && s.ProjectSource.PDK != nil && s.ProjectSource.PDK.MaxDeltaK != nil {
		maxRise = *s.ProjectSource.PDK.MaxDeltaK
	}
	thermal := "skipped"
	if s.Engine == "heat" {
		thermal = "needs_review"
	}
	if t := r.ThermalSummary; t != nil {
		thermal = "needs_review"
		if !t.DomainOK || !finite(t.MinK) || !finite(t.MaxK) || t.MinK <= 0 || t.MaxK < t.MinK || t.MaxK > pdk.Thermal["ambient_k"]+maxRise {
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
