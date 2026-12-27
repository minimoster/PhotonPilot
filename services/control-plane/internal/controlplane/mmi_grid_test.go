package controlplane

import (
	"encoding/json"
	"math"
	"testing"
)

func gridEvidence(w Wavelength) (Spec, Result) {
	s, r := universalSpec(), universalResult()
	s.Engine, s.ExecutionMode, s.DevicePack, s.ProjectSource.BuilderID = "fdtd", "lumerical", "mmi_splitter", "mmi_2x2"
	s.WavelengthNM = w
	r.Provenance, r.ValidationStatus = "lumerical", "needs_review"
	row := &r.CandidateResults[0]
	row.MetricsMap = map[string]float64{"IL_max_db": 6.0206, "imbalance_max_db": 0}
	row.GoalVerdicts = map[string]bool{}
	s.GoalsV2 = nil
	for metric, limit := range map[string]float64{"native_T_EL_max_db": 1, "native_T_IM_max_db": 1, "modal_IL_max_db": 8, "modal_imbalance_max_db": 1} {
		s.GoalsV2 = append(s.GoalsV2, GoalV2{ID: metric, Metric: metric, Comparator: "lte", Threshold: limit})
		row.GoalVerdicts[metric] = true
		row.MetricsMap[metric] = 0
	}
	row.MetricsMap["modal_IL_max_db"] = 6.0206
	col := r.SMatrix[0]
	col.PortIn = "p1"
	col.ModeIndices = map[string]int{"p1": 1, "p2": 1, "p3": 1, "p4": 1}
	col.NativeT = map[string]float64{"p3": .5, "p4": .5}
	col.Outputs = map[string][]float64{"p1": {0, 0}, "p2": {0, 0}, "p3": {.5, 0}, "p4": {.5, 0}}
	r.SMatrix = nil
	for i := w.Points - 1; i >= 0; i-- {
		col.WavelengthNM = w.Start + (w.Stop-w.Start)*float64(i)/float64(max(1, w.Points-1))
		r.SMatrix = append(r.SMatrix, col)
	}
	return s, r
}

func checkGrid(t *testing.T, s Spec, r Result, valid bool) {
	t.Helper()
	if err := ValidateSpecV2(s, Budget{MaxTrials: 4}); err != nil {
		t.Fatal(err)
	}
	for _, err := range []error{ValidateResult(r, s), reviewPhysics(&r, s, "")} {
		if (err == nil) != valid {
			t.Errorf("expected valid=%v, got %v", valid, err)
		}
	}
}

func TestNativeMMIGridBands(t *testing.T) {
	for _, sign := range []float64{-1, 1} {
		s, r := gridEvidence(Wavelength{1500, 1600, 3})
		band := []float64{1550.0000000005, 1600}
		if sign > 0 {
			band = []float64{1500, 1549.9999999995}
		}
		for i := range s.GoalsV2 {
			s.GoalsV2[i].BandNM = band
		}
		checkGrid(t, s, r, true)
		mid := &r.SMatrix[1]
		mid.NativeT = map[string]float64{"p3": .1, "p4": .5}
		mid.Outputs = map[string][]float64{"p1": {0, 0}, "p2": {0, 0}, "p3": {.25, 0}, "p4": {.5, 0}}
		row := &r.CandidateResults[0]
		row.MetricsMap["IL_max_db"], row.MetricsMap["imbalance_max_db"] = 12.0412, 6.9897
		// Python uses strict T bands and a 1e-9 nm margin for modal S.
		row.MetricsMap["modal_IL_max_db"], row.MetricsMap["modal_imbalance_max_db"] = 12.0412, 6.0206
		row.GoalVerdicts["modal_IL_max_db"], row.GoalVerdicts["modal_imbalance_max_db"], row.NumericPasses = false, false, false
		checkGrid(t, s, r, true)
		row.GoalVerdicts["modal_IL_max_db"], row.GoalVerdicts["modal_imbalance_max_db"], row.NumericPasses = true, true, true
		row.MetricsMap["modal_IL_max_db"], row.MetricsMap["modal_imbalance_max_db"] = 6.0206, 0
		checkGrid(t, s, r, false)
		mid.WavelengthNM += sign * 2e-9
		checkGrid(t, s, r, false)
	}
}

func TestNativeMMIGridCoverage(t *testing.T) {
	for _, w := range []Wavelength{{1550, 1550, 1}, {1500.1, 1599.8, 8}, {1500, 1600, 10001}} {
		s, r := gridEvidence(w)
		b, err := json.Marshal(r)
		if err != nil {
			t.Fatal(err)
		}
		var decoded Result
		if err := json.Unmarshal(b, &decoded); err != nil {
			t.Fatal(err)
		}
		checkGrid(t, s, decoded, true)
		mid := &decoded.SMatrix[w.Points/2]
		for _, dir := range []float64{0, 2000} {
			mid.WavelengthNM = math.Nextafter(r.SMatrix[w.Points/2].WavelengthNM, dir)
			checkGrid(t, s, decoded, false)
		}
	}
	s, r := gridEvidence(Wavelength{1500, 1600, 3})
	s.Corners = append(s.Corners, Corner{"cold", map[string]float64{}})
	s.MaxTrials = 2
	other := r.CandidateResults[0]
	other.CornerID = "cold"
	r.CandidateResults = append(r.CandidateResults, other)
	for _, col := range r.SMatrix {
		col.CornerID = "cold"
		r.SMatrix = append(r.SMatrix, col)
	}
	checkGrid(t, s, r, true)
	r.SMatrix[1].CornerID = "cold"
	checkGrid(t, s, r, false)
	r.SMatrix[1].CornerID = "nominal"
	r.SMatrix[1].WavelengthNM = 1500
	checkGrid(t, s, r, false)
}
