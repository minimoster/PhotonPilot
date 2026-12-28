package controlplane

import (
	"bytes"
	"encoding/json"
	"maps"
	"os"
	"strings"
	"testing"

	"github.com/minimoster/photonpilot/packages/contracts"
)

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
	ext := maps.Clone(pdk.Limits)
	s.ProjectSource.PDK = ext
	ext["min_width_nm"] = 450
	if err := ValidateSpec(s, b); err != nil {
		t.Fatal(err)
	}
	for _, width := range []float64{550, 10} {
		ext["min_width_nm"] = width
		if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "GUARDRAIL_REJECTED") {
			t.Fatal(err)
		}
	}
	delete(ext, "min_width_nm")
	if err := ValidateSpec(s, b); err == nil || !strings.Contains(err.Error(), "SCHEMA_ERROR") {
		t.Fatal(err)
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
			payload := map[string]any{"worker_id": "one", "lease_token": lease, "error": "original", "diagnostic": d}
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
