package controlplane

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestOpenStoreRejectsIncompleteSnapshot(t *testing.T) {
	cases := map[string]string{"empty": "", "truncated": `{"version":1`, "null": "null", "empty object": "{}", "version only": `{"version":1}`}
	const valid = `{"version":1,"projects":{},"assets":{},"runs":{},"workers":{},"leases":{}}`
	for _, field := range []string{"version", "projects", "assets", "runs", "workers", "leases"} {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal([]byte(valid), &fields); err != nil {
			t.Fatal(err)
		}
		delete(fields, field)
		data, err := json.Marshal(fields)
		if err != nil {
			t.Fatal(err)
		}
		cases["missing "+field] = string(data)
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "state.json"), []byte(data), 0600); err != nil {
				t.Fatal(err)
			}
			if _, err := OpenStore(dir); err == nil {
				t.Fatal("accepted incomplete snapshot")
			}
		})
	}
	t.Run("legacy without events or lessons", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "state.json"), []byte(valid), 0600); err != nil {
			t.Fatal(err)
		}
		s, err := OpenStore(dir)
		if err != nil {
			t.Fatal(err)
		}
		if s.Snapshot().Events == nil {
			t.Fatal("missing events were not initialized")
		}
	})
}
