package controlplane

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestLLMSettingsAuthOriginValidationAndSecretIsolation(t *testing.T) {
	const harnessToken = "harness-secret-token-1234567890"
	const fakeAPIKey = "sk-control-plane-secret-998877"
	var savedModel string
	var savedBaseURL string
	var savedProtocol string
	var savedKey string

	harness := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+harnessToken {
			writeError(w, 401, "UNAUTHORIZED", "bad harness token")
			return
		}
		switch {
		case r.Method == "GET" && r.URL.Path == "/v1/runtimes":
			pi := RuntimeStatus{ID: "pi", Name: "Pi Agent Harness", Available: savedKey != "", Detail: "unconfigured"}
			if savedKey != "" {
				pi.Model = savedModel
				pi.Protocol = savedProtocol
				pi.Detail = "已配置自定义 LLM（" + savedModel + "）"
			}
			writeJSON(w, 200, []RuntimeStatus{
				{ID: "demo", Name: "Demo", Available: true, Detail: "fixture"},
				pi,
			})
		case r.Method == "GET" && r.URL.Path == "/v1/llm-config":
			writeJSON(w, 200, map[string]any{
				"configured":     savedKey != "",
				"source":         "file",
				"base_url":       savedBaseURL,
				"protocol":       savedProtocol,
				"model":          savedModel,
				"has_api_key":    savedKey != "",
				"api_key_masked": "sk-***8877",
				"api_key":        savedKey, // Ensure Go strips any unexpected field via typed struct decoding.
			})
		case r.Method == "PUT" && r.URL.Path == "/v1/llm-config":
			var body llmConfigUpdateRequest
			_ = json.NewDecoder(r.Body).Decode(&body)
			savedBaseURL = body.BaseURL
			savedProtocol = body.Protocol
			savedModel = body.Model
			if body.ClearAPIKey {
				savedKey = ""
			} else if body.APIKey != "" {
				savedKey = body.APIKey
			}
			writeJSON(w, 200, map[string]any{
				"configured":     savedKey != "",
				"source":         "file",
				"base_url":       savedBaseURL,
				"protocol":       savedProtocol,
				"model":          savedModel,
				"has_api_key":    savedKey != "",
				"api_key_masked": "sk-***8877",
				"api_key":        savedKey,
			})
		case r.Method == "POST" && r.URL.Path == "/v1/llm-config/test":
			var body llmConfigTestRequest
			_ = json.NewDecoder(r.Body).Decode(&body)
			if body.Model == "trigger-leak" {
				writeJSON(w, 200, map[string]any{
					"ok":         false,
					"latency_ms": 12,
					"model":      body.Model,
					"message":    "Upstream rejected key " + body.APIKey + " and token " + harnessToken,
				})
				return
			}
			writeJSON(w, 200, map[string]any{
				"ok":         true,
				"latency_ms": 15,
				"model":      savedModel,
				"message":    "连接成功",
			})
		default:
			writeError(w, 404, "not_found", "not found")
		}
	}))
	defer harness.Close()

	dataDir := t.TempDir()
	api, err := New(Config{
		Addr:          "127.0.0.1:0",
		DataDir:       dataDir,
		HarnessURL:    harness.URL,
		HarnessToken:  harnessToken,
		WorkerToken:   testWorkerToken,
		APIToken:      testUserToken,
		WebOrigin:     "http://localhost:5173",
		LeaseDuration: time.Minute,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer api.Close()
	srv := httptest.NewServer(api.Handler())
	defer srv.Close()

	send := func(method, path string, body any, token, origin string) (int, []byte, http.Header) {
		var rdr io.Reader
		if body != nil {
			raw, _ := json.Marshal(body)
			rdr = bytes.NewReader(raw)
		}
		req, _ := http.NewRequest(method, srv.URL+path, rdr)
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if origin != "" {
			req.Header.Set("Origin", origin)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, b, resp.Header
	}

	// Auth and Origin checks
	if code, _, _ := send("GET", "/api/settings/llm", nil, "", ""); code != 401 {
		t.Fatalf("expected 401 without token, got %d", code)
	}
	if code, _, _ := send("GET", "/api/settings/llm", nil, testWorkerToken, ""); code != 403 {
		t.Fatalf("expected 403 with worker token, got %d", code)
	}
	if code, _, _ := send("PUT", "/api/settings/llm", map[string]any{"base_url": "https://api.example.com/v1", "model": "m"}, testUserToken, "https://evil.example"); code != 403 {
		t.Fatalf("expected 403 with bad origin, got %d", code)
	}
	if code, _, hdr := send("OPTIONS", "/api/settings/llm", nil, "", "http://localhost:5173"); code != 204 || !strings.Contains(hdr.Get("Access-Control-Allow-Methods"), "PUT") {
		t.Fatalf("expected CORS preflight to allow PUT, got %d %q", code, hdr.Get("Access-Control-Allow-Methods"))
	}

	// Reject invalid URLs, embedded credentials, and unknown protocols at Go boundary
	for _, bad := range []map[string]any{
		{"base_url": "ftp://api.example.com/v1", "model": "m"},
		{"base_url": "https://user:pass@api.example.com/v1", "model": "m"},
		{"base_url": "https://@api.example.com/v1", "model": "m"},
		{"base_url": "https://api.example.com/v1", "protocol": "bad-proto", "model": "m"},
		{"base_url": "https://api.example.com/v1", "model": "m", "api_key": "k", "clear_api_key": true},
	} {
		if code, _, _ := send("PUT", "/api/settings/llm", bad, testUserToken, ""); code != 400 {
			t.Fatalf("expected 400 for %+v, got %d", bad, code)
		}
	}
	if code, _, _ := send("POST", "/api/settings/llm/test", map[string]any{"base_url": "https://user:pass@api.example.com/v1"}, testUserToken, ""); code != 400 {
		t.Fatalf("expected 400 for embedded credential test URL, got %d", code)
	}

	// Save valid config and verify zero key leakage in response, store.json, and events
	code, body, _ := send("PUT", "/api/settings/llm", map[string]any{
		"base_url": "https://relay.example.invalid/v1",
		"protocol": "openai-completions",
		"model":    "gpt-4o-custom",
		"api_key":  fakeAPIKey,
	}, testUserToken, "http://localhost:5173")
	if code != 200 {
		t.Fatalf("PUT llm failed: %d %s", code, body)
	}
	if strings.Contains(string(body), fakeAPIKey) {
		t.Fatalf("PUT response leaked plaintext API key: %s", body)
	}

	// GET /api/settings/llm strips unexpected api_key field
	code, body, _ = send("GET", "/api/settings/llm", nil, testUserToken, "")
	if code != 200 || strings.Contains(string(body), fakeAPIKey) {
		t.Fatalf("GET llm invalid or leaked secret: %d %s", code, body)
	}

	// GET /api/runtimes reflects Pi ready + custom model immediately
	code, body, _ = send("GET", "/api/runtimes", nil, testUserToken, "")
	if code != 200 || !strings.Contains(string(body), `"model":"gpt-4o-custom"`) || !strings.Contains(string(body), `"available":true`) {
		t.Fatalf("GET runtimes did not reflect custom LLM: %d %s", code, body)
	}

	// POST /api/settings/llm/test redacts any leaked key/harness token even if upstream echoed them
	code, body, _ = send("POST", "/api/settings/llm/test", map[string]any{
		"base_url": "https://relay.example.invalid/v1",
		"protocol": "openai-completions",
		"model":    "trigger-leak",
		"api_key":  fakeAPIKey,
	}, testUserToken, "")
	if code != 200 {
		t.Fatalf("POST test failed: %d %s", code, body)
	}
	if strings.Contains(string(body), fakeAPIKey) || strings.Contains(string(body), harnessToken) {
		t.Fatalf("POST test response leaked secret: %s", body)
	}
	if !strings.Contains(string(body), "[REDACTED]") {
		t.Fatalf("expected redaction marker, got %s", body)
	}

	// Confirm store.json and events contain zero plaintext API keys
	storeBytes, err := os.ReadFile(filepath.Join(dataDir, "store.json"))
	if err == nil && strings.Contains(string(storeBytes), fakeAPIKey) {
		t.Fatalf("store.json leaked API key")
	}
	if len(api.Store.Snapshot().Events) != 0 {
		rawEvents, _ := json.Marshal(api.Store.Snapshot().Events)
		if strings.Contains(string(rawEvents), fakeAPIKey) {
			t.Fatalf("events leaked API key")
		}
	}
}
