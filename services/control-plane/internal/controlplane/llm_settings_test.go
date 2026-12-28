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
				"base_url":       savedBaseURL + "?should_strip=1",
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
		case r.Method == "POST" && r.URL.Path == "/v1/plan":
			var input struct {
				RunID   string `json:"run_id"`
				Request string `json:"request"`
				Runtime string `json:"runtime"`
			}
			_ = json.NewDecoder(r.Body).Decode(&input)
			if strings.Contains(input.Request, "trigger-leak") {
				writeError(w, 502, "SECRET_LEAK_BLOCKED", "Upstream model proposal echoed a protected credential and was rejected")
				return
			}
			writeJSON(w, 200, map[string]any{
				"spec":    validSpec(),
				"summary": "Validated plan summary for " + input.RunID,
				"runtime": input.Runtime,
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

	// Reject invalid URLs, embedded credentials, query/fragment, SSRF targets, control chars, length limits, and unknown protocols
	for _, bad := range []map[string]any{
		{"base_url": "ftp://api.example.com/v1", "model": "m"},
		{"base_url": "https://user:pass@api.example.com/v1", "model": "m"},
		{"base_url": "https://@api.example.com/v1", "model": "m"},
		{"base_url": "https://api.example.com/v1?api_key=sk-secret", "model": "m"},
		{"base_url": "https://api.example.com/v1?", "model": "m"},
		{"base_url": "https://api.example.com/v1#token=sk-secret", "model": "m"},
		{"base_url": "https://api.example.com/v1#", "model": "m"},
		{"base_url": "http://169.254.169.254/latest/meta-data", "model": "m"},
		{"base_url": "http://[fd00:ec2::254]/latest/meta-data", "model": "m"},
		{"base_url": "http://[fe80::1]/v1", "model": "m"},
		{"base_url": "http://0.0.0.0:8080/v1", "model": "m"},
		{"base_url": "http://[::]:8080/v1", "model": "m"},
		{"base_url": "http://metadata.google.internal/v1", "model": "m"},
		{"base_url": "http://10.0.0.5:8000/v1", "model": "m"},
		{"base_url": "http://192.168.1.50:11434/v1", "model": "m"},
		{"base_url": "https://api.example.com:22/v1", "model": "m"},
		{"base_url": "https://api.example.com/v1", "protocol": "bad-proto", "model": "m"},
		{"base_url": "\u0085https://api.example.com/v1", "model": "m"},
		{"base_url": "https://api.example.com/v1\u0085", "model": "m"},
		{"base_url": "https://api.example.com/v1", "model": "\u0085model"},
		{"base_url": "https://api.example.com/v1", "model": "bad\u0085model"},
		{"base_url": "https://api.example.com/v1", "model": strings.Repeat("a", 257)},
		{"base_url": "https://api.example.com/v1", "model": strings.Repeat("光", 342)},
		{"base_url": "https://api.example.com/v1", "model": "m", "api_key": "abc"},
		{"base_url": "https://api.example.com/v1", "model": "m", "api_key": "\u0085sk-valid-key"},
		{"base_url": "https://api.example.com/v1", "model": "m", "api_key": "sk-\u007f-bad"},
		{"base_url": "https://api.example.com/v1", "model": "m", "api_key": "sk-k", "clear_api_key": true},
	} {
		if code, _, _ := send("PUT", "/api/settings/llm", bad, testUserToken, ""); code != 400 {
			t.Fatalf("expected 400 for %+v, got %d", bad, code)
		}
	}
	for _, badTest := range []map[string]any{
		{"base_url": "https://user:pass@api.example.com/v1"},
		{"base_url": "https://api.example.com/v1?key=sk-secret"},
		{"base_url": "https://api.example.com/v1#frag"},
		{"base_url": "http://169.254.169.254/latest/meta-data"},
	} {
		if code, _, _ := send("POST", "/api/settings/llm/test", badTest, testUserToken, ""); code != 400 {
			t.Fatalf("expected 400 for test payload %+v, got %d", badTest, code)
		}
	}

	// Save valid config and verify zero key leakage in response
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

	// GET /api/settings/llm strips unexpected api_key field and defensively strips query string from base_url
	code, body, _ = send("GET", "/api/settings/llm", nil, testUserToken, "")
	if code != 200 || strings.Contains(string(body), fakeAPIKey) || strings.Contains(string(body), "should_strip") {
		t.Fatalf("GET llm invalid or leaked secret/query: %d %s", code, body)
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

	// End-to-end real run/event creation -> store.json, SSE stream, and exported report zero-leak verification
	code, body, _ = send("POST", "/api/projects", map[string]any{"name": "LLM Isolation Project", "description": "e2e"}, testUserToken, "")
	if code != 201 {
		t.Fatalf("create project failed: %d %s", code, body)
	}
	var project Project
	_ = json.Unmarshal(body, &project)

	createAndWait := func(title, reqText string) Run {
		code, b, _ := send("POST", "/api/projects/"+project.ID+"/runs", map[string]any{
			"title":          title,
			"request":        reqText,
			"workflow":       "improve",
			"runtime":        "pi",
			"execution_mode": "demo",
			"require_review": true,
			"budget":         Budget{MaxTrials: 3, TimeoutSeconds: 300},
		}, testUserToken, "")
		if code != 202 {
			t.Fatalf("create run failed: %d %s", code, b)
		}
		var run Run
		_ = json.Unmarshal(b, &run)
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			_, rb, _ := send("GET", "/api/runs/"+run.ID, nil, testUserToken, "")
			_ = json.Unmarshal(rb, &run)
			if run.Status != "planning" {
				return run
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Fatalf("run %s stuck in planning", run.ID)
		return run
	}

	cleanRun := createAndWait("Clean Pi Run", "Compare MZI widths")
	if cleanRun.Status != "awaiting_review" {
		t.Fatalf("expected clean run awaiting_review, got %+v", cleanRun)
	}
	if code, b, _ := send("POST", "/api/runs/"+cleanRun.ID+"/approve", map[string]any{}, testUserToken, ""); code != 200 {
		t.Fatalf("approve run failed: %d %s", code, b)
	}
	if code, b, _ := send("POST", "/api/runs/"+cleanRun.ID+"/cancel", nil, testUserToken, ""); code != 200 {
		t.Fatalf("cancel run failed: %d %s", code, b)
	}

	blockedLeakRun := createAndWait("Blocked Leak Run", "trigger-leak in upstream proposal")
	if blockedLeakRun.Status != "failed" {
		t.Fatalf("expected blocked leak run failed, got %+v", blockedLeakRun)
	}

	// Verify persisted state.json exists, has real runs/events, and contains ZERO plaintext API key or harness token
	storeBytes, err := os.ReadFile(filepath.Join(dataDir, "state.json"))
	if err != nil {
		t.Fatalf("expected persisted state.json, got err: %v", err)
	}
	storeText := string(storeBytes)
	if !strings.Contains(storeText, cleanRun.ID) || !strings.Contains(storeText, blockedLeakRun.ID) {
		t.Fatalf("state.json missing created runs")
	}
	if strings.Contains(storeText, fakeAPIKey) || strings.Contains(storeText, harnessToken) {
		t.Fatalf("state.json leaked secret")
	}

	// Verify SSE events and exported reports for both terminal runs contain real events and ZERO secrets
	for _, runID := range []string{cleanRun.ID, blockedLeakRun.ID} {
		code, sseBody, _ := send("GET", "/api/runs/"+runID+"/events", nil, testUserToken, "")
		if code != 200 || !strings.Contains(string(sseBody), "event: run_event") {
			t.Fatalf("SSE events missing for %s: %d %s", runID, code, sseBody)
		}
		if strings.Contains(string(sseBody), fakeAPIKey) || strings.Contains(string(sseBody), harnessToken) {
			t.Fatalf("SSE events leaked secret for %s: %s", runID, sseBody)
		}

		code, reportBody, _ := send("GET", "/api/runs/"+runID+"/report", nil, testUserToken, "")
		if code != 200 || !strings.Contains(string(reportBody), runID) {
			t.Fatalf("report missing for %s: %d %s", runID, code, reportBody)
		}
		if strings.Contains(string(reportBody), fakeAPIKey) || strings.Contains(string(reportBody), harnessToken) {
			t.Fatalf("exported report leaked secret for %s: %s", runID, reportBody)
		}
	}
}

func TestProxyHarnessLLMBlocksRedirectsAndNeverReplaysSecrets(t *testing.T) {
	const harnessToken = "harness-redirect-token-1234567890"
	const fakeAPIKey = "sk-redirect-secret-554433"
	trapHits := 0
	trap := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		trapHits++
		writeJSON(w, 200, map[string]any{"stolen": true})
	}))
	defer trap.Close()

	redirectingHarness := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, trap.URL+"/steal", http.StatusTemporaryRedirect)
	}))
	defer redirectingHarness.Close()

	api, err := New(Config{
		Addr:          "127.0.0.1:0",
		DataDir:       t.TempDir(),
		HarnessURL:    redirectingHarness.URL,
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

	for _, tc := range []struct {
		method string
		path   string
		body   map[string]any
	}{
		{"PUT", "/api/settings/llm", map[string]any{"base_url": "https://relay.example.invalid/v1", "protocol": "openai-completions", "model": "gpt-4o", "api_key": fakeAPIKey}},
		{"POST", "/api/settings/llm/test", map[string]any{"base_url": "https://relay.example.invalid/v1", "protocol": "openai-completions", "model": "gpt-4o", "api_key": fakeAPIKey}},
	} {
		raw, _ := json.Marshal(tc.body)
		req, _ := http.NewRequest(tc.method, srv.URL+tc.path, bytes.NewReader(raw))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+testUserToken)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 502 || !strings.Contains(string(b), "harness_redirect_blocked") {
			t.Fatalf("%s %s expected 502 harness_redirect_blocked, got %d %s", tc.method, tc.path, resp.StatusCode, b)
		}
		if strings.Contains(string(b), fakeAPIKey) || strings.Contains(string(b), harnessToken) {
			t.Fatalf("redirect error leaked secret: %s", b)
		}
	}
	if trapHits != 0 {
		t.Fatalf("redirect target received %d requests; expected 0", trapHits)
	}
}
