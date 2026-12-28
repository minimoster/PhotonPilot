package controlplane

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
	"unicode"
)

type LLMConfigSummary struct {
	Configured   bool   `json:"configured"`
	Source       string `json:"source"`
	BaseURL      string `json:"base_url"`
	Protocol     string `json:"protocol"`
	Model        string `json:"model"`
	HasAPIKey    bool   `json:"has_api_key"`
	APIKeyMasked string `json:"api_key_masked"`
}

type llmConfigUpdateRequest struct {
	BaseURL     string `json:"base_url"`
	Protocol    string `json:"protocol,omitempty"`
	Model       string `json:"model"`
	APIKey      string `json:"api_key,omitempty"`
	ClearAPIKey bool   `json:"clear_api_key,omitempty"`
}

type llmConfigTestRequest struct {
	BaseURL  string `json:"base_url,omitempty"`
	Protocol string `json:"protocol,omitempty"`
	Model    string `json:"model,omitempty"`
	APIKey   string `json:"api_key,omitempty"`
}

type LLMConfigTestResult struct {
	OK        bool   `json:"ok"`
	LatencyMS int64  `json:"latency_ms"`
	Model     string `json:"model"`
	Message   string `json:"message"`
}

func hasControlOrSpace(s string, rejectSpace bool) bool {
	return strings.IndexFunc(s, func(r rune) bool {
		return unicode.IsControl(r) || (rejectSpace && unicode.IsSpace(r))
	}) >= 0
}

func validateLLMBaseURL(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || len(trimmed) > 2048 || hasControlOrSpace(trimmed, true) {
		return "", errors.New("base_url must be a valid HTTP(S) URL without control characters or whitespace")
	}
	u, err := url.Parse(trimmed)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil {
		return "", errors.New("base_url must be a valid http:// or https:// URL without embedded credentials")
	}
	if sep := strings.Index(trimmed, "://"); sep >= 0 {
		rest := trimmed[sep+3:]
		if idx := strings.IndexAny(rest, "/?#"); idx >= 0 {
			rest = rest[:idx]
		}
		if strings.Contains(rest, "@") {
			return "", errors.New("base_url must not embed credentials")
		}
	}
	return trimmed, nil
}

func validateLLMProtocol(raw string) (string, error) {
	if raw == "" {
		return "openai-completions", nil
	}
	if !member(raw, "openai-completions", "openai-responses", "anthropic-messages", "google-generative-ai") {
		return "", errors.New("protocol must be one of openai-completions, openai-responses, anthropic-messages, google-generative-ai")
	}
	return raw, nil
}

func validateLLMModel(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || len(trimmed) > 256 || hasControlOrSpace(trimmed, false) {
		return "", errors.New("model must be 1–256 bytes without control characters")
	}
	return trimmed, nil
}

func validateLLMAPIKey(raw string) (string, error) {
	if raw == "" {
		return "", nil
	}
	trimmed := strings.TrimSpace(raw)
	if len(trimmed) > 4096 || hasControlOrSpace(trimmed, false) {
		return "", errors.New("api_key contains invalid characters or exceeds length limit")
	}
	return trimmed, nil
}

func redactSecrets(text string, secrets ...string) string {
	out := text
	for _, secret := range secrets {
		if secret == "" {
			continue
		}
		out = strings.ReplaceAll(out, secret, "[REDACTED]")
		if escaped := url.QueryEscape(secret); escaped != secret {
			out = strings.ReplaceAll(out, escaped, "[REDACTED]")
		}
	}
	return out
}

func (a *API) proxyHarnessLLM(w http.ResponseWriter, r *http.Request, method, path string, body any, timeout time.Duration, out any, secrets ...string) {
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			writeError(w, 500, "harness_request_failed", "Could not encode harness request")
			return
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(a.Config.HarnessURL, "/")+path, reader)
	if err != nil {
		writeError(w, 502, "harness_unavailable", "Could not build harness request")
		return
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if a.Config.HarnessToken != "" {
		req.Header.Set("Authorization", "Bearer "+a.Config.HarnessToken)
	}
	resp, err := a.client.Do(req)
	if err != nil {
		writeError(w, 502, "harness_unavailable", "Harness service is unavailable; check HARNESS_URL and HARNESS_TOKEN")
		return
	}
	defer resp.Body.Close()
	allSecrets := append([]string{a.Config.HarnessToken}, secrets...)
	if resp.StatusCode != 200 {
		var problem struct {
			Error string `json:"error"`
			Code  string `json:"code"`
		}
		_ = json.NewDecoder(io.LimitReader(resp.Body, 16384)).Decode(&problem)
		code := problem.Code
		if code == "" {
			code = "harness_error"
		}
		msg := redactSecrets(limitText(problem.Error, 500), allSecrets...)
		if msg == "" {
			msg = "Harness rejected the LLM configuration request"
		}
		status := resp.StatusCode
		if status < 400 || status >= 600 {
			status = 502
		}
		writeError(w, status, code, msg)
		return
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 65536)).Decode(out); err != nil {
		writeError(w, 502, "harness_invalid_response", "Harness returned an invalid LLM configuration response")
		return
	}
	if testResult, ok := out.(*LLMConfigTestResult); ok {
		testResult.Message = redactSecrets(limitText(testResult.Message, 500), allSecrets...)
	}
	writeJSON(w, 200, out)
}

func (a *API) getLLMSettings(w http.ResponseWriter, r *http.Request) {
	var summary LLMConfigSummary
	a.proxyHarnessLLM(w, r, "GET", "/v1/llm-config", nil, 5*time.Second, &summary)
}

func (a *API) putLLMSettings(w http.ResponseWriter, r *http.Request) {
	var in llmConfigUpdateRequest
	if !decode(w, r, &in, 64<<10) {
		return
	}
	baseURL, err := validateLLMBaseURL(in.BaseURL)
	if err != nil {
		writeError(w, 400, "invalid_llm_config", err.Error())
		return
	}
	protocol, err := validateLLMProtocol(in.Protocol)
	if err != nil {
		writeError(w, 400, "invalid_llm_config", err.Error())
		return
	}
	model, err := validateLLMModel(in.Model)
	if err != nil {
		writeError(w, 400, "invalid_llm_config", err.Error())
		return
	}
	apiKey, err := validateLLMAPIKey(in.APIKey)
	if err != nil {
		writeError(w, 400, "invalid_llm_config", err.Error())
		return
	}
	if in.ClearAPIKey && apiKey != "" {
		writeError(w, 400, "invalid_llm_config", "Cannot set api_key and clear_api_key simultaneously")
		return
	}
	payload := llmConfigUpdateRequest{
		BaseURL:     baseURL,
		Protocol:    protocol,
		Model:       model,
		APIKey:      apiKey,
		ClearAPIKey: in.ClearAPIKey,
	}
	var summary LLMConfigSummary
	a.proxyHarnessLLM(w, r, "PUT", "/v1/llm-config", payload, 10*time.Second, &summary, apiKey)
}

func (a *API) testLLMSettings(w http.ResponseWriter, r *http.Request) {
	var in llmConfigTestRequest
	if !decode(w, r, &in, 64<<10) {
		return
	}
	payload := llmConfigTestRequest{}
	if in.BaseURL != "" {
		baseURL, err := validateLLMBaseURL(in.BaseURL)
		if err != nil {
			writeError(w, 400, "invalid_llm_config", err.Error())
			return
		}
		payload.BaseURL = baseURL
	}
	if in.Protocol != "" {
		protocol, err := validateLLMProtocol(in.Protocol)
		if err != nil {
			writeError(w, 400, "invalid_llm_config", err.Error())
			return
		}
		payload.Protocol = protocol
	}
	if in.Model != "" {
		model, err := validateLLMModel(in.Model)
		if err != nil {
			writeError(w, 400, "invalid_llm_config", err.Error())
			return
		}
		payload.Model = model
	}
	apiKey, err := validateLLMAPIKey(in.APIKey)
	if err != nil {
		writeError(w, 400, "invalid_llm_config", err.Error())
		return
	}
	payload.APIKey = apiKey
	var result LLMConfigTestResult
	a.proxyHarnessLLM(w, r, "POST", "/v1/llm-config/test", payload, 30*time.Second, &result, apiKey)
}
