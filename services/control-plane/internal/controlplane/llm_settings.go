package controlplane

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	maxLLMBaseURLChars = 2048
	maxLLMBaseURLBytes = 2048
	maxLLMModelChars   = 256
	maxLLMModelBytes   = 1024
	minLLMAPIKeyChars  = 4
	maxLLMAPIKeyChars  = 4096
	maxLLMAPIKeyBytes  = 4096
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

func allowPrivateLLMHosts() bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv("PI_ALLOW_PRIVATE_LLM_HOSTS")))
	return v == "1" || v == "true" || v == "yes"
}

func classifyLLMIP(addr netip.Addr) string {
	addr = addr.Unmap()
	if !addr.IsValid() {
		return "blocked"
	}
	if addr.Is4() {
		b := addr.As4()
		if b[0] == 0 {
			return "blocked"
		}
		if b[0] == 127 {
			return "loopback"
		}
		if b[0] == 169 && b[1] == 254 {
			return "blocked"
		}
		if b[0] == 100 && b[1] == 100 && b[2] == 100 && b[3] == 200 {
			return "blocked"
		}
		if b[0] >= 224 {
			return "blocked"
		}
		if b[0] == 10 || (b[0] == 172 && b[1] >= 16 && b[1] <= 31) || (b[0] == 192 && b[1] == 168) || (b[0] == 100 && b[1] >= 64 && b[1] <= 127) {
			return "private"
		}
		return "public"
	}
	b := addr.As16()
	if addr.IsUnspecified() {
		return "blocked"
	}
	if addr.IsLoopback() {
		return "loopback"
	}
	// IPv4-compatible ::x.y.z.w or NAT64 64:ff9b::/96
	isCompat := b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 0 && b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] == 0 && b[8] == 0 && b[9] == 0 && b[10] == 0 && b[11] == 0
	isNat64 := b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b && b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] == 0 && b[8] == 0 && b[9] == 0 && b[10] == 0 && b[11] == 0
	if isCompat || isNat64 {
		return classifyLLMIP(netip.AddrFrom4([4]byte{b[12], b[13], b[14], b[15]}))
	}
	// AWS IPv6 IMDS fd00:ec2::254
	if addr == netip.MustParseAddr("fd00:ec2::254") {
		return "blocked"
	}
	if addr.IsLinkLocalUnicast() || addr.IsLinkLocalMulticast() || addr.IsMulticast() {
		return "blocked"
	}
	if (b[0] & 0xfe) == 0xfc {
		return "private"
	}
	return "public"
}

func validateLLMTargetHost(u *url.URL) error {
	host := strings.TrimSuffix(strings.ToLower(strings.TrimSpace(u.Hostname())), ".")
	if host == "" || strings.Contains(host, "..") || strings.HasPrefix(host, "-") || strings.ContainsAny(host, " \t\r\n\\/@") {
		return errors.New("base_url host is invalid or disallowed")
	}
	switch host {
	case "metadata.google.internal", "metadata.goog", "metadata.azure.internal", "instance-data":
		return errors.New("base_url cloud metadata endpoints are blocked")
	}
	if strings.HasSuffix(host, ".metadata.google.internal") {
		return errors.New("base_url cloud metadata endpoints are blocked")
	}
	loopback := host == "localhost"
	if ip, err := netip.ParseAddr(host); err == nil {
		cls := classifyLLMIP(ip)
		switch cls {
		case "loopback":
			loopback = true
		case "blocked":
			return errors.New("base_url link-local, metadata, unspecified, or reserved IP targets are blocked")
		case "private":
			if !allowPrivateLLMHosts() {
				return errors.New("base_url private network hosts are blocked unless PI_ALLOW_PRIVATE_LLM_HOSTS=1 is set")
			}
		}
	} else if net.ParseIP(host) != nil {
		return errors.New("base_url IP target is invalid")
	}
	if !loopback && u.Port() != "" {
		port, err := strconv.Atoi(u.Port())
		if err != nil || port < 1 || port > 65535 {
			return errors.New("base_url port is invalid")
		}
		blockedNonLoopbackPort := (port < 1024 && port != 80 && port != 443) ||
			port == 2375 || port == 2376 || port == 3306 || port == 5432 || port == 6379 || port == 11211 || port == 27017
		if blockedNonLoopbackPort {
			return errors.New("base_url non-HTTP target port is blocked")
		}
	}
	return nil
}

func validateLLMBaseURL(raw string) (string, error) {
	if hasControlOrSpace(raw, false) {
		return "", errors.New("base_url must not contain control characters")
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || utf8.RuneCountInString(trimmed) > maxLLMBaseURLChars || len(trimmed) > maxLLMBaseURLBytes || hasControlOrSpace(trimmed, true) {
		return "", errors.New("base_url must be a valid HTTP(S) URL without control characters or whitespace")
	}
	u, err := url.Parse(trimmed)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil {
		return "", errors.New("base_url must be a valid http:// or https:// URL without embedded credentials")
	}
	if u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.ContainsAny(trimmed, "?#") {
		return "", errors.New("base_url must not contain query parameters or fragments")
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
	if err := validateLLMTargetHost(u); err != nil {
		return "", err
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
	if hasControlOrSpace(raw, false) {
		return "", errors.New("model must be 1–256 characters (max 1024 UTF-8 bytes) without control characters")
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || utf8.RuneCountInString(trimmed) > maxLLMModelChars || len(trimmed) > maxLLMModelBytes {
		return "", errors.New("model must be 1–256 characters (max 1024 UTF-8 bytes) without control characters")
	}
	return trimmed, nil
}

func validateLLMAPIKey(raw string) (string, error) {
	if raw == "" {
		return "", nil
	}
	if hasControlOrSpace(raw, false) {
		return "", errors.New("api_key contains invalid characters or exceeds length limit")
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", nil
	}
	runes := utf8.RuneCountInString(trimmed)
	if runes < minLLMAPIKeyChars || runes > maxLLMAPIKeyChars || len(trimmed) > maxLLMAPIKeyBytes {
		return "", errors.New("api_key must be 4–4096 characters without control characters")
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

func sanitizeSummaryBaseURL(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if idx := strings.IndexAny(trimmed, "?#"); idx >= 0 {
		return trimmed[:idx]
	}
	return trimmed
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
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		writeError(w, 502, "harness_redirect_blocked", "Harness returned an unexpected redirect")
		return
	}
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
	if summary, ok := out.(*LLMConfigSummary); ok {
		summary.BaseURL = sanitizeSummaryBaseURL(summary.BaseURL)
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
	if in.ClearAPIKey && strings.TrimSpace(in.APIKey) != "" {
		writeError(w, 400, "invalid_llm_config", "Cannot set api_key and clear_api_key simultaneously")
		return
	}
	apiKey, err := validateLLMAPIKey(in.APIKey)
	if err != nil {
		writeError(w, 400, "invalid_llm_config", err.Error())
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
