package controlplane

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/minimoster/photonpilot/packages/contracts"
)

const (
	workerScopeFull       = "full"
	workerScopeOpenSource = "open_source"
)

type workerScopeContextKey struct{}

func withWorkerScope(ctx context.Context, scope string) context.Context {
	return context.WithValue(ctx, workerScopeContextKey{}, scope)
}

func workerScopeFromContext(ctx context.Context) string {
	if v, ok := ctx.Value(workerScopeContextKey{}).(string); ok && v != "" {
		return v
	}
	return workerScopeFull
}

var (
	contractDigestValue = func() string {
		normalized := bytes.ReplaceAll(contracts.Guardrails, []byte("\r\n"), []byte("\n"))
		sum := sha256.Sum256(normalized)
		return hex.EncodeToString(sum[:])
	}()

	workerVersionPattern = regexp.MustCompile(`^v?(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$`)
	winDrivePathPattern  = regexp.MustCompile(`(?i)(?:^|[^a-z0-9_])[a-z]:[\\/]`)
	winUNCPathPattern    = regexp.MustCompile(`(?:^|[\s"'=(\[,;])\\\\(?:[A-Za-z0-9_.-]+\\|[?.]\\)`)
	licenseLeakPattern   = regexp.MustCompile(`(?i)\b(?:lm_license_file|ansyslmd_license_file|ansysli_servers|ansys_license|lumerical_python_path|lumerical_mapping_file|flexlm_license|lumapi)\b`)
)

// ContractDigest returns the canonical SHA-256 hex digest of packages/contracts/pdk-guardrails.v1.json
// with CRLF normalized to LF so Windows and POSIX/WSL2 workers agree byte-for-byte.
func ContractDigest() string {
	return contractDigestValue
}

func validWorkerVersion(v string) bool {
	if len(v) == 0 || len(v) > 80 {
		return false
	}
	m := workerVersionPattern.FindStringSubmatch(v)
	if m == nil {
		return false
	}
	major, err1 := strconv.Atoi(m[1])
	minor, err2 := strconv.Atoi(m[2])
	if err1 != nil || err2 != nil {
		return false
	}
	return major > 0 || (major == 0 && minor >= 3)
}

func validRuntimeKind(v string) bool {
	return member(v, "", "windows-native", "wsl2-linux", "linux", "macos", "container")
}

func validTiers(list []string) bool {
	for _, t := range list {
		if tierCost(t) == 0 {
			return false
		}
	}
	return true
}

func validStacks(list []string) bool {
	for _, st := range list {
		if !member(st, "soi_220nm", "sin_400nm", "custom") {
			return false
		}
	}
	return true
}

func validPacks(list []string) bool {
	for _, p := range list {
		if !member(p, packs...) {
			return false
		}
	}
	return true
}

func validBackends(list []string) bool {
	for _, b := range list {
		if !backendPattern.MatchString(b) {
			return false
		}
		if _, ok := pdk.Backends[BackendID(b)]; !ok {
			return false
		}
	}
	return true
}

func validMissingDependencies(m map[string][]string) bool {
	if len(m) > 32 {
		return false
	}
	for backend, deps := range m {
		if !backendPattern.MatchString(backend) {
			return false
		}
		if _, ok := pdk.Backends[BackendID(backend)]; !ok {
			return false
		}
		if len(deps) > 32 {
			return false
		}
		for _, dep := range deps {
			if !validText(dep) {
				return false
			}
		}
	}
	return true
}

func isCommercialBackend(id BackendID) bool {
	if id == "l2_lumerical_native" {
		return true
	}
	cap, ok := pdk.Backends[id]
	if !ok {
		return false
	}
	return cap.Provenance == "lumerical" || cap.Tier == "L2_high_fidelity_lumerical"
}

func isCommercialCapabilitySet(mode string, backends, tiers []string) bool {
	if mode == "lumerical" {
		return true
	}
	for _, t := range tiers {
		if t == "L2_high_fidelity_lumerical" {
			return true
		}
	}
	for _, b := range backends {
		if isCommercialBackend(BackendID(b)) {
			return true
		}
	}
	return false
}

func isRemoteOrOpenSource(scope string, w WorkerStatus) bool {
	if scope == workerScopeOpenSource || w.CredentialScope == workerScopeOpenSource {
		return true
	}
	if w.RuntimeKind == "wsl2-linux" {
		return true
	}
	return strings.Contains(strings.ToLower(w.Platform), "wsl")
}

func containsForbiddenRemoteString(s string) bool {
	if s == "" {
		return false
	}
	return winDrivePathPattern.MatchString(s) || winUNCPathPattern.MatchString(s) || licenseLeakPattern.MatchString(s)
}

func walkForbiddenRemote(v any) bool {
	switch x := v.(type) {
	case string:
		return containsForbiddenRemoteString(x)
	case []any:
		for _, item := range x {
			if walkForbiddenRemote(item) {
				return true
			}
		}
	case map[string]any:
		for k, val := range x {
			if containsForbiddenRemoteString(k) || walkForbiddenRemote(val) {
				return true
			}
		}
	}
	return false
}

func containsForbiddenRemoteValue(v any) bool {
	if v == nil {
		return false
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return true
	}
	var generic any
	if err := json.Unmarshal(raw, &generic); err != nil {
		return true
	}
	return walkForbiddenRemote(generic)
}

func resolveRequiredCapabilities(s Spec) (FrozenCapabilities, error) {
	if s.Version == "2.0" {
		backendID, err := resolveBackend(s)
		if err != nil {
			return FrozenCapabilities{}, err
		}
		stackID := "soi_220nm"
		if s.ProjectSource != nil && s.ProjectSource.StackID != "" {
			stackID = s.ProjectSource.StackID
		}
		return FrozenCapabilities{
			ExecutionMode:  s.ExecutionMode,
			Engine:         s.Engine,
			BackendID:      backendID,
			FidelityTier:   effectiveTier(s),
			StackID:        stackID,
			DevicePack:     s.DevicePack,
			ContractDigest: ContractDigest(),
		}, nil
	}
	if s.Version != "1.0" {
		return FrozenCapabilities{}, fmt.Errorf("unsupported spec version %q", s.Version)
	}
	tier := effectiveTier(s)
	backendID := BackendID("l0_analytic")
	switch {
	case s.ExecutionMode == "lumerical":
		backendID = "l2_lumerical_native"
	case tier == "L1_fast_physics":
		backendID = "l1_scipy_fdms"
	}
	return FrozenCapabilities{
		ExecutionMode:  s.ExecutionMode,
		Engine:         "fdtd",
		BackendID:      backendID,
		FidelityTier:   tier,
		StackID:        "soi_220nm",
		DevicePack:     "mzi_interferometer",
		ContractDigest: ContractDigest(),
	}, nil
}

type capabilityFilter struct {
	Engines             []string
	Backends            []string
	Tiers               []string
	Stacks              []string
	Packs               []string
	MissingDependencies map[string][]string
}

func matchExactCapabilities(w WorkerStatus, req FrozenCapabilities, narrow capabilityFilter) bool {
	if w.Mode != req.ExecutionMode {
		return false
	}
	if !constantEqual(w.ContractDigest, ContractDigest()) || !constantEqual(req.ContractDigest, ContractDigest()) {
		return false
	}
	if !validWorkerVersion(w.WorkerVersion) {
		return false
	}
	backendStr := string(req.BackendID)
	if !slices.Contains(w.Engines, req.Engine) ||
		!slices.Contains(w.Backends, backendStr) ||
		!slices.Contains(w.Tiers, req.FidelityTier) ||
		!slices.Contains(w.Stacks, req.StackID) ||
		!slices.Contains(w.Packs, req.DevicePack) {
		return false
	}
	if len(w.MissingDependencies[backendStr]) > 0 {
		return false
	}
	if narrow.Engines != nil && !slices.Contains(narrow.Engines, req.Engine) {
		return false
	}
	if narrow.Backends != nil && !slices.Contains(narrow.Backends, backendStr) {
		return false
	}
	if narrow.Tiers != nil && !slices.Contains(narrow.Tiers, req.FidelityTier) {
		return false
	}
	if narrow.Stacks != nil && !slices.Contains(narrow.Stacks, req.StackID) {
		return false
	}
	if narrow.Packs != nil && !slices.Contains(narrow.Packs, req.DevicePack) {
		return false
	}
	if len(narrow.MissingDependencies[backendStr]) > 0 {
		return false
	}
	return true
}

func countActiveLeases(s *State, workerID string, now time.Time) int {
	n := 0
	for runID, lease := range s.Leases {
		if lease.WorkerID != workerID || lease.Revoked {
			continue
		}
		if s.Runs[runID].Status != "running" {
			continue
		}
		if now.After(lease.ExpiresAt) || now.After(lease.Deadline) {
			continue
		}
		n++
	}
	return n
}

func runAssetsReadyForRemote(s *State, run Run) bool {
	if run.SourceAssetID != "" {
		if !validAssetFileID(run.SourceAssetID) {
			return false
		}
		asset, ok := s.Assets[run.SourceAssetID]
		if !ok || asset.ProjectID != run.ProjectID || !digestPattern.MatchString(asset.SHA256) {
			return false
		}
	}
	if run.Spec != nil {
		for _, ref := range run.Spec.UpstreamArtifacts {
			if !validAssetFileID(ref.AssetID) {
				return false
			}
			asset, ok := s.Assets[ref.AssetID]
			if !ok || asset.ProjectID != run.ProjectID || !digestPattern.MatchString(asset.SHA256) {
				return false
			}
			if ref.SHA256 != "" && !constantEqual(ref.SHA256, asset.SHA256) {
				return false
			}
		}
	}
	return true
}
