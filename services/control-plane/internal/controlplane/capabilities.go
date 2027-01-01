package controlplane

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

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

	// SemVer 2.0 pattern: major.minor.patch[-prerelease][+build], optional leading v.
	workerVersionPattern = regexp.MustCompile(`^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$`)
	winDrivePathPattern  = regexp.MustCompile(`(?i)(?:^|[^a-z0-9_])[a-z]:[\\/]`)
	winUNCPathPattern    = regexp.MustCompile(`\\\\(?:[A-Za-z0-9_.-]+\\|[?.]\\)`)
	licenseLeakPattern   = regexp.MustCompile(`(?i)\b(?:lm_license_file|ansyslmd_license_file|ansysli_servers|ansys_license(?:_file)?|lumerical_python_path|lumerical_mapping_file|flexlm_license(?:_file)?|lumapi)\b`)

	remoteAllowedTextKinds = map[string]bool{
		"sparam": true,
		"json":   true,
		"txt":    true,
		"csv":    true,
	}
)

// ContractDigest returns the canonical SHA-256 hex digest of packages/contracts/pdk-guardrails.v1.json
// with CRLF normalized to LF so Windows and POSIX/WSL2 workers agree byte-for-byte.
func ContractDigest() string {
	return contractDigestValue
}

func validSemVerPrerelease(pre string) bool {
	if pre == "" {
		return true
	}
	for _, ident := range strings.Split(pre, ".") {
		if ident == "" {
			return false
		}
		allDigits := true
		for i := 0; i < len(ident); i++ {
			if ident[i] < '0' || ident[i] > '9' {
				allDigits = false
				break
			}
		}
		if allDigits && len(ident) > 1 && ident[0] == '0' {
			return false
		}
	}
	return true
}

// validWorkerVersion enforces SemVer 2.0 >= 0.3.0 (rejecting pre-releases like 0.3.0-rc.1 < 0.3.0).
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
	patch, err3 := strconv.Atoi(m[3])
	pre := m[4]
	if err1 != nil || err2 != nil || err3 != nil || !validSemVerPrerelease(pre) {
		return false
	}
	if major > 0 {
		return true
	}
	if minor > 3 {
		return true
	}
	if minor < 3 {
		return false
	}
	// major == 0 && minor == 3:
	// patch > 0 (e.g. 0.3.1-rc.1) is > 0.3.0; patch == 0 requires no prerelease suffix.
	if patch > 0 {
		return true
	}
	return pre == ""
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

// validateRemoteAssetContent enforces host-path and license isolation on asset bodies
// exchanged with remote/WSL2/open-source workers. Only whitelisted text formats are allowed;
// unverified binary formats are rejected fail-closed.
func validateRemoteAssetContent(kind string, data []byte) error {
	kind = strings.ToLower(strings.TrimPrefix(strings.TrimSpace(kind), "."))
	if !remoteAllowedTextKinds[kind] {
		return fmt.Errorf("asset kind %q is not an allowed remote text format", kind)
	}
	if !utf8.Valid(data) || bytes.Contains(data, []byte{0}) {
		return fmt.Errorf("remote text asset contains non-UTF-8 or binary NUL bytes")
	}
	if containsForbiddenRemoteString(string(data)) {
		return fmt.Errorf("remote asset content contains forbidden host path or commercial license marker")
	}
	if kind == "json" {
		var parsed any
		if err := json.Unmarshal(data, &parsed); err != nil {
			return fmt.Errorf("remote json asset is not valid JSON")
		}
		if walkForbiddenRemote(parsed) {
			return fmt.Errorf("remote json asset contains forbidden host path or commercial license marker")
		}
	}
	return nil
}

// expectedV2SolverAdapter maps approval-frozen (engine, backend_id, fidelity_tier, execution_mode)
// to the single canonical solver_adapter identity emitted by the Python worker.
func expectedV2SolverAdapter(frozen FrozenCapabilities) (string, bool) {
	if !member(frozen.Engine, engines...) {
		return "", false
	}
	switch frozen.BackendID {
	case "l1_femwell":
		return "mode_fde_femwell", frozen.ExecutionMode == "demo" && frozen.FidelityTier == "L1_fast_physics" &&
			frozen.Engine == "mode_fde" && frozen.StackID == "soi_220nm" && frozen.DevicePack == "strip_waveguide"
	case "l0_analytic":
		if frozen.ExecutionMode != "demo" || frozen.FidelityTier != "L0_analytic" {
			return "", false
		}
		return frozen.Engine + "_analytic_demo", true
	case "l1_sax_jax":
		if frozen.ExecutionMode != "demo" || frozen.FidelityTier != "L1_fast_physics" || frozen.Engine != "interconnect" ||
			frozen.StackID != "soi_220nm" || frozen.DevicePack != "interconnect_circuit" {
			return "", false
		}
		return "interconnect_sax_jax", true
	case "l1_scipy_fdms":
		if frozen.ExecutionMode != "demo" || frozen.FidelityTier != "L1_fast_physics" {
			return "", false
		}
		if frozen.Engine == "interconnect" {
			return "interconnect_l1_network", true
		}
		if frozen.Engine == "heat" {
			return "", false
		}
		return frozen.Engine + "_l1_fdms", true
	case "l1_scipy_fvm":
		if frozen.ExecutionMode != "demo" || frozen.FidelityTier != "L1_fast_physics" || frozen.Engine != "heat" {
			return "", false
		}
		return "l1-fdms-tmm", true
	case "l2_lumerical_native":
		if frozen.ExecutionMode != "lumerical" || frozen.FidelityTier != "L2_high_fidelity_lumerical" {
			return "", false
		}
		return frozen.Engine + "_lumerical", true
	default:
		return "", false
	}
}

func validSolverAdapterForFrozen(specVersion string, frozen FrozenCapabilities, result Result) bool {
	if specVersion == "2.0" {
		want, ok := expectedV2SolverAdapter(frozen)
		return ok && result.SolverAdapter != "" && result.SolverAdapter == want
	}
	// Spec v1.0 legacy adapter checks.
	if frozen.FidelityTier == "L1_fast_physics" {
		return result.SolverAdapter == "l1-fdms-tmm"
	}
	if frozen.ExecutionMode == "demo" {
		if result.Provenance == "compact-physics-l0" {
			return result.SolverAdapter == "compact_mzi_v1"
		}
		return result.SolverAdapter == ""
	}
	return result.SolverAdapter == "" || result.SolverAdapter == "fdtd_lumerical" || result.SolverAdapter == "lumerical"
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
	if req.BackendID == "l1_femwell" && (w.CredentialScope != workerScopeOpenSource ||
		!member(w.RuntimeKind, "linux", "wsl2-linux") || !member(w.Platform, "linux", "linux-wsl2", "wsl2-linux")) {
		return false
	}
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

func (a *API) verifyAssetOnDisk(asset Asset, remoteCheck bool) error {
	if !validAssetFileID(asset.ID) || !digestPattern.MatchString(asset.SHA256) {
		return fmt.Errorf("invalid asset identity or digest")
	}
	f, _, err := a.openAssetFile(asset.ID)
	if err != nil {
		return err
	}
	defer f.Close()
	if remoteCheck {
		limit := a.Config.MaxAssetBytes
		if limit <= 0 {
			limit = 256 << 20
		}
		data, err := io.ReadAll(io.LimitReader(f, limit+1))
		if err != nil {
			return err
		}
		if int64(len(data)) > limit {
			return fmt.Errorf("asset exceeds MAX_ASSET_BYTES")
		}
		sum := sha256.Sum256(data)
		if !constantEqual(hex.EncodeToString(sum[:]), asset.SHA256) {
			return fmt.Errorf("asset digest mismatch on disk")
		}
		return validateRemoteAssetContent(asset.Kind, data)
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if !constantEqual(hex.EncodeToString(h.Sum(nil)), asset.SHA256) {
		return fmt.Errorf("asset digest mismatch on disk")
	}
	return nil
}

// Bind the offline MZI before examining any worker-supplied samples.
func (a *API) bindMZICoupler(state *State, project string, spec *Spec) error {
	if spec.Engine != "interconnect" || spec.ExecutionMode != "demo" || spec.SolverBackend == "l1_sax_jax" || spec.ProjectSource == nil || spec.ProjectSource.BuilderID != "thermo_optic_mzi_switch" {
		return nil
	}
	found := false
	for _, ref := range spec.UpstreamArtifacts {
		if ref.Role != "sparam_compact_model" {
			continue
		}
		asset, ok := state.Assets[ref.AssetID]
		if found || !ok || asset.ID != ref.AssetID || asset.ProjectID != project || asset.Kind != artifactKinds[ref.Role] || !constantEqual(asset.SHA256, ref.SHA256) {
			return fmt.Errorf("invalid MZI coupler binding")
		}
		found = true
		f, _, err := a.openAssetFile(asset.ID)
		if err != nil {
			return fmt.Errorf("unavailable MZI coupler")
		}
		defer f.Close()
		h := sha256.New()
		scanner := bufio.NewScanner(io.TeeReader(f, h))
		var ports []string
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if !strings.HasPrefix(line, "#") {
				continue
			}
			key, value, ok := strings.Cut(line[1:], ":")
			if !ok || strings.TrimSpace(key) != "ports" {
				continue
			}
			if ports != nil {
				return fmt.Errorf("duplicate MZI ports")
			}
			ports = strings.Split(value, ",")
			for i, p := range ports {
				ports[i] = strings.TrimSpace(p)
			}
		}
		if scanner.Err() != nil || !constantEqual(hex.EncodeToString(h.Sum(nil)), ref.SHA256) {
			return fmt.Errorf("invalid MZI coupler digest")
		}
		// Export order follows the approved monitor mapping. Compare named ports.
		if len(ports) == 4 && ports[0] == "p1" {
			slices.Sort(ports[1:])
		}
		spec.fourPortCoupler = slices.Equal(ports, []string{"p1", "p2", "p3", "p4"})
		if !spec.fourPortCoupler && !slices.Equal(ports, []string{"p1", "p2", "p3"}) {
			return fmt.Errorf("invalid MZI coupler ports")
		}
	}
	return nil
}

// pinUpstreamArtifactDigests validates every upstream artifact reference against the
// store and on-disk file digest, filling any omitted sha256 on a cloned slice so the
// caller's pre-approval spec is never mutated in place.
func (a *API) pinUpstreamArtifactDigests(s *State, run Run, spec *Spec) error {
	if spec == nil || len(spec.UpstreamArtifacts) == 0 {
		return nil
	}
	cloned := append([]Artifact(nil), spec.UpstreamArtifacts...)
	for i := range cloned {
		ref := &cloned[i]
		asset, ok := s.Assets[ref.AssetID]
		if !ok || asset.ProjectID != run.ProjectID || asset.Kind != artifactKinds[ref.Role] || !digestPattern.MatchString(asset.SHA256) {
			return fmt.Errorf("invalid upstream artifact ownership, type or digest")
		}
		if ref.SHA256 != "" && !constantEqual(ref.SHA256, asset.SHA256) {
			return fmt.Errorf("upstream artifact digest does not match stored asset")
		}
		if err := a.verifyAssetOnDisk(asset, false); err != nil {
			return fmt.Errorf("upstream artifact integrity check failed: %w", err)
		}
		if ref.SHA256 == "" {
			ref.SHA256 = asset.SHA256
		}
	}
	spec.UpstreamArtifacts = cloned
	return nil
}

func (a *API) runAssetsReadyForRemote(s *State, run Run) bool {
	if run.SourceAssetID != "" {
		asset, ok := s.Assets[run.SourceAssetID]
		if !ok || asset.ProjectID != run.ProjectID || a.verifyAssetOnDisk(asset, true) != nil {
			return false
		}
	}
	if run.Spec != nil {
		for _, ref := range run.Spec.UpstreamArtifacts {
			if !validAssetFileID(ref.AssetID) || !digestPattern.MatchString(ref.SHA256) {
				return false
			}
			asset, ok := s.Assets[ref.AssetID]
			if !ok || asset.ProjectID != run.ProjectID || !constantEqual(ref.SHA256, asset.SHA256) {
				return false
			}
			if a.verifyAssetOnDisk(asset, true) != nil {
				return false
			}
		}
	}
	return true
}
