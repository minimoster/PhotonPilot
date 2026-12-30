package controlplane

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

func decodeNoNullFields(w http.ResponseWriter, r *http.Request, v any, limit int64) bool {
	reject := func(err error, message string) bool {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeError(w, http.StatusRequestEntityTooLarge, "invalid_json", "JSON body exceeds size limit")
		} else {
			writeError(w, 400, "invalid_json", message)
		}
		return false
	}
	if r.ContentLength > limit {
		return reject(&http.MaxBytesError{Limit: limit}, "")
	}
	r.Body = http.MaxBytesReader(w, r.Body, limit)
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return reject(err, "Invalid or oversized JSON body: "+err.Error())
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return reject(err, "Invalid or oversized JSON body: "+err.Error())
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return reject(err, "Expected one JSON value")
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return reject(err, "Expected a JSON object")
	}
	for k, val := range fields {
		if bytes.Equal(bytes.TrimSpace(val), []byte("null")) {
			writeError(w, 400, "invalid_worker", "Explicit null value is not permitted for field "+k)
			return false
		}
	}
	return true
}

type workerAuth struct {
	WorkerID   string `json:"worker_id"`
	LeaseID    string `json:"lease_id,omitempty"`
	LeaseToken string `json:"lease_token"`
}

func (a *API) workerHeartbeatTTL() time.Duration {
	if a.Config.WorkerHeartbeatTTL > 0 {
		return a.Config.WorkerHeartbeatTTL
	}
	return a.Config.LeaseDuration
}

func (a *API) registerWorker(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		Engines             []string            `json:"engines"`
		Backends            []string            `json:"backends"`
		Tiers               []string            `json:"tiers"`
		Stacks              []string            `json:"stacks"`
		Packs               []string            `json:"packs"`
		WorkerVersion       string              `json:"worker_version"`
		ContractDigest      string              `json:"contract_digest"`
		MaxConcurrency      int                 `json:"max_concurrency"`
		ActiveJobs          *int                `json:"active_jobs"`
		ExternalActiveJobs  *int                `json:"external_active_jobs"`
		MissingDependencies map[string][]string `json:"missing_dependencies"`
		RuntimeKind         string              `json:"runtime_kind"`
		Platform            string              `json:"platform"`
		ID                  string              `json:"id"`
		Name                string              `json:"name"`
		Mode                string              `json:"mode"`
	}
	if !decodeNoNullFields(w, r, &in, 32768) {
		return
	}
	in.WorkerVersion = strings.TrimSpace(in.WorkerVersion)
	in.ContractDigest = strings.ToLower(strings.TrimSpace(in.ContractDigest))
	in.RuntimeKind = strings.TrimSpace(in.RuntimeKind)
	in.Platform = strings.TrimSpace(in.Platform)
	if !validEngines(in.Engines) || !validBackends(in.Backends) || !validTiers(in.Tiers) ||
		!validStacks(in.Stacks) || !validPacks(in.Packs) || !validMissingDependencies(in.MissingDependencies) ||
		!validRuntimeKind(in.RuntimeKind) || len(in.Platform) > 120 ||
		strings.TrimSpace(in.ID) == "" || len(in.ID) > 120 ||
		strings.TrimSpace(in.Name) == "" || len(in.Name) > 200 ||
		!member(in.Mode, "demo", "lumerical") ||
		in.WorkerVersion == "" || len(in.WorkerVersion) > 80 ||
		(in.ContractDigest != "" && !digestPattern.MatchString(in.ContractDigest)) ||
		in.MaxConcurrency < 0 || in.MaxConcurrency > 256 ||
		(in.ActiveJobs != nil && (*in.ActiveJobs < 0 || *in.ActiveJobs > 256)) ||
		(in.ExternalActiveJobs != nil && (*in.ExternalActiveJobs < 0 || *in.ExternalActiveJobs > 256)) {
		writeError(w, 400, "invalid_worker", "Valid worker id, name, mode, version, contract_digest and capabilities are required")
		return
	}
	if scope == workerScopeOpenSource && isCommercialCapabilitySet(in.Mode, in.Backends, in.Tiers) {
		writeError(w, 403, "forbidden_scope", "Open-source worker credentials cannot register commercial Lumerical capabilities")
		return
	}
	now := time.Now().UTC()
	out := WorkerStatus{
		Engines:             in.Engines,
		Backends:            in.Backends,
		Tiers:               in.Tiers,
		Stacks:              in.Stacks,
		Packs:               in.Packs,
		WorkerVersion:       in.WorkerVersion,
		ContractDigest:      in.ContractDigest,
		MaxConcurrency:      in.MaxConcurrency,
		MissingDependencies: in.MissingDependencies,
		RuntimeKind:         in.RuntimeKind,
		Platform:            in.Platform,
		CredentialScope:     scope,
		ID:                  in.ID,
		Name:                in.Name,
		Mode:                in.Mode,
		Status:              "idle",
		LastSeen:            now,
	}
	if isRemoteOrOpenSource(scope, out) && containsForbiddenRemoteValue(in) {
		writeError(w, 400, "forbidden_host_path", "Remote or open-source worker registration cannot contain host paths or commercial license markers")
		return
	}
	err := a.Store.Update(func(s *State) error {
		if existing, ok := s.Workers[in.ID]; ok && existing.CredentialScope != "" && existing.CredentialScope != scope {
			return httpError{403, "forbidden_scope", "Worker ID is bound to a different credential scope"}
		}
		for id, lease := range s.Leases {
			if lease.WorkerID == in.ID && !lease.Revoked && s.Runs[id].Status == "running" {
				if s.Runs[id].ExecutionMode != in.Mode {
					return conflict("Worker has an active run in another mode")
				}
			}
		}
		held := countActiveLeases(s, in.ID, now)
		if in.ActiveJobs != nil && in.ExternalActiveJobs != nil {
			if *in.ActiveJobs < *in.ExternalActiveJobs || *in.ActiveJobs != held+*in.ExternalActiveJobs {
				return httpError{400, "invalid_worker", "Contradictory active_jobs and external_active_jobs in registration"}
			}
		}
		ext := 0
		if in.ExternalActiveJobs != nil {
			ext = *in.ExternalActiveJobs
		} else if in.ActiveJobs != nil {
			if reportedExt := *in.ActiveJobs - held; reportedExt > 0 {
				ext = reportedExt
			}
		}
		out.ExternalActiveJobs = ext
		out.ActiveJobs = held + ext
		if out.ActiveJobs > 0 {
			out.Status = "busy"
		}
		s.Workers[in.ID] = out
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	writeJSON(w, 200, out)
}

func (a *API) workerHeartbeat(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		WorkerID            string              `json:"worker_id"`
		Engines             []string            `json:"engines,omitempty"`
		Backends            []string            `json:"backends,omitempty"`
		Tiers               []string            `json:"tiers,omitempty"`
		Stacks              []string            `json:"stacks,omitempty"`
		Packs               []string            `json:"packs,omitempty"`
		WorkerVersion       *string             `json:"worker_version,omitempty"`
		ContractDigest      *string             `json:"contract_digest,omitempty"`
		MaxConcurrency      *int                `json:"max_concurrency,omitempty"`
		ActiveJobs          *int                `json:"active_jobs,omitempty"`
		ExternalActiveJobs  *int                `json:"external_active_jobs,omitempty"`
		MissingDependencies map[string][]string `json:"missing_dependencies,omitempty"`
		RuntimeKind         *string             `json:"runtime_kind,omitempty"`
		Platform            *string             `json:"platform,omitempty"`
	}
	if !decodeNoNullFields(w, r, &in, 32768) {
		return
	}
	var parsedVer, parsedDigest, parsedRuntime, parsedPlatform string
	if in.WorkerVersion != nil {
		parsedVer = strings.TrimSpace(*in.WorkerVersion)
		if !validWorkerVersion(parsedVer) {
			writeError(w, 400, "invalid_worker", "Invalid or unsupported worker_version in heartbeat")
			return
		}
	}
	if in.ContractDigest != nil {
		parsedDigest = strings.ToLower(strings.TrimSpace(*in.ContractDigest))
		if !digestPattern.MatchString(parsedDigest) {
			writeError(w, 400, "invalid_worker", "Invalid contract_digest in heartbeat")
			return
		}
	}
	if in.RuntimeKind != nil {
		parsedRuntime = strings.TrimSpace(*in.RuntimeKind)
		if !validRuntimeKind(parsedRuntime) {
			writeError(w, 400, "invalid_worker", "Invalid runtime_kind in heartbeat")
			return
		}
	}
	if in.Platform != nil {
		parsedPlatform = strings.TrimSpace(*in.Platform)
		if len(parsedPlatform) > 120 {
			writeError(w, 400, "invalid_worker", "Invalid platform in heartbeat")
			return
		}
	}
	if strings.TrimSpace(in.WorkerID) == "" ||
		!validEngines(in.Engines) || !validBackends(in.Backends) || !validTiers(in.Tiers) ||
		!validStacks(in.Stacks) || !validPacks(in.Packs) || !validMissingDependencies(in.MissingDependencies) ||
		(in.MaxConcurrency != nil && (*in.MaxConcurrency < 0 || *in.MaxConcurrency > 256)) ||
		(in.ActiveJobs != nil && (*in.ActiveJobs < 0 || *in.ActiveJobs > 256)) ||
		(in.ExternalActiveJobs != nil && (*in.ExternalActiveJobs < 0 || *in.ExternalActiveJobs > 256)) {
		writeError(w, 400, "invalid_worker", "Invalid worker heartbeat payload")
		return
	}
	if scope == workerScopeOpenSource && isCommercialCapabilitySet("", in.Backends, in.Tiers) {
		writeError(w, 403, "forbidden_scope", "Open-source worker credentials cannot advertise commercial Lumerical capabilities")
		return
	}
	var out WorkerStatus
	err := a.Store.Update(func(s *State) error {
		worker, ok := s.Workers[in.WorkerID]
		if !ok {
			return httpError{400, "worker_not_registered", "Register this worker first"}
		}
		if worker.CredentialScope != "" && worker.CredentialScope != scope {
			return httpError{403, "forbidden_scope", "Worker ID is bound to a different credential scope"}
		}
		if isRemoteOrOpenSource(scope, worker) && containsForbiddenRemoteValue(in) {
			return httpError{400, "forbidden_host_path", "Remote or open-source worker heartbeat cannot contain host paths or commercial license markers"}
		}
		now := time.Now().UTC()
		if in.Engines != nil {
			worker.Engines = in.Engines
		}
		if in.Backends != nil {
			worker.Backends = in.Backends
		}
		if in.Tiers != nil {
			worker.Tiers = in.Tiers
		}
		if in.Stacks != nil {
			worker.Stacks = in.Stacks
		}
		if in.Packs != nil {
			worker.Packs = in.Packs
		}
		if in.WorkerVersion != nil {
			worker.WorkerVersion = parsedVer
		}
		if in.ContractDigest != nil {
			worker.ContractDigest = parsedDigest
		}
		if in.MaxConcurrency != nil {
			worker.MaxConcurrency = *in.MaxConcurrency
		}
		if in.MissingDependencies != nil {
			worker.MissingDependencies = in.MissingDependencies
		}
		if in.RuntimeKind != nil {
			worker.RuntimeKind = parsedRuntime
		}
		if in.Platform != nil {
			worker.Platform = parsedPlatform
		}
		held := countActiveLeases(s, worker.ID, now)
		if in.ActiveJobs != nil && in.ExternalActiveJobs != nil {
			if *in.ActiveJobs < *in.ExternalActiveJobs || *in.ActiveJobs != held+*in.ExternalActiveJobs {
				return httpError{400, "invalid_worker", "Contradictory active_jobs and external_active_jobs in heartbeat"}
			}
		}
		if in.ExternalActiveJobs != nil {
			worker.ExternalActiveJobs = *in.ExternalActiveJobs
		} else if in.ActiveJobs != nil {
			ext := *in.ActiveJobs - held
			if ext < 0 {
				ext = 0
			}
			worker.ExternalActiveJobs = ext
		}
		worker.ActiveJobs = held + worker.ExternalActiveJobs
		worker.LastSeen = now
		if worker.ActiveJobs > 0 {
			worker.Status = "busy"
		} else {
			worker.Status = "idle"
		}
		s.Workers[worker.ID] = worker
		out = worker
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	writeJSON(w, 200, out)
}

func (a *API) claim(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		Engines             []string            `json:"engines"`
		Backends            []string            `json:"backends"`
		Tiers               []string            `json:"tiers"`
		Stacks              []string            `json:"stacks"`
		Packs               []string            `json:"packs"`
		WorkerVersion       string              `json:"worker_version"`
		ContractDigest      string              `json:"contract_digest"`
		MaxConcurrency      *int                `json:"max_concurrency"`
		ActiveJobs          *int                `json:"active_jobs"`
		ExternalActiveJobs  *int                `json:"external_active_jobs"`
		MissingDependencies map[string][]string `json:"missing_dependencies"`
		WorkerID            string              `json:"worker_id"`
		Mode                string              `json:"mode"`
	}
	if !decodeNoNullFields(w, r, &in, 32768) {
		return
	}
	in.WorkerVersion = strings.TrimSpace(in.WorkerVersion)
	in.ContractDigest = strings.ToLower(strings.TrimSpace(in.ContractDigest))
	if !validEngines(in.Engines) || !validBackends(in.Backends) || !validTiers(in.Tiers) ||
		!validStacks(in.Stacks) || !validPacks(in.Packs) || !validMissingDependencies(in.MissingDependencies) ||
		(in.ContractDigest != "" && !digestPattern.MatchString(in.ContractDigest)) ||
		(in.MaxConcurrency != nil && (*in.MaxConcurrency < 0 || *in.MaxConcurrency > 256)) ||
		(in.ActiveJobs != nil && (*in.ActiveJobs < 0 || *in.ActiveJobs > 256)) ||
		(in.ExternalActiveJobs != nil && (*in.ExternalActiveJobs < 0 || *in.ExternalActiveJobs > 256)) {
		writeError(w, 400, "invalid_engine", "Invalid capability filter in claim request")
		return
	}
	if scope == workerScopeOpenSource && isCommercialCapabilitySet(in.Mode, in.Backends, in.Tiers) {
		writeError(w, 403, "forbidden_scope", "Open-source worker credentials cannot claim commercial Lumerical runs")
		return
	}
	narrow := capabilityFilter{
		Engines:             in.Engines,
		Backends:            in.Backends,
		Tiers:               in.Tiers,
		Stacks:              in.Stacks,
		Packs:               in.Packs,
		MissingDependencies: in.MissingDependencies,
	}
	var claimed *Run
	leaseID := ""
	token := ""
	var leaseExpiresAt time.Time
	err := a.Store.Update(func(s *State) error {
		worker, ok := s.Workers[in.WorkerID]
		if !ok {
			return httpError{400, "worker_not_registered", "Register this worker first"}
		}
		if worker.CredentialScope != "" && worker.CredentialScope != scope {
			return httpError{403, "forbidden_scope", "Worker ID is bound to a different credential scope"}
		}
		if scope == workerScopeOpenSource && isCommercialCapabilitySet(worker.Mode, worker.Backends, worker.Tiers) {
			return httpError{403, "forbidden_scope", "Open-source worker credentials cannot claim commercial Lumerical runs"}
		}
		if worker.Mode != in.Mode {
			return httpError{400, "worker_mode_mismatch", "Claim mode does not match registration"}
		}
		remoteRestricted := isRemoteOrOpenSource(scope, worker)
		if remoteRestricted && containsForbiddenRemoteValue(in) {
			return httpError{400, "forbidden_host_path", "Remote or open-source worker claim cannot contain host paths or commercial license markers"}
		}
		now := time.Now().UTC()
		held := countActiveLeases(s, worker.ID, now)
		if in.ActiveJobs != nil && in.ExternalActiveJobs != nil {
			if *in.ActiveJobs < *in.ExternalActiveJobs || *in.ActiveJobs != held+*in.ExternalActiveJobs {
				return httpError{400, "invalid_worker", "Contradictory active_jobs and external_active_jobs in claim"}
			}
		}
		// Enforce heartbeat freshness before updating LastSeen: stale workers must re-register/heartbeat first.
		if worker.LastSeen.IsZero() || now.Sub(worker.LastSeen) > a.workerHeartbeatTTL() {
			worker.Status = "offline"
			worker.ActiveJobs = held + worker.ExternalActiveJobs
			s.Workers[worker.ID] = worker
			return nil
		}
		worker.LastSeen = now
		maxConc := worker.MaxConcurrency
		if in.MaxConcurrency != nil && *in.MaxConcurrency < maxConc {
			maxConc = *in.MaxConcurrency
		}
		ext := worker.ExternalActiveJobs
		if in.ExternalActiveJobs != nil && *in.ExternalActiveJobs > ext {
			ext = *in.ExternalActiveJobs
		}
		if in.ActiveJobs != nil && *in.ActiveJobs-held > ext {
			ext = *in.ActiveJobs - held
		}
		effectiveActive := held + ext
		if maxConc <= 0 || effectiveActive >= maxConc {
			worker.ExternalActiveJobs = ext
			worker.ActiveJobs = effectiveActive
			if effectiveActive > 0 {
				worker.Status = "busy"
			} else {
				worker.Status = "idle"
			}
			s.Workers[worker.ID] = worker
			return nil
		}
		if !validWorkerVersion(worker.WorkerVersion) ||
			(in.WorkerVersion != "" && (!validWorkerVersion(in.WorkerVersion) || in.WorkerVersion != worker.WorkerVersion)) ||
			!constantEqual(worker.ContractDigest, ContractDigest()) ||
			(in.ContractDigest != "" && !constantEqual(in.ContractDigest, ContractDigest())) {
			worker.ExternalActiveJobs = ext
			worker.ActiveJobs = effectiveActive
			if effectiveActive > 0 {
				worker.Status = "busy"
			} else {
				worker.Status = "idle"
			}
			s.Workers[worker.ID] = worker
			return nil
		}
		candidates := []Run{}
		for _, run := range s.Runs {
			if run.Status != "queued" || run.Spec == nil || run.RequiredCapabilities == nil {
				continue
			}
			req := *run.RequiredCapabilities
			if run.ExecutionMode != in.Mode || req.ExecutionMode != in.Mode {
				continue
			}
			if scope == workerScopeOpenSource && (req.ExecutionMode == "lumerical" || req.FidelityTier == "L2_high_fidelity_lumerical" || isCommercialBackend(req.BackendID)) {
				continue
			}
			if !matchExactCapabilities(worker, req, narrow) {
				continue
			}
			if remoteRestricted {
				if containsForbiddenRemoteValue(run) || !a.runAssetsReadyForRemote(s, run) {
					continue
				}
			}
			candidates = append(candidates, run)
		}
		sort.Slice(candidates, func(i, j int) bool {
			if !candidates[i].CreatedAt.Equal(candidates[j].CreatedAt) {
				return candidates[i].CreatedAt.Before(candidates[j].CreatedAt)
			}
			return candidates[i].ID < candidates[j].ID
		})
		if len(candidates) == 0 {
			worker.ExternalActiveJobs = ext
			worker.ActiveJobs = effectiveActive
			if effectiveActive > 0 {
				worker.Status = "busy"
			} else {
				worker.Status = "idle"
			}
			s.Workers[worker.ID] = worker
			return nil
		}
		run := candidates[0]
		run.Status = "running"
		run.UpdatedAt = now
		s.Runs[run.ID] = run
		leaseID = newID("lid")
		token = newID("lease")
		deadline := now.Add(time.Duration(run.Budget.TimeoutSeconds) * time.Second)
		expires := now.Add(a.Config.LeaseDuration)
		if expires.After(deadline) {
			expires = deadline
		}
		leaseExpiresAt = expires
		s.Leases[run.ID] = Lease{ID: leaseID, WorkerID: in.WorkerID, Token: token, ExpiresAt: expires, Deadline: deadline}
		worker.ExternalActiveJobs = ext
		worker.ActiveJobs = held + 1 + ext
		worker.Status = "busy"
		s.Workers[worker.ID] = worker
		addEvent(s, run.ID, "started", "Worker claimed the validated experiment", map[string]string{
			"worker_id":     worker.ID,
			"mode":          worker.Mode,
			"lease_id":      leaseID,
			"backend_id":    string(run.RequiredCapabilities.BackendID),
			"fidelity_tier": run.RequiredCapabilities.FidelityTier,
		})
		claimed = &run
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	out := map[string]any{"run": claimed}
	if token != "" {
		out["lease_id"] = leaseID
		out["lease_token"] = token
		out["lease_expires_at"] = leaseExpiresAt
	}
	writeJSON(w, 200, out)
}

func checkLease(s *State, id string, auth workerAuth, scope string, active bool) (Run, Lease, error) {
	run, ok := s.Runs[id]
	if !ok {
		return Run{}, Lease{}, notFound()
	}
	lease, ok := s.Leases[id]
	if !ok || auth.WorkerID == "" || auth.LeaseToken == "" || lease.WorkerID != auth.WorkerID || !constantEqual(lease.Token, auth.LeaseToken) {
		return Run{}, Lease{}, httpError{403, "invalid_lease", "Lease does not belong to this worker"}
	}
	if lease.ID != "" && auth.LeaseID != lease.ID {
		return Run{}, Lease{}, httpError{409, "invalid_lease", "Active lease requires matching lease_id"}
	}
	if scope != "" {
		if worker, exists := s.Workers[lease.WorkerID]; exists && worker.CredentialScope != "" && worker.CredentialScope != scope {
			return Run{}, Lease{}, httpError{403, "forbidden_scope", "Credential scope does not match lease owner"}
		}
		if scope == workerScopeOpenSource && (run.ExecutionMode == "lumerical" || (run.RequiredCapabilities != nil && isCommercialBackend(run.RequiredCapabilities.BackendID))) {
			return Run{}, Lease{}, httpError{403, "forbidden_scope", "Open-source worker credentials cannot access commercial Lumerical runs"}
		}
	}
	if lease.Revoked {
		return Run{}, Lease{}, httpError{409, "lease_revoked", "Worker lease has been revoked or reclaimed"}
	}
	now := time.Now().UTC()
	if now.After(lease.ExpiresAt) || now.After(lease.Deadline) {
		return Run{}, Lease{}, httpError{409, "lease_expired", "Worker lease or run time budget expired"}
	}
	if active && run.Status != "running" {
		return Run{}, Lease{}, conflict("Run is no longer running")
	}
	return run, lease, nil
}

func (a *API) heartbeat(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		workerAuth
		Message string `json:"message"`
	}
	if !decode(w, r, &in, 16384) {
		return
	}
	cancelled := false
	renewed := false
	var leaseExpiresAt time.Time
	err := a.Store.Update(func(s *State) error {
		run, lease, err := checkLease(s, r.PathValue("id"), in.workerAuth, scope, false)
		if err != nil {
			return err
		}
		// Post-cancel heartbeat is an explicit stop notification: return 200 cancelled=true
		// without extending the lease; all other write/download endpoints return 409.
		if run.Status == "cancelled" {
			cancelled = true
			renewed = false
			return nil
		}
		if _, _, err = checkLease(s, run.ID, in.workerAuth, scope, true); err != nil {
			return err
		}
		worker := s.Workers[in.WorkerID]
		if isRemoteOrOpenSource(scope, worker) && containsForbiddenRemoteString(in.Message) {
			return httpError{400, "forbidden_host_path", "Remote or open-source worker heartbeat message cannot contain host paths or license markers"}
		}
		now := time.Now().UTC()
		lease.ExpiresAt = now.Add(a.Config.LeaseDuration)
		if lease.ExpiresAt.After(lease.Deadline) {
			lease.ExpiresAt = lease.Deadline
		}
		leaseExpiresAt = lease.ExpiresAt
		renewed = true
		s.Leases[run.ID] = lease
		worker.LastSeen = now
		worker.ActiveJobs = countActiveLeases(s, worker.ID, now) + worker.ExternalActiveJobs
		if worker.ActiveJobs > 0 {
			worker.Status = "busy"
		}
		s.Workers[worker.ID] = worker
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	resp := map[string]any{"cancelled": cancelled, "renewed": renewed}
	if !leaseExpiresAt.IsZero() {
		resp["lease_expires_at"] = leaseExpiresAt
	}
	writeJSON(w, 200, resp)
}

func (a *API) workerEvent(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		workerAuth
		Type    string `json:"type"`
		Message string `json:"message"`
		Data    any    `json:"data"`
	}
	if !decode(w, r, &in, 65536) {
		return
	}
	if !member(in.Type, "progress", "warning", "diagnostic") || len(in.Message) > 4000 {
		writeError(w, 400, "invalid_event", "Worker events must be progress, warning or diagnostic")
		return
	}
	var event Event
	err := a.Store.Update(func(s *State) error {
		_, lease, err := checkLease(s, r.PathValue("id"), in.workerAuth, scope, true)
		if err != nil {
			return err
		}
		if isRemoteOrOpenSource(scope, s.Workers[lease.WorkerID]) && containsForbiddenRemoteValue(in) {
			return httpError{400, "forbidden_host_path", "Remote or open-source worker event cannot contain host paths or license markers"}
		}
		event = addEvent(s, r.PathValue("id"), in.Type, in.Message, in.Data)
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	writeJSON(w, 201, event)
}

func (a *API) complete(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		workerAuth
		BackendID     BackendID   `json:"backend_id,omitempty"`
		FidelityTier  string      `json:"fidelity_tier,omitempty"`
		ExecutionMode string      `json:"execution_mode,omitempty"`
		Engine        string      `json:"engine,omitempty"`
		Diagnostic    *Diagnostic `json:"diagnostic,omitempty"`
		Result        Result      `json:"result"`
	}
	if !decode(w, r, &in, 24<<20) {
		return
	}
	if !in.Diagnostic.valid() || in.Diagnostic != nil && in.Diagnostic.Layer != "worker" {
		writeError(w, 400, "invalid_diagnostic", "Invalid worker diagnostic")
		return
	}
	var out Run
	err := a.Store.Update(func(s *State) error {
		run, lease, err := checkLease(s, r.PathValue("id"), in.workerAuth, scope, false)
		if err != nil {
			return err
		}
		if run.Status == "completed" {
			out = run
			return nil
		}
		if _, _, err = checkLease(s, run.ID, in.workerAuth, scope, true); err != nil {
			return err
		}
		if isRemoteOrOpenSource(scope, s.Workers[lease.WorkerID]) && containsForbiddenRemoteValue(in) {
			return httpError{400, "forbidden_host_path", "Remote or open-source worker completion cannot contain host paths or license markers"}
		}
		if run.Spec == nil || run.RequiredCapabilities == nil {
			return conflict("Run has no validated spec or frozen capabilities")
		}
		frozen := *run.RequiredCapabilities
		if in.ExecutionMode == "" || in.ExecutionMode != frozen.ExecutionMode ||
			in.Engine == "" || in.Engine != frozen.Engine ||
			in.BackendID == "" || in.BackendID != frozen.BackendID ||
			in.FidelityTier == "" || in.FidelityTier != frozen.FidelityTier {
			return httpError{400, "identity_mismatch", "Completion identity does not match approval-frozen capabilities"}
		}
		if in.Result.BackendID != "" && in.Result.BackendID != frozen.BackendID {
			return httpError{400, "identity_mismatch", "Result backend_id does not match approval-frozen backend"}
		}
		if in.Result.FidelityTier != "" && in.Result.FidelityTier != frozen.FidelityTier {
			return httpError{400, "identity_mismatch", "Result fidelity_tier does not match approval-frozen tier"}
		}
		if run.Spec.Version == "2.0" {
			if in.Result.BackendID != frozen.BackendID || in.Result.FidelityTier != frozen.FidelityTier {
				return httpError{400, "identity_mismatch", "Result v2 must report approval-frozen backend_id and fidelity_tier"}
			}
			cap, ok := pdk.Backends[frozen.BackendID]
			if !ok || in.Result.Provenance != cap.Provenance || in.Result.ValidationStatus != cap.Status {
				return httpError{400, "identity_mismatch", "Result provenance does not match approval-frozen backend"}
			}
		}
		if !validSolverAdapterForFrozen(run.Spec.Version, frozen, in.Result) {
			return httpError{400, "identity_mismatch", "Result solver_adapter does not match approval-frozen engine and backend"}
		}
		reviewSpec := *run.Spec
		if err = a.bindMZICoupler(s, run.ProjectID, &reviewSpec); err != nil {
			return httpError{400, "invalid_result", err.Error()}
		}
		if err = ValidateResult(in.Result, reviewSpec); err != nil {
			return httpError{400, "invalid_result", err.Error()}
		}
		for _, v := range in.Result.ProducedArtifacts {
			asset, ok := s.Assets[v.AssetID]
			if !ok || asset.ProjectID != run.ProjectID || asset.RunID != run.ID || asset.SHA256 != v.SHA256 || asset.Kind != artifactKinds[v.Role] {
				return httpError{400, "invalid_artifact", "Produced artifact provenance mismatch"}
			}
		}
		if err = reviewPhysics(&in.Result, reviewSpec, s.Assets[run.SourceAssetID].SHA256); err != nil {
			return httpError{400, "invalid_result", err.Error()}
		}
		if in.Result.PhysicsStatus == "physically_invalid" {
			run.Diagnostic = diagnostic("PHYSICS_ANOMALY", "Physics gates failed")
			if in.Diagnostic != nil && in.Diagnostic.Code == "PHYSICS_ANOMALY" {
				run.Diagnostic = in.Diagnostic
			}
		}
		now := time.Now().UTC()
		run.Result = &in.Result
		run.Status = "completed"
		run.UpdatedAt = now
		s.Runs[run.ID] = run
		saveLessons(s, run)
		worker := s.Workers[in.WorkerID]
		worker.ActiveJobs = countActiveLeases(s, worker.ID, now) + worker.ExternalActiveJobs
		if worker.ActiveJobs == 0 {
			worker.Status = "idle"
		} else {
			worker.Status = "busy"
		}
		worker.LastSeen = now
		s.Workers[worker.ID] = worker
		addEvent(s, run.ID, "completed", "Result stored after schema and arithmetic checks; scientific status: "+in.Result.ValidationStatus, completionData(run))
		out = run
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	writeJSON(w, 200, out)
}

func (a *API) fail(w http.ResponseWriter, r *http.Request) {
	scope := workerScopeFromContext(r.Context())
	var in struct {
		workerAuth
		Diagnostic *Diagnostic `json:"diagnostic,omitempty"`
		Error      string      `json:"error"`
	}
	if !decode(w, r, &in, 16384) {
		return
	}
	if strings.TrimSpace(in.Error) == "" || len(in.Error) > 8000 {
		writeError(w, 400, "invalid_error", "A failure message of 1–8000 bytes is required")
		return
	}
	if !in.Diagnostic.valid() || in.Diagnostic != nil && in.Diagnostic.Layer != "worker" {
		writeError(w, 400, "invalid_diagnostic", "Invalid worker diagnostic")
		return
	}
	var out Run
	err := a.Store.Update(func(s *State) error {
		run, lease, err := checkLease(s, r.PathValue("id"), in.workerAuth, scope, false)
		if err != nil {
			return err
		}
		if run.Status == "failed" {
			out = run
			return nil
		}
		if _, _, err = checkLease(s, run.ID, in.workerAuth, scope, true); err != nil {
			return err
		}
		if isRemoteOrOpenSource(scope, s.Workers[lease.WorkerID]) && containsForbiddenRemoteValue(in) {
			return httpError{400, "forbidden_host_path", "Remote or open-source worker failure report cannot contain host paths or license markers"}
		}
		now := time.Now().UTC()
		run.Status = "failed"
		run.Error = in.Error
		run.Diagnostic = in.Diagnostic
		run.UpdatedAt = now
		s.Runs[run.ID] = run
		worker := s.Workers[in.WorkerID]
		worker.ActiveJobs = countActiveLeases(s, worker.ID, now) + worker.ExternalActiveJobs
		if worker.ActiveJobs == 0 {
			worker.Status = "idle"
		} else {
			worker.Status = "busy"
		}
		worker.LastSeen = now
		s.Workers[worker.ID] = worker
		addEvent(s, run.ID, "failed", in.Error, diagnosticData(run.Diagnostic))
		out = run
		return nil
	})
	if err != nil {
		handleError(w, err)
		return
	}
	writeJSON(w, 200, out)
}

func (a *API) workerSource(w http.ResponseWriter, r *http.Request) {
	st := a.Store.Snapshot()
	scope := workerScopeFromContext(r.Context())
	auth := workerAuth{WorkerID: r.Header.Get("X-Worker-Id"), LeaseID: r.Header.Get("X-Lease-Id"), LeaseToken: r.Header.Get("X-Lease-Token")}
	run, lease, err := checkLease(&st, r.PathValue("id"), auth, scope, true)
	if err != nil {
		handleError(w, err)
		return
	}
	assetID := run.SourceAssetID
	if id := r.PathValue("asset"); id != "" {
		assetID = ""
		if run.Spec != nil {
			for _, ref := range run.Spec.UpstreamArtifacts {
				if ref.AssetID == id && (ref.SHA256 == "" || ref.SHA256 == st.Assets[id].SHA256) {
					assetID = id
					break
				}
			}
		}
	}
	asset, ok := st.Assets[assetID]
	if !ok || asset.ProjectID != run.ProjectID {
		handleError(w, notFound())
		return
	}
	expectedSHA := r.Header.Get("X-Expected-SHA256")
	if expectedSHA == "" {
		expectedSHA = r.URL.Query().Get("sha256")
	}
	remoteCheck := isRemoteOrOpenSource(scope, st.Workers[lease.WorkerID])
	a.serveAssetChecked(w, r, asset, true, expectedSHA, remoteCheck)
}

func (a *API) workerUpstream(w http.ResponseWriter, r *http.Request) {
	st := a.Store.Snapshot()
	scope := workerScopeFromContext(r.Context())
	auth := workerAuth{WorkerID: r.Header.Get("X-Worker-Id"), LeaseID: r.Header.Get("X-Lease-Id"), LeaseToken: r.Header.Get("X-Lease-Token")}
	run, lease, err := checkLease(&st, r.PathValue("id"), auth, scope, true)
	if err != nil {
		handleError(w, err)
		return
	}
	id := r.PathValue("asset")
	var authorized *Artifact
	if run.Spec != nil {
		for i := range run.Spec.UpstreamArtifacts {
			if run.Spec.UpstreamArtifacts[i].AssetID == id {
				authorized = &run.Spec.UpstreamArtifacts[i]
				break
			}
		}
	}
	if authorized == nil {
		writeError(w, 403, "unauthorized_artifact", "Asset is not authorized in spec.upstream_artifacts")
		return
	}
	asset, ok := st.Assets[id]
	if !ok || asset.ProjectID != run.ProjectID {
		writeError(w, 403, "unauthorized_artifact", "Upstream asset does not belong to this project")
		return
	}
	if authorized.SHA256 != "" && !constantEqual(authorized.SHA256, asset.SHA256) {
		writeError(w, 403, "artifact_digest_mismatch", "Upstream asset digest does not match authorized spec")
		return
	}
	expectedSHA := r.Header.Get("X-Expected-SHA256")
	if expectedSHA == "" {
		expectedSHA = r.URL.Query().Get("sha256")
	}
	if expectedSHA == "" {
		expectedSHA = authorized.SHA256
	}
	remoteCheck := isRemoteOrOpenSource(scope, st.Workers[lease.WorkerID])
	a.serveAssetChecked(w, r, asset, true, expectedSHA, remoteCheck)
}

func completionData(run Run) any {
	data := map[string]any{"provenance": run.Result.Provenance, "validation_status": run.Result.ValidationStatus}
	if run.RequiredCapabilities != nil {
		data["backend_id"] = run.RequiredCapabilities.BackendID
		data["fidelity_tier"] = run.RequiredCapabilities.FidelityTier
	}
	if run.Diagnostic != nil {
		data["diagnostic"] = run.Diagnostic
	}
	return data
}
