package controlplane

import "time"

type Project struct {
	ID          string    `json:"id"`
	Name        string    `json:"name"`
	Description string    `json:"description"`
	CreatedAt   time.Time `json:"created_at"`
}
type Asset struct {
	RunID     string    `json:"run_id,omitempty"`
	ID        string    `json:"id"`
	ProjectID string    `json:"project_id"`
	Name      string    `json:"name"`
	Kind      string    `json:"kind"`
	Size      int64     `json:"size"`
	SHA256    string    `json:"sha256"`
	CreatedAt time.Time `json:"created_at"`
}
type Budget struct {
	MaxTrials      int `json:"max_trials"`
	TimeoutSeconds int `json:"timeout_seconds"`
	MaxCostUnits   int `json:"max_cost_units,omitempty"`
}
type Wavelength struct {
	Start  float64 `json:"start"`
	Stop   float64 `json:"stop"`
	Points int     `json:"points"`
}
type Goals struct {
	NominalERDB  float64 `json:"nominal_er_db"`
	MaxDeltaERDB float64 `json:"max_delta_er_db"`
	MaxILDB      float64 `json:"max_il_db"`
}
type CustomStack struct {
	StackID         string   `json:"stack_id,omitempty"`
	CoreMaterial    string   `json:"core_material"`
	CladMaterial    string   `json:"clad_material"`
	UpperMaterial   string   `json:"upper_material,omitempty"`
	CoreThicknessNM float64  `json:"core_thickness_nm"`
	SlabThicknessNM *float64 `json:"slab_thickness_nm,omitempty"`
	BoxThicknessNM  *float64 `json:"box_thickness_nm,omitempty"`
	CladThicknessNM *float64 `json:"clad_thickness_nm,omitempty"`
	NCore1550       float64  `json:"n_core_1550"`
	NClad1550       float64  `json:"n_clad_1550"`
	DNDLambdaUM     *float64 `json:"dn_dlambda_um,omitempty"`
	BaseLossDBCM    *float64 `json:"base_loss_db_cm,omitempty"`
	NominalWidthNM  *float64 `json:"nominal_width_nm,omitempty"`
	DNDT            float64  `json:"dn_dt"`
	NGCore1550      *float64 `json:"ng_core_1550,omitempty"`
	EtchNM          *float64 `json:"etch_nm,omitempty"`
}
type PDKConfig struct {
	MinWavelengthNM    *float64     `json:"min_wavelength_nm"`
	MaxWavelengthNM    *float64     `json:"max_wavelength_nm"`
	MinWidthNM         *float64     `json:"min_width_nm"`
	MinGapNM           *float64     `json:"min_gap_nm"`
	MinRadiusNM        *float64     `json:"min_radius_nm"`
	MinFeatureNM       *float64     `json:"min_feature_nm"`
	MinPPW             *float64     `json:"min_ppw"`
	MinPMLUM           *float64     `json:"min_pml_um"`
	MinBoundaryUM      *float64     `json:"min_boundary_um"`
	MaxMeshNM          *float64     `json:"max_mesh_nm"`
	MinThermalMarginUM *float64     `json:"min_thermal_margin_um"`
	MaxDeltaK          *float64     `json:"max_delta_k"`
	Stack              *CustomStack `json:"stack,omitempty"`
}
type ProjectSource struct {
	PDK       *PDKConfig `json:"pdk,omitempty"`
	Mode      string     `json:"mode"`
	AssetID   string     `json:"asset_id,omitempty"`
	BuilderID string     `json:"builder_id,omitempty"`
	StackID   string     `json:"stack_id,omitempty"`
}
type Parameter struct {
	Name         string    `json:"name"`
	TargetObject string    `json:"target_object"`
	Property     string    `json:"property"`
	Unit         string    `json:"unit"`
	Bounds       []float64 `json:"bounds,omitempty"`
}
type Candidate struct {
	ID     string             `json:"id"`
	Values map[string]float64 `json:"values"`
}
type Corner struct {
	ID      string             `json:"id"`
	Offsets map[string]float64 `json:"offsets"`
}
type SolverSettings struct {
	MeshNM            *float64 `json:"mesh_nm,omitempty"`
	PPW               *float64 `json:"ppw,omitempty"`
	PML               *float64 `json:"pml_um,omitempty"`
	Boundary          *float64 `json:"boundary_um,omitempty"`
	Thermal           *float64 `json:"thermal_margin_um,omitempty"`
	DeltaK            *float64 `json:"delta_k,omitempty"`
	MeshAccuracy      *int     `json:"mesh_accuracy,omitempty"`
	SimulationTimeFS  *float64 `json:"simulation_time_fs,omitempty"`
	AutoShutoffMin    *float64 `json:"auto_shutoff_min,omitempty"`
	NumModes          *int     `json:"num_modes,omitempty"`
	BoundaryCondition string   `json:"boundary_condition,omitempty"`
}
type PortMapping struct {
	PortID        string `json:"port_id"`
	MonitorObject string `json:"monitor_object"`
	ResultDataset string `json:"result_dataset"`
	ModeIndex     int    `json:"mode_index"`
	Direction     string `json:"direction,omitempty"`
}
type Artifact struct {
	Role    string `json:"role"`
	AssetID string `json:"asset_id"`
	SHA256  string `json:"sha256,omitempty"`
}
type GoalV2 struct {
	ID         string    `json:"id"`
	Metric     string    `json:"metric"`
	Comparator string    `json:"comparator"`
	Threshold  float64   `json:"threshold"`
	Unit       string    `json:"unit,omitempty"`
	PortIn     string    `json:"port_in,omitempty"`
	PortOut    string    `json:"port_out,omitempty"`
	BandNM     []float64 `json:"band_nm,omitempty"`
}
type CandidateResult struct {
	CandidateID   string             `json:"candidate_id"`
	CornerID      string             `json:"corner_id"`
	MetricsMap    map[string]float64 `json:"metrics_map"`
	GoalVerdicts  map[string]bool    `json:"goal_verdicts"`
	LossBreakdown map[string]float64 `json:"loss_breakdown,omitempty"`
	NumericPasses bool               `json:"numeric_passes"`
	PhysicsOK     bool               `json:"physics_ok"`
	FailedGates   []string           `json:"failed_gates"`
}
type SMatrixSample struct {
	ModeIndices  map[string]int       `json:"mode_indices,omitempty"`
	NativeT      map[string]float64   `json:"native_t,omitempty"`
	CandidateID  string               `json:"candidate_id"`
	CornerID     string               `json:"corner_id"`
	WavelengthNM float64              `json:"wavelength_nm"`
	PortIn       string               `json:"port_in"`
	Outputs      map[string][]float64 `json:"outputs"`
}
type ModeRow struct {
	ModeIndex int     `json:"mode_index"`
	Neff      float64 `json:"neff"`
	Overlap   float64 `json:"overlap"`
}
type ThermalSummary struct {
	MinK     float64 `json:"min_k"`
	MaxK     float64 `json:"max_k"`
	DomainOK bool    `json:"domain_ok"`
}
type CircuitSummary struct {
	MetricsMap map[string]float64 `json:"metrics_map"`
}
type Spec struct {
	// Derived on a completion-local copy from the pinned asset, never from JSON.
	fourPortCoupler   bool
	Engine            string          `json:"engine,omitempty"`
	DevicePack        string          `json:"device_pack,omitempty"`
	ProjectSource     *ProjectSource  `json:"project_source,omitempty"`
	Parameters        []Parameter     `json:"parameters,omitempty"`
	Candidates        []Candidate     `json:"candidates,omitempty"`
	Corners           []Corner        `json:"corners,omitempty"`
	SolverSettings    *SolverSettings `json:"solver_settings,omitempty"`
	PortMappings      []PortMapping   `json:"port_mappings,omitempty"`
	UpstreamArtifacts []Artifact      `json:"upstream_artifacts,omitempty"`
	GoalsV2           []GoalV2        `json:"goals_v2,omitempty"`
	Version           string          `json:"version"`
	Template          string          `json:"template"`
	WavelengthNM      Wavelength      `json:"wavelength_nm"`
	WidthsUM          []float64       `json:"widths_um"`
	ArmLengthUM       float64         `json:"arm_length_um"`
	WidthErrorNM      float64         `json:"width_error_nm"`
	InputMode         string          `json:"input_mode"`
	Metric            string          `json:"metric"`
	DrivePolicy       string          `json:"drive_policy"`
	Goals             Goals           `json:"goals"`
	MaxTrials         int             `json:"max_trials"`
	ExecutionMode     string          `json:"execution_mode"`
	SourceAssetID     string          `json:"source_asset_id,omitempty"`
	Assumptions       []string        `json:"assumptions,omitempty"`
	FidelityTier      string          `json:"fidelity_tier,omitempty"`
	SolverBackend     BackendID       `json:"solver_backend,omitempty"`
	MaxCostUnits      int             `json:"max_cost_units,omitempty"`
}
type Point struct {
	WavelengthNM float64 `json:"wavelength_nm"`
	P3           float64 `json:"p3"`
	P4           float64 `json:"p4"`
	ERDB         float64 `json:"er_db"`
	ILDB         float64 `json:"il_db"`
}
type Spectrum struct {
	WidthUM  float64 `json:"width_um"`
	CornerNM float64 `json:"corner_nm"`
	Points   []Point `json:"points"`
}
type Metric struct {
	WidthUM       float64  `json:"width_um"`
	ERMinDB       float64  `json:"er_min_db"`
	ILMaxDB       float64  `json:"il_max_db"`
	ERChangeMaxDB float64  `json:"er_change_max_db"`
	Passes        bool     `json:"passes"`
	NumericPasses *bool    `json:"numeric_passes,omitempty"`
	PhysicsOK     *bool    `json:"physics_ok,omitempty"`
	FailedGates   []string `json:"failed_gates,omitempty"`
}
type ModeEvidence struct {
	Width      float64  `json:"width_um"`
	Wavelength float64  `json:"wavelength_nm"`
	TE0        float64  `json:"te0_neff"`
	TE1        *float64 `json:"te1_neff"`
	Residual   float64  `json:"eigen_residual"`
	TE0Overlap float64  `json:"te0_overlap"`
	TE1Overlap float64  `json:"te1_overlap"`
}
type ThermalEstimate struct {
	TrenchWidth       *float64 `json:"trench_width_um,omitempty"`
	CrosstalkRatio    float64  `json:"crosstalk_ratio,omitempty"`
	DeltaTCore        float64  `json:"delta_t_core_k,omitempty"`
	DeltaTAdjacent    float64  `json:"delta_t_adjacent_k,omitempty"`
	MaxTHeater        float64  `json:"max_t_heater_k,omitempty"`
	MinT              float64  `json:"min_t_k,omitempty"`
	ThermalResistance float64  `json:"r_th_k_per_mw,omitempty"`
	HeaterPower       float64  `json:"heater_power_mw,omitempty"`
	BoundaryFluxRatio float64  `json:"boundary_flux_ratio,omitempty"`
	Pitch             float64  `json:"pitch_um,omitempty"`
	ThermalResidual   float64  `json:"thermal_residual,omitempty"`
	Width             float64  `json:"width_um"`
	PPi               float64  `json:"p_pi_mw"`
	Crosstalk         float64  `json:"relative_thermal_crosstalk"`
}
type Result struct {
	SchemaVersion     string            `json:"schema_version,omitempty"`
	CandidateResults  []CandidateResult `json:"candidate_results,omitempty"`
	SMatrix           []SMatrixSample   `json:"s_matrix,omitempty"`
	ModeTable         []ModeRow         `json:"mode_table,omitempty"`
	ThermalSummary    *ThermalSummary   `json:"thermal_summary,omitempty"`
	CircuitSummary    *CircuitSummary   `json:"circuit_summary,omitempty"`
	ProducedArtifacts []Artifact        `json:"produced_artifacts,omitempty"`
	Diagnosis         []string          `json:"diagnosis,omitempty"`
	ModeData          []ModeEvidence    `json:"mode_data,omitempty"`
	FidelityTier      string            `json:"fidelity_tier,omitempty"`
	BackendID         BackendID         `json:"backend_id,omitempty"`
	EstimatedUnitCost int               `json:"estimated_unit_cost,omitempty"`
	SolverAdapter     string            `json:"solver_adapter,omitempty"`
	Assumptions       []string          `json:"model_assumptions,omitempty"`
	ThermalEstimates  []ThermalEstimate `json:"thermal_estimates,omitempty"`
	Provenance        string            `json:"provenance"`
	ValidationStatus  string            `json:"validation_status"`
	Summary           string            `json:"summary"`
	Metrics           []Metric          `json:"metrics"`
	Spectra           []Spectrum        `json:"spectra"`
	PhysicsStatus     string            `json:"physics_status,omitempty"`
	Evidence          *PhysicsEvidence  `json:"evidence_bundle,omitempty"`
	TE1Leakage        []float64         `json:"te1_leakage,omitempty"`
	Telemetry         *PhysicsTelemetry `json:"solver_telemetry,omitempty"`
	Native            []NativeSpectrum  `json:"native_spectra,omitempty"`
	Heldout           []HeldoutSpectrum `json:"heldout_spectra,omitempty"`
	Extrapolated      bool              `json:"extrapolated,omitempty"`
}

// ParentEvidence captures only the direct parent's state at derivation time.
// Solver output text, raw spectra, assets and ancestors stay out of the model context.
type ParentEvidence struct {
	Engine           string            `json:"engine,omitempty"`
	DevicePack       string            `json:"device_pack,omitempty"`
	CandidateResults []CandidateResult `json:"candidate_results,omitempty"`
	Provenance       string            `json:"provenance,omitempty"`
	ValidationStatus string            `json:"validation_status,omitempty"`
	RunID            string            `json:"run_id"`
	Status           string            `json:"status"`
	ExecutionMode    string            `json:"execution_mode"`
	Conditions       *ParentConditions `json:"conditions,omitempty"`
	Result           *ResultEvidence   `json:"result,omitempty"`
}

type ResultEvidence struct {
	Provenance       string   `json:"provenance"`
	ValidationStatus string   `json:"validation_status"`
	Metrics          []Metric `json:"metrics"`
}

type ParentConditions struct {
	WavelengthNM  Wavelength `json:"wavelength_nm"`
	WidthsUM      []float64  `json:"widths_um"`
	ArmLengthUM   float64    `json:"arm_length_um"`
	WidthErrorNM  float64    `json:"width_error_nm"`
	Goals         Goals      `json:"goals"`
	SourceAssetID string     `json:"source_asset_id,omitempty"`
}

func snapshotParent(parent Run) *ParentEvidence {
	e := &ParentEvidence{RunID: parent.ID, Status: parent.Status, ExecutionMode: parent.ExecutionMode}
	if spec := parent.Spec; spec != nil {
		if spec.Version == "2.0" {
			e.Engine, e.DevicePack = spec.Engine, spec.DevicePack
			if r := parent.Result; parent.Status == "completed" && r != nil {
				e.Provenance, e.ValidationStatus = r.Provenance, r.ValidationStatus
				e.CandidateResults = append([]CandidateResult(nil), r.CandidateResults[:min(len(r.CandidateResults), 32)]...)
			}
			return e
		}
		e.Conditions = &ParentConditions{
			WavelengthNM: spec.WavelengthNM, WidthsUM: append([]float64(nil), spec.WidthsUM...),
			ArmLengthUM: spec.ArmLengthUM, WidthErrorNM: spec.WidthErrorNM, Goals: spec.Goals, SourceAssetID: spec.SourceAssetID,
		}
	}
	if result := parent.Result; parent.Status == "completed" && e.Conditions != nil && result != nil && len(result.Metrics) > 0 {
		e.Result = &ResultEvidence{
			Provenance: result.Provenance, ValidationStatus: result.ValidationStatus,
			Metrics: append([]Metric(nil), result.Metrics...),
		}
	}
	return e
}

type FrozenCapabilities struct {
	ExecutionMode  string    `json:"execution_mode"`
	Engine         string    `json:"engine"`
	BackendID      BackendID `json:"backend_id"`
	FidelityTier   string    `json:"fidelity_tier"`
	StackID        string    `json:"stack_id"`
	DevicePack     string    `json:"device_pack"`
	ContractDigest string    `json:"contract_digest"`
}

type Run struct {
	Diagnostic           *Diagnostic         `json:"diagnostic,omitempty"`
	ID                   string              `json:"id"`
	ProjectID            string              `json:"project_id"`
	Title                string              `json:"title"`
	Request              string              `json:"request"`
	Workflow             string              `json:"workflow"`
	Runtime              string              `json:"runtime"`
	ExecutionMode        string              `json:"execution_mode"`
	Status               string              `json:"status"`
	Budget               Budget              `json:"budget"`
	SourceAssetID        string              `json:"source_asset_id,omitempty"`
	ParentRunID          string              `json:"parent_run_id,omitempty"`
	LineageMaxTrials     int                 `json:"lineage_max_trials,omitempty"`
	ParentEvidence       *ParentEvidence     `json:"parent_evidence,omitempty"`
	RequireReview        bool                `json:"require_review"`
	RequiredCapabilities *FrozenCapabilities `json:"required_capabilities,omitempty"`
	Spec                 *Spec               `json:"spec,omitempty"`
	Result               *Result             `json:"result,omitempty"`
	Error                string              `json:"error,omitempty"`
	CreatedAt            time.Time           `json:"created_at"`
	UpdatedAt            time.Time           `json:"updated_at"`
}
type Event struct {
	ID        int64     `json:"id"`
	RunID     string    `json:"run_id"`
	Type      string    `json:"type"`
	Message   string    `json:"message"`
	CreatedAt time.Time `json:"created_at"`
	Data      any       `json:"data,omitempty"`
}
type RuntimeStatus struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Available bool   `json:"available"`
	Detail    string `json:"detail"`
	Model     string `json:"model,omitempty"`
	Protocol  string `json:"protocol,omitempty"`
}
type WorkerStatus struct {
	Engines             []string            `json:"engines,omitempty"`
	Backends            []string            `json:"backends,omitempty"`
	Tiers               []string            `json:"tiers,omitempty"`
	Stacks              []string            `json:"stacks,omitempty"`
	Packs               []string            `json:"packs,omitempty"`
	WorkerVersion       string              `json:"worker_version,omitempty"`
	ContractDigest      string              `json:"contract_digest,omitempty"`
	MaxConcurrency      int                 `json:"max_concurrency"`
	ActiveJobs          int                 `json:"active_jobs"`
	ExternalActiveJobs  int                 `json:"external_active_jobs,omitempty"`
	MissingDependencies map[string][]string `json:"missing_dependencies,omitempty"`
	RuntimeKind         string              `json:"runtime_kind,omitempty"`
	Platform            string              `json:"platform,omitempty"`
	CredentialScope     string              `json:"credential_scope,omitempty"`
	ID                  string              `json:"id"`
	Name                string              `json:"name"`
	Mode                string              `json:"mode"`
	Status              string              `json:"status"`
	LastSeen            time.Time           `json:"last_seen"`
}

// Leases are persisted separately and never included in the public Run JSON.
type Lease struct {
	ID        string    `json:"lease_id,omitempty"`
	WorkerID  string    `json:"worker_id"`
	Token     string    `json:"token"`
	ExpiresAt time.Time `json:"expires_at"`
	Deadline  time.Time `json:"deadline"`
	Revoked   bool      `json:"revoked,omitempty"`
	RevokedAt time.Time `json:"revoked_at,omitempty"`
}
type State struct {
	Version     int                     `json:"version"`
	Projects    map[string]Project      `json:"projects"`
	Assets      map[string]Asset        `json:"assets"`
	Runs        map[string]Run          `json:"runs"`
	Workers     map[string]WorkerStatus `json:"workers"`
	Leases      map[string]Lease        `json:"leases"`
	Events      []Event                 `json:"events"`
	Lessons     map[string]Lesson       `json:"lessons,omitempty"`
	NextEventID int64                   `json:"next_event_id"`
}

func terminal(status string) bool {
	return status == "completed" || status == "failed" || status == "cancelled"
}
func addEvent(st *State, runID, typ, message string, data any) Event {
	st.NextEventID++
	e := Event{ID: st.NextEventID, RunID: runID, Type: typ, Message: message, Data: data, CreatedAt: time.Now().UTC()}
	st.Events = append(st.Events, e)
	return e
}
