# Implementation contract v0.4 (Spec v1.0 + Universal v2.0)

This file is the integration contract for the PhotonPilot Lab Workbench. All HTTP JSON uses snake_case. The Go control plane owns domain state and persistence. Agent runtimes only propose typed plans. The Python worker owns solver execution. Every synthetic result is explicitly `analytic-demo`, never Lumerical data. Spec v1.0 (`mzi-width-sweep`) job semantics, review transitions, and `mzi-gates-v1` evidence encoding remain 100% preserved alongside Universal Spec v2.0 (`universal-lumerical-v2`).

For the full v2 schema and milestone gates, see [the v2 engineering plan](plan-v2-all-in-one.md) and [`packages/contracts/experiment.v2.schema.json`](../packages/contracts/experiment.v2.schema.json).

## Layout and ownership

- `apps/web`: React + TypeScript + Vite frontend.
- `services/control-plane`: Go API, durable local store, jobs, assets, event stream.
- `services/harness`: TypeScript domain harness built on Pi as the single agent framework; deterministic `demo` mode for offline tests.
- `workers/lumerical`: Python worker, analytic demo, Lumerical integration seam.
- `packages/contracts`: versioned schemas; root owns these and integration scripts/docs.

## API (base /api)

JSON response bodies are direct objects or arrays, not `{data:...}`. Errors: `{error: string, code: string}`.

- GET `/health`: `{status:"ok",version:"0.2.0",store:"file"}`
- GET/POST `/projects`: Project[] / create `{name,description}` -> Project (201).
- GET `/projects/{id}`: Project.
- GET/POST `/projects/{id}/assets`: Asset[] / multipart `file` -> Asset (201), MAX_ASSET_BYTES (default 256 MiB).
- GET `/assets/{id}/content`: download original bytes.
- GET `/projects/{id}/runs`: Run[].
- POST `/projects/{id}/runs`: `{title,request,workflow,runtime,execution_mode,budget,source_asset_id?,parent_run_id?,require_review?}` -> Run (202). workflow `improve|reproduce|design`; runtime `demo|pi` (demo is an offline deterministic test mode, not a second framework); execution_mode `demo|lumerical`. budget defaults `{max_trials:12,timeout_seconds:300}`. `require_review` defaults to `false` for compatibility. Optional `parent_run_id` must refer to an existing run and an acyclic ancestor chain in the same project; it can only be selected at creation. Scientific goal requests are suggestions until a typed plan validates.
- GET `/runs/{id}`: Run.
- POST `/runs/{id}/approve`: `{spec?:Spec}` -> updated Run (200). User API authentication only. `{}` approves the stored plan; a supplied `spec` replaces the complete plan after validation. Only `require_review:true` runs in `awaiting_review` can be approved. See review semantics below.
- POST `/runs/{id}/cancel`: updated Run. Terminal jobs stay terminal; repeat cancel is idempotent.
- GET `/runs/{id}/events`: SSE `event: run_event` with Event JSON, reconnect Last-Event-ID. Fetch-based streaming with Authorization header is acceptable; polling run detail is fallback.
- GET `/runs/{id}/report`: JSON export with run, events, assets (no file contents or credentials).
- GET `/runtimes`: RuntimeStatus[]. Harness capability discovery proxied; unavailable configured providers must be shown honestly, never silently converted to demo.
- GET `/settings/llm`: masked custom LLM config summary (`{configured,source,base_url,protocol,model,has_api_key,api_key_masked}`) proxied to Harness. Never returns plaintext API keys.
- PUT `/settings/llm`: validates `base_url` (`http://` or `https://` without embedded credentials/control chars), `protocol` (`openai-completions|openai-responses|anthropic-messages|google-generative-ai`), `model`, optional `api_key` (blank keeps stored key), and optional `clear_api_key:true`, then proxies to Harness to persist in the local restricted secret file and refresh live runtime state. Control plane never writes `api_key` to `store.json`, SSE events, or logs.
- POST `/settings/llm/test`: validates optional override fields and proxies a minimal probe request to Harness; returns `{ok,latency_ms,model,message}` with strict secret redaction.
- GET `/workers`: WorkerStatus[].

Project `{id,name,description,created_at}`.
Asset `{id,project_id,name,kind,size,sha256,created_at}`.
Run `{id,project_id,title,request,workflow,runtime,execution_mode,status,budget,source_asset_id?,parent_run_id?,require_review,spec?,result?,error?,created_at,updated_at}`.
Run status `planning|awaiting_review|queued|running|completed|failed|cancelled`.
Event `{id,run_id,type,message,created_at,data?}`; id monotonically increasing integer. Event types include `planning|plan_ready|awaiting_review|approved|queued|started|progress|completed|failed|cancelled`.
RuntimeStatus `{id,name,available,detail,model?,protocol?}`.
WorkerStatus `{id,name,mode,status,last_seen}`.

Spec: `{version:"1.0",template:"mzi-width-sweep",wavelength_nm:{start:1500,stop:1600,points:101},widths_um:[1.35,1.5,1.75,2],arm_length_um:200,width_error_nm:10,input_mode:"TE0",metric:"output_contrast",drive_policy:"fixed_nominal",goals:{nominal_er_db:30,max_delta_er_db:5,max_il_db:1},max_trials:12,execution_mode:"demo"}`. Allow `source_asset_id` and `assumptions:string[]`. All dimensions/ranges/budgets validated by Go and worker; exactly 3 corners per width. No schema field is permission to execute arbitrary code.
Result `{provenance:"analytic-demo"|"lumerical",validation_status:"demo_only"|"needs_review",summary,metrics:Metric[],spectra:Spectrum[]}`.
Metric `{width_um,er_min_db,il_max_db,er_change_max_db,passes}`.
Spectrum `{width_um,corner_nm,points:Point[]}`; Point `{wavelength_nm,p3,p4,er_db,il_db}`.
Results contain all nominal/-error/+error spectra. Desired port fixed P3 for this demo. Metric calculations run in Python, use paired wavelength ER differences and frozen nominal phase. This synthetic model is NOT a model of OCM60 or the user's chip.

## Plan review and run lineage

For `require_review:true`, a successfully validated plan is durably saved as
`awaiting_review` with `plan_ready` and `awaiting_review` events. This state has
no worker lease and cannot be claimed. The execution timeout begins when a
worker claims an approved run, not while the user is reviewing it. Clients
without `require_review`, or with `false`, keep the original direct
`planning -> queued` behavior.

Approval uses one store transaction to check the current state, validate the
approved spec, save it, append an `approved` audit event, and transition to
`queued` with a `queued` event. `approved.data` contains
`{actor_kind:"api_user",edited:boolean,before_spec:Spec,after_spec:Spec}`. The
current shared API credential identifies the user API role, not an individual
person. Audit records are included in SSE replay and report exports.

An edited spec must retain the run's authorized `execution_mode` and
`source_asset_id`. Changes to either return 400 `immutable_policy`; a missing,
foreign, or incompatible authorized source also prevents approval. All
scientific ranges, exact three-corners-per-width counts, spectral limits and
the **original run budget** are checked again. Invalid scientific plans return
400 `invalid_spec` without modifying the pending plan or writing approval
events. Approval cannot change the run budget, parent or review policy. A
supplied spec is a complete replacement, not a JSON merge patch.

Approval of a planning, queued, running or terminal run, or one that did not
require review, returns 409. Repeated or concurrent approval can create only
one queue transition. If cancellation wins the transaction race, approval
cannot resurrect the run. If approval wins first, cancellation still fences
subsequent claims and completion under the existing cancellation rules.
Running plans cannot be edited; create a new run to revise an experiment.

`parent_run_id` records experiment lineage; it does not automatically copy a
source asset, budget, spec or result. The caller supplies the new run's own
request and execution policy. Parent selection is immutable after creation;
unknown parents, cross-project parents or ancestors, and cycles return 400
`invalid_parent`. A parent may be in any status. Waiting for approval, its
stored spec, review policy and lineage survive a control-plane restart.

## Harness HTTP (default 127.0.0.1:8090)

### Direct-parent evidence

For a newly derived run, Go freezes `parent_evidence` in the same transaction
that validates `parent_run_id`. The Run, its exported report and the internal
plan request contain this same optional object. Public create and approve
requests accept no evidence override. Root runs and older records omit it.

- `run_id`, `status` and `execution_mode` identify the direct parent at creation.
- When the parent has a spec, `conditions` contains `wavelength_nm`, `widths_um`,
  `arm_length_um`, `width_error_nm`, `goals` and optional `source_asset_id`.
- A completed parent with recorded metrics supplies `result` containing
  `provenance`, `validation_status` and up to 32 `metrics` rows in the existing
  metric format. Absent results mean no metrics were available at derivation.
- Pi exposes the argument-free `read_result_summary` for this request only and
  requires a successful read before accepting a derived proposal. The model
  receives bounded scientific fields. The control plane retains raw spectra,
  worker text, project files and service credentials.

### Endpoints

- GET `/health`: status.
- GET `/v1/runtimes`: RuntimeStatus[].
- GET `/v1/status`: `{status,runtimes,llm_config}` live runtime readiness and masked custom LLM config summary.
- GET `/v1/llm-config`: masked LLM configuration summary (`{configured,source,base_url,protocol,model,has_api_key,api_key_masked}`), never plaintext API key.
- PUT `/v1/llm-config`: validates and atomically persists custom LLM config (`base_url`, `protocol`, `model`, optional `api_key` / `clear_api_key`) into the restricted local secret file (`PI_LLM_CONFIG_PATH`, default outside repo under `%LOCALAPPDATA%/PhotonPilot/llm-config.json` on Windows or `$XDG_CONFIG_HOME/photonpilot/llm-config.json` / `~/.config/photonpilot/llm-config.json` on POSIX; `0600` on POSIX / SID owner-only ACL on Windows) and immediately refreshes in-memory Pi readiness. Stored credentials are bound to the normalized `(base_url, protocol)` endpoint and never reused across endpoints.
- POST `/v1/llm-config/test`: probes the submitted or saved custom LLM configuration via `ModelRuntime.registerProvider` + `completeSimple`, returning `{ok,latency_ms,model,message}` with all secrets redacted.
- POST `/v1/plan`: `{run_id,request,workflow,runtime,execution_mode,budget,source_asset_id?,assets?:Asset[],parent_evidence?}` -> `{spec:Spec,summary:string,runtime:string}`. Errors non-2xx `{error,code}`. Configurable `HARNESS_TOKEN` Bearer shared service auth; `/health` can be public. No backend or worker tokens available to LLM tools. Real providers constrained to structured planning with no shell/file write tools by default.

## Worker HTTP protocol to Go

Bearer `WORKER_TOKEN` is separate from user `API_TOKEN`.
- POST `/worker/register`: `{id,name,mode:"demo"|"lumerical"}` -> WorkerStatus.
- POST `/worker/claim`: `{worker_id,mode}` -> `{run:Run|null,lease_token?:string}`. Atomic claim, only queued jobs matching mode; returns lease_token.
- POST `/worker/runs/{id}/heartbeat`: `{worker_id,lease_token,message?}` -> `{cancelled:boolean}`. Renews lease; unknown/stale leases rejected.
- POST `/worker/runs/{id}/events`: `{worker_id,lease_token,type,message,data?}` -> Event.
- POST `/worker/runs/{id}/complete`: `{worker_id,lease_token,result}` -> Run.
- POST `/worker/runs/{id}/fail`: `{worker_id,lease_token,error}` -> Run.
- GET `/worker/runs/{id}/source`: download the run's authorized source with Worker Bearer auth plus `X-Worker-Id` and `X-Lease-Token`; only the active matching lease can read it. The worker verifies `X-Content-SHA256` against the downloaded bytes before executing.

Worker loop polls claim with bounded waits and heartbeat; interruption/cancellation cannot later mark completed. Completion and failure require matching lease. API never auto-restarts a possibly still-running external solver. Expired leases become failed with explicit reason. On process restart in-flight planning becomes failed; awaiting-review plans and queued work retain their states. Running jobs can renew persisted leases until expiry.

## Local config

Go: `PHOTONPILOT_ADDR=127.0.0.1:8080`, `DATA_DIR=./.data`, `HARNESS_URL=http://127.0.0.1:8090`, `HARNESS_TOKEN`, `API_TOKEN`, `WORKER_TOKEN`, `WEB_ORIGIN=http://localhost:5173`.
Harness: `HARNESS_ADDR=127.0.0.1`, `HARNESS_PORT=8090`, `HARNESS_TOKEN`; provider credentials only from local env.
Worker: `CONTROL_PLANE_URL=http://127.0.0.1:8080`, `WORKER_TOKEN`, `WORKER_MODE=demo`, `WORKER_ID`.
Frontend: same-origin `/api` via Vite proxy to Go; token entered by user and kept only in browser session storage, never hardcoded. Default local developer mode permits empty API_TOKEN on loopback only; worker auth must be nonempty for work endpoints.

## Scope and honesty

This is a runnable foundation. Full paper extraction/reproduction, calibrated physical models, production multi-tenant RBAC, external databases/queues, and real chip validation are explicit follow-up work. No fake lab data or success claims. Explicitly unavailable provider/solver returns actionable configuration errors. The project uses Pi as the single agent framework after comparing modern harnesses. Do not add a multi-framework selector or introduce LangGraph.

## Result physics evidence (rubric mzi-gates-v1)

Completed runs include a control-plane-owned evidence bundle with the gate list,
a claim bound to the five gate IDs, a SHA-256 over Go's compact JSON of the typed
spec, optional source asset SHA and normalized result excluding the bundle, and
a verdict. The worker's local artifact hash is over its Python JSON
representation, so the two encodings must not be compared byte-for-byte.
Independent Go result validation runs before storage. Where optional gate
evidence fails, the run is physically_invalid and candidate passes are false;
numeric_passes retains the unqualified arithmetic criterion. Malformed core
spectra are rejected at ingestion. Older stored results remain readable.
Missing TE1 and held-out data are skipped. Missing Lumerical telemetry or
native coverage requires review, and real solver results remain inconclusive
even when their available checks pass. No fabricated telemetry or sign-off.

## Opt-in controlled lineage

The user API may set a positive root-level `lineage_max_trials`. The Go store
atomically reserves each submitted run's full authorized trial budget,
including failed or cancelled reservations (no refund or implicit retry).
Children cannot change the cap and must retain the direct parent's wavelength
grid, input/metric/drive, arm length, corner magnitude, goals, execution mode
and source asset. Go forces review and rechecks immutability at approval.
Legacy runs with no cap preserve the v0.2 route.

The Harness-token-only internal endpoint is scoped to an active planning
request and its same-project ancestors. It never returns raw spectra, files or
credentials. Pi tools inspect the direct parent, read bounded diagnostics and
call a fixed offline width suggester. The host sends bounded typed JSON,
removes service/model keys from the subprocess environment, and passes
arguments separately. Lessons are persisted evidence references, not chat text.

## Universal v2.0 additions (6 engines, 5 families, cross-engine DAG)

- **Run creation (`POST /api/projects/{id}/runs`)**: accepts optional `spec_version: "2.0"` (trial budget `1–576`; Go enforces `require_review: true` for all v2 runs). Uploaded native sources accept `.fsp` (`fdtd`), `.lms` (`mode_fde`, `mode_eme`, `mode_varfdtd`), `.ldev` (`heat`), and `.icp` (`interconnect`).
- **Worker engine capabilities**: `POST /worker/register` and `POST /worker/claim` accept optional `engines: string[]` (`fdtd | mode_fde | mode_eme | mode_varfdtd | heat | interconnect`). `GET /api/workers` exposes `WorkerStatus.engines` so the workbench matches online workers per engine.
- **Cross-engine artifact transfer**:
  - `POST /worker/runs/{id}/artifacts`: lease-fenced multipart upload (`.mat`, `.sparam`, `.json`, max `MAX_ASSET_BYTES`, default 256 MiB) returning `Asset` with `run_id` and `sha256`.
  - `GET /worker/runs/{id}/upstream/{asset}` (and `/artifacts/{asset}`): lease-fenced download with `X-Content-SHA256` verification for approved `upstream_artifacts`.
  - `GET /api/assets/{id}/content`: authenticated user download for both uploaded sources and worker-produced artifacts shown in the UI.
- **Result v2.0 & physics review (`universal-gates-v2`)**: `Result` carries `schema_version: "2.0"`, `candidate_results` (per unique `(candidate_id, corner_id)` with `metrics_map`, `goal_verdicts`, optional `loss_breakdown`, `numeric_passes`, Go-owned `physics_ok` and `failed_gates`), and optional persisted payloads (`solver_telemetry`, `s_matrix`, `mode_table`, `thermal_summary`, `circuit_summary`, `produced_artifacts`, `diagnosis`). Provenance/status pairs are `analytic-demo / demo_only`, `open-numerical / needs_review`, and `lumerical / needs_review`. Go recomputes all 5 `universal-gates-v2` gates (`solver_convergence`, `passive_energy_passivity`, `mode_or_boundary_integrity`, `thermal_safety_and_domain`, `goal_verdict_consistency`) and signs `evidence_bundle.artifact_sha256`.
- **Direct-parent v2 snapshot & two-tier diagnosis**: for v2 children, `ParentEvidence` freezes `engine`, `device_pack`, `provenance`, `validation_status`, and up to 32 `candidate_results` rows. When Pi invokes `diagnose_and_propose_next`, the structured Tier-1/Tier-2 diagnosis JSON is persisted in the `plan_ready` event message and rendered in the Workbench review & diagnosis views without inventing telemetry or physical diagnoses.

### Native 2×2 MMI FDTD evidence

For the Lumerical `mmi_2x2` builder, each S column carries its observed `port_in`, a `mode_indices` map keyed by logical port and, when available, a `native_t` map of positive linear P3 and P4 powers on the same wavelength grid. P1 is the default requested excitation. A P2 request requires a matching source readback. A goal cannot switch columns in a stored result. Monitor mappings bind logical port IDs to native objects and mode numbers to the dataset n axis.

* `IL_max_db` and `modal_IL_max_db` use single-port modal S power, defaulting to P3. An explicit output selects the corresponding IL.
* `modal_imbalance_max_db` compares the selected P3 and P4 modal powers.
* `native_T_EL_max_db` uses −10 log10(T3 + T4). `native_T_IM_max_db` and the native builder’s `imbalance_max_db` use |10 log10(T3 / T4)|. Each maximum is taken over matched wavelengths in the requested band. A native goal requires native evidence.

The demo remains synthetic. Its imbalance is modal. Historical results without source and mode evidence cannot establish the native verdict.

## P1 · PDK guardrails and diagnostics v1

`packages/contracts/pdk-guardrails.v1.json` is the numerical source. Go embeds it
via the local contracts module. Browser and Harness import the shared ES module.
The Python checkout reads the source directly and the worker wheel packages the
same files at build time. Install with `python -m pip install "./workers/lumerical[physics]"`.
Rebuild consumers together on changes. Never query retrieved documents for limits.

### Scope and extension

Universal v2 accepts an optional `project_source.pdk` object. Copy the catalog's
entire `limits` object into this field and tighten the required numeric fields.
For example, to evaluate a site-specific process with a larger minimum line
width, raise only `min_width_nm`. When `stack_id` is `"custom"`, `project_source.pdk`
may also include a constrained `stack` object declaring custom material and
geometry parameters (`core_material`, `clad_material`, `core_thickness_nm > 0`,
`n_core_1550 > n_clad_1550 > 1`, finite `dn_dt`, plus optional `etch_nm >= 0`,
`slab_thickness_nm >= 0`, `ng_core_1550 > 1`, etc.); omitting `stack` keeps the
legacy SOI reference fallback for backward compatibility. Supplying `pdk.stack`
with a built-in `stack_id` returns `SCHEMA_ERROR`. Save the entire spec with the
run. The second branch of `pdk-guardrails.v1.schema.json` is the closed extension
schema, mirrored in the experiment schema and checked by regression. The first
branch validates the built-in catalog with `$defs.stack` extensible via
`stacks.additionalProperties` and non-empty unique alias arrays. Missing, extra,
nonnumeric or nonpositive fields are schema errors. Minima cannot decrease,
maxima cannot increase, and the wavelength interval must be nonempty. Rejection
never clips inputs. This extends the selected platform's design rules without
registering new native adapters or granting filesystem access.

The pack bounds are in the registry units. Each trial includes corner offsets.
Solver-recognized parameter aliases (`param_aliases` and `pack_param_aliases`,
such as `w`/`wg_width` -> `width`, `power` -> `heater_power_mw`, and
pack-specific thermal/circuit aliases) are canonicalized across all four layers
before enforcing geometry minimums and device-pack bounds; duplicate canonical
parameters return `SCHEMA_ERROR`. Geometry aliases are converted to nm, and
known device-pack parameters convert compatible same-dimension units (length
`nm`/`um`/`µm`/`μm`/`m`, power `mW`/`W`, angle `deg`/`rad`, dimensionless
`1`/`unitless`, temperature `K`) into the rule unit before checking `[min, max]`;
incompatible units on known pack parameters return `SCHEMA_ERROR`. During Python
execution, a deep execution copy normalizes aliased names and compatible units
to canonical pack units without mutating the persisted spec. Because the current
open-numerical L1 FDMS/Sellmeier kernel models SOI 220 nm only, `L1_fast_physics`
requests on `sin_400nm` or `custom` stacks are deterministically rejected with
`GUARDRAIL_REJECTED` (use `L0_analytic` demo or `L2_high_fidelity_lumerical`
until multi-stack L1 kernels land). Custom `pdk.stack` objects reject
whitespace-only material names and derive omitted `slab_thickness_nm`/`etch_nm`
consistently (`slab=0, etch=core_thickness_nm` when both omitted) before
enforcing merged thickness and index-contrast bounds across all four layers.
Width, radius and gap rules also respect the feature minimum. Passive loss goal
checks cover `il_db`, `il_max_db`, `insertion_loss_db`, `modal_il_max_db`, and
`native_t_el_max_db`. L1 geometry qualification and EIM retain their separate
ranges. The dispersion interval is the shared L1 overlap used as a conservative
policy for both stacks. Frey temperature polynomial columns and Malitson pairs
are used only by the existing Si/silica EIM. SiN uses the existing reference
index and slope. Group index is the local linear estimate n - lambda dn/dlambda.
Corner arrays describe reference offsets, never additional automatic trials.
These are engineering defaults, not calibrated foundry rules.

These optional `solver_settings` fields are checked at preflight:
`mesh_nm`, `ppw`, `pml_um`, `boundary_um`, `thermal_margin_um`, `delta_k`.
The offline HEAT kernels also use `thermal_margin_um` as a lower bound on the
lateral domain margin before adding trench width. Omission preserves each
kernel's default. These fields do not set native properties or prove actual
solver resolution. For a
declared optical mesh, step times reference core index times requested (or
minimum) points per wavelength must fit the shortest wavelength. Check
mesh_accuracy independently. Enforce passive fraction and loss goal feasibility
and the reference cladding/core interval for guided index targets. The thermal
gate also enforces any tightened temperature rise relative to catalog ambient.
Missing evidence never establishes convergence.

### Tool and run protocol

`photonpilot-cli preflight_guardrails` reads a JSON object containing `spec`
on stdin. MCP exposes the same tool. Success returns status ok and elapsed_s.
On rejection use the envelope in `diagnostics.v1.schema.json`. The isolated
worker adds that envelope alongside legacy error or result. The lease holder
sends the nested diagnostic on fail/complete, with the existing payload limits.
Run.diagnostic and terminal Event.data.diagnostic are optional. Run.error
remains text. Go recomputes physics status before accepting an anomaly on
completion. Cancellation, lease fencing, review and approval are unchanged.

- SCHEMA_ERROR requests correction of typed input.
- GUARDRAIL_REJECTED terminates with reject_and_replan and preserves goals.
- PHYSICS_ANOMALY requests review of failed universal gates. Missing evidence
  remains needs_review. Infrastructure failures do not establish physical failure.
- DRC_VIOLATION requires nonempty rule/count/summary records. No layout tool
  runs in P1.

suggested_action contains only a direction. Attempts count failed proposals
within a planning session, including malformed submissions. The third failure
latches human_review, stops further proposals and yields no queued plan.
No retry loop launches a solver. Run `photonpilot-cli bench --suite class_c`
for the separate REJECT_AND_REPLAN fixtures shared by all four layers.

## P2a-1 · Universal v2 backend contract

`solver_backend` is an optional lowercase ID matching `^[a-z][a-z0-9_]{0,63}$`.
Omission keeps the original spec unchanged. Resolve the tier first (demo defaults
to L0, lumerical to L2), then require exactly one enabled default in
`pdk-guardrails.v1.json#solver_backends` matching engine, tier and stack. Explicit
IDs must match the same constraints. A backend never changes the authorized mode,
trial count or tier budget. Explicit `fidelity_tier` and `max_cost_units` must
be supplied together. A missing companion field returns SCHEMA_ERROR. Allow
at least 1, 10 or 100 units per trial for L0, L1 or L2 respectively, within
the authorized run budget. Empty strings and null are invalid dispatch IDs,
tiers and stack IDs. JavaScript undefined is treated as omission for the backend.

| ID | Mode and tier | Engines | Stacks | Provenance and validation |
| --- | --- | --- | --- | --- |
| `l0_analytic` | demo, L0_analytic | all six | SOI, SiN, custom | analytic-demo / demo_only |
| `l1_scipy_fdms` | demo, L1_fast_physics | fdtd, mode_fde, mode_eme, mode_varfdtd, interconnect | soi_220nm | open-numerical / needs_review |
| `l1_scipy_fvm` | demo, L1_fast_physics | heat | soi_220nm | open-numerical / needs_review |
| `l1_femwell` | demo, L1_fast_physics | mode_fde, strip_waveguide / strip only | soi_220nm | open-numerical / needs_review |
| `l2_lumerical_native` | lumerical, L2_high_fidelity_lumerical | all six | SOI, SiN, custom only for approved uploads | lumerical / needs_review |

Default L1 uses scalar modal or thermal kernels within the existing engine models.
Selecting the fdtd engine at L1 does not perform a full-wave FDTD solve.
Native uploads retain the approved mapping and units. The isolated worker
normalizes other aliases and units on a copy. Result v2 now records
`backend_id` and `fidelity_tier` alongside `solver_adapter`, `provenance` and
`validation_status`. The worker writes backend and tier into .mat and .sparam
metadata. Go and Python reject conflicting evidence and require the ID and tier
for explicit selections. Historical implicit results may omit the ID.

Malformed IDs return SCHEMA_ERROR. Unknown, disabled or incompatible choices
return GUARDRAIL_REJECTED. CLI and MCP `preflight_guardrails` resolve capabilities
without opening a host. Runtime availability is checked separately. An enabled
but unregistered backend, missing SciPy or unavailable native Python API raises
DependencyMissing. No other backend is attempted. Workers advertise
`l1_sax_jax` only after the pinned CPU smoke passes for the SOI 220 nm MZI
circuit described in P2b-3. Only the Linux/WSL2 open-source worker advertises
`l1_femwell`, after a pinned vector solve. `l1_pymeep` remains disabled.

To add a plugin, declare the reviewed capability in the catalog with
`default: false`, enable it in a coordinated deployment and call
`solvers.registry.register(id, runner)` from trusted worker code. The runner
accepts `(adapter, spec, **options)`, checks dependencies before solving and
returns a v2 result matching the declared tier and trust labels. Registration
creates one (engine, tier, id) entry per supported engine. No spec selects a
module or executable. Native builder approval remains a separate check.

## PhotonBench reference pairing and M6 rehearsal

In an editable checkout with the worker physics extras, use new directories
outside the checkout. These commands never start a commercial solver.

```sh
python -m photonpilot_worker.cli bench --suite m6_offline --out-dir /external/m6-demo
python -m photonpilot_worker.cli bench --suite paired --reference /external/m6-demo/reference.json --out-dir /external/m6-pairs
```

`benchmarks/photonbench_mini/m6_workstation.py` schedules both MMI variants
(EME and FDTD), strip FDE, HEAT → FDE via .mat, 1×2 EME → INTERCONNECT via
.sparam and planar varFDTD. Each FDTD case runs at mesh_accuracy 2 and 3.
The table stores absolute differences. Offline models ignore the mesh setting,
so equal values establish no convergence. The offline archive is
`offline_reference`, analytic-demo / demo_only. Each upstream artifact is
stored beside reference.json as `<sha256>.mat` or `<sha256>.sparam`.
M6 requests a 16 µm lateral HEAT margin. The suite checks the worker gates,
the exported domain flag and the map's peak before handing off the field.
FDE requires a positive upstream `domain_ok` and compliance with the receiving
temperature cap. A failed or missing upstream flag cannot become a pass.

The external JSON interchange format is `photonbench-reference-v1`. Required
fields are `format`, `reference_source`, `provenance`, `validation_status` and
a nonempty `cases` object keyed by case name. Each value carries the full
`spec`, v2 `result` with backend and tier, finite nonnegative `elapsed_s` and
optional `actual_cost` with numeric `amount` and `unit`. Offline references use
L0 or an L2 adapter fixture explicitly marked `mock_session: true` on the case.
Mock evidence remains analytic-demo / demo_only in comparisons. Only a
`licensed_lumerical_l2` archive may supply commercial references. It requires
`workstation_run_id`, `solver_version`, lumerical / needs_review and matching
L2 records with the engine's exact `<engine>_lumerical` adapter, no mock flag
and no synthetic declarations. These are operator declarations. Independent
verification of the workstation evidence is still required.

`l2_reference.paired_report(path, backends=...)` accepts optional L1 IDs by
engine. Only the L1 side executes. The comparator binds candidate and corner IDs,
freezes physical inputs (including physical boundary conditions such as
`boundary_condition`, never treating `Metal` vs `PML` as discretization),
separates backend-specific discretization settings (`mesh_accuracy`, `num_modes`,
`grid_cells`, `eim_dx_um`, `thermal_step_um`, etc.) into verified
`numerical_settings` (rebuilt from execution evidence; tampered or non-numerical
outer keys are rejected), and enforces a strictly typed `pairing_contract` on
both sides before pairing (`device_pack`, `builder_id`, `stack_id`,
`excitation_port`, `signal_ports`, `mode_order` with `bool` rejected,
`polarization`, `boundary_condition`, engine-true `reference_planes`,
`wavelength_grid_nm`, and `metric_formula`). Any contract type error or mismatch
rejects pairing with `ValueError`.
It verifies artifact digests and recomputes v2 gates.
Each record requires the original Python worker `evidence_bundle.artifact_sha256`
binding the complete execution spec and result. Include the record's
`source_sha256` if used when attaching evidence. The Go report digest uses a
different encoding. Regenerate older offline fixtures that lack the worker
bundle. The digest detects inconsistent records and does not authenticate the
operator. Calibration rejects physically invalid records and missing or
contradictory raw evidence. Fundamental mode index and peak temperature use
the single-trial mode table and thermal extrema. MMI loss and MZI switch
insertion loss are recomputed from the corresponding S columns on the approved
wavelength grid, sorting descending acquisitions first. For the M6 `circuit`
case (`thermo_optic_mzi_switch` with a 3-port 1×2 splitter `.sparam` upstream),
both native INTERCONNECT (`builders_active.py`) and offline L0/L1
(`interconnect_solver.py`) model the same 1×2 splitter → two arms
(`wg_arm_1 = arm_length_um + delta_length_um`, `wg_arm_2 = arm_length_um`,
synchronized with verified readback) → 1×2 Y-branch combiner topology
(`excitation_port: "p1"`, `signal_ports: ["p2"]`) with worst-case passband
insertion loss `-10 log10(min_wl |S(p2, p1, wl)|^2)` and passive energy gate
`sum(|S|^2) <= 1.002`. Both sides require real named `S21` and `S31` blocks in
the upstream `.sparam` (never fabricating missing branch amplitudes), omit
unobserved reflection `S11` rather than zero-filling return loss or aliasing
reflection as crosstalk (goals requiring absent RL/XT fail closed), reject
duplicate `.sparam` `# key:` headers, reject non-`TE0`/non-mode-1 mappings in
INTERCONNECT (including explicit `port_mappings`), and reject non-zero
un-deembedded `reference_planes_um`. For parameterized MMI cases (`fdtd`,
`mode_varfdtd`, `mode_eme`), `reference_planes` normalizes candidate units to
`µm` and records both body-relative offsets (`2.0 µm` for FDTD, `2.3 µm` left /
`2.0 µm` right expansion monitors for varFDTD, `4.0 µm` group boundaries for
EME) and two-level nested per-trial coordinates (`trial_planes_um[candidate_id][corner_id]`) without fabricating
de-embedding; cross-plane pairing is rejected. For `mmi_2x2` (`fdtd` / `mode_eme`), ports (`p1`/`p2`
left, `p3`/`p4` right), `p1` fundamental TE0 excitation, `p3`/`p4` signal ports,
and `IL_max_db` / `modal_excess_loss_max_db` formulas are aligned across tiers;
remaining L0/L1 vs L2 deltas reflect genuine physical-model approximations (1D EIM
vs 3D FDTD / multimode EME) and are preserved honestly without single-case tuning.
Other goals require their own evidence verifiers before inclusion.

`photonbench-pairs-v1` includes reference file and physical spec hashes,
`pairing_contract`, per-side `numerical_settings`, `calibration_mode`
(`licensed_l2_calibration` vs `open_source_offline_check`),
`commercial_dependency` (`true` vs `false`), elapsed seconds, estimated tier
units, separately reported actual costs (null when absent), both solver adapter
IDs, physics status, scientific error rows, and grouped summary statistics.
For dB loss/contrast metrics (`IL_max_db`, `insertion_loss_db`,
`modal_excess_loss_max_db`, `imbalance_max_db`, etc.), primary errors are
reported strictly as absolute dB deltas (`abs_err`, `unit: "dB"`,
`primary_error_kind: "abs_db"`) with `rel_err_pct: null`
(`rel_err_omitted_reason: "db_metric_uses_abs_delta"`). Non-dB metrics with
near-zero reference (`|reference| < 1e-3`) also omit relative percentage error
(`rel_err_pct: null`, `rel_err_omitted_reason: "near_zero_reference"`).
`summary.by_pack_stack_metric` aggregates `count`, `median_abs_err`,
`p95_abs_err`, `max_abs_err`, and independent metric-level `rejection_rate` by
`(device_pack, stack_id, metric)`, while `summary.by_pack_stack` reports
pack/stack group-level `rejection_rate`. When `allow_case_rejections=True`,
per-case validation and missing-artifact `OSError` failures are recorded in
`rejected_cases` without aborting valid cases; the default remains fail-closed.
`l2_reference.open_source_paired_report()` provides a pure open-source
verification entry point that cross-checks archive, record, and upstream
`.mat`/`.sparam` headers (`provenance`, `backend_id`, `fidelity_tier`,
`commercial_dependency`) and rejects any commercial or contradictory markers.
MMI metrics use matched P1 modal samples, summing P2/P3 for 1×2
or P3/P4 for 2×2 before taking the minimum and −10 log10 of that power.
Peak ΔT uses the catalog ambient. No interpolation or native-T substitution.

P2a-2 integration uses `run_suite(output, licensed=True, authorized=True,
runner=..., workstation_run_id=..., solver_version=..., hooks=...)` in trusted
workstation code. Missing authorization or runner raises DependencyMissing.
The injected runner receives the spec and keyword arguments `work_dir` and
`upstream_files`, writes artifacts to work_dir/artifacts and returns the case
record above. Licensed output is refused inside Git worktrees.
`JobHooks` binds an owned Windows Job Object ID to independent process-count,
license-in-use and terminate-job callbacks. Observe an active job holding a
license first, terminate once, then require two zero-process and released-license
observations. Missing hooks record `not_run`. Offline hooks have scope `stub`.
There is no native launcher, license client or process-kill CLI in P2a-1.

## P2b-2 · Exact capability scheduling, lease fencing & WSL2 open-source worker

- **Exact worker registration & heartbeat**:
  - `POST /worker/register` and `POST /worker/heartbeat` record explicit worker capabilities on `WorkerStatus`: `engines`, `backends`, `tiers` (`L0_analytic | L1_fast_physics | L2_high_fidelity_lumerical`), `stacks` (`soi_220nm | sin_400nm | custom`), `packs`, non-empty `worker_version` (SemVer 2.0 `>= 0.3.0`; pre-releases below `0.3.0` such as `0.3.0-rc.1` are rejected), `contract_digest` (canonical SHA-256 hex digest of `packages/contracts/pdk-guardrails.v1.json` with CRLF normalized to LF so Go and Python agree byte-for-byte), `max_concurrency`, `active_jobs` (authoritative sum of active control-plane leases plus worker-reported `external_active_jobs`, never overwritten by lease renewals), `missing_dependencies` (map of `backend_id -> missing_packages[]`), `runtime_kind` (`windows-native | wsl2-linux | linux | macos | container`), `platform`, and server-assigned `credential_scope` (`full | open_source`).
  - Empty or omitted capability lists are never treated as wildcards during claim. On `POST /worker/heartbeat`, explicitly supplying an empty or invalid `worker_version` or `contract_digest` returns `400 invalid_worker` without refreshing `last_seen`.
  - L1 SciPy availability is probed inside the exact target interpreter resolved for L1 execution (`PHOTONPILOT_L1_PYTHON` when configured, otherwise `sys.executable`).
- **Freeze on Approval & legacy snapshot migration**:
  - `POST /api/runs/{id}/approve` (and legacy non-review direct queueing) verifies on-disk upstream assets, pins any omitted `upstream_artifacts[].sha256` from the control-plane store, and atomically freezes `Run.required_capabilities` (`{execution_mode, engine, backend_id, fidelity_tier, stack_id, device_pack, contract_digest}`).
  - On control-plane startup, legacy `queued` runs missing `required_capabilities` are migrated and frozen if their stored spec and assets still validate; unmigratable legacy `queued` runs transition explicitly to `failed` with a `GUARDRAIL_REJECTED` diagnostic rather than stalling in the queue.
  - Subsequent `POST /worker/claim` and `POST /worker/runs/{id}/complete` evaluate strictly against `required_capabilities`; no backend re-guessing or silent downgrade is permitted.
- **Atomic exact-capability claim & lease fencing**:
  - `POST /worker/claim` checks inside the store transaction: worker registered, heartbeat not expired (checked before refreshing `last_seen`), valid SemVer 2.0 `worker_version >= 0.3.0`, matching `contract_digest`, `max_concurrency > 0 && held_leases + external_active_jobs < max_concurrency`, zero `missing_dependencies` for the target `backend_id`, and exact membership across `execution_mode`, `engine`, `backend_id`, `fidelity_tier`, `stack_id`, and `device_pack`. Any mismatch returns `200 {"run": null}` without silent fallback.
  - Successful claims return `{run, lease_id, lease_token, lease_expires_at}`. Leases are bound to `(worker_id, lease_id, lease_token, lease_expires_at)`. Whenever a lease carries a non-empty `lease_id`, all lease-protected endpoints (`heartbeat`, `events`, `artifacts`, `source`, `upstream`, `complete`, `fail`) require an exact matching `lease_id` (`X-Lease-Id` header or JSON `lease_id`), returning `409 Conflict` when missing or mismatched.
  - Once a lease expires or is revoked by the reaper, all calls using that lease — including `heartbeat` and repeat `complete` even if the run already reached `completed` or `failed` — are rejected with `409 Conflict` (`lease_expired` / `lease_revoked`) without polluting run state or assets. Repeat `complete` is idempotent (`200`) only for the same unexpired, non-revoked lease.
  - **Post-cancel stop-notification exception**: when a user cancels a running run while its lease is still unexpired and unrevoked, `POST /worker/runs/{id}/heartbeat` with the matching `(worker_id, lease_id, lease_token)` returns `200 {"cancelled": true, "renewed": false}` as a stop notification without extending `lease_expires_at`; all other endpoints (`events`, `artifacts`, `source`, `upstream`, `complete`, `fail`) return `409 Conflict`.
  - `POST /worker/runs/{id}/complete` enforces exact identity parity (`worker_id`, `execution_mode`, `engine`, `backend_id`, `fidelity_tier`, v2 `result.backend_id` / `result.fidelity_tier` / provenance, and canonical `result.solver_adapter`) against `required_capabilities`, returning `400 identity_mismatch` on tampering, omission, or silent downgrade.
- **Independent open-source credential scope & SHA-256 asset isolation**:
  - `OPEN_SOURCE_WORKER_TOKEN` (or `PHOTONPILOT_OPEN_SOURCE_WORKER_TOKEN`, optional alongside `WORKER_TOKEN` for single-token local dev) authenticates remote/WSL2 open-source workers under scope `open_source`. Open-source credentials are rejected with `403 forbidden_scope` on user APIs, `execution_mode=lumerical`, `L2_high_fidelity_lumerical`, commercial backends (`l2_lumerical_native`), or `full`-scope worker IDs/leases. `scripts/dev.mjs` strips all `*WORKER_TOKEN*` variables from the Pi Harness environment.
  - Asset transfer between Go and workers uses opaque `asset_id` + bidirectional SHA-256 verification: Go requires a valid matching `X-Content-SHA256` header on all worker artifact uploads (`POST /worker/runs/{id}/artifacts`), verifies on-disk content SHA-256 before serving worker downloads, and Python requires an exact matching `X-Asset-Id` response header and symlink-free job directory containment before writing downloaded artifacts to disk.
  - Remote/WSL2 payloads and whitelisted text asset bodies (`.sparam`, `.json`, `.txt`, `.csv`) containing Windows drive paths (`C:\...`, `D:/...`), UNC paths (`\\...`), or commercial license markers (`LM_LICENSE_FILE`, `ANSYS_LICENSE`, `FLEXLM_LICENSE`, `lumapi`, etc.) are rejected fail-closed on Go outbound claim/download, Go inbound upload (`400 forbidden_host_path`), and Python in-memory validation prior to writing to disk; non-whitelisted/unverified binary assets are blocked from remote/open-source worker exchange.
  - `python -m photonpilot_worker.open_source_worker` (or `scripts/start-wsl2-open-source-worker.sh`, which uses an explicit `env -i` allowlist to block all `ANSYS*`/`LUMERICAL*`/`FLEXLM*`/`*LICENSE*`/`WORKER_TOKEN` variables) provides the outbound-only WSL2/Linux open-source worker with real `importlib.util.find_spec` optional dependency probing (`scipy`, `sax`, `jax`, `femwell`, `meep`), zero `lumapi`/license imports, SHA-256 upstream asset verification, and safe refusal of unimplemented PyMeep solvers.

### P2b-3 · Optional SAX/JAX CPU MZI

Install `workers/lumerical[sax-jax]` in the solver interpreter. Registration requires a
successful isolated CPU float64 SAX network and gradient smoke. Restart after changing
dependencies. Explicit `l1_sax_jax` selects `interconnect_sax_jax` only for demo-mode
`L1_fast_physics`, INTERCONNECT, `soi_220nm`, and the `interconnect_circuit` parameterized
`thermo_optic_mzi_switch`. Default routing stays unchanged. Provenance is
`open-numerical` with `needs_review`.

Approval requires one splitter and at least two wavelengths. Nonzero corner
offsets on heater power are rejected. Every SAX trial reports TE0 mode indices
for p1 and p2 on the complete ordered grid. Go recomputes loss from raw complex
amplitudes within each metric's band before sealing. Reflection goals use p1 to
p1. A stale frozen contract digest fails queued jobs on restart with a
`contract_digest_changed` event and preserves the prior approval for review.

One SHA-256 pinned TE0 three-port splitter supplies S21 and S31 on the covered
wavelength grid. The upper arm adds delta length and phase, the lower uses the
base length, and an ideal Y combines to p2. S11 is optional for transmission
and required for return loss. The diagnostic compares the JAX derivative of mean
p2 power per radian with a central difference at ±1e-5 rad (absolute tolerance
1e-9 or relative 1e-7). This checks differentiation only. Legacy L1 thermal
estimates retain pitch, trench width, temperature, power, resistance, crosstalk
and boundary flux fields under strict decoding.

### P2b-4 · Linux / WSL2 vector strip mode

This is an explicit `solver_backend: l1_femwell` for Spec 2.0 only. Select
`demo`, `L1_fast_physics`, `mode_fde`, `strip_waveguide`, parameterized builder
`strip`, stack `soi_220nm`, one nominal candidate, 10 cost units. The v2 mode
table is not trial-indexed. Submit different geometries in separate plans.
No ports, band-scoped goals, assets, heaters, loss or group-index model.
Use `width` (200–1000 nm) and/or `height` (100–300 nm); defaults 500 × 220 nm.
Score `neff` or `te_fraction` at the middle sample (zero-based `points // 2`).
`mesh_nm` is the maximum core step (10–40, default 20, subject to PDK
resolution); `boundary_um` is the silica margin per side (1–3, default 2).
Only `num_modes=2` and `boundary_condition=Metal` are supported, also the defaults.

Femwell solves the full-vector Maxwell eigenproblem on an interface-aligned
triangular X/Z mesh with graded oxide, piecewise constant permittivity, first-order
Nédélec transverse and Lagrange longitudinal fields, and conducting outer walls.
Indices use the shared 295 K dispersion model, not a licensed material database.
The two eigenpairs are sorted by descending real effective index. Mode 1 must be
guided, TE-like (integrated transverse Ex intensity fraction > 0.5), separated
by > 1e-6 in index, with |Im(neff)| ≤ 1e-8. Never promote a lower TE mode over
a TM fundamental. `mode_table.overlap` is that TE fraction, not coupling efficiency.
The adapter `mode_fde_femwell` reports `open-numerical / needs_review`.
No eigen-residual is manufactured. A mesh study is not solver sign-off.

Reproduce from the repository root on Linux or WSL2 (tested with Python 3.12):

```bash
python3.12 -m venv "$HOME/pp-fem"
source "$HOME/pp-fem/bin/activate"
python -m pip install './workers/lumerical[femwell]'
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON_BIN="$VIRTUAL_ENV/bin/python" bash scripts/start-wsl2-open-source-worker.sh --probe-only
python -m unittest discover -s workers/lumerical/tests -p test_femwell.py -v
(cd services/control-plane && PHOTONPILOT_TEST_FEMWELL_PYTHON="$VIRTUAL_ENV/bin/python" \
  go test -count=1 -v -run Femwell ./internal/controlplane)
```

Only a dedicated `open_source` credential can claim this backend. Launch the
same script without `--probe-only` after provisioning the existing worker token
and control-plane URL outside Git. The smoke runs in the worker interpreter,
not a separate `PHOTONPILOT_L1_PYTHON`. Restart after dependency changes.
Failed smoke, missing pins or unsupported platform never select a substitute.
Normal CI checks the uninstalled path and contract without installing Femwell.

To archive the original solver records (no commercial inputs required):

```bash
python - <<'PY' > "$HOME/strip-study.json"
import json
from benchmarks.photonbench_mini.m6_workstation import SUITE, case_spec
from benchmarks.photonbench_mini.l2_reference import offline_run, measurements, L1
from photonpilot_worker.guardrails import contract_digest
s = case_spec(next(c for c in SUITE if c.name == "waveguide"))
s.update(fidelity_tier=L1, max_cost_units=10, solver_backend="l1_femwell")
records = []
for h, d in [(40, 2), (20, 2), (10, 2), (20, 3)]:
    r = offline_run(dict(s, solver_settings=dict(mesh_nm=h, boundary_um=d)))
    measurements(r, L1)
    records.append(r)
print(json.dumps(dict(contract_digest=contract_digest(), records=records), allow_nan=False, indent=2))
PY
```

For **local-only** v261 review use `paired_report(path, backends={"mode_fde":
"l1_femwell"}, allow_case_rejections=True)` on an authorized reference archive.
Inspect `rejected_cases` (in particular `hot_mode` is out of scope). Require
matching geometry, material model, cross-section, mode 1 TE polarization, grid
and boundary conditions. Femwell-to-reference MODE FDE pairing additionally
requires all four Metal wall coordinates in µm relative to the core center:
Femwell measures the actual MeshTri extents, while native runs record solver
region/core readback; both must match independently reconstructed approved
builder/mesh geometry. Missing, shifted, contradictory or unequal walls reject
before any neff error row. `boundary_um` on a native reference does not move
the built-in MODE FDE region. For the current SOI strip builder the native
relative walls are [-2.50, 2.50, -1.50, 1.50] µm; default Femwell 500×220 nm,
2 µm margin gives [-2.25, 2.25, -2.11, 2.11] µm. These are **not** a valid
same-domain pair; the equal-wall mock protocol fixture substitutes a different
builder geometry only inside its isolated test, not in production. It is not
a native/v261 baseline. The default native PML is not Metal: do not relabel
old records to make them pair. Verify the native mode fields and dispersion
separately. Without a matching signed-off reference, report error as unavailable,
not as an improvement over 1D EIM. Never commit private archives.
