"""Universal v2 physics gate evaluator with exact parity to Go reviewPhysicsV2."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import re
from typing import Any
from .guardrails import THERMAL, backend_key, max_temp_cap_k

RUBRIC_V2 = "universal-gates-v2"
GATE_IDS_V2 = (
    "solver_convergence",
    "passive_energy_passivity",
    "mode_or_boundary_integrity",
    "thermal_safety_and_domain",
    "goal_verdict_consistency",
)
ARTIFACT_KINDS = {
    "temperature_map": "mat",
    "sparam_compact_model": "sparam",
    "project_manifest": "json",
}
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_V1_FORBIDDEN_FIELDS = (
    "metrics",
    "spectra",
    "mode_data",
    "thermal_estimates",
    "native_spectra",
    "heldout_spectra",
    "te1_leakage",
)


def is_finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def within(value: Any, lo: float, hi: float) -> bool:
    return is_finite(value) and lo <= value <= hi


def valid_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 160


def valid_metrics(mapping: Any) -> bool:
    if mapping is None:
        return True
    if not isinstance(mapping, dict) or len(mapping) > 128:
        return False
    return all(valid_text(k) and is_finite(v) for k, v in mapping.items())


def effective_tier(spec: dict[str, Any]) -> str:
    tier = spec.get("fidelity_tier")
    if tier:
        return tier
    return "L0_analytic" if spec.get("execution_mode") == "demo" else "L2_high_fidelity_lumerical"


def tier_cost(tier: str) -> int:
    return {"L0_analytic": 1, "L1_fast_physics": 10, "L2_high_fidelity_lumerical": 100}.get(tier, 0)


def expected_provenance_status(spec: dict[str, Any]) -> tuple[str, str]:
    mode = spec.get("execution_mode")
    tier = effective_tier(spec)
    if mode == "lumerical":
        return "lumerical", "needs_review"
    if tier == "L1_fast_physics":
        return "open-numerical", "needs_review"
    return "analytic-demo", "demo_only"


def peak_power(s_matrix: list[dict[str, Any]] | None) -> float:
    """Stable port-sorted summation matching Go physics_v2.go peakPower."""
    peak = 0.0
    for sample in s_matrix or ():
        power = 0.0
        outputs = sample["outputs"]
        for port in sorted(outputs):
            re_val, im_val = outputs[port]
            power += float(re_val) * float(re_val) + float(im_val) * float(im_val)
        if power > peak:
            peak = power
    return peak


def _gate(gate_id: str, status: str, measured: float | None, threshold: float | None, message: str) -> dict[str, Any]:
    return {
        "gate_id": gate_id,
        "status": status,
        "measured": measured,
        "threshold": threshold,
        "message": message,
    }


def _validate_fdtd_spectra(spec: dict, result: dict) -> None:
    # Local imports avoid a cycle with passive_common's provenance helpers.
    from .device_packs import ports_for_pack
    from .engines.passive_common import compute_trial_metrics_and_verdicts, wavelength_grid, native_mmi, mmi_column

    ports = list(ports_for_pack(spec["device_pack"], spec["project_source"].get("builder_id"),
                                spec.get("port_mappings")))
    grid = wavelength_grid(spec)
    trials = {(r["candidate_id"], r["corner_id"]): {"ports": ports, "s_by_wl": []}
              for r in result["candidate_results"]}
    source, modes = mmi_column(spec) if native_mmi(spec) else (ports[0], None)
    for sample in result.get("s_matrix") or []:
        if sample["port_in"] != source or set(sample["outputs"]) != set(ports):
            raise ValueError("FDTD port mismatch")
        trial = trials[sample["candidate_id"], sample["corner_id"]]
        if modes:
            if sample.get("mode_indices") != modes:
                raise ValueError("FDTD mode mismatch")
            trial.update(port_in=source, mode_indices=modes)
            if "native_t" in sample:
                trial.setdefault("t_rows", []).append((sample["wavelength_nm"], sample["native_t"]))
        trial["s_by_wl"].append((sample["wavelength_nm"], sample["outputs"]))
    for trial in trials.values():
        trial["s_by_wl"].sort()
        if "t_rows" in trial:
            trial["native_t"] = [row for _, row in sorted(trial["t_rows"])]
        if [wl for wl, _ in trial["s_by_wl"]] != grid:
            raise ValueError("FDTD spectrum does not cover approved grid")
    for row in result["candidate_results"]:
        cid = row["candidate_id"]
        metrics, verdicts, passes = compute_trial_metrics_and_verdicts(
            spec, trials[cid, row["corner_id"]], trials.get((cid, "nominal"))
        )
        if modes and "native_T_IM_max_db" not in metrics and any(
            k in row["metrics_map"] for k in ("native_T_IM_max_db", "native_T_EL_max_db", "imbalance_max_db")
        ):
            raise ValueError("Missing native T evidence")
        if any(row["metrics_map"].get(k) != v for k, v in metrics.items()):
            raise ValueError("FDTD metrics inconsistent with S spectrum")
        for alias in ("il_db", "il_max_db"):
            if modes and alias in row["metrics_map"] and alias not in metrics and row["metrics_map"][alias] != metrics["IL_max_db"]:
                raise ValueError("FDTD metrics inconsistent with S spectrum")
        if row["goal_verdicts"] != verdicts or row["numeric_passes"] != passes:
            raise ValueError("goal_verdict_consistency: FDTD verdict mismatch")


def _validate_femwell(spec, result):
    from .engines.passive_common import resolve_trial_tuples, wavelength_grid
    from .engines.femwell_solver import triangle_count
    from .solvers.l1_fdms import material_indices

    table = result.get("mode_table") or []
    if (result.get("solver_adapter") != "mode_fde_femwell" or len(table) != 2
            or result.get("s_matrix") or result.get("produced_artifacts")
            or len(result["candidate_results"]) != 1):
        raise ValueError("Invalid Femwell mode evidence")
    for i, mode in enumerate(table, 1):
        if (not isinstance(mode, dict) or type(mode.get("mode_index")) is not int
                or mode["mode_index"] != i or not is_finite(mode.get("neff"))
                or not within(mode.get("overlap"), 0, 1)):
            raise ValueError("Invalid Femwell mode row")
    m = result["candidate_results"][0]["metrics_map"]
    [(_, _, values)], _ = resolve_trial_tuples(spec)
    grid = wavelength_grid(spec)
    wl = grid[len(grid) // 2]
    si, oxide = material_indices(wl / 1000)
    k = spec.get("solver_settings") or {}
    expected = dict(width_nm=values.get("width", 500), height_nm=values.get("height", 220),
                    mesh_nm=k.get("mesh_nm", 20), boundary_um=k.get("boundary_um", 2),
                    wavelength_nm=wl, n_core=si, n_clad=oxide, neff=table[0]["neff"],
                    te_fraction=table[0]["overlap"])
    width_um, height_um = expected["width_nm"] / 1000, expected["height_nm"] / 1000
    margin_um = expected["boundary_um"]
    expected.update(fde_x_min_um=-width_um / 2 - margin_um, fde_x_max_um=width_um / 2 + margin_um,
                    fde_z_min_um=-height_um / 2 - margin_um, fde_z_max_um=height_um / 2 + margin_um)
    triangles = triangle_count(expected["width_nm"], expected["height_nm"], expected["mesh_nm"],
                               expected["boundary_um"])
    if (not 0 < table[1]["neff"] < table[0]["neff"] - 1e-6 or table[0]["overlap"] <= 0.5
            or not oxide < table[0]["neff"] < si or type(m.get("triangles")) is not int
            or m["triangles"] != triangles
            or any(key not in m or abs(m[key] - v) > 1e-9 for key, v in expected.items())):
        raise ValueError("Inconsistent Femwell fundamental mode or cross-section")


def _validate_sax_spectra(spec, result):
    from .engines.passive_common import wavelength_grid

    grid = wavelength_grid(spec)
    trials = {}
    for sample in result.get("s_matrix") or ():
        if (sample["port_in"] != "p1" or sample.get("mode_indices") != {"p1": 1, "p2": 1}
                or set(sample["outputs"]) not in ({"p2"}, {"p1", "p2"}) or sample.get("native_t") is not None):
            raise ValueError("SAX requires TE0 p1 to p2 with optional S11")
        trials.setdefault((sample["candidate_id"], sample["corner_id"]), []).append(sample)
    goals = {g["metric"]: g for g in spec["goals_v2"]}
    losses = {"insertion_loss_db", "IL_max_db", "il_db", "il_max_db"}
    for row in result["candidate_results"]:
        samples = trials.get((row["candidate_id"], row["corner_id"]), [])
        if len(grid) < 2 or [s["wavelength_nm"] for s in samples] != grid:
            raise ValueError("Incomplete SAX wavelength grid")
        metrics = row["metrics_map"]
        if not losses.intersection(metrics):
            raise ValueError("Missing SAX insertion loss")
        transmission = [sum(x*x for x in s["outputs"]["p2"]) for s in samples]
        if not any(transmission):
            raise ValueError("Zero SAX transmission spectrum")
        for name in losses.intersection(metrics):
            goal = goals.get(name, {})
            if goal.get("port_in", "p1") != "p1" or goal.get("port_out", "p2") != "p2":
                raise ValueError("Invalid SAX transmission ports")
            lo, hi = goal.get("band_nm") or (grid[0], grid[-1])
            powers = [power for wl, power in zip(grid, transmission) if lo - 1e-9 <= wl <= hi + 1e-9]
            if not powers or abs(metrics[name] + 10*math.log10(max(1e-12, min(powers)))) > 5.01e-7:
                raise ValueError("SAX insertion loss inconsistent with raw spectrum")


def validate_result_v2(result: dict[str, Any], spec: dict[str, Any]) -> None:
    """Validate universal v2 result envelope with parity to Go ValidateResultV2."""
    if spec.get("version") != "2.0" or result.get("schema_version") != "2.0":
        raise ValueError("invalid universal result envelope")
    candidate_results = result.get("candidate_results")
    summary = result.get("summary")
    if (
        not isinstance(candidate_results, list)
        or len(candidate_results) != spec.get("max_trials")
        or not isinstance(summary, str)
        or not summary.strip()
        or len(summary.encode("utf-8")) > 12000
        or any(result.get(field) is not None for field in _V1_FORBIDDEN_FIELDS)
        or bool(result.get("extrapolated", False))
    ):
        raise ValueError("invalid universal result envelope")

    tier = effective_tier(spec)
    provenance, status = expected_provenance_status(spec)
    backend_id = backend_key(spec)[2]
    rep_tier = result.get("fidelity_tier") or ""
    if ("solver_backend" in spec or "backend_id" in result) and (
            result.get("backend_id") != backend_id or rep_tier != tier):
        raise ValueError("invalid result backend or tier")
    rep_cost = result.get("estimated_unit_cost") or 0
    if (
        result.get("provenance") != provenance
        or result.get("validation_status") != status
        or (rep_tier != "" and rep_tier != tier)
        or (rep_cost != 0 and rep_cost != tier_cost(tier))
    ):
        raise ValueError("invalid result provenance or cost")

    from .engines.passive_common import _NATIVE_MMI_METRICS, goal_scope_key, native_mmi

    seen: dict[tuple[str, str], bool] = {
        (c["id"], k["id"]): False
        for c in spec["candidates"]
        for k in spec["corners"]
    }
    goals = spec["goals_v2"]
    is_native_mmi = native_mmi(spec)
    seen_goal_scopes: dict[str, tuple] = {}
    for g in goals:
        m_key = g["metric"]
        if is_native_mmi and m_key in _NATIVE_MMI_METRICS:
            continue
        scope = goal_scope_key(g, is_native_mmi=is_native_mmi)
        if m_key in seen_goal_scopes and seen_goal_scopes[m_key] != scope:
            raise ValueError(f"Conflicting goal scopes for metric '{m_key}'")
        seen_goal_scopes[m_key] = scope

    for row in candidate_results:
        if not isinstance(row, dict):
            raise ValueError("invalid or duplicate trial")
        key = (row.get("candidate_id"), row.get("corner_id"))
        metrics_map = row.get("metrics_map")
        loss_breakdown = row.get("loss_breakdown")
        goal_verdicts = row.get("goal_verdicts")
        if (
            key not in seen
            or seen[key]
            or not isinstance(metrics_map, dict)
            or not valid_metrics(metrics_map)
            or not valid_metrics(loss_breakdown)
            or not isinstance(goal_verdicts, dict)
            or len(goal_verdicts) != len(goals)
        ):
            raise ValueError("invalid or duplicate trial")
        seen[key] = True
        passes = True
        for g in goals:
            gid = g["id"]
            metric = g["metric"]
            if metric not in metrics_map or gid not in goal_verdicts:
                raise ValueError(f"goal_verdict_consistency: {gid}")
            got = goal_verdicts[gid]
            if not isinstance(got, bool):
                raise ValueError(f"goal_verdict_consistency: {gid}")
            if is_native_mmi and metric in _NATIVE_MMI_METRICS:
                passes = passes and got
                continue
            v = metrics_map[metric]
            comp = g["comparator"]
            thr = g["threshold"]
            want = (comp == "lte" and v <= thr) or (comp == "gte" and v >= thr)
            if got != want:
                raise ValueError(f"goal_verdict_consistency: {gid}")
            passes = passes and want
        if not isinstance(row.get("numeric_passes"), bool) or row["numeric_passes"] != passes:
            raise ValueError("goal_verdict_consistency: numeric_passes mismatch")
    if len(seen) != len(candidate_results):
        raise ValueError("incomplete trial set")

    wl = spec.get("wavelength_nm") or {}
    wl_start = wl.get("start", 0.0)
    wl_stop = wl.get("stop", 0.0)
    s_matrix = result.get("s_matrix") or []
    columns: set[tuple[str, str, float, str]] = set()
    for sample in s_matrix:
        if not isinstance(sample, dict):
            raise ValueError("invalid or split S column")
        trial_key = (sample.get("candidate_id"), sample.get("corner_id"))
        wave = sample.get("wavelength_nm")
        port_in = sample.get("port_in")
        outputs = sample.get("outputs")
        col_key = (trial_key[0], trial_key[1], wave, port_in)
        if (
            col_key in columns
            or trial_key not in seen
            or not within(wave, wl_start, wl_stop)
            or wave <= 0
            or not valid_text(port_in)
            or not isinstance(outputs, dict)
            or len(outputs) == 0
        ):
            raise ValueError("invalid or split S column")
        columns.add(col_key)
        for port, z in outputs.items():
            if (
                not valid_text(port)
                or not isinstance(z, (list, tuple))
                or len(z) != 2
                or not is_finite(z[0])
                or not is_finite(z[1])
            ):
                raise ValueError("invalid complex amplitude")
    if backend_id == "l1_sax_jax":
        _validate_sax_spectra(spec, result)
    if backend_id == "l1_femwell":
        _validate_femwell(spec, result)
    if spec.get("engine") == "fdtd":
        _validate_fdtd_spectra(spec, result)
    if peak_power(s_matrix) > 1.002:
        raise ValueError("passive_energy_passivity: column power exceeds 1.002")

    for artifact in result.get("produced_artifacts") or ():
        if (
            not isinstance(artifact, dict)
            or artifact.get("role") not in ARTIFACT_KINDS
            or not valid_text(artifact.get("asset_id"))
            or not isinstance(artifact.get("sha256"), str)
            or not _DIGEST_RE.match(artifact["sha256"])
        ):
            raise ValueError("invalid produced artifact")

    circuit = result.get("circuit_summary")
    if circuit is not None:
        if not isinstance(circuit, dict) or not isinstance(circuit.get("metrics_map"), dict) or not valid_metrics(circuit["metrics_map"]):
            raise ValueError("invalid circuit summary")


def evaluate_v2(spec: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute the 5 fixed-order v2 physics gates matching Go reviewPhysicsV2."""
    validate_result_v2(result, spec)
    gates: list[dict[str, Any]] = []

    # 1. solver_convergence
    convergence = "needs_review"
    residual: float | None = None
    telemetry = result.get("solver_telemetry")
    if isinstance(telemetry, dict):
        residual = telemetry.get("residual")
        diverged = telemetry.get("diverged")
        t_status = telemetry.get("status", "")
        if (
            t_status in ("diverged", "failed")
            or (diverged is True)
            or (residual is not None and not within(residual, 0.0, THERMAL["residual_limit"]))
        ):
            convergence = "fail"
        elif t_status == "converged" and diverged is False and residual is not None:
            convergence = "pass"
    gates.append(
        _gate(
            GATE_IDS_V2[0],
            convergence,
            float(residual) if is_finite(residual) else None,
            THERMAL["residual_limit"],
            "Normalized solver residual and divergence flag",
        )
    )

    # 2. passive_energy_passivity
    s_matrix = result.get("s_matrix") or []
    if len(s_matrix) > 0:
        gates.append(
            _gate(
                GATE_IDS_V2[1],
                "pass",
                peak_power(s_matrix),
                1.002,
                "Maximum supplied power-normalized input column",
            )
        )
    else:
        gates.append(_gate(GATE_IDS_V2[1], "skipped", None, None, "No S columns supplied"))

    # 3. mode_or_boundary_integrity
    mode_status = "needs_review"
    mode_table = result.get("mode_table") or []
    if len(mode_table) > 0:
        mode_status = "pass"
        for m in mode_table:
            idx = m.get("mode_index")
            neff = m.get("neff")
            overlap = m.get("overlap")
            if (
                type(idx) is not int
                or idx < 1
                or not is_finite(neff)
                or neff <= 0
                or not within(overlap, 0.0, 1.0)
            ):
                mode_status = "fail"
    gates.append(
        _gate(
            GATE_IDS_V2[2],
            mode_status,
            None,
            None,
            "Positive effective index and normalized overlap",
        )
    )

    # 4. thermal_safety_and_domain
    thermal_status = "needs_review" if spec.get("engine") == "heat" else "skipped"
    thermal = result.get("thermal_summary")
    if isinstance(thermal, dict):
        thermal_status = "needs_review"
        min_k = thermal.get("min_k")
        max_k = thermal.get("max_k")
        domain_ok = thermal.get("domain_ok")
        if (
            domain_ok is not True
            or not is_finite(min_k)
            or not is_finite(max_k)
            or min_k <= 0
            or max_k < min_k
            or max_k > max_temp_cap_k(spec)
        ):
            thermal_status = "fail"
    gates.append(
        _gate(
            GATE_IDS_V2[3],
            thermal_status,
            None,
            None,
            "Kelvin extrema and domain integrity. Material limits require review.",
        )
    )

    # 5. goal_verdict_consistency (recomputation already enforced by validate_result_v2)
    gates.append(_gate(GATE_IDS_V2[4], "pass", None, None, "All trial comparisons recomputed"))
    return gates


def attach_evidence_v2(
    spec: dict[str, Any],
    result: dict[str, Any],
    source_sha256: str = "",
) -> dict[str, Any]:
    """Attach v2 physics_status, trial failed_gates, and universal-gates-v2 evidence bundle."""
    gates = evaluate_v2(spec, result)
    failed = [g["gate_id"] for g in gates if g["status"] == "fail"]
    verdict, status = ("rejected", "physically_invalid") if failed else ("inconclusive", "needs_review")
    result["physics_status"] = status
    for row in result["candidate_results"]:
        row["physics_ok"] = False
        row["failed_gates"] = list(failed)
    artifact = {k: v for k, v in result.items() if k != "evidence_bundle"}
    digest_obj: dict[str, Any] = {"spec": spec, "result": artifact}
    if source_sha256:
        digest_obj["source_sha256"] = source_sha256
    payload = json.dumps(digest_obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    result["evidence_bundle"] = {
        "rubric_version": RUBRIC_V2,
        "claims": [{"metric": "universal_numeric_screen", "gate_ids": list(GATE_IDS_V2)}],
        "gates": gates,
        "artifact_sha256": hashlib.sha256(payload).hexdigest(),
        "verdict": verdict,
    }
    return result


def verify_execution_evidence(spec: dict, result: dict, *, source_sha256: str = "") -> dict:
    """Check the original worker digest before using any recalculated gate status."""
    original = result.get("evidence_bundle") or {}
    if original.get("rubric_version") != RUBRIC_V2 or not original.get("artifact_sha256"):
        raise ValueError("Missing worker execution evidence")
    verified = attach_evidence_v2(spec, deepcopy(result), source_sha256)
    if original["artifact_sha256"] != verified["evidence_bundle"]["artifact_sha256"]:
        raise ValueError("Spec or result differs from worker execution evidence")
    return verified
