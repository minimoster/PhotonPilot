"""Compare a fixed v2 experiment with a saved reference. Never execute the reference."""
from copy import deepcopy
from hashlib import sha256
import json
import re
from math import isfinite, log10
from pathlib import Path
from time import perf_counter

from photonpilot_worker.device_packs import ports_for_pack
from photonpilot_worker.engines.passive_common import _compute_spectral_metrics, wavelength_grid
from photonpilot_worker.cli import MAX_FILE, no_constant
from photonpilot_worker.guardrails import THERMAL, backend_key, normalize_spec_for_execution, preflight_guardrails
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, is_finite, tier_cost, verify_execution_evidence
from photonpilot_worker.solvers import select

OFFLINE = "offline_reference"
LICENSED = "licensed_lumerical_l2"
L1 = "L1_fast_physics"
L2 = "L2_high_fidelity_lumerical"


def fingerprint(spec):
    """Freeze every input except dispatch and its budget, including artifact hashes."""
    physical = {k: v for k, v in spec.items()
                if k not in {"execution_mode", "solver_backend", "fidelity_tier", "max_cost_units"}}
    return sha256(json.dumps(physical, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked_spec(spec):
    report = preflight_guardrails(spec)
    if report["status"] != "ok":
        raise ValueError(report["diagnostic"]["message"])
    return backend_key(spec)


def _samples(spec, result, key):
    samples = sorted((s for s in (result.get("s_matrix") or [])
                      if (s["candidate_id"], s["corner_id"]) == key), key=lambda s: s["wavelength_nm"])
    grid = wavelength_grid(spec)
    if len(samples) != len(grid) or any(
        s["port_in"] != "p1" or abs(s["wavelength_nm"] - wl) > 1e-7 for s, wl in zip(samples, grid)
    ):
        raise ValueError("Reference needs a complete matched P1 modal grid")
    return samples


def _mmi_values(spec, samples):
    builder = spec["project_source"].get("builder_id")
    ports = ports_for_pack("mmi_splitter", builder, spec.get("port_mappings"))
    if len(set(ports)) != len(ports) or set(ports) not in ({"p1", "p2", "p3"}, {"p1", "p2", "p3", "p4"}):
        raise ValueError("Ambiguous MMI port mapping")
    if any(set(s["outputs"]) != set(ports) for s in samples):
        raise ValueError("MMI outputs do not match the approved port mapping")
    pair = ("p3", "p4") if len(ports) == 4 else ("p2", "p3")
    if builder in ("mmi_1x2", "mmi_2x2") and (builder == "mmi_2x2") != (len(ports) == 4):
        raise ValueError("MMI builder conflicts with port mapping")
    spectrum = [(s["wavelength_nm"], s["outputs"]) for s in samples]
    values = {}
    for goal in spec["goals_v2"]:
        if goal["metric"] != "IL_max_db" or goal.get("port_in", "p1") != "p1":
            raise ValueError("Unsupported MMI calibration metric or excitation")
        port = goal.get("port_out") or pair[0]
        band = goal.get("band_nm")
        if port not in pair or (band and not any(band[0] <= wl <= band[1] for wl, _ in spectrum)):
            raise ValueError("Missing MMI output or sub-band evidence")
        # Reuse the worker's exact half-even rounding for the requested port and band.
        values["IL_max_db"] = _compute_spectral_metrics(
            "mmi_splitter", list(ports), spectrum, builder_id=builder,
            port_in="p1", port_out=port, band_nm=band)["IL_max_db"]
    power = min(sum(x*x for port in pair for x in outputs[port]) for _, outputs in spectrum)
    if power <= 0:
        raise ValueError("Undefined MMI excess loss")
    return values, dict(modal_total_transmission_min=power, modal_excess_loss_max_db=-10 * log10(power))


def _verified_values(spec, result, row):
    engine = spec["engine"]
    key = row["candidate_id"], row["corner_id"]
    metrics = row["metrics_map"]
    derived = {}
    tolerance = 5.1e-7
    if engine in ("mode_fde", "heat") and spec["max_trials"] != 1:
        raise ValueError("A single mode table or thermal summary cannot verify multiple trials")
    if engine == "mode_fde":
        modes = [mode for mode in result.get("mode_table") or []
                 if isinstance(mode, dict) and mode.get("mode_index") == 1]
        if len(modes) != 1 or not is_finite(modes[0].get("neff")):
            raise ValueError("Missing or ambiguous fundamental mode evidence")
        raw = {"neff": modes[0]["neff"]}
    elif engine == "heat":
        thermal = result.get("thermal_summary") or {}
        peak = thermal.get("max_k")
        if thermal.get("domain_ok") is not True or not is_finite(peak):
            raise ValueError("Missing valid thermal extrema")
        raw = {"max_t_heater_k": peak}
        tolerance = 5.1e-5  # thermal_summary rounds to four decimal places
        derived["peak_delta_t_k"] = peak - THERMAL["ambient_k"]
    elif spec["device_pack"] == "mmi_splitter":
        raw, derived = _mmi_values(spec, _samples(spec, result, key))
    elif engine == "interconnect" and spec["project_source"].get("builder_id") == "thermo_optic_mzi_switch":
        samples = _samples(spec, result, key)
        native = spec["execution_mode"] == "lumerical"
        raw = {}
        for goal in spec["goals_v2"]:
            if goal["metric"] not in ("insertion_loss_db", "IL_max_db") or goal.get("port_in", "p1") != "p1":
                raise ValueError("No raw evidence verifier for goal")
            band = goal.get("band_nm")
            if band is not None:
                scoped = [s for s in samples if band[0] - 1e-9 <= s["wavelength_nm"] <= band[1] + 1e-9]
                if not scoped:
                    raise ValueError("Missing circuit sub-band evidence")
            else:
                scoped = samples
            req_out = goal.get("port_out")
            outputs = (req_out,) if req_out else (("p2",) if native else ("p3", "p4"))
            if any(not all(port in s["outputs"] for port in outputs) for s in scoped):
                raise ValueError("Missing circuit transmission evidence")
            powers = [max(sum(x*x for x in s["outputs"][port]) for port in outputs) for s in scoped]
            raw[goal["metric"]] = -10 * log10(max(1e-12, min(powers)))
    else:
        raise ValueError("No raw evidence verifier for this calibration case")
    if any(goal["metric"] not in raw for goal in spec["goals_v2"]):
        raise ValueError("No raw evidence verifier for goal")
    for name, expected in raw.items():
        if name not in metrics or abs(metrics[name] - expected) > tolerance:
            raise ValueError(f"{name} inconsistent with raw evidence")
    return {**raw, **derived}


def measurements(record, tier):
    spec, result = record["spec"], record["result"]
    engine, actual, backend = checked_spec(spec)
    if actual != tier or result.get("backend_id") != backend or result.get("fidelity_tier") != actual:
        raise ValueError("Reference tier or backend does not match the recorded solve")
    verified = verify_execution_evidence(spec, result, source_sha256=record.get("source_sha256", ""))
    if verified["physics_status"] == "physically_invalid" or result.get("physics_status") == "physically_invalid":
        raise ValueError("physically_invalid records cannot supply calibration evidence")
    if not isinstance(result.get("solver_adapter"), str) or not result["solver_adapter"].strip():
        raise ValueError("Missing solver_adapter")
    elapsed, cost = record["elapsed_s"], record.get("actual_cost")
    for value in [elapsed] + ([] if cost is None else [cost["amount"]]):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("Invalid time or cost")
    if cost is not None and (not isinstance(cost["unit"], str) or not cost["unit"].strip()):
        raise ValueError("Actual cost requires a unit")
    out = {}
    for row in result["candidate_results"]:
        key = row["candidate_id"], row["corner_id"]
        out[key] = _verified_values(spec, result, row)
    return out, dict(engine=engine, solver_adapter=result["solver_adapter"], backend_id=backend,
                     fidelity_tier=tier, elapsed_s=elapsed,
                     provenance=result["provenance"], validation_status=result["validation_status"],
                     physics_status=verified["physics_status"],
                     estimated_cost_units=tier_cost(tier) * spec["max_trials"], actual_cost=cost)


def reference_measurements(record, source):
    if source == LICENSED:
        if any(obj.get(flag, False) is not False for obj in (record, record["result"])
               for flag in ("mock_session", "synthetic", "demo_only", "stub", "mock", "surrogate")):
            raise ValueError("A mock session cannot be a licensed reference")
        result = record["result"]
        expected = record["spec"]["engine"] + "_lumerical"
        if result.get("solver_adapter") != expected:
            raise ValueError("Licensed reference requires the engine's native solver_adapter")
        declarations = [obj.get(field) for obj in (record, result, record["spec"])
                        for field in ("summary", "assumptions", "model_assumptions", "provenance", "reference_source")]
        if re.search(r"analytic|demo|surrogate|stub|mock|synthetic|simulated data|offline|l1_|scipy|open-numerical",
                     json.dumps(declarations, ensure_ascii=False), re.I):
            raise ValueError("Synthetic declaration contradicts licensed reference")
        return measurements(record, L2)
    if source != OFFLINE:
        raise ValueError("Unknown reference source")
    if record.get("mock_session") is True:
        # Check the adapter wire contract first, then explicitly label the simulated evidence.
        values, info = measurements(record, L2)
        info.update(mock_session=True, provenance="analytic-demo", validation_status="demo_only")
        return values, info
    return measurements(record, "L0_analytic")


def compare(candidate, reference, source):
    digest = fingerprint(reference["spec"])
    if fingerprint(candidate["spec"]) != digest:
        raise ValueError("Mismatched physical specs")
    ref, right = reference_measurements(reference, source)
    proxy, left = measurements(candidate, L1)
    rows = []
    for cid, kid in sorted(ref):
        for name, expected in sorted(ref[cid, kid].items()):
            observed = proxy[cid, kid][name]
            error = abs(observed - expected)
            rows.append(dict(candidate_id=cid, corner_id=kid, metric=name, proxy=observed,
                             reference=expected, absolute_error=error,
                             relative_error=error / abs(expected) if expected else None))
    return dict(reference_source=source, spec_sha256=digest, proxy=left, reference=right, errors=rows)


def offline_run(spec, *, work_dir=None, upstream_files=None):
    """Only local L0/L1 adapters. Never dispatch a loaded L2 spec."""
    if spec["execution_mode"] != "demo" or checked_spec(spec)[1] not in ("L0_analytic", L1):
        raise ValueError("Offline runner requires a demo spec")
    options = {"work_dir": work_dir}
    if upstream_files:
        options["upstream_files"] = upstream_files
    start = perf_counter()
    result = select(spec).run(normalize_spec_for_execution(spec), **options)
    elapsed = perf_counter() - start
    return dict(spec=spec, result=attach_evidence_v2(spec, result), elapsed_s=elapsed)


def paired_report(path, *, backends=None):
    """Read data only. The only paths derived from records are pinned, local artifact digests."""
    path = Path(path).resolve()
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("Reference archive exceeds 32 MiB")
    archive = json.loads(raw.decode("utf-8-sig"), parse_constant=no_constant)
    source = archive["reference_source"]
    if archive["format"] != "photonbench-reference-v1" or source not in (OFFLINE, LICENSED):
        raise ValueError("Invalid reference format")
    if source == LICENSED and not all(isinstance(archive.get(k), str) and archive[k].strip()
                                     for k in ("workstation_run_id", "solver_version")):
        raise ValueError("Licensed references require workstation run ID and solver version")
    expected = ("lumerical", "needs_review") if source == LICENSED else ("analytic-demo", "demo_only")
    if (archive.get("provenance"), archive.get("validation_status")) != expected:
        raise ValueError("Inconsistent archive provenance")
    cases = archive["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Empty reference archive")
    pairs = {}
    for name, ref in sorted(cases.items()):
        reference_measurements(ref, source)
        spec = deepcopy(ref["spec"])
        spec.update(execution_mode="demo", fidelity_tier=L1, max_cost_units=tier_cost(L1)*spec["max_trials"])
        spec.pop("solver_backend", None)
        if backends and spec["engine"] in backends:
            spec["solver_backend"] = backends[spec["engine"]]
        spec["solver_backend"] = checked_spec(spec)[2]
        files = {}
        for artifact in spec.get("upstream_artifacts", []):
            suffix = {"temperature_map": ".mat", "sparam_compact_model": ".sparam"}[artifact["role"]]
            digest = artifact.get("sha256")
            if not digest:
                raise ValueError("Unpinned reference input")
            local = (path.parent / (digest + suffix)).resolve()
            if local.parent != path.parent or sha256(local.read_bytes()).hexdigest() != digest:
                raise ValueError("Reference artifact mismatch")
            files[artifact["asset_id"]] = local
        proxy = offline_run(spec, upstream_files=files)
        pairs[name] = compare(proxy, ref, source)
    return dict(format="photonbench-pairs-v1", reference_source=source, validation_status="needs_review",
                workstation_run_id=archive.get("workstation_run_id"), solver_version=archive.get("solver_version"),
                reference_sha256=sha256(raw).hexdigest(), pairs=pairs)
