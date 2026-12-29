"""Compare a fixed v2 experiment with a saved reference. Never execute the reference."""
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite, log10
from pathlib import Path
from time import perf_counter

from photonpilot_worker.cli import MAX_FILE, no_constant
from photonpilot_worker.guardrails import THERMAL, backend_key, normalize_spec_for_execution, preflight_guardrails
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, tier_cost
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


def measurements(record, tier):
    spec, result = record["spec"], record["result"]
    engine, actual, backend = checked_spec(spec)
    verified = attach_evidence_v2(spec, deepcopy(result))
    if actual != tier or result.get("backend_id") != backend or result.get("fidelity_tier") != actual:
        raise ValueError("Reference tier or backend does not match the recorded solve")
    elapsed, cost = record["elapsed_s"], record.get("actual_cost")
    for value in [elapsed] + ([] if cost is None else [cost["amount"]]):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("Invalid time or cost")
    if cost is not None and (not isinstance(cost["unit"], str) or not cost["unit"].strip()):
        raise ValueError("Actual cost requires a unit")
    out = {}
    for row in result["candidate_results"]:
        key = row["candidate_id"], row["corner_id"]
        metrics = row["metrics_map"]
        values = {goal["metric"]: metrics[goal["metric"]] for goal in spec["goals_v2"]}
        if engine == "mode_fde":
            values["neff"] = metrics["neff"]
        elif engine == "heat":
            values["peak_delta_t_k"] = metrics["max_t_heater_k"] - THERMAL["ambient_k"]
        elif spec["device_pack"] == "mmi_splitter":
            # Use the same modal output pair on each wavelength. Never mix native T and modal S.
            ports = ("p3", "p4") if spec["project_source"]["builder_id"] == "mmi_2x2" else ("p2", "p3")
            samples = [s for s in result["s_matrix"] if (s["candidate_id"], s["corner_id"]) == key]
            grid = spec["wavelength_nm"]
            step = (grid["stop"] - grid["start"]) / max(grid["points"] - 1, 1)
            if len(samples) != grid["points"] or any(
                s["port_in"] != "p1" or abs(s["wavelength_nm"] - grid["start"] - i * step) > 1e-7
                or not all(port in s["outputs"] for port in ports) for i, s in enumerate(samples)
            ):
                raise ValueError("MMI reference needs a complete matched P1 modal grid")
            power = min(sum(x*x for port in ports for x in sample["outputs"][port]) for sample in samples)
            values["modal_total_transmission_min"] = power
            if power <= 0:
                raise ValueError("Undefined MMI excess loss")
            values["modal_excess_loss_max_db"] = -10 * log10(power)
        if not all(isfinite(x) for x in values.values()):
            raise ValueError("Non-finite physical metric")
        out[key] = values
    return out, dict(engine=engine, backend_id=backend, fidelity_tier=tier, elapsed_s=elapsed,
                     provenance=result["provenance"], validation_status=result["validation_status"],
                     physics_status=verified["physics_status"],
                     estimated_cost_units=tier_cost(tier) * spec["max_trials"], actual_cost=cost)


def reference_measurements(record, source):
    if source == LICENSED:
        if record.get("mock_session", False) is not False:
            raise ValueError("A mock session cannot be a licensed reference")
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
    return dict(spec=spec, result=result, elapsed_s=perf_counter() - start)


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
