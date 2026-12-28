"""Deterministic, read-only checks on declared v2 inputs. No solver imports."""
import json
import math
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parent / "contracts"
if not ROOT.is_dir():
    ROOT = Path(__file__).resolve().parents[4] / "packages/contracts"


def contract(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


CATALOG = contract("pdk-guardrails.v1.json")
STACKS = {**CATALOG["stacks"], "custom": dict(CATALOG["stacks"]["soi_220nm"], stack_id="custom")}
THERMAL = CATALOG["thermal"]
LIMITS = CATALOG["limits"]
ACTIONS = {
    "SCHEMA_ERROR": ("error", "correct_schema", "Check field types and required fields"),
    "GUARDRAIL_REJECTED": ("rejected", "reject_and_replan", "Review conflicting physical constraints and replan"),
    "PHYSICS_ANOMALY": ("anomaly", "review_physics", "Inspect convergence and physics evidence"),
    "DRC_VIOLATION": ("rejected", "review_layout", "Inspect layout rules"),
}


def diagnosis(code, message, *, attempt=1, violations=None, elapsed_s=0):
    status, action, hint = ACTIONS[code]
    if code == "DRC_VIOLATION" and not violations:
        raise ValueError("Missing layout violations")
    if attempt >= 3:
        action, hint = "human_review", "Request human review"
    return dict(status=status, suggested_action=hint, elapsed_s=elapsed_s,
                diagnostic=dict(code=code, layer="worker", message=message, attempt=min(3, attempt),
                                k_max=3, retryable=action in ("correct_schema", "review_physics"),
                                recommended_action=action, violations=violations or []))


def violation(spec):
    source = spec["project_source"]
    stack = STACKS[source.get("stack_id", "soi_220nm")]
    limits = source.get("pdk", LIMITS)
    for key, value in limits.items():
        if (value > LIMITS[key] if key.startswith("max_") else value < LIMITS[key]):
            return "PDK relaxation"
    if limits["min_wavelength_nm"] > limits["max_wavelength_nm"]:
        return "PDK band"
    band = spec.get("wavelength_nm")
    if band and not limits["min_wavelength_nm"] <= band["start"] <= band["stop"] <= limits["max_wavelength_nm"]:
        return "dispersion"
    settings = spec.get("solver_settings", {})
    low, high = CATALOG["mesh_accuracy"]
    if not low <= settings.get("mesh_accuracy", low) <= high:
        return "mesh_accuracy"
    for key in ("ppw", "pml_um", "boundary_um", "thermal_margin_um"):
        if key in settings and settings[key] < limits["min_" + key]:
            return key
    if not 0 <= settings.get("delta_k", 0) <= limits["max_delta_k"]:
        return "thermal safety"
    if "mesh_nm" in settings:
        step = settings["mesh_nm"]
        if not 0 < step <= limits["max_mesh_nm"] or (band and
                step * stack["n_core_1550"] * settings.get("ppw", limits["min_ppw"]) > band["start"]):
            return "mesh resolution"
    pack = CATALOG["packs"].get(spec["device_pack"], {})
    for p in spec["parameters"]:
        name, unit = p["name"], p["unit"]
        rule = pack.get(name)
        for row in spec["candidates"]:
            for corner in spec["corners"]:
                x = row["values"][name] + corner["offsets"].get(name, 0)
                if not math.isfinite(x):
                    raise ValueError("Nonfinite trial")
                for key, names in CATALOG["geometry"].items():
                    if name in names:
                        scale = {"nm": 1, "um": 1000, "µm": 1000, "m": 1e9}[unit]
                        if x * scale < max(limits[key], limits["min_feature_nm"]):
                            return key
                if rule and unit == rule["unit"] and not rule["min"] <= x <= rule["max"]:
                    return "device bounds"
                if "bounds" in p and not p["bounds"][0] <= x <= p["bounds"][1]:
                    raise ValueError("Trial outside declared bounds")
    for goal in spec["goals_v2"]:
        metric, target = goal["metric"].lower(), goal["threshold"]
        lower = goal["comparator"] == "gte"
        if metric in CATALOG["passive_ratios"] and (target > 1 if lower else target < 0):
            return "passivity"
        if metric in CATALOG["loss_db"] and not lower and target < 0:
            return "passive loss"
        if metric in ("neff", "n_eff") and (target > stack["n_core_1550"] if lower else target < stack["n_clad_1550"]):
            return "guided index"


def preflight_guardrails(spec):
    from jsonschema import Draft202012Validator
    start = monotonic()
    try:
        validator = Draft202012Validator(contract("experiment.v2.schema.json"))
        if not validator.is_valid(spec):
            raise ValueError("Invalid schema")
        json.dumps(spec, allow_nan=False)
        band = spec.get("wavelength_nm")
        if band and (band["start"] > band["stop"] or (band["points"] == 1) != (band["start"] == band["stop"])):
            raise ValueError("Invalid wavelength sampling")
        for field in ("goals_v2", "corners", "candidates"):
            if len({row["id"] for row in spec[field]}) != len(spec[field]):
                raise ValueError("Duplicate identifier")
        names = {p["name"] for p in spec["parameters"]}
        if (len(names) != len(spec["parameters"]) or
                spec["max_trials"] != len(spec["corners"]) * len(spec["candidates"]) or
                any(set(c["values"]) != names for c in spec["candidates"]) or
                not any(c["id"] == "nominal" for c in spec["corners"]) or
                any(c["offsets"].keys() - names or c["id"] == "nominal" and any(c["offsets"].values())
                    for c in spec["corners"])):
            raise ValueError("Invalid trial matrix")
        issue = violation(spec)
    except (ValueError, KeyError, TypeError, OverflowError):
        return diagnosis("SCHEMA_ERROR", "Invalid experiment or PDK", elapsed_s=monotonic() - start)
    if issue:
        return diagnosis("GUARDRAIL_REJECTED", issue, elapsed_s=monotonic() - start)
    return dict(status="ok", elapsed_s=monotonic() - start)
