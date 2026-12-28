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

DIMENSIONS = {
    "nm": ("length", 1.0),
    "um": ("length", 1000.0),
    "µm": ("length", 1000.0),
    "μm": ("length", 1000.0),
    "m": ("length", 1e9),
    "mW": ("power", 1.0),
    "W": ("power", 1000.0),
    "deg": ("angle", 1.0),
    "rad": ("angle", 180.0 / math.pi),
    "1": ("dimless", 1.0),
    "unitless": ("dimless", 1.0),
    "K": ("temp", 1.0),
}


def convert_unit(value, from_unit, to_unit):
    if from_unit == to_unit:
        return float(value)
    src = DIMENSIONS.get(from_unit)
    dst = DIMENSIONS.get(to_unit)
    if src is None or dst is None or src[0] != dst[0]:
        raise ValueError(f"Incompatible unit {from_unit!r} for rule unit {to_unit!r}")
    return float(value) * (src[1] / dst[1])


def resolve_stack(spec):
    source = (spec or {}).get("project_source") or {}
    stack_id = source.get("stack_id") or "soi_220nm"
    base = dict(STACKS.get(stack_id, STACKS["soi_220nm"]))
    pdk = source.get("pdk")
    if stack_id == "custom" and isinstance(pdk, dict) and isinstance(pdk.get("stack"), dict):
        custom = pdk["stack"]
        base.update(custom)
        if "ng_core_1550" not in custom:
            base["ng_core_1550"] = base["n_core_1550"] - 1.55 * base["dn_dlambda_um"]
        if "etch_nm" not in custom and "slab_thickness_nm" in custom:
            base["etch_nm"] = max(0.0, base["core_thickness_nm"] - base["slab_thickness_nm"])
    return base


def max_temp_cap_k(spec):
    pdk = ((spec or {}).get("project_source") or {}).get("pdk")
    delta_k = pdk["max_delta_k"] if isinstance(pdk, dict) and "max_delta_k" in pdk else LIMITS["max_delta_k"]
    return float(THERMAL["ambient_k"]) + float(delta_k)


def _clip(text, fallback="Error"):
    s = str(text).strip() if text is not None else ""
    return (s or fallback)[:300]


def diagnosis(code, message, *, attempt=1, violations=None, elapsed_s=0):
    status, action, hint = ACTIONS[code]
    if code == "DRC_VIOLATION" and not violations:
        raise ValueError("Missing layout violations")
    if attempt >= 3:
        action, hint = "human_review", "Request human review"
    clipped_violations = [
        dict(rule=_clip(v["rule"], "rule"), count=v["count"], summary=_clip(v["summary"], "violation"))
        for v in (violations or [])
    ]
    return dict(status=status, suggested_action=hint, elapsed_s=elapsed_s,
                diagnostic=dict(code=code, layer="worker", message=_clip(message), attempt=min(3, attempt),
                                k_max=3, retryable=action in ("correct_schema", "review_physics"),
                                recommended_action=action, violations=clipped_violations))


def violation(spec):
    source = spec["project_source"]
    stack_id = source.get("stack_id", "soi_220nm")
    pdk = source.get("pdk")
    if isinstance(pdk, dict) and "stack" in pdk:
        if stack_id != "custom":
            raise ValueError("Custom stack requires stack_id 'custom'")
        cs = pdk["stack"]
        if cs["n_core_1550"] <= cs["n_clad_1550"]:
            return "stack index contrast"
        if "etch_nm" in cs and cs["etch_nm"] > cs["core_thickness_nm"]:
            return "stack etch depth"
        if "slab_thickness_nm" in cs and cs["slab_thickness_nm"] >= cs["core_thickness_nm"]:
            return "stack slab thickness"
        if ("etch_nm" in cs and "slab_thickness_nm" in cs and
                cs["etch_nm"] + cs["slab_thickness_nm"] > cs["core_thickness_nm"] + 1e-9):
            return "stack thickness"
        if "ng_core_1550" in cs and cs["ng_core_1550"] < cs["n_clad_1550"]:
            return "stack group index"
    stack = resolve_stack(spec)
    limits = pdk if isinstance(pdk, dict) else LIMITS
    for key, base in LIMITS.items():
        value = limits[key]
        if (value > base if key.startswith("max_") else value < base):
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
                        nm = convert_unit(x, unit, "nm")
                        if nm < max(limits[key], limits["min_feature_nm"]):
                            return key
                if rule:
                    converted = convert_unit(x, unit, rule["unit"])
                    if not rule["min"] <= converted <= rule["max"]:
                        return "device bounds"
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
        if issue:
            return diagnosis("GUARDRAIL_REJECTED", issue, elapsed_s=monotonic() - start)
        for p in spec["parameters"]:
            if "bounds" not in p:
                continue
            lo, hi = p["bounds"]
            if lo > hi:
                raise ValueError("Invalid parameter bounds")
            name = p["name"]
            for row in spec["candidates"]:
                for corner in spec["corners"]:
                    x = row["values"][name] + corner["offsets"].get(name, 0)
                    if not lo <= x <= hi:
                        raise ValueError("Trial outside declared bounds")
    except (ValueError, KeyError, TypeError, OverflowError):
        return diagnosis("SCHEMA_ERROR", "Invalid experiment or PDK", elapsed_s=monotonic() - start)
    return dict(status="ok", elapsed_s=monotonic() - start)
