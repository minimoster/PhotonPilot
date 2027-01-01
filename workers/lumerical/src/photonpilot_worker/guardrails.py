"""Deterministic, read-only checks on declared v2 inputs. No solver imports."""
from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parent / "contracts"
if not ROOT.is_dir():
    ROOT = Path(__file__).resolve().parents[4] / "packages/contracts"


def contract(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def contract_digest(name: str = "pdk-guardrails.v1.json") -> str:
    """Canonical SHA-256 hex digest of the single-source contract (CRLF normalized to LF)."""
    raw = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


CATALOG = contract("pdk-guardrails.v1.json")
ALL_STACKS = ("soi_220nm", "sin_400nm", "custom")
ALL_PACKS = tuple(sorted(CATALOG["packs"].keys()))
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


def canonical_param(device_pack, name):
    pack = CATALOG["packs"].get(device_pack) or {}
    if name in pack:
        return name
    mapped = CATALOG["param_aliases"].get(name, name)
    if mapped in pack:
        return mapped
    pack_aliases = CATALOG["pack_param_aliases"].get(device_pack) or {}
    if mapped in pack_aliases:
        return pack_aliases[mapped]
    return mapped


def resolve_stack(spec):
    source = (spec or {}).get("project_source") or {}
    stack_id = source.get("stack_id") or "soi_220nm"
    base = dict(STACKS.get(stack_id, STACKS["soi_220nm"]))
    pdk = source.get("pdk")
    if stack_id == "custom" and isinstance(pdk, dict) and isinstance(pdk.get("stack"), dict):
        custom = pdk["stack"]
        base.update(custom)
        h = float(base["core_thickness_nm"])
        has_etch = "etch_nm" in custom
        has_slab = "slab_thickness_nm" in custom
        if not has_etch and not has_slab:
            base["slab_thickness_nm"] = 0.0
            base["etch_nm"] = h
        elif has_etch and not has_slab:
            base["slab_thickness_nm"] = h - float(custom["etch_nm"])
        elif not has_etch and has_slab:
            base["etch_nm"] = h - float(custom["slab_thickness_nm"])
        if "ng_core_1550" not in custom:
            base["ng_core_1550"] = float(base["n_core_1550"]) - 1.55 * float(base["dn_dlambda_um"])
    return base


def target_param_unit(spec, name, unit):
    device_pack = spec.get("device_pack", "")
    canon = canonical_param(device_pack, name)
    rule = (CATALOG["packs"].get(device_pack) or {}).get(canon)
    if rule is not None:
        return canon, rule["unit"]
    if spec.get("execution_mode") == "demo":
        if canon == "width" and spec.get("engine") != "heat" and unit in ("nm", "um", "µm", "μm", "m"):
            return canon, "nm"
        if canon == "heater_power_mw" and unit in ("mW", "W"):
            return canon, "mW"
        return canon, unit
    return name, unit


def normalize_spec_for_execution(spec):
    """Return a deep copy of a v2 spec normalized to canonical pack parameter names and units."""
    out = deepcopy(spec)
    if out.get("version") != "2.0":
        return out
    # Preserve operator-approved parameter names/units for native uploaded_asset runs;
    # runner.py enforces exact (name, target, property, unit) approval and scales to SI.
    if out.get("execution_mode") == "lumerical" and (out.get("project_source") or {}).get("mode") == "uploaded_asset":
        return out
    renames = {}
    for p in out.get("parameters", []):
        old_name, old_unit = p["name"], p["unit"]
        new_name, new_unit = target_param_unit(out, old_name, old_unit)
        renames[old_name] = (new_name, old_unit, new_unit)
        p["name"] = new_name
        p["unit"] = new_unit
        if "bounds" in p and p["bounds"] is not None:
            lo, hi = p["bounds"]
            p["bounds"] = [convert_unit(lo, old_unit, new_unit), convert_unit(hi, old_unit, new_unit)]
    for cand in out.get("candidates", []):
        cand["values"] = {
            renames[k][0]: convert_unit(v, renames[k][1], renames[k][2])
            for k, v in cand["values"].items()
        }
    for corner in out.get("corners", []):
        corner["offsets"] = {
            renames[k][0]: convert_unit(v, renames[k][1], renames[k][2])
            for k, v in corner["offsets"].items()
        }
    return out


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


class UnsupportedBackend(ValueError):
    pass


def backend_key(spec):
    """Resolve without importing any plugin, probing a license or rewriting the spec."""
    engine = spec["engine"]
    native = spec["execution_mode"] == "lumerical"
    tier = spec.get("fidelity_tier", "L2_high_fidelity_lumerical" if native else "L0_analytic")
    source = spec.get("project_source") or {}
    stack = source.get("stack_id", "soi_220nm")
    if engine == "interconnect" and any(
            delta != 0 and canonical_param(spec.get("device_pack"), name) == "heater_power_mw"
            for corner in spec.get("corners", ()) for name, delta in corner.get("offsets", {}).items()):
        raise UnsupportedBackend("GUARDRAIL_REJECTED: fixed nominal heater drive cannot have corner offsets")
    matches = [
        key for key, cap in CATALOG["solver_backends"].items()
        if (key == spec["solver_backend"] if "solver_backend" in spec else cap["default"])
        and cap["enabled"] and tier == cap["tier"]
        and engine in cap["engines"] and stack in cap["stacks"]
        and ("device_pack" not in cap or (
            spec.get("device_pack") == cap["device_pack"] and source.get("builder_id") == cap["builder_id"]
            and source.get("mode") == "parameterized_builder" and source.get("stack_id") == stack))
        and (stack not in cap.get("uploaded_only_stacks", ()) or source.get("mode") == "uploaded_asset")
    ]
    if (len(matches) != 1 or spec["execution_mode"] not in ("demo", "lumerical")
            or native != (tier == "L2_high_fidelity_lumerical")):
        raise UnsupportedBackend("GUARDRAIL_REJECTED: unsupported solver_backend, engine, tier, mode or stack")
    return engine, tier, matches[0]


def violation(spec):
    source = spec["project_source"]
    stack_id = source.get("stack_id") or "soi_220nm"
    pdk = source.get("pdk")
    if isinstance(pdk, dict) and "stack" in pdk:
        if stack_id != "custom":
            raise ValueError("Custom stack requires stack_id 'custom'")
        cs = pdk["stack"]
        for key in ("stack_id", "core_material", "clad_material", "upper_material"):
            if key in cs and (not isinstance(cs[key], str) or not cs[key].strip()):
                raise ValueError(f"Blank custom stack field {key}")
    stack = resolve_stack(spec)
    if isinstance(pdk, dict) and "stack" in pdk:
        h = float(stack["core_thickness_nm"])
        etch = float(stack["etch_nm"])
        slab = float(stack["slab_thickness_nm"])
        n_core = float(stack["n_core_1550"])
        n_clad = float(stack["n_clad_1550"])
        ng_core = float(stack["ng_core_1550"])
        if n_core <= n_clad:
            return "stack index contrast"
        if etch < 0 or etch > h:
            return "stack etch depth"
        if slab < 0 or slab >= h:
            return "stack slab thickness"
        if etch + slab > h + 1e-9:
            return "stack thickness"
        if ng_core <= 1.0 or ng_core < n_clad:
            return "stack group index"
    limits = pdk if isinstance(pdk, dict) else LIMITS
    for key, base in LIMITS.items():
        value = limits[key]
        if (value > base if key.startswith("max_") else value < base):
            return "PDK relaxation"
    try:
        backend_key(spec)
    except UnsupportedBackend as exc:
        return str(exc)
    if spec.get("solver_backend") == "l1_femwell":
        k = spec.get("solver_settings") or {}
        if (spec.get("max_trials") != 1 or spec.get("upstream_artifacts") or spec.get("port_mappings")
                or spec.get("source_asset_id") or source.get("asset_id")
                or any(g["metric"] not in ("neff", "te_fraction") or g.get("band_nm")
                       or g.get("port_in") or g.get("port_out") for g in spec["goals_v2"])):
            return "Femwell requires a single nominal TE0 strip cross-section without ports or assets"
        if (set(k) - {"mesh_nm", "boundary_um", "boundary_condition", "num_modes"}
                or k.get("boundary_condition", "Metal") != "Metal" or k.get("num_modes", 2) != 2
                or not 10 <= k.get("mesh_nm", 20) <= min(40, limits["max_mesh_nm"])
                or not max(1, limits["min_boundary_um"]) <= k.get("boundary_um", 2) <= 3
                or k.get("mesh_nm", 20) * stack["n_core_1550"] * limits["min_ppw"] > spec["wavelength_nm"]["start"]):
            return "Unsupported Femwell settings"
    if spec.get("solver_backend") == "l1_sax_jax":
        refs = spec.get("upstream_artifacts") or []
        if (len(refs) != 1 or refs[0].get("role") != "sparam_compact_model"
                or (spec.get("wavelength_nm") or {}).get("points", 0) < 2):
            return "SAX MZI requires one upstream splitter and at least two wavelengths"
        if any(m.get("mode_index", 1) != 1 for m in spec.get("port_mappings", ())):
            return "SAX MZI requires TE0"
    if "fidelity_tier" in spec:
        from .solvers.base import TIERS
        if spec["max_trials"] * TIERS[spec["fidelity_tier"]] > spec["max_cost_units"]:
            return "Insufficient max_cost_units"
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
    seen_canonical = set()
    for p in spec["parameters"]:
        name, unit = p["name"], p["unit"]
        canon = canonical_param(spec["device_pack"], name)
        if spec.get("solver_backend") == "l1_femwell" and canon not in ("width", "height"):
            return "Femwell requires width or height"
        if canon in seen_canonical:
            raise ValueError(f"Duplicate canonical parameter {canon}")
        seen_canonical.add(canon)
        rule = pack.get(canon)
        for row in spec["candidates"]:
            for corner in spec["corners"]:
                x = row["values"][name] + corner["offsets"].get(name, 0)
                if not math.isfinite(x):
                    raise ValueError("Nonfinite trial")
                for key, names in CATALOG["geometry"].items():
                    if name in names or canon in names:
                        nm = convert_unit(x, unit, "nm")
                        if nm < max(limits[key], limits["min_feature_nm"]):
                            return key
                if rule:
                    converted = convert_unit(x, unit, rule["unit"])
                    if spec.get("solver_backend") == "l1_femwell" and converted > {"width": 1000, "height": 300}[canon]:
                        return "Femwell cross-section exceeds the supported domain"
                    if not rule["min"] <= converted <= rule["max"]:
                        return "device bounds"
    if spec.get("solver_backend") == "l1_femwell" and (
            "width" not in seen_canonical and 500 < max(limits["min_width_nm"], limits["min_feature_nm"])
            or "height" not in seen_canonical and 220 < limits["min_feature_nm"]):
        return "Femwell default cross-section violates PDK dimensions"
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
        if not validator.is_valid(spec) or ("solver_backend" in spec and not re.fullmatch(
                validator.schema["properties"]["solver_backend"]["pattern"], spec["solver_backend"])):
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
    _, tier, backend_id = backend_key(spec)
    return dict(status="ok", elapsed_s=monotonic() - start, backend_id=backend_id, fidelity_tier=tier)
