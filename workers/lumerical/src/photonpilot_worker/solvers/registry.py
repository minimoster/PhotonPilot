"""Trusted, process-local v2 backends. No user-selected imports or fallback."""
from collections.abc import Callable
from typing import Any

from ..guardrails import CATALOG, backend_key
from .base import TIERS
from .l1_fdms import DependencyMissing, deps

Key = tuple[str, str, str]
_REGISTRY: dict[Key, Callable] = {}


def register(backend_id: str, implementation: Callable) -> None:
    """Install a reviewed runner(adapter, spec, **options) for its catalog engines."""
    cap = CATALOG["solver_backends"][backend_id]
    keys = [(engine, cap["tier"], backend_id) for engine in cap["engines"]]
    if not cap["enabled"] or not callable(implementation) or any(key in _REGISTRY for key in keys):
        raise ValueError("Disabled, invalid or duplicate solver backend")
    _REGISTRY.update(dict.fromkeys(keys, implementation))


def resolve(spec):
    key = backend_key(spec)
    if key not in _REGISTRY:
        raise DependencyMissing(f"dependency_missing: {key[2]} is not installed")
    return key, _REGISTRY[key]


def _analytic(adapter, spec, **options):
    return adapter._solve(spec, dispatch=lambda offline, native: offline(False), **options)


def _scipy(adapter, spec, **options):
    deps()
    return adapter._solve(spec, dispatch=lambda offline, native: offline(True), **options)


def _sax(adapter, spec, **options):
    from ..engines.sax_jax_solver import runtime
    runtime()
    return adapter._solve(spec, dispatch=lambda offline, native: offline(True), **options)


def _femwell(adapter, spec, **options):
    from ..engines.femwell_solver import solve
    return solve(spec, **options)


def _native(adapter, spec, **options):
    try:
        return adapter._solve(spec, dispatch=lambda offline, native: native(), **options)
    except ImportError as exc:
        raise DependencyMissing("dependency_missing: Lumerical Python API unavailable") from exc


register("l1_sax_jax", _sax)
register("l1_femwell", _femwell)
register("l0_analytic", _analytic)
register("l1_scipy_fdms", _scipy)
register("l1_scipy_fvm", _scipy)
register("l2_lumerical_native", _native)


class RegisteredAdapter:
    engine: str

    def __init__(self, spec=None, *, api=None, approved=None):
        self.api = api
        self.approved = approved
        self.fidelity_tier = "L2_high_fidelity_lumerical"
        self.backend_id = "l2_lumerical_native"
        self.estimated_unit_cost = TIERS[self.fidelity_tier]
        if spec is not None:
            self._bind(spec)

    def _bind(self, spec):
        (engine, tier, backend_id), runner = resolve(spec)
        if engine != self.engine:
            raise ValueError(f"{self.engine} adapter cannot run {engine}")
        self.fidelity_tier = tier
        self.estimated_unit_cost = TIERS[tier]
        self.backend_id = backend_id
        return runner

    def run(self, spec: dict[str, Any], **options) -> dict[str, Any]:
        runner = self._bind(spec)
        cap = CATALOG["solver_backends"][self.backend_id]
        result = runner(self, spec, **options)
        if (result.get("provenance") != cap["provenance"]
                or result.get("validation_status") != cap["validation_status"]
                or result.get("fidelity_tier") != self.fidelity_tier
                or result.get("backend_id", self.backend_id) != self.backend_id):
            raise ValueError("Backend returned conflicting provenance")
        result["backend_id"] = self.backend_id
        return result
