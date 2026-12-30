"""CPU float64, feed-forward TE0 MZI on the validated splitter grid."""
from functools import lru_cache
from importlib.metadata import version
import math
import os

from ..solvers.l1_fdms import DependencyMissing


@lru_cache(maxsize=1)
def runtime():
    os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        for name, pin in (("jax", "0.6.2"), ("jaxlib", "0.6.2"), ("sax", "0.14.7")):
            if version(name) != pin:
                raise ImportError(f"expected {name}=={pin}")
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import sax
        if jax.default_backend() != "cpu" or jnp.asarray(1.).dtype != jnp.float64:
            raise RuntimeError("CPU float64 unavailable")
        return jax, jnp, sax
    except Exception as exc:
        raise DependencyMissing("dependency_missing: install the locked sax-jax CPU extra") from exc


@lru_cache(maxsize=1)
def network():
    _, _, sax = runtime()

    def splitter(t=0.5, k=0.5):
        return {("u", "in"): t, ("l", "in"): k}

    def arm(field=1.0):
        return {("out", "in"): field}

    def combiner():
        return {("out", "u"): 2**-0.5, ("out", "l"): 2**-0.5}

    circuit, _ = sax.circuit(
        netlist={
            "instances": {"split": "splitter", "upper": "arm", "lower": "arm", "joiner": "combiner"},
            "connections": {"split,u": "upper,in", "split,l": "lower,in",
                            "upper,out": "joiner,u", "lower,out": "joiner,l"},
            "ports": {"p1": "split,in", "p2": "joiner,out"},
        },
        models={"splitter": splitter, "arm": arm, "combiner": combiner},
        backend="filipsson_gunnar",
    )
    return circuit


def solve_mzi(t, k, upper, lower, phase):
    """Differentiate mean p2 power w.r.t. upper-arm phase in radians."""
    jax, jnp, _ = runtime()
    circuit = network()
    split = {"t": jnp.asarray(t), "k": jnp.asarray(k)}

    def objective(phi):
        matrix = circuit(split=split, upper={"field": jnp.asarray(upper) * jnp.exp(1j * phi)},
                         lower={"field": jnp.asarray(lower)})
        field = matrix["p2", "p1"]
        return jnp.mean(jnp.real(field * jnp.conj(field))), field

    (power, field), grad = jax.value_and_grad(objective, has_aux=True)(float(phase))
    h = 1e-5
    fd = (objective(phase + h)[0] - objective(phase - h)[0]) / (2 * h)
    power, grad, fd = map(float, (power, grad, fd))
    if not all(map(math.isfinite, (power, grad, fd))) or not math.isclose(grad, fd, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("SAX MZI phase gradient verification failed")
    return field.tolist(), grad, fd


def smoke():
    fields, grad, _ = solve_mzi([0.5], [0.5], [1.], [1.], math.pi / 2)
    if not math.isclose(abs(fields[0])**2, 0.25) or not math.isclose(grad, -0.25):
        raise RuntimeError("SAX CPU smoke failed")
