"""P2a-1 workstation protocol. No native launcher, process control or license client here."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

from photonpilot_worker.device_packs import get_pack
from photonpilot_worker.engines import read_thermal_mat
from photonpilot_worker.solvers.l1_fdms import DependencyMissing
from .l2_reference import (
    L2,
    LICENSED,
    OFFLINE,
    build_pairing_contract,
    calibration_metadata,
    checked_spec,
    extract_numerical_settings,
    offline_run,
    reference_measurements,
)


@dataclass(frozen=True)
class Case:
    name: str
    engine: str
    pack: str
    builder: str
    parameter: str
    metric: str
    limit: float
    upstream: str = ""


SUITE = (
    *(Case(f"{builder}_{engine}", engine, "mmi_splitter", builder, "mmi_length", "IL_max_db", 4)
      for builder in ("mmi_1x2", "mmi_2x2") for engine in ("mode_eme", "fdtd")),
    Case("waveguide", "mode_fde", "strip_waveguide", "strip", "width", "neff", 2),
    Case("heater", "heat", "thermal_phase_shifter", "tin_top_heater", "heater_power_mw", "max_t_heater_k", 750),
    Case("hot_mode", "mode_fde", "thermal_phase_shifter", "tin_top_heater", "waveguide_width_um",
         "neff", 2, "heater"),
    Case("circuit", "interconnect", "interconnect_circuit", "thermo_optic_mzi_switch", "arm_length_um",
         "insertion_loss_db", 4, "mmi_1x2_mode_eme"),
    Case("planar", "mode_varfdtd", "mmi_splitter", "mmi_1x2", "mmi_length", "IL_max_db", 4),
)
ARTIFACTS = {"heater": ("temperature_map", ".mat"), "mmi_1x2_mode_eme": ("sparam_compact_model", ".sparam")}


def case_spec(case, *, licensed=False, mesh=None):
    param = next(p for p in get_pack(case.pack).parameters if p.name == case.parameter)
    spec = dict(version="2.0", template="universal-lumerical-v2", engine=case.engine, device_pack=case.pack,
                execution_mode="lumerical" if licensed else "demo",
                fidelity_tier=L2 if licensed else "L0_analytic",
                solver_backend="l2_lumerical_native" if licensed else "l0_analytic",
                max_trials=1, max_cost_units=100 if licensed else 1,
                project_source=dict(mode="parameterized_builder", builder_id=case.builder, stack_id="soi_220nm"),
                parameters=[dict(name=param.name, target_object=param.target_object, property=param.property,
                                 unit=param.unit, bounds=list(param.bounds))],
                candidates=[dict(id="baseline", values={param.name: param.default})],
                corners=[dict(id="nominal", offsets={})],
                goals_v2=[dict(id="baseline", metric=case.metric, threshold=case.limit,
                               comparator="gte" if case.metric == "neff" else "lte")])
    if case.engine != "heat":
        spec["wavelength_nm"] = dict(start=1545, stop=1555, points=5)
    else:
        spec["solver_settings"] = dict(thermal_margin_um=16)
    if mesh is not None:
        spec["solver_settings"] = dict(mesh_accuracy=mesh)
    return spec


def case_pairing_contract(case, *, licensed=False, mesh=None):
    """Return the locked pairing contract for a declared M6 suite case."""
    spec = case_spec(case, licensed=licensed, mesh=mesh)
    if case.upstream:
        role, _ = ARTIFACTS[case.upstream]
        spec["upstream_artifacts"] = [dict(role=role, asset_id=case.upstream, sha256="0" * 64)]
    return build_pairing_contract(spec)


def external_directory(path, *, private=True):
    dest = Path(path).resolve()
    checkout = Path(__file__).resolve().parents[2]
    if dest.is_relative_to(checkout) or any(
            (p / ".git").exists() and (private or (p / "packages/contracts/experiment.v2.schema.json").exists())
            for p in (dest, *dest.parents)):
        raise ValueError("Choose a directory outside the repository")
    dest.mkdir(parents=True, exist_ok=False)
    return dest


@dataclass(frozen=True)
class JobHooks:
    # P2a-2 supplies a verified owned Windows Job Object, never a process-name search.
    job_id: str
    process_count: Callable[[str], int]
    license_in_use: Callable[[str], bool]
    terminate_job: Callable[[str], bool]


def release_drill(hooks):
    if hooks is None:
        return dict(status="not_run")
    job = hooks.job_id
    if not isinstance(job, str) or not job.strip():
        raise ValueError("Missing owned job ID")

    def observe():
        count, held = hooks.process_count(job), hooks.license_in_use(job)
        if type(count) is not int or count < 0 or type(held) is not bool:
            raise ValueError("Invalid Job Object or license observation")
        return dict(process_count=count, license_in_use=held)

    before = observe()
    if before["process_count"] == 0 or not before["license_in_use"]:
        raise ValueError("No active job and checked-out license")
    killed = hooks.terminate_job(job) is True
    after = [observe(), observe()]
    cleared = killed and all(not r["process_count"] and not r["license_in_use"] for r in after)
    return dict(job_id=job, before=before, termination_confirmed=killed, rechecks=after,
                status="cleared" if cleared else "failed")


def run_suite(output, *, runner=None, licensed=False, authorized=False, workstation_run_id=None,
              solver_version=None, hooks=None):
    if type(licensed) is not bool:
        raise ValueError("Expected a boolean workstation mode")
    if licensed:
        if authorized is not True or runner is None or not all(
                isinstance(v, str) and v.strip() for v in (workstation_run_id, solver_version)):
            raise DependencyMissing("dependency_missing: authorized workstation runner and version required")
    elif runner is None:
        runner = offline_run
    root = external_directory(output, private=licensed)
    cases, files, mesh_rows = {}, {}, []
    source = LICENSED if licensed else OFFLINE
    for case in SUITE:
        # INTERCONNECT has no spatial mesh. Only refine the FDTD mesh setting with native readback.
        levels = (2, 3) if case.engine == "fdtd" else (None,)
        for level in levels:
            name = case.name + (f"_mesh{level}" if level else "")
            spec = case_spec(case, licensed=licensed, mesh=level)
            upstream = {}
            if case.upstream:
                path = files[case.upstream]
                role, _ = ARTIFACTS[case.upstream]
                spec["upstream_artifacts"] = [dict(role=role, asset_id=case.upstream, sha256=path.stem)]
                upstream[case.upstream] = path
            checked_spec(spec)
            work = root / name
            work.mkdir()
            record = runner(deepcopy(spec), work_dir=work, upstream_files=upstream)
            if record["spec"] != spec:
                raise ValueError("Runner changed the requested experiment")
            # Verify the worker binding, pairing contract, and numerical settings before publishing any upstream artifact.
            values, _ = reference_measurements(record, source, upstream_files=upstream)
            record = dict(record)
            record["pairing_contract"] = build_pairing_contract(spec, record["result"], upstream_files=upstream)
            record["numerical_settings"] = extract_numerical_settings(spec, record["result"])
            cases[name] = record
            if case.name in ARTIFACTS:
                _, suffix = ARTIFACTS[case.name]
                artifact = work / "artifacts" / (case.pack + suffix)
                if suffix == ".mat":
                    field = read_thermal_mat(artifact)
                    if (field["metadata"].get("domain_ok") is not True or
                            round(field["max_k"], 4) != record["result"]["thermal_summary"]["max_k"]):
                        raise ValueError("Unverified upstream HEAT domain or peak temperature")
                raw = artifact.read_bytes()
                target = root / (sha256(raw).hexdigest() + suffix)
                with target.open("xb") as f:
                    f.write(raw)
                files[case.name] = target
            if level == 2:
                coarse = values["baseline", "nominal"]
            elif level == 3:
                for metric, fine in values["baseline", "nominal"].items():
                    mesh_rows.append(dict(case=case.name, metric=metric, mesh_accuracy=[2, 3],
                                          coarse=coarse[metric], fine=fine, absolute_delta=abs(fine-coarse[metric])))
    report = dict(format="photonbench-reference-v1", reference_source=source,
                  **calibration_metadata(source),
                  provenance="lumerical" if licensed else "analytic-demo",
                  validation_status="needs_review" if licensed else "demo_only",
                  cases=cases, mesh_comparison=mesh_rows,
                  release_drill=dict(scope="workstation" if licensed else "stub", **release_drill(hooks)))
    if licensed:
        report.update(workstation_run_id=workstation_run_id, solver_version=solver_version)
    with (root / "reference.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2, sort_keys=True)
    return report
