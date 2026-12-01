"""Versioned simulation input contract for the existing femtowave CLI."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

from .structure import Structure

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("schema") / "sim_v1.json"
C0 = 299792458.0
AXES = ("x", "y", "z")
PBC_GAPS = {"src-from-pml": 4, "src-to-mon": 3, "mon-to-obj": 4}
MODE_FREQUENCIES = [-0.05, -0.02, 0, 0.02, 0.05]
INVALID_INPUT, IO_ERROR, SOLVER_FAILED, STOP_UNMET, REFERENCE_FAILED, INCOMPLETE = range(2, 8)


class ContractError(Exception):
    def __init__(self, code, field, reason, allowed, status=INVALID_INPUT):
        super().__init__(reason)
        self.record = dict(code=code, field=field, reason=reason, allowed=allowed)
        self.status = status


def require(condition, code, field, reason, allowed):
    if not condition:
        raise ContractError(code, field, reason, allowed)


def emit(value, stream=sys.stdout):
    print(json.dumps(value, allow_nan=False), file=stream, flush=True)


def read_json(path, field):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite number")
        return number

    try:
        raw = path.read_bytes()
        value = json.loads(raw, object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)
    except OSError as exc:
        raise ContractError("FILE_READ", field, str(exc), "readable file") from exc
    except (ValueError, RecursionError) as exc:
        raise ContractError("INVALID_JSON", field, str(exc), "strict JSON") from exc
    return value, raw


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def schema_value(value, spec, schema, field="$"):
    """Check the keyword subset used by sim_v1.json and apply its defaults."""
    if "$ref" in spec:
        return schema_value(value, schema["$defs"][spec["$ref"].split("/")[-1]], schema, field)
    if "oneOf" in spec:
        require(isinstance(value, dict), "TYPE", field, "expected object", "object")
        require("type" in value, "REQUIRED_FIELD", field + ".type", "missing source type", ["plane_wave", "mode"])
        kind = value["type"]
        for variant in spec["oneOf"]:
            if kind in variant["properties"]["type"]["enum"]:
                return schema_value(value, variant, schema, field)
        raise ContractError("VALUE", field + ".type", "unknown source type", ["plane_wave", "mode"])
    expected = spec.get("type")
    kinds = {"object": (dict,), "array": (list,), "string": (str,), "boolean": (bool,),
             "integer": (int,), "number": (int, float)}
    if expected:
        code = "UNITS" if field.split("[")[0].endswith("_nm") else "TYPE"
        if expected == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        require(type(value) in kinds[expected], code, field, f"expected {expected}", expected)
    if "enum" in spec:
        require(value in spec["enum"], "VALUE", field, "value outside the schema enum", spec["enum"])
    if expected == "object":
        properties = spec["properties"]
        for key in value:
            code = "UNITS" if key.endswith(("_um", "_m", "_thz")) else "UNKNOWN_FIELD"
            require(key in properties, code, f"{field}.{key}", "unknown field", list(properties))
        for key in spec["required"]:
            require(key in value, "REQUIRED_FIELD", f"{field}.{key}", "missing field", properties[key])
        return {key: schema_value(value.get(key, child.get("default")), child, schema, f"{field}.{key}")
                for key, child in properties.items() if key in value or "default" in child}
    if expected == "array":
        require(spec.get("minItems", 0) <= len(value) <= spec.get("maxItems", len(value)),
                "VALUE", field, "wrong number of entries",
                {key: spec[key] for key in ("minItems", "maxItems") if key in spec})
        checked = [schema_value(item, spec["items"], schema, f"{field}[{i}]")
                   for i, item in enumerate(value)]
        if spec.get("uniqueItems"):
            require(len(set(checked)) == len(checked), "VALUE", field, "duplicate entries", "unique values")
        return checked
    if expected == "string":
        require(len(value) >= spec.get("minLength", 0) and "\x00" not in value, "VALUE", field,
                "empty string or NUL", "nonempty text without NUL")
    if expected in ("number", "integer"):
        require(abs(value) <= sys.float_info.max, "VALUE", field, "outside finite double range", "finite double")
        for key, ok in (("minimum", lambda a, b: a >= b), ("maximum", lambda a, b: a <= b),
                        ("exclusiveMinimum", lambda a, b: a > b), ("exclusiveMaximum", lambda a, b: a < b)):
            if key in spec:
                require(ok(value, spec[key]), "VALUE", field, "value outside numeric bounds", {key: spec[key]})
    return value


def capabilities():
    catalog, raw = read_json(ROOT / "docs/capabilities.json", "$.capabilities")
    return ({s["id"]: {c["id"]: c for c in s["capabilities"]} for s in catalog["scenes"]},
            dict(audited_main_sha=catalog["audited_main_sha"], sha256=digest(raw)))


def available(rows, key, field):
    row = rows.get(key, {})
    require(row.get("status") == "Available", "UNSUPPORTED_OUTPUT", field,
            f"capabilities.json {key}: {row.get('status', 'unlisted')}", "an Available output for this scene")
    return row


def numerical_grid(domain, grid, scene):
    dx, depth = grid["cell_nm"], grid["pml_nm"]
    require(1e-9 <= dx <= 1e15 and 1e-9 <= depth <= 1e15, "UNITS", "$.grid",
            "spacing and absorber depth outside representable contract range", "nm in [1e-9, 1e15]")
    counts = []
    for axis, length in zip(AXES, domain["cell_nm"]):
        ratio = length / dx
        require(1 <= ratio <= 2147483647 and math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-8),
                "GRID_ALIGNMENT", f"$.domain.cell_nm[{AXES.index(axis)}]",
                "domain length must be a positive whole number of grid cells", f"integer multiple of {dx} nm")
        counts.append(round(ratio))
    require(depth / dx <= 2147483647, "VALUE", "$.grid.pml_nm", "PML cell count overflows CLI",
            "at most 2147483647 cells")
    pml = max(4, math.ceil(depth / dx - 1e-9))
    open_axes = ("z",) if scene == "pbc" else AXES
    for a in open_axes:
        require(counts[AXES.index(a)] > 2 * pml + 4, "GEOMETRY", "$.domain.cell_nm",
                f"CPML leaves insufficient interior cells along {a}", f"more than {2*pml+4} cells along {a}")
    courant = 0.99 / math.sqrt(3) if scene == "pbc" else 0.5
    return dict(cells=counts, cell_nm=dx, domain_nm=[n * dx for n in counts], pml_axes=list(open_axes),
                pml_cells=pml, pml_nm=pml * dx, courant=courant, dt_s=courant * (dx * 1e-9) / C0)


def ordered_band(band, field, code="VALUE"):
    require(len(band) == 2 and all(type(x) in (float, int) and 0 < x <= sys.float_info.max for x in band)
            and band[0] < band[1], code, field, "expected an increasing positive band in nm",
            "[min_nm, max_nm] with min_nm < max_nm")
    return band


def material_file(path, field, band, courant):
    value, raw = read_json(path, field)
    require(isinstance(value, dict), "MATERIAL_MODEL", field, "expected a JSON object", "material file")
    require(len(raw) <= 1048576, "MATERIAL_MODEL", field, "file exceeds the native reader size limit",
            "at most 1048576 bytes")
    validity = value.get("valid_nm")
    require(isinstance(validity, list), "MATERIAL_BAND", field + ".valid_nm",
            "material file requires an explicit fit interval", "[min_nm, max_nm]")
    ordered_band(validity, field + ".valid_nm", "MATERIAL_BAND")
    require(validity[0] <= band[0] < band[1] <= validity[1], "MATERIAL_BAND", field + ".valid_nm",
            f"declared material interval does not cover {band} nm", validity)

    def number(x):
        return type(x) in (int, float) and abs(x) <= sys.float_info.max

    eps = value.get("eps_inf")
    require(number(eps) and eps > 0, "MATERIAL_MODEL", field + ".eps_inf",
            "missing or non-positive eps_inf", "positive finite number")
    model = value.get("model")
    if model == "drude":
        for key in ("omega_p_rad_s", "gamma_rad_s"):
            v = value.get(key)
            require(number(v) and v > 0, "MATERIAL_MODEL", field + "." + key,
                    "Drude frequency and damping must be positive", "positive finite number in rad/s")
    elif model == "pole_residue":
        require(value.get("convention") in ("tidy3d", "project"), "MATERIAL_MODEL", field + ".convention",
                "pole convention must be explicit", ["tidy3d", "project"])
        poles = value.get("poles")
        require(isinstance(poles, list) and 1 <= len(poles) <= 8, "MATERIAL_MODEL", field + ".poles",
                "unsupported pole count for the standard build", "one to eight poles")
        # The native reader scans each 'a' before 'c', rather than parsing a JSON object.
        for i, pole in enumerate(poles):
            p = f"{field}.poles[{i}]"
            require(isinstance(pole, dict) and list(pole) == ["a", "c"] and
                    all(isinstance(pair, list) and len(pair) == 2 and all(map(number, pair))
                        for pair in pole.values()), "MATERIAL_MODEL", p,
                    "expected a pole followed by its residue", "a and c as [real, imag], in that order")
            require(pole["a"][0] <= 0, "MATERIAL_MODEL", p + ".a", "growing pole", "Re(a) <= 0")
    else:
        raise ContractError("MATERIAL_MODEL", field + ".model", "unknown dispersive model", ["drude", "pole_residue"])
    require(courant <= math.sqrt(eps / 3), "MATERIAL_CFL", field + ".eps_inf",
            "time step exceeds the centred-Q material bound", f"eps_inf >= {3*courant**2}")
    return dict(path=str(path), sha256=digest(raw), valid_nm=validity, model=model), raw


def structure_inputs(path, scene, band, courant):
    try:
        structure = Structure.load(path.as_posix())
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        raise ContractError("STRUCTURE", "$.structure.path", str(exc), "valid structure JSON v1") from exc
    used = {o.material for o in structure.objects} - {"vacuum"}
    constant = set()
    dispersive = []
    for name in sorted(used):
        model = structure.materials[name]
        if "eps" in model:
            constant.add(model["eps"])
        else:
            require("file" in model, "MATERIAL_BAND", f"$.structure.materials.{name}",
                    "inline dispersion cannot declare a fit interval", "material file with valid_nm")
            dispersive.append(name)
    require(len(constant) <= (3 if scene == "openspace" else 2) and len(dispersive) <= 1,
            "UNSUPPORTED_COMBINATION", "$.structure.materials", "solver material table exceeded",
            "at most one dispersive and three open-space or two periodic constant materials")
    materials = {}
    raw_files = {}
    for name, model in structure.materials.items():
        if "file" in model:
            material_path = Path(model["file"]).resolve()
            materials[name], raw_files[name] = material_file(material_path, f"$.structure.materials.{name}",
                                                           band, courant)
    return structure, materials, raw_files


def plane_args(cfg, mesh, scene, path, band, structure):
    dx, pml = mesh["cell_nm"], mesh["pml_cells"]
    nx, ny, nz = mesh["cells"]
    source, outputs, execution = cfg["source"], cfg["outputs"], cfg["execution"]
    stop = execution["stop"]["auto_shutoff"]
    args = ["--structure", str(path), "--direction", source["direction"],
            "--polarization", source["polarization"], "--nfreq", str(source["n_freq"]),
            "--nmax", str(execution["max_steps"]), "--auto-shutoff", str(stop), "--dx-nm", str(dx)]
    setup = {"waveform": "Gaussian TF/SF", "monitor_wavelength_nm": band}
    if scene == "openspace":
        require(nx == ny == nz, "UNSUPPORTED_COMBINATION", "$.domain.cell_nm",
                "the open-space CLI uses a cubic grid", "equal x, y and z lengths")
        radius = structure.reach_nm()
        require(math.isfinite(radius) and radius > 0, "GEOMETRY", "$.structure.path",
                "open-space area and placement need finite nonzero structure reach", "shape with positive reach")
        margin = (nx + 2) / 2 - (pml + 6) - radius / dx
        require(margin >= 2, "GEOMETRY", "$.domain.cell_nm",
                "structure reaches too close to the NTFF box", "at least two cells of flux-box clearance")
        args += ["--radius-nm", str(radius), "--grid-n", str(nx), "--lmin-nm", str(band[0]),
                 "--lmax-nm", str(band[1]), "--pml-nm", str(cfg["grid"]["pml_nm"])]
        setup.update(reference_radius_nm=radius, nominal_pulse_wavelength_nm=[300, 900],
                     monitor_sampling="uniform wavelength", ntff_margin_cells=margin)
        return args, setup

    reach = structure.reach_nm()
    require(math.isfinite(reach) and reach / dx <= 1073741823, "GEOMETRY", "$.structure.path",
            "structure reach exceeds the supported grid", "finite reach inside the configured object region")
    # A centred enclosing sphere bounds the z extents of all supported shapes.
    height_cells = max(1, math.ceil(2 * reach / dx))
    height_um = height_cells * (dx * 1e-3)
    object_cells = max(1, math.ceil((height_um * 1e-6) / (dx * 1e-9)))
    minimum_nz = 2 * pml + 4 + 2 * 3 + 2 * 4 + 8 + object_cells
    require(nz >= minimum_nz, "GEOMETRY", "$.domain.cell_nm[2]",
            "solver would enlarge z to fit objects, monitors and CPML", f"at least {minimum_nz} cells")
    fmin, fmax = C0 * 1e-3 / band[1], C0 * 1e-3 / band[0]
    args += ["--nx", str(nx), "--ny", str(ny), "--nz", str(nz), "--dy-nm", str(dx), "--dz-nm", str(dx),
             "--pml-thickness", str(pml), "--height-um", str(height_um), "--layout", "default",
             "--disp", "ccpr", "--auto-stop-enabled", "0", "--check-every", "100",
             "--fmin-thz", str(fmin), "--fmax-thz", str(fmax), "--map-enabled", "0", "--output-dir", "."]
    for option, value in PBC_GAPS.items():
        args += ["--" + option, str(value)]
    setup.update(nominal_pulse_wavelength_nm=band, monitor_sampling="uniform frequency",
                 object_region_height_nm=height_um * 1000, frequency_thz=[fmin, fmax], spectral_auto_stop=False)
    if "field_map" in outputs:
        monitor = outputs["field_map"]
        target = C0 * 1e-3 / monitor["wavelength_nm"]
        intervals = source["n_freq"] - 1
        sample = (target - fmin) / (fmax - fmin) * intervals
        candidates = (max(0, math.floor(sample)), min(intervals, math.ceil(sample)))

        def freq(i):
            return fmin + (fmax - fmin) * i / intervals

        chosen = min(candidates, key=lambda i: abs(freq(i) - target))
        args += ["--field-monitor-enabled", "1", "--field-monitor-i", str(monitor["x_index"]),
                 "--field-monitor-freq-thz", str(target)]
        setup["field_map"] = dict(plane="yz", x_index=monitor["x_index"], target_freq_thz=target,
                                  actual_freq_thz=freq(chosen))
    else:
        args += ["--field-monitor-enabled", "0"]
    return args, setup


def waveguide_args(cfg, mesh, geometry):
    source = cfg["source"]
    nx, ny, nz = mesh["cells"]
    pml, dx = mesh["pml_cells"], mesh["cell_nm"]
    require(1e-9 <= source["wavelength_nm"] <= 1e15, "UNITS", "$.source.wavelength_nm",
            "centre wavelength outside representable contract range", "nm in [1e-9, 1e15]")
    ks, monitors = source["source_index"], source["monitor_indices"]
    require(pml + 2 < ks < nz - pml - 2, "GEOMETRY", "$.source.source_index",
            "mode source must be in the interior", f"{pml+2} < index < {nz-pml-2}")
    require(monitors[0] < ks and all(pml + 1 < k < nz - pml - 1 and k != ks for k in monitors),
            "GEOMETRY", "$.source.monitor_indices", "monitor intersects CPML/source or first monitor is downstream",
            "interior plane indices distinct from source, upstream monitor first")
    require(geometry["n_core"] > geometry["n_clad"], "GEOMETRY", "$.structure.n_core",
            "a guided strip requires higher core index", f"greater than {geometry['n_clad']}")
    require(geometry["width_nm"] < (nx - 2 * pml) * dx and geometry["height_nm"] < (ny - 2 * pml) * dx,
            "GEOMETRY", "$.structure.path", "strip overlaps lateral CPML", "strip confined to the transverse interior")
    params = {"dx-um": dx / 1000, "lambda-um": source["wavelength_nm"] / 1000,
              "wg-width-um": geometry["width_nm"] / 1000, "wg-height-um": geometry["height_nm"] / 1000,
              "n-core": geometry["n_core"], "n-clad": geometry["n_clad"], "nx": nx, "ny": ny, "nz": nz,
              "pml": pml, "pml-smax": 2.2, "courant": mesh["courant"], "steps": cfg["execution"]["max_steps"],
              "bandwidth": source["bandwidth_fraction"], "src-k": ks, "mon-k": ",".join(map(str, monitors)),
              "out": "waveguide.dat"}
    return [s for key, value in params.items() for s in ("--" + key, str(value))], dict(
        waveform="Gaussian TF/SF TE0", relative_monitor_frequencies=MODE_FREQUENCIES,
        direction="+z", pml_smax=2.2, geometry=geometry)


def mie_reference(cfg, scene, structure, setup):
    ref = cfg.get("reference")
    if ref is None:
        return None
    objects = structure.objects if scene == "openspace" else []
    require(len(objects) == 1 and objects[0].shape == "sphere" and not objects[0].repeat
            and objects[0].center == (0, 0, 0)
            and "eps" in structure.materials.get(objects[0].material, {}),
            "UNSUPPORTED_COMBINATION", "$.reference", "Mie comparison requires one centred constant-eps sphere",
            "openspace, one centred sphere, constant eps in vacuum")
    return {**ref, "radius_nm": setup["reference_radius_nm"], "eps": structure.materials[objects[0].material]["eps"]}


def effective_environment(scene, execution, band, cfg):
    # A bare solver command can take geometry, optimisation and debugging switches from its environment.
    ambient = sorted(key for key in os.environ if key.upper().startswith("FDTD_"))
    require(not ambient, "ENVIRONMENT", "$.execution", "unset inherited solver overrides: " + ", ".join(ambient),
            "use the fields in sim.json")
    settings = {key: value for key, value in os.environ.items()
                if key.upper().startswith(("CUDA_", "CUBLAS_", "NVIDIA_"))
                or key in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
    applied_by_cli = {}
    if scene != "waveguide":
        device_var = "FDTD_OPEN_DEVICES" if scene == "openspace" else "FDTD_PBC_DEVICES"
        if execution["gpus"] > 1:
            settings[device_var] = str(execution["gpus"])
        applied_by_cli["FDTD_AUTO_SHUTOFF"] = str(execution["stop"]["auto_shutoff"])
    if scene == "openspace":
        applied_by_cli.update(FDTD_LAMBDA_MIN_NM=str(band[0]), FDTD_LAMBDA_MAX_NM=str(band[1]),
                              FDTD_PML_NM=str(cfg["grid"]["pml_nm"]))
    return settings, applied_by_cli


def prepare(path, solver_override=None):
    schema, _ = read_json(SCHEMA, "$.schema_version")
    original, input_raw = read_json(path, "$")
    cfg = schema_value(original, schema, schema)
    source, execution, outputs = (cfg[k] for k in ("source", "execution", "outputs"))
    boundary = tuple(cfg["domain"]["boundary"][a] for a in AXES)
    if boundary == ("open", "open", "open"):
        scene = "waveguide" if source["type"] == "mode" else "openspace"
    elif boundary == ("periodic", "periodic", "open") and source["type"] == "plane_wave":
        scene = "pbc"
    else:
        raise ContractError("UNSUPPORTED_BOUNDARY", "$.domain.boundary", "no solver for this source and boundary",
                            ["open/open/open", "periodic/periodic/open with plane_wave"])

    catalog, capability_record = capabilities()
    rows = catalog["pbc-default" if scene == "pbc" else scene]
    mesh = numerical_grid(cfg["domain"], cfg["grid"], scene)
    gpu_count = execution["gpus"]
    row = rows.get("execution.multi_" + execution["precision"], {})
    counts = row.get("verified_device_counts", []) if row.get("status") == "Available" else []
    require(gpu_count == 1 or gpu_count in counts, "UNSUPPORTED_COMBINATION", "$.execution.gpus",
            "device count and precision lack Available capability evidence", sorted({1, *counts}))
    require(scene != "waveguide" or execution["stop"]["auto_shutoff"] == 0, "UNSUPPORTED_COMBINATION",
            "$.execution.stop.auto_shutoff", "waveguide uses fixed steps", [0])
    supported = {"openspace": {"cross_sections": "outputs.spectra", "field_map": "field.documented_map"},
                 "pbc": {"rta": "outputs.spectra", "field_map": "field.map"},
                 "waveguide": {"modal_flux": "outputs"}}[scene]
    selected = {}
    for name, enabled in outputs.items():
        if not enabled:
            continue
        require(name in supported, "UNSUPPORTED_OUTPUT", f"$.outputs.{name}",
                f"{scene} does not provide this output", list(supported))
        key = supported[name]
        selected[name] = available(rows, key, f"$.outputs.{name}")["refs"]
    require(bool(selected), "REQUIRED_FIELD", "$.outputs", "select at least one output", list(supported))

    path_struct = (path.parent / cfg["structure"]["path"]).resolve()
    materials, material_raw = {}, {}
    warnings = []
    if mesh["pml_nm"] != cfg["grid"]["pml_nm"]:
        warnings.append("PML thickness rounds up to the resolved whole-cell depth with a four-cell minimum.")
    if scene == "waveguide":
        values, structure_raw = read_json(path_struct, "$.structure.path")
        geometry = schema_value(values, schema["$defs"]["waveguide_geometry"], schema, "$.structure")
        band = None
        args, setup = waveguide_args(cfg, mesh, geometry)
        reference = mie_reference(cfg, scene, None, setup)
    else:
        band = ordered_band(source["wavelength_nm"], "$.source.wavelength_nm")
        require(1e-9 <= band[0] and band[1] <= 1e15, "UNITS", "$.source.wavelength_nm",
                "wavelengths outside representable contract range", "nm in [1e-9, 1e15]")
        require((source["direction"], source["polarization"]) == ("+z", "x"), "UNSUPPORTED_COMBINATION",
                "$.source", "structure-file scenes require the default frame", {"direction": "+z", "polarization": "x"})
        if "field_map" in outputs:
            monitor = outputs["field_map"]
            require(execution["precision"] == "fp32", "UNSUPPORTED_COMBINATION", "$.execution.precision",
                    "periodic field-map capability is evidenced in fp32", ["fp32"])
            require(band[0] <= monitor["wavelength_nm"] <= band[1] and monitor["x_index"] <= mesh["cells"][0],
                    "GEOMETRY", "$.outputs.field_map", "monitor outside band or domain",
                    {"wavelength_nm": band, "x_index": [1, mesh["cells"][0]]})
        _, structure_raw = read_json(path_struct, "$.structure.path")
        structure, materials, material_raw = structure_inputs(path_struct, scene, band, mesh["courant"])
        args, setup = plane_args(cfg, mesh, scene, path_struct, band, structure)
        reference = mie_reference(cfg, scene, structure, setup)
        if scene == "openspace" and band != [300, 900]:
            warnings.append("Open-space wavelength_nm selects monitor samples. The incident pulse uses its fixed nominal 300–900 nm settings.")
        if scene == "pbc" and rows["geometry.structure"]["status"] != "Available":
            warnings.append("capabilities.json marks the default periodic structure-file integration Experimental.")

    env, solver_env = effective_environment(scene, execution, band, cfg)
    binary_name = "femtowave" if execution["precision"] == "fp32" else "femtowave_fp64"
    binary = Path(solver_override or ROOT / "bin" / binary_name).resolve()
    outdir = (path.parent / execution["outdir"]).resolve()
    resolved = dict(schema_version=1, scene=scene, capability_catalog=capability_record,
                    structure={"path": str(path_struct)}, domain=cfg["domain"], grid=cfg["grid"],
                    source=source, outputs=outputs, execution=execution, discretization=mesh,
                    solver_settings=setup, reference=reference, output_capabilities=selected,
                    materials={name: {k: v for k, v in m.items() if k != "sha256"} for name, m in materials.items()},
                    warnings=warnings, cwd=str(outdir / "results"), argv=[str(binary), "--scene", scene, *args],
                    environment_overrides=env, effective_solver_environment={**env, **solver_env})
    dependencies = [(path, input_raw, "sim.json"), (path_struct, structure_raw, "structure.json")]
    dependencies += [(Path(materials[name]["path"]), raw, f"material-{i}.json")
                     for i, (name, raw) in enumerate(material_raw.items(), 1)]
    require((outdir / "resolved.json").resolve() not in {dep[0] for dep in dependencies},
            "OUTPUT_EXISTS", "$.execution.outdir", "resolved configuration would overwrite an input",
            "a distinct outdir")
    return resolved, outdir, dependencies, materials



def metadata(path):
    if not path.is_file():
        return {}
    return dict(line.split(": ", 1) for line in path.read_text(encoding="utf-8").splitlines() if ": " in line)


def termination(log, steps, execution, process_state, scene):
    reasons = list(dict.fromkeys(line for line in log.splitlines() if line.startswith("[SHUTOFF]")))
    terminal = [line for line in reasons if line.startswith(("[SHUTOFF] stopped at", "[SHUTOFF] nmax",
                                                            "[SHUTOFF] off"))]
    reason = terminal[-1] if terminal else None
    requested = execution["stop"]["auto_shutoff"] > 0
    if process_state != "completed":
        state, met = "interrupted", None
    elif requested and reason and reason.startswith("[SHUTOFF] stopped at"):
        state, met = "auto_shutoff", True
    elif requested and reason and "non-finite" in reason:
        state, met = "nonfinite_shutoff_monitor", False
    elif requested and steps == execution["max_steps"]:
        state, met = "max_steps", False
    elif not requested and steps == execution["max_steps"]:
        state, met = "fixed_steps", None
        if reason is None:
            marker = "[WG] wrote " if scene == "waveguide" else "Saved spectra to "
            reason = next((line for line in log.splitlines() if line.startswith(marker)), None)
    else:
        state, met = "unknown", None
    return dict(state=state, reason=reason, condition_met=met, solver_messages=reasons)


def artifact(folder, name, fmt, **description):
    path = folder / name
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty artefact: {name}")
    return dict(path=name, format=fmt, sha256=file_digest(path), complex_convention=None, **description)


def table(path, columns, rows, delimiter=None):
    values = np.loadtxt(path, delimiter=delimiter, ndmin=2)
    if values.shape != (rows, columns) or not np.isfinite(values).all():
        raise ValueError(f"{path.name}: expected {rows} finite rows with {columns} columns")
    return values


def table_artifact(folder, name, rows, normalisation):
    with (folder / name).open(encoding="utf-8") as handle:
        columns = handle.readline().removeprefix("#").split()
    if not columns:
        raise ValueError(f"missing columns: {name}")
    data = table(folder / name, len(columns), rows)
    record = artifact(folder, name, "whitespace table", columns=columns, shape=list(data.shape),
                      axes=["sample", "column"], normalisation=normalisation)
    if any(key.endswith("_re") for key in columns):
        record["complex_convention"] = "split real and imaginary columns, DFT exp(-i omega t)"
    return data, record


def metric(name, value, unit, definition, normalisation):
    return dict(name=name, value=float(value), unit=unit, definition=definition, normalisation=normalisation)


def open_results(folder, resolved, log, artefacts, metrics):
    marker = "Saved spectra to "
    names = {line.removeprefix(marker).strip() for line in log.splitlines() if line.startswith(marker)}
    if len(names) != 1:
        raise ValueError("expected one spectrum filename in the solver log")
    name = names.pop()
    if not name or name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError("expected a spectrum filename relative to the results folder")
    n = resolved["source"]["n_freq"]
    radius = resolved["solver_settings"]["reference_radius_nm"]
    area = math.pi * radius ** 2
    normalisation = f"incident flux density and reference area pi*({radius} nm)^2"
    data, record = table_artifact(folder, name, n, normalisation)
    if record["columns"] != ["lambda_nm", "EXT", "ABS", "SCA"]:
        raise ValueError(f"unexpected spectrum columns: {record['columns']}")
    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError("spectrum wavelengths are not strictly increasing")
    artefacts.append(record)
    probe_path = folder / "probe_timeseries.csv"
    if probe_path.is_file():
        with probe_path.open(encoding="utf-8") as probe:
            header = probe.readline().strip()
        artefacts.append(artifact(folder, probe_path.name, "CSV",
                                  columns=["step", "sumE2", "sumPsi2", "Ex_probe"],
                                  axes=["time sample", "column"], header=header,
                                  normalisation="raw squared field/state sums and one Ex Yee sample"))
    name = "cross_sections.csv"
    cross_sections = np.column_stack((data[:, 0], data[:, 1:] * area))
    columns = ["lambda_nm", "extinction_nm2", "absorption_nm2", "scattering_nm2"]
    np.savetxt(folder / name, cross_sections, delimiter=",", header=",".join(columns), comments="")
    artefacts.append(artifact(folder, name, "CSV", columns=columns, shape=[n, len(columns)],
                              axes=["wavelength sample", "column"], normalisation="incident flux density"))
    for i, (key, definition) in enumerate(
            [("extinction", "power removed from incident wave"),
             ("absorption", "net power into object"), ("scattering", "extinction minus absorption")], 1):
        at = int(np.argmax(data[:, i]))
        metrics.extend([
            metric(key + "_efficiency_max", data[at, i], "1", f"Band maximum of {definition}", normalisation),
            metric(key + "_cross_section_max", cross_sections[at, i], "nm^2",
                   f"Band maximum of {definition} divided by incident flux density", "incident flux density"),
            metric(key + "_max_wavelength", data[at, 0], "nm", f"Sample with maximum {key}", "vacuum wavelength"),
        ])
    return folder / record["path"]


def periodic_results(folder, resolved, artefacts, metrics):
    n = resolved["source"]["n_freq"]
    flux_ref = "co-polarised flux divided by incident-line flux at the corresponding plane"
    for name, norm in (("adm_unitcell_spectra_complex.dat", flux_ref),
                       ("adm_unitcell_monitors_complex.dat", "raw solver DFT amplitudes")):
        data, record = table_artifact(folder, name, n, norm)
        artefacts.append(record)
        if name.startswith("adm_unitcell_spectra"):
            if record["columns"][:4] != ["freq_thz", "R_P", "T_P", "A_P"]:
                raise ValueError("unexpected periodic spectrum columns")
            for i, (key, definition) in enumerate([("R", "reflected flux ratio"), ("T", "transmitted flux ratio"),
                                                    ("A", "balance residual 1 - R - T")], 1):
                metrics.append(metric(key + "_max", data[:, i].max(), "1", "Band maximum of " + definition, flux_ref))
    if (folder / "mode_summary.txt").is_file():
        artefacts.append(artifact(folder, "mode_summary.txt", "whitespace table",
                                  columns=["rank", "freq_thz", "A_peak", "T_at_peak", "R_at_peak"],
                                  normalisation="both flux ratios use the incident reflection plane"))
    if (folder / "solver_summary.txt").is_file():
        artefacts.append(artifact(folder, "solver_summary.txt", "text",
                                  definition="periodic solver grid, monitor locations and step summary"))
    map_cfg = resolved["solver_settings"].get("field_map")
    if map_cfg is not None:
        name = "yz_field_meta.txt"
        artefacts.append(artifact(folder, name, "text", definition="field plane, frequency, axes and Yee sample locations"))
        meta = metadata(folder / name)
        nz, ny = int(meta["Nz"]), int(meta["Ny"])
        for component in ("Ex", "Ey", "Hy"):
            name = f"yz_field_{component}.csv"
            table(folder / name, ny, nz, ",")
            artefacts.append(artifact(folder, name, "CSV", shape=[nz, ny], axes=["z", "y"], component=component,
                                      plane="yz", x_index=int(meta["x_index"]), freq_thz=float(meta["actual_freq_thz"]),
                                      normalisation="unnormalised running DFT magnitude without dt factor",
                                      field="total Yee field", yee_sampling=meta[name]))


def mode_results(folder, resolved, artefacts, metrics):
    name = "waveguide.dat"
    record = artifact(folder, name, "tagged whitespace table", axes=["plane", "relative frequency"],
                      columns={"inc": ["relative_frequency", "A_inc_re", "A_inc_im"],
                               "plane": ["k", "relative_frequency", "P", "a_plus_re", "a_plus_im",
                                         "a_minus_re", "a_minus_im"]},
                      normalisation="native flux and overlaps with the solver's unit-power TE0")
    record["complex_convention"] = "split real and imaginary columns, DFT exp(-i omega t)"
    artefacts.append(record)
    rows = [line.split() for line in (folder / name).read_text().splitlines() if line and not line.startswith("#")]
    incident = [r for r in rows if r[0] == "inc" and len(r) == 4]
    planes = [r for r in rows if r[0] == "plane" and len(r) == 8]
    monitors = resolved["source"]["monitor_indices"]
    if ([float(r[1]) for r in incident] != MODE_FREQUENCIES or
            [(int(r[1]), float(r[2])) for r in planes] != [(k, f) for k in monitors for f in MODE_FREQUENCIES] or
            len(rows) != len(incident) + len(planes) or
            not all(math.isfinite(float(x)) for r in rows for x in r[1:])):
        raise ValueError("invalid waveguide monitor rows")
    center = next(r for r in incident if float(r[1]) == 0)
    incident_power = float(center[2])**2 + float(center[3])**2
    if incident_power > 0:
        for r in planes:
            if float(r[2]) == 0:
                forward = float(r[4])**2 + float(r[5])**2
                metrics.append(metric(f"forward_mode_ratio_k{r[1]}", forward / incident_power, "1",
                                      "Centre-frequency forward modal power ratio at plane k",
                                      "incident TE0 monitor amplitude squared"))


def check_reference(folder, spectrum, reference, artefacts, metrics):
    if reference is None:
        return dict(state="not_run", reason="no reference requested")
    command = [sys.executable, str(ROOT / "tools/mie.py"), "compare", spectrum.name,
               "--r-nm", str(reference["radius_nm"]), "--eps", str(reference["eps"]),
               "--tol-rel", str(reference["tolerance_ext"]), "--tol-sca", str(reference["tolerance_sca"])]
    with (folder / "reference.log").open("wb") as log:
        proc = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              check=False)
    artefacts.append(artifact(folder, "reference.log", "text", definition="registered Mie comparator output"))
    txt = (folder / "reference.log").read_text(encoding="utf-8", errors="replace")
    reason = next((line for line in txt.splitlines() if "max|dEXT|" in line), "")
    match = re.search(r"max\|dEXT\|/max\(Qext\) = ([0-9.]+) %.*max\|dSCA\|/max\(Qsca\) = ([0-9.]+) %", reason)
    if match is None or proc.returncode not in (0, 1):
        return dict(state="indeterminate", reason="Mie comparator did not return a usable verdict", argv=command)
    for key, value in zip(("ext", "sca"), match.groups()):
        metrics.append(metric(f"mie_{key}_max_abs_error_pct", value, "%",
                              "Maximum absolute FDTD–Mie efficiency discrepancy over FDTD wavelengths",
                              "maximum Mie efficiency over the same wavelengths"))
    return dict(state="passed" if proc.returncode == 0 else "failed", reason=reason, argv=command)


def read_steps(folder, scene, build):
    if scene == "waveguide":
        with (folder / "waveguide.dat").open() as handle:
            found = re.search(r"\bsteps=(\d+)", handle.readline())
        return int(found[1]) if found else None
    steps = build.get("steps_run", build.get("steps"))
    return int(steps.split()[0]) if steps else None


def waveguide_gpu_model(env):
    """Best effort without guessing device mapping when several GPU models are visible."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        query = subprocess.run([smi, "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                               capture_output=True, text=True, check=True, timeout=5, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [row for row in csv.reader(query.stdout.splitlines(), skipinitialspace=True) if len(row) == 3]
    mask = env.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        selector = mask.split(",")[0].strip()
        if selector.startswith("GPU-"):
            rows = [row for row in rows if row[1].startswith(selector)]
        elif selector.isdecimal() and env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
            rows = [row for row in rows if row[0] == selector]
        elif not selector.isdecimal():
            return None
    names = {row[2] for row in rows}
    return next(iter(names)) if len(names) == 1 else None


def run_case(resolved, outdir, dependencies, materials, revision):
    folder = outdir / "results"
    binary = Path(resolved["argv"][0])
    if not binary.is_file():
        raise ContractError("SOLVER_MISSING", "--solver", f"No solver file at {binary}.",
                            "Build with tools/build_v1.sh or pass --solver PATH to a built binary "
                            "matching execution.precision.", SOLVER_FAILED)
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ContractError("OUTPUT_EXISTS", "$.execution.outdir", "results already exist", "unused outdir", IO_ERROR) from exc
    run_id = uuid.uuid4().hex
    print(f"Run {run_id} log {folder / 'solver.log'}", file=sys.stderr, flush=True)
    resolved_path = folder / "resolved.json"
    write_json(resolved_path, resolved)
    records = {}
    for path, raw, name in dependencies:
        saved = folder / "inputs" / name
        saved.parent.mkdir(exist_ok=True)
        saved.write_bytes(raw)
        records[name] = dict(path=f"inputs/{name}", sha256=digest(raw), original_path=str(path))
    execution = resolved["execution"]
    scene = resolved["scene"]
    warnings = list(resolved["warnings"])
    errors = []
    artefacts = []
    metrics = []
    status = 0
    process_state = "failed"
    validation = dict(state="indeterminate" if resolved["reference"] else "not_run", reason="solver did not complete")
    returncode, build, steps, log, binary_sha = None, {}, None, "", None
    start = time.monotonic()
    try:
        with (folder / "solver.log").open("wb") as handle:
            binary_sha = file_digest(binary)
            if any(file_digest(path) != digest(raw) for path, raw, _ in dependencies):
                raise OSError("input or dependency changed after preflight")
            child_env = {k: v for k, v in os.environ.items()
                         if not k.upper().startswith(("FDTD_", "CUDA_", "CUBLAS_", "NVIDIA_"))
                         and k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
            child_env.update(resolved["environment_overrides"])
            proc = subprocess.run(resolved["argv"], cwd=folder, env=child_env, stdout=handle, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, check=False)
            returncode = proc.returncode
        process_state = "completed" if returncode == 0 else "failed"
    except (OSError, KeyboardInterrupt) as exc:
        process_state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        errors.append(f"solver launch/execution: {exc or 'interrupted'}")
    wall = time.monotonic() - start
    log_path = folder / "solver.log"
    if log_path.is_file():
        log = log_path.read_text(encoding="utf-8", errors="replace")
        artefacts.append(dict(path="solver.log", format="text", definition="solver stdout and stderr"))
    warnings.extend(dict.fromkeys(line for line in log.splitlines() if line.startswith(("WARNING", "[WARN]"))))
    if "FATAL:" in log:
        errors.extend(dict.fromkeys(line for line in log.splitlines() if "FATAL:" in line))
        if process_state == "completed":
            process_state = "failed"
    build_file = folder / "build_info.txt"
    if build_file.is_file() and build_file.stat().st_size:
        artefacts.append(artifact(folder, build_file.name, "text", definition="solver runtime and compiled build record"))
        build = metadata(build_file)
    count_field = build.get("mg_devices")
    count_match = re.match(r"([1-9][0-9]{0,9})(?:\s|$)", count_field or "")
    count_recorded = int(count_match[1]) if count_match else None
    device_error = None
    if count_recorded is not None and count_recorded != execution["gpus"]:
        device_error = f"solver recorded {count_recorded} GPU(s), requested {execution['gpus']}"
    elif count_recorded is None and (count_field is not None or execution["gpus"] > 1):
        device_error = "solver build record does not confirm the requested GPU count"
    if process_state != "completed":
        status = SOLVER_FAILED
    else:
        try:
            steps = read_steps(folder, scene, build)
            if device_error:
                raise ValueError(device_error)
            if steps is None or not 0 < steps <= execution["max_steps"]:
                raise ValueError("missing or implausible actual step count")
            if scene != "waveguide" and build.get("real_t") != execution["precision"]:
                raise ValueError("solver build record does not confirm requested precision")
            if file_digest(binary) != binary_sha or any(file_digest(path) != digest(raw)
                                                         for path, raw, _ in dependencies):
                raise ValueError("binary or input changed during the run")
            if scene == "openspace":
                spectrum = open_results(folder, resolved, log, artefacts, metrics)
                validation = check_reference(folder, spectrum, resolved["reference"], artefacts, metrics)
            elif scene == "pbc":
                periodic_results(folder, resolved, artefacts, metrics)
            else:
                mode_results(folder, resolved, artefacts, metrics)
        except (OSError, ValueError, KeyError, OverflowError) as exc:
            errors.append(f"result collection: {exc}")
            validation = dict(state="indeterminate" if device_error or resolved["reference"] else "not_run",
                              reason=str(exc))
            status = INCOMPLETE

    stopped = termination(log, steps, execution, process_state, scene)
    if status == 0:
        if stopped["state"] == "unknown" or validation["state"] == "indeterminate":
            status = INCOMPLETE
        elif stopped["condition_met"] is False:
            status = STOP_UNMET
        elif validation["state"] == "failed":
            status = REFERENCE_FAILED
    if scene != "waveguide" and "real_t" in build and build["real_t"] != execution["precision"]:
        warnings.append("Recorded solver field precision differs from requested precision.")
    if revision is None:
        warnings.append("Solver revision was not supplied. Use the binary hash and native build record for identification.")
    gpu = build.get("gpu")
    if not gpu and scene == "waveguide" and process_state == "completed":
        gpu = waveguide_gpu_model(resolved["effective_solver_environment"])
        warnings.append("Waveguide does not emit a native build record. Precision is selected by binary profile.")
        if gpu is None:
            warnings.append("Waveguide GPU model could not be determined.")
    if validation["state"] == "not_run" and not resolved["reference"]:
        validation["reason"] = "no reference requested"
    manifest = dict(manifest_version=1, schema_version=resolved["schema_version"], run_id=run_id, scene=scene,
                    solver=dict(revision=revision, binary_sha256=binary_sha, build_record=build),
                    input=records["sim.json"], resolved=dict(path=resolved_path.name, sha256=file_digest(resolved_path)),
                    structure=records["structure.json"], materials=materials,
                    archived_inputs=records, precision=execution["precision"],
                    gpu=dict(count_requested=execution["gpus"], model_record=gpu,
                             count_recorded=count_recorded),
                    steps=steps, wall_time_s=wall, execution=dict(state=process_state, solver_exit_code=returncode,
                                                                   wrapper_exit_code=status),
                    termination=stopped, validation=validation, metrics=metrics, artefacts=artefacts,
                    effective_environment=resolved["effective_solver_environment"], warnings=warnings, errors=errors)
    write_json(folder / "manifest.json", manifest)
    emit(dict(run_id=run_id, manifest=str(folder / "manifest.json"), execution=manifest["execution"],
              termination=stopped["state"], validation=validation["state"]))
    return status


def inspect(path, fields):
    manifest, _ = read_json(path, "$.manifest")
    require(isinstance(manifest, dict) and manifest.get("manifest_version") == 1,
            "MANIFEST", "$.manifest", "expected a versioned result manifest", [1])
    if not fields:
        return manifest
    result = {}
    for field in fields:
        value = manifest
        for key in field.removeprefix("$.").split("."):
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif isinstance(value, list) and key.isdecimal() and int(key) < len(value):
                value = value[int(key)]
            else:
                raise ContractError("INSPECT_FIELD", field, "manifest field not found",
                                    list(value) if isinstance(value, dict) else "existing manifest field or array index")
        result[field] = value
    return result


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ContractError("USAGE", "$", message,
                            "sim.json {validate,resolve,run,inspect} or {validate,resolve,run,inspect} sim.json")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    commands = ("validate", "resolve", "run", "inspect")
    if len(args) >= 2 and args[0] in commands:
        args[0], args[1] = args[1], args[0]
    parser = Parser(description=__doc__)
    parser.add_argument("input", type=Path, help="simulation JSON or, for inspect, a manifest JSON")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--solver", type=Path, help="explicit binary for the selected build precision")
    parser.add_argument("--solver-revision", help="source commit used to build the binary")
    parser.add_argument("--field", action="append", default=[], help="inspect a dotted manifest field (repeatable)")
    try:
        opts = parser.parse_args(args)
        path = opts.input.resolve()
        if opts.command == "inspect":
            value, _ = read_json(path, "$")
            if isinstance(value, dict) and "manifest_version" in value:
                emit(inspect(path, opts.field))
            else:
                schema, _ = read_json(SCHEMA, "$.schema_version")
                cfg = schema_value(value, schema, schema)
                outdir = path.parent / cfg["execution"]["outdir"]
                emit(inspect(outdir / "results" / "manifest.json", opts.field))
            return 0
        require(not opts.field, "USAGE", "--field",
                "field selection requires inspect", ["inspect"])
        if opts.solver_revision is not None:
            require(re.fullmatch(r"[0-9a-f]{40}", opts.solver_revision) is not None, "VALUE", "--solver-revision",
                    "expected a full Git revision", "40 lowercase hex characters")
        resolved, outdir, dependencies, materials = prepare(path, opts.solver)
        if opts.command == "validate":
            emit(dict(status="valid", scene=resolved["scene"], capability_catalog=resolved["capability_catalog"],
                      warnings=resolved["warnings"]))
        elif opts.command == "resolve":
            target = outdir / "resolved.json"
            write_json(target, resolved)
            emit(dict(status="resolved", path=str(target), scene=resolved["scene"]))
        elif opts.command == "run":
            return run_case(resolved, outdir, dependencies, materials, opts.solver_revision)
        return 0
    except ContractError as exc:
        emit(exc.record, sys.stderr)
        return exc.status
    except (OSError, OverflowError) as exc:
        emit(dict(code="IO", field="$", reason=str(exc), allowed="readable inputs and writable output folder"), sys.stderr)
        return IO_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
