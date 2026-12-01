import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from femtowave import run


EXAMPLE = run.ROOT / "examples/registered/01_mie_sphere"


class ContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config_path = self.root / "sim.json"
        self.cfg = json.loads((EXAMPLE / "sim.json").read_text())
        self.structure = self.root / "sim_sphere.json"
        shutil.copyfile(EXAMPLE / self.structure.name, self.structure)
        self.binary = self.root / "fake_binary"
        self.binary.write_bytes(b"solver test double")
        env = patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("FDTD_")}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def prepare(self):
        run.write_json(self.config_path, self.cfg)
        return run.prepare(self.config_path, self.binary)

    def error(self, code, field):
        with self.assertRaises(run.ContractError) as found:
            self.prepare()
        self.assertEqual(found.exception.record["code"], code)
        self.assertEqual(found.exception.record["field"], field)
        self.assertTrue(found.exception.record["allowed"])
        self.assertTrue(found.exception.record["reason"])

    def cli(self, *args):
        env = {**os.environ, "PYTHONPATH": str(run.ROOT / "python")}
        return subprocess.run([sys.executable, "-m", "femtowave.run", *map(str, args)],
                              capture_output=True, text=True, env=env, check=False)

    def test_cli_and_radius_resolution(self):
        a, _, dep_a, _ = self.prepare()
        check = self.cli(self.config_path, "validate")
        self.assertEqual(check.returncode, 0, check.stderr)
        result = json.loads(check.stdout)
        self.assertEqual(result["scene"], "openspace")
        self.assertEqual(result["capability_catalog"]["audited_main_sha"], "7d2e04cf1b65a6006de47264e9485ea19f99cb60")
        catalog_path = run.ROOT / "docs/capabilities.json"
        self.assertEqual(result["capability_catalog"]["sha256"], run.file_digest(catalog_path))
        check = self.cli("resolve", self.config_path, "--solver", self.binary)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(json.loads(Path(json.loads(check.stdout)["path"]).read_text()), a)
        self.assertEqual(a["discretization"]["cells"], [156, 156, 156])
        self.assertEqual(a["discretization"]["pml_cells"], 25)
        self.assertAlmostEqual(a["discretization"]["dt_s"], 64e-9 / (2 * run.C0), places=27)
        self.assertEqual(a["solver_settings"]["nominal_pulse_wavelength_nm"], [300, 900])
        self.structure.write_bytes(self.structure.read_bytes().replace(b'"radius": 1300', b'"radius": 1364'))
        b, _, dep_b, _ = self.prepare()
        self.assertEqual(dep_a[0][1], dep_b[0][1])
        self.assertNotEqual(dep_a[1][1], dep_b[1][1])
        a["solver_settings"]["ntff_margin_cells"] -= 1
        a["solver_settings"]["reference_radius_nm"] = a["reference"]["radius_nm"] = 1364
        a["argv"][a["argv"].index("--radius-nm") + 1] = "1364.0"
        self.assertEqual(a, b)

    def test_invalid_json_exit_and_diagnostic(self):
        self.config_path.write_text('{"a":1,"a":2}')
        result = self.cli(self.config_path, "validate")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertEqual(json.loads(result.stderr)["code"], "INVALID_JSON")

    def test_missing_solver_reports_path_without_creating_results(self):
        missing = self.root / "missing solver"
        for precision, binary, override in (
            ("fp32", run.ROOT / "bin/femtowave", ()),
            ("fp64", run.ROOT / "bin/femtowave_fp64", ()),
            ("fp64", missing, ("--solver", missing)),
        ):
            with self.subTest(precision=precision, binary=binary):
                # Force the missing result for the default path even on a machine with a local build.
                self.cfg["execution"]["precision"] = precision
                run.write_json(self.config_path, self.cfg)
                if not override:
                    with patch.object(run.Path, "is_file", return_value=False):
                        check = io.StringIO()
                        with contextlib.redirect_stderr(check):
                            status = run.main([str(self.config_path), "run"])
                    diagnostic = check.getvalue()
                else:
                    result = self.cli(self.config_path, "run", *override)
                    status, diagnostic = result.returncode, result.stderr
                    self.assertEqual(result.stdout, "")
                self.assertEqual(status, run.SOLVER_FAILED, diagnostic)
                error = json.loads(diagnostic)
                self.assertEqual(error["code"], "SOLVER_MISSING")
                self.assertIn(str(binary.resolve()), error["reason"])
                self.assertIn("tools/build_v1.sh", error["allowed"])
                self.assertIn("--solver PATH", error["allowed"])
                self.assertFalse((self.root / self.cfg["execution"]["outdir"]).exists())

    def test_multi_gpu_requires_available_capability_and_verified_count(self):
        self.cfg["execution"].update(precision="fp64", gpus=1)
        resolved, *_ = self.prepare()
        self.assertEqual(resolved["execution"]["gpus"], 1)
        for count in (2, 3, 4):
            with self.subTest(precision="fp64", gpus=count):
                self.cfg["execution"]["gpus"] = count
                self.error("UNSUPPORTED_COMBINATION", "$.execution.gpus")
        self.cfg["execution"].update(precision="fp32", gpus=3)
        resolved, *_ = self.prepare()
        self.assertEqual(resolved["execution"]["gpus"], 3)
        self.cfg["domain"]["boundary"].update(x="periodic", y="periodic")
        self.error("UNSUPPORTED_COMBINATION", "$.execution.gpus")

    def test_zero_exit_fatal_solver_is_failed(self):
        resolved, *args = self.prepare()
        resolved["argv"] = [sys.executable, "-c", "print('FATAL: test solver refused')"]
        with patch.object(run, "emit"), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run.run_case(resolved, *args, None), run.SOLVER_FAILED)
        manifest = json.loads((args[0] / "results" / "manifest.json").read_text())
        self.assertEqual(manifest["execution"], {"state": "failed", "solver_exit_code": 0,
                                                "wrapper_exit_code": run.SOLVER_FAILED})
        self.assertEqual(manifest["errors"], ["FATAL: test solver refused"])

    def test_schema_errors(self):
        baseline = copy.deepcopy(self.cfg)
        for change, code, field in [
            (lambda c: c.update(schema_version=2), "VALUE", "$.schema_version"),
            (lambda c: c.update(scene="openspace"), "UNKNOWN_FIELD", "$.scene"),
            (lambda c: c.pop("grid"), "REQUIRED_FIELD", "$.grid"),
            (lambda c: c["grid"].update(cell_nm="64 nm"), "UNITS", "$.grid.cell_nm"),
            (lambda c: c["grid"].update(cell_um=0.064), "UNITS", "$.grid.cell_um"),
            (lambda c: c["execution"].update(gpus=True), "TYPE", "$.execution.gpus"),
            (lambda c: c["domain"]["cell_nm"].__setitem__(0, 9985), "GRID_ALIGNMENT", "$.domain.cell_nm[0]"),
            (lambda c: c["domain"]["cell_nm"].__setitem__(0, 5120), "UNSUPPORTED_COMBINATION", "$.domain.cell_nm"),
            (lambda c: c["domain"]["boundary"].update(x="periodic"), "UNSUPPORTED_BOUNDARY", "$.domain.boundary"),
            (lambda c: c["execution"].update(gpus=5), "UNSUPPORTED_COMBINATION", "$.execution.gpus"),
            (lambda c: c["source"].update(direction="-z"), "UNSUPPORTED_COMBINATION", "$.source"),
            (lambda c: c["outputs"].update(rta=True), "UNSUPPORTED_OUTPUT", "$.outputs.rta"),
            (lambda c: c["outputs"].update(field_map=dict(wavelength_nm=5000, x_index=10)),
             "UNSUPPORTED_OUTPUT", "$.outputs.field_map"),
            (lambda c: c["grid"].update(pml_nm=9000), "GEOMETRY", "$.domain.cell_nm"),
            (lambda c: c["structure"].update(path="missing.json"), "FILE_READ", "$.structure.path"),
        ]:
            with self.subTest(code=code, field=field):
                self.cfg = copy.deepcopy(baseline)
                change(self.cfg)
                self.error(code, field)

    def test_structure_and_numerical_errors(self):
        data = json.loads(self.structure.read_text())
        run.write_json(self.structure, {**data, "units": "cm"})
        self.error("STRUCTURE", "$.structure.path")
        data["objects"][0]["radius"] = 9000
        run.write_json(self.structure, data)
        self.error("GEOMETRY", "$.domain.cell_nm")
        self.cfg["source"]["wavelength_nm"] = [8000, 4400]
        self.error("VALUE", "$.source.wavelength_nm")

    def test_material_band_model_and_hash(self):
        data = json.loads(self.structure.read_text())
        data["materials"]["silicon"] = {"file": "dispersion.json"}
        run.write_json(self.structure, data)
        self.cfg.pop("reference")
        model_path = self.root / "dispersion.json"
        model = dict(model="drude", eps_inf=2, omega_p_rad_s=1e15, gamma_rad_s=1e12)
        run.write_json(model_path, model)
        self.error("MATERIAL_BAND", "$.structure.materials.silicon.valid_nm")
        model.update(valid_nm=[4400, 7000])
        run.write_json(model_path, model)
        self.error("MATERIAL_BAND", "$.structure.materials.silicon.valid_nm")
        model.update(valid_nm=[4400, 8000], eps_inf=0.5)
        run.write_json(model_path, model)
        self.error("MATERIAL_CFL", "$.structure.materials.silicon.eps_inf")
        model.update(eps_inf=2, gamma_rad_s=-1)
        run.write_json(model_path, model)
        self.error("MATERIAL_MODEL", "$.structure.materials.silicon.gamma_rad_s")
        model.update(gamma_rad_s=1e12)
        run.write_json(model_path, model)
        _, _, _, materials = self.prepare()
        self.assertEqual(materials["silicon"]["sha256"], hashlib.sha256(model_path.read_bytes()).hexdigest())

    def test_pbc_and_waveguide_dispatch(self):
        self.cfg.pop("reference")
        self.cfg["domain"]["boundary"].update(x="periodic", y="periodic")
        self.cfg["outputs"] = dict(rta=True)
        resolved, _, _, _ = self.prepare()
        self.assertEqual(resolved["scene"], "pbc")
        self.assertEqual(resolved["discretization"]["pml_axes"], ["z"])
        self.cfg["outputs"]["field_map"] = dict(wavelength_nm=5000, x_index=25)
        self.error("UNSUPPORTED_OUTPUT", "$.outputs.field_map")
        self.cfg["source"] = dict(type="mode", wavelength_nm=1550, source_index=50, monitor_indices=[40, 80])
        self.error("UNSUPPORTED_BOUNDARY", "$.domain.boundary")
        self.cfg["domain"]["boundary"].update(x="open", y="open")
        self.cfg["outputs"] = dict(modal_flux=True)
        self.error("UNSUPPORTED_COMBINATION", "$.execution.stop.auto_shutoff")
        self.cfg["execution"]["stop"]["auto_shutoff"] = 0
        run.write_json(self.structure, dict(width_nm=500, height_nm=220, n_core=3.48, n_clad=1.444))
        resolved, _, _, _ = self.prepare()
        self.assertEqual(resolved["scene"], "waveguide")
        self.assertEqual(resolved["source"]["bandwidth_fraction"], 0.05)
        self.assertNotIn("--structure", resolved["argv"])
        self.cfg["source"]["monitor_indices"] = [80, 40]
        self.error("GEOMETRY", "$.source.monitor_indices")

    def test_ambient_solver_flags_refused(self):
        with patch.dict(os.environ, {"FDTD_STOP_AT": "5"}):
            self.error("ENVIRONMENT", "$.execution")

    def test_periodic_output_descriptions(self):
        resolved = {"source": {"n_freq": 2}, "solver_settings": {"field_map": {}}}
        (self.root / "adm_unitcell_spectra_complex.dat").write_text(
            "# freq_thz R_P T_P A_P r_re r_im t_re t_im phi_r_rad phi_t_rad\n"
            "20 0.2 0.6 0.2 0 0 0 0 0 0\n25 0.3 0.6 0.1 0 0 0 0 0 0\n")
        (self.root / "adm_unitcell_monitors_complex.dat").write_text(
            "# freq_thz Ex_ref_re Ex_ref_im\n20 1 0\n25 1 0\n")
        meta = "plane: yz\nx_index: 2\nactual_freq_thz: 20\nNz: 2\nNy: 3\n"
        for c in ("Ex", "Ey", "Hy"):
            (self.root / f"yz_field_{c}.csv").write_text("0,1,2\n3,4,5\n")
            meta += f"yz_field_{c}.csv: Yee location for {c}\n"
        (self.root / "yz_field_meta.txt").write_text(meta)
        artefacts, metrics = [], []
        run.periodic_results(self.root, resolved, artefacts, metrics)
        self.assertEqual([m["value"] for m in metrics], [0.3, 0.6, 0.2])
        self.assertEqual(artefacts[-1]["axes"], ["z", "y"])
        self.assertEqual(artefacts[-1]["shape"], [2, 3])
        self.assertEqual(artefacts[-1]["component"], "Hy")
        self.assertIsNone(artefacts[-1]["complex_convention"])
        self.assertIn("real and imaginary", artefacts[0]["complex_convention"])

    def test_waveguide_output_descriptions(self):
        monitors = [30, 80]
        lines = ["# waveguide steps=5000"]
        lines.extend(f"inc {f} 2 0" for f in run.MODE_FREQUENCIES)
        lines.extend(f"plane {k} {f} 1 1 0 0 0" for k in monitors for f in run.MODE_FREQUENCIES)
        (self.root / "waveguide.dat").write_text("\n".join(lines))
        artefacts, metrics = [], []
        run.mode_results(self.root, {"source": {"monitor_indices": monitors}}, artefacts, metrics)
        self.assertEqual(run.read_steps(self.root, "waveguide", {}), 5000)
        self.assertEqual({m["name"]: m["value"] for m in metrics},
                         {"forward_mode_ratio_k30": 0.25, "forward_mode_ratio_k80": 0.25})
        self.assertEqual(artefacts[0]["columns"]["plane"][3], "a_plus_re")

    def test_process_states_manifest_hashes_and_inspect(self):
        self.cfg["source"]["n_freq"] = 2
        reference = self.cfg.pop("reference")
        cases = [
            ("decay", 0, "[SHUTOFF] stopped at step 512 of 150000: E^2", 512, 0, "completed", "auto_shutoff"),
            ("devices", 0, "[SHUTOFF] stopped at step 512 of 150000: E^2", 512, 7, "completed", "auto_shutoff"),
            ("cap", 0, "[SHUTOFF] nmax = 150000 reached", 150000, 5, "completed", "max_steps"),
            ("fixed", 0, "[SHUTOFF] off: ran 150000 steps", 150000, 0, "completed", "fixed_steps"),
            ("invalid", 0, "[SHUTOFF] off since step 512: a non-finite field sum; ran to nmax = 150000",
             150000, 5, "completed", "nonfinite_shutoff_monitor"),
            ("fatal", 19, "FATAL: test solver refused", None, 4, "failed", "interrupted"),
            ("missing", 0, "", None, 7, "completed", "unknown"),
            ("reference", 0, "[SHUTOFF] stopped at step 512 of 150000: E^2", 512, 6, "completed", "auto_shutoff"),
        ]
        for tag, rc, message, steps, expected, process, stop in cases:
            with self.subTest(tag=tag):
                self.cfg["execution"]["outdir"] = tag
                self.cfg["execution"]["stop"]["auto_shutoff"] = 0 if tag == "fixed" else 0.001
                if tag == "reference":
                    self.cfg["reference"] = reference
                args = self.prepare()

                def fake(argv, cwd, stdout, **kwargs):
                    if "compare" in argv:
                        stdout.write(b"nfreq 2 max|dEXT|/max(Qext) = 1.2345 % max|dSCA|/max(Qsca) = 2.3456 %\n")
                        return subprocess.CompletedProcess(argv, 1)
                    self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
                    stdout.write((message + "\n").encode())
                    if steps:
                        count = 2 if tag == "devices" else 1
                        (cwd / "build_info.txt").write_text(
                            f"steps_run: {steps} (test)\nreal_t: fp32\ngpu: test GPU\nmg_devices: {count}\n")
                        stdout.write(b"Saved spectra to custom-spectrum.dat\n")
                        (cwd / "custom-spectrum.dat").write_text("# lambda_nm EXT ABS SCA\n4400 3 1 2\n8000 1 0 1\n")
                    return subprocess.CompletedProcess(argv, rc)

                with patch.object(run.subprocess, "run", side_effect=fake), patch.object(run, "emit"), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(run.run_case(*args, "a" * 40), expected)
                folder = self.root / tag / "results"
                man = json.loads((folder / "manifest.json").read_text())
                self.assertEqual(man["execution"]["state"], process)
                self.assertEqual(man["termination"]["state"], stop)
                self.assertEqual(man["validation"]["state"],
                                 {"reference": "failed", "devices": "indeterminate"}.get(tag, "not_run"))
                if tag == "devices":
                    self.assertEqual(man["execution"]["wrapper_exit_code"], run.INCOMPLETE)
                    self.assertEqual(man["gpu"]["count_requested"], 1)
                    self.assertEqual(man["gpu"]["count_recorded"], 2)
                    self.assertIn("result collection: solver recorded 2 GPU(s), requested 1", man["errors"])
                self.assertEqual(man["effective_environment"]["FDTD_LAMBDA_MIN_NM"], "4400")
                self.assertEqual(man["solver"]["binary_sha256"], run.file_digest(self.binary))
                self.assertEqual(man["resolved"]["sha256"], run.file_digest(folder / "resolved.json"))
                self.assertEqual(man["structure"]["sha256"], run.file_digest(self.structure))
                if expected == 0:
                    self.assertEqual(man["metrics"][0]["value"], 3)
                    self.assertIn("custom-spectrum.dat", [entry["path"] for entry in man["artefacts"]])
                    self.assertEqual(man["artefacts"][-1]["columns"][-1], "scattering_nm2")

        inspected = self.cli("inspect", folder / "manifest.json", "--field", "validation.state", "--field", "metrics.0.name")
        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        self.assertEqual(json.loads(inspected.stdout),
                         {"validation.state": "failed", "metrics.0.name": "extinction_efficiency_max"})
        no_field = self.cli(self.config_path, "inspect", "--field", "invalid")
        self.assertEqual(json.loads(no_field.stderr)["code"], "INSPECT_FIELD")
        existing = self.cli(self.config_path, "run", "--solver", self.binary)
        self.assertEqual(existing.returncode, 3, existing.stderr)
        self.assertEqual(json.loads(existing.stderr)["code"], "OUTPUT_EXISTS")
        self.structure.unlink()
        archived = self.cli(self.config_path, "inspect", "--field", "validation.state")
        self.assertEqual(archived.returncode, 0, archived.stderr)
        self.assertEqual(json.loads(archived.stdout), {"validation.state": "failed"})


if __name__ == "__main__":
    unittest.main()
