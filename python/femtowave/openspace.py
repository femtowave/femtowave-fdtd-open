"""Run --scene openspace from Python and read the results into numpy.

    import femtowave as fw
    s = fw.Structure()
    ag = s.material_file("silver", "materials/Ag_SCP_M3.json")
    s.sphere("particle", ag, center=(-22, 0, 0), radius=20, repeat=(2, (44, 0, 0)))
    r = fw.OpenSpace(s, grid_n=140, nfreq=50, steps=60000).run("out/dimer")
    r.lambda_nm, r.q_ext, r.sigma_ext_nm2

This calls the solver executable (bin/femtowave, or FEMTOWAVE_BIN) as a subprocess with exactly the command line and
environment you would type, and keeps both in the result (`Result.command`, `Result.env`), so every Python run can be
repeated from a shell. Nothing here changes how the solver computes.
"""
from __future__ import annotations

import math
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import numpy as np

from .structure import Structure


class FemtowaveError(RuntimeError):
    """The solver refused the run or failed; the message holds its FATAL lines and the log path."""


def find_binary(precision: str = "fp32") -> str:
    """FEMTOWAVE_BIN if set, else bin/femtowave (fp32) or bin/femtowave_fp64 of this repository."""
    env = os.environ.get("FEMTOWAVE_BIN")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    name = {"fp32": "femtowave", "fp64": "femtowave_fp64"}[precision]
    return os.path.join(root, "bin", name)


def read_spectra(path: str):
    """lambda_nm, EXT, ABS, SCA columns of a fdtd_spectra*.dat file (efficiencies Q)."""
    a = np.loadtxt(path, comments="#", ndmin=2)
    if a.shape[1] != 4:
        raise FemtowaveError(f"{path}: expected 4 columns (lambda_nm EXT ABS SCA), found {a.shape[1]}")
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


@dataclass
class Result:
    workdir: str
    command: List[str]
    env: Dict[str, str]
    radius_nm: float
    lambda_nm: np.ndarray
    q_ext: np.ndarray
    q_abs: np.ndarray
    q_sca: np.ndarray
    log: str
    us_per_step: Optional[float] = None
    gcups: Optional[float] = None

    @property
    def area_nm2(self) -> float:
        """Reference area pi radius_nm^2 of the efficiencies."""
        return math.pi * self.radius_nm ** 2

    @property
    def sigma_ext_nm2(self) -> np.ndarray:
        return self.q_ext * self.area_nm2

    @property
    def sigma_abs_nm2(self) -> np.ndarray:
        return self.q_abs * self.area_nm2

    @property
    def sigma_sca_nm2(self) -> np.ndarray:
        return self.q_sca * self.area_nm2

    def shell_command(self) -> str:
        """The run as one shell line (environment, then the command), to repeat it outside Python."""
        envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(self.env.items()))
        return f"cd {shlex.quote(self.workdir)} && " + (envs + " " if envs else "") + " ".join(shlex.quote(c) for c in self.command)


@dataclass
class OpenSpace:
    """An open-space run (six-face CPML, TF/SF plane wave along +z, E along x).

    structure  a Structure, a path to a structure file, or a built-in scene code 1..4
    grid_n     cells per axis (positional gridN)
    nfreq      number of wavelengths (positional nfreq)
    radius_nm  enclosing radius (structure) or sphere radius (scene code); default: the structure's reach
    steps / time_fs   run length: a step count, or a physical time (FDTD_TIME_FS)
    dx_nm      cell size (uniform part of the grid)
    lambda_nm  (min, max) band in nm (FDTD_LAMBDA_MIN_NM / MAX_NM); default: the solver's 300..900 nm
    pml_cells  CPML depth in cells (FDTD_PML_CELLS); default: the solver's
    fine_nm    graded grid: fine spacing around the object (FDTD_NU_FINE_NM)
    precision  "fp32" (bin/femtowave) or "fp64" (bin/femtowave_fp64)
    env        any further environment variables, passed as given (e.g. {"FDTD_OPEN_FUSED": "2"})
    """
    structure: Union[Structure, str, int]
    grid_n: int
    nfreq: int
    radius_nm: Optional[float] = None
    steps: Optional[int] = None
    time_fs: Optional[float] = None
    dx_nm: float = 1.0
    lambda_nm: Optional[tuple] = None
    pml_cells: Optional[int] = None
    fine_nm: Optional[float] = None
    precision: str = "fp32"
    env: Dict[str, str] = field(default_factory=dict)
    binary: Optional[str] = None

    def _radius(self) -> float:
        if self.radius_nm is not None:
            return float(self.radius_nm)
        if isinstance(self.structure, Structure):
            r = self.structure.reach_nm()
        elif isinstance(self.structure, str):
            r = Structure.load(self.structure).reach_nm()
        else:
            raise FemtowaveError("radius_nm is required with a built-in scene code")
        if not r > 0:
            raise FemtowaveError("the structure is empty: give radius_nm (the reference radius of the efficiencies)")
        return r

    def command(self, structure_path: Optional[str]) -> (List[str], Dict[str, str]):
        if (self.steps is None) == (self.time_fs is None):
            raise FemtowaveError("give exactly one of steps and time_fs")
        r = self._radius()
        scene = 5 if structure_path else int(self.structure)
        if scene not in (1, 2, 3, 4, 5):
            raise FemtowaveError(f"scene code {scene}: use 1..4 or a structure")
        nmax = int(self.steps) if self.steps is not None else 1   # FDTD_TIME_FS replaces nmax
        cmd = [self.binary or find_binary(self.precision), "--scene", "openspace",
               str(nmax), str(scene), str(int(self.grid_n)), str(int(self.nfreq)), repr(r)]
        if self.dx_nm != 1.0:
            cmd += [repr(0.5 * r), repr(float(self.dx_nm))]   # core_radius_nm is positional before dx_nm (unused unless scene 2)
        if structure_path:
            cmd += ["--structure", structure_path]
        env = {"FDTD_OPEN_WALLTIME": "1"}
        if self.time_fs is not None:
            env["FDTD_TIME_FS"] = repr(float(self.time_fs))
        if self.lambda_nm is not None:
            env["FDTD_LAMBDA_MIN_NM"], env["FDTD_LAMBDA_MAX_NM"] = repr(float(self.lambda_nm[0])), repr(float(self.lambda_nm[1]))
        if self.pml_cells is not None:
            env["FDTD_PML_CELLS"] = str(int(self.pml_cells))
        if self.fine_nm is not None:
            env["FDTD_NU_FINE_NM"] = repr(float(self.fine_nm))
        env.update({k: str(v) for k, v in self.env.items()})
        return cmd, env

    def run(self, workdir: str, timeout: Optional[float] = None, quiet: bool = True) -> Result:
        os.makedirs(workdir, exist_ok=True)
        workdir = os.path.abspath(workdir)
        spath = None
        if isinstance(self.structure, Structure):
            spath = self.structure.save(os.path.join(workdir, "structure.json"))
        elif isinstance(self.structure, str):
            spath = os.path.abspath(self.structure)
        cmd, env = self.command(spath)
        full_env = dict(os.environ); full_env.update(env)
        for old in os.listdir(workdir):
            if old.startswith("fdtd_spectra") and old.endswith(".dat"):
                os.remove(os.path.join(workdir, old))
        p = subprocess.run(cmd, cwd=workdir, env=full_env, capture_output=True, text=True, timeout=timeout)
        log = p.stdout + p.stderr
        with open(os.path.join(workdir, "log.txt"), "w") as f:
            f.write(log)
        if not quiet:
            print(log)
        if p.returncode != 0:
            fatal = [l for l in log.splitlines() if "FATAL" in l or "Invalid" in l]
            raise FemtowaveError(f"the solver exited with {p.returncode}: " + ("; ".join(fatal) or "see " + os.path.join(workdir, "log.txt")))
        found = sorted(f for f in os.listdir(workdir) if f.startswith("fdtd_spectra") and f.endswith(".dat"))
        if not found:
            raise FemtowaveError(f"no spectra file in {workdir} (see log.txt)")
        lam, ext, ab, sca = read_spectra(os.path.join(workdir, found[0]))
        m = re.search(r"([0-9.]+) us/step, ([0-9.]+) GCUPS", log)
        return Result(workdir, cmd, env, self._radius(), lam, ext, ab, sca, log,
                      float(m.group(1)) if m else None, float(m.group(2)) if m else None)
