# Step 4 run record

Job X5C4125, NVIDIA GeForce RTX 3060 (12288 MiB total, 11192 MiB free
at start), successful runner and solver exit. Source `cd4888fb8d40aaca85dc9ad11ea1653b9a011aa4`;
archive MD5 `d09d985243bce85374f724a94901f20b`.
Verified reused fp32 production binary SHA-256:
`fc908bed2e2d081251e0a91e2d264058e3d7618f7b88907e26f6edb313e28958`.
Solver source and build script matched before reuse. Occupancy was checked
and the shared flock held throughout. No wall-clock timeout was used.
The step cap remains 100000. See [registration](STEP4_PROTOCOL.md).
The blocked HPC job X5C3125 produced no numerical evidence; X5C4125 is
its requested replacement. The 1.25 nm grid is 65,894,400 cells. Field shutoff occurred at step
37332, at an E-squared ratio of 6.74e-9.

Publication convergence is not established: CV_mesh is FAIL. The 2.5 to 1.25 nm resonance shift is 25.362873 nm (limit 5 nm); peak-A change is 0.006589 (limit 0.02).

| Cell (nm) | Interior resonance (nm) | Peak A | Shift per halving (nm) | Peak A change | max residual | Shutoff | Job | GPU |
|---|---|---|---|---|---|---|---|---|
| 10 | 709.220472 | 0.952174 | - | - | 9.85e-07 | True | X5C310 | NVIDIA GeForce RTX 3060 |
| 5 | 782.778589 | 0.970808 | 73.558117 | 0.018634 | 9.81e-07 | True | X5C305 | NVIDIA GeForce RTX 3060 |
| 2.5 | 823.893111 | 0.983480 | 41.114522 | 0.012672 | 9.51e-07 | True | X5C3025 | NVIDIA GeForce RTX 3060 |
| 1.25 | 849.255984 | 0.990069 | 25.362873 | 0.006589 | 9.77e-07 | True | X5C4125 | NVIDIA GeForce RTX 3060 |


On the Yee grid, the disk's curved rim is represented as a staircase. The resulting geometry error is a known limitation of the method.
**Inference** — Staircasing contributes to the measured resonance shifts. The uniform refinement also changes resolution through the spacer, so it leaves the rim's contribution unresolved.
Body-fitted finite element and discontinuous Galerkin methods represent the curved surface directly. See [limitations §13](../../../docs/limitations.md#13-plasmonic-resonance-heights-linewidths-and-channel-balance-are-sensitive-to-the-grid).

## Runner lines

```text
EVIDENCE_SHA cd4888fb8d40aaca85dc9ad11ea1653b9a011aa4
JOB X5C4125
fc908bed2e2d081251e0a91e2d264058e3d7618f7b88907e26f6edb313e28958  BINARY_SOURCE/bin/femtowave
NVIDIA GeForce RTX 3060, 12288 MiB, 11192 MiB
GRID 240 x 240 x 1144 = 65894400 cells; fp32 production
[OK] CV_cons max_residual=9.7658e-07 limit=0.001
[OK] CV_shutoff explicit_stopped=True
[OK] CV_resonance wavelength_nm=849.255984 A=0.990069
POINT_RC=0
```

## Recomputed gates from archived spectra and logs

```text
[OK] CV_cons max_residual=9.85e-07 limit=0.001
[OK] CV_shutoff explicit_stopped=True
[OK] CV_resonance wavelength_nm=709.220472 A=0.952174
[OK] CV_cons max_residual=9.81e-07 limit=0.001
[OK] CV_shutoff explicit_stopped=True
[OK] CV_resonance wavelength_nm=782.778589 A=0.970808
[OK] CV_cons max_residual=9.51e-07 limit=0.001
[OK] CV_shutoff explicit_stopped=True
[OK] CV_resonance wavelength_nm=823.893111 A=0.98348
[OK] CV_cons max_residual=9.7658e-07 limit=0.001
[OK] CV_shutoff explicit_stopped=True
[OK] CV_resonance wavelength_nm=849.255984 A=0.990069
[INFO] CV_pair 10->5 nm shift_nm=73.5581174 change_A=0.018634
[INFO] CV_pair 5->2.5 nm shift_nm=41.1145218 change_A=0.012672
[INFO] CV_pair 2.5->1.25 nm shift_nm=25.3628733 change_A=0.006589
[FAIL] CV_mesh shift_nm=25.3628733 limit_nm=5 change_A=0.006589 limit_A=0.02
```

The older CV_mesh VOID described the then-missing finest result. The new
measured verdict does not erase the prior SW_selection VOID or the
baseline POSTHOC_resonance_mesh FAIL (10.502359 nm). All baseline and sweep
evidence remains in `data/`. Conservation is an output identity because
A=1-R-T; explicit field shutoff is not a spectral error estimate.

## Memory assessment and follow-up

At 0.625 nm, Nx=Ny=480 and Nz=2280 give 525,312,000 uniform cells.
Six fp32 fields and three uint8 material-ID arrays require at least
14,183,424,000 bytes = 13.209 GiB before halos, ADE, CPML and monitors.
This exceeds the entire 12 GiB GPU; no 0.625 nm job was submitted.
See `data/step4/memory_0625.json` for the calculation and allocation basis.

The measured shift sequence is 41.114522 nm, then 25.362873 nm.
Documented limitation: "thin-gap resonance converges only with the graded z
axis, issue #244". This is a follow-up direction, not a measured assertion
that a graded mesh passes. A separate registered graded-axis study is
needed; this task does not change solver defaults or geometry.

AM1.5G remains TODO until a cited offline irradiance table is supplied.
`data/step4/provenance.json` retains original and sanitized SHA-256 hashes.
Only runtime path tokens were removed; spectral numbers are unchanged.
