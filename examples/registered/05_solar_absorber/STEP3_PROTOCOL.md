# Step 3 registration (before any step 3 GPU run)

This adds gates; it does not replace Stage 1, Stage 2 or the recorded red
interior-resonance diagnostic. Assumed under ruling R9: local registration
and file-bridge delivery substitute for a PR update in this offline task.

1. Sweep all 16 combinations of spacer thickness 10, 15, 20, 30 nm and disk
   radius 60, 75, 90, 105 nm at 5 nm cubic cells. Period 300 nm, disk height
   40 nm, mirror 150 nm; air -> disk -> silica -> gold along +z (R2).
   Spacer occupies [-t,0], disk [-t-40,-t]. Constant silica eps=2.10;
   gold is Au_JC1972_4P.json. One bridge job per point, submitted serially.
2. Resonance means the strongest sampled strict local absorption maximum
   inside 500--1000 nm (both neighbours in the full 400--1000 nm spectrum).
   No fit or interpolation; frequency ties choose the first sample.
   Select the highest resonance A among points whose resonance is inside
   600--900 nm inclusive. Exact ties choose smaller thickness, then radius.
   Require all 16 valid spectra and all per-point gates before selection.
   A missing interior peak is VOID, not a band-edge substitute.
3. Every point: `SW_cons` max|1-R-T-A| <= 1e-3, `SW_shutoff` explicit
   `[SHUTOFF] stopped at step` and successful exit. `SW_resonance` requires
   a finite interior peak. No requirement that every resonance is eligible.
4. Chosen design: 10, 5, 2.5 nm cubic cells on the small GPU, 1.25 nm on a
   V100 through the HPC bridge. `CV_cons`, `CV_shutoff`, `CV_resonance` as
   above at every mesh. `CV_mesh`: all four meshes required, resonance shift
   between 2.5 and 1.25 nm <=5 nm AND absolute peak A change <=0.02.
   Print every adjacent-halving shift and A change. Missing finest run is
   VOID; a measured failed finest pair stays red, documenting staircase
   geometry error. No publication-converged label unless all gates pass.
5. Numerical settings retained from Stage 2: fp32, Ex, normal incidence,
   no symmetry, object region 300 nm; CPML 240 nm, source clearance 40 nm,
   source/reflection clearance 100 nm, monitor/object clearance 200 nm.
   1201 frequencies 299.792458--749.481145 THz (400--1000 nm), E2 shutoff
   1e-8, nmax 100000, spectral autostop deferred to 100001. Check GPU
   occupancy and hold `/tmp/femtowave_gpu.lock` for each GPU run; never
   stop another process. Verify reused binary source/build byte identity.

Conservation is an output-identity check because A=1-R-T; it is not a
volume-loss measurement. Field shutoff alone does not bound spectral error.
The no-disk TMM overlay uses the selected spacer thickness (R3 generalised
to the selected geometry, assumed under R9); the original 30 nm Stage 1
reference and measured gates remain unchanged. AM1.5G remains TODO pending
a cited offline irradiance table. Four-hour delivery limit: record an
outstanding HPC bridge/Slurm id, queue or infrastructure state without
claiming a numerical verdict or fabricating a memory refusal.
