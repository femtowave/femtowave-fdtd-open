# Example 1 simulation contract gate registration

Registered 2026-11-24 for implementation commit
`52207ddf0cdbdb579dc7d6f5eb7905cb02c3d45c`. Run both cases from the tree
that adds this registration (the immediate child of that commit). The
registration commit adds only this document.

Both runs use the fp32 case-d configuration in [sim.json](sim.json) and
[sim_sphere.json](sim_sphere.json), with one GPU, a 64 nm grid, 25 PML
cells and 401 samples from 4400 to 8000 nm. Each run must exit zero through
the wrapper, record completed execution and one GPU, meet automatic shutoff
at level 0.001, and record passed Mie validation. The maximum absolute
differences in extinction and scattering efficiencies, each divided by
the maximum of its analytic efficiency on the sampled band, must each
be at most 0.9%. The analytic reference uses the radius for that run and
relative permittivity 5.0625.

## EX1-IDENTITY

Job `SRV2I` runs the unedited case d at radius 1300 nm and compares with
the [EX1D registration spectrum](README.md#case-d-registration-entry-written-before-registration-run-ex1d).
Require byte-for-byte spectrum identity (SHA-256
`3b60d3547c7304b27b81ea755d1529c4402c70d5e8eddc99f30db824ea26e6ae`),
exact printed Mie discrepancies of 0.4171% EXT and 0.4085% SCA, and
shutoff at step 37888 of 150000. The elapsed wall time of the wrapper
run command must be at most 180 s.

## EX1-RADIUS

Job `SRV2R` compares with the fresh `SRV2I` run. Increase only the
sphere radius in the structure file, from 1300 to 1364 nm (one cell).
Require identical simulation JSON hashes and different raw spectrum
hashes. After replacing the job-specific checkout and output path
prefixes, the resolved documents must match except for
`solver_settings.reference_radius_nm` and `reference.radius_nm` (both
1300 to 1364 nm), `solver_settings.ntff_margin_cells` (one cell fewer),
and the value of `--radius-nm` (1300.0 to 1364.0). Apply the common
Mie tolerance and shutoff requirements above.

Keep the job and manifest run IDs, CUDA version, GPU model, spectrum
hashes on both sides and the checker's verdict for each gate.

## Source transport addendum, 2026-11-24

The initial `SRV2I` attempt exited 127 while sourcing `tools/gatelib.sh`
from a CRLF archive, before the solver launched. `SRV2R` was held pending
its baseline. Use the tree that adds this addendum, with the same
implementation commit and gate criteria, and export it with LF line
endings. The new job IDs are `SRV2IL` for EX1-IDENTITY and `SRV2RL` for
EX1-RADIUS. Use `SRV2IL` as the fresh comparison run for `SRV2RL`.
