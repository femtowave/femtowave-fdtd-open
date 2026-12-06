# Changelog

## Unreleased (collected for v0.1)

- Landing page rewritten for ML training-data generation, now in English and Traditional Chinese; README and manual
  gain a feature-progress table (v0 scope and v1 progress).
- Measured with the open v0 build (RTX 3060): periodic cylinders quick setting, 528 s, stop at step 78,300 of 160,000,
  largest R and T difference from the RCWA reference 4.16 %; solar absorber repeat identical to the recorded peak
  (782.778589 nm, A = 0.970808).
- V100 re-measurement of the published throughput: within 1.4 % of each record ([performance record](docs/performance_record.md)).
- `CITATION.cff` for citing femtowave; a contact line for users on the landing page.
- Landing page: anonymous, cookie-free visit counting (Cloudflare Web Analytics), stated in the footer.
- The landing page moves to https://femtowave.org (the github.io address redirects there).

## v0 (preview)

First public release of femtowave FDTD under Apache-2.0.

- CUDA FDTD solver for Maxwell's equations with one executable for several scenes: periodic structures
  (`--scene pbc`), oblique incidence on periodic structures (`--scene pbc-oblique`), isolated scatterers in open space
  (`--scene openspace`) and waveguides (`--scene waveguide`).
- Dispersive materials from pole-residue JSON files ([Materials](docs/materials.md)); structure files for geometry
  ([Structure files](docs/structure_file.md)).
- Outputs: reflection, transmission and absorption spectra; extinction, scattering and absorption cross-sections;
  field maps in the periodic scene; near-to-far-field patterns.
- fp32 production and fp64 reference builds from one source tree; one GPU or the GPUs of one node.
- Four tutorials (plus further registered examples) with analytic or independent references and registered acceptance tolerances
  ([examples index](docs/examples_index.md)).
- Measured accuracy and speed with their records: [README](README.md), [performance record](docs/performance_record.md),
  [limitations](docs/limitations.md).

v1 is in progress; see the status line in the [README](README.md#performance).
