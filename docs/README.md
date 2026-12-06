# femtowave documentation

This folder holds the user guides, the reference pages, the method and acceptance rules, and measurement records.
New users: read `install.md`, then `manual.md`, then `limitations.md` before you rely on a result.
Each table lists one file per row with a one-line summary; the project overview is in [`../README.md`](../README.md).

## Start here

| file | what it is |
|---|---|
| [`install.md`](install.md) | From a fresh machine to a checked installation: what you need, building, first checks |
| [`manual.md`](manual.md) | User manual: what femtowave computes, how a run is put together, structure and material JSON, outputs |
| [`structure_tutorial.md`](structure_tutorial.md) | How to draw a structure: supported shapes and the coordinate frame of each scene |
| [`structure_file.md`](structure_file.md) | The structure-file format for the open-space and periodic scenes |
| [`materials.md`](materials.md) | Dispersive materials as JSON files: the shipped fits, the validator, and how the solver reads them |
| [`autostop.md`](autostop.md) | How runs stop: the automatic shutoff (`--auto-shutoff`, on by default) and its measured accuracy |

## Reference

| file | what it is |
|---|---|
| [`reference.md`](reference.md) | Complete reference: every option, scene detail and fast path |
| [`waveguide.md`](waveguide.md) | Waveguide scene: a dielectric waveguide fed by one of its own guided modes, launched one way |
| [`mode_solver.md`](mode_solver.md) | Host eigenmode solver for slab and two-dimensional waveguide cross-sections |
| [`pbc_oblique.md`](pbc_oblique.md) | Bloch-periodic scene for oblique incidence: R/T spectra including all diffraction orders |

## Method and limits

| file | what it is |
|---|---|
| [`methodology.md`](methodology.md) | Acceptance protocol: accuracy before speed, bit-identical refactoring, fixed thresholds |
| [`limitations.md`](limitations.md) | What is known to be wrong or unverified, stated bluntly |
| [`validation.md`](validation.md) | Validation register: what has been compared against what, and what that does not establish |
| [`technical_notes.md`](technical_notes.md) | Long-form technical notes: the scenes, conventions, and the reasons behind design constraints |

## Measurement records

| file | what it is |
|---|---|
| [`performance_record.md`](performance_record.md) | Measured throughput with the run conditions behind each number |

Data, not pages: `assets/` (logo and example images), `figures/` (plots used by the records), `data/` and the `*.json` files here (raw measurement records).
