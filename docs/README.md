# femtowave documentation

This folder holds the user guides, the reference pages, the method and acceptance rules, and the records of past trials.
New users: read `install.md`, then `manual.md`, then `limitations.md` before you rely on a result.
Each table lists one file per row with a one-line summary; the project overview is in [`../README.md`](../README.md).

## Start here

| file | what it is |
|---|---|
| [`install.md`](install.md) | From a fresh machine to a checked installation: what you need, building, first checks |
| [`manual.md`](manual.md) | User manual: what femtowave computes, how a run is put together, structure and material JSON, outputs |
| [`structure_tutorial.md`](structure_tutorial.md) | How to draw a structure: supported shapes and the coordinate frame of each scene |
| [`structure_file.md`](structure_file.md) | The structure-file format as implemented for the open-space and periodic scenes, plus the proposal for the rest |
| [`materials.md`](materials.md) | Dispersive materials as JSON files: the shipped fits, the validator, and how the solver reads them |
| [`autostop.md`](autostop.md) | How runs stop: the automatic shutoff (`--auto-shutoff`, section 8, on by default) and the stored-energy stop rule kept as a research line (sections 1–7) |

## Reference

| file | what it is |
|---|---|
| [`reference.md`](reference.md) | Complete reference: every option, scene detail and fast path |
| [`mesh.md`](mesh.md) | General non-uniform mesh builder (host only so far) and the gates for its scene hooks |
| [`waveguide.md`](waveguide.md) | Waveguide scene: a dielectric waveguide fed by one of its own guided modes, launched one way |
| [`mode_solver.md`](mode_solver.md) | Host eigenmode solver for slab and two-dimensional waveguide cross-sections |
| [`pbc_oblique.md`](pbc_oblique.md) | Bloch-periodic scene for oblique incidence: R/T spectra including all diffraction orders |
| [`speed_measurement.md`](speed_measurement.md) | Procedure and pre-registered requirements for any claim about speed |

## Method and limits

| file | what it is |
|---|---|
| [`methodology.md`](methodology.md) | Acceptance protocol: accuracy before speed, bit-identical refactoring, fixed thresholds |
| [`limitations.md`](limitations.md) | What is known to be wrong or unverified, stated bluntly |
| [`validation.md`](validation.md) | Validation register: what has been compared against what, and what that does not establish |
| [`technical_notes.md`](technical_notes.md) | Long-form technical notes: the scenes, conventions, and the reasons behind design constraints |

## Measurement records and trials

| file | what it is |
|---|---|
| [`inverse_design_m1.md`](inverse_design_m1.md) | Design note for the first inverse-design milestone: permittivity gradient in open space via adjoint runs |
| [`inverse_design_m1c.md`](inverse_design_m1c.md) | Design note for the follow-on step of that milestone: a flux objective and a first design loop |
| [`probe_gemm_benchmark.md`](probe_gemm_benchmark.md) | Synthetic benchmark of a GEMM-based probe DFT with double buffering (monitor workload only) |
| [`ntff_gpu_trial.md`](ntff_gpu_trial.md) | Opt-in trial of batched GPU near-to-far-field projection, with its pre-registered gates |
| [`passive_accuracy_followup.md`](passive_accuracy_followup.md) | Follow-up accuracy experiments for the metal-sphere interface against analytic Mie |
| [`passive_harmonic_interface_trial.md`](passive_harmonic_interface_trial.md) | Opt-in trial of a harmonic-mixture permittivity rule at metal interfaces |
| [`pbc_device_step_trial.md`](pbc_device_step_trial.md) | Trial moving the periodic scene's step counter onto the device, gates fixed before execution |
| [`pbc_single_gpu_trial.md`](pbc_single_gpu_trial.md) | Single-GPU bottleneck study of the periodic scene (profiling and runtime configuration) |
| [`pbc_long_scaling_trial.md`](pbc_long_scaling_trial.md) | Long-duration comparison of one versus several GPUs for the periodic scene |

Data, not pages: `assets/` (logo and example images), `figures/` (plots used by the trial records), `data/` and the `*.json` files here (raw measurement records).
