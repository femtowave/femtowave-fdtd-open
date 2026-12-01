# Example page template

## What you will build

Show one picture and use one sentence to name the geometry, illumination and result the reader will produce, using the scene selected by `--scene`.

## Choose the scene

Ask “Does the structure repeat across the illuminated plane?” and “Do I need cross-sections for a finite object or reflection and transmission for a repeating cell?” to choose `--scene openspace` for the finite object or `--scene pbc` for the repeating cell at normal incidence.

## Draw the geometry

Show how to select the built-in geometry with `--object` or the periodic cylinder dimensions with `--radius-um` and `--height-um`, or draw custom shapes with `--structure` and the `femtowave_structure`, `units`, `materials`, `objects` and shape-specific keys, then state the coordinate origin and explain how `--radius-nm`, `--grid-n` and `--dx-nm` leave room for the open-space boxes and absorbing layers or how `--period-um`, `--height-um` and the grid spacings fit the periodic cell and object region.

## Set the boundaries

Identify the absorbing faces and periodic sides, give the example’s CPML thickness and object-to-monitor and monitor-to-PML clearances where documented, and explain how `--pml-nm` or `--pml-cells` sets open-space thickness and how `--pml-thickness`, `--src-from-pml`, `--src-to-mon` and `--mon-to-obj` set the periodic layout in cells.

## Set the source

Identify the plane-wave injection at a TF/SF box or source plane, or the mode source where applicable, state the propagation direction, polarisation and pulse band, and identify which settings are built into the scene or controlled by documented options such as `--fmin-thz` and `--fmax-thz`.

## Set the frequencies

Give the output endpoints and sample count using `--lmin-nm`, `--lmax-nm` and `--nfreq` for open space or `--fmin-thz`, `--fmax-thz` and `--nfreq` for periodic runs, and explain that closer output samples help trace a narrow peak while resolving it also requires a long enough time signal.

## Set the monitors

Locate the flux box, reflection and transmission planes, or mode monitors, state whether they yield particle efficiencies, reflected and transmitted power fractions, or mode amplitudes and power, and name the documented controls that place them, such as `--radius-nm` or the periodic gap flags.

## Run

Give one copyable command, say what the console prints and where the log goes, and explain the stop conditions using the applicable `--nmax`, `--time-fs`, `--auto-shutoff` or `--auto-stop-enabled` settings.

## Read the results

Name the actual output files and columns, show a copyable plot command and the resulting figure, and mention output controls such as `--output-dir` only where they apply.

## Make it yours

Give three concrete variations with exact flag replacements or JSON edits, including any linked settings that must change together.

## Verified

Use one short paragraph to give the reference, measured discrepancy and details link for the stated run settings, with `TODO(gpu)` for pending measurements.

## Limits

Use at most three bullets to state the limitations that affect reuse and name the relevant flags or JSON keys where applicable.
