# Example page template

A tutorial page states the simulation input first and explains the physics last, so a
reader can run the example before reading about it. Example 1
(`examples/01_mie_sphere/README.md`) is the worked instance of this template; follow its
wording where this page is silent.

Use these seven headings, in this order, with `Is it right?` nested under `Results`:
`Input`, `Run`, `Results`, `Is it right?`, `Change something`, `The model and the physics`,
`Limits and notes`.

Keep the first screenful readable: no paragraph longer than four lines, and the input
itself above any prose about it.

## Input

Show the simulation JSON the example actually runs, as a fenced block, before any prose.
Where the example uses a separate structure description, show that file too and label each
block with its file name. Both blocks must match the checked-in files by value. Then give a
table of the fields a reader is likely to change, each with its unit and its effect, and
link the [simulation input contract](sim_input.md) and the
[structure format](structure_file.md) for the rest. Where a field is only a lookup label
rather than a physical material, say so next to it. Give the coordinate origin for the
scene, and give each length in cells as well as in nanometres where the reader has to keep
the two consistent.

## Run

Give commands a reader can paste without editing, from the root of a Git clone, naming the
prerequisites once: Bash, the Python environment and a solver built from the checked-out
revision. Spell the script path in full (`bash examples/NN_name/run.sh a`), never a
shorthand. Then give a table with one row per step and what to look for in each: the
status fields, the expected warnings, roughly how long the step takes and on which GPU, and
the exit codes a reader may hit with what to do about each.

## Results

Name the output directory, the files in it and the columns of each file, with units. Give
the recorded values with the simulation settings and hardware used to measure them. Show the plot
command and the figure. Where a figure comes from an archived run rather than the command
above it, describe the settings used for that figure in its caption.

### Is it right?

State the reference, the metric and the acceptance tolerance fixed before the run,
then the measured value. Report an unsuccessful check as unsuccessful, with what was
expected and what came out; never restate a tolerance more loosely than originally specified.
Where a check is a repeatability diagnostic rather than a comparison against a reference,
say that it has no tolerance. Where a negative control is part of the example, describe its
outcome as the expected outcome of that control. Say when a GPU measurement is pending. Link to the published measurements where available.

## Change something

Give three concrete variations with the exact field or flag replacements, including any
settings that must change together. Keep each variation to one that the reader can run from
the page as it stands.

## The model and the physics

Explain the mechanism in a few lines: what the scene does, what the material model
represents and what the monitors measure. State the assumption each rests on and the
condition under which it holds. Separate what was measured from what is inferred.

## Limits and notes

State the limitations that affect reuse: what the grid does to the geometry, what the stop
rule leaves unquantified, what the reference does not cover, and which convergence items
are open. Link the [limitations record](limitations.md) and the example measurements
for the measurements behind each one. Name the field or flag a reader would change to test
a limit.
