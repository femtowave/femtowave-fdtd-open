# Materials

A dispersive material is described by a JSON file. Several are shipped in `materials/`,
together with a validator, and **the solver reads them**: set `FDTD_MATERIAL_JSON` to a
file's path and its parameters replace the built-in ones. The reader is deliberately not
general — it accepts this project's schema and nothing else, and any surprise is fatal
rather than defaulted, because every field it reads feeds the stability and passivity
checks.

The built-in default is single-pole Drude silver. With no file supplied, four validation cases reproduced their reference outputs bit for bit. The shipped Drude JSON file also reproduced an earlier validation run bit for bit.

```sh
tools/check_material_json.py materials/Ag_JC1972_5P.json   # validate before use
tools/check_material_json.py --selftest materials/         # validate the validator
tools/check_material_json.py materials/Ag_JC1972_5P.json --strict   # fail on non-passivity outside the band
```

## The files

| file | model | poles | `eps_inf` | note |
|---|---|---|---|---|
| `Ag_Drude_1P.json` | Drude | — | 9.04603 | the current built-in default, written down as a file |
| `Ag_JC1972_5P.json` | pole-residue | 5 | 1.0 | pre-existing project fit to Johnson & Christy 1972 |
| `Ag_SCP_M3.json` | pole-residue | 3 | 3.53020 | supplied fit to the same measurement |
| `Au_RP_M3.json` | pole-residue | 3 | **0.60579** | **`eps_inf < 1` — see CFL below** |
| **`Ag_JC1972_4P.json`** | pole-residue | 4 | 0.98020 | **recommended silver** (see below) |
| **`Au_JC1972_4P.json`** | pole-residue | 4 | 0.98020 | **recommended gold** (see below) |
| `Si_Green2008_3P.json` | pole-residue | 3 | 1.74215 | intrinsic crystalline silicon, 300 K, 300-1100 nm |
| `SiO2_Franta_2P.json` | pole-residue | 2 | 1.27485 | **e-beam-evaporated SiO2 film, not fused silica**, 300-1100 nm |

### Recommended files: `Ag_JC1972_4P.json` and `Au_JC1972_4P.json` (2026-10-30)

Both are 4-pole fits to Johnson & Christy 1972 over 200-2000 nm. Some examples and checks use the earlier `Ag_SCP_M3.json` and `Au_RP_M3.json` fits. Use the material file named in the example when reproducing its measurements.

| file | passive 0.1-20 um | `Smax` (3-D) | relative eps error vs the J&C table, 200-2000 nm | 300-1100 nm |
|---|---|---|---|---|
| `Ag_JC1972_4P` | yes | 0.5716 | 4.8 % rms (median 2.8 %) | 5.4 % rms (median 2.0 %) |
| `Ag_SCP_M3` (old) | no (from 1126 nm) | 1.0848 | 39 % rms (median 4.8 %) | 7.8 % rms (median 1.7 %) |
| `Ag_JC1972_5P` | yes | 0.5774 | 7.6 % rms (median 2.8 %) | 8.0 % rms (median 2.5 %) |
| `Au_JC1972_4P` | yes | 0.5716 | 3.0 % rms (median 2.7 %) | 3.2 % rms (median 2.8 %) |
| `Au_RP_M3` (old) | yes | 0.4494 (rejected at `S = 0.5`) | 7.5 % rms (median 4.9 %) | 5.2 % rms (median 2.9 %) |

Error = |eps_fit - eps_data| / |eps_data| at the 45 tabulated J&C points in 200-2000 nm (25 in 300-1100 nm). Both 4-pole files pass `tools/check_material_json.py --strict --band 200 2000` at `S = 0.5`. The [solar absorber planar comparison](../examples/registered/05_solar_absorber/README.md#baseline-measurements) uses `Au_JC1972_4P.json` in both FDTD and TMM.

### `Si_Green2008_3P.json` and `SiO2_Franta_2P.json`

The files were fitted to these tables (refractiveindex.info database, page names in brackets):

* **Si:** M. A. Green, "Self-consistent optical parameters of intrinsic silicon at 300 K including temperature
  coefficients", *Sol. Energy Mater. Sol. Cells* **92**, 1305-1310 (2008), doi:10.1016/j.solmat.2008.06.009
  [`main/Si/nk/Green-2008`]. Intrinsic c-Si at 300 K; k is band-to-band absorption only. The table has 10 nm steps
  (81 points in 300-1100 nm).
* **SiO2:** D. Franta, D. Nečas, I. Ohlídal, A. Giglia, "Optical characterization of SiO2 thin films using universal
  dispersion model over wide spectral range", *Proc. SPIE* **9890**, 989014 (2016), doi:10.1117/12.2227580
  [`main/SiO2/nk/Franta-25C`, 564 points in 300-1100 nm]. **A film, not fused silica:** SiO2 deposited by e-beam
  evaporation on c-Si at 25 °C, 878 nm thick, porous, with adsorbed water and organic contaminants. n = 1.4737 at
  633 nm in the table (the fit gives the same to 5 digits), about 1 % above fused silica. Use it as "an SiO2 film"; a
  fused-silica substrate needs a fit to a fused-silica table.

Relative eps error, |eps_fit - eps_data| / |eps_data|, on the tables the fits were made to: Si 0.45 % rms, median 0.17 %,
max 3.0 % (at 370 nm); SiO2 below 0.01 % everywhere. **These numbers were supplied with the fits; the tables and the
fitting code are not in this repository**, so they cannot be reproduced from it alone. They were recomputed from the
same tables outside the repository on 2026-11-01 (Si 0.449 / 0.168 / 2.96 %, SiO2 at most 0.005 %). Both files pass
`--strict --band 300 1100`. For the example comparisons the fit error does not enter: the references read the same files as the
solver.

Two silver fits to the *same* measurement are shipped on purpose. Their `eps(w)` differ by
only ~1.75% in the median, but the observable spectra differ far more than that: the
absorption peak moves ~24.6 nm and the linewidth differs by a factor of ~4.5. **The median
relative error in `eps` is a poor proxy for agreement in anything you actually measure**,
because near resonance the result is extremely sensitive to `Im(eps)`. Running both and
reporting the spread is more honest than picking one and calling it silver.

For scale: two *fits* of the same measurement differ by ~1.75% (median), while two
different *measurements* of silver (Johnson & Christy 1972 vs Rakić 1998) differ by
**~20%**. The interesting uncertainty is which measurement, not which fit.

## The convention, which is the easiest thing to get wrong

Pole-residue parameters are recorded in the form they were published in:

```
eps(w) = eps_inf + sum_i [ c_i/(jw - a_i) + conj(c_i)/(jw - conj(a_i)) ]
```

Evaluating that literally gives **Im(eps) < 0**. This project stores DFT accumulators as
`e^{+iwt}` phasors, so a passive material must have **Im(eps) > 0**: every reader returns the
complex conjugate of that sum. The file also declares `"convention"` (whether it stores a_i, c_i
or their conjugates), but that field does not change eps: conjugating a_i and c_i only swaps the
two terms of each pair. The [host tool checks](../.github/ci/tool_checks.sh) compare it with `tools/mie.py` on every file in `materials/`.

**A sign error can leave the real part exact while inverting absorption** (for example `k = -2.1010` instead of
`+2.1010` with `lambda(Re eps = -2)` correct to 0.01 nm). Check [1] therefore tests the sign first.

## Pole-residue input from Python

A schema-version-1 pole-residue material dictionary has these required fields: `name` (a nonempty
string), `model: "pole_residue"`, `convention: "tidy3d"` or `"project"`, a finite real
`eps_inf` and a list of 1 to 8 `poles`. Each pole has two keys, `a` and `c`, with
finite `[Re, Im]` pairs in rad/s and `Re(a) <= 0`. An optional string `note` and object
`fit` are accepted as metadata. Other keys are rejected.

An origin pole (`a = 0`) is allowed for the Drude term, as in the shipped
`si_drude_pr.json` and `si_lorentz.json` fixtures. A purely imaginary pole
with nonzero imaginary part is allowed for a lossless oscillator. Evaluate
undamped terms away from their singular frequencies.

For `exp(-i w t)`, the tidy3d coefficients give
`eps(w) = eps_inf - sum(c/(i w + a) + conj(c)/(i w + conj(a)))`.
A `project` file stores `conj(a)` and `conj(c)`. Evaluation uses the same order
for both conventions so the result is bitwise identical, with nonnegative `Im(eps)`
at frequencies where the material is passive. Passivity across the spectrum also depends on the residues.

```python
from femtowave import Structure, dispersion

s = Structure()
s.material_pole_residue("film", material_dict)  # e.g. json.load(...)
s.material_pole_residue("coat", pole_object)     # attributes eps_inf, a, c in tidy3d order
s.material_pole_residue("core", eps_inf, [(a, c)], convention="tidy3d")

e = dispersion.eps(material_dict, omega)  # omega in rad/s
e = dispersion.eps(pole_object, omega)
e = dispersion.eps(eps_inf, omega, [(a, c)], convention="tidy3d")
```

The object supplies equal-length complex arrays `a` and `c`. Its coefficients
are interpreted as tidy3d, and `convention="project"` requests conjugated storage.
With explicit pairs, `convention` describes the supplied coefficients, which may
be complex numbers or `[Re, Im]` pairs. A dictionary supplies its own convention.

The builder writes a named `pole_residue` entry with `convention`, `eps_inf` and
`poles`. The solver requires a separate material file for this entry. Use the
`Structure.material_file()` route when running the solver with a material file.

## Passivity over the whole spectrum (read before long or broadband runs)

A pole-residue fit is only checked for stable poles (`Re(a) <= 0`). A fit can still be **non-passive** outside
the band it was fitted to: `Im(eps) < 0` there means the material amplifies at those frequencies. A scan of
`Im(eps)` from 0.1 to 20 um (project convention, `Im > 0` = loss):

| file | passive 0.1-20 um? |
|---|---|
| `Ag_JC1972_5P.json` | yes |
| `Ag_SCP_M3.json` | **no: 1126 nm to about 14 um** (`Im(eps)` = +0.07 at 1100 nm, -1.7 at 5 um, minimum -3.0) |
| `Au_RP_M3.json` | yes |
| `Ag_JC1972_4P.json` | yes |
| `Au_JC1972_4P.json` | yes |
| `Si_Green2008_3P.json` | yes |
| `SiO2_Franta_2P.json` | yes |

The shipped runs with `Ag_SCP_M3.json` (300-900 nm, example 1 case c) are not affected in any observed way, but a
run with long-wavelength content or a long ring-down can gain energy there (an inference: not measured). For such
runs use `Ag_JC1972_5P.json`, or refit. `tools/check_material_json.py` reports this as check [5] (a warning;
`--strict` makes it a failure), and its self-test must find the non-passive band of `Ag_SCP_M3.json` (from
1126 nm) and none in the other fits tested.

## CFL: `eps_inf < 1` is stricter than vacuum

The stability limit of the centered-Q scheme in 3-D is `S <= sqrt(eps_inf / 3)`,
independent of the poles. In a pole-residue fit `eps_inf` is a **fit parameter**, not the
physical high-frequency limit, and it can come out below 1 — gold here is 0.60579:

| material | `eps_inf` | `Smax` | `0.98*Smax` | at the default `S = 0.5` |
|---|---|---|---|---|
| vacuum / dielectric | 1 | 0.5774 | 0.5658 | ok |
| `Ag_Drude_1P` | 9.04603 | 1.7365 | 1.7017 | ok |
| `Ag_JC1972_5P` | 1 | 0.5774 | 0.5658 | ok |
| `Ag_SCP_M3` | 3.53020 | 1.0848 | 1.0631 | ok |
| **`Au_RP_M3`** | **0.60579** | **0.4494** | **0.4404** | **rejected** |
| `Ag_JC1972_4P`, `Au_JC1972_4P` | 0.98020 | 0.5716 | 0.5602 | ok |

`tools/check_material_json.py materials/Au_RP_M3.json` fails on purpose. At `S = 0.5`
gold amplifies by 2.4634 per step and overflows fp64 in 787 steps (fp32: 98), so a
solver-side stability check stops the run before overflow. It reports
`centered-Q stability condition not satisfied (3S^2/eps_min > 1)` with
`eps_min = 0.605789`, `nu^2 = 1.238054`, margin `-23.805%`.

The diagnostic identifies whether the run reached the stability check. A missing material file
also produces a nonzero exit, with the diagnostic `could not open the material file`.

## What is and is not established

An earlier complex-pole sphere run met the limits of a 50-wavelength Mie comparison.

### What was checked

A 40 nm silver sphere using `Ag_SCP_M3.json` was compared against a Bohren-Huffman Mie
calculation that shares no code with the solver. The reference `eps(w)` was built from the
JSON file itself, conjugated per the convention above, using
`eps = eps_inf + sum_m [ c_m/(-iw - a_m) + conj(c_m)/(-iw - conj(a_m)) ]`. That form was not
assumed: substituting the built-in Drude poles into it reproduces an independently written
`drude_eps()` to 1e-13 relative.

Tolerances were fixed **before the run** at twice what the same solver, sphere and grid
already measured against Mie for the Drude silver (5.12% and 10.21%), and were not moved
afterwards.

| check | result | criterion |
|---|---|---|
| convergence, `nmax` 60000 vs 30000 | 0.881% | <= 1% (precondition) |
| `max\|dEXT\|/max(Qext)` | **6.61%** | <= 10.3% |
| `max\|dSCA\|/max(Qsca)` | **11.97%** | <= 20.5% |
| extinction peak position | **exact bin match**, 373.469388 nm both sides | within one frequency bin |
| reverse test: same FDTD output vs Mie for the *Drude* silver | 80.28% / 77.38%, peak off by 36.7 nm | **must fail**, and did |

The reverse test matters as much as the others: without it, a criterion that passes tells
you nothing about whether it could ever fail.

**That table is a 50-point comparison, and the numbers in it depend on that.** Repeating
the run with 500 frequency points, and comparing against the same reference on the same
finer grid, gives **12.88%** in extinction and **25.40%** in scattering — roughly twice as
large, and outside the tolerances above. Subsampling the fine result back down to 50 points
reproduces the coarse numbers (6.67% / 11.86%), so this is purely a sampling effect: a
`max over samples` metric cannot see what happens between samples, and therefore always
under-reports. The comparison above establishes agreement at the 50 sampled wavelengths. A tolerance carried over from another run is comparable at the same sampling density.

The reference itself was then checked against **scattnlay**, a third-party Mie
implementation, on a 0.02 nm grid: the peak positions and full widths at half maximum agree
exactly, and the peak values agree to 1.4e-15 (extinction), 4.8e-14 (absorption) and 1.8e-16
(scattering) relative. The two `eps(w)` constructions taking different routes to the same
numbers — one via the published tidy3d form then conjugated, one via conjugated poles — is
part of that check. (The comparison is against recorded scattnlay output, not a freshly run
scattnlay.)

Separately, the three poles the solver reports internally match the conjugated JSON values
**to all 17 digits**, so the parser and the convention conversion are checked by arithmetic
rather than by eye.

### What this does not establish

* **One material, one radius, one grid.** This is a single point of evidence. It does not
  license the statement "the CCPR path is correct".
* **It is not better than the Drude case.** 6.61% in extinction is *worse* than the 5.12%
  measured for Drude silver on the same sphere; it passes because the tolerance was set at
  twice the measured value, not because the agreement improved.
* **Absorption is off by 30.03% at 50 points, 46.61% at 500** (reported without an acceptance threshold). Both sides calculate absorption as `EXT - SCA`. `max|EXT - (ABS + SCA)|` is 1.8e-15 in the solver's own output and exactly
  zero in the Mie reference, so the absorption error is, term for term, the difference of
  the extinction and scattering errors. Since peak extinction and scattering are 5.13x and
  4.43x peak absorption here, that difference is structurally amplified: the measured
  46.61% sits under a bound of 178% implied by the other two. **A criterion on absorption
  is a criterion on extinction and scattering, weighted badly.**
  At 500 points, the extinction peak is red-shifted 4.59 nm, the absorption peak is red-shifted
  28.85 nm, and the scattering peak is blue-shifted 5.48 nm. These shifts rule out a common
  shift of about 2.3 nm as an explanation for the roughly 30% discrepancy.
* **Extinction and scattering peak at different wavelengths.** The solver puts
  its extinction and scattering resonances **9.81 nm apart**; Mie puts them **0.26 nm**
  apart. Peak extinction comes out at 0.911x the Mie value and peak scattering at 0.836x —
  both low, by different amounts — which is exactly what makes their difference, the
  absorption, come out 1.164x too high and peak in the wrong place (378.59 nm instead of
  349.74 nm). Two channels derived from the same near-to-far-field box disagreeing about
  where the resonance is points at the measurement path rather than the material model, but
  **that is an observation, not a demonstrated mechanism**, and nothing here localises it.
* The convergence residual (0.881%) is 13.3% of the extinction discrepancy. It does not
  explain that discrepancy, but it is not negligible either: treating 6.61% as pure
  discretisation error, or extrapolating a convergence order from it, would require doubling
  `nmax` again first.

<a id="the-degenerate-gate-and-why-it-is-recorded-as-inconclusive"></a>

### All-real pole comparison and its limits

The comparison requires bit-identical output from the real and forced-complex updates for an
all-real pole set. Across four attempts, the comparison was **inconclusive**.

* Bit equality was reproduced three times with floating-point
  **FMA contraction disabled** (`-fmad=false`). Under the production flags the two paths
  differ by ~1e-6 relative, because `fma(a,b,c)` rounds once where `a*b + c` rounds twice.
  A term that is exactly zero still changes the expression tree.
* Two independent reverse tests confirmed that the forced-complex update runs. Both exceeded
  their respective preset limits as required.
* No individual comparison met every requirement (one included an extra
  magnitude prediction that was wrong by five orders of magnitude, because the injected
  perturbation changed the *material* rather than perturbing the arithmetic).

### Open validation questions

* `eps(w)` has not been compared against the originating published pole-residue model to 1e-12 on the host;
* no CCPR material has been checked at a second radius, grid spacing, or geometry.
